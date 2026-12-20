//! Localized FFI boundary for CUDA Driver API (`libcuda`), `cuBLASLt`, `varena` pin/fill
//! transitions, and precompiled per-SM Strassen kernel sidecars (`strassen::kernels`).
//!
//! Together with `nccl_ffi` and `kernels::abi`, this module is the localized FFI boundary
//! permitted to contain `unsafe` code in `strassen`. Every library is loaded dynamically via
//! `libloading` so `--features cuda` compiles cleanly on headless build machines without
//! requiring the NVIDIA SDK at link time.

#![allow(unsafe_code)]

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Once, OnceLock};

pub use crate::kernels::abi::{
    CozyInt8Prologue, CuFunction, CuModule, CuResult, CuStream,
    FnCozyFp8Quantize, FnCozyInt8Gemv, FnCozyInt8MmaSyncGemm, FnCozyInt8RotateQuantize,
    FnCozyKernelsAbiVersion, FnCozySvdqGemm, FnCozySvdqQuantize, FnStrassenCausalPad3dBf16F32,
    FnStrassenConv1dF32, FnStrassenConv8, FnStrassenConv8Quant, FnStrassenConvTranspose1dF32,
    FnStrassenCutlassFp8GemmEvtResGateSm120, FnStrassenCutlassFp8GemmEvtWorkspaceBytes,
    FnStrassenFp8Gemm, FnStrassenFusedBlocksWorkspaceBytes, FnStrassenFusedQkvNormRopeBf16,
    FnStrassenFusedQkvNormRopeQuantInt8, FnStrassenFusedResidualRmsNormAdalnBf16,
    FnStrassenFusedResidualRmsNormAdalnFp8, FnStrassenFusedTanhGateResidualBf16,
    FnStrassenInt8TmaGemm, FnStrassenLayerScaleResidualBf16F32, FnStrassenLokrExpandChunk,
    FnStrassenLoraBakeFp8Rowwise, FnStrassenLoraBakeInt8Convrot, FnStrassenLoraBakeNvfp4,
    FnStrassenMoeGroupedGemmSwigluBf16, FnStrassenNa3d, FnStrassenNvfp4Gemm,
    FnStrassenRmsNormFp32, FnStrassenSnake1dF32, FnStrassenSnakeBetaF32,
    FnStrassenVitRopeNdF32Bf16, FnStrassenW4A8Gemm, FnStrassenW4A8Unpack,
    FnStrassenWindowAttentionNa3d, KernelSidecarBundle, SIDECAR_ABI_VERSION, SIDECAR_SCHEMA_HASH,
    StrassenCudnnSdpaDesc, StrassenGgmlBundle, StrassenGgmlFattnVecDesc, StrassenGgmlGdnDesc,
    StrassenGgmlMmqDesc, StrassenGgmlMmvqDesc, StrassenGgmlRopeDesc, StrassenGgmlSsmConvDesc,
    StrassenGgmlSsmConvStateDesc, StrassenGgmlTopkMoeDesc, StrassenLoraBakeDelta,
};
use crate::kernels::abi::{StrassenConvVaeBundle, StrassenElementwiseBundle, StrassenLtxOpsBundle};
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
/// Opaque CUDA graph node handle (`CUgraphNode`).
pub type CuGraphNode = *mut c_void;
/// Opaque instantiated CUDA graph executable (`CUgraphExec`).
pub type CuGraphExec = *mut c_void;
/// Opaque cuBLASLt handle (`cublasLtHandle_t`).
pub type CublasLtHandle = *mut c_void;
/// Opaque cuBLASLt matmul descriptor (`cublasLtMatmulDesc_t`).
pub type CublasLtMatmulDesc = *mut c_void;
/// Opaque cuBLASLt matrix layout descriptor (`cublasLtMatrixLayout_t`).
pub type CublasLtMatrixLayout = *mut c_void;
/// Opaque cuBLASLt preference descriptor (`cublasLtMatmulPreference_t`).
pub type CublasLtMatmulPreference = *mut c_void;
/// 64-bit CUDA device virtual address (`CUdeviceptr`).
pub type CuDevicePtr = u64;

/// Safe device-pointer descriptor for `StrassenKernelOps::lora_bake_*` entrypoints.
#[derive(Debug, Clone, Copy)]
pub struct LoraBakeDeltaArgs {
    pub up: Option<CuDevicePtr>,
    pub down: Option<CuDevicePtr>,
    pub rank: i32,
    pub alpha: f32,
    pub lokr_w1: Option<CuDevicePtr>,
    pub lokr_w2: Option<CuDevicePtr>,
    pub lokr_row_idx: Option<CuDevicePtr>,
    pub lokr_w1_rows: i32,
    pub lokr_w1_cols: i32,
    pub lokr_w2_rows: i32,
    pub lokr_w2_cols: i32,
    pub lokr_scale: f32,
    pub dense_delta: Option<CuDevicePtr>,
    pub dense_delta_is_bf16: bool,
    pub dense_scale: f32,
    pub row_gain: Option<CuDevicePtr>,
    pub rounding: crate::v1::adapter::QuantBakeRounding,
    pub grid: crate::v1::adapter::QuantBakeGrid,
    pub seed: u32,
}

impl Default for LoraBakeDeltaArgs {
    fn default() -> Self {
        Self {
            up: None,
            down: None,
            rank: 0,
            alpha: 1.0,
            lokr_w1: None,
            lokr_w2: None,
            lokr_row_idx: None,
            lokr_w1_rows: 0,
            lokr_w1_cols: 0,
            lokr_w2_rows: 0,
            lokr_w2_cols: 0,
            lokr_scale: 1.0,
            dense_delta: None,
            dense_delta_is_bf16: false,
            dense_scale: 1.0,
            row_gain: None,
            rounding: crate::v1::adapter::QuantBakeRounding::Feedback,
            grid: crate::v1::adapter::QuantBakeGrid::Refit,
            seed: 0,
        }
    }
}

impl LoraBakeDeltaArgs {
    fn to_abi(&self) -> StrassenLoraBakeDelta {
        StrassenLoraBakeDelta {
            up: self.up.map_or(std::ptr::null(), |p| p as *const f32),
            down: self.down.map_or(std::ptr::null(), |p| p as *const f32),
            rank: self.rank,
            alpha: self.alpha,
            lokr_w1: self.lokr_w1.map_or(std::ptr::null(), |p| p as *const f32),
            lokr_w2: self.lokr_w2.map_or(std::ptr::null(), |p| p as *const f32),
            lokr_row_idx: self
                .lokr_row_idx
                .map_or(std::ptr::null(), |p| p as *const i32),
            lokr_w1_rows: self.lokr_w1_rows,
            lokr_w1_cols: self.lokr_w1_cols,
            lokr_w2_rows: self.lokr_w2_rows,
            lokr_w2_cols: self.lokr_w2_cols,
            lokr_scale: self.lokr_scale,
            dense_delta: self
                .dense_delta
                .map_or(std::ptr::null(), |p| p as *const c_void),
            dense_delta_is_bf16: i32::from(self.dense_delta_is_bf16),
            dense_scale: self.dense_scale,
            row_gain: self.row_gain.map_or(std::ptr::null(), |p| p as *const f32),
            rounding_mode: self.rounding.to_abi(),
            grid_mode: self.grid.to_abi(),
            seed: self.seed,
        }
    }
}

/// Type-safe wrapper around a live `CUstream` owned by a [`CudaBlockGraphRuntime`].
#[derive(Debug, Clone, Copy)]
pub struct StreamHandle(CuStream);

// SAFETY: CUDA `CUstream` is an opaque driver handle safe to send across threads and submit
// work to concurrently when synchronized by the caller's stream-ordering discipline.
unsafe impl Send for StreamHandle {}
// SAFETY: `StreamHandle` is a Copy opaque handle with no interior mutability in Rust;
// CUDA driver API stream calls are thread-safe.
unsafe impl Sync for StreamHandle {}

impl StreamHandle {
    /// Raw opaque `CUstream` pointer.
    #[inline]
    pub fn raw(self) -> CuStream {
        self.0
    }

    #[inline]
    pub(crate) fn as_u64(self) -> u64 {
        self.0 as usize as u64
    }
}

/// Type-safe wrapper around a retained primary `CUcontext` owned by a [`CudaBlockGraphRuntime`].
#[derive(Debug, Clone, Copy)]
pub struct ContextHandle(CuContext);

// SAFETY: A retained primary CUDA `CUcontext` is an opaque driver handle valid to push/pop on any
// host thread for the lifetime of the owning `CudaBlockGraphRuntime`.
unsafe impl Send for ContextHandle {}
// SAFETY: `ContextHandle` is a Copy opaque handle with no interior mutability in Rust.
unsafe impl Sync for ContextHandle {}

impl ContextHandle {
    /// Raw opaque `CUcontext` pointer.
    #[inline]
    pub fn raw(self) -> CuContext {
        self.0
    }
}

/// `CU_STREAM_NON_BLOCKING`.
pub const CU_STREAM_NON_BLOCKING: c_uint = 0x1;
/// `CU_EVENT_DEFAULT` (timing enabled).
pub const CU_EVENT_DEFAULT: c_uint = 0x0;
/// `CU_EVENT_DISABLE_TIMING`.
pub const CU_EVENT_DISABLE_TIMING: c_uint = 0x2;
/// `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL`.
pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
/// `CU_MEMHOSTALLOC_PORTABLE` (page-locked host memory accessible from any CUDA context/stream).
pub const CU_MEMHOSTALLOC_PORTABLE: c_uint = 0x1;
/// `CU_MEMHOSTREGISTER_PORTABLE` / `CU_MEMHOSTREGISTER_READ_ONLY` (`cuda.h`).
pub const CU_MEMHOSTREGISTER_PORTABLE: c_uint = 0x1;
pub const CU_MEMHOSTREGISTER_READ_ONLY: c_uint = 0x8;
/// `CUDA_ERROR_NOT_READY` (returned by `cuEventQuery` when work is still in flight).
const CUDA_ERROR_NOT_READY: CuResult = 600;
const CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED: CuResult = 712;
const CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED: CuResult = 713;
const CUDA_ERROR_NOT_SUPPORTED: CuResult = 801;
/// `CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT`.
const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
/// `CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR`.
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
/// `CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR`.
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
/// `CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED`.
const CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED: c_int = 102;
/// `CU_MEMORYTYPE_DEVICE` for `CUDA_MEMCPY2D`.
const CU_MEMORYTYPE_DEVICE: c_int = 0x02;

/// Exact C-ABI layout of `CUDA_MEMCPY2D_v2` from NVIDIA `cuda.h`.
#[repr(C)]
struct CudaMemcpy2d {
    src_x_in_bytes: usize,
    src_y: usize,
    src_memory_type: c_int,
    src_host: *const c_void,
    src_device: CuDevicePtr,
    src_array: *mut c_void,
    src_pitch: usize,
    dst_x_in_bytes: usize,
    dst_y: usize,
    dst_memory_type: c_int,
    dst_host: *mut c_void,
    dst_device: CuDevicePtr,
    dst_array: *mut c_void,
    dst_pitch: usize,
    width_in_bytes: usize,
    height: usize,
}

type FnCuInit = unsafe extern "system" fn(c_uint) -> CuResult;
type FnCuDeviceGetCount = unsafe extern "system" fn(*mut c_int) -> CuResult;
type FnCuDeviceGet = unsafe extern "system" fn(*mut CuDevice, c_int) -> CuResult;
type FnCuDeviceGetAttribute =
    unsafe extern "system" fn(*mut c_int, c_int, CuDevice) -> CuResult;
type FnCuDevicePrimaryCtxRetain = unsafe extern "system" fn(*mut CuContext, CuDevice) -> CuResult;
type FnCuDevicePrimaryCtxRelease = unsafe extern "system" fn(CuDevice) -> CuResult;
type FnCuCtxSetCurrent = unsafe extern "system" fn(CuContext) -> CuResult;
type FnCuCtxGetCurrent = unsafe extern "system" fn(*mut CuContext) -> CuResult;
type FnCuCtxPushCurrent = unsafe extern "system" fn(CuContext) -> CuResult;
type FnCuCtxPopCurrent = unsafe extern "system" fn(*mut CuContext) -> CuResult;
type FnCuCtxSynchronize = unsafe extern "system" fn() -> CuResult;
type FnCuMemHostAlloc = unsafe extern "system" fn(*mut *mut c_void, usize, c_uint) -> CuResult;
type FnCuMemFreeHost = unsafe extern "system" fn(*mut c_void) -> CuResult;
type FnCuMemHostRegister = unsafe extern "system" fn(*mut c_void, usize, c_uint) -> CuResult;
type FnCuMemHostUnregister = unsafe extern "system" fn(*mut c_void) -> CuResult;
type FnCuMemGetInfo = unsafe extern "system" fn(*mut usize, *mut usize) -> CuResult;
type FnCuStreamCreate = unsafe extern "system" fn(*mut CuStream, c_uint) -> CuResult;
type FnCuStreamCreateWithPriority =
    unsafe extern "system" fn(*mut CuStream, c_uint, c_int) -> CuResult;
type FnCuCtxGetStreamPriorityRange = unsafe extern "system" fn(*mut c_int, *mut c_int) -> CuResult;
type FnCuStreamDestroy = unsafe extern "system" fn(CuStream) -> CuResult;
type FnCuStreamSynchronize = unsafe extern "system" fn(CuStream) -> CuResult;
type FnCuStreamGetCtx = unsafe extern "system" fn(CuStream, *mut CuContext) -> CuResult;
type FnCuEventCreate = unsafe extern "system" fn(*mut CuEvent, c_uint) -> CuResult;
type FnCuEventDestroy = unsafe extern "system" fn(CuEvent) -> CuResult;
type FnCuEventRecord = unsafe extern "system" fn(CuEvent, CuStream) -> CuResult;
type FnCuEventQuery = unsafe extern "system" fn(CuEvent) -> CuResult;
type FnCuStreamWaitEvent = unsafe extern "system" fn(CuStream, CuEvent, c_uint) -> CuResult;
type FnCuEventSynchronize = unsafe extern "system" fn(CuEvent) -> CuResult;
type FnCuEventElapsedTime = unsafe extern "system" fn(*mut f32, CuEvent, CuEvent) -> CuResult;
type FnCuMemcpyHtoDAsync =
    unsafe extern "system" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult;
type FnCuMemcpyDtoHAsync =
    unsafe extern "system" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult;
type FnCuMemcpyDtoDAsync =
    unsafe extern "system" fn(CuDevicePtr, CuDevicePtr, usize, CuStream) -> CuResult;
type FnCuMemcpy2DAsync = unsafe extern "system" fn(*const CudaMemcpy2d, CuStream) -> CuResult;
type FnCuMemsetD8Async = unsafe extern "system" fn(CuDevicePtr, u8, usize, CuStream) -> CuResult;
type FnCuModuleLoad = unsafe extern "system" fn(*mut CuModule, *const c_char) -> CuResult;
type FnCuModuleLoadData = unsafe extern "system" fn(*mut CuModule, *const c_void) -> CuResult;
type FnCuModuleLoadDataEx = unsafe extern "system" fn(
    *mut CuModule,
    *const c_void,
    c_uint,
    *mut c_uint,
    *mut *mut c_void,
) -> CuResult;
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
/// Exact C-ABI layout of `CUDA_GRAPH_INSTANTIATE_PARAMS` from NVIDIA `cuda.h` (CUDA 12.0+).
#[repr(C)]
struct CudaGraphInstantiateParams {
    flags: u64,
    h_upload_stream: CuStream,
    h_err_node_out: CuGraphNode,
    result_out: c_int,
}

type FnCuStreamBeginCapture = unsafe extern "system" fn(CuStream, c_int) -> CuResult;
type FnCuStreamEndCapture = unsafe extern "system" fn(CuStream, *mut CuGraph) -> CuResult;
type FnCuGraphInstantiateWithFlags =
    unsafe extern "system" fn(*mut CuGraphExec, CuGraph, u64) -> CuResult;
type FnCuGraphInstantiateWithParams = unsafe extern "system" fn(
    *mut CuGraphExec,
    CuGraph,
    *mut CudaGraphInstantiateParams,
) -> CuResult;
type FnCuGraphGetNodes =
    unsafe extern "system" fn(CuGraph, *mut CuGraphNode, *mut usize) -> CuResult;
type FnCuGraphNodeGetType = unsafe extern "system" fn(CuGraphNode, *mut c_int) -> CuResult;
type FnCuGraphLaunch = unsafe extern "system" fn(CuGraphExec, CuStream) -> CuResult;
type FnCuGraphExecDestroy = unsafe extern "system" fn(CuGraphExec) -> CuResult;
type FnCuGraphDestroy = unsafe extern "system" fn(CuGraph) -> CuResult;
type FnCuDeviceTotalMem = unsafe extern "system" fn(*mut usize, CuDevice) -> CuResult;
type FnCuDeviceGetUuid = unsafe extern "system" fn(*mut [u8; 16], CuDevice) -> CuResult;
type FnCuCtxGetDevice = unsafe extern "system" fn(*mut CuDevice) -> CuResult;
type FnCuDeviceGraphMemTrim = unsafe extern "system" fn(CuDevice) -> CuResult;

/// Dynamically loaded CUDA Driver API table for explicit per-block `cuGraphLaunch` execution.
pub struct CudaDriver {
    _lib: Library,
    cu_init: FnCuInit,
    cu_device_get_count: FnCuDeviceGetCount,
    cu_device_get: FnCuDeviceGet,
    cu_device_get_attribute: FnCuDeviceGetAttribute,
    cu_device_total_mem: FnCuDeviceTotalMem,
    cu_device_get_uuid: Option<FnCuDeviceGetUuid>,
    cu_device_primary_ctx_retain: FnCuDevicePrimaryCtxRetain,
    cu_device_primary_ctx_release: FnCuDevicePrimaryCtxRelease,
    cu_ctx_set_current: FnCuCtxSetCurrent,
    cu_ctx_get_current: Option<FnCuCtxGetCurrent>,
    cu_ctx_push_current: FnCuCtxPushCurrent,
    cu_ctx_pop_current: FnCuCtxPopCurrent,
    cu_ctx_synchronize: Option<FnCuCtxSynchronize>,
    cu_ctx_get_device: Option<FnCuCtxGetDevice>,
    cu_mem_host_alloc: FnCuMemHostAlloc,
    cu_mem_free_host: FnCuMemFreeHost,
    cu_mem_host_register: Option<FnCuMemHostRegister>,
    cu_mem_host_unregister: Option<FnCuMemHostUnregister>,
    cu_mem_get_info: FnCuMemGetInfo,
    cu_stream_create: FnCuStreamCreate,
    cu_stream_create_with_priority: Option<FnCuStreamCreateWithPriority>,
    cu_ctx_get_stream_priority_range: Option<FnCuCtxGetStreamPriorityRange>,
    cu_stream_destroy: FnCuStreamDestroy,
    cu_stream_synchronize: FnCuStreamSynchronize,
    cu_stream_get_ctx: Option<FnCuStreamGetCtx>,
    cu_event_create: FnCuEventCreate,
    cu_event_destroy: FnCuEventDestroy,
    cu_event_record: FnCuEventRecord,
    cu_event_query: FnCuEventQuery,
    cu_stream_wait_event: FnCuStreamWaitEvent,
    cu_event_synchronize: FnCuEventSynchronize,
    cu_event_elapsed_time: FnCuEventElapsedTime,
    cu_memcpy_htod_async: FnCuMemcpyHtoDAsync,
    cu_memcpy_dtoh_async: FnCuMemcpyDtoHAsync,
    cu_memcpy_dtod_async: FnCuMemcpyDtoDAsync,
    cu_memcpy_2d_async: FnCuMemcpy2DAsync,
    cu_memset_d8_async: FnCuMemsetD8Async,
    cu_module_load: FnCuModuleLoad,
    cu_module_load_data: FnCuModuleLoadData,
    cu_module_load_data_ex: Option<FnCuModuleLoadDataEx>,
    cu_module_unload: FnCuModuleUnload,
    cu_module_get_function: FnCuModuleGetFunction,
    cu_launch_kernel: FnCuLaunchKernel,
    cu_stream_begin_capture: FnCuStreamBeginCapture,
    cu_stream_end_capture: FnCuStreamEndCapture,
    cu_graph_instantiate: FnCuGraphInstantiateWithFlags,
    cu_graph_instantiate_with_params: Option<FnCuGraphInstantiateWithParams>,
    cu_graph_get_nodes: Option<FnCuGraphGetNodes>,
    cu_graph_node_get_type: Option<FnCuGraphNodeGetType>,
    cu_graph_launch: FnCuGraphLaunch,
    cu_graph_exec_destroy: FnCuGraphExecDestroy,
    cu_graph_destroy: FnCuGraphDestroy,
    cu_device_graph_mem_trim: Option<FnCuDeviceGraphMemTrim>,
}

// SAFETY: CUDA Driver API function pointers are process-global and thread-safe to invoke once
// a CUDA context is bound on the calling thread.
unsafe impl Send for CudaDriver {}
// SAFETY: Same process-global CUDA Driver dispatch table guarantee as `Send`.
unsafe impl Sync for CudaDriver {}

/// RAII guard for a pushed CUDA context (`cuCtxPushCurrent_v2` / `cuCtxPopCurrent_v2`).
/// Deliberately `!Send` and `!Sync` because CUDA context stacks are thread-local.
pub struct CtxPushGuard<'a> {
    driver: &'a CudaDriver,
    _not_send: std::marker::PhantomData<*mut ()>,
}

impl Drop for CtxPushGuard<'_> {
    fn drop(&mut self) {
        let mut previous: CuContext = std::ptr::null_mut();
        // SAFETY: Balanced pop on the same thread that pushed the context in `ctx_push_current`.
        let _ = unsafe { (self.driver.cu_ctx_pop_current)(&mut previous) };
    }
}

impl CudaDriver {
    /// Load `nvcuda.dll` (Windows) or `libcuda.so.1` / `libcuda.so` (Linux) and resolve
    /// context/stream/graph/mem entrypoints.
    pub fn load() -> Result<Self> {
        let candidates = crate::kernels::cuda_driver_library_candidates();
        let mut errors = Vec::new();
        let mut loaded = None;
        for &candidate in candidates {
            // SAFETY: Opening the system CUDA driver library with standard OS search semantics.
            match unsafe { Library::new(candidate) } {
                Ok(lib) => {
                    loaded = Some(lib);
                    break;
                }
                Err(e) => errors.push(format!("{candidate}: {e}")),
            }
        }
        let lib = loaded.ok_or_else(|| {
            Error::CudaUnavailable(format!(
                "failed to load CUDA driver library ({})",
                errors.join("; ")
            ))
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
        macro_rules! opt_sym {
            ($name:literal, $ty:ty) => {{
                // SAFETY: Symbol names and signatures match the NVIDIA CUDA Driver ABI.
                unsafe { lib.get::<$ty>($name) }.ok().map(|s| *s)
            }};
        }
        let driver = Self {
            cu_init: sym!(b"cuInit\0", FnCuInit),
            cu_device_get_count: sym!(b"cuDeviceGetCount\0", FnCuDeviceGetCount),
            cu_device_get: sym!(b"cuDeviceGet\0", FnCuDeviceGet),
            cu_device_get_attribute: sym!(b"cuDeviceGetAttribute\0", FnCuDeviceGetAttribute),
            cu_device_total_mem: sym!(b"cuDeviceTotalMem_v2\0", FnCuDeviceTotalMem),
            cu_device_get_uuid: opt_sym!(b"cuDeviceGetUuid_v2\0", FnCuDeviceGetUuid)
                .or_else(|| opt_sym!(b"cuDeviceGetUuid\0", FnCuDeviceGetUuid)),
            cu_device_primary_ctx_retain: sym!(
                b"cuDevicePrimaryCtxRetain\0",
                FnCuDevicePrimaryCtxRetain
            ),
            cu_device_primary_ctx_release: sym!(
                b"cuDevicePrimaryCtxRelease_v2\0",
                FnCuDevicePrimaryCtxRelease
            ),
            cu_ctx_set_current: sym!(b"cuCtxSetCurrent\0", FnCuCtxSetCurrent),
            cu_ctx_get_current: opt_sym!(b"cuCtxGetCurrent\0", FnCuCtxGetCurrent),
            cu_ctx_push_current: sym!(b"cuCtxPushCurrent_v2\0", FnCuCtxPushCurrent),
            cu_ctx_pop_current: sym!(b"cuCtxPopCurrent_v2\0", FnCuCtxPopCurrent),
            cu_ctx_synchronize: opt_sym!(b"cuCtxSynchronize\0", FnCuCtxSynchronize),
            // SAFETY: Optional CUDA Driver API symbol with exact documented signature.
            cu_ctx_get_device: unsafe {
                lib.get::<FnCuCtxGetDevice>(b"cuCtxGetDevice\0")
                    .ok()
                    .map(|s| *s)
            },
            cu_mem_host_alloc: sym!(b"cuMemHostAlloc\0", FnCuMemHostAlloc),
            cu_mem_free_host: sym!(b"cuMemFreeHost\0", FnCuMemFreeHost),
            cu_mem_host_register: opt_sym!(b"cuMemHostRegister_v2\0", FnCuMemHostRegister)
                .or_else(|| opt_sym!(b"cuMemHostRegister\0", FnCuMemHostRegister)),
            cu_mem_host_unregister: opt_sym!(b"cuMemHostUnregister\0", FnCuMemHostUnregister),
            cu_mem_get_info: sym!(b"cuMemGetInfo_v2\0", FnCuMemGetInfo),
            cu_stream_create: sym!(b"cuStreamCreate\0", FnCuStreamCreate),
            // SAFETY: Optional CUDA Driver API symbols with exact documented signatures.
            cu_stream_create_with_priority: unsafe {
                lib.get::<FnCuStreamCreateWithPriority>(b"cuStreamCreateWithPriority\0")
                    .ok()
                    .map(|s| *s)
            },
            // SAFETY: Optional CUDA Driver API symbol with exact documented signature.
            cu_ctx_get_stream_priority_range: unsafe {
                lib.get::<FnCuCtxGetStreamPriorityRange>(b"cuCtxGetStreamPriorityRange\0")
                    .ok()
                    .map(|s| *s)
            },
            cu_stream_destroy: sym!(b"cuStreamDestroy_v2\0", FnCuStreamDestroy),
            cu_stream_synchronize: sym!(b"cuStreamSynchronize\0", FnCuStreamSynchronize),
            cu_stream_get_ctx: opt_sym!(b"cuStreamGetCtx\0", FnCuStreamGetCtx),
            cu_event_create: sym!(b"cuEventCreate\0", FnCuEventCreate),
            cu_event_destroy: sym!(b"cuEventDestroy_v2\0", FnCuEventDestroy),
            cu_event_record: sym!(b"cuEventRecord\0", FnCuEventRecord),
            cu_event_query: sym!(b"cuEventQuery\0", FnCuEventQuery),
            cu_stream_wait_event: sym!(b"cuStreamWaitEvent\0", FnCuStreamWaitEvent),
            cu_event_synchronize: sym!(b"cuEventSynchronize\0", FnCuEventSynchronize),
            cu_event_elapsed_time: sym!(b"cuEventElapsedTime\0", FnCuEventElapsedTime),
            cu_memcpy_htod_async: sym!(b"cuMemcpyHtoDAsync_v2\0", FnCuMemcpyHtoDAsync),
            cu_memcpy_dtoh_async: sym!(b"cuMemcpyDtoHAsync_v2\0", FnCuMemcpyDtoHAsync),
            cu_memcpy_dtod_async: sym!(b"cuMemcpyDtoDAsync_v2\0", FnCuMemcpyDtoDAsync),
            cu_memcpy_2d_async: sym!(b"cuMemcpy2DAsync_v2\0", FnCuMemcpy2DAsync),
            cu_memset_d8_async: sym!(b"cuMemsetD8Async\0", FnCuMemsetD8Async),
            cu_module_load: sym!(b"cuModuleLoad\0", FnCuModuleLoad),
            cu_module_load_data: sym!(b"cuModuleLoadData\0", FnCuModuleLoadData),
            cu_module_load_data_ex: opt_sym!(b"cuModuleLoadDataEx\0", FnCuModuleLoadDataEx),
            cu_module_unload: sym!(b"cuModuleUnload\0", FnCuModuleUnload),
            cu_module_get_function: sym!(b"cuModuleGetFunction\0", FnCuModuleGetFunction),
            cu_launch_kernel: sym!(b"cuLaunchKernel\0", FnCuLaunchKernel),
            cu_stream_begin_capture: sym!(b"cuStreamBeginCapture_v2\0", FnCuStreamBeginCapture),
            cu_stream_end_capture: sym!(b"cuStreamEndCapture\0", FnCuStreamEndCapture),
            cu_graph_instantiate: sym!(
                b"cuGraphInstantiateWithFlags\0",
                FnCuGraphInstantiateWithFlags
            ),
            cu_graph_instantiate_with_params: opt_sym!(
                b"cuGraphInstantiateWithParams\0",
                FnCuGraphInstantiateWithParams
            ),
            cu_graph_get_nodes: opt_sym!(b"cuGraphGetNodes\0", FnCuGraphGetNodes),
            cu_graph_node_get_type: opt_sym!(b"cuGraphNodeGetType\0", FnCuGraphNodeGetType),
            cu_graph_launch: sym!(b"cuGraphLaunch\0", FnCuGraphLaunch),
            cu_graph_exec_destroy: sym!(b"cuGraphExecDestroy\0", FnCuGraphExecDestroy),
            cu_graph_destroy: sym!(b"cuGraphDestroy\0", FnCuGraphDestroy),
            cu_device_graph_mem_trim: opt_sym!(
                b"cuDeviceGraphMemTrim\0",
                FnCuDeviceGraphMemTrim
            ),
            _lib: lib,
        };
        // SAFETY: `cuInit(0)` initializes the CUDA driver once per process.
        check_cu("cuInit", unsafe { (driver.cu_init)(0) })?;
        Ok(driver)
    }

    /// Query total number of visible CUDA devices (`cuDeviceGetCount`).
    pub fn device_count(&self) -> Result<c_int> {
        let mut count: c_int = 0;
        // SAFETY: `count` is a valid out-pointer and driver is initialized.
        check_cu("cuDeviceGetCount", unsafe {
            (self.cu_device_get_count)(&mut count)
        })?;
        Ok(count)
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

    /// Query compute capability `(major, minor)` for `device`.
    pub fn device_compute_capability(&self, device: CuDevice) -> Result<(c_int, c_int)> {
        let mut major: c_int = 0;
        let mut minor: c_int = 0;
        // SAFETY: Out-pointers are valid and driver is initialized.
        check_cu("cuDeviceGetAttribute(major)", unsafe {
            (self.cu_device_get_attribute)(
                &mut major,
                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                device,
            )
        })?;
        // SAFETY: Out-pointers are valid and driver is initialized.
        check_cu("cuDeviceGetAttribute(minor)", unsafe {
            (self.cu_device_get_attribute)(
                &mut minor,
                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                device,
            )
        })?;
        Ok((major, minor))
    }

    /// Query streaming multiprocessor (SM) count for `device`.
    pub fn device_multiprocessor_count(&self, device: CuDevice) -> Result<c_int> {
        let mut count: c_int = 0;
        // SAFETY: Out-pointer is valid and driver is initialized.
        check_cu("cuDeviceGetAttribute(MULTIPROCESSOR_COUNT)", unsafe {
            (self.cu_device_get_attribute)(
                &mut count,
                CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                device,
            )
        })?;
        Ok(count)
    }

    /// Query total device memory in bytes (`cuDeviceTotalMem_v2`) without creating or retaining a
    /// primary CUDA context.
    pub fn device_total_mem(&self, device: CuDevice) -> Result<u64> {
        let mut bytes: usize = 0;
        // SAFETY: `bytes` is a valid out-pointer and `device` came from `cuDeviceGet`.
        check_cu("cuDeviceTotalMem_v2", unsafe {
            (self.cu_device_total_mem)(&mut bytes, device)
        })?;
        Ok(bytes as u64)
    }

    /// Query canonical NVIDIA GPU UUID string (`GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`)
    /// via `cuDeviceGetUuid_v2`/`cuDeviceGetUuid` without creating a primary CUDA context (`cr-396` UL-13).
    pub fn device_uuid(&self, device: CuDevice) -> Result<String> {
        let f = self.cu_device_get_uuid.ok_or_else(|| {
            Error::Unsupported("cuDeviceGetUuid not available in CUDA driver".into())
        })?;
        let mut b = [0u8; 16];
        // SAFETY: `b` is a valid 16-byte `CUuuid` out-pointer and `device` came from `cuDeviceGet`.
        check_cu("cuDeviceGetUuid", unsafe { f(&mut b, device) })?;
        Ok(format!(
            "GPU-{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15],
        ))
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

    /// Push `ctx` onto the calling thread's CUDA context stack and pop it automatically on drop,
    /// preserving any prior context bound on the calling thread (essential for multi-GPU workers).
    ///
    /// # Safety
    /// `ctx` must be a valid live `CUcontext` for the lifetime of the returned guard.
    pub unsafe fn ctx_push_current(&self, ctx: CuContext) -> Result<CtxPushGuard<'_>> {
        // SAFETY: Caller guarantees `ctx` is a valid live primary/driver context.
        check_cu("cuCtxPushCurrent_v2", unsafe {
            (self.cu_ctx_push_current)(ctx)
        })?;
        Ok(CtxPushGuard {
            driver: self,
            _not_send: std::marker::PhantomData,
        })
    }

    /// Safe wrapper around [`Self::ctx_push_current`] for a retained [`ContextHandle`] owned by
    /// a live [`CudaBlockGraphRuntime`]. Returns `Ok(None)` if `ctx` is null.
    pub fn push_context(&self, ctx: ContextHandle) -> Result<Option<CtxPushGuard<'_>>> {
        if ctx.raw().is_null() {
            return Ok(None);
        }
        // SAFETY: `ContextHandle` wraps a retained primary CUDA context whose owning
        // `CudaBlockGraphRuntime` outlives the returned `CtxPushGuard`.
        unsafe { self.ctx_push_current(ctx.raw()) }.map(Some)
    }

    /// Safe, lock-free, idempotent wrapper around [`Self::ctx_set_current`] for a retained
    /// [`ContextHandle`] owned by a live [`CudaBlockGraphRuntime`].
    ///
    /// Fast path checks `cuCtxGetCurrent` first (~5-10 ns no-op when already bound on this thread).
    pub fn set_context(&self, ctx: ContextHandle) -> Result<()> {
        if ctx.raw().is_null() {
            return Ok(());
        }
        if self.current_context() == Some(ctx.raw()) {
            return Ok(());
        }
        // SAFETY: `ContextHandle` wraps a live retained primary CUDA context.
        unsafe { self.ctx_set_current(ctx.raw()) }
    }

    fn current_device(&self) -> Option<CuDevice> {
        let f = self.cu_ctx_get_device?;
        let mut dev: CuDevice = 0;
        // SAFETY: `dev` is a valid out-pointer on the active CUDA context.
        if unsafe { f(&mut dev) } == 0 {
            Some(dev)
        } else {
            None
        }
    }

    /// Resolve the CUDA device ordinal owning `stream` via `cuStreamGetCtx`, falling back to the
    /// calling thread's current device for legacy default streams (`0`/`1`) or older drivers.
    pub(crate) fn stream_device(&self, stream: u64) -> Option<CuDevice> {
        if stream <= 1 {
            return self.current_device();
        }
        if let Some(get_ctx) = self.cu_stream_get_ctx
            && let Ok(stream_usize) = usize::try_from(stream)
        {
            let mut ctx: CuContext = std::ptr::null_mut();
            // SAFETY: `stream` is a live caller-owned `CUstream` and `ctx` is a valid out-pointer.
            if unsafe { get_ctx(stream_usize as CuStream, &mut ctx) } == 0 && !ctx.is_null() {
                // SAFETY: `ctx` is the live CUDA context owning `stream`; `_guard` restores the
                // calling thread's prior context on exit.
                if let Ok(_guard) = unsafe { self.ctx_push_current(ctx) } {
                    return self.current_device();
                }
            }
        }
        self.current_device()
    }

    fn current_context(&self) -> Option<CuContext> {
        let f = self.cu_ctx_get_current?;
        let mut ctx: CuContext = std::ptr::null_mut();
        // SAFETY: `ctx` is a valid local out-pointer for `cuCtxGetCurrent`.
        if unsafe { f(&mut ctx) } == 0 && !ctx.is_null() {
            Some(ctx)
        } else {
            None
        }
    }

    /// Free a `cuMemHostAlloc` pointer on ANY host thread (even threads with no current CUDA
    /// context, such as Tokio RPC / `varena-ahead-*` / `RetainedAsyncFill` retirement threads).
    ///
    /// Ensures a valid CUDA context is current before calling `cuMemFreeHost`, retaining and
    /// balancing the owning device's primary context when needed so `cuMemFreeHost` never fails
    /// with `CUDA_ERROR_INVALID_CONTEXT` (201) and leaks pinned host RAM.
    unsafe fn mem_free_host_ensuring_ctx(
        &self,
        ptr: *mut c_void,
        owner_device: Option<CuDevice>,
        fallback_ctx: CuContext,
    ) -> Result<()> {
        if ptr.is_null() {
            return Ok(());
        }
        if self.current_context().is_some() {
            // SAFETY: A valid CUDA context is already current on this thread and caller owns `ptr`.
            return unsafe { self.mem_free_host(ptr) };
        }
        if let Some(dev) = owner_device
            && let Ok(retained) = self.device_primary_ctx_retain(dev)
        {
            // SAFETY: `retained` is a freshly retained primary context for `dev`.
            let free_res = if let Ok(_push_guard) = unsafe { self.ctx_push_current(retained) } {
                // SAFETY: Primary context is current on this thread and caller owns `ptr`.
                unsafe { self.mem_free_host(ptr) }
            } else {
                Err(Error::Kernel(
                    "failed to push retained primary CUDA context for cuMemFreeHost".into(),
                ))
            };
            // SAFETY: Balances `device_primary_ctx_retain(dev)` above after `_push_guard` popped.
            let _ = unsafe { self.device_primary_ctx_release(dev) };
            return free_res;
        }
        if !fallback_ctx.is_null() {
            // SAFETY: Best-effort fallback to the context captured when `ptr` was allocated.
            let _push_guard = unsafe { self.ctx_push_current(fallback_ctx) }.ok();
            // SAFETY: Caller owns `ptr`.
            return unsafe { self.mem_free_host(ptr) };
        }
        // SAFETY: Last-resort attempt if neither device nor context metadata was available.
        unsafe { self.mem_free_host(ptr) }
    }

    /// Trim the per-device CUDA Graph memory pool (`cuDeviceGraphMemTrim`, CUDA 11.4+),
    /// returning unused physical VRAM trapped by destroyed `CUgraphExec` instances back to
    /// the driver. Safe no-op on older drivers that do not export `cuDeviceGraphMemTrim`.
    pub fn device_graph_mem_trim(&self, device: CuDevice) -> Result<()> {
        let Some(f) = self.cu_device_graph_mem_trim else {
            return Ok(());
        };
        // SAFETY: `device` is a valid CUDA device ordinal and `cuDeviceGraphMemTrim` is
        // synchronous and thread-safe once `cuInit` has succeeded.
        check_cu("cuDeviceGraphMemTrim", unsafe { f(device) })
    }

    /// Allocate `bytes` of page-locked (pinned) host memory (`cuMemHostAlloc`).
    pub fn mem_host_alloc(&self, bytes: usize, flags: c_uint) -> Result<*mut c_void> {
        if bytes == 0 {
            return Ok(std::ptr::null_mut());
        }
        let mut ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: `ptr` is a valid out-pointer on the active CUDA context.
        check_cu("cuMemHostAlloc", unsafe {
            (self.cu_mem_host_alloc)(&mut ptr, bytes, flags)
        })?;
        Ok(ptr)
    }

    /// Free page-locked host memory previously allocated by `mem_host_alloc` (`cuMemFreeHost`).
    ///
    /// # Safety
    /// `ptr` must be a live pinned allocation from `cuMemHostAlloc` with no in-flight DMA.
    pub unsafe fn mem_free_host(&self, ptr: *mut c_void) -> Result<()> {
        if ptr.is_null() {
            return Ok(());
        }
        // SAFETY: Caller guarantees ownership and DMA quiescence of `ptr`.
        check_cu("cuMemFreeHost", unsafe { (self.cu_mem_free_host)(ptr) })
    }

    /// Register a read-only shared host mapping (`cuMemHostRegister_v2(READ_ONLY | PORTABLE)`),
    /// returning `Ok(false)` on graceful fallback (`NOT_SUPPORTED` / `ALREADY_REGISTERED`).
    ///
    /// # Safety
    /// `ptr..ptr + bytes` must remain validly mapped until unregistered (or dropped if `Ok(false)`).
    pub unsafe fn mem_host_register_readonly(&self, ptr: *const c_void, bytes: usize) -> Result<bool> {
        let Some(reg_fn) = self.cu_mem_host_register.filter(|_| !ptr.is_null() && bytes > 0) else { return Ok(false); };
        // SAFETY: `CU_MEMHOSTREGISTER_READ_ONLY` forbids driver writes; caller keeps mapping live.
        match unsafe { reg_fn(ptr.cast_mut(), bytes, CU_MEMHOSTREGISTER_READ_ONLY | CU_MEMHOSTREGISTER_PORTABLE) } {
            0 => Ok(true),
            CUDA_ERROR_NOT_SUPPORTED | CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED => Ok(false),
            other => check_cu("cuMemHostRegister_v2", other).map(|()| false),
        }
    }

    /// Unregister a host mapping previously registered by [`Self::mem_host_register_readonly`].
    ///
    /// # Safety
    /// `ptr` must be a live mapping registered by this process with no in-flight DMA.
    pub unsafe fn mem_host_unregister(&self, ptr: *const c_void) -> Result<()> {
        let Some(unreg_fn) = self.cu_mem_host_unregister.filter(|_| !ptr.is_null()) else { return Ok(()); };
        // SAFETY: Caller guarantees ownership of the registration and DMA quiescence.
        match unsafe { unreg_fn(ptr.cast_mut()) } {
            0 | CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED => Ok(()),
            rc => check_cu("cuMemHostUnregister", rc),
        }
    }

    unsafe fn mem_host_unregister_ensuring_ctx(&self, ptr: *const c_void, dev: Option<CuDevice>, ctx: CuContext) -> Result<()> {
        if ptr.is_null() || self.current_context().is_some() {
            // SAFETY: Null no-op or valid CUDA context is already current on this thread.
            return unsafe { self.mem_host_unregister(ptr) };
        }
        if let Some(d) = dev && let Ok(ret) = self.device_primary_ctx_retain(d) {
            // SAFETY: `ret` is live for `d`; balanced release runs immediately after pop.
            let res = unsafe { self.ctx_push_current(ret) }.and_then(|_p| unsafe { self.mem_host_unregister(ptr) });
            // SAFETY: Balances `device_primary_ctx_retain(d)`.
            let _ = unsafe { self.device_primary_ctx_release(d) };
            return res;
        }
        // SAFETY: Best-effort fallback to registration-time context before unregistering.
        let _p = (!ctx.is_null()).then(|| unsafe { self.ctx_push_current(ctx) }.ok());
        // SAFETY: Caller owns the registration.
        unsafe { self.mem_host_unregister(ptr) }
    }

    /// Query `(free_bytes, total_bytes)` on the active CUDA context (`cuMemGetInfo_v2`).
    pub fn mem_info(&self) -> Result<(usize, usize)> {
        let mut free = 0usize;
        let mut total = 0usize;
        // SAFETY: Out-pointers are valid on the active CUDA context.
        check_cu("cuMemGetInfo_v2", unsafe {
            (self.cu_mem_get_info)(&mut free, &mut total)
        })?;
        Ok((free, total))
    }

    pub fn stream_create(&self, flags: c_uint) -> Result<CuStream> {
        let mut stream = std::ptr::null_mut();
        // SAFETY: `stream` is a valid out-pointer and driver is initialized.
        check_cu("cuStreamCreate", unsafe {
            (self.cu_stream_create)(&mut stream, flags)
        })?;
        Ok(stream)
    }

    /// Create a low-priority non-blocking CUDA transfer stream (`cuStreamCreateWithPriority`)
    /// so background H2D pre-uploads never preempt the active model's compute/copy streams.
    /// Falls back cleanly to `cuStreamCreate(flags)` if priority streams are unavailable.
    pub fn stream_create_low_priority(&self, flags: c_uint) -> Result<CuStream> {
        if let (Some(create_prio), Some(get_range)) = (
            self.cu_stream_create_with_priority,
            self.cu_ctx_get_stream_priority_range,
        ) {
            let mut least_priority: c_int = 0;
            let mut greatest_priority: c_int = 0;
            // SAFETY: Valid local out-pointers on the active CUDA context.
            if unsafe { get_range(&mut least_priority, &mut greatest_priority) } == 0 {
                let mut stream = std::ptr::null_mut();
                // SAFETY: `stream` is a valid out-pointer; `least_priority` came from the driver.
                if unsafe { create_prio(&mut stream, flags, least_priority) } == 0 {
                    return Ok(stream);
                }
            }
        }
        self.stream_create(flags)
    }

    /// Create a high-priority non-blocking CUDA stream (`cuStreamCreateWithPriority`) so NCCL
    /// Ulysses All-to-All communication kernels preempt compute SMs cleanly (`UL-4`).
    /// Falls back cleanly to `cuStreamCreate(flags)` if priority streams are unavailable.
    pub fn stream_create_high_priority(&self, flags: c_uint) -> Result<CuStream> {
        if let (Some(create_prio), Some(get_range)) = (
            self.cu_stream_create_with_priority,
            self.cu_ctx_get_stream_priority_range,
        ) {
            let mut least_priority: c_int = 0;
            let mut greatest_priority: c_int = 0;
            // SAFETY: Valid local out-pointers on the active CUDA context.
            if unsafe { get_range(&mut least_priority, &mut greatest_priority) } == 0 {
                let mut stream = std::ptr::null_mut();
                // SAFETY: `stream` is a valid out-pointer; `greatest_priority` came from the driver.
                if unsafe { create_prio(&mut stream, flags, greatest_priority) } == 0 {
                    return Ok(stream);
                }
            }
        }
        self.stream_create(flags)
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
    /// `event` must be a valid live `CUevent` on the active CUDA context.
    pub unsafe fn event_query(&self, event: CuEvent) -> Result<bool> {
        // SAFETY: Caller guarantees event validity.
        let code = unsafe { (self.cu_event_query)(event) };
        if code == 0 {
            Ok(true)
        } else if code == CUDA_ERROR_NOT_READY {
            Ok(false)
        } else {
            check_cu("cuEventQuery", code)?;
            Ok(false)
        }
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
    /// `start` and `end` must be completed timing-enabled `CUevent` handles.
    pub unsafe fn event_elapsed_ms(&self, start: CuEvent, end: CuEvent) -> Result<f32> {
        let mut ms = 0.0_f32;
        // SAFETY: Caller guarantees both events are completed timing events.
        check_cu("cuEventElapsedTime", unsafe {
            (self.cu_event_elapsed_time)(&mut ms, start, end)
        })?;
        Ok(ms)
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
        if byte_count == 0 {
            return Ok(());
        }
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
        if byte_count == 0 {
            return Ok(());
        }
        // SAFETY: Caller guarantees valid host/device buffers and stream lifetime.
        check_cu("cuMemcpyDtoHAsync_v2", unsafe {
            (self.cu_memcpy_dtoh_async)(dst_host, src_device, byte_count, stream)
        })
    }

    /// Safe device-to-device async copy on a live [`StreamHandle`] (capturable inside a CUDA graph).
    pub fn dtod_on_stream(
        &self,
        dst: CuDevicePtr,
        src: CuDevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        if dst == 0 || src == 0 {
            return Err(Error::Kernel("null device pointer in dtod_on_stream".into()));
        }
        if stream.raw().is_null() {
            return Err(Error::Kernel("null stream handle in dtod_on_stream".into()));
        }
        // SAFETY: Non-null device addresses and live `StreamHandle` validated above.
        unsafe { self.memcpy_dtod_async(dst, src, bytes, stream.raw()) }
    }

    /// Safe strided 2D device-to-device async copy on a live [`StreamHandle`]
    /// (capturable inside a CUDA graph).
    #[allow(clippy::too_many_arguments)]
    pub fn memcpy_2d_dtod_on_stream(
        &self,
        dst: CuDevicePtr,
        dst_pitch: usize,
        dst_x_bytes: usize,
        src: CuDevicePtr,
        src_pitch: usize,
        src_x_bytes: usize,
        width_bytes: usize,
        height: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        if width_bytes == 0 || height == 0 {
            return Ok(());
        }
        if dst == 0 || src == 0 {
            return Err(Error::Kernel(
                "null device pointer in memcpy_2d_dtod_on_stream".into(),
            ));
        }
        if stream.raw().is_null() {
            return Err(Error::Kernel(
                "null stream handle in memcpy_2d_dtod_on_stream".into(),
            ));
        }
        // SAFETY: Non-null device addresses and live `StreamHandle` validated above.
        unsafe {
            self.memcpy_2d_dtod_async(
                dst,
                dst_pitch,
                dst_x_bytes,
                src,
                src_pitch,
                src_x_bytes,
                width_bytes,
                height,
                stream.raw(),
            )
        }
    }

    /// Safe async byte-fill (`cuMemsetD8Async`) on a live [`StreamHandle`]
    /// (capturable inside a CUDA graph).
    pub fn memset_d8_on_stream(
        &self,
        dst: CuDevicePtr,
        value: u8,
        bytes: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        if dst == 0 {
            return Err(Error::Kernel(
                "null device pointer in memset_d8_on_stream".into(),
            ));
        }
        if stream.raw().is_null() {
            return Err(Error::Kernel(
                "null stream handle in memset_d8_on_stream".into(),
            ));
        }
        // SAFETY: Non-null device address and live `StreamHandle` validated above.
        unsafe { self.memset_d8_async(dst, value, bytes, stream.raw()) }
    }

    /// Safe stream synchronization (`cuStreamSynchronize`) on a live [`StreamHandle`].
    pub fn synchronize_stream(&self, stream: StreamHandle) -> Result<()> {
        if stream.raw().is_null() {
            return Err(Error::Kernel(
                "null stream handle in synchronize_stream".into(),
            ));
        }
        // SAFETY: Non-null live `StreamHandle` validated above.
        unsafe { self.stream_synchronize(stream.raw()) }
    }

    /// # Safety
    /// `dst_device` and `src_device` must be valid device buffers for `byte_count` bytes on `stream`.
    pub unsafe fn memcpy_dtod_async(
        &self,
        dst_device: CuDevicePtr,
        src_device: CuDevicePtr,
        byte_count: usize,
        stream: CuStream,
    ) -> Result<()> {
        if byte_count == 0 {
            return Ok(());
        }
        // SAFETY: Caller guarantees valid device buffers and stream lifetime.
        check_cu("cuMemcpyDtoDAsync_v2", unsafe {
            (self.cu_memcpy_dtod_async)(dst_device, src_device, byte_count, stream)
        })
    }

    /// Strided 2D device-to-device copy (`cuMemcpy2DAsync_v2`) for zero-CPU tensor/head-slice packing.
    ///
    /// # Safety
    /// `dst_device` and `src_device` must be valid device buffers matching the given pitches,
    /// column byte offsets, `width_bytes`, and `height` on `stream`'s context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn memcpy_2d_dtod_async(
        &self,
        dst_device: CuDevicePtr,
        dst_pitch: usize,
        dst_x_bytes: usize,
        src_device: CuDevicePtr,
        src_pitch: usize,
        src_x_bytes: usize,
        width_bytes: usize,
        height: usize,
        stream: CuStream,
    ) -> Result<()> {
        if width_bytes == 0 || height == 0 {
            return Ok(());
        }
        let desc = CudaMemcpy2d {
            src_x_in_bytes: src_x_bytes,
            src_y: 0,
            src_memory_type: CU_MEMORYTYPE_DEVICE,
            src_host: std::ptr::null(),
            src_device,
            src_array: std::ptr::null_mut(),
            src_pitch,
            dst_x_in_bytes: dst_x_bytes,
            dst_y: 0,
            dst_memory_type: CU_MEMORYTYPE_DEVICE,
            dst_host: std::ptr::null_mut(),
            dst_device,
            dst_array: std::ptr::null_mut(),
            dst_pitch,
            width_in_bytes: width_bytes,
            height,
        };
        // SAFETY: Caller guarantees valid device buffers, pitches, and stream lifetime.
        check_cu("cuMemcpy2DAsync_v2", unsafe {
            (self.cu_memcpy_2d_async)(&desc, stream)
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
        if count == 0 {
            return Ok(());
        }
        // SAFETY: Caller guarantees valid device buffer and stream lifetime.
        check_cu("cuMemsetD8Async", unsafe {
            (self.cu_memset_d8_async)(dst_device, value, count, stream)
        })
    }

    /// Load a pure-device `.fatbin` module from disk via `cuModuleLoad`.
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

    /// Load a precompiled `.fatbin`, `.cubin`, or NUL-terminated PTX buffer into the current CUDA
    /// context via `cuModuleLoadDataEx` (capturing any driver JIT error log), falling back to
    /// `cuModuleLoadData` if the extended symbol is absent.
    ///
    /// # Safety
    /// A valid CUDA context must be current on the calling thread, and `image` must be a valid
    /// CUDA `.fatbin`, `.cubin`, or NUL-terminated PTX buffer.
    pub unsafe fn module_load_data_ex(&self, image: &[u8]) -> Result<CuModule> {
        const CU_JIT_ERROR_LOG_BUFFER: c_uint = 5;
        const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_uint = 6;
        let Some(load_ex) = self.cu_module_load_data_ex else {
            // SAFETY: Caller satisfies `module_load_data` preconditions.
            return unsafe { self.module_load_data(image) };
        };
        let mut module = std::ptr::null_mut();
        let mut error_log = vec![0u8; 4096];
        let mut options: [c_uint; 2] = [CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES];
        let mut option_values: [*mut c_void; 2] = [
            error_log.as_mut_ptr().cast::<c_void>(),
            std::ptr::without_provenance_mut(error_log.len()),
        ];
        // SAFETY: `options` and `option_values` have identical length (2), `error_log` lives for
        // the entire call, and caller guarantees an active CUDA context and valid module image.
        let rc = unsafe {
            load_ex(
                &mut module,
                image.as_ptr().cast(),
                options.len() as c_uint,
                options.as_mut_ptr(),
                option_values.as_mut_ptr(),
            )
        };
        if let Err(err) = check_cu("cuModuleLoadDataEx", rc) {
            let log_len = error_log
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(error_log.len());
            let jit_log = String::from_utf8_lossy(&error_log[..log_len])
                .trim()
                .to_owned();
            if !jit_log.is_empty() {
                return Err(Error::Kernel(format!("{err} (JIT log: {jit_log})")));
            }
            return Err(err);
        }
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
    /// A valid CUDA context must be current on the calling thread.
    pub unsafe fn ctx_synchronize(&self) -> Result<()> {
        let Some(sync_fn) = self.cu_ctx_synchronize else {
            return Ok(());
        };
        // SAFETY: Caller guarantees an active CUDA context on the calling thread.
        check_cu("cuCtxSynchronize", unsafe { sync_fn() })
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
    pub(crate) unsafe fn stream_begin_capture_classified(
        &self,
        stream: CuStream,
    ) -> std::result::Result<(), (Error, bool)> {
        // SAFETY: Caller guarantees non-default idle stream.
        let rc = unsafe {
            (self.cu_stream_begin_capture)(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        };
        if rc == 0 {
            Ok(())
        } else {
            let recoverable = !crate::cuda_errors::is_sticky_cu_result(rc);
            Err((
                check_cu("cuStreamBeginCapture_v2", rc).unwrap_err(),
                recoverable,
            ))
        }
    }

    /// # Safety
    /// `stream` must be a valid non-default CUDA stream not currently capturing.
    pub unsafe fn stream_begin_capture(&self, stream: CuStream) -> Result<()> {
        // SAFETY: Same non-default idle stream contract as `stream_begin_capture_classified`.
        unsafe { self.stream_begin_capture_classified(stream) }.map_err(|(err, _)| err)
    }

    /// # Safety
    /// `stream` must currently be in thread-local capture mode.
    pub(crate) unsafe fn stream_end_capture_classified(
        &self,
        stream: CuStream,
    ) -> std::result::Result<CuGraph, (Error, bool)> {
        let mut graph = std::ptr::null_mut();
        // SAFETY: Caller guarantees stream is actively capturing.
        let rc = unsafe { (self.cu_stream_end_capture)(stream, &mut graph) };
        if rc != 0 {
            let recoverable = !crate::cuda_errors::is_sticky_cu_result(rc);
            return Err((check_cu("cuStreamEndCapture", rc).unwrap_err(), recoverable));
        }
        if graph.is_null() {
            return Err((
                Error::Kernel("cuStreamEndCapture succeeded but returned null CUgraph".into()),
                true,
            ));
        }
        Ok(graph)
    }

    /// # Safety
    /// `stream` must currently be in thread-local capture mode.
    pub unsafe fn stream_end_capture(&self, stream: CuStream) -> Result<CuGraph> {
        // SAFETY: Same active-capture stream contract as `stream_end_capture_classified`.
        unsafe { self.stream_end_capture_classified(stream) }.map_err(|(err, _)| err)
    }

    /// # Safety
    /// `graph` must be a valid non-null live `CUgraph`.
    unsafe fn graph_node_count(&self, graph: CuGraph) -> Option<usize> {
        let get_nodes = self.cu_graph_get_nodes?;
        if graph.is_null() {
            return None;
        }
        let mut count: usize = 0;
        // SAFETY: Caller guarantees `graph` is live; passing `NULL` nodes queries total node count.
        let rc = unsafe { get_nodes(graph, std::ptr::null_mut(), &mut count) };
        (rc == 0).then_some(count)
    }

    /// # Safety
    /// `node` must be a valid `CUgraphNode` belonging to a live `CUgraph`.
    unsafe fn graph_node_type(&self, node: CuGraphNode) -> Option<c_int> {
        let get_type = self.cu_graph_node_get_type?;
        if node.is_null() {
            return None;
        }
        let mut node_type: c_int = -1;
        // SAFETY: Caller guarantees `node` belongs to a live `CUgraph`.
        let rc = unsafe { get_type(node, &mut node_type) };
        (rc == 0).then_some(node_type)
    }

    /// Instantiate `graph`, preferring CUDA 12/13 `cuGraphInstantiateWithParams` (which reports
    /// structured `result_out` + failing `hErrNode_out` diagnostics) and falling back to
    /// `cuGraphInstantiateWithFlags` on CUDA 11.x drivers.
    ///
    /// Returns `Err((error, recoverable))` where `recoverable` is `true` iff the driver status
    /// is non-sticky (safe for `StepGraph` to disable CUDA graphs and fall back to eager replay).
    ///
    /// # Safety
    /// `graph` must be a valid captured `CUgraph`.
    pub(crate) unsafe fn graph_instantiate_classified(
        &self,
        graph: CuGraph,
    ) -> std::result::Result<CuGraphExec, (Error, bool)> {
        if graph.is_null() {
            return Err((
                Error::Kernel("graph_instantiate called with null CUgraph".into()),
                true,
            ));
        }
        let mut exec: CuGraphExec = std::ptr::null_mut();
        if let Some(with_params) = self.cu_graph_instantiate_with_params {
            let mut params = CudaGraphInstantiateParams {
                flags: 0,
                h_upload_stream: std::ptr::null_mut(),
                h_err_node_out: std::ptr::null_mut(),
                result_out: 0,
            };
            // SAFETY: `graph` is validated non-null; `exec` and `params` match CUDA 12/13
            // `cuGraphInstantiateWithParams` ABI.
            let rc = unsafe { with_params(&mut exec, graph, &mut params) };
            if rc == 0 && params.result_out == 0 && !exec.is_null() {
                return Ok(exec);
            }
            if !exec.is_null() {
                // SAFETY: Defensive cleanup if driver returned a non-null handle alongside an error.
                let _ = unsafe { (self.cu_graph_exec_destroy)(exec) };
            }
            // SAFETY: `graph` remains live until caller destroys it.
            let num_nodes = unsafe { self.graph_node_count(graph) };
            // SAFETY: `params.h_err_node_out` (if non-null) references a node in live `graph`.
            let err_node_type = unsafe { self.graph_node_type(params.h_err_node_out) };
            let base = if rc != 0 {
                crate::cuda_errors::format_cu_error("cuGraphInstantiateWithParams", rc)
            } else {
                "cuGraphInstantiateWithParams returned non-success result_out or null CUgraphExec"
                    .to_owned()
            };
            let result_label =
                crate::cuda_errors::describe_cu_graph_instantiate_result(params.result_out)
                    .unwrap_or("CUDA_GRAPH_INSTANTIATE_UNKNOWN");
            let mut details = format!(
                "{base} [result_out={result_label} ({})",
                params.result_out
            );
            if let Some(nt) = err_node_type {
                let nt_label = crate::cuda_errors::describe_cu_graph_node_type(nt)
                    .unwrap_or("CU_GRAPH_NODE_TYPE_UNKNOWN");
                details.push_str(&format!(", err_node_type={nt_label} ({nt})"));
            } else if !params.h_err_node_out.is_null() {
                details.push_str(", err_node_type=unknown");
            }
            if let Some(n) = num_nodes {
                details.push_str(&format!(", graph_nodes={n}"));
            }
            details.push(']');
            let err = if rc == 2 {
                Error::OutOfMemory(details)
            } else {
                Error::Kernel(details)
            };
            let recoverable = !crate::cuda_errors::is_sticky_cu_result(rc);
            return Err((err, recoverable));
        }

        // Fallback for CUDA 11.x drivers lacking `cuGraphInstantiateWithParams`.
        // SAFETY: `graph` is validated non-null and `exec` is a valid out-pointer.
        let rc = unsafe { (self.cu_graph_instantiate)(&mut exec, graph, 0) };
        if rc == 0 && !exec.is_null() {
            return Ok(exec);
        }
        if !exec.is_null() {
            // SAFETY: Defensive cleanup if driver returned a non-null handle alongside an error.
            let _ = unsafe { (self.cu_graph_exec_destroy)(exec) };
        }
        // SAFETY: `graph` remains live until caller destroys it.
        let num_nodes = unsafe { self.graph_node_count(graph) };
        let mut details = if rc != 0 {
            crate::cuda_errors::format_cu_error("cuGraphInstantiateWithFlags", rc)
        } else {
            "cuGraphInstantiateWithFlags returned null CUgraphExec".to_owned()
        };
        if let Some(n) = num_nodes {
            details.push_str(&format!(" [graph_nodes={n}]"));
        }
        let err = if rc == 2 {
            Error::OutOfMemory(details)
        } else {
            Error::Kernel(details)
        };
        let recoverable = !crate::cuda_errors::is_sticky_cu_result(rc);
        Err((err, recoverable))
    }

    /// # Safety
    /// `graph` must be a valid captured `CUgraph`.
    pub unsafe fn graph_instantiate(&self, graph: CuGraph) -> Result<CuGraphExec> {
        // SAFETY: Same valid `CUgraph` contract as `graph_instantiate_classified`.
        unsafe { self.graph_instantiate_classified(graph) }.map_err(|(err, _)| err)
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

    /// Returns `true` if `device` supports CUDA Virtual Memory Management.
    pub fn supports_vmm(&self, device: CuDevice) -> bool {
        let mut supported: c_int = 0;
        // SAFETY: `supported` is a valid out-pointer and driver is initialized.
        let attr_ok = unsafe {
            (self.cu_device_get_attribute)(
                &mut supported,
                CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                device,
            )
        } == 0;
        attr_ok && supported != 0
    }
}

/// Uniform read-only view of a live CUDA device buffer ([`DeviceBuf`], [`VmmScratchSlab`], or
/// [`CudaScratchSlab`]) for kernel dispatchers such as `StrassenConvVaeOps`.
pub trait DeviceMemView {
    /// Base 64-bit CUDA device virtual address (`CUdeviceptr`).
    fn ptr(&self) -> CuDevicePtr;
    /// Currently mapped / allocated accessible capacity in bytes.
    fn bytes(&self) -> usize;
}

impl DeviceMemView for DeviceBuf {
    #[inline]
    fn ptr(&self) -> CuDevicePtr {
        self.ptr
    }

    #[inline]
    fn bytes(&self) -> usize {
        self.bytes
    }
}

/// Stable-VA CUDA VMM scratch slab backed exclusively by [`varena::ScratchArena`].
///
/// Reserves a contiguous GPU virtual address range once (0 bytes of physical VRAM) and maps
/// 2 MiB physical slabs on demand through `varena::GpuMemoryManager`. Calling [`Self::unmap_physical`]
/// returns 100% of physical VRAM while preserving the exact virtual address reservation so captured
/// `CUgraphExec` graphs survive `Map(Level::Ram)` -> `Map(Level::Gpu)` swaps with zero recapture.
pub struct VmmScratchSlab {
    driver: Arc<CudaDriver>,
    inner: varena::ScratchArena,
}

impl VmmScratchSlab {
    /// Reserve a stable virtual address range of `reserve_bytes` (rounded up to 2 MiB VMM granularity)
    /// with 0 bytes of physical VRAM mapped initially.
    pub fn reserve(
        driver: Arc<CudaDriver>,
        device: CuDevice,
        context: ContextHandle,
        reserve_bytes: usize,
    ) -> Result<Self> {
        Self::reserve_on_stream(driver, device, context, reserve_bytes, 0)
    }

    /// Reserve a stable virtual address range bound to `stream` so per-stream capture isolation
    /// (`var-048`) scopes capture checks strictly to this lane's stream.
    pub fn reserve_on_stream(
        driver: Arc<CudaDriver>,
        device: CuDevice,
        _context: ContextHandle,
        reserve_bytes: usize,
        stream: u64,
    ) -> Result<Self> {
        if !driver.supports_vmm(device) {
            return Err(Error::Unsupported(format!(
                "CUDA device {device} does not support Virtual Memory Management"
            )));
        }
        let mgr = varena::GpuMemoryManager::open(device).map_err(varena_bridge::map_varena_err)?;
        let inner = mgr
            .scratch_arena_on_stream(reserve_bytes, stream)
            .map_err(varena_bridge::map_varena_err)?;
        Ok(Self { driver, inner })
    }

    /// Ensure at least `min_bytes` of physical VRAM are mapped starting at [`Self::ptr`], preserving
    /// the exact base VA.
    ///
    /// Returns `Ok(true)` if mapped, or `Ok(false)` if `min_bytes` exceeds [`Self::reserved_bytes`].
    pub fn ensure_mapped(&self, min_bytes: usize) -> Result<bool> {
        self.inner
            .ensure_mapped(min_bytes)
            .map_err(varena_bridge::map_varena_err)
    }

    /// Acquire an active-use lease preventing Rung 1 `reclaim()` or `unmap_physical()` from
    /// releasing physical VRAM backing while GPU kernels on this slab are in flight (`var-044`).
    pub fn acquire_use(&self) -> varena::ScratchUseGuard {
        self.inner.acquire_use()
    }

    /// Returns `true` if one or more active-use leases are currently held on this slab.
    #[inline]
    pub fn is_in_use(&self) -> bool {
        self.inner.is_in_use()
    }

    /// Unmap and release all physical VRAM chunks while preserving the exact VA reservation and
    /// [`Self::high_water_mapped_bytes`]. Returns the physical bytes freed.
    ///
    /// Callers must synchronize all GPU streams that may touch this slab before calling.
    pub fn unmap_physical(&self) -> Result<usize> {
        self.inner
            .unmap_physical()
            .map_err(varena_bridge::map_varena_err)
    }

    /// Remap physical pages back up to [`Self::high_water_mapped_bytes`] at the identical VA.
    pub fn remap_high_water(&self) -> Result<bool> {
        self.inner
            .remap_high_water()
            .map_err(varena_bridge::map_varena_err)
    }

    /// Base 64-bit CUDA device virtual address (`CUdeviceptr`) — invariant for the slab's lifetime.
    #[inline]
    pub fn ptr(&self) -> CuDevicePtr {
        self.inner.ptr()
    }

    /// Checked pointer at `byte_offset` within currently mapped physical capacity.
    #[inline]
    pub fn ptr_at(&self, byte_offset: usize) -> Result<CuDevicePtr> {
        let mapped = self.inner.mapped_bytes();
        if byte_offset > mapped {
            return Err(Error::Kernel(format!(
                "VmmScratchSlab offset {byte_offset} exceeds mapped size {mapped}"
            )));
        }
        Ok(self.inner.ptr() + byte_offset as u64)
    }

    /// Currently mapped physical capacity in bytes (`0` while unmapped during `Map(Level::Ram)`).
    #[inline]
    pub fn bytes(&self) -> usize {
        self.inner.mapped_bytes()
    }

    /// Currently mapped physical capacity in bytes.
    #[inline]
    pub fn mapped_bytes(&self) -> usize {
        self.inner.mapped_bytes()
    }

    /// Total reserved virtual address span in bytes.
    #[inline]
    pub fn reserved_bytes(&self) -> usize {
        self.inner.reserved_bytes()
    }

    /// Peak mapped physical capacity remembered across [`Self::unmap_physical`].
    #[inline]
    pub fn high_water_mapped_bytes(&self) -> usize {
        self.inner.high_water_mapped_bytes()
    }

    /// VMM physical allocation granularity in bytes (typically 2 MiB).
    #[inline]
    pub fn granularity(&self) -> usize {
        self.inner.granularity()
    }

    /// Number of currently mapped physical chunks (`0` while unmapped).
    #[inline]
    pub fn chunk_count(&self) -> usize {
        self.inner.chunk_count()
    }

    /// Synchronously upload `data` into `self` at `byte_offset` on `stream`.
    pub fn upload_at_sync(
        &self,
        byte_offset: usize,
        data: &[u8],
        stream: StreamHandle,
    ) -> Result<()> {
        let end = byte_offset
            .checked_add(data.len())
            .ok_or_else(|| Error::Kernel("VmmScratchSlab upload offset overflow".into()))?;
        let mapped = self.inner.mapped_bytes();
        if end > mapped {
            return Err(Error::Kernel(format!(
                "VmmScratchSlab upload [{byte_offset}..{end}] exceeds mapped size {mapped}"
            )));
        }
        if data.is_empty() {
            return Ok(());
        }
        // SAFETY: Bounds verified against `mapped_bytes` above; `stream` is a live runtime-owned
        // `StreamHandle`; `stream_synchronize` ensures `data` stays valid until DMA completes.
        unsafe {
            self.driver.memcpy_htod_async(
                self.inner.ptr() + byte_offset as u64,
                data.as_ptr().cast(),
                data.len(),
                stream.raw(),
            )?;
            self.driver.stream_synchronize(stream.raw())?;
        }
        Ok(())
    }
}

impl DeviceMemView for VmmScratchSlab {
    #[inline]
    fn ptr(&self) -> CuDevicePtr {
        self.ptr()
    }

    #[inline]
    fn bytes(&self) -> usize {
        self.bytes()
    }
}

/// CUDA scratch slab backed either by a stable-VA [`VmmScratchSlab`] (`varena::StableScratch`)
/// or a [`DeviceBuf`] (`varena::working`) when allocations exceed the stable-VA cap.
pub enum CudaScratchSlab {
    Vmm(VmmScratchSlab),
    Raw(DeviceBuf),
}

impl CudaScratchSlab {
    #[inline]
    pub fn ptr(&self) -> CuDevicePtr {
        match self {
            Self::Vmm(v) => v.ptr(),
            Self::Raw(b) => b.ptr(),
        }
    }

    #[inline]
    pub fn ptr_at(&self, byte_offset: usize) -> Result<CuDevicePtr> {
        match self {
            Self::Vmm(v) => v.ptr_at(byte_offset),
            Self::Raw(b) => b.ptr_at(byte_offset),
        }
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        match self {
            Self::Vmm(v) => v.bytes(),
            Self::Raw(b) => b.bytes(),
        }
    }

    /// Physical VRAM bytes currently mapped/allocated for this scratch slab.
    #[inline]
    pub fn mapped_bytes(&self) -> usize {
        match self {
            Self::Vmm(v) => v.mapped_bytes(),
            Self::Raw(b) => b.bytes(),
        }
    }

    #[inline]
    pub fn is_vmm(&self) -> bool {
        matches!(self, Self::Vmm(_))
    }

    /// Acquire an active-use lease on the underlying VMM scratch arena (`None` for raw fallback).
    #[inline]
    pub fn acquire_use(&self) -> Option<varena::ScratchUseGuard> {
        match self {
            Self::Vmm(v) => Some(v.acquire_use()),
            Self::Raw(_) => None,
        }
    }

    /// Returns `true` if the underlying VMM scratch arena currently holds an active-use lease.
    #[inline]
    pub fn is_in_use(&self) -> bool {
        match self {
            Self::Vmm(v) => v.is_in_use(),
            Self::Raw(_) => false,
        }
    }

    pub fn upload_at_sync(
        &self,
        byte_offset: usize,
        data: &[u8],
        stream: StreamHandle,
    ) -> Result<()> {
        match self {
            Self::Vmm(v) => v.upload_at_sync(byte_offset, data, stream),
            Self::Raw(b) => b.upload_at_sync(byte_offset, data, stream),
        }
    }
}

impl DeviceMemView for CudaScratchSlab {
    #[inline]
    fn ptr(&self) -> CuDevicePtr {
        self.ptr()
    }

    #[inline]
    fn bytes(&self) -> usize {
        self.bytes()
    }
}

/// RAII CUDA device buffer backed exclusively by `varena::working` (zero raw `cuMemAlloc_v2`).
pub struct DeviceBuf {
    driver: Arc<CudaDriver>,
    device: CuDevice,
    stream: u64,
    ptr: CuDevicePtr,
    bytes: usize,
}

impl DeviceBuf {
    /// Allocate `bytes` on the active CUDA device via `varena::working` (legacy stream `0`).
    pub fn alloc(driver: Arc<CudaDriver>, bytes: usize) -> Result<Self> {
        let device = driver.current_device().unwrap_or(0);
        Self::alloc_on_device_stream(driver, device, bytes, 0)
    }

    /// Allocate `bytes` on `device` via `varena::working`, stream-fenced on `stream` on drop.
    pub fn alloc_on_stream(
        driver: Arc<CudaDriver>,
        device: CuDevice,
        bytes: usize,
        stream: StreamHandle,
    ) -> Result<Self> {
        Self::alloc_on_device_stream(driver, device, bytes, stream.raw() as u64)
    }

    fn alloc_on_device_stream(
        driver: Arc<CudaDriver>,
        device: CuDevice,
        bytes: usize,
        stream: u64,
    ) -> Result<Self> {
        if bytes == 0 {
            return Ok(Self {
                driver,
                device,
                stream,
                ptr: 0,
                bytes: 0,
            });
        }
        let mgr = varena::GpuMemoryManager::open(device).map_err(varena_bridge::map_varena_err)?;
        let ptr = mgr
            .alloc_persistent(bytes, stream)
            .map_err(varena_bridge::map_varena_err)?;
        Ok(Self {
            driver,
            device,
            stream,
            ptr,
            bytes,
        })
    }

    /// Raw 64-bit CUDA device virtual address (`CUdeviceptr`).
    #[inline]
    pub fn ptr(&self) -> CuDevicePtr {
        self.ptr
    }

    /// Offset pointer inside this buffer in bytes, checked against `self.bytes`.
    #[inline]
    pub fn ptr_at(&self, byte_offset: usize) -> Result<CuDevicePtr> {
        if byte_offset > self.bytes {
            return Err(Error::Kernel(format!(
                "DeviceBuf offset {byte_offset} exceeds allocation size {}",
                self.bytes
            )));
        }
        Ok(self.ptr + byte_offset as u64)
    }

    /// Allocated size in bytes.
    #[inline]
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Synchronously upload `data` into `self` at byte offset `0` on `stream`.
    pub fn upload_sync(&self, data: &[u8], stream: StreamHandle) -> Result<()> {
        self.upload_at_sync(0, data, stream)
    }

    /// Synchronously upload `data` into `self` at `byte_offset` on `stream`.
    pub fn upload_at_sync(
        &self,
        byte_offset: usize,
        data: &[u8],
        stream: StreamHandle,
    ) -> Result<()> {
        let end = byte_offset
            .checked_add(data.len())
            .ok_or_else(|| Error::Kernel("DeviceBuf upload offset overflow".into()))?;
        if end > self.bytes {
            return Err(Error::Kernel(format!(
                "DeviceBuf upload [{byte_offset}..{end}] exceeds allocation {}",
                self.bytes
            )));
        }
        if data.is_empty() {
            return Ok(());
        }
        // SAFETY: Bounds verified above; `stream` is a live runtime-owned `StreamHandle`;
        // `stream_synchronize` ensures `data` stays valid until DMA completes.
        unsafe {
            self.driver.memcpy_htod_async(
                self.ptr + byte_offset as u64,
                data.as_ptr().cast(),
                data.len(),
                stream.raw(),
            )?;
            self.driver.stream_synchronize(stream.raw())?;
        }
        Ok(())
    }

    /// Asynchronously upload an owned `Vec<f32>` into `self` at byte offset `0` on `stream`,
    /// returning a [`StagedF32Upload`] guard that borrows `self` and retains the host buffer until
    /// `stream` is synchronized via [`StagedF32Upload::wait`] (or automatically on drop).
    pub fn upload_f32_async(
        &self,
        data: Vec<f32>,
        stream: StreamHandle,
    ) -> Result<StagedF32Upload<'_>> {
        let byte_len = data
            .len()
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| Error::Kernel("DeviceBuf f32 upload size overflow".into()))?;
        if byte_len > self.bytes {
            return Err(Error::Kernel(format!(
                "DeviceBuf f32 upload {byte_len} exceeds allocation {}",
                self.bytes
            )));
        }
        if byte_len == 0 {
            return Ok(StagedF32Upload {
                driver: Arc::clone(&self.driver),
                stream,
                _host: data,
                synced: true,
                _borrow_and_not_send: std::marker::PhantomData,
            });
        }
        if stream.raw().is_null() {
            return Err(Error::Kernel(
                "null stream handle in upload_f32_async".into(),
            ));
        }
        if stream.as_u64() != self.stream {
            self.record_stream(stream)?;
        }
        // SAFETY: `byte_len <= self.bytes` verified above, `stream` is a live non-null
        // `StreamHandle`, and moving `data` into `StagedF32Upload` keeps its heap allocation
        // at a fixed address and unmodified until `stream` is synchronized in `wait` or `Drop`.
        unsafe {
            self.driver.memcpy_htod_async(
                self.ptr,
                data.as_ptr().cast(),
                byte_len,
                stream.raw(),
            )?;
        }
        Ok(StagedF32Upload {
            driver: Arc::clone(&self.driver),
            stream,
            _host: data,
            synced: false,
            _borrow_and_not_send: std::marker::PhantomData,
        })
    }

    /// Synchronously download `out.len()` bytes from `self` starting at byte offset `0`.
    pub fn download_sync(&self, out: &mut [u8], stream: StreamHandle) -> Result<()> {
        if out.len() > self.bytes {
            return Err(Error::Kernel(format!(
                "DeviceBuf download {} exceeds allocation {}",
                out.len(),
                self.bytes
            )));
        }
        if out.is_empty() {
            return Ok(());
        }
        // SAFETY: Bounds verified above; `stream` is a live runtime-owned `StreamHandle`;
        // `stream_synchronize` completes before returning `out`.
        unsafe {
            self.driver
                .memcpy_dtoh_async(out.as_mut_ptr().cast(), self.ptr, out.len(), stream.raw())?;
            self.driver.stream_synchronize(stream.raw())?;
        }
        Ok(())
    }

    /// Asynchronously zero-fill the buffer on `stream`.
    pub fn zero_async(&self, stream: StreamHandle) -> Result<()> {
        if self.bytes == 0 {
            return Ok(());
        }
        // SAFETY: `self.ptr` is owned and valid for `self.bytes` on live `stream`.
        unsafe { self.driver.memset_d8_async(self.ptr, 0, self.bytes, stream.raw()) }
    }

    /// Record that an additional CUDA stream (`stream`) reads or writes this buffer so
    /// `varena` fences both the allocating stream and `stream` before reusing its pages.
    pub fn record_stream(&self, stream: StreamHandle) -> Result<()> {
        if self.ptr == 0 {
            return Ok(());
        }
        let mgr =
            varena::GpuMemoryManager::open(self.device).map_err(varena_bridge::map_varena_err)?;
        mgr.record_stream_persistent(self.ptr, stream.raw() as u64)
            .map_err(varena_bridge::map_varena_err)
    }

    #[inline]
    pub(crate) fn driver(&self) -> &Arc<CudaDriver> {
        &self.driver
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if self.ptr != 0 {
            if let Ok(mgr) = varena::GpuMemoryManager::open(self.device) {
                let _ = mgr.free_persistent(self.ptr, self.stream);
            }
            self.ptr = 0;
        }
    }
}

/// RAII guard retaining an owned host `Vec<f32>` staging buffer until an asynchronous
/// `cuMemcpyHtoDAsync_v2` transfer into the borrowed [`DeviceBuf`] on `stream` has completed.
///
/// Deliberately `!Send` and `!Sync` so [`Drop`] always runs on a thread with an active CUDA
/// context. Call [`Self::wait`] once dependent GPU work on `stream` has been enqueued to
/// synchronize `stream` and release the host buffer in a single drain. If dropped early (error,
/// OOM, or unwind), `Drop` synchronizes `stream` before freeing `_host`.
#[must_use = "dropping StagedF32Upload immediately synchronizes the upload stream"]
pub struct StagedF32Upload<'a> {
    driver: Arc<CudaDriver>,
    stream: StreamHandle,
    _host: Vec<f32>,
    synced: bool,
    _borrow_and_not_send: std::marker::PhantomData<(&'a DeviceBuf, *mut ())>,
}

impl StagedF32Upload<'_> {
    /// Synchronize the upload stream and release the staged host buffer.
    pub fn wait(mut self) -> Result<()> {
        if !self.synced {
            self.synced = true;
            self.driver.synchronize_stream(self.stream)?;
        }
        Ok(())
    }
}

impl Drop for StagedF32Upload<'_> {
    fn drop(&mut self) {
        if !self.synced {
            self.synced = true;
            let _ = self.driver.synchronize_stream(self.stream);
        }
    }
}

/// RAII CUDA page-locked (pinned) host buffer (`cuMemHostAlloc` / `cuMemFreeHost`) for
/// full-speed asynchronous PCIe H2D DMA overlapped with `compute_stream` kernels.
pub struct PinnedHostBuf {
    driver: Arc<CudaDriver>,
    ptr: *mut u8,
    bytes: usize,
    owner_device: Option<CuDevice>,
    owner_context: CuContext,
    budget_reservation: Option<crate::raw_weights::PinnedHostReservation>,
}

// SAFETY: Page-locked host memory allocated with `CU_MEMHOSTALLOC_PORTABLE` is safely accessible
// from any host thread and any CUDA stream. `owner_context` is an opaque driver handle only used
// via balanced `cuCtxPushCurrent_v2`/`cuCtxPopCurrent_v2` fallback if `Drop` runs off-thread.
unsafe impl Send for PinnedHostBuf {}
// SAFETY: Shared immutable access (`as_slice` / `as_ptr`) is thread-safe; mutation requires `&mut self`.
unsafe impl Sync for PinnedHostBuf {}

impl PinnedHostBuf {
    fn alloc_inner(
        driver: Arc<CudaDriver>,
        bytes: usize,
        budget_reservation: Option<crate::raw_weights::PinnedHostReservation>,
    ) -> Result<Self> {
        let owner_device = driver.current_device();
        let owner_context = driver.current_context().unwrap_or(std::ptr::null_mut());
        let raw = driver.mem_host_alloc(bytes, CU_MEMHOSTALLOC_PORTABLE)?;
        let ptr = raw.cast::<u8>();
        if bytes > 0 {
            // SAFETY: `cuMemHostAlloc` succeeded for `bytes` writable bytes at `ptr`; zeroing
            // via raw pointer write before constructing any slice guarantees full initialization.
            unsafe {
                std::ptr::write_bytes(ptr, 0, bytes);
            }
        }
        Ok(Self {
            driver,
            ptr,
            bytes,
            owner_device,
            owner_context,
            budget_reservation,
        })
    }

    /// Allocate `bytes` of portable page-locked host memory, zero-initializing the raw buffer
    /// before exposing any Rust slice so uninitialized memory is never read as `&[u8]`/`&mut [u8]`.
    pub fn alloc(driver: Arc<CudaDriver>, bytes: usize) -> Result<Self> {
        Self::alloc_inner(driver, bytes, None)
    }

    /// Allocate `bytes` of portable page-locked host memory and zero-initialize it.
    pub fn alloc_zeroed(driver: Arc<CudaDriver>, bytes: usize) -> Result<Self> {
        Self::alloc(driver, bytes)
    }

    /// Atomically reserve `bytes` from `budget` (while verifying live `varena::ledger::host::admission`
    /// preserves the 6 GiB host-RAM safety floor) and allocate zero-initialized page-locked host memory.
    ///
    /// Returns `Ok(None)` without calling `cuMemHostAlloc` when `budget` is exhausted or host-RAM
    /// headroom is below the safety floor (or when `cuMemHostAlloc` fails under memory pressure) so
    /// callers can degrade cleanly to pageable/direct streaming; on failure, any reservation is
    /// credited back immediately. On `Drop`, `cuMemFreeHost` frees the buffer and credits exact
    /// `bytes` back to `budget`.
    pub fn try_alloc_zeroed_budgeted(
        driver: Arc<CudaDriver>,
        bytes: usize,
        budget: &Arc<crate::raw_weights::GlobalPinnedHostBudget>,
    ) -> Result<Option<Self>> {
        let Some((reservation, _host_pin)) = budget.try_reserve_live_for_alloc(bytes) else {
            return Ok(None);
        };
        match Self::alloc_inner(driver, bytes, Some(reservation)) {
            Ok(buf) => Ok(Some(buf)),
            Err(err) => {
                tracing::debug!(
                    bytes,
                    error = %err,
                    "cuMemHostAlloc declined; falling back to non-pinned host backing"
                );
                Ok(None)
            }
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.bytes
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.bytes == 0 {
            &[]
        } else {
            // SAFETY: `self.ptr` is a live `self.bytes`-byte allocation owned by `self`.
            unsafe { std::slice::from_raw_parts(self.ptr, self.bytes) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.bytes == 0 {
            &mut []
        } else {
            // SAFETY: `self.ptr` is uniquely owned by `&mut self` for `self.bytes` bytes.
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.bytes) }
        }
    }
}

impl Drop for PinnedHostBuf {
    fn drop(&mut self) {
        let mut freed_ok = true;
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was allocated by `cuMemHostAlloc` and is owned exclusively by
            // `self`. `mem_free_host_ensuring_ctx` guarantees a current CUDA context even if `Drop`
            // runs on an arbitrary Tokio/worker thread.
            if let Err(err) = unsafe {
                self.driver.mem_free_host_ensuring_ctx(
                    self.ptr.cast(),
                    self.owner_device,
                    self.owner_context,
                )
            } {
                freed_ok = false;
                tracing::error!(
                    bytes = self.bytes,
                    device = ?self.owner_device,
                    error = %err,
                    "cuMemFreeHost failed in PinnedHostBuf::drop; retaining budget charge to avoid accounting underflow"
                );
            }
            self.ptr = std::ptr::null_mut();
        }
        // Release the budget reservation strictly AFTER `cuMemFreeHost` succeeds so kernel pinned
        // RAM is actually returned before another loader can claim the credited bytes. If
        // `cuMemFreeHost` failed, keep the leaked bytes charged in `GlobalPinnedHostBudget`.
        if freed_ok {
            self.budget_reservation = None;
        } else if let Some(res) = self.budget_reservation.take() {
            std::mem::forget(res);
        }
    }
}

pub struct RegisteredHostSlab {
    driver: Option<Arc<CudaDriver>>, ptr: *const u8, len: usize, registered: bool,
    owner_device: Option<CuDevice>, owner_context: CuContext,
    _owner: Arc<dyn AsRef<[u8]> + Send + Sync>,
}
pub type RegisteredHostSlice = RegisteredHostSlab;
// SAFETY: Portable read-only registered host mapping is readable from any thread/CUDA context.
unsafe impl Send for RegisteredHostSlab {}
// SAFETY: Exposes immutable `&[u8]` only; underlying `_owner` is `Send + Sync`.
unsafe impl Sync for RegisteredHostSlab {}

impl RegisteredHostSlab {
    pub fn register_or_fallback(driver: Option<Arc<CudaDriver>>, owner: Arc<dyn AsRef<[u8]> + Send + Sync>) -> Self {
        let (ptr, len) = ((*owner).as_ref().as_ptr(), (*owner).as_ref().len());
        let (mut registered, mut owner_device, mut owner_context) = (false, None, std::ptr::null_mut());
        if let Some(ref drv) = driver && len > 0 {
            if let Some(ctx) = drv.current_context() {
                (owner_device, owner_context) = (drv.current_device(), ctx);
                // SAFETY: `_owner` keeps `ptr..ptr+len` mapped until after `Drop` unregisters it.
                registered = unsafe { drv.mem_host_register_readonly(ptr.cast(), len) }.unwrap_or(false);
            } else if let Ok(dev) = drv.device_get(0) && let Ok(ret) = drv.device_primary_ctx_retain(dev) {
                (owner_device, owner_context) = (Some(dev), ret);
                // SAFETY: `ret` is live for `dev` until `device_primary_ctx_release(dev)` below.
                if let Ok(_p) = unsafe { drv.ctx_push_current(ret) } {
                    // SAFETY: `_owner` keeps `ptr..ptr+len` mapped until after `Drop` unregisters it.
                    registered = unsafe { drv.mem_host_register_readonly(ptr.cast(), len) }.unwrap_or(false);
                }
                // SAFETY: Balances `device_primary_ctx_retain(dev)`.
                let _ = unsafe { drv.device_primary_ctx_release(dev) };
            }
        }
        Self { driver, ptr, len, registered, owner_device, owner_context, _owner: owner }
    }
    #[inline] pub fn as_ptr(&self) -> *const u8 { self.ptr }
    #[inline] pub fn len(&self) -> usize { self.len }
    #[inline] pub fn is_empty(&self) -> bool { self.len == 0 }
    #[inline] pub fn is_cuda_registered(&self) -> bool { self.registered }
    #[inline] pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `_owner` keeps `self.ptr..self.ptr + self.len` validly mapped while `self` lives.
        if self.len == 0 { &[] } else { unsafe { std::slice::from_raw_parts(self.ptr, self.len) } }
    }
}
impl AsRef<[u8]> for RegisteredHostSlab { #[inline] fn as_ref(&self) -> &[u8] { self.as_slice() } }
impl Drop for RegisteredHostSlab {
    fn drop(&mut self) {
        if self.registered && let Some(ref drv) = self.driver {
            // SAFETY: Registered by `Self::register_or_fallback`; `_owner` is still alive.
            if let Err(err) = unsafe { drv.mem_host_unregister_ensuring_ctx(self.ptr.cast(), self.owner_device, self.owner_context) } {
                tracing::warn!(len = self.len, error = %err, "cuMemHostUnregister failed on drop");
            }
            self.registered = false;
        }
    }
}

/// Crate-internal RAII owner for an uninitialized `cuMemHostAlloc` allocation whose bytes are
/// immediately overwritten (e.g. by `cuMemcpyDtoHAsync_v2`, `pread`, or `copy_from_slice`),
/// avoiding hundreds of MiB of wasted `write_bytes(0)` zeroing (`RS-9`).
///
/// Never exposes `&[u8]`/`&mut [u8]`; converted into a fully initialized [`PinnedHostBuf`] ONLY
/// after every byte in `[0..bytes)` has been written (via [`Self::copy_from_slice_and_init`] or
/// [`Self::assume_initialized`]).
pub(crate) struct RawUninitPinnedHostBuf {
    driver: Arc<CudaDriver>,
    ptr: *mut u8,
    bytes: usize,
    owner_device: Option<CuDevice>,
    owner_context: CuContext,
    budget_reservation: Option<crate::raw_weights::PinnedHostReservation>,
}

// SAFETY: Page-locked host memory allocated with `CU_MEMHOSTALLOC_PORTABLE` is safely accessible
// from any host thread; `owner_context` is only used for balanced ctx push/pop on `Drop`.
unsafe impl Send for RawUninitPinnedHostBuf {}

/// Linear proof that `len` disjoint bytes of an [`UninitByteSlice`] have been fully initialized.
///
/// Can only be produced by [`UninitByteSlice::zero`], [`UninitByteSlice::copy_from`],
/// [`UninitByteSlice::read_exact_at`], or [`Self::combine`], guaranteeing soundness of
/// [`RawUninitPinnedHostBuf::try_init_proven`] with zero `unsafe` in callers (`RS-9`).
#[must_use]
pub(crate) struct InitProof {
    len: usize,
}

impl InitProof {
    #[inline]
    pub(crate) fn empty() -> Self {
        Self { len: 0 }
    }

    #[inline]
    pub(crate) fn combine(self, other: Self) -> Self {
        Self {
            len: self.len + other.len,
        }
    }
}

/// Linear, non-overlapping mutable view over uninitialized bytes inside a [`RawUninitPinnedHostBuf`].
pub(crate) struct UninitByteSlice<'a>(&'a mut [std::mem::MaybeUninit<u8>]);

impl<'a> UninitByteSlice<'a> {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[inline]
    pub(crate) fn split_at(self, mid: usize) -> (Self, Self) {
        let (left, right) = self.0.split_at_mut(mid);
        (Self(left), Self(right))
    }

    /// Zero-initialize every byte of `self` and return proof of initialization.
    #[inline]
    pub(crate) fn zero(self) -> InitProof {
        let len = self.0.len();
        if len > 0 {
            // SAFETY: `self.0` is uniquely owned and `MaybeUninit<u8>` has size 1, align 1.
            unsafe {
                std::ptr::write_bytes(self.0.as_mut_ptr().cast::<u8>(), 0, len);
            }
        }
        InitProof { len }
    }

    /// Copy `src` (which MUST equal `self.len()`) into `self` and return proof of initialization.
    #[inline]
    pub(crate) fn copy_from(self, src: &[u8]) -> InitProof {
        assert_eq!(
            self.0.len(),
            src.len(),
            "UninitByteSlice::copy_from length mismatch"
        );
        let len = src.len();
        if len > 0 {
            // SAFETY: `src` and `self.0` are valid non-overlapping slices of length `len`.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), self.0.as_mut_ptr().cast::<u8>(), len);
            }
        }
        InitProof { len }
    }

    /// Read exact `self.len()` bytes from `file` at `offset` directly into uninitialized memory
    /// (via `pread` on 64-bit Linux — zero pre-zeroing!) and return proof of initialization.
    pub(crate) fn read_exact_at(
        self,
        file: &std::fs::File,
        offset: u64,
    ) -> std::io::Result<InitProof> {
        let len = self.0.len();
        if len == 0 {
            return Ok(InitProof { len: 0 });
        }
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        {
            use std::os::fd::AsRawFd;
            unsafe extern "C" {
                fn pread(
                    fd: std::ffi::c_int,
                    buf: *mut std::ffi::c_void,
                    count: usize,
                    offset: i64,
                ) -> isize;
            }
            let fd = file.as_raw_fd();
            let mut ptr = self.0.as_mut_ptr().cast::<u8>();
            let mut remaining = len;
            let mut cur_off = offset;
            while remaining > 0 {
                let off = i64::try_from(cur_off).map_err(|_| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        "file read offset exceeds i64",
                    )
                })?;
                // SAFETY: `ptr` points to `remaining` writable bytes inside `self.0`; `fd` is live.
                let n = unsafe { pread(fd, ptr.cast(), remaining, off) };
                if n < 0 {
                    let err = std::io::Error::last_os_error();
                    if err.kind() == std::io::ErrorKind::Interrupted {
                        continue;
                    }
                    return Err(err);
                }
                if n == 0 {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "failed to fill whole buffer",
                    ));
                }
                let n = n as usize;
                // SAFETY: `pread` wrote `n <= remaining` bytes within `self.0`.
                ptr = unsafe { ptr.add(n) };
                remaining -= n;
                cur_off = cur_off.checked_add(n as u64).ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        "file read offset overflow",
                    )
                })?;
            }
            Ok(InitProof { len })
        }
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        {
            // SAFETY: Zeroing initializes every byte before forming `&mut [u8]` on non-Linux hosts.
            unsafe {
                std::ptr::write_bytes(self.0.as_mut_ptr().cast::<u8>(), 0, len);
                let init = std::slice::from_raw_parts_mut(self.0.as_mut_ptr().cast::<u8>(), len);
                #[cfg(unix)]
                {
                    use std::os::unix::fs::FileExt;
                    file.read_exact_at(init, offset)?;
                }
                #[cfg(windows)]
                {
                    use std::os::windows::fs::FileExt;
                    let mut rem = init;
                    let mut cur = offset;
                    while !rem.is_empty() {
                        let n = file.seek_read(rem, cur)?;
                        if n == 0 {
                            return Err(std::io::Error::new(
                                std::io::ErrorKind::UnexpectedEof,
                                "failed to fill whole buffer",
                            ));
                        }
                        rem = &mut rem[n..];
                        cur += n as u64;
                    }
                }
                #[cfg(not(any(unix, windows)))]
                {
                    use std::io::{Read, Seek, SeekFrom};
                    let mut f = file.try_clone()?;
                    f.seek(SeekFrom::Start(offset))?;
                    f.read_exact(init)?;
                }
            }
            Ok(InitProof { len })
        }
    }
}

impl RawUninitPinnedHostBuf {
    /// Atomically reserve `bytes` from `budget` AND the cross-process host ledger (`RS-10`) and
    /// allocate portable page-locked host memory WITHOUT zero-initializing the payload (`RS-9`).
    pub(crate) fn try_alloc_budgeted(
        driver: Arc<CudaDriver>,
        bytes: usize,
        budget: &Arc<crate::raw_weights::GlobalPinnedHostBudget>,
    ) -> Result<Option<Self>> {
        let Some((reservation, _host_pin)) = budget.try_reserve_live_for_alloc(bytes) else {
            return Ok(None);
        };
        let owner_device = driver.current_device();
        let owner_context = driver.current_context().unwrap_or(std::ptr::null_mut());
        let ptr = match driver.mem_host_alloc(bytes, CU_MEMHOSTALLOC_PORTABLE) {
            Ok(raw) => raw.cast::<u8>(),
            Err(err) => {
                tracing::debug!(
                    bytes,
                    error = %err,
                    "cuMemHostAlloc declined for uninit pinned buf; falling back"
                );
                return Ok(None);
            }
        };
        Ok(Some(Self {
            driver,
            ptr,
            bytes,
            owner_device,
            owner_context,
            budget_reservation: Some(reservation),
        }))
    }

    /// Initialize every byte of `self` via disjoint linear [`UninitByteSlice`] operations and
    /// convert into a [`PinnedHostBuf`] once `InitProof` proves all `self.bytes` bytes were written.
    pub(crate) fn try_init_proven<T, E>(
        self,
        fill: impl FnOnce(UninitByteSlice<'_>) -> std::result::Result<(T, InitProof), E>,
    ) -> std::result::Result<(PinnedHostBuf, T), E> {
        let slice = if self.bytes == 0 {
            &mut []
        } else {
            // SAFETY: `self.ptr` owns `self.bytes` writable bytes allocated by `cuMemHostAlloc`.
            unsafe {
                std::slice::from_raw_parts_mut(
                    self.ptr.cast::<std::mem::MaybeUninit<u8>>(),
                    self.bytes,
                )
            }
        };
        let (val, proof) = fill(UninitByteSlice(slice))?;
        assert_eq!(
            proof.len, self.bytes,
            "InitProof must cover all {} bytes of RawUninitPinnedHostBuf (got {})",
            self.bytes, proof.len
        );
        // SAFETY: `InitProof` linearly proves every disjoint byte in `[0..self.bytes)` was written.
        let pinned = unsafe { self.assume_initialized() };
        Ok((pinned, val))
    }

    /// Copy `src` into `[0..src.len())`, zero any trailing padding bytes `[src.len()..self.bytes)`,
    /// and convert into a fully initialized [`PinnedHostBuf`] with zero wasted full-buffer zeroing.
    pub(crate) fn copy_from_slice_and_init(self, src: &[u8]) -> Result<PinnedHostBuf> {
        if src.len() > self.bytes {
            return Err(Error::Weights(format!(
                "source slice {} B exceeds uninit pinned buffer {} B",
                src.len(),
                self.bytes
            )));
        }
        if !src.is_empty() {
            // SAFETY: `src` and `self.ptr` are non-overlapping valid allocations of at least `src.len()` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr, src.len());
            }
        }
        if src.len() < self.bytes {
            // SAFETY: `[src.len()..self.bytes)` is in-bounds of `self.ptr`.
            unsafe {
                std::ptr::write_bytes(self.ptr.add(src.len()), 0, self.bytes - src.len());
            }
        }
        // SAFETY: Every byte in `[0..self.bytes)` has been initialized above.
        Ok(unsafe { self.assume_initialized() })
    }

    /// Convert into an initialized [`PinnedHostBuf`] after the caller has written every byte in
    /// `[0..self.bytes)` (via DMA, `pread`, or `MaybeUninit` writes + gap zeroing).
    unsafe fn assume_initialized(mut self) -> PinnedHostBuf {
        let ptr = self.ptr;
        self.ptr = std::ptr::null_mut();
        let bytes = self.bytes;
        let driver = Arc::clone(&self.driver);
        let owner_device = self.owner_device;
        let owner_context = self.owner_context;
        let budget_reservation = self.budget_reservation.take();
        PinnedHostBuf {
            driver,
            ptr,
            bytes,
            owner_device,
            owner_context,
            budget_reservation,
        }
    }
}

impl Drop for RawUninitPinnedHostBuf {
    fn drop(&mut self) {
        let mut freed_ok = true;
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was allocated by `cuMemHostAlloc` and `PinnedDtoHBatch::drop`
            // guarantees the owning stream is synchronized before any pending item drops.
            if let Err(err) = unsafe {
                self.driver.mem_free_host_ensuring_ctx(
                    self.ptr.cast(),
                    self.owner_device,
                    self.owner_context,
                )
            } {
                freed_ok = false;
                tracing::error!(
                    bytes = self.bytes,
                    device = ?self.owner_device,
                    error = %err,
                    "cuMemFreeHost failed in RawUninitPinnedHostBuf::drop; retaining budget charge"
                );
            }
            self.ptr = std::ptr::null_mut();
        }
        if freed_ok {
            self.budget_reservation = None;
        } else if let Some(res) = self.budget_reservation.take() {
            std::mem::forget(res);
        }
    }
}

/// Safe crate-internal batched D2H transfer helper into budgeted page-locked [`PinnedHostBuf`]s on
/// a single `StreamHandle`, used by `Engine::reclaim_own_vmm_weights` to capture resident GPU VMM
/// weight regions into pinned host RAM before `varena::reclaim_regions` with ONE
/// `cuStreamSynchronize` across the batch and ZERO `unsafe` in callers.
///
/// Guarantees `cuStreamSynchronize` runs BEFORE any destination buffer or residency pin `G` is
/// dropped (even on error or unwind), and never exposes uninitialized bytes.
pub(crate) struct PinnedDtoHBatch<G> {
    driver: Arc<CudaDriver>,
    stream: StreamHandle,
    items: Vec<(RawUninitPinnedHostBuf, G)>,
    in_flight: bool,
}

impl<G> PinnedDtoHBatch<G> {
    pub(crate) fn new(driver: Arc<CudaDriver>, stream: StreamHandle) -> Self {
        Self {
            driver,
            stream,
            items: Vec::new(),
            in_flight: false,
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Reserve `bytes` from `budget` (checking live host-RAM admission safety floor), allocate
    /// page-locked host memory (`cuMemHostAlloc`), and enqueue `cuMemcpyDtoHAsync_v2` from
    /// `src_device` onto `self.stream`.
    ///
    /// Returns `Ok(true)` if enqueued, `Ok(false)` if budget/host-RAM admission or `cuMemHostAlloc`
    /// declined (calling `drop(guard)` cleanly with zero error), or `Err` on CUDA copy failure.
    pub(crate) fn alloc_and_enqueue_budgeted(
        &mut self,
        src_device: CuDevicePtr,
        bytes: usize,
        budget: &Arc<crate::raw_weights::GlobalPinnedHostBudget>,
        guard: G,
    ) -> Result<bool> {
        if bytes == 0 || src_device == 0 || self.stream.raw().is_null() {
            return Ok(false);
        }
        let Some(raw) =
            RawUninitPinnedHostBuf::try_alloc_budgeted(Arc::clone(&self.driver), bytes, budget)?
        else {
            return Ok(false);
        };
        // Pre-reserve Vec capacity BEFORE enqueueing async DMA so `self.items.push` cannot
        // allocate or unwind while a GPU transfer into `raw.ptr` is in flight.
        self.items.reserve(1);
        // SAFETY: `raw.ptr` is a live `bytes`-byte portable pinned host buffer, `src_device` is
        // pinned resident in GPU memory by `guard`, and `self.stream` is a live CUDA stream on the
        // current context. On success `self.items` retains both `raw` and `guard` until
        // `synchronize_stream` completes in `finish()` or `Drop`.
        unsafe {
            self.driver
                .memcpy_dtoh_async(raw.ptr.cast(), src_device, bytes, self.stream.raw())?;
        }
        self.in_flight = true;
        self.items.push((raw, guard));
        Ok(true)
    }

    /// Synchronize `self.stream` ONCE across all queued D2H copies and return the fully
    /// initialized `(PinnedHostBuf, guard)` pairs.
    pub(crate) fn finish(mut self) -> Result<Vec<(PinnedHostBuf, G)>> {
        if self.items.is_empty() {
            self.in_flight = false;
            return Ok(Vec::new());
        }
        let sync_res = self.driver.synchronize_stream(self.stream);
        self.in_flight = false;
        sync_res?;
        let items = std::mem::take(&mut self.items);
        let mut out = Vec::with_capacity(items.len());
        for (raw, guard) in items {
            // SAFETY: `synchronize_stream` succeeded, so `cuMemcpyDtoHAsync_v2` has written all
            // `raw.bytes` bytes into `raw.ptr`.
            let buf = unsafe { raw.assume_initialized() };
            out.push((buf, guard));
        }
        Ok(out)
    }
}

impl<G> Drop for PinnedDtoHBatch<G> {
    fn drop(&mut self) {
        if self.in_flight {
            let _ = self.driver.synchronize_stream(self.stream);
            self.in_flight = false;
        }
        // `self.items` drops after this block with `self.stream` guaranteed quiescent.
    }
}

/// RAII non-blocking CUDA stream (`CU_STREAM_NON_BLOCKING`) for overlapping multi-GPU
/// Ulysses communication with attention compute on a separate stream without `unsafe` in callers.
pub struct OwnedStream {
    driver: Arc<CudaDriver>,
    context: ContextHandle,
    device: CuDevice,
    stream: CuStream,
}

// SAFETY: `CUstream` is an opaque CUDA driver handle owned exclusively by `OwnedStream`;
// `ContextHandle` is `Send + Sync` and pushed/popped on drop.
unsafe impl Send for OwnedStream {}

impl OwnedStream {
    pub fn new(driver: Arc<CudaDriver>, context: ContextHandle, device: CuDevice) -> Result<Self> {
        let stream = {
            let _ctx = driver.push_context(context)?;
            driver.stream_create(CU_STREAM_NON_BLOCKING)?
        };
        Ok(Self {
            driver,
            context,
            device,
            stream,
        })
    }

    pub fn new_high_priority(
        driver: Arc<CudaDriver>,
        context: ContextHandle,
        device: CuDevice,
    ) -> Result<Self> {
        let stream = {
            let _ctx = driver.push_context(context)?;
            driver.stream_create_high_priority(CU_STREAM_NON_BLOCKING)?
        };
        Ok(Self {
            driver,
            context,
            device,
            stream,
        })
    }

    #[inline]
    pub fn handle(&self) -> StreamHandle {
        StreamHandle(self.stream)
    }

    pub fn synchronize(&self) -> Result<()> {
        let _ctx = self.driver.push_context(self.context)?;
        // SAFETY: `self.stream` is a live `CUstream` owned by `self` on `self.context`.
        unsafe { self.driver.stream_synchronize(self.stream) }
    }
}

impl Drop for OwnedStream {
    fn drop(&mut self) {
        if !self.stream.is_null() {
            let _ctx = self.driver.push_context(self.context).ok();
            // Drain in-flight GPU work on `self.stream` BEFORE retiring so `retire_stream` never
            // fails with `Error::Busy` and leaves a destroyed `CUstream` in `varena`'s fence
            // table (`cr-394`).
            // SAFETY: `self.stream` is a live `CUstream` owned exclusively by `self`.
            let _ = unsafe { self.driver.stream_synchronize(self.stream) };
            if let Some(mgr) = varena::GpuMemoryManager::get(self.device) {
                let _ = mgr.trim_fast();
            }
            // SAFETY: `self.stream` is quiescent and owned exclusively by `self` on `self.context`.
            let _ = unsafe { self.driver.stream_destroy(self.stream) };
            self.stream = std::ptr::null_mut();
        }
    }
}

/// RAII lightweight CUDA synchronization event (`CU_EVENT_DISABLE_TIMING`) for zero-host-stall
/// cross-stream GPU ordering (`cuEventRecord` + `cuStreamWaitEvent`).
pub struct SyncEvent {
    driver: Arc<CudaDriver>,
    context: ContextHandle,
    event: CuEvent,
}

// SAFETY: `CUevent` is an opaque CUDA driver handle owned exclusively by `SyncEvent`;
// `ContextHandle` is `Send + Sync` and pushed/popped on drop.
unsafe impl Send for SyncEvent {}

impl SyncEvent {
    pub fn new(driver: Arc<CudaDriver>, context: ContextHandle) -> Result<Self> {
        let event = {
            let _ctx = driver.push_context(context)?;
            driver.event_create(CU_EVENT_DISABLE_TIMING)?
        };
        Ok(Self {
            driver,
            context,
            event,
        })
    }

    /// Record this event on `stream`.
    pub fn record(&self, stream: StreamHandle) -> Result<()> {
        // SAFETY: `self.event` is owned by `self` and `stream` belongs to the active context.
        unsafe { self.driver.event_record(self.event, stream.raw()) }
    }

    /// Order `stream` behind the most recent `record` of this event on the GPU.
    pub fn wait_on(&self, stream: StreamHandle) -> Result<()> {
        // SAFETY: `self.event` is owned by `self` and `stream` belongs to the active context.
        unsafe { self.driver.stream_wait_event(stream.raw(), self.event) }
    }

    /// Block the calling host thread until the most recent `record` of this event completes.
    pub fn synchronize(&self) -> Result<()> {
        // SAFETY: `self.event` is owned by `self` and valid until `Drop`.
        unsafe { self.driver.event_synchronize(self.event) }
    }
}

impl Drop for SyncEvent {
    fn drop(&mut self) {
        if !self.event.is_null() {
            let _ctx = self.driver.push_context(self.context).ok();
            // SAFETY: `self.event` is owned exclusively by `self` on `self.context`.
            let _ = unsafe { self.driver.event_destroy(self.event) };
            self.event = std::ptr::null_mut();
        }
    }
}

/// RAII CUDA timing event (`CU_EVENT_DEFAULT`) for accurate GPU kernel/block/step measurements.
pub struct TimingEvent {
    driver: Arc<CudaDriver>,
    event: CuEvent,
}

impl TimingEvent {
    pub fn new(driver: Arc<CudaDriver>) -> Result<Self> {
        let event = driver.event_create(CU_EVENT_DEFAULT)?;
        Ok(Self { driver, event })
    }

    pub fn record(&self, stream: StreamHandle) -> Result<()> {
        // SAFETY: `self.event` is owned by `self` and `stream` belongs to the active context.
        unsafe { self.driver.event_record(self.event, stream.raw()) }
    }

    pub fn synchronize(&self) -> Result<()> {
        // SAFETY: `self.event` is a live `CUevent`.
        unsafe { self.driver.event_synchronize(self.event) }
    }

    pub fn elapsed_ms_since(&self, start: &TimingEvent) -> Result<f32> {
        // SAFETY: Caller has synchronized `self` after recording both events.
        unsafe { self.driver.event_elapsed_ms(start.event, self.event) }
    }
}

impl Drop for TimingEvent {
    fn drop(&mut self) {
        if !self.event.is_null() {
            // SAFETY: `self.event` is owned exclusively by `self`.
            let _ = unsafe { self.driver.event_destroy(self.event) };
            self.event = std::ptr::null_mut();
        }
    }
}

/// Owns a retained device primary CUDA context, two non-blocking CUDA streams
/// (`compute_stream` + `copy_stream`), synchronization events, and instantiated per-block
/// `CUgraphExec` handles for zero-overhead `cuGraphLaunch` replay.
pub struct CudaBlockGraphRuntime {
    driver: Arc<CudaDriver>,
    device: CuDevice,
    context: CuContext,
    compute_stream: CuStream,
    copy_stream: CuStream,
    copy_done_events: Vec<CuEvent>,
    compute_done_events: Vec<CuEvent>,
    block_graphs: Vec<Option<CuGraphExec>>,
}

// SAFETY: `CudaBlockGraphRuntime` owns its retained CUDA primary context, non-blocking streams,
// events, and `CUgraphExec` handles exclusively; CUDA driver handles are safe to transfer across
// threads (and serialized via `Mutex` when shared).
unsafe impl Send for CudaBlockGraphRuntime {}

impl CudaBlockGraphRuntime {
    /// Initialize the runtime on CUDA device `0`, retaining and activating its primary context.
    pub fn new(block_count: usize) -> Result<Self> {
        Self::new_on_device(0, block_count)
    }

    /// Initialize the runtime on `device_ordinal`, retaining and activating its primary context.
    pub fn new_on_device(device_ordinal: c_int, block_count: usize) -> Result<Self> {
        Self::new_on_device_inner(device_ordinal, block_count, false)
    }

    /// Initialize the runtime on `device_ordinal` using a scoped `cuCtxPushCurrent` /
    /// `cuCtxPopCurrent` guard so the calling thread's active CUDA context is preserved.
    ///
    /// Use this for temporary VRAM probes, graph mempool trims, and background prewarm helpers
    /// on multi-GPU daemons so probing one GPU never clobbers another lane's CUDA context
    /// (`cr-394`).
    pub fn new_on_device_scoped(device_ordinal: c_int, block_count: usize) -> Result<Self> {
        Self::new_on_device_inner(device_ordinal, block_count, true)
    }

    fn new_on_device_inner(
        device_ordinal: c_int,
        block_count: usize,
        preserve_caller_ctx: bool,
    ) -> Result<Self> {
        let driver = Arc::new(CudaDriver::load()?);
        let device = driver.device_get(device_ordinal)?;
        let context = driver.device_primary_ctx_retain(device)?;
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
        {
            let _ctx_guard = if preserve_caller_ctx {
                // SAFETY: `runtime.context` was just retained for `runtime.device`; guard pops before return.
                Some(unsafe { runtime.driver.ctx_push_current(runtime.context) }?)
            } else {
                // SAFETY: `runtime.context` was just retained for `runtime.device`.
                unsafe { runtime.driver.ctx_set_current(runtime.context) }?;
                None
            };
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
        }
        Ok(runtime)
    }

    pub fn device(&self) -> CuDevice {
        self.device
    }

    pub fn context(&self) -> CuContext {
        self.context
    }

    pub fn context_handle(&self) -> ContextHandle {
        ContextHandle(self.context)
    }

    pub fn compute_stream(&self) -> CuStream {
        self.compute_stream
    }

    pub fn copy_stream(&self) -> CuStream {
        self.copy_stream
    }

    pub fn compute_stream_handle(&self) -> StreamHandle {
        StreamHandle(self.compute_stream)
    }

    pub fn copy_stream_handle(&self) -> StreamHandle {
        StreamHandle(self.copy_stream)
    }

    pub fn driver(&self) -> &CudaDriver {
        &self.driver
    }

    pub fn driver_arc(&self) -> Arc<CudaDriver> {
        Arc::clone(&self.driver)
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

    /// Allocate a RAII device buffer bound to this runtime's device and compute stream.
    pub fn alloc_buf(&self, bytes: usize) -> Result<DeviceBuf> {
        DeviceBuf::alloc_on_stream(
            Arc::clone(&self.driver),
            self.device,
            bytes,
            self.compute_stream_handle(),
        )
    }

    /// Allocate a RAII page-locked host buffer bound to this runtime's CUDA driver.
    pub fn alloc_pinned_host(&self, bytes: usize) -> Result<PinnedHostBuf> {
        PinnedHostBuf::alloc(Arc::clone(&self.driver), bytes)
    }

    /// Allocate a zeroed RAII page-locked host buffer bound to this runtime's CUDA driver.
    pub fn alloc_pinned_host_zeroed(&self, bytes: usize) -> Result<PinnedHostBuf> {
        PinnedHostBuf::alloc_zeroed(Arc::clone(&self.driver), bytes)
    }

    /// Allocate a zeroed RAII page-locked host buffer bounded by the process-wide
    /// [`crate::raw_weights::global_pinned_host_budget`], returning `Ok(None)` when capped.
    pub fn try_alloc_pinned_host_zeroed_budgeted(
        &self,
        bytes: usize,
    ) -> Result<Option<PinnedHostBuf>> {
        self.try_alloc_pinned_host_zeroed_with_budget(
            bytes,
            crate::raw_weights::global_pinned_host_budget(),
        )
    }

    /// Allocate a zeroed RAII page-locked host buffer bounded by `budget`, returning `Ok(None)`
    /// when `budget` cannot accommodate `bytes`.
    pub fn try_alloc_pinned_host_zeroed_with_budget(
        &self,
        bytes: usize,
        budget: &Arc<crate::raw_weights::GlobalPinnedHostBudget>,
    ) -> Result<Option<PinnedHostBuf>> {
        PinnedHostBuf::try_alloc_zeroed_budgeted(Arc::clone(&self.driver), bytes, budget)
    }

    /// Fallibly allocate an uninitialized budgeted page-locked host buffer (`RS-9`) whose caller
    /// immediately overwrites every byte before exposing `&[u8]`.
    pub(crate) fn try_alloc_pinned_host_uninit_budgeted(
        &self,
        bytes: usize,
    ) -> Result<Option<RawUninitPinnedHostBuf>> {
        self.make_current()?;
        RawUninitPinnedHostBuf::try_alloc_budgeted(
            Arc::clone(&self.driver),
            bytes,
            crate::raw_weights::global_pinned_host_budget(),
        )
    }

    /// Create a timing-enabled CUDA event bound to this runtime's driver.
    pub fn timing_event(&self) -> Result<TimingEvent> {
        TimingEvent::new(Arc::clone(&self.driver))
    }

    /// Create a dedicated non-blocking CUDA stream bound to this runtime's primary CUDA context.
    pub fn create_non_blocking_stream(&self) -> Result<OwnedStream> {
        self.make_current()?;
        OwnedStream::new(
            Arc::clone(&self.driver),
            ContextHandle(self.context),
            self.device,
        )
    }

    /// Create a dedicated high-priority non-blocking CUDA stream bound to this runtime's primary
    /// CUDA context (used by Ulysses NCCL `comm_stream` to overlap with compute cleanly; `UL-4`).
    pub fn create_high_priority_non_blocking_stream(&self) -> Result<OwnedStream> {
        self.make_current()?;
        OwnedStream::new_high_priority(
            Arc::clone(&self.driver),
            ContextHandle(self.context),
            self.device,
        )
    }

    /// Create a lightweight non-timing CUDA event bound to this runtime's primary CUDA context.
    pub fn create_sync_event(&self) -> Result<SyncEvent> {
        self.make_current()?;
        SyncEvent::new(Arc::clone(&self.driver), ContextHandle(self.context))
    }

    /// Query `(free_bytes, total_bytes)` on this runtime's device, preserving the caller's context.
    pub fn mem_info(&self) -> Result<(usize, usize)> {
        // SAFETY: `self.context` is the live retained primary context owned by `self`.
        let _ctx = unsafe { self.driver.ctx_push_current(self.context) }?;
        self.driver.mem_info()
    }

    /// Query CUDA SM compute capability (`major * 10 + minor`) for `device_ordinal`
    /// without creating or retaining a primary CUDA context (safe before `varena::activate`).
    pub fn query_device_sm_code(device_ordinal: c_int) -> Result<u32> {
        let driver = CudaDriver::load()?;
        let device = driver.device_get(device_ordinal)?;
        let (major, minor) = driver.device_compute_capability(device)?;
        Ok((major * 10 + minor) as u32)
    }

    /// Query total device memory in bytes (`cuDeviceTotalMem_v2`) for `device_ordinal`
    /// without creating or retaining a primary CUDA context (safe before `varena::activate`).
    pub fn query_device_total_mem(device_ordinal: c_int) -> Result<u64> {
        let driver = CudaDriver::load()?;
        let device = driver.device_get(device_ordinal)?;
        driver.device_total_mem(device)
    }

    /// Query compute capability as `major * 10 + minor` (e.g. `89` for RTX 4090).
    pub fn sm_code(&self) -> Result<u32> {
        let (major, minor) = self.driver.device_compute_capability(self.device)?;
        Ok((major * 10 + minor) as u32)
    }

    /// Query streaming multiprocessor (SM) count for this device.
    pub fn sm_count(&self) -> Result<i32> {
        self.driver.device_multiprocessor_count(self.device)
    }

    /// Bind this runtime's primary CUDA context as current on the calling thread.
    pub fn make_current(&self) -> Result<()> {
        // SAFETY: `self.context` is the live retained primary context owned by `self`.
        unsafe { self.driver.ctx_set_current(self.context) }
    }

    /// Record `copy_done_events[block]` on `copy_stream`.
    pub fn record_copy_done(&self, block: usize) -> Result<()> {
        let ev = self
            .copy_done_event(block)
            .ok_or_else(|| Error::Schedule(format!("copy_done_event out of range: {block}")))?;
        // SAFETY: `ev` and `copy_stream` are live handles owned by `self`.
        unsafe { self.driver.event_record(ev, self.copy_stream) }
    }

    /// Order `compute_stream` behind `copy_done_events[block]` on the GPU.
    pub fn wait_copy_done_on_compute(&self, block: usize) -> Result<()> {
        let ev = self
            .copy_done_event(block)
            .ok_or_else(|| Error::Schedule(format!("copy_done_event out of range: {block}")))?;
        // SAFETY: `ev` and `compute_stream` are live handles owned by `self`.
        unsafe { self.driver.stream_wait_event(self.compute_stream, ev) }
    }

    /// Record `compute_done_events[block]` on `compute_stream`.
    pub fn record_compute_done(&self, block: usize) -> Result<()> {
        let ev = self
            .compute_done_event(block)
            .ok_or_else(|| Error::Schedule(format!("compute_done_event out of range: {block}")))?;
        // SAFETY: `ev` and `compute_stream` are live handles owned by `self`.
        unsafe { self.driver.event_record(ev, self.compute_stream) }
    }

    /// Query whether `copy_done_events[block]` has already completed on the GPU.
    pub fn is_copy_done(&self, block: usize) -> Result<bool> {
        let ev = self
            .copy_done_event(block)
            .ok_or_else(|| Error::Schedule(format!("copy_done_event out of range: {block}")))?;
        // SAFETY: `ev` is a live `CUevent` owned by `self`.
        unsafe { self.driver.event_query(ev) }
    }

    /// Synchronize `compute_stream`.
    pub fn sync_compute(&self) -> Result<()> {
        // SAFETY: `self.compute_stream` is a live stream owned by `self`.
        unsafe { self.driver.stream_synchronize(self.compute_stream) }
    }

    /// Synchronize `copy_stream`.
    pub fn sync_copy(&self) -> Result<()> {
        // SAFETY: `self.copy_stream` is a live stream owned by `self`.
        unsafe { self.driver.stream_synchronize(self.copy_stream) }
    }

    /// Device-to-device async copy on `compute_stream` (capturable inside a CUDA graph).
    pub fn dtod_on_compute(&self, dst: CuDevicePtr, src: CuDevicePtr, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        if dst == 0 || src == 0 {
            return Err(Error::Kernel("null device pointer in dtod_on_compute".into()));
        }
        // SAFETY: Non-null device addresses supplied by owned `DeviceBuf` / pinned `varena::Region`.
        unsafe {
            self.driver
                .memcpy_dtod_async(dst, src, bytes, self.compute_stream)
        }
    }

    /// Strided 2D device-to-device async copy on an explicit `stream` (used for pipelined
    /// multi-GPU Ulysses head-slice packing and unpacking on a dedicated comm stream).
    #[allow(clippy::too_many_arguments)]
    pub fn memcpy_2d_dtod_on_stream(
        &self,
        stream: StreamHandle,
        dst: CuDevicePtr,
        dst_pitch: usize,
        dst_x_bytes: usize,
        src: CuDevicePtr,
        src_pitch: usize,
        src_x_bytes: usize,
        width_bytes: usize,
        height: usize,
    ) -> Result<()> {
        if width_bytes == 0 || height == 0 {
            return Ok(());
        }
        if dst == 0 || src == 0 {
            return Err(Error::Kernel(
                "null device pointer in memcpy_2d_dtod_on_stream".into(),
            ));
        }
        // SAFETY: Non-null device addresses supplied by owned `DeviceBuf`s on this runtime's context.
        unsafe {
            self.driver.memcpy_2d_dtod_async(
                dst,
                dst_pitch,
                dst_x_bytes,
                src,
                src_pitch,
                src_x_bytes,
                width_bytes,
                height,
                stream.raw(),
            )
        }
    }

    /// Strided 2D device-to-device async copy on `compute_stream` (used for zero-CPU Ulysses
    /// head-slice packing and unpacking on GPU).
    #[allow(clippy::too_many_arguments)]
    pub fn memcpy_2d_dtod_on_compute(
        &self,
        dst: CuDevicePtr,
        dst_pitch: usize,
        dst_x_bytes: usize,
        src: CuDevicePtr,
        src_pitch: usize,
        src_x_bytes: usize,
        width_bytes: usize,
        height: usize,
    ) -> Result<()> {
        if width_bytes == 0 || height == 0 {
            return Ok(());
        }
        if dst == 0 || src == 0 {
            return Err(Error::Kernel(
                "null device pointer in memcpy_2d_dtod_on_compute".into(),
            ));
        }
        // SAFETY: Non-null device addresses supplied by owned `DeviceBuf`s on this runtime's context.
        unsafe {
            self.driver.memcpy_2d_dtod_async(
                dst,
                dst_pitch,
                dst_x_bytes,
                src,
                src_pitch,
                src_x_bytes,
                width_bytes,
                height,
                self.compute_stream,
            )
        }
    }

    /// Begin thread-local CUDA stream capture on `compute_stream` without holding `&mut self`
    /// across user recording code (enables breakable CUDA graphs via `StepCtx::no_graph`).
    pub(crate) fn begin_stream_capture_classified(&self) -> std::result::Result<(), (Error, bool)> {
        // SAFETY: `compute_stream` is a non-blocking stream idle before capture.
        unsafe {
            self.driver
                .stream_begin_capture_classified(self.compute_stream)
        }
    }
}

/// Safe RAII owner for a captured `CUgraph` returned by `cuStreamEndCapture` before instantiation.
///
/// Guarantees `cuGraphDestroy` always runs on drop and exposes [`Self::instantiate_with_reclaim`]
/// so `v1/engine.rs` stays 100% `unsafe`-free while dropping `varena::GlobalCaptureGuard` before
/// `cuGraphInstantiateWithParams` runs (allowing `varena::acquire_with_reclaim` to evict idle
/// stable-VA weight blocks on `CUDA_ERROR_OUT_OF_MEMORY`).
pub(crate) struct CapturedBlockGraph {
    driver: Arc<CudaDriver>,
    device: i32,
    graph: CuGraph,
}

impl CapturedBlockGraph {
    /// Instantiate this captured `CUgraph`, routing `CUDA_ERROR_OUT_OF_MEMORY` through
    /// `varena::acquire_with_reclaim` (trimming the CUDA graph mempool and evicting idle working
    /// slabs / stable-VA Belady weight blocks without touching cuDNN scratch) before retrying.
    pub(crate) fn instantiate_with_reclaim(
        self,
    ) -> std::result::Result<CuGraphExec, (Error, bool)> {
        const GRAPH_INSTANTIATE_RECLAIM_HINT: usize = 64 * 1024 * 1024;
        // SAFETY: `self.graph` is a validated non-null captured `CUgraph` owned by `self`.
        match unsafe { self.driver.graph_instantiate_classified(self.graph) } {
            Ok(exec) => Ok(exec),
            Err((Error::OutOfMemory(first_oom_msg), first_recoverable)) => {
                let mut non_oom_err: Option<(Error, bool)> = None;
                let mut last_oom: (Error, bool) =
                    (Error::OutOfMemory(first_oom_msg), first_recoverable);
                let mgr = match varena::GpuMemoryManager::open(self.device) {
                    Ok(m) => m,
                    Err(_) => return Err(last_oom),
                };
                let reclaim_res = mgr.acquire_with_reclaim(GRAPH_INSTANTIATE_RECLAIM_HINT, || {
                    // SAFETY: `self.graph` stays live until `self` drops after this call.
                    match unsafe { self.driver.graph_instantiate_classified(self.graph) } {
                        Ok(exec) => Ok(exec),
                        Err((Error::OutOfMemory(msg), rec)) => {
                            last_oom = (Error::OutOfMemory(msg), rec);
                            Err(varena::Error::OutOfMemory {
                                requested_bytes: GRAPH_INSTANTIATE_RECLAIM_HINT,
                            })
                        }
                        Err((other, rec)) => {
                            non_oom_err = Some((other, rec));
                            Err(varena::Error::Invalid(
                                "non-oom graph instantiation failure",
                            ))
                        }
                    }
                });
                match reclaim_res {
                    Ok(exec) => Ok(exec),
                    Err(_) => Err(non_oom_err.unwrap_or(last_oom)),
                }
            }
            Err(other) => Err(other),
        }
    }
}

impl Drop for CapturedBlockGraph {
    fn drop(&mut self) {
        if !self.graph.is_null() {
            // SAFETY: `self.graph` is owned exclusively by this wrapper.
            let _ = unsafe { self.driver.graph_destroy(self.graph) };
            self.graph = std::ptr::null_mut();
        }
    }
}

impl CudaBlockGraphRuntime {
    /// End an active thread-local CUDA stream capture on `compute_stream` without instantiating
    /// yet, returning an RAII [`CapturedBlockGraph`] so callers can drop
    /// `varena::GlobalCaptureGuard` before invoking `cuGraphInstantiateWithParams`.
    pub(crate) fn end_stream_capture_graph_classified(
        &self,
        block: usize,
    ) -> std::result::Result<CapturedBlockGraph, (Error, bool)> {
        if block >= self.block_graphs.len() {
            // Drain stream capture so the stream never remains stuck in capture mode.
            self.abort_stream_capture();
            return Err((
                Error::Schedule(format!(
                    "block index {block} out of range ({})",
                    self.block_graphs.len()
                )),
                false,
            ));
        }
        // SAFETY: Caller guarantees `compute_stream` is currently in capture mode.
        let graph = unsafe {
            self.driver
                .stream_end_capture_classified(self.compute_stream)
        }?;
        Ok(CapturedBlockGraph {
            driver: Arc::clone(&self.driver),
            device: self.device,
            graph,
        })
    }

    /// Store an already-instantiated `CUgraphExec` into `block_graphs[block]`, destroying any
    /// prior handle after synchronization.
    pub(crate) fn store_block_graph_exec(&mut self, block: usize, exec: CuGraphExec) {
        if let Some(old) = self.block_graphs[block].replace(exec)
            && !old.is_null()
        {
            // SAFETY: Replacing a prior instantiated graph after synchronization.
            let _ = unsafe { self.driver.graph_exec_destroy(old) };
        }
    }

    /// Destroy specific instantiated `CUgraphExec` slots (after synchronizing streams) and trim
    /// the CUDA device graph memory pool so falling back to eager never leaks captured graphs.
    pub(crate) fn destroy_block_graph_slots(&mut self, slots: &[usize]) {
        if slots.is_empty() {
            return;
        }
        let _ctx = if !self.context.is_null() {
            // SAFETY: `self.context` is the retained primary context; guard restores caller context.
            unsafe { self.driver.ctx_push_current(self.context) }.ok()
        } else {
            None
        };
        let mut synced = false;
        let mut destroyed_any = false;
        for &slot_idx in slots {
            let Some(slot) = self.block_graphs.get_mut(slot_idx) else {
                continue;
            };
            if slot.is_some() && !synced {
                if !self.compute_stream.is_null() {
                    // SAFETY: `self.compute_stream` is a live stream owned by `self`.
                    let _ = unsafe { self.driver.stream_synchronize(self.compute_stream) };
                }
                if !self.copy_stream.is_null() {
                    // SAFETY: `self.copy_stream` is a live stream owned by `self`.
                    let _ = unsafe { self.driver.stream_synchronize(self.copy_stream) };
                }
                synced = true;
            }
            if let Some(exec) = slot.take()
                && !exec.is_null()
            {
                // SAFETY: Streams are quiescent and `exec` is owned exclusively by `self`.
                let _ = unsafe { self.driver.graph_exec_destroy(exec) };
                destroyed_any = true;
            }
        }
        if destroyed_any {
            let _ = self.driver.device_graph_mem_trim(self.device);
        }
    }

    /// End an active thread-local CUDA stream capture on `compute_stream`, instantiate the
    /// captured `CUgraph`, and store the resulting `CUgraphExec` into `block_graphs[block]`.
    ///
    /// Returns `Err((error, recoverable))` where `recoverable == true` indicates a non-sticky
    /// capture or instantiation failure before any recorded kernels were launched on GPU.
    #[allow(dead_code)]
    pub(crate) fn end_and_store_block_graph_classified(
        &mut self,
        block: usize,
    ) -> std::result::Result<(), (Error, bool)> {
        let graph = self.end_stream_capture_graph_classified(block)?;
        let exec = graph.instantiate_with_reclaim()?;
        self.store_block_graph_exec(block, exec);
        Ok(())
    }

    /// Abort an active stream capture on `compute_stream` and destroy the discarded `CUgraph`.
    /// Must ONLY be called when a segment is actively open (`segment_open == true`).
    pub fn abort_stream_capture(&self) {
        // SAFETY: Caller tracks `segment_open == true`, so `compute_stream` is capturing.
        if let Ok(graph) = unsafe { self.driver.stream_end_capture(self.compute_stream) }
            && !graph.is_null()
        {
            // SAFETY: `graph` was just returned by `stream_end_capture`.
            let _ = unsafe { self.driver.graph_destroy(graph) };
        }
    }

    /// Replay the captured `CUgraphExec` for `block` on `compute_stream`.
    pub fn launch_block_graph(&self, block: usize) -> Result<()> {
        let exec = self
            .block_graph(block)
            .ok_or_else(|| Error::Schedule(format!("block graph {block} has not been captured")))?;
        // SAFETY: `exec` is owned by `self` and caller ensures block weights are resident.
        unsafe { self.driver.graph_launch(exec, self.compute_stream) }
    }

    /// Synchronize both streams and destroy all instantiated `CUgraphExec` handles early.
    ///
    /// Callers holding dynamically loaded CUDA sidecar libraries (e.g. `StrassenKernelOps`) or
    /// `CublasLt` handles MUST call this before unloading those libraries or releasing the
    /// primary CUDA context, otherwise `cuGraphExecDestroy` can dereference unloaded fatbins.
    pub fn destroy_block_graphs(&mut self) {
        let _ctx = if !self.context.is_null() {
            // SAFETY: `self.context` is the retained primary context; guard restores caller context.
            unsafe { self.driver.ctx_push_current(self.context) }.ok()
        } else {
            None
        };
        if !self.compute_stream.is_null() {
            // SAFETY: `self.compute_stream` is a live stream owned by `self`.
            let _ = unsafe { self.driver.stream_synchronize(self.compute_stream) };
        }
        if !self.copy_stream.is_null() {
            // SAFETY: `self.copy_stream` is a live stream owned by `self`.
            let _ = unsafe { self.driver.stream_synchronize(self.copy_stream) };
        }
        let mut destroyed_any = false;
        for slot in &mut self.block_graphs {
            if let Some(exec) = slot.take()
                && !exec.is_null()
            {
                // SAFETY: Streams are quiescent and `exec` is owned exclusively by `self`.
                let _ = unsafe { self.driver.graph_exec_destroy(exec) };
                destroyed_any = true;
            }
        }
        if destroyed_any {
            let _ = self.driver.device_graph_mem_trim(self.device);
        }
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
        {
            let _ctx = if !self.context.is_null() {
                // SAFETY: `self.context` was retained in `new_on_device` and has not yet been
                // released. Push/pop restores the calling thread's prior context BEFORE
                // `device_primary_ctx_release` so a released context is never left current (`cr-394`).
                unsafe { self.driver.ctx_push_current(self.context) }.ok()
            } else {
                None
            };
            if !self.compute_stream.is_null() {
                // SAFETY: `self.compute_stream` is a live stream owned by `self`.
                let _ = unsafe { self.driver.stream_synchronize(self.compute_stream) };
            }
            if !self.copy_stream.is_null() {
                // SAFETY: `self.copy_stream` is a live stream owned by `self`.
                let _ = unsafe { self.driver.stream_synchronize(self.copy_stream) };
            }
            if let Some(mgr) = varena::GpuMemoryManager::get(self.device) {
                let _ = mgr.trim_fast();
            }
            let mut destroyed_any = false;
            for slot in &mut self.block_graphs {
                if let Some(exec) = slot.take()
                    && !exec.is_null()
                {
                    // SAFETY: Streams are quiescent and `exec` is owned exclusively by `self`.
                    let _ = unsafe { self.driver.graph_exec_destroy(exec) };
                    destroyed_any = true;
                }
            }
            if destroyed_any {
                let _ = self.driver.device_graph_mem_trim(self.device);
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
        }
        if !self.context.is_null() {
            // SAFETY: Balances the single `cuDevicePrimaryCtxRetain` call in `new_on_device`.
            let _ = unsafe { self.driver.device_primary_ctx_release(self.device) };
            self.context = std::ptr::null_mut();
        }
    }
}

// ============================================================================
// cuBLASLt C-ABI constants, descriptors, heuristics, and row-major GEMM wrappers
// ============================================================================

/// NVIDIA `cudaDataType_t` numeric codes (CUDA 12/13 ABI).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CublasDataType {
    F32 = 0,
    F16 = 2,
    I8 = 3,
    Bf16 = 14,
    Fp8E4M3 = 28,
}

/// NVIDIA `cublasComputeType_t` numeric codes (CUDA 12/13 ABI).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CublasComputeType {
    F32 = 68,
    I32 = 70,
}

const CUBLAS_OP_N: c_int = 0;
const CUBLAS_OP_T: c_int = 1;
const CUBLASLT_MATMUL_DESC_TRANSA: c_int = 3;
const CUBLASLT_MATMUL_DESC_TRANSB: c_int = 4;
const CUBLASLT_MATMUL_DESC_EPILOGUE: c_int = 7;
const CUBLASLT_MATMUL_DESC_BIAS_POINTER: c_int = 8;
const CUBLASLT_MATMUL_DESC_A_SCALE_POINTER: c_int = 17;
const CUBLASLT_MATMUL_DESC_B_SCALE_POINTER: c_int = 18;
const CUBLASLT_MATMUL_DESC_FAST_ACCUM: c_int = 25;
const CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE: c_int = 26;
const CUBLASLT_MATMUL_DESC_A_SCALE_MODE: c_int = 31;
const CUBLASLT_MATMUL_DESC_B_SCALE_MODE: c_int = 32;
const CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F: c_int = 3;
const CUBLASLT_EPILOGUE_BIAS: c_uint = 4;
const CUBLAS_STATUS_INVALID_VALUE: c_int = 7;
const CUBLAS_STATUS_NOT_SUPPORTED: c_int = 15;
const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: c_int = 1;

/// Outcome of attempting rowwise (`OUTER_VEC_32F`) FP8 E4M3 matmul via cuBLASLt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CublasLtRowwiseFp8Status {
    /// Matmul executed (including fused bias epilogue when a bias pointer was supplied).
    Executed,
    /// Matmul executed without bias epilogue; caller must add `bias` onto `y`.
    ExecutedNeedsBias,
    /// Runtime `libcublasLt` does not support `OUTER_VEC_32F` (e.g. CUDA < 12.9 or declined
    /// heuristic for this shape/arch); caller should fall back cleanly.
    Unsupported,
}

/// Exact C-ABI layout of `cublasLtMatmulAlgo_t` (64 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct CublasLtMatmulAlgo {
    data: [u64; 8],
}

/// Exact C-ABI layout of `cublasLtMatmulHeuristicResult_t` (96 bytes on 64-bit platforms).
#[repr(C)]
#[derive(Clone, Copy)]
struct CublasLtMatmulHeuristicResult {
    algo: CublasLtMatmulAlgo,
    workspace_size: usize,
    state: c_int,
    waves_count: f32,
    reserved: [c_int; 4],
}

impl Default for CublasLtMatmulHeuristicResult {
    fn default() -> Self {
        Self {
            algo: CublasLtMatmulAlgo { data: [0; 8] },
            workspace_size: 0,
            state: 0,
            waves_count: 0.0,
            reserved: [0; 4],
        }
    }
}

type FnCublasLtCreate = unsafe extern "C" fn(*mut CublasLtHandle) -> c_int;
type FnCublasLtDestroy = unsafe extern "C" fn(CublasLtHandle) -> c_int;
type FnCublasLtMatmulDescCreate =
    unsafe extern "C" fn(*mut CublasLtMatmulDesc, c_int, c_int) -> c_int;
type FnCublasLtMatmulDescDestroy = unsafe extern "C" fn(CublasLtMatmulDesc) -> c_int;
type FnCublasLtMatmulDescSetAttribute =
    unsafe extern "C" fn(CublasLtMatmulDesc, c_int, *const c_void, usize) -> c_int;
type FnCublasLtMatrixLayoutCreate =
    unsafe extern "C" fn(*mut CublasLtMatrixLayout, c_int, u64, u64, i64) -> c_int;
type FnCublasLtMatrixLayoutDestroy = unsafe extern "C" fn(CublasLtMatrixLayout) -> c_int;
type FnCublasLtMatmulPreferenceCreate =
    unsafe extern "C" fn(*mut CublasLtMatmulPreference) -> c_int;
type FnCublasLtMatmulPreferenceDestroy = unsafe extern "C" fn(CublasLtMatmulPreference) -> c_int;
type FnCublasLtMatmulPreferenceSetAttribute =
    unsafe extern "C" fn(CublasLtMatmulPreference, c_int, *const c_void, usize) -> c_int;
type FnCublasLtMatmulAlgoGetHeuristic = unsafe extern "C" fn(
    CublasLtHandle,
    CublasLtMatmulDesc,
    CublasLtMatrixLayout,
    CublasLtMatrixLayout,
    CublasLtMatrixLayout,
    CublasLtMatrixLayout,
    CublasLtMatmulPreference,
    c_int,
    *mut CublasLtMatmulHeuristicResult,
    *mut c_int,
) -> c_int;
type FnCublasLtMatmul = unsafe extern "C" fn(
    CublasLtHandle,
    CublasLtMatmulDesc,
    *const c_void,
    *const c_void,
    CublasLtMatrixLayout,
    *const c_void,
    CublasLtMatrixLayout,
    *const c_void,
    *const c_void,
    CublasLtMatrixLayout,
    *mut c_void,
    CublasLtMatrixLayout,
    *const CublasLtMatmulAlgo,
    *mut c_void,
    usize,
    CuStream,
) -> c_int;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum CublasLtScaleMode {
    /// Dense unscaled GEMM (BF16/FP16/F32/INT8).
    None,
    /// Per-tensor scalar F32 A/B scaling (`SCALAR_32F`, e.g. `linear_fp8_e4m3`).
    Scalar { has_a_scale: bool, has_b_scale: bool },
    /// Per-row/per-column outer-vector F32 A/B scaling (`OUTER_VEC_32F`, CUDA 12.9+ / 13.x FP8).
    OuterVec32F {
        fast_accum: bool,
        scale_aligned_16: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct CublasLtPlanKey {
    a_type: CublasDataType,
    b_type: CublasDataType,
    out_type: CublasDataType,
    compute_type: CublasComputeType,
    scale_type: CublasDataType,
    trans_w: bool,
    has_bias: bool,
    scale_mode: CublasLtScaleMode,
    m: usize,
    n: usize,
    k: usize,
    x_stride: usize,
    w_stride: usize,
    y_stride: usize,
    max_workspace_bytes: usize,
}

/// Entry-count and byte-budget bounds for `CublasLt::plan_cache` (ST-9) so long-lived workers
/// serving arbitrary prompt/video token counts `M` never grow host memory without bound.
const DEFAULT_CUBLASLT_PLAN_CACHE_MAX_ENTRIES: usize = 1024;
const DEFAULT_CUBLASLT_PLAN_CACHE_MAX_BYTES: usize = 32 * 1024 * 1024;
const ESTIMATED_CUBLASLT_PLAN_BYTES: usize = 4 * 1024;
const ESTIMATED_CUBLASLT_NEG_BYTES: usize = 256;

struct CachedCublasLtPlan {
    desc: CublasLtMatmulDesc,
    a_layout: CublasLtMatrixLayout,
    b_layout: CublasLtMatrixLayout,
    c_layout: CublasLtMatrixLayout,
    algo: Option<CublasLtMatmulAlgo>,
    workspace_size: usize,
    supported: bool,
    desc_lock: Option<Mutex<()>>,
    desc_destroy: Option<FnCublasLtMatmulDescDestroy>,
    layout_destroy: Option<FnCublasLtMatrixLayoutDestroy>,
}

impl CachedCublasLtPlan {
    fn unsupported() -> Self {
        Self {
            desc: std::ptr::null_mut(),
            a_layout: std::ptr::null_mut(),
            b_layout: std::ptr::null_mut(),
            c_layout: std::ptr::null_mut(),
            algo: None,
            workspace_size: 0,
            supported: false,
            desc_lock: None,
            desc_destroy: None,
            layout_destroy: None,
        }
    }
}

impl Drop for CachedCublasLtPlan {
    fn drop(&mut self) {
        if let Some(layout_destroy) = self.layout_destroy {
            if !self.c_layout.is_null() {
                // SAFETY: Created by `layout_create` and owned exclusively by this plan until last
                // `Arc` reference drops (before `CublasLt::_lib` unloads).
                let _ = unsafe { layout_destroy(self.c_layout) };
                self.c_layout = std::ptr::null_mut();
            }
            if !self.b_layout.is_null() {
                // SAFETY: Created by `layout_create` and owned exclusively by this plan.
                let _ = unsafe { layout_destroy(self.b_layout) };
                self.b_layout = std::ptr::null_mut();
            }
            if !self.a_layout.is_null() {
                // SAFETY: Created by `layout_create` and owned exclusively by this plan.
                let _ = unsafe { layout_destroy(self.a_layout) };
                self.a_layout = std::ptr::null_mut();
            }
        }
        if let Some(desc_destroy) = self.desc_destroy
            && !self.desc.is_null()
        {
            // SAFETY: Created by `desc_create` and owned exclusively by this plan.
            let _ = unsafe { desc_destroy(self.desc) };
            self.desc = std::ptr::null_mut();
        }
    }
}

#[inline]
fn is_cublas_unsupported(rc: c_int) -> bool {
    rc == CUBLAS_STATUS_NOT_SUPPORTED || rc == CUBLAS_STATUS_INVALID_VALUE
}

// SAFETY: Cached cuBLASLt descriptors and heuristic algorithms are created on the active CUDA
// context and destroyed deterministically in `Drop` when the last `Arc` drops; mutable host-side
// descriptor attributes are serialized by `desc_lock`.
unsafe impl Send for CachedCublasLtPlan {}
// SAFETY: Read-only layouts and heuristic algorithms are immutable; per-call mutable descriptor
// attributes (`BIAS_POINTER`, `A_SCALE_POINTER`, `B_SCALE_POINTER`) are serialized by `desc_lock`.
unsafe impl Sync for CachedCublasLtPlan {}

/// Dynamically loaded `cuBLASLt` handle for BF16/FP16/FP8/INT8 linear projections with
/// LRU-bounded per-shape descriptor & heuristic caching (`BoundedLruPlanCache`).
pub struct CublasLt {
    handle: CublasLtHandle,
    destroy: FnCublasLtDestroy,
    desc_create: FnCublasLtMatmulDescCreate,
    desc_destroy: FnCublasLtMatmulDescDestroy,
    desc_set_attr: FnCublasLtMatmulDescSetAttribute,
    layout_create: FnCublasLtMatrixLayoutCreate,
    layout_destroy: FnCublasLtMatrixLayoutDestroy,
    pref_create: FnCublasLtMatmulPreferenceCreate,
    pref_destroy: FnCublasLtMatmulPreferenceDestroy,
    pref_set_attr: FnCublasLtMatmulPreferenceSetAttribute,
    algo_get_heuristic: FnCublasLtMatmulAlgoGetHeuristic,
    matmul: FnCublasLtMatmul,
    plan_cache: Mutex<
        crate::kernels::BoundedLruPlanCache<CublasLtPlanKey, Arc<CachedCublasLtPlan>>,
    >,
    // Declared LAST so `plan_cache` (whose `CachedCublasLtPlan::drop` invokes `layout_destroy` /
    // `desc_destroy`) always drops before `libcublasLt` unloads.
    _lib: Library,
}

// SAFETY: `CublasLt` owns its immutable `cublasLtHandle_t` and loaded `Library` exclusively until
// `Drop`, and protects its descriptor/heuristic cache behind a `Mutex`.
unsafe impl Send for CublasLt {}
// SAFETY: `cublasLtMatmul` and heuristic queries are safe to invoke on a shared immutable handle
// across streams while `plan_cache` is internally synchronized by `Mutex`.
unsafe impl Sync for CublasLt {}

/// Load an NVIDIA runtime dynamic library (`cuBLASLt`, `cuDNN`) from `path`.
///
/// On Windows, when `path` is absolute (e.g., `<exe_dir>/../lib/cozy/strassen/cublasLt64_13.dll`
/// or `%CUDA_PATH%\bin\x64\cublasLt64_13.dll`), loads with `LOAD_WITH_ALTERED_SEARCH_PATH` so
/// sibling runtime DLLs in the same directory are resolved first. For bare/relative filenames,
/// falls back to standard `Library::new` (`LOAD_WITH_ALTERED_SEARCH_PATH` is undefined behavior
/// on relative paths per MSDN).
fn open_dynamic_library(path: &std::path::Path) -> std::result::Result<Library, libloading::Error> {
    #[cfg(target_os = "windows")]
    {
        if path.is_absolute() {
            // SAFETY: Standard OS dynamic library load of an NVIDIA CUDA/cuDNN DLL from an
            // explicit absolute path using `LOAD_WITH_ALTERED_SEARCH_PATH` so sibling DLLs resolve
            // from the library's own directory.
            unsafe {
                libloading::os::windows::Library::load_with_flags(
                    path,
                    libloading::os::windows::LOAD_WITH_ALTERED_SEARCH_PATH,
                )
                .map(Library::from)
            }
        } else {
            // SAFETY: Standard OS dynamic library load of an NVIDIA CUDA/cuDNN DLL by bare name.
            unsafe { Library::new(path) }
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        // SAFETY: Standard OS dynamic library load of an NVIDIA CUDA/cuDNN shared library.
        unsafe { Library::new(path) }
    }
}

impl CublasLt {
    /// Load `cuBLASLt` dynamically (`cublasLt64_13.dll`/`cublasLt64_12.dll` on Windows;
    /// `libcublasLt.so.13`/`libcublasLt.so.12`/`libcublasLt.so` on Linux), searching Cozy's
    /// sidecar library directories first before standard OS loader paths, and eagerly initialize
    /// its handle.
    pub fn load() -> Result<Self> {
        Self::load_with_sidecar_dir(None)
    }

    /// Load `cuBLASLt` dynamically, probing `sidecar_dir` (if provided) and Cozy's sidecar
    /// library directories before standard OS loader paths.
    pub fn load_with_sidecar_dir(sidecar_dir: Option<&std::path::Path>) -> Result<Self> {
        let candidates = crate::kernels::cuda_runtime_library_candidates(
            crate::kernels::cublaslt_library_candidates(),
            sidecar_dir,
        );
        let mut errors = Vec::new();
        let mut loaded = None;
        for candidate in &candidates {
            match open_dynamic_library(candidate) {
                Ok(lib) => {
                    loaded = Some(lib);
                    break;
                }
                Err(e) => errors.push(format!("{}: {e}", candidate.display())),
            }
        }
        let lib = loaded.ok_or_else(|| {
            Error::CudaUnavailable(format!("failed to load cuBLASLt ({})", errors.join("; ")))
        })?;
        macro_rules! sym {
            ($name:literal, $ty:ty) => {{
                // SAFETY: Symbol signatures match NVIDIA's `cublasLt.h` C ABI.
                let s = unsafe { lib.get::<$ty>($name) }.map_err(|e| {
                    Error::CudaUnavailable(format!(
                        "missing cuBLASLt symbol {}: {e}",
                        String::from_utf8_lossy($name)
                    ))
                })?;
                *s
            }};
        }
        let create = sym!(b"cublasLtCreate\0", FnCublasLtCreate);
        let destroy = sym!(b"cublasLtDestroy\0", FnCublasLtDestroy);
        let desc_create = sym!(b"cublasLtMatmulDescCreate\0", FnCublasLtMatmulDescCreate);
        let desc_destroy = sym!(b"cublasLtMatmulDescDestroy\0", FnCublasLtMatmulDescDestroy);
        let desc_set_attr = sym!(
            b"cublasLtMatmulDescSetAttribute\0",
            FnCublasLtMatmulDescSetAttribute
        );
        let layout_create = sym!(b"cublasLtMatrixLayoutCreate\0", FnCublasLtMatrixLayoutCreate);
        let layout_destroy = sym!(
            b"cublasLtMatrixLayoutDestroy\0",
            FnCublasLtMatrixLayoutDestroy
        );
        let pref_create = sym!(
            b"cublasLtMatmulPreferenceCreate\0",
            FnCublasLtMatmulPreferenceCreate
        );
        let pref_destroy = sym!(
            b"cublasLtMatmulPreferenceDestroy\0",
            FnCublasLtMatmulPreferenceDestroy
        );
        let pref_set_attr = sym!(
            b"cublasLtMatmulPreferenceSetAttribute\0",
            FnCublasLtMatmulPreferenceSetAttribute
        );
        let algo_get_heuristic = sym!(
            b"cublasLtMatmulAlgoGetHeuristic\0",
            FnCublasLtMatmulAlgoGetHeuristic
        );
        let matmul = sym!(b"cublasLtMatmul\0", FnCublasLtMatmul);

        let mut handle = std::ptr::null_mut();
        // SAFETY: `handle` is a valid out-pointer.
        check_cublas("cublasLtCreate", unsafe { create(&mut handle) })?;
        Ok(Self {
            _lib: lib,
            handle,
            destroy,
            desc_create,
            desc_destroy,
            desc_set_attr,
            layout_create,
            layout_destroy,
            pref_create,
            pref_destroy,
            pref_set_attr,
            algo_get_heuristic,
            matmul,
            plan_cache: Mutex::new(crate::kernels::BoundedLruPlanCache::new(
                DEFAULT_CUBLASLT_PLAN_CACHE_MAX_ENTRIES,
                DEFAULT_CUBLASLT_PLAN_CACHE_MAX_BYTES,
            )),
        })
    }

    pub fn raw(&self) -> CublasLtHandle {
        self.handle
    }

    /// Number of unique `(dtype, M, N, K, strides, workspace)` cuBLASLt plans currently cached.
    pub fn cached_plan_count(&self) -> usize {
        self.plan_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    /// Row-major BF16 linear projection `Y[M, N] = X[M, K] @ W[N, K]^T` using FP32 accumulation
    /// (`CUDA_R_16BF`, `CUBLAS_COMPUTE_32F`, `CUDA_R_32F` scale).
    ///
    /// Handled cleanly via the column-major transpose identity:
    /// `Y^T[N, M] = op_T(W^T[K, N]) @ op_N(X^T[K, M])`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bf16(
        &self,
        x: CuDevicePtr,
        w: CuDevicePtr,
        y: CuDevicePtr,
        m: usize,
        n: usize,
        k: usize,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        self.linear_bf16_strided(x, k, w, k, y, n, m, n, k, workspace, stream)
    }

    /// Strided row-major BF16 linear projection `Y[M, N] = X[M, K] @ W[N, K]^T` where rows of
    /// `X`, `W`, `Y` are spaced by `x_stride`, `w_stride`, `y_stride` elements respectively.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bf16_strided(
        &self,
        x: CuDevicePtr,
        x_stride: usize,
        w: CuDevicePtr,
        w_stride: usize,
        y: CuDevicePtr,
        y_stride: usize,
        m: usize,
        n: usize,
        k: usize,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        self.linear_row_major(
            CublasDataType::Bf16,
            CublasDataType::Bf16,
            CublasDataType::Bf16,
            CublasComputeType::F32,
            CublasDataType::F32,
            x,
            x_stride,
            w,
            w_stride,
            y,
            y_stride,
            m,
            n,
            k,
            None,
            None,
            workspace,
            stream,
        )
    }

    /// Row-major FP16 linear projection `Y[M, N] = X[M, K] @ W[N, K]^T` using FP32 accumulation
    /// (`CUDA_R_16F`, `CUBLAS_COMPUTE_32F`, `CUDA_R_32F` scale).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_fp16(
        &self,
        x: CuDevicePtr,
        w: CuDevicePtr,
        y: CuDevicePtr,
        m: usize,
        n: usize,
        k: usize,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        self.linear_row_major(
            CublasDataType::F16,
            CublasDataType::F16,
            CublasDataType::F16,
            CublasComputeType::F32,
            CublasDataType::F32,
            x,
            k,
            w,
            k,
            y,
            n,
            m,
            n,
            k,
            None,
            None,
            workspace,
            stream,
        )
    }

    /// Row-major FP16 linear projection `Y[M, N] = X[M, K] @ W[N, K]^T + bias[N]` with fused
    /// `CUBLASLT_EPILOGUE_BIAS`.
    #[allow(clippy::too_many_arguments)]
    pub fn try_linear_fp16_with_bias(
        &self,
        x: CuDevicePtr,
        w: CuDevicePtr,
        bias: CuDevicePtr,
        y: CuDevicePtr,
        m: usize,
        n: usize,
        k: usize,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<bool> {
        self.try_linear_half_strided_with_bias(
            CublasDataType::F16,
            x,
            k,
            w,
            k,
            bias,
            y,
            n,
            m,
            n,
            k,
            workspace,
            stream,
        )
    }

    /// Row-major BF16 linear projection `Y[M, N] = X[M, K] @ W[N, K]^T + bias[N]` with fused
    /// `CUBLASLT_EPILOGUE_BIAS`.
    ///
    /// Returns `Ok(true)` when cuBLASLt executed the fused GEMM+bias epilogue directly, or
    /// `Ok(false)` when the bias pointer is unaligned or cuBLASLt does not support `EPILOGUE_BIAS`
    /// for this shape/SM (allowing callers to fall back seamlessly to `linear_bf16` + `add_bias_bf16`).
    #[allow(clippy::too_many_arguments)]
    pub fn try_linear_bf16_with_bias(
        &self,
        x: CuDevicePtr,
        w: CuDevicePtr,
        bias: CuDevicePtr,
        y: CuDevicePtr,
        m: usize,
        n: usize,
        k: usize,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<bool> {
        self.try_linear_bf16_strided_with_bias(x, k, w, k, bias, y, n, m, n, k, workspace, stream)
    }

    /// Strided row-major BF16 linear projection `Y[M, N] = X[M, K] @ W[N, K]^T + bias[N]` with
    /// fused `CUBLASLT_EPILOGUE_BIAS`.
    #[allow(clippy::too_many_arguments)]
    pub fn try_linear_bf16_strided_with_bias(
        &self,
        x: CuDevicePtr,
        x_stride: usize,
        w: CuDevicePtr,
        w_stride: usize,
        bias: CuDevicePtr,
        y: CuDevicePtr,
        y_stride: usize,
        m: usize,
        n: usize,
        k: usize,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<bool> {
        self.try_linear_half_strided_with_bias(
            CublasDataType::Bf16,
            x,
            x_stride,
            w,
            w_stride,
            bias,
            y,
            y_stride,
            m,
            n,
            k,
            workspace,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_linear_half_strided_with_bias(
        &self,
        dtype: CublasDataType,
        x: CuDevicePtr,
        x_stride: usize,
        w: CuDevicePtr,
        w_stride: usize,
        bias: CuDevicePtr,
        y: CuDevicePtr,
        y_stride: usize,
        m: usize,
        n: usize,
        k: usize,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<bool> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(true);
        }
        if x == 0 || w == 0 || y == 0 {
            return Err(Error::Kernel("null device pointer in cublasLtMatmul".into()));
        }
        if x_stride < k || w_stride < k || y_stride < n {
            return Err(Error::Kernel(format!(
                "invalid cuBLASLt strides (x={x_stride}, w={w_stride}, y={y_stride}, trans_w=true) for M={m}, N={n}, K={k}"
            )));
        }
        // cuBLASLt vectorized half/BF16 bias epilogue requires 16-byte aligned bias pointer and
        // non-null address; unaligned pointers cleanly fall back to separate bias add.
        if bias == 0 || !bias.is_multiple_of(16) {
            return Ok(false);
        }

        let key = CublasLtPlanKey {
            a_type: dtype,
            b_type: dtype,
            out_type: dtype,
            compute_type: CublasComputeType::F32,
            scale_type: CublasDataType::F32,
            trans_w: true,
            has_bias: true,
            scale_mode: CublasLtScaleMode::None,
            m,
            n,
            k,
            x_stride,
            w_stride,
            y_stride,
            max_workspace_bytes: workspace.bytes(),
        };
        let plan = self.get_or_build_plan(key, Some(bias), None, None)?;
        if !plan.supported || workspace.bytes() < plan.workspace_size {
            return Ok(false);
        }
        let Some(algo_val) = plan.algo else {
            return Ok(false);
        };
        let Some(lock) = plan.desc_lock.as_ref() else {
            return Ok(false);
        };

        let ws_ptr = if workspace.bytes() > 0 {
            workspace.ptr() as *mut c_void
        } else {
            std::ptr::null_mut()
        };
        let alpha_f32: f32 = 1.0;
        let beta_f32: f32 = 0.0;
        let alpha_ptr: *const c_void = (&alpha_f32 as *const f32).cast();
        let beta_ptr: *const c_void = (&beta_f32 as *const f32).cast();
        let bias_ptr_val = bias as *const c_void;

        // Serialize `BIAS_POINTER` update + `cublasLtMatmul` per cached shape descriptor so
        // concurrent callers on the same shape never race on `desc`'s host-side bias pointer.
        let _guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: `plan` (`Arc<CachedCublasLtPlan>`) keeps `plan.desc` alive across this call
        // even if evicted from `self.plan_cache`; `bias_ptr_val` is validated 16-byte aligned.
        let set_status = unsafe {
            (self.desc_set_attr)(
                plan.desc,
                CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                (&bias_ptr_val as *const *const c_void).cast(),
                std::mem::size_of::<*const c_void>(),
            )
        };
        if set_status == CUBLAS_STATUS_NOT_SUPPORTED {
            return Ok(false);
        }
        check_cublas("cublasLtMatmulDescSetAttribute(BIAS_POINTER)", set_status)?;

        // SAFETY: `plan` keeps descriptors and layouts alive for the duration of `matmul`;
        // device pointers, bias pointer, workspace, and stream are valid per caller contract.
        let status = unsafe {
            (self.matmul)(
                self.handle,
                plan.desc,
                alpha_ptr,
                w as *const c_void,
                plan.a_layout,
                x as *const c_void,
                plan.b_layout,
                beta_ptr,
                y as *const c_void,
                plan.c_layout,
                y as *mut c_void,
                plan.c_layout,
                &algo_val as *const CublasLtMatmulAlgo,
                ws_ptr,
                workspace.bytes(),
                stream.raw(),
            )
        };
        if status == CUBLAS_STATUS_NOT_SUPPORTED {
            return Ok(false);
        }
        check_cublas("cublasLtMatmul(EPILOGUE_BIAS)", status)?;
        Ok(true)
    }

    /// Strict IEEE-754 FP32 row-major linear projection `Y[M, N] = X[M, K] @ W[N, K]^T`
    /// (`CUDA_R_32F`, `CUBLAS_COMPUTE_32F`, never TF32).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_f32(
        &self,
        x: CuDevicePtr,
        w: CuDevicePtr,
        y: CuDevicePtr,
        m: usize,
        n: usize,
        k: usize,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        self.linear_f32_strided(x, k, w, k, y, n, m, n, k, workspace, stream)
    }

    /// Strict IEEE-754 FP32 non-transposed row-major matmul `Y[M, N] = X[M, K] @ B[K, N]`
    /// (`CUDA_R_32F`, `CUBLAS_COMPUTE_32F`, never TF32).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_nn_f32(
        &self,
        x: CuDevicePtr,
        b: CuDevicePtr,
        y: CuDevicePtr,
        m: usize,
        n: usize,
        k: usize,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        self.linear_row_major_ex(
            CublasDataType::F32,
            CublasDataType::F32,
            CublasDataType::F32,
            CublasComputeType::F32,
            CublasDataType::F32,
            false,
            1.0,
            0.0,
            x,
            k,
            b,
            n,
            y,
            n,
            m,
            n,
            k,
            None,
            None,
            workspace,
            stream,
        )
    }

    /// Strided strict-FP32 row-major linear projection `Y[M, N] = X[M, K] @ W[N, K]^T`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_f32_strided(
        &self,
        x: CuDevicePtr,
        x_stride: usize,
        w: CuDevicePtr,
        w_stride: usize,
        y: CuDevicePtr,
        y_stride: usize,
        m: usize,
        n: usize,
        k: usize,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        self.linear_row_major(
            CublasDataType::F32,
            CublasDataType::F32,
            CublasDataType::F32,
            CublasComputeType::F32,
            CublasDataType::F32,
            x,
            x_stride,
            w,
            w_stride,
            y,
            y_stride,
            m,
            n,
            k,
            None,
            None,
            workspace,
            stream,
        )
    }

    /// Row-major tensorwise FP8 (`E4M3`) linear projection `Y_bf16[M, N] = (X_fp8 @ W_fp8^T) * sx * sw`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_fp8_e4m3(
        &self,
        x: CuDevicePtr,
        w: CuDevicePtr,
        y: CuDevicePtr,
        x_scale: CuDevicePtr,
        w_scale: CuDevicePtr,
        m: usize,
        n: usize,
        k: usize,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        self.linear_row_major(
            CublasDataType::Fp8E4M3,
            CublasDataType::Fp8E4M3,
            CublasDataType::Bf16,
            CublasComputeType::F32,
            CublasDataType::F32,
            x,
            k,
            w,
            k,
            y,
            n,
            m,
            n,
            k,
            Some(w_scale),
            Some(x_scale),
            workspace,
            stream,
        )
    }

    /// Attempt row-major rowwise FP8 (`E4M3`) linear projection using cuBLASLt `OUTER_VEC_32F`
    /// scaling (`CUDA 12.9+` / `13.x`, matching PyTorch `torch._scaled_mm(..., use_fast_accum=True)`):
    /// `Y[M, N] = (X_fp8[M, K] @ W_fp8[N, K]^T) * x_scale[M] * w_scale[N] (+ bias[N])`.
    ///
    /// Returns [`CublasLtRowwiseFp8Status::Unsupported`] cleanly (never panicking or poisoning the
    /// handle) when the host `libcublasLt` rejects `A_SCALE_MODE`/`B_SCALE_MODE = OUTER_VEC_32F`,
    /// returns `CUBLAS_STATUS_NOT_SUPPORTED` / `CUBLAS_STATUS_INVALID_VALUE`, or finds no viable
    /// heuristic algorithm — enabling transparent fallback to sidecar `gemm_fp8_tma`.
    #[allow(clippy::too_many_arguments)]
    pub fn try_linear_fp8_e4m3_rowwise(
        &self,
        x: CuDevicePtr,
        w: CuDevicePtr,
        y: CuDevicePtr,
        x_scale: CuDevicePtr,
        w_scale: CuDevicePtr,
        bias: Option<CuDevicePtr>,
        out_half: bool,
        m: usize,
        n: usize,
        k: usize,
        fast_accum: bool,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<CublasLtRowwiseFp8Status> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(CublasLtRowwiseFp8Status::Executed);
        }
        if x == 0 || w == 0 || y == 0 || x_scale == 0 || w_scale == 0 {
            return Err(Error::Kernel(
                "null device pointer in try_linear_fp8_e4m3_rowwise".into(),
            ));
        }
        // cuBLASLt FP8 E4M3 requires 16-byte aligned matrix pointers, 4-byte aligned F32 scales,
        // and K divisible by 16.
        if !k.is_multiple_of(16)
            || !x.is_multiple_of(16)
            || !w.is_multiple_of(16)
            || !y.is_multiple_of(16)
            || !x_scale.is_multiple_of(4)
            || !w_scale.is_multiple_of(4)
        {
            return Ok(CublasLtRowwiseFp8Status::Unsupported);
        }

        let out_type = if out_half {
            CublasDataType::F16
        } else {
            CublasDataType::Bf16
        };
        let scale_aligned_16 = x_scale.is_multiple_of(16) && w_scale.is_multiple_of(16);

        // Try fused bias epilogue first when a 16-byte aligned bias pointer is supplied; if the
        // cuBLASLt heuristic declines fused bias + OUTER_VEC_32F (e.g. certain shapes), retry
        // without bias epilogue for BF16 so the caller can add bias via `ops.add_bias_bf16`.
        let bias_attempts: [Option<CuDevicePtr>; 2] = match bias {
            Some(b_ptr) if b_ptr != 0 && b_ptr.is_multiple_of(16) => {
                if out_half {
                    [Some(b_ptr), None]
                } else {
                    [Some(b_ptr), Some(0)]
                }
            }
            Some(_) if !out_half => [Some(0), None],
            Some(_) => return Ok(CublasLtRowwiseFp8Status::Unsupported),
            None => [Some(0), None],
        };

        let ws_ptr = if workspace.bytes() > 0 {
            workspace.ptr() as *mut c_void
        } else {
            std::ptr::null_mut()
        };
        let alpha_f32: f32 = 1.0;
        let beta_f32: f32 = 0.0;

        for attempt in bias_attempts {
            let Some(epilogue_bias_ptr) = attempt else {
                break;
            };
            let fuse_bias = epilogue_bias_ptr != 0;
            let key = CublasLtPlanKey {
                a_type: CublasDataType::Fp8E4M3,
                b_type: CublasDataType::Fp8E4M3,
                out_type,
                compute_type: CublasComputeType::F32,
                scale_type: CublasDataType::F32,
                trans_w: true,
                has_bias: fuse_bias,
                scale_mode: CublasLtScaleMode::OuterVec32F {
                    fast_accum,
                    scale_aligned_16,
                },
                m,
                n,
                k,
                x_stride: k,
                w_stride: k,
                y_stride: n,
                max_workspace_bytes: workspace.bytes(),
            };

            let plan = self.get_or_build_plan(
                key,
                fuse_bias.then_some(epilogue_bias_ptr),
                Some(w_scale),
                Some(x_scale),
            )?;
            if !plan.supported || workspace.bytes() < plan.workspace_size {
                if fuse_bias {
                    continue;
                }
                return Ok(CublasLtRowwiseFp8Status::Unsupported);
            }
            let (Some(algo_val), Some(lock)) = (plan.algo, plan.desc_lock.as_ref()) else {
                if fuse_bias {
                    continue;
                }
                return Ok(CublasLtRowwiseFp8Status::Unsupported);
            };

            let a_sc_ptr = w_scale as *const c_void;
            let b_sc_ptr = x_scale as *const c_void;

            // Serialize per-call scale/bias pointer updates + `cublasLtMatmul` on the cached
            // descriptor so concurrent callers of the same shape never race on host descriptor
            // pointer attributes.
            let _guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: `plan` (`Arc<CachedCublasLtPlan>`) keeps `plan.desc` alive across this call
            // and serialized by `desc_lock`; scale and optional bias device pointers are non-null.
            let set_rc = unsafe {
                let mut rc = (self.desc_set_attr)(
                    plan.desc,
                    CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                    (&a_sc_ptr as *const *const c_void).cast(),
                    std::mem::size_of::<*const c_void>(),
                );
                if rc == 0 {
                    rc = (self.desc_set_attr)(
                        plan.desc,
                        CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                        (&b_sc_ptr as *const *const c_void).cast(),
                        std::mem::size_of::<*const c_void>(),
                    );
                }
                if rc == 0 && fuse_bias {
                    let b_ptr_val = epilogue_bias_ptr as *const c_void;
                    rc = (self.desc_set_attr)(
                        plan.desc,
                        CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                        (&b_ptr_val as *const *const c_void).cast(),
                        std::mem::size_of::<*const c_void>(),
                    );
                }
                rc
            };
            if is_cublas_unsupported(set_rc) {
                if fuse_bias {
                    continue;
                }
                return Ok(CublasLtRowwiseFp8Status::Unsupported);
            }
            check_cublas("cublasLtMatmulDescSetAttribute(fp8_rowwise_ptrs)", set_rc)?;

            // SAFETY: `plan` keeps descriptors and layouts alive; device pointers, workspace, and
            // stream are valid per caller contract.
            let matmul_rc = unsafe {
                (self.matmul)(
                    self.handle,
                    plan.desc,
                    (&alpha_f32 as *const f32).cast(),
                    w as *const c_void,
                    plan.a_layout,
                    x as *const c_void,
                    plan.b_layout,
                    (&beta_f32 as *const f32).cast(),
                    y as *const c_void,
                    plan.c_layout,
                    y as *mut c_void,
                    plan.c_layout,
                    &algo_val as *const CublasLtMatmulAlgo,
                    ws_ptr,
                    workspace.bytes(),
                    stream.raw(),
                )
            };
            if is_cublas_unsupported(matmul_rc) {
                if fuse_bias {
                    continue;
                }
                return Ok(CublasLtRowwiseFp8Status::Unsupported);
            }
            check_cublas("cublasLtMatmul(fp8_rowwise)", matmul_rc)?;

            return Ok(if bias.is_some() && !fuse_bias {
                CublasLtRowwiseFp8Status::ExecutedNeedsBias
            } else {
                CublasLtRowwiseFp8Status::Executed
            });
        }

        Ok(CublasLtRowwiseFp8Status::Unsupported)
    }

    /// Exact per-row / per-column dequantization fallback when cuBLASLt declines `OUTER_VEC_32F`
    /// (e.g. Ada `sm_89` returning `CUBLAS_STATUS_NOT_SUPPORTED` / status 15) and no compatible
    /// sidecar rowwise FP8 GEMM kernel is present:
    /// `Y[m, n] = (sum_k (decode_e4m3(X[m, k]) * x_scale[m]) * (decode_e4m3(W[n, k]) * w_scale[n])) + bias?[n]`.
    ///
    /// Preserves every row scale `x_scale[m]` and every column scale `w_scale[n]` (never
    /// substituting a single scalar for a scale vector), then executes the dense BF16/FP16 GEMM
    /// on cuBLASLt with FP32 accumulation (plus optional bias).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn linear_fp8_e4m3_rowwise_dequant(
        &self,
        ops: &StrassenKernelOps,
        x: CuDevicePtr,
        w: CuDevicePtr,
        y: CuDevicePtr,
        x_scale: CuDevicePtr,
        w_scale: CuDevicePtr,
        bias: Option<CuDevicePtr>,
        out_half: bool,
        m: usize,
        n: usize,
        k: usize,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if x == 0 || w == 0 || y == 0 || x_scale == 0 || w_scale == 0 {
            return Err(Error::Kernel(
                "null device pointer in linear_fp8_e4m3_rowwise_dequant".into(),
            ));
        }
        let x_elems = m
            .checked_mul(k)
            .ok_or_else(|| Error::Config("fp8 dequant x overflow".into()))?;
        let w_elems = n
            .checked_mul(k)
            .ok_or_else(|| Error::Config("fp8 dequant w overflow".into()))?;
        let xs_bytes = m
            .checked_mul(4)
            .ok_or_else(|| Error::Config("fp8 dequant x_scale overflow".into()))?;
        let ws_bytes = n
            .checked_mul(4)
            .ok_or_else(|| Error::Config("fp8 dequant w_scale overflow".into()))?;
        let x_half_bytes = x_elems
            .checked_mul(2)
            .ok_or_else(|| Error::Config("fp8 dequant x_half overflow".into()))?;
        let w_half_bytes = w_elems
            .checked_mul(2)
            .ok_or_else(|| Error::Config("fp8 dequant w_half overflow".into()))?;
        let n_i32 = i32::try_from(n)
            .map_err(|_| Error::Config(format!("fp8 dequant n={n} exceeds i32::MAX")))?;

        let driver = workspace.driver();
        let mut x_q = vec![0u8; x_elems];
        let mut w_q = vec![0u8; w_elems];
        let mut xs_raw = vec![0u8; xs_bytes];
        let mut ws_raw = vec![0u8; ws_bytes];
        // SAFETY: Caller supplies valid device buffers for `[m, k]`/`[n, k]` FP8 E4M3 and
        // `[m]`/`[n]` F32 scales on live `stream`; `stream_synchronize` completes before host reads.
        unsafe {
            driver.memcpy_dtoh_async(x_q.as_mut_ptr().cast(), x, x_elems, stream.raw())?;
            driver.memcpy_dtoh_async(w_q.as_mut_ptr().cast(), w, w_elems, stream.raw())?;
            driver.memcpy_dtoh_async(xs_raw.as_mut_ptr().cast(), x_scale, xs_bytes, stream.raw())?;
            driver.memcpy_dtoh_async(ws_raw.as_mut_ptr().cast(), w_scale, ws_bytes, stream.raw())?;
            driver.stream_synchronize(stream.raw())?;
        }

        // Exact OCP E4M3FN lookup table matching `decode_e4m3` in `strassen_lora_bake.cu`.
        let mut e4m3_lut = [0.0f32; 256];
        for (code, slot) in e4m3_lut.iter_mut().enumerate() {
            let abs_code = (code as u32) & 0x7F;
            let field = abs_code >> 3;
            let mant = abs_code & 0x7;
            let mag = if abs_code == 0x7F {
                448.0f32
            } else if field == 0 {
                (mant as f32) * 0.001_953_125f32
            } else {
                ((mant + 8) as f32) * f32::from_bits((field + 117) << 23)
            };
            *slot = if (code & 0x80) != 0 { -mag } else { mag };
        }

        let dequant_rows = |q_bytes: &[u8], scales_raw: &[u8], rows: usize, cols: usize| -> Vec<u8> {
            let mut out_bytes = vec![0u8; rows * cols * 2];
            for r in 0..rows {
                let sc = f32::from_le_bytes([
                    scales_raw[r * 4],
                    scales_raw[r * 4 + 1],
                    scales_raw[r * 4 + 2],
                    scales_raw[r * 4 + 3],
                ]);
                let src_row = &q_bytes[r * cols..(r + 1) * cols];
                let dst_row = &mut out_bytes[r * cols * 2..(r + 1) * cols * 2];
                if out_half {
                    for (c, &code) in src_row.iter().enumerate() {
                        let bits =
                            crate::v1::adapter::f32_to_f16_bits(e4m3_lut[usize::from(code)] * sc);
                        let le = bits.to_le_bytes();
                        dst_row[c * 2] = le[0];
                        dst_row[c * 2 + 1] = le[1];
                    }
                } else {
                    for (c, &code) in src_row.iter().enumerate() {
                        let bits =
                            crate::diffusion::f32_to_bf16_bits(e4m3_lut[usize::from(code)] * sc);
                        let le = bits.to_le_bytes();
                        dst_row[c * 2] = le[0];
                        dst_row[c * 2 + 1] = le[1];
                    }
                }
            }
            out_bytes
        };

        let x_half_host = dequant_rows(&x_q, &xs_raw, m, k);
        let w_half_host = dequant_rows(&w_q, &ws_raw, n, k);

        let x_dev =
            DeviceBuf::alloc_on_stream(Arc::clone(driver), workspace.device, x_half_bytes, stream)?;
        let w_dev =
            DeviceBuf::alloc_on_stream(Arc::clone(driver), workspace.device, w_half_bytes, stream)?;
        x_dev.upload_sync(&x_half_host, stream)?;
        w_dev.upload_sync(&w_half_host, stream)?;

        if out_half {
            let mut fused = false;
            if let Some(b_ptr) = bias {
                fused = self.try_linear_fp16_with_bias(
                    x_dev.ptr(),
                    w_dev.ptr(),
                    b_ptr,
                    y,
                    m,
                    n,
                    k,
                    workspace,
                    stream,
                )?;
            }
            if !fused {
                self.linear_fp16(x_dev.ptr(), w_dev.ptr(), y, m, n, k, workspace, stream)?;
                if let Some(b_ptr) = bias {
                    ops.add_bias_f16(y, b_ptr, m as i64, n_i32, stream)?;
                }
            }
        } else {
            let mut fused = false;
            if let Some(b_ptr) = bias {
                fused = self.try_linear_bf16_with_bias(
                    x_dev.ptr(),
                    w_dev.ptr(),
                    b_ptr,
                    y,
                    m,
                    n,
                    k,
                    workspace,
                    stream,
                )?;
            }
            if !fused {
                self.linear_bf16(x_dev.ptr(), w_dev.ptr(), y, m, n, k, workspace, stream)?;
                if let Some(b_ptr) = bias {
                    ops.add_bias_bf16(y, b_ptr, m as i64, n_i32, stream)?;
                }
            }
        }
        Ok(())
    }

    /// Row-major BF16 scaled linear projection `Y[M, N] = alpha * (X[M, K] @ W[N, K]^T)` using
    /// FP32 accumulation (`CUDA_R_16BF`, `CUBLAS_COMPUTE_32F`, `CUDA_R_32F` scale).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bf16_scaled(
        &self,
        x: CuDevicePtr,
        w: CuDevicePtr,
        y: CuDevicePtr,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        self.linear_row_major_ex(
            CublasDataType::Bf16,
            CublasDataType::Bf16,
            CublasDataType::Bf16,
            CublasComputeType::F32,
            CublasDataType::F32,
            true,
            alpha,
            0.0,
            x,
            k,
            w,
            k,
            y,
            n,
            m,
            n,
            k,
            None,
            None,
            workspace,
            stream,
        )
    }

    /// Row-major BF16 accumulating linear projection `Y[M, N] += alpha * (X[M, K] @ W[N, K]^T)`
    /// (`beta = 1.0`) using FP32 accumulation. Eliminates intermediate `[M, N]` scratch buffers for
    /// runtime LoRA deltas (`out += scale * (x @ A^T) @ B^T`).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bf16_accum(
        &self,
        x: CuDevicePtr,
        w: CuDevicePtr,
        y: CuDevicePtr,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        self.linear_row_major_ex(
            CublasDataType::Bf16,
            CublasDataType::Bf16,
            CublasDataType::Bf16,
            CublasComputeType::F32,
            CublasDataType::F32,
            true,
            alpha,
            1.0,
            x,
            k,
            w,
            k,
            y,
            n,
            m,
            n,
            k,
            None,
            None,
            workspace,
            stream,
        )
    }

    /// Row-major BF16 matrix multiplication `Y[M, N] = X[M, K] @ B[K, N]` (non-transposed B)
    /// using FP32 accumulation (`CUDA_R_16BF`, `CUBLAS_COMPUTE_32F`, `CUDA_R_32F` scale).
    ///
    /// Handled cleanly via the column-major transpose identity:
    /// `Y^T[N, M] = op_N(B^T[N, K]) @ op_N(X^T[K, M])`.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_nn_bf16(
        &self,
        x: CuDevicePtr,
        b: CuDevicePtr,
        y: CuDevicePtr,
        m: usize,
        n: usize,
        k: usize,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        self.linear_row_major_ex(
            CublasDataType::Bf16,
            CublasDataType::Bf16,
            CublasDataType::Bf16,
            CublasComputeType::F32,
            CublasDataType::F32,
            false,
            1.0,
            0.0,
            x,
            k,
            b,
            n,
            y,
            n,
            m,
            n,
            k,
            None,
            None,
            workspace,
            stream,
        )
    }

    /// Row-major FP16 scaled linear projection `Y[M, N] = alpha * (X[M, K] @ W[N, K]^T)` using
    /// FP32 accumulation (`CUDA_R_16F`, `CUBLAS_COMPUTE_32F`, `CUDA_R_32F` scale).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_fp16_scaled(
        &self,
        x: CuDevicePtr,
        w: CuDevicePtr,
        y: CuDevicePtr,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        self.linear_row_major_ex(
            CublasDataType::F16,
            CublasDataType::F16,
            CublasDataType::F16,
            CublasComputeType::F32,
            CublasDataType::F32,
            true,
            alpha,
            0.0,
            x,
            k,
            w,
            k,
            y,
            n,
            m,
            n,
            k,
            None,
            None,
            workspace,
            stream,
        )
    }

    /// Row-major FP16 matrix multiplication `Y[M, N] = X[M, K] @ B[K, N]` (non-transposed B)
    /// using FP32 accumulation (`CUDA_R_16F`, `CUBLAS_COMPUTE_32F`, `CUDA_R_32F` scale).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_nn_fp16(
        &self,
        x: CuDevicePtr,
        b: CuDevicePtr,
        y: CuDevicePtr,
        m: usize,
        n: usize,
        k: usize,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        self.linear_row_major_ex(
            CublasDataType::F16,
            CublasDataType::F16,
            CublasDataType::F16,
            CublasComputeType::F32,
            CublasDataType::F32,
            false,
            1.0,
            0.0,
            x,
            k,
            b,
            n,
            y,
            n,
            m,
            n,
            k,
            None,
            None,
            workspace,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_row_major(
        &self,
        a_type: CublasDataType,
        b_type: CublasDataType,
        out_type: CublasDataType,
        compute_type: CublasComputeType,
        scale_type: CublasDataType,
        x: CuDevicePtr,
        x_stride: usize,
        w: CuDevicePtr,
        w_stride: usize,
        y: CuDevicePtr,
        y_stride: usize,
        m: usize,
        n: usize,
        k: usize,
        a_scale_ptr: Option<CuDevicePtr>,
        b_scale_ptr: Option<CuDevicePtr>,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        self.linear_row_major_ex(
            a_type,
            b_type,
            out_type,
            compute_type,
            scale_type,
            true,
            1.0,
            0.0,
            x,
            x_stride,
            w,
            w_stride,
            y,
            y_stride,
            m,
            n,
            k,
            a_scale_ptr,
            b_scale_ptr,
            workspace,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_row_major_ex(
        &self,
        a_type: CublasDataType,
        b_type: CublasDataType,
        out_type: CublasDataType,
        compute_type: CublasComputeType,
        scale_type: CublasDataType,
        trans_w: bool,
        alpha: f32,
        beta: f32,
        x: CuDevicePtr,
        x_stride: usize,
        w: CuDevicePtr,
        w_stride: usize,
        y: CuDevicePtr,
        y_stride: usize,
        m: usize,
        n: usize,
        k: usize,
        a_scale_ptr: Option<CuDevicePtr>,
        b_scale_ptr: Option<CuDevicePtr>,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if x == 0 || w == 0 || y == 0 {
            return Err(Error::Kernel("null device pointer in cublasLtMatmul".into()));
        }
        let min_w_stride = if trans_w { k } else { n };
        if x_stride < k || w_stride < min_w_stride || y_stride < n {
            return Err(Error::Kernel(format!(
                "invalid cuBLASLt strides (x={x_stride}, w={w_stride}, y={y_stride}, trans_w={trans_w}) for M={m}, N={n}, K={k}"
            )));
        }

        let ws_ptr = if workspace.bytes() > 0 {
            workspace.ptr() as *mut c_void
        } else {
            std::ptr::null_mut()
        };
        let alpha_f32: f32 = alpha;
        let beta_f32: f32 = beta;
        let alpha_i32: i32 = 1;
        let beta_i32: i32 = 0;
        let (alpha_ptr, beta_ptr): (*const c_void, *const c_void) = match compute_type {
            CublasComputeType::F32 => (
                (&alpha_f32 as *const f32).cast(),
                (&beta_f32 as *const f32).cast(),
            ),
            CublasComputeType::I32 => (
                (&alpha_i32 as *const i32).cast(),
                (&beta_i32 as *const i32).cast(),
            ),
        };

        if a_scale_ptr == Some(0) || b_scale_ptr == Some(0) {
            return Err(Error::Kernel(
                "null scale device pointer in cublasLtMatmul".into(),
            ));
        }

        let scale_mode = if a_scale_ptr.is_some() || b_scale_ptr.is_some() {
            CublasLtScaleMode::Scalar {
                has_a_scale: a_scale_ptr.is_some(),
                has_b_scale: b_scale_ptr.is_some(),
            }
        } else {
            CublasLtScaleMode::None
        };
        let key = CublasLtPlanKey {
            a_type,
            b_type,
            out_type,
            compute_type,
            scale_type,
            trans_w,
            has_bias: false,
            scale_mode,
            m,
            n,
            k,
            x_stride,
            w_stride,
            y_stride,
            max_workspace_bytes: workspace.bytes(),
        };
        let plan = self.get_or_build_plan(key, None, a_scale_ptr, b_scale_ptr)?;
        if workspace.bytes() < plan.workspace_size {
            return Err(Error::Kernel(format!(
                "cuBLASLt workspace too small ({} < {} bytes)",
                workspace.bytes(),
                plan.workspace_size
            )));
        }
        let algo_ptr = plan
            .algo
            .as_ref()
            .map_or(std::ptr::null(), |a| a as *const CublasLtMatmulAlgo);

        let _desc_guard = plan
            .desc_lock
            .as_ref()
            .map(|m| m.lock().unwrap_or_else(|e| e.into_inner()));
        if let Some(a_sc) = a_scale_ptr {
            let ptr_val = a_sc as *const c_void;
            // SAFETY: `plan` (`Arc<CachedCublasLtPlan>`) keeps `plan.desc` alive across this call
            // and serialized by `desc_lock`; `ptr_val` is a valid non-null F32 scale device pointer.
            check_cublas("cublasLtMatmulDescSetAttribute(A_SCALE)", unsafe {
                (self.desc_set_attr)(
                    plan.desc,
                    CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                    (&ptr_val as *const *const c_void).cast(),
                    std::mem::size_of::<*const c_void>(),
                )
            })?;
        }
        if let Some(b_sc) = b_scale_ptr {
            let ptr_val = b_sc as *const c_void;
            // SAFETY: `plan` keeps `plan.desc` alive and serialized by `desc_lock`; `ptr_val` is a
            // valid non-null F32 scale device pointer.
            check_cublas("cublasLtMatmulDescSetAttribute(B_SCALE)", unsafe {
                (self.desc_set_attr)(
                    plan.desc,
                    CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                    (&ptr_val as *const *const c_void).cast(),
                    std::mem::size_of::<*const c_void>(),
                )
            })?;
        }

        // SAFETY: `plan` keeps descriptors and layouts alive for the duration of `matmul`; device
        // pointers, workspace, and stream are valid per caller contract.
        check_cublas("cublasLtMatmul", unsafe {
            (self.matmul)(
                self.handle,
                plan.desc,
                alpha_ptr,
                w as *const c_void,
                plan.a_layout,
                x as *const c_void,
                plan.b_layout,
                beta_ptr,
                y as *const c_void,
                plan.c_layout,
                y as *mut c_void,
                plan.c_layout,
                algo_ptr,
                ws_ptr,
                workspace.bytes(),
                stream.raw(),
            )
        })
    }

    fn get_or_build_plan(
        &self,
        key: CublasLtPlanKey,
        sample_bias_ptr: Option<CuDevicePtr>,
        sample_a_scale_ptr: Option<CuDevicePtr>,
        sample_b_scale_ptr: Option<CuDevicePtr>,
    ) -> Result<Arc<CachedCublasLtPlan>> {
        let (built, evicted) = {
            let mut cache = self.plan_cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(plan) = cache.get(&key) {
                return Ok(Arc::clone(plan));
            }
            let built = Arc::new(self.build_cached_plan(
                key,
                sample_bias_ptr,
                sample_a_scale_ptr,
                sample_b_scale_ptr,
            )?);
            let entry_bytes = if built.supported {
                ESTIMATED_CUBLASLT_PLAN_BYTES
            } else {
                ESTIMATED_CUBLASLT_NEG_BYTES
            };
            let evicted = cache.insert(key, Arc::clone(&built), entry_bytes);
            (built, evicted)
        };
        // Drop evicted `Arc<CachedCublasLtPlan>` entries outside `self.plan_cache` lock so
        // descriptor destruction runs cleanly once any concurrent caller finishes with its `Arc`.
        drop(evicted);
        Ok(built)
    }

    fn build_cached_plan(
        &self,
        key: CublasLtPlanKey,
        sample_bias_ptr: Option<CuDevicePtr>,
        sample_a_scale_ptr: Option<CuDevicePtr>,
        sample_b_scale_ptr: Option<CuDevicePtr>,
    ) -> Result<CachedCublasLtPlan> {
        let is_outer_vec = matches!(key.scale_mode, CublasLtScaleMode::OuterVec32F { .. });
        let mut desc: CublasLtMatmulDesc = std::ptr::null_mut();
        // SAFETY: Valid out-pointer and ABI enum codes.
        check_cublas("cublasLtMatmulDescCreate", unsafe {
            (self.desc_create)(&mut desc, key.compute_type as c_int, key.scale_type as c_int)
        })?;
        let cleanup_desc = |d: CublasLtMatmulDesc| {
            if !d.is_null() {
                // SAFETY: Created above by `desc_create`.
                let _ = unsafe { (self.desc_destroy)(d) };
            }
        };
        let cleanup_layout = |l: CublasLtMatrixLayout| {
            if !l.is_null() {
                // SAFETY: Created above by `layout_create`.
                let _ = unsafe { (self.layout_destroy)(l) };
            }
        };

        let trans_a: c_int = if key.trans_w { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let trans_b: c_int = CUBLAS_OP_N;
        let mut plan_unsupported = false;
        let set_res = (|| {
            // SAFETY: Setting TRANSA (`T` for `X @ W^T`, `N` for `X @ B`), TRANSB=N.
            check_cublas("cublasLtMatmulDescSetAttribute(TRANSA)", unsafe {
                (self.desc_set_attr)(
                    desc,
                    CUBLASLT_MATMUL_DESC_TRANSA,
                    (&trans_a as *const c_int).cast(),
                    std::mem::size_of::<c_int>(),
                )
            })?;
            // SAFETY: Setting TRANSB=N.
            check_cublas("cublasLtMatmulDescSetAttribute(TRANSB)", unsafe {
                (self.desc_set_attr)(
                    desc,
                    CUBLASLT_MATMUL_DESC_TRANSB,
                    (&trans_b as *const c_int).cast(),
                    std::mem::size_of::<c_int>(),
                )
            })?;
            match key.scale_mode {
                CublasLtScaleMode::None => {}
                CublasLtScaleMode::Scalar {
                    has_a_scale,
                    has_b_scale,
                } => {
                    if has_a_scale && let Some(a_sc) = sample_a_scale_ptr {
                        let ptr_val = a_sc as *const c_void;
                        // SAFETY: Setting FP8 A scalar scale device pointer attribute for heuristic.
                        check_cublas("cublasLtMatmulDescSetAttribute(A_SCALE)", unsafe {
                            (self.desc_set_attr)(
                                desc,
                                CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                (&ptr_val as *const *const c_void).cast(),
                                std::mem::size_of::<*const c_void>(),
                            )
                        })?;
                    }
                    if has_b_scale && let Some(b_sc) = sample_b_scale_ptr {
                        let ptr_val = b_sc as *const c_void;
                        // SAFETY: Setting FP8 B scalar scale device pointer attribute for heuristic.
                        check_cublas("cublasLtMatmulDescSetAttribute(B_SCALE)", unsafe {
                            (self.desc_set_attr)(
                                desc,
                                CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                (&ptr_val as *const *const c_void).cast(),
                                std::mem::size_of::<*const c_void>(),
                            )
                        })?;
                    }
                }
                CublasLtScaleMode::OuterVec32F { fast_accum, .. } => {
                    let scale_mode: c_int = CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
                    let fast_acc: i8 = i8::from(fast_accum);
                    // SAFETY: Setting FAST_ACCUM, OUTER_VEC_32F scale modes, and sample scale pointers.
                    let rc = unsafe {
                        let mut rc = (self.desc_set_attr)(
                            desc,
                            CUBLASLT_MATMUL_DESC_FAST_ACCUM,
                            (&fast_acc as *const i8).cast(),
                            std::mem::size_of::<i8>(),
                        );
                        if rc == 0 {
                            rc = (self.desc_set_attr)(
                                desc,
                                CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
                                (&scale_mode as *const c_int).cast(),
                                std::mem::size_of::<c_int>(),
                            );
                        }
                        if rc == 0 {
                            rc = (self.desc_set_attr)(
                                desc,
                                CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
                                (&scale_mode as *const c_int).cast(),
                                std::mem::size_of::<c_int>(),
                            );
                        }
                        if rc == 0 && let Some(a_sc) = sample_a_scale_ptr {
                            let ptr_val = a_sc as *const c_void;
                            rc = (self.desc_set_attr)(
                                desc,
                                CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                (&ptr_val as *const *const c_void).cast(),
                                std::mem::size_of::<*const c_void>(),
                            );
                        }
                        if rc == 0 && let Some(b_sc) = sample_b_scale_ptr {
                            let ptr_val = b_sc as *const c_void;
                            rc = (self.desc_set_attr)(
                                desc,
                                CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                (&ptr_val as *const *const c_void).cast(),
                                std::mem::size_of::<*const c_void>(),
                            );
                        }
                        rc
                    };
                    if is_cublas_unsupported(rc) {
                        plan_unsupported = true;
                        return Ok(());
                    }
                    check_cublas("cublasLtMatmulDescSetAttribute(fp8_rowwise)", rc)?;
                }
            }
            if key.has_bias {
                let epilogue: c_uint = CUBLASLT_EPILOGUE_BIAS;
                // SAFETY: Setting `CUBLASLT_MATMUL_DESC_EPILOGUE = CUBLASLT_EPILOGUE_BIAS`,
                // optional `BIAS_DATA_TYPE` (for FP8 rowwise), and aligned sample `BIAS_POINTER`.
                let rc = unsafe {
                    let mut rc = (self.desc_set_attr)(
                        desc,
                        CUBLASLT_MATMUL_DESC_EPILOGUE,
                        (&epilogue as *const c_uint).cast(),
                        std::mem::size_of::<c_uint>(),
                    );
                    if rc == 0 && is_outer_vec {
                        let bias_dt: c_int = key.out_type as c_int;
                        rc = (self.desc_set_attr)(
                            desc,
                            CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                            (&bias_dt as *const c_int).cast(),
                            std::mem::size_of::<c_int>(),
                        );
                    }
                    if rc == 0 && let Some(bias_va) = sample_bias_ptr {
                        let ptr_val = bias_va as *const c_void;
                        rc = (self.desc_set_attr)(
                            desc,
                            CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                            (&ptr_val as *const *const c_void).cast(),
                            std::mem::size_of::<*const c_void>(),
                        );
                    }
                    rc
                };
                if (is_outer_vec && is_cublas_unsupported(rc))
                    || (!is_outer_vec && rc == CUBLAS_STATUS_NOT_SUPPORTED)
                {
                    plan_unsupported = true;
                    return Ok(());
                }
                check_cublas("cublasLtMatmulDescSetAttribute(EPILOGUE_BIAS)", rc)?;
            }
            Ok(())
        })();
        if let Err(err) = set_res {
            cleanup_desc(desc);
            return Err(err);
        }
        if plan_unsupported {
            cleanup_desc(desc);
            return Ok(CachedCublasLtPlan::unsupported());
        }

        let mut a_layout: CublasLtMatrixLayout = std::ptr::null_mut();
        let mut b_layout: CublasLtMatrixLayout = std::ptr::null_mut();
        let mut c_layout: CublasLtMatrixLayout = std::ptr::null_mut();
        let (a_rows, a_cols) = if key.trans_w {
            (key.k as u64, key.n as u64)
        } else {
            (key.n as u64, key.k as u64)
        };
        let layouts_res = (|| {
            // SAFETY: Valid layout parameters for A_col (`W^T [K, N]` when `trans_w`, `B^T [N, K]` otherwise).
            check_cublas("cublasLtMatrixLayoutCreate(A)", unsafe {
                (self.layout_create)(
                    &mut a_layout,
                    key.a_type as c_int,
                    a_rows,
                    a_cols,
                    key.w_stride as i64,
                )
            })?;
            // SAFETY: Valid layout parameters for B_col = X^T [K, M].
            check_cublas("cublasLtMatrixLayoutCreate(B)", unsafe {
                (self.layout_create)(
                    &mut b_layout,
                    key.b_type as c_int,
                    key.k as u64,
                    key.m as u64,
                    key.x_stride as i64,
                )
            })?;
            // SAFETY: Valid layout parameters for C_col = D_col = Y^T [N, M].
            check_cublas("cublasLtMatrixLayoutCreate(C)", unsafe {
                (self.layout_create)(
                    &mut c_layout,
                    key.out_type as c_int,
                    key.n as u64,
                    key.m as u64,
                    key.y_stride as i64,
                )
            })
        })();
        if let Err(err) = layouts_res {
            cleanup_layout(c_layout);
            cleanup_layout(b_layout);
            cleanup_layout(a_layout);
            cleanup_desc(desc);
            return Err(err);
        }

        let mut pref: CublasLtMatmulPreference = std::ptr::null_mut();
        let mut heuristic = CublasLtMatmulHeuristicResult::default();
        let mut returned_count: c_int = 0;
        let heur_res = (|| {
            // SAFETY: Valid preference out-pointer.
            check_cublas("cublasLtMatmulPreferenceCreate", unsafe {
                (self.pref_create)(&mut pref)
            })?;
            let max_ws = key.max_workspace_bytes as u64;
            // SAFETY: `max_ws` is a valid u64 workspace byte limit.
            check_cublas("cublasLtMatmulPreferenceSetAttribute(MAX_WORKSPACE)", unsafe {
                (self.pref_set_attr)(
                    pref,
                    CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                    (&max_ws as *const u64).cast(),
                    std::mem::size_of::<u64>(),
                )
            })?;
            // SAFETY: All descriptors and heuristic out-buffer are valid.
            let status = unsafe {
                (self.algo_get_heuristic)(
                    self.handle,
                    desc,
                    a_layout,
                    b_layout,
                    c_layout,
                    c_layout,
                    pref,
                    1,
                    &mut heuristic,
                    &mut returned_count,
                )
            };
            if (is_outer_vec && is_cublas_unsupported(status))
                || (key.has_bias && status == CUBLAS_STATUS_NOT_SUPPORTED)
            {
                plan_unsupported = true;
                return Ok(());
            }
            check_cublas("cublasLtMatmulAlgoGetHeuristic", status)
        })();
        if !pref.is_null() {
            // SAFETY: `pref` was created by `pref_create` above.
            let _ = unsafe { (self.pref_destroy)(pref) };
        }
        if let Err(err) = heur_res {
            cleanup_layout(c_layout);
            cleanup_layout(b_layout);
            cleanup_layout(a_layout);
            cleanup_desc(desc);
            return Err(err);
        }

        let algo = if !plan_unsupported
            && returned_count > 0
            && heuristic.state == 0
            && heuristic.workspace_size <= key.max_workspace_bytes
        {
            Some(heuristic.algo)
        } else {
            None
        };
        let requires_algo = key.has_bias || is_outer_vec;
        if plan_unsupported || (requires_algo && algo.is_none()) {
            cleanup_layout(c_layout);
            cleanup_layout(b_layout);
            cleanup_layout(a_layout);
            cleanup_desc(desc);
            return Ok(CachedCublasLtPlan::unsupported());
        }
        let needs_desc_lock = key.has_bias || !matches!(key.scale_mode, CublasLtScaleMode::None);
        let desc_lock = if needs_desc_lock {
            Some(Mutex::new(()))
        } else {
            None
        };
        let workspace_size = if algo.is_some() {
            heuristic.workspace_size
        } else {
            0
        };
        Ok(CachedCublasLtPlan {
            desc,
            a_layout,
            b_layout,
            c_layout,
            algo,
            workspace_size,
            supported: true,
            desc_lock,
            desc_destroy: Some(self.desc_destroy),
            layout_destroy: Some(self.layout_destroy),
        })
    }
}

impl Drop for CublasLt {
    fn drop(&mut self) {
        self.plan_cache
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        if !self.handle.is_null() {
            // SAFETY: `self.handle` was created by `cublasLtCreate` and is destroyed once here.
            let _ = unsafe { (self.destroy)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

// ============================================================================
// Safe wrapper around precompiled `libstrassen_kernels_sm{arch}.so` elementwise ops
// ============================================================================

static LOADED_CUDNN_SIDECARS: std::sync::Mutex<
    Vec<std::sync::Weak<KernelSidecarBundle>>,
> = std::sync::Mutex::new(Vec::new());

fn sync_sidecar_cudnn_scratch_locked(
    sidecar: &KernelSidecarBundle,
    map: &std::collections::HashMap<i32, CudnnVarenaScratch>,
) {
    let Some(cudnn) = sidecar.cudnn() else {
        return;
    };
    for (&dev, entry) in map {
        if let Some(set_ext) = cudnn.set_external_workspace {
            // SAFETY: `sidecar` keeps the loaded library alive; `entry` holds either live
            // `varena::working` allocations owned by `CUDNN_VARENA_SCRATCH` or zeros.
            let _ = unsafe {
                set_ext(
                    dev,
                    entry.workspace_ptr as *mut c_void,
                    entry.workspace_cap,
                    entry.conv_scratch_ptr as *mut c_void,
                    entry.conv_scratch_cap,
                )
            };
        } else if entry.workspace_ptr == 0
            && entry.conv_scratch_ptr == 0
            && let Some(rel) = cudnn.release_scratch
        {
            // SAFETY: `sidecar` keeps the loaded library alive; clears stale C++ pointers.
            let _ = unsafe { rel(dev) };
        }
    }
}

fn register_loaded_cudnn_sidecar(sidecar: &Arc<KernelSidecarBundle>) {
    if !sidecar.has_cudnn_release_scratch() {
        return;
    }
    let map = CUDNN_VARENA_SCRATCH
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    {
        let mut list = LOADED_CUDNN_SIDECARS
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        list.retain(|w| w.strong_count() > 0);
        if !list.iter().any(|w| w.ptr_eq(&Arc::downgrade(sidecar))) {
            list.push(Arc::downgrade(sidecar));
        }
    }
    // Synchronize the newly loaded sidecar's process-global `strassen_cudnn.cu` pointers with the
    // authoritative `CUDNN_VARENA_SCRATCH` table so a pinned `.so` singleton can NEVER retain
    // dangling unmapped pointers after a prior `release_loaded_cudnn_scratch` ran with 0 live handles.
    sync_sidecar_cudnn_scratch_locked(sidecar, &map);
}

/// Clear `strassen_cudnn.cu` external workspace pointers when the final live sidecar handle drops,
/// preventing a pinned `.so` singleton from retaining dangling pointers across a subsequent
/// `release_loaded_cudnn_scratch(dev)` (e.g. `ExecutorSession::drop`, `on_release`, `clear_warm_runner`).
fn clear_cudnn_sidecar_ptrs_if_last(sidecar: &Arc<KernelSidecarBundle>) {
    let Some(rel) = sidecar.cudnn().and_then(|c| c.release_scratch) else {
        return;
    };
    let map = CUDNN_VARENA_SCRATCH
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let sidecar_weak = Arc::downgrade(sidecar);
    let this_is_last_owner = Arc::strong_count(sidecar) <= 1;
    let has_other_live = {
        let mut list = LOADED_CUDNN_SIDECARS
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut other = false;
        list.retain(|w| {
            if w.ptr_eq(&sidecar_weak) {
                return !this_is_last_owner;
            }
            if w.strong_count() > 0 {
                other = true;
                true
            } else {
                false
            }
        });
        other
    };
    if this_is_last_owner && !has_other_live {
        for &dev in map.keys() {
            // SAFETY: `sidecar` keeps the loaded library alive during `Drop`; `release_scratch`
            // is a pure CPU-side mutex + pointer-zeroing call (zero CUDA driver calls).
            let _ = unsafe { rel(dev) };
        }
    }
}

/// Cap persistent per-device cuDNN NHWC layout-transpose scratch so tight-VRAM streaming never
/// hoards VRAM; shapes above this threshold use a stream-fenced transient `varena::working` buffer.
const MAX_PERSISTENT_CUDNN_CONV_SCRATCH_BYTES: usize = 256 * 1024 * 1024;

/// CUDA error code returned by `strassen_cudnn.cu` when a plan is supported but requires the
/// caller to grow/supply a larger `varena`-backed workspace or NHWC transpose scratch buffer.
const CUDA_ERROR_MEMORY_ALLOCATION: CuResult = 2;

#[derive(Default)]
struct CudnnVarenaScratch {
    workspace_ptr: u64,
    workspace_cap: usize,
    conv_scratch_ptr: u64,
    conv_scratch_cap: usize,
    /// Distinct CUDA streams that have bound/used these buffers so release can fence strictly
    /// per-stream via `free_persistent` + `CUevent` with ZERO `cuCtxSynchronize()` stall (`var-048`).
    bound_streams: Vec<u64>,
}

impl CudnnVarenaScratch {
    fn record_stream(&mut self, stream: u64) {
        if !self.bound_streams.contains(&stream) {
            self.bound_streams.push(stream);
        }
    }
}

static CUDNN_VARENA_SCRATCH: std::sync::LazyLock<
    std::sync::Mutex<std::collections::HashMap<i32, CudnnVarenaScratch>>,
> = std::sync::LazyLock::new(|| std::sync::Mutex::new(std::collections::HashMap::new()));

/// Stream-fenced transient 2 MiB `PersistentPool` buffer for large eager cuDNN NHWC Conv2d transposes.
struct TransientCudnnScratch {
    device: i32,
    stream: u64,
    ptr: u64,
    bytes: usize,
}

impl TransientCudnnScratch {
    fn alloc(device: i32, bytes: usize, stream: u64) -> Result<Self> {
        let mgr = varena::GpuMemoryManager::open(device).map_err(varena_bridge::map_varena_err)?;
        let ptr = mgr
            .alloc_persistent(bytes, stream)
            .map_err(varena_bridge::map_varena_err)?;
        Ok(Self {
            device,
            stream,
            ptr,
            bytes,
        })
    }
}

impl Drop for TransientCudnnScratch {
    fn drop(&mut self) {
        if self.ptr != 0 {
            if let Ok(mgr) = varena::GpuMemoryManager::open(self.device) {
                let _ = mgr.free_persistent(self.ptr, self.stream);
            }
            self.ptr = 0;
        }
    }
}

fn cudnn_driver() -> Option<&'static CudaDriver> {
    static DRIVER: OnceLock<Option<CudaDriver>> = OnceLock::new();
    DRIVER.get_or_init(|| CudaDriver::load().ok()).as_ref()
}

fn cudnn_current_device() -> i32 {
    cudnn_driver()
        .and_then(CudaDriver::current_device)
        .unwrap_or(0)
}

/// Resolve the GPU ordinal owning `stream` via `cuStreamGetCtx` so `varena::working` cuDNN
/// workspace/scratch allocations and stream-fenced frees ALWAYS target the stream's owning device
/// even on multi-GPU daemons where another operation touched a different GPU (`cr-394`).
fn cudnn_stream_device(stream: u64) -> i32 {
    cudnn_driver()
        .and_then(|d| d.stream_device(stream))
        .unwrap_or(0)
}

/// Return replaced or released cuDNN scratch pointers to `varena::PersistentPool` fenced strictly
/// on the exact streams that used them (`bound_streams`), with ZERO whole-device
/// `cuCtxSynchronize()` stall (`var-048`).
fn free_cudnn_varena_ptrs_fenced(device: i32, ptrs: &[u64], streams: &[u64]) {
    if !ptrs.iter().any(|&p| p != 0) {
        return;
    }
    if let Ok(mgr) = varena::GpuMemoryManager::open(device) {
        let primary = streams.first().copied().unwrap_or(0);
        for &ptr in ptrs {
            if ptr != 0 {
                for &extra in streams.iter().skip(1) {
                    if extra != primary {
                        let _ = mgr.record_stream_persistent(ptr, extra);
                    }
                }
                let _ = mgr.free_persistent(ptr, primary);
            }
        }
    }
}

fn collect_live_cudnn_sidecars() -> Vec<Arc<KernelSidecarBundle>> {
    let mut list = LOADED_CUDNN_SIDECARS
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut upgraded = Vec::new();
    list.retain(|w| match w.upgrade() {
        Some(arc) => {
            upgraded.push(arc);
            true
        }
        None => false,
    });
    upgraded
}

/// Ensure per-device `varena::working`-backed cuDNN workspace and (up to 256 MiB) persistent NHWC
/// transpose scratch buffers cover `needed_ws` and `needed_conv_scratch`, binding them into
/// `sidecar` via `cudnn_set_external_workspace`.
fn ensure_cudnn_varena_buffers(
    sidecar: &KernelSidecarBundle,
    needed_ws: usize,
    needed_conv_scratch: usize,
    stream: u64,
) -> Result<bool> {
    let Some(set_ext) = sidecar.cudnn().and_then(|c| c.set_external_workspace) else {
        return Ok(false);
    };
    let dev = cudnn_stream_device(stream);
    let persistent_conv = if needed_conv_scratch <= MAX_PERSISTENT_CUDNN_CONV_SCRATCH_BYTES {
        needed_conv_scratch
    } else {
        0
    };

    loop {
        // Fast path: check current capacities under lock; if already sufficient, re-bind atomically.
        let (need_ws_alloc, need_conv_alloc) = {
            let mut map = CUDNN_VARENA_SCRATCH
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let entry = map.entry(dev).or_default();
            let need_ws = needed_ws > entry.workspace_cap;
            let need_conv = persistent_conv > entry.conv_scratch_cap;
            if !need_ws && !need_conv {
                entry.record_stream(stream);
                // SAFETY: `sidecar` keeps the loaded library alive; pointers remain live while locked.
                let rc = unsafe {
                    set_ext(
                        dev,
                        entry.workspace_ptr as *mut c_void,
                        entry.workspace_cap,
                        entry.conv_scratch_ptr as *mut c_void,
                        entry.conv_scratch_cap,
                    )
                };
                drop(map);
                check_cu("cudnn_set_external_workspace", rc)?;
                return Ok(true);
            }
            (need_ws, need_conv)
        };

        // Allocate OUTSIDE `CUDNN_VARENA_SCRATCH` so `GpuMemoryManager::reclaim` can invoke
        // the registered `WarmCache` cuDNN scratch `ReclaimHook` without deadlocking.
        let mgr = varena::GpuMemoryManager::open(dev).map_err(varena_bridge::map_varena_err)?;
        let new_ws = if need_ws_alloc {
            Some(
                mgr.alloc_persistent(needed_ws, stream)
                    .map_err(varena_bridge::map_varena_err)?,
            )
        } else {
            None
        };
        let new_conv = if need_conv_alloc {
            match mgr.alloc_persistent(persistent_conv, stream) {
                Ok(ptr) => Some(ptr),
                Err(err) => {
                    if let Some(ws_ptr) = new_ws {
                        let _ = mgr.free_persistent(ws_ptr, stream);
                    }
                    return Err(varena_bridge::map_varena_err(err));
                }
            }
        } else {
            None
        };

        // Install and bind under `CUDNN_VARENA_SCRATCH` so release paths cannot race with `set_ext`.
        let mut old_bound_ptrs = [0u64; 2];
        let mut unused_ptrs = [0u64; 2];
        let (satisfied, rc, prev_streams) = {
            let mut map = CUDNN_VARENA_SCRATCH
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let entry = map.entry(dev).or_default();
            let mut prev_streams = entry.bound_streams.clone();
            if !prev_streams.contains(&stream) {
                prev_streams.push(stream);
            }
            let mut replaced_any = false;
            if let Some(ws_ptr) = new_ws {
                if needed_ws > entry.workspace_cap {
                    old_bound_ptrs[0] = entry.workspace_ptr;
                    entry.workspace_ptr = ws_ptr;
                    entry.workspace_cap = needed_ws;
                    replaced_any = true;
                } else {
                    unused_ptrs[0] = ws_ptr;
                }
            }
            if let Some(conv_ptr) = new_conv {
                if persistent_conv > entry.conv_scratch_cap {
                    old_bound_ptrs[1] = entry.conv_scratch_ptr;
                    entry.conv_scratch_ptr = conv_ptr;
                    entry.conv_scratch_cap = persistent_conv;
                    replaced_any = true;
                } else {
                    unused_ptrs[1] = conv_ptr;
                }
            }
            if replaced_any {
                entry.bound_streams.clear();
            }
            entry.record_stream(stream);
            // SAFETY: `sidecar` keeps the loaded library alive; `workspace_ptr` / `conv_scratch_ptr`
            // are owned `varena::working` device allocations (or 0/null) valid for recorded capacities.
            let rc = unsafe {
                set_ext(
                    dev,
                    entry.workspace_ptr as *mut c_void,
                    entry.workspace_cap,
                    entry.conv_scratch_ptr as *mut c_void,
                    entry.conv_scratch_cap,
                )
            };
            let ok = entry.workspace_cap >= needed_ws && entry.conv_scratch_cap >= persistent_conv;
            (ok, rc, prev_streams)
        };

        // Unused allocations were never exposed to the GPU and can be returned immediately.
        for ptr in unused_ptrs {
            if ptr != 0 {
                let _ = mgr.free_persistent(ptr, stream);
            }
        }
        // Previously bound buffers are freed stream-fenced on `prev_streams` with ZERO
        // whole-device `ctx_synchronize()` stall (`var-048`).
        free_cudnn_varena_ptrs_fenced(dev, &old_bound_ptrs, &prev_streams);

        check_cu("cudnn_set_external_workspace", rc)?;
        if satisfied {
            return Ok(true);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn prepare_cudnn_sdpa_with_varena(
    sidecar: &KernelSidecarBundle,
    batch: i32,
    heads: i32,
    seq_q: i32,
    seq_k: i32,
    head_dim: i32,
    q_seq_stride: i64,
    k_seq_stride: i64,
    v_seq_stride: i64,
    o_seq_stride: i64,
    causal: bool,
    stream: u64,
) -> Result<bool> {
    let Some(ws_fn) = sidecar.cudnn().and_then(|c| c.sdpa_workspace_bytes) else {
        return Ok(false);
    };
    // SAFETY: Queries/caches the cuDNN 9 SDPA execution plan with zero GPU allocation.
    let ws_bytes = unsafe {
        ws_fn(
            batch,
            heads,
            seq_q,
            seq_k,
            head_dim,
            q_seq_stride,
            k_seq_stride,
            v_seq_stride,
            o_seq_stride,
            c_int::from(causal),
        )
    };
    if ws_bytes < 0 {
        return Ok(false);
    }
    if ws_bytes > 0 {
        let _ = ensure_cudnn_varena_buffers(sidecar, ws_bytes as usize, 0, stream)?;
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn prepare_cudnn_sdpa_f16_with_varena(
    sidecar: &KernelSidecarBundle,
    batch: i32,
    heads: i32,
    seq_q: i32,
    seq_k: i32,
    head_dim: i32,
    q_seq_stride: i64,
    k_seq_stride: i64,
    v_seq_stride: i64,
    o_seq_stride: i64,
    causal: bool,
    stream: u64,
) -> Result<bool> {
    let Some(ws_fn) = sidecar.cudnn().and_then(|c| c.sdpa_f16_workspace_bytes) else {
        return Ok(false);
    };
    // SAFETY: Queries/caches the cuDNN 9 FP16 SDPA execution plan with zero GPU allocation.
    let ws_bytes = unsafe {
        ws_fn(
            batch,
            heads,
            seq_q,
            seq_k,
            head_dim,
            q_seq_stride,
            k_seq_stride,
            v_seq_stride,
            o_seq_stride,
            c_int::from(causal),
        )
    };
    if ws_bytes < 0 {
        return Ok(false);
    }
    if ws_bytes > 0 {
        let _ = ensure_cudnn_varena_buffers(sidecar, ws_bytes as usize, 0, stream)?;
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn prepare_cudnn_conv2d_f16_with_varena(
    sidecar: &KernelSidecarBundle,
    n: i32,
    c_in: i32,
    h_in: i32,
    w_in: i32,
    c_out: i32,
    kh: i32,
    kw: i32,
    stride_h: i32,
    stride_w: i32,
    pad_h: i32,
    pad_w: i32,
    dilation_h: i32,
    dilation_w: i32,
    is_nhwc: bool,
    stream: u64,
) -> Result<Option<(usize, usize)>> {
    let Some(ws_fn) = sidecar.cudnn().and_then(|c| c.conv2d_f16_workspace_bytes) else {
        return Ok(None);
    };
    let mut nhwc_scratch_bytes: usize = 0;
    // SAFETY: Queries/caches the cuDNN 9 FP16 NHWC Graph Conv2d plan with zero GPU allocation.
    let ws_bytes = unsafe {
        ws_fn(
            n,
            c_in,
            h_in,
            w_in,
            c_out,
            kh,
            kw,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
            dilation_h,
            dilation_w,
            c_int::from(is_nhwc),
            &mut nhwc_scratch_bytes,
        )
    };
    if ws_bytes < 0 {
        return Ok(None);
    }
    let ws_needed = ws_bytes as usize;
    let _ = ensure_cudnn_varena_buffers(sidecar, ws_needed, nhwc_scratch_bytes, stream)?;
    Ok(Some((ws_needed, nhwc_scratch_bytes)))
}

#[allow(clippy::too_many_arguments)]
fn prepare_cudnn_conv2d_with_varena(
    sidecar: &KernelSidecarBundle,
    n: i32,
    c_in: i32,
    h_in: i32,
    w_in: i32,
    c_out: i32,
    kh: i32,
    kw: i32,
    stride_h: i32,
    stride_w: i32,
    pad_h: i32,
    pad_w: i32,
    dilation_h: i32,
    dilation_w: i32,
    is_nhwc: bool,
    stream: u64,
) -> Result<Option<(usize, usize)>> {
    let Some(ws_fn) = sidecar.cudnn().and_then(|c| c.conv2d_workspace_bytes) else {
        return Ok(None);
    };
    let mut nhwc_scratch_bytes: usize = 0;
    // SAFETY: Queries/caches the cuDNN 9 NHWC Graph Conv2d plan with zero GPU allocation.
    let ws_bytes = unsafe {
        ws_fn(
            n,
            c_in,
            h_in,
            w_in,
            c_out,
            kh,
            kw,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
            dilation_h,
            dilation_w,
            c_int::from(is_nhwc),
            &mut nhwc_scratch_bytes,
        )
    };
    if ws_bytes < 0 {
        return Ok(None);
    }
    let ws_needed = ws_bytes as usize;
    let _ = ensure_cudnn_varena_buffers(sidecar, ws_needed, nhwc_scratch_bytes, stream)?;
    Ok(Some((ws_needed, nhwc_scratch_bytes)))
}

#[allow(clippy::too_many_arguments)]
fn prepare_cudnn_conv3d_dtype_with_varena(
    sidecar: &KernelSidecarBundle,
    n: i32,
    c_in: i32,
    d_in: i32,
    h_in: i32,
    w_in: i32,
    c_out: i32,
    kt: i32,
    kh: i32,
    kw: i32,
    stride_t: i32,
    stride_h: i32,
    stride_w: i32,
    pad_t_left: i32,
    pad_t_right: i32,
    pad_h: i32,
    pad_w: i32,
    dilation_t: i32,
    dilation_h: i32,
    dilation_w: i32,
    dtype_code: c_int,
    is_ndhwc: bool,
    stream: u64,
) -> Result<Option<(usize, usize)>> {
    let Some(ws_fn) = sidecar.cudnn().and_then(|c| c.conv3d_workspace_bytes) else {
        return Ok(None);
    };
    let mut ndhwc_scratch_bytes: usize = 0;
    // SAFETY: Queries/caches the cuDNN 9 5D NDHWC Graph Conv3d plan with zero GPU allocation.
    let ws_bytes = unsafe {
        ws_fn(
            n,
            c_in,
            d_in,
            h_in,
            w_in,
            c_out,
            kt,
            kh,
            kw,
            stride_t,
            stride_h,
            stride_w,
            pad_t_left,
            pad_t_right,
            pad_h,
            pad_w,
            dilation_t,
            dilation_h,
            dilation_w,
            dtype_code,
            c_int::from(is_ndhwc),
            &mut ndhwc_scratch_bytes,
        )
    };
    if ws_bytes < 0 {
        return Ok(None);
    }
    let ws_needed = ws_bytes as usize;
    let _ = ensure_cudnn_varena_buffers(sidecar, ws_needed, ndhwc_scratch_bytes, stream)?;
    Ok(Some((ws_needed, ndhwc_scratch_bytes)))
}

#[allow(clippy::too_many_arguments)]
fn prepare_cudnn_conv3d_with_varena(
    sidecar: &KernelSidecarBundle,
    n: i32,
    c_in: i32,
    d_in: i32,
    h_in: i32,
    w_in: i32,
    c_out: i32,
    kt: i32,
    kh: i32,
    kw: i32,
    stride_t: i32,
    stride_h: i32,
    stride_w: i32,
    pad_t_left: i32,
    pad_t_right: i32,
    pad_h: i32,
    pad_w: i32,
    dilation_t: i32,
    dilation_h: i32,
    dilation_w: i32,
    is_f32: bool,
    is_ndhwc: bool,
    stream: u64,
) -> Result<Option<(usize, usize)>> {
    prepare_cudnn_conv3d_dtype_with_varena(
        sidecar,
        n,
        c_in,
        d_in,
        h_in,
        w_in,
        c_out,
        kt,
        kh,
        kw,
        stride_t,
        stride_h,
        stride_w,
        pad_t_left,
        pad_t_right,
        pad_h,
        pad_w,
        dilation_t,
        dilation_h,
        dilation_w,
        c_int::from(is_f32),
        is_ndhwc,
        stream,
    )
}

/// Advisory live cuDNN workspace + persistent NHWC scratch bytes held on `device`.
pub fn cudnn_scratch_bytes(device: i32) -> usize {
    let target_dev = if device >= 0 {
        device
    } else {
        cudnn_current_device()
    };
    CUDNN_VARENA_SCRATCH
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&target_dev)
        .map_or(0, |e| e.workspace_cap.saturating_add(e.conv_scratch_cap))
}

/// Release persistent cuDNN workspace and NHWC scratch across any live loaded sidecars for
/// `device` and return their `PersistentPool` backing buffers strictly stream-fenced on the
/// exact streams that used them (ZERO `cuCtxSynchronize()` stall, ZERO recursive `trim_fast()`,
/// `var-048`), returning bytes released.
///
/// Skips cleanly (returning `0` without clearing sidecar pointers or recording fence events)
/// whenever ANY stream or bound cuDNN stream on `device` is currently undergoing CUDA Graph
/// capture so cross-lane reclaim can never record a captured event or poison the manager.
pub fn release_loaded_cudnn_scratch_reporting(device: i32) -> usize {
    let target_dev = if device >= 0 {
        device
    } else {
        cudnn_current_device()
    };
    let (live, prev) = {
        let mut map = CUDNN_VARENA_SCRATCH
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(mgr) = varena::GpuMemoryManager::get(target_dev) {
            if mgr.is_any_stream_capturing() || mgr.is_stream_capturing_live(0) {
                return 0;
            }
            if let Some(entry) = map.get(&target_dev)
                && entry
                    .bound_streams
                    .iter()
                    .any(|&s| mgr.is_stream_capturing_live(s))
            {
                return 0;
            }
        }
        let live = collect_live_cudnn_sidecars();
        for sidecar in &live {
            if let Some(f) = sidecar.cudnn().and_then(|c| c.release_scratch) {
                // SAFETY: `sidecar` holds the `Library` alive for the full duration of this call;
                // `cudnn_release_scratch` clears external pointers and bumps generation
                // atomically with zeroing `map[target_dev]` under `CUDNN_VARENA_SCRATCH`.
                let _ = unsafe { f(target_dev) };
            }
        }
        // Keep a zeroed entry for `target_dev` (instead of `map.remove`) so any subsequent
        // `register_loaded_cudnn_sidecar` on a CUDA-pinned `.so` wipes stale C++ pointers.
        let prev = map.get_mut(&target_dev).map(std::mem::take);
        (live, prev)
    };
    drop(live);
    if let Some(entry) = prev {
        let freed = entry.workspace_cap.saturating_add(entry.conv_scratch_cap);
        free_cudnn_varena_ptrs_fenced(
            target_dev,
            &[entry.workspace_ptr, entry.conv_scratch_ptr],
            &entry.bound_streams,
        );
        freed
    } else {
        0
    }
}

/// Release persistent cuDNN workspace and NHWC scratch across any live loaded sidecars for
/// `device` and return their `PersistentPool` backing buffers stream-fenced (`var-048`).
pub fn release_loaded_cudnn_scratch(device: i32) {
    let _ = release_loaded_cudnn_scratch_reporting(device);
}

/// Register the process-wide cuDNN scratch `HookPriority::WarmCache` reclaim hook on `mgr` once
/// per GPU ordinal so `GpuMemoryManager::reclaim()` releases cuDNN scratch ONLY in Rung 3
/// (`IdleScratchAndEphemera`, AFTER cold weight eviction and with ZERO `ctx_synchronize()`,
/// `var-048`).
pub fn ensure_cudnn_reclaim_hook_registered(mgr: &Arc<varena::GpuMemoryManager>) {
    static HOOKS: std::sync::LazyLock<
        std::sync::Mutex<std::collections::BTreeMap<i32, varena::HookGuard>>,
    > = std::sync::LazyLock::new(|| std::sync::Mutex::new(std::collections::BTreeMap::new()));
    let dev = mgr.device_ordinal();
    let weak_mgr = Arc::downgrade(mgr);
    let mut map = HOOKS.lock().unwrap_or_else(|e| e.into_inner());
    map.entry(dev).or_insert_with(|| {
        mgr.register_hook(Arc::new(varena::FnReclaimHook::new(
            format!("gpu{dev}:cudnn_scratch"),
            varena::HookPriority::WarmCache,
            move |_| {
                if weak_mgr
                    .upgrade()
                    .is_some_and(|m| m.is_any_stream_capturing())
                {
                    return 0;
                }
                release_loaded_cudnn_scratch(dev);
                // Return 0 so varena Rung 3 Step C (`poll_persistent_locked`) and Rung 4
                // (`PersistentWaitGuard`) credit the exact unmapped `PersistentPool` bytes once
                // stream fences complete, instead of phantom- or double-counting async retirements.
                0
            },
        )))
    });
}

/// Safe Rust handle around a loaded `libstrassen_kernels_sm{arch}.so` sidecar for BF16 & INT8 DiT ops.
///
/// Owns [`KernelSidecarBundle`] directly via `Arc` and borrows resolved function tables through
/// `&self` so no function pointer can ever outlive the loaded `Library`.
pub struct StrassenKernelOps {
    sidecar: Arc<KernelSidecarBundle>,
}

impl Drop for StrassenKernelOps {
    fn drop(&mut self) {
        clear_cudnn_sidecar_ptrs_if_last(&self.sidecar);
    }
}

impl StrassenKernelOps {
    /// Wrap an already-loaded [`KernelSidecarBundle`] without invoking `dlopen` again (`cr-403`).
    pub fn from_bundle(sidecar: Arc<KernelSidecarBundle>) -> Result<Self> {
        let _ = sidecar.require_elementwise()?;
        register_loaded_cudnn_sidecar(&sidecar);
        Ok(Self { sidecar })
    }

    /// Load `strassen_kernels_sm{arch}.{dll,so}` and verify all required `strassen_*_bf16` entrypoints exist.
    pub fn load(path: &Path) -> Result<Self> {
        Self::from_bundle(Arc::new(KernelSidecarBundle::load(path)?))
    }

    /// Load a per-SM sidecar library and verify its embedded `built_sm` matches `arch`.
    pub fn load_for_arch(path: &Path, arch: crate::kernels::SmArch) -> Result<Self> {
        Self::from_bundle(Arc::new(KernelSidecarBundle::load_for_arch(
            path,
            Some(arch),
        )?))
    }

    /// Auto-discover and load the OS-appropriate sidecar for `arch` (exe directory,
    /// `<exe_dir>/../lib/cozy/strassen/`, `/usr/local/lib/cozy/strassen/`,
    /// `~/.cozy/sidecars/v<version>/`, `~/.cozy/runtime/strassen/`).
    pub fn discover_and_load(arch: crate::kernels::SmArch) -> Result<Self> {
        Self::from_bundle(Arc::new(KernelSidecarBundle::discover_and_load(arch)?))
    }

    /// Borrow the shared `Arc<KernelSidecarBundle>` so sibling ops tables (e.g.
    /// [`StrassenConvVaeOps::from_bundle`]) reuse the single `dlopen` handle.
    #[inline]
    pub fn bundle(&self) -> &Arc<KernelSidecarBundle> {
        &self.sidecar
    }

    /// Borrow the underlying dynamically loaded [`KernelSidecarBundle`].
    #[inline]
    pub fn sidecar(&self) -> &KernelSidecarBundle {
        &self.sidecar
    }

    #[inline]
    fn ew(&self) -> &StrassenElementwiseBundle {
        self.sidecar
            .require_elementwise()
            .expect("StrassenKernelOps::load validated elementwise bundle")
    }

    #[inline]
    fn ltx(&self) -> Result<&StrassenLtxOpsBundle> {
        Ok(self.sidecar.require_ltx_ops()?)
    }

    /// Verify that the loaded sidecar exports all LTX-2.5 dual-stream BF16 elementwise/RoPE/gating kernels.
    pub fn require_ltx_ops(&self) -> Result<()> {
        let _ = self.sidecar.require_ltx_ops()?;
        Ok(())
    }

    /// Whether the loaded sidecar exports `quantize_int8_hadamard` + `gemm_int8_mma`.
    pub fn has_int8_convrot(&self) -> bool {
        self.sidecar.has_int8_convrot()
    }

    /// Alias for [`Self::has_int8_convrot`].
    #[inline]
    pub fn has_cozy_int8(&self) -> bool {
        self.has_int8_convrot()
    }

    /// Whether the loaded sidecar exports FP8 rowwise activation quantization (`quantize_fp8_rowwise`).
    #[inline]
    pub fn has_fp8_quantize(&self) -> bool {
        self.sidecar.has_fp8_quantize()
    }

    /// Whether the loaded sidecar exports FP8 rowwise quantization + GEMM (`quantize_fp8_rowwise` + `gemm_fp8_tma`).
    #[inline]
    pub fn has_fp8_gemm(&self) -> bool {
        self.sidecar.has_fp8_gemm()
    }

    /// Whether the loaded sidecar exports the native CUTLASS 4.x `sm_120a` FP8 GEMM + Fused
    /// Residual/Gate EVT epilogue (`gemm_fp8_gated_residual_tma` +
    /// `gemm_fp8_gated_residual_tma_workspace_bytes`, cr-371).
    #[inline]
    pub fn has_cutlass_fp8_gemm_evt_sm120(&self) -> bool {
        self.sidecar.has_cutlass_fp8_gemm_evt_sm120()
    }

    /// Whether the loaded sidecar exports TMA INT8 GEMM (`gemm_int8_tma` + rotate quantizer).
    #[inline]
    pub fn has_int8_tma_gemm(&self) -> bool {
        self.sidecar.has_int8_tma_gemm()
    }

    /// Whether the loaded sidecar exports low-batch (`M <= 4`) INT8 GEMV (`gemv_int8_hadamard` / `gemv_int8_hadamard`).
    #[inline]
    pub fn has_int8_gemv(&self) -> bool {
        self.sidecar.has_int8_gemv()
    }

    /// Whether the loaded sidecar exports Blackwell NVFP4 SVDQuant (`svdquant_quantize` + `svdquant_gemm`).
    #[inline]
    pub fn has_svdq(&self) -> bool {
        self.sidecar.has_svdq()
    }

    /// Whether the loaded sidecar exports group-16 W4A8 ConvRot-256 (`gemm_w4a8_mma` + rotate quantizer).
    #[inline]
    pub fn has_w4a8(&self) -> bool {
        self.sidecar.has_w4a8()
    }

    /// Whether the loaded sidecar exports W4A8-to-INT8 weight unpack (`w4a8_unpack`).
    #[inline]
    pub fn has_w4a8_unpack(&self) -> bool {
        self.sidecar.has_w4a8_unpack()
    }

    /// Whether the loaded sidecar exports plain block-scaled NVFP4 GEMM (`gemm_nvfp4`).
    #[inline]
    pub fn has_nvfp4(&self) -> bool {
        self.sidecar.has_nvfp4()
    }

    /// Whether the loaded sidecar has an active native CUTLASS v4.9.0 `sm_100a`/`sm_103a`
    /// `tcgen05` NVFP4 binary matching the live datacenter Blackwell GPU.
    #[inline]
    pub fn has_nvfp4_sm100(&self) -> bool {
        if !self.sidecar.has_nvfp4_sm100() {
            return false;
        }
        match self.sidecar.quant().nvfp4_sm100_available {
            // SAFETY: Pure host-side driver metadata query (`cudaGetDevice` + `cudaFuncGetAttributes`),
            // zero allocations and CUDA Graph safe.
            Some(avail_fn) => unsafe { avail_fn() != 0 },
            None => false,
        }
    }

    /// Whether the loaded sidecar exports `lora_bake_fp8_rowwise`.
    #[inline]
    pub fn has_lora_bake_fp8_rowwise(&self) -> bool {
        self.sidecar.has_lora_bake_fp8_rowwise()
    }

    /// Whether the loaded sidecar exports `lora_bake_int8_hadamard`.
    #[inline]
    pub fn has_lora_bake_int8_convrot(&self) -> bool {
        self.sidecar.has_lora_bake_int8_convrot()
    }

    /// Whether the loaded sidecar exports `lora_bake_nvfp4`.
    #[inline]
    pub fn has_lora_bake_nvfp4(&self) -> bool {
        self.sidecar.has_lora_bake_nvfp4()
    }

    /// Whether the loaded sidecar exports `lokr_expand_chunk`.
    #[inline]
    pub fn has_lokr_expand_chunk(&self) -> bool {
        self.sidecar.has_lokr_expand_chunk()
    }

    /// Summarize quantized-lane LoRA/LoKr baking capabilities for `choose_lora_execution_mode`.
    #[inline]
    pub fn quant_bake_support(&self, can_clean_revert: bool) -> crate::v1::adapter::QuantBakeSupport {
        crate::v1::adapter::QuantBakeSupport::new(
            self.has_lora_bake_fp8_rowwise(),
            self.has_lora_bake_int8_convrot(),
            self.has_lora_bake_nvfp4(),
            can_clean_revert,
        )
    }

    /// Whether the loaded sidecar exports NDHWC INT8 3D convolution (`conv3d_int8_mma` + `group_norm_silu_quantize_int8`).
    #[inline]
    pub fn has_conv8(&self) -> bool {
        self.sidecar.has_conv8()
    }

    /// Whether the loaded sidecar exports fused Prologue INT8 rotate-quantize (`quantize_int8_hadamard`).
    #[inline]
    pub fn has_rotate_prologue(&self) -> bool {
        self.sidecar.has_rotate_prologue()
    }

    /// Query the cuDNN workspace / NHWC scratch reallocation generation for `device`, or `None`
    /// if the loaded sidecar does not export `cudnn_scratch_generation`.
    pub fn cudnn_scratch_generation(&self, device: i32) -> Option<u64> {
        let f = self.sidecar.cudnn().and_then(|c| c.scratch_generation)?;
        // SAFETY: Pure thread-safe C getter locking cuDNN global state for `device`.
        Some(unsafe { f(device) })
    }

    /// Whether the loaded sidecar exports `cudnn_release_scratch`.
    #[inline]
    pub fn has_cudnn_release_scratch(&self) -> bool {
        self.sidecar.has_cudnn_release_scratch()
    }

    /// Release persistent cuDNN workspace and NHWC scratch buffers on `device` (freeing VRAM
    /// under pressure and bumping `scratch_generation`), returning `true` when invoked on a
    /// sidecar that exports `cudnn_release_scratch`.
    pub fn cudnn_release_scratch(&self, device: i32) -> bool {
        let Some(f) = self.sidecar.cudnn().and_then(|c| c.release_scratch) else {
            return false;
        };
        let target_dev = if device >= 0 {
            device
        } else {
            cudnn_current_device()
        };
        let (ok, live, prev) = {
            let mut map = CUDNN_VARENA_SCRATCH
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let live = collect_live_cudnn_sidecars();
            // SAFETY: `self.sidecar` keeps the loaded sidecar `Library` alive; `f` clears external
            // pointers and bumps `scratch_generation` atomically with zeroing `map[target_dev]`.
            let ok = unsafe { f(target_dev) == 0 };
            for sidecar in &live {
                if !Arc::ptr_eq(sidecar, &self.sidecar)
                    && let Some(other_f) = sidecar.cudnn().and_then(|c| c.release_scratch)
                {
                    // SAFETY: `sidecar` holds the `Library` alive; prevents any sibling sidecar
                    // handle from retaining dangling pointers after `map[target_dev]` is cleared.
                    let _ = unsafe { other_f(target_dev) };
                }
            }
            let prev = map.get_mut(&target_dev).map(std::mem::take);
            (ok, live, prev)
        };
        drop(live);
        if let Some(entry) = prev {
            free_cudnn_varena_ptrs_fenced(
                target_dev,
                &[entry.workspace_ptr, entry.conv_scratch_ptr],
                &entry.bound_streams,
            );
        }
        ok
    }

    /// Whether runtime-loaded cuDNN 9 Flash SDPA is available on the current CUDA device.
    pub fn cudnn_sdpa_available(&self) -> bool {
        self.sidecar.cudnn().is_some_and(|c| {
            // SAFETY: Zero-arg pure C probe in `strassen_cudnn.cu` (`dlopen("libcudnn.so.9")`).
            unsafe { (c.sdpa_available)() != 0 }
        })
    }

    /// Whether runtime-loaded cuDNN 9 bottom-right causal Flash SDPA is available on the current CUDA device.
    pub fn cudnn_sdpa_causal_available(&self) -> bool {
        self.sidecar.has_cudnn_sdpa_causal() && self.cudnn_sdpa_available()
    }

    /// Alias for [`Self::cudnn_sdpa_available`].
    #[inline]
    pub fn has_cudnn_sdpa_bf16(&self) -> bool {
        self.cudnn_sdpa_available()
    }

    /// Whether runtime-loaded cuDNN 9 Tensor Core BF16 Conv2d is available on the current CUDA device.
    pub fn cudnn_conv2d_available(&self) -> bool {
        self.sidecar.cudnn().and_then(|c| c.conv2d_available).is_some_and(|f| {
            // SAFETY: Zero-arg pure C probe in `strassen_cudnn.cu`.
            unsafe { f() != 0 }
        })
    }

    /// Whether runtime-loaded native cuDNN 9 5D Conv3d is available on the current CUDA device.
    pub fn cudnn_conv3d_available(&self) -> bool {
        self.sidecar.has_cudnn_conv3d() && self.cudnn_conv2d_available()
    }

    /// Whether runtime-loaded native FP16 cuDNN 9 5D Conv3d is available on the current CUDA device.
    pub fn cudnn_conv3d_f16_available(&self) -> bool {
        self.sidecar.has_cudnn_conv3d_f16() && self.cudnn_conv2d_available()
    }

    /// Execute native FP16 cuDNN 9 5D NDHWC Graph Conv3d with asymmetric causal temporal padding.
    #[allow(clippy::too_many_arguments)]
    pub fn cudnn_conv3d_ndhwc_f16(
        &self,
        x_ndhwc: CuDevicePtr,
        w_ndhwc: CuDevicePtr,
        y_ndhwc: CuDevicePtr,
        n: i32,
        c_in: i32,
        d_in: i32,
        h_in: i32,
        w_in: i32,
        c_out: i32,
        kt: i32,
        kh: i32,
        kw: i32,
        stride_t: i32,
        stride_h: i32,
        stride_w: i32,
        pad_t_left: i32,
        pad_t_right: i32,
        pad_h: i32,
        pad_w: i32,
        dilation_t: i32,
        dilation_h: i32,
        dilation_w: i32,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        let cudnn = self.sidecar.cudnn().ok_or_else(|| {
            Error::Unsupported("loaded sidecar does not export cuDNN symbols".into())
        })?;
        let func = cudnn.conv3d_ndhwc_f16.ok_or_else(|| {
            Error::Unsupported(
                "loaded sidecar does not export cudnn_conv3d_ndhwc_f16".into(),
            )
        })?;
        // SAFETY: Caller provides valid 5D NDHWC FP16 device buffers and scratch workspace on `stream`.
        let mut rc = unsafe {
            func(
                x_ndhwc as *const c_void,
                w_ndhwc as *const c_void,
                y_ndhwc as *mut c_void,
                n,
                c_in,
                d_in,
                h_in,
                w_in,
                c_out,
                kt,
                kh,
                kw,
                stride_t,
                stride_h,
                stride_w,
                pad_t_left,
                pad_t_right,
                pad_h,
                pad_w,
                dilation_t,
                dilation_h,
                dilation_w,
                workspace.ptr() as *mut c_void,
                workspace.bytes(),
                stream.raw(),
            )
        };
        if rc == CUDA_ERROR_MEMORY_ALLOCATION
            && prepare_cudnn_conv3d_dtype_with_varena(
                &self.sidecar,
                n,
                c_in,
                d_in,
                h_in,
                w_in,
                c_out,
                kt,
                kh,
                kw,
                stride_t,
                stride_h,
                stride_w,
                pad_t_left,
                pad_t_right,
                pad_h,
                pad_w,
                dilation_t,
                dilation_h,
                dilation_w,
                2,
                true,
                stream.raw() as u64,
            )?
            .is_some()
        {
            // SAFETY: `varena`-backed workspace was just bound for this 5D NDHWC FP16 Conv3d plan.
            rc = unsafe {
                func(
                    x_ndhwc as *const c_void,
                    w_ndhwc as *const c_void,
                    y_ndhwc as *mut c_void,
                    n,
                    c_in,
                    d_in,
                    h_in,
                    w_in,
                    c_out,
                    kt,
                    kh,
                    kw,
                    stride_t,
                    stride_h,
                    stride_w,
                    pad_t_left,
                    pad_t_right,
                    pad_h,
                    pad_w,
                    dilation_t,
                    dilation_h,
                    dilation_w,
                    workspace.ptr() as *mut c_void,
                    workspace.bytes(),
                    stream.raw(),
                )
            };
        }
        if rc == 801 {
            return Err(Error::Unsupported(
                "cudnn_conv3d_ndhwc_f16 declined shape".into(),
            ));
        }
        check_cu("cudnn_conv3d_ndhwc_f16", rc)
    }

    /// Execute native FP16 cuDNN 9 5D NCDHW Graph Conv3d with `varena`-backed workspace & scratch.
    #[allow(clippy::too_many_arguments)]
    pub fn cudnn_conv3d_ncdhw_f16(
        &self,
        x: CuDevicePtr,
        w: CuDevicePtr,
        y: CuDevicePtr,
        n: i32,
        c_in: i32,
        d_in: i32,
        h_in: i32,
        w_in: i32,
        c_out: i32,
        kt: i32,
        kh: i32,
        kw: i32,
        stride_t: i32,
        stride_h: i32,
        stride_w: i32,
        pad_t_left: i32,
        pad_t_right: i32,
        pad_h: i32,
        pad_w: i32,
        dilation_t: i32,
        dilation_h: i32,
        dilation_w: i32,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        let cudnn = self.sidecar.cudnn().ok_or_else(|| {
            Error::Unsupported("loaded sidecar does not export cuDNN symbols".into())
        })?;
        let func = cudnn.conv3d_f16_ex.ok_or_else(|| {
            Error::Unsupported("loaded sidecar does not export cudnn_conv3d_f16_ex".into())
        })?;
        // SAFETY: Caller supplies valid 5D NCDHW FP16 device buffers and workspace on `stream`.
        let mut rc = unsafe {
            func(
                x as *const c_void,
                w as *const c_void,
                y as *mut c_void,
                n,
                c_in,
                d_in,
                h_in,
                w_in,
                c_out,
                kt,
                kh,
                kw,
                stride_t,
                stride_h,
                stride_w,
                pad_t_left,
                pad_t_right,
                pad_h,
                pad_w,
                dilation_t,
                dilation_h,
                dilation_w,
                std::ptr::null_mut(),
                0,
                workspace.ptr() as *mut c_void,
                workspace.bytes(),
                stream.raw(),
            )
        };
        if rc == CUDA_ERROR_MEMORY_ALLOCATION
            && let Some((_ws_needed, ndhwc_scratch_needed)) =
                prepare_cudnn_conv3d_dtype_with_varena(
                    &self.sidecar,
                    n,
                    c_in,
                    d_in,
                    h_in,
                    w_in,
                    c_out,
                    kt,
                    kh,
                    kw,
                    stride_t,
                    stride_h,
                    stride_w,
                    pad_t_left,
                    pad_t_right,
                    pad_h,
                    pad_w,
                    dilation_t,
                    dilation_h,
                    dilation_w,
                    2,
                    false,
                    stream.raw() as u64,
                )?
        {
            if ndhwc_scratch_needed > MAX_PERSISTENT_CUDNN_CONV_SCRATCH_BYTES {
                let transient = TransientCudnnScratch::alloc(
                    cudnn_stream_device(stream.raw() as u64),
                    ndhwc_scratch_needed,
                    stream.raw() as u64,
                )?;
                // SAFETY: `transient` is a live `varena::working` buffer valid on `stream`.
                rc = unsafe {
                    func(
                        x as *const c_void,
                        w as *const c_void,
                        y as *mut c_void,
                        n,
                        c_in,
                        d_in,
                        h_in,
                        w_in,
                        c_out,
                        kt,
                        kh,
                        kw,
                        stride_t,
                        stride_h,
                        stride_w,
                        pad_t_left,
                        pad_t_right,
                        pad_h,
                        pad_w,
                        dilation_t,
                        dilation_h,
                        dilation_w,
                        transient.ptr as *mut c_void,
                        transient.bytes,
                        workspace.ptr() as *mut c_void,
                        workspace.bytes(),
                        stream.raw(),
                    )
                };
            } else {
                // SAFETY: Persistent `varena`-backed workspace & NDHWC scratch were just bound.
                rc = unsafe {
                    func(
                        x as *const c_void,
                        w as *const c_void,
                        y as *mut c_void,
                        n,
                        c_in,
                        d_in,
                        h_in,
                        w_in,
                        c_out,
                        kt,
                        kh,
                        kw,
                        stride_t,
                        stride_h,
                        stride_w,
                        pad_t_left,
                        pad_t_right,
                        pad_h,
                        pad_w,
                        dilation_t,
                        dilation_h,
                        dilation_w,
                        std::ptr::null_mut(),
                        0,
                        workspace.ptr() as *mut c_void,
                        workspace.bytes(),
                        stream.raw(),
                    )
                };
            }
        }
        if rc == 801 {
            return Err(Error::Unsupported(
                "strassen_cudnn_conv3d_ncdhw_f16 declined shape".into(),
            ));
        }
        check_cu("strassen_cudnn_conv3d_ncdhw_f16", rc)
    }

    /// Execute native cuDNN 9 5D NDHWC Graph Conv3d (BF16 or FP32) with native asymmetric
    /// causal temporal padding `(pad_t_left, pad_t_right)`. All workspace flows through `varena`.
    #[allow(clippy::too_many_arguments)]
    pub fn cudnn_conv3d_ndhwc(
        &self,
        is_f32: bool,
        x_ndhwc: CuDevicePtr,
        w_ndhwc: CuDevicePtr,
        y_ndhwc: CuDevicePtr,
        n: i32,
        c_in: i32,
        d_in: i32,
        h_in: i32,
        w_in: i32,
        c_out: i32,
        kt: i32,
        kh: i32,
        kw: i32,
        stride_t: i32,
        stride_h: i32,
        stride_w: i32,
        pad_t_left: i32,
        pad_t_right: i32,
        pad_h: i32,
        pad_w: i32,
        dilation_t: i32,
        dilation_h: i32,
        dilation_w: i32,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        let cudnn = self.sidecar.cudnn().ok_or_else(|| {
            Error::Unsupported("loaded sidecar does not export cuDNN symbols".into())
        })?;
        let func = if is_f32 {
            cudnn.conv3d_ndhwc_f32
        } else {
            cudnn.conv3d_ndhwc_bf16
        }
        .ok_or_else(|| {
            Error::Unsupported("loaded sidecar does not export strassen_cudnn_conv3d_ndhwc_*".into())
        })?;
        // SAFETY: Caller provides valid 5D NDHWC device buffers and scratch workspace on `stream`.
        let mut rc = unsafe {
            func(
                x_ndhwc as *const c_void,
                w_ndhwc as *const c_void,
                y_ndhwc as *mut c_void,
                n,
                c_in,
                d_in,
                h_in,
                w_in,
                c_out,
                kt,
                kh,
                kw,
                stride_t,
                stride_h,
                stride_w,
                pad_t_left,
                pad_t_right,
                pad_h,
                pad_w,
                dilation_t,
                dilation_h,
                dilation_w,
                workspace.ptr() as *mut c_void,
                workspace.bytes(),
                stream.raw(),
            )
        };
        if rc == CUDA_ERROR_MEMORY_ALLOCATION
            && prepare_cudnn_conv3d_with_varena(
                &self.sidecar,
                n,
                c_in,
                d_in,
                h_in,
                w_in,
                c_out,
                kt,
                kh,
                kw,
                stride_t,
                stride_h,
                stride_w,
                pad_t_left,
                pad_t_right,
                pad_h,
                pad_w,
                dilation_t,
                dilation_h,
                dilation_w,
                is_f32,
                true,
                stream.raw() as u64,
            )?
            .is_some()
        {
            // SAFETY: `varena`-backed workspace was just bound for this 5D NDHWC Conv3d plan.
            rc = unsafe {
                func(
                    x_ndhwc as *const c_void,
                    w_ndhwc as *const c_void,
                    y_ndhwc as *mut c_void,
                    n,
                    c_in,
                    d_in,
                    h_in,
                    w_in,
                    c_out,
                    kt,
                    kh,
                    kw,
                    stride_t,
                    stride_h,
                    stride_w,
                    pad_t_left,
                    pad_t_right,
                    pad_h,
                    pad_w,
                    dilation_t,
                    dilation_h,
                    dilation_w,
                    workspace.ptr() as *mut c_void,
                    workspace.bytes(),
                    stream.raw(),
                )
            };
        }
        if rc == 801 {
            return Err(Error::Unsupported(
                "strassen_cudnn_conv3d_ndhwc declined shape".into(),
            ));
        }
        check_cu("strassen_cudnn_conv3d_ndhwc", rc)
    }

    /// Execute native cuDNN 9 5D NCDHW Graph Conv3d (BF16 or FP32) with `varena`-backed
    /// workspace and NDHWC transpose scratch (persistent up to 256 MiB, transient above).
    #[allow(clippy::too_many_arguments)]
    pub fn cudnn_conv3d_ncdhw(
        &self,
        is_f32: bool,
        x: CuDevicePtr,
        w: CuDevicePtr,
        y: CuDevicePtr,
        n: i32,
        c_in: i32,
        d_in: i32,
        h_in: i32,
        w_in: i32,
        c_out: i32,
        kt: i32,
        kh: i32,
        kw: i32,
        stride_t: i32,
        stride_h: i32,
        stride_w: i32,
        pad_t_left: i32,
        pad_t_right: i32,
        pad_h: i32,
        pad_w: i32,
        dilation_t: i32,
        dilation_h: i32,
        dilation_w: i32,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        let cudnn = self.sidecar.cudnn().ok_or_else(|| {
            Error::Unsupported("loaded sidecar does not export cuDNN symbols".into())
        })?;
        let func = if is_f32 {
            cudnn.conv3d_f32_ex
        } else {
            cudnn.conv3d_bf16_ex
        }
        .ok_or_else(|| {
            Error::Unsupported("loaded sidecar does not export strassen_cudnn_conv3d_*_ex".into())
        })?;
        // SAFETY: Caller supplies valid 5D NCDHW device buffers and workspace on `stream`.
        let mut rc = unsafe {
            func(
                x as *const c_void,
                w as *const c_void,
                y as *mut c_void,
                n,
                c_in,
                d_in,
                h_in,
                w_in,
                c_out,
                kt,
                kh,
                kw,
                stride_t,
                stride_h,
                stride_w,
                pad_t_left,
                pad_t_right,
                pad_h,
                pad_w,
                dilation_t,
                dilation_h,
                dilation_w,
                std::ptr::null_mut(),
                0,
                workspace.ptr() as *mut c_void,
                workspace.bytes(),
                stream.raw(),
            )
        };
        if rc == CUDA_ERROR_MEMORY_ALLOCATION
            && let Some((_ws_needed, ndhwc_scratch_needed)) = prepare_cudnn_conv3d_with_varena(
                &self.sidecar,
                n,
                c_in,
                d_in,
                h_in,
                w_in,
                c_out,
                kt,
                kh,
                kw,
                stride_t,
                stride_h,
                stride_w,
                pad_t_left,
                pad_t_right,
                pad_h,
                pad_w,
                dilation_t,
                dilation_h,
                dilation_w,
                is_f32,
                false,
                stream.raw() as u64,
            )?
        {
            if ndhwc_scratch_needed > MAX_PERSISTENT_CUDNN_CONV_SCRATCH_BYTES {
                let transient = TransientCudnnScratch::alloc(
                    cudnn_stream_device(stream.raw() as u64),
                    ndhwc_scratch_needed,
                    stream.raw() as u64,
                )?;
                // SAFETY: `transient` is a live `varena::working` buffer valid on `stream`.
                rc = unsafe {
                    func(
                        x as *const c_void,
                        w as *const c_void,
                        y as *mut c_void,
                        n,
                        c_in,
                        d_in,
                        h_in,
                        w_in,
                        c_out,
                        kt,
                        kh,
                        kw,
                        stride_t,
                        stride_h,
                        stride_w,
                        pad_t_left,
                        pad_t_right,
                        pad_h,
                        pad_w,
                        dilation_t,
                        dilation_h,
                        dilation_w,
                        transient.ptr as *mut c_void,
                        transient.bytes,
                        workspace.ptr() as *mut c_void,
                        workspace.bytes(),
                        stream.raw(),
                    )
                };
            } else {
                // SAFETY: Persistent `varena`-backed workspace & NDHWC scratch were just bound.
                rc = unsafe {
                    func(
                        x as *const c_void,
                        w as *const c_void,
                        y as *mut c_void,
                        n,
                        c_in,
                        d_in,
                        h_in,
                        w_in,
                        c_out,
                        kt,
                        kh,
                        kw,
                        stride_t,
                        stride_h,
                        stride_w,
                        pad_t_left,
                        pad_t_right,
                        pad_h,
                        pad_w,
                        dilation_t,
                        dilation_h,
                        dilation_w,
                        std::ptr::null_mut(),
                        0,
                        workspace.ptr() as *mut c_void,
                        workspace.bytes(),
                        stream.raw(),
                    )
                };
            }
        }
        if rc == 801 {
            return Err(Error::Unsupported(
                "strassen_cudnn_conv3d_ncdhw declined shape".into(),
            ));
        }
        check_cu("strassen_cudnn_conv3d_ncdhw", rc)
    }

    /// Pre-build and cache a cuDNN 9 Composite SDPA execution plan OUTSIDE CUDA Graph capture.
    #[allow(clippy::too_many_arguments)]
    pub fn cudnn_sdpa_prepare(
        &self,
        batch: i32,
        heads: i32,
        seq_q: i32,
        seq_k: i32,
        head_dim: i32,
        q_seq_stride: i64,
        k_seq_stride: i64,
        v_seq_stride: i64,
        o_seq_stride: i64,
    ) -> Result<()> {
        let cudnn = self.sidecar.cudnn().ok_or_else(|| {
            Error::Kernel("loaded sidecar does not export strassen_cudnn_sdpa_* symbols".into())
        })?;
        if cudnn.sdpa_workspace_bytes.is_some() && cudnn.set_external_workspace.is_some() {
            if prepare_cudnn_sdpa_with_varena(
                &self.sidecar,
                batch,
                heads,
                seq_q,
                seq_k,
                head_dim,
                q_seq_stride,
                k_seq_stride,
                v_seq_stride,
                o_seq_stride,
                false,
                0,
            )? {
                return Ok(());
            }
            return Err(Error::Unsupported(format!(
                "cudnn_sdpa_prepare declined shape (B={batch}, H={heads}, S_q={seq_q}, S_k={seq_k}, D={head_dim})"
            )));
        }
        // SAFETY: Validated positive shape/stride metadata for plan caching outside capture.
        check_cu("cudnn_sdpa_prepare", unsafe {
            (cudnn.sdpa_prepare)(
                batch,
                heads,
                seq_q,
                seq_k,
                head_dim,
                q_seq_stride,
                k_seq_stride,
                v_seq_stride,
                o_seq_stride,
            )
        })
    }

    /// Query exact `cudnn-frontend` SDPA workspace bytes (MHA/GQA, BF16/FP16) with zero GPU alloc.
    /// Returns `Ok(None)` when cuDNN is unavailable or declines the shape (never fabricates `0`).
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_workspace_bytes(
        &self, batch: i32, h_q: i32, h_kv: i32, seq_q: i32, seq_k: i32, head_dim: i32, causal: bool, is_f16: bool,
    ) -> Result<Option<u64>> {
        if batch <= 0 || h_q <= 0 || h_kv <= 0 || seq_q <= 0 || seq_k <= 0 || head_dim <= 0 || h_q % h_kv != 0 {
            return Ok(None);
        }
        let Some(cudnn) = self.sidecar.cudnn() else { return Ok(None); };
        let (q_s, kv_s) = (i64::from(h_q) * i64::from(head_dim), i64::from(h_kv) * i64::from(head_dim));
        if h_q == h_kv && let Some(f) = if is_f16 { cudnn.sdpa_f16_workspace_bytes } else { cudnn.sdpa_workspace_bytes } {
            // SAFETY: Validated positive dims/strides; sidecar workspace query performs zero GPU allocation.
            let ws = unsafe { f(batch, h_q, seq_q, seq_k, head_dim, q_s, kv_s, kv_s, q_s, c_int::from(causal)) };
            return Ok((ws >= 0).then_some(ws as u64));
        }
        let desc = StrassenCudnnSdpaDesc {
            dtype: if is_f16 { StrassenCudnnSdpaDesc::DTYPE_F16 } else { StrassenCudnnSdpaDesc::DTYPE_BF16 },
            batch, h_q, h_kv, seq_q, seq_k, head_dim, causal: i32::from(causal),
            q_batch_stride: -1, q_seq_stride: q_s, k_batch_stride: -1, k_seq_stride: kv_s,
            v_batch_stride: -1, v_seq_stride: kv_s, o_batch_stride: -1, o_seq_stride: q_s,
            has_bias: 0, bias_b: 0, bias_h: 0, bias_q: 0, bias_k: 0, bias_is_f32: 0,
        };
        let mut ws: usize = 0;
        // SAFETY: `desc` and `ws` are valid stack values; `sdpa_prepare_desc` performs zero GPU allocation.
        let rc = unsafe { (cudnn.sdpa_prepare_desc)(&desc, &mut ws) };
        Ok((rc == 0).then_some(ws as u64))
    }

    /// Query exact `cudnn-frontend` Conv2d workspace + layout-transpose scratch bytes (zero GPU alloc).
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_workspace_bytes(
        &self, n: i32, c_in: i32, h_in: i32, w_in: i32, c_out: i32, kh: i32, kw: i32,
        sh: i32, sw: i32, ph: i32, pw: i32, dh: i32, dw: i32, is_nhwc: bool, is_f16: bool,
    ) -> Result<Option<u64>> {
        let Some(f) = self.sidecar.cudnn().and_then(|c| if is_f16 { c.conv2d_f16_workspace_bytes } else { c.conv2d_workspace_bytes }) else {
            return Ok(None);
        };
        let mut scratch: usize = 0;
        // SAFETY: Sidecar Conv2d workspace query performs zero GPU allocation; `scratch` is a valid out-pointer.
        let ws = unsafe { f(n, c_in, h_in, w_in, c_out, kh, kw, sh, sw, ph, pw, dh, dw, c_int::from(is_nhwc), &mut scratch) };
        Ok((ws >= 0).then_some((ws as u64).saturating_add(scratch as u64)))
    }

    /// Query exact `cudnn-frontend` 5D Conv3d workspace + layout-transpose scratch bytes (`dtype_code`: 0=BF16, 1=F32, 2=FP16).
    #[allow(clippy::too_many_arguments)]
    pub fn conv3d_workspace_bytes(
        &self, n: i32, c_in: i32, d_in: i32, h_in: i32, w_in: i32, c_out: i32, kt: i32, kh: i32, kw: i32,
        st: i32, sh: i32, sw: i32, ptl: i32, ptr: i32, ph: i32, pw: i32, dlt: i32, dlh: i32, dlw: i32,
        dtype_code: c_int, is_ndhwc: bool,
    ) -> Result<Option<u64>> {
        let Some(f) = self.sidecar.cudnn().and_then(|c| c.conv3d_workspace_bytes) else { return Ok(None); };
        let mut scratch: usize = 0;
        // SAFETY: Sidecar 5D Conv3d workspace query performs zero GPU allocation; `scratch` is a valid out-pointer.
        let ws = unsafe { f(n, c_in, d_in, h_in, w_in, c_out, kt, kh, kw, st, sh, sw, ptl, ptr, ph, pw, dlt, dlh, dlw, dtype_code, c_int::from(is_ndhwc), &mut scratch) };
        Ok((ws >= 0).then_some((ws as u64).saturating_add(scratch as u64)))
    }

    /// Run cuDNN 9 Flash SDPA (`sm_90` WGMMA FA3 / `sm_100`/`sm_103` `tcgen05` UMMA),
    /// falling back seamlessly to `flash_attention_d128` whenever cuDNN 9 is unavailable
    /// or declines the shape.
    #[allow(clippy::too_many_arguments)]
    pub fn cudnn_sdpa_bf16(
        &self,
        q: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        out: CuDevicePtr,
        batch: i32,
        heads: i32,
        seq_q: i32,
        seq_k: i32,
        head_dim: i32,
        q_seq_stride: i64,
        k_seq_stride: i64,
        v_seq_stride: i64,
        o_seq_stride: i64,
        scale: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        if let Some(cudnn) = self.sidecar.cudnn() {
            // SAFETY: Caller supplies valid Q/K/V/O device buffers matching sequence lengths & strides.
            let mut rc = unsafe {
                (cudnn.sdpa_bf16)(
                    q as *const c_void,
                    k as *const c_void,
                    v as *const c_void,
                    out as *mut c_void,
                    batch,
                    heads,
                    seq_q,
                    seq_k,
                    head_dim,
                    q_seq_stride,
                    k_seq_stride,
                    v_seq_stride,
                    o_seq_stride,
                    scale,
                    stream.raw(),
                )
            };
            if rc == CUDA_ERROR_MEMORY_ALLOCATION
                && prepare_cudnn_sdpa_with_varena(
                    &self.sidecar,
                    batch,
                    heads,
                    seq_q,
                    seq_k,
                    head_dim,
                    q_seq_stride,
                    k_seq_stride,
                    v_seq_stride,
                    o_seq_stride,
                    false,
                    stream.raw() as u64,
                )?
            {
                // SAFETY: `varena`-backed workspace was just bound for this plan.
                rc = unsafe {
                    (cudnn.sdpa_bf16)(
                        q as *const c_void,
                        k as *const c_void,
                        v as *const c_void,
                        out as *mut c_void,
                        batch,
                        heads,
                        seq_q,
                        seq_k,
                        head_dim,
                        q_seq_stride,
                        k_seq_stride,
                        v_seq_stride,
                        o_seq_stride,
                        scale,
                        stream.raw(),
                    )
                };
            }
            if rc == 0 {
                crate::v1::telemetry::inc_attn_cudnn9();
                return Ok(());
            }
            crate::v1::telemetry::inc_attn_cudnn9_fallback_fa2();
            static WARN_CUDNN_SDPA_FALLBACK: Once = Once::new();
            WARN_CUDNN_SDPA_FALLBACK.call_once(|| {
                tracing::warn!(
                    rc,
                    batch,
                    heads,
                    seq_q,
                    seq_k,
                    head_dim,
                    "cuDNN 9 Flash SDPA declined shape; falling back to Strassen flash_sdpa_bf16"
                );
            });
        }
        self.flash_sdpa_bf16(
            q,
            k,
            v,
            out,
            batch,
            heads,
            seq_q,
            seq_k,
            head_dim,
            q_seq_stride,
            k_seq_stride,
            v_seq_stride,
            o_seq_stride,
            scale,
            stream,
        )
    }

    /// Run cuDNN 9 FP16 Flash SDPA, falling back cleanly to `flash_attention_f16`
    /// whenever cuDNN 9 is unavailable or declines the shape.
    #[allow(clippy::too_many_arguments)]
    pub fn cudnn_sdpa_f16(
        &self,
        q: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        out: CuDevicePtr,
        batch: i32,
        heads: i32,
        seq_q: i32,
        seq_k: i32,
        head_dim: i32,
        q_seq_stride: i64,
        k_seq_stride: i64,
        v_seq_stride: i64,
        o_seq_stride: i64,
        scale: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        if let Some(cudnn) = self.sidecar.cudnn()
            && let Some(func) = cudnn.sdpa_f16
        {
            // SAFETY: Caller supplies valid FP16 Q/K/V/O device buffers matching sequence lengths & strides.
            let mut rc = unsafe {
                func(
                    q as *const c_void,
                    k as *const c_void,
                    v as *const c_void,
                    out as *mut c_void,
                    batch,
                    heads,
                    seq_q,
                    seq_k,
                    head_dim,
                    q_seq_stride,
                    k_seq_stride,
                    v_seq_stride,
                    o_seq_stride,
                    scale,
                    stream.raw(),
                )
            };
            if rc == CUDA_ERROR_MEMORY_ALLOCATION
                && prepare_cudnn_sdpa_f16_with_varena(
                    &self.sidecar,
                    batch,
                    heads,
                    seq_q,
                    seq_k,
                    head_dim,
                    q_seq_stride,
                    k_seq_stride,
                    v_seq_stride,
                    o_seq_stride,
                    false,
                    stream.raw() as u64,
                )?
            {
                // SAFETY: `varena`-backed workspace was just bound for this FP16 SDPA plan.
                rc = unsafe {
                    func(
                        q as *const c_void,
                        k as *const c_void,
                        v as *const c_void,
                        out as *mut c_void,
                        batch,
                        heads,
                        seq_q,
                        seq_k,
                        head_dim,
                        q_seq_stride,
                        k_seq_stride,
                        v_seq_stride,
                        o_seq_stride,
                        scale,
                        stream.raw(),
                    )
                };
            }
            if rc == 0 {
                crate::v1::telemetry::inc_attn_cudnn9();
                return Ok(());
            }
            crate::v1::telemetry::inc_attn_cudnn9_fallback_fa2();
        }
        self.flash_sdpa_f16_scalar(
            q,
            k,
            v,
            out,
            batch,
            heads,
            seq_q,
            seq_k,
            head_dim,
            q_seq_stride,
            k_seq_stride,
            v_seq_stride,
            o_seq_stride,
            scale,
            stream,
        )
    }

    /// Run cuDNN 9 bottom-right causal FP16 Flash SDPA (`row + (S_k - S_q) >= col`).
    #[allow(clippy::too_many_arguments)]
    pub fn cudnn_sdpa_causal_f16(
        &self,
        q: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        out: CuDevicePtr,
        batch: i32,
        heads: i32,
        seq_q: i32,
        seq_k: i32,
        head_dim: i32,
        q_seq_stride: i64,
        k_seq_stride: i64,
        v_seq_stride: i64,
        o_seq_stride: i64,
        scale: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self
            .sidecar
            .cudnn()
            .and_then(|c| c.sdpa_causal_f16)
            .ok_or_else(|| {
                Error::Unsupported(
                    "loaded sidecar does not export cudnn_sdpa_causal_f16".into(),
                )
            })?;
        // SAFETY: Caller supplies valid FP16 Q/K/V/O device buffers matching sequence lengths & strides.
        let mut rc = unsafe {
            func(
                q as *const c_void,
                k as *const c_void,
                v as *const c_void,
                out as *mut c_void,
                batch,
                heads,
                seq_q,
                seq_k,
                head_dim,
                q_seq_stride,
                k_seq_stride,
                v_seq_stride,
                o_seq_stride,
                scale,
                stream.raw(),
            )
        };
        if rc == CUDA_ERROR_MEMORY_ALLOCATION
            && prepare_cudnn_sdpa_f16_with_varena(
                &self.sidecar,
                batch,
                heads,
                seq_q,
                seq_k,
                head_dim,
                q_seq_stride,
                k_seq_stride,
                v_seq_stride,
                o_seq_stride,
                true,
                stream.raw() as u64,
            )?
        {
            // SAFETY: `varena`-backed workspace was just bound for this causal FP16 SDPA plan.
            rc = unsafe {
                func(
                    q as *const c_void,
                    k as *const c_void,
                    v as *const c_void,
                    out as *mut c_void,
                    batch,
                    heads,
                    seq_q,
                    seq_k,
                    head_dim,
                    q_seq_stride,
                    k_seq_stride,
                    v_seq_stride,
                    o_seq_stride,
                    scale,
                    stream.raw(),
                )
            };
        }
        if rc == 0 {
            crate::v1::telemetry::inc_attn_cudnn9_causal();
            return Ok(());
        }
        if rc == 801 {
            return Err(Error::Unsupported(format!(
                "cudnn_sdpa_causal_f16 declined shape (B={batch}, H={heads}, S_q={seq_q}, S_k={seq_k}, D={head_dim})"
            )));
        }
        check_cu("cudnn_sdpa_causal_f16", rc)
    }

    /// Pre-build and cache a cuDNN 9 bottom-right causal SDPA execution plan OUTSIDE CUDA Graph capture.
    #[allow(clippy::too_many_arguments)]
    pub fn cudnn_sdpa_causal_prepare(
        &self,
        batch: i32,
        heads: i32,
        seq_q: i32,
        seq_k: i32,
        head_dim: i32,
        q_seq_stride: i64,
        k_seq_stride: i64,
        v_seq_stride: i64,
        o_seq_stride: i64,
    ) -> Result<()> {
        let cudnn = self.sidecar.cudnn().ok_or_else(|| {
            Error::Unsupported(
                "loaded sidecar does not export cudnn_sdpa_causal_prepare".into(),
            )
        })?;
        let func = cudnn.sdpa_causal_prepare.ok_or_else(|| {
            Error::Unsupported(
                "loaded sidecar does not export cudnn_sdpa_causal_prepare".into(),
            )
        })?;
        if cudnn.sdpa_workspace_bytes.is_some() && cudnn.set_external_workspace.is_some() {
            if prepare_cudnn_sdpa_with_varena(
                &self.sidecar,
                batch,
                heads,
                seq_q,
                seq_k,
                head_dim,
                q_seq_stride,
                k_seq_stride,
                v_seq_stride,
                o_seq_stride,
                true,
                0,
            )? {
                return Ok(());
            }
            return Err(Error::Unsupported(format!(
                "cudnn_sdpa_causal_prepare declined shape (B={batch}, H={heads}, S_q={seq_q}, S_k={seq_k}, D={head_dim})"
            )));
        }
        // SAFETY: Validated positive shape/stride metadata for plan caching outside capture.
        let rc = unsafe {
            func(
                batch,
                heads,
                seq_q,
                seq_k,
                head_dim,
                q_seq_stride,
                k_seq_stride,
                v_seq_stride,
                o_seq_stride,
            )
        };
        if rc == 801 {
            return Err(Error::Unsupported(format!(
                "cudnn_sdpa_causal_prepare declined shape (B={batch}, H={heads}, S_q={seq_q}, S_k={seq_k}, D={head_dim})"
            )));
        }
        check_cu("cudnn_sdpa_causal_prepare", rc)
    }

    /// Run cuDNN 9 bottom-right causal Flash SDPA (`row + (S_k - S_q) >= col`).
    ///
    /// Returns `Error::Unsupported` whenever the sidecar lacks causal cuDNN SDPA or cuDNN declines
    /// the shape (`cudaErrorNotSupported = 801`) so callers can fall back cleanly.
    #[allow(clippy::too_many_arguments)]
    pub fn cudnn_sdpa_causal_bf16(
        &self,
        q: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        out: CuDevicePtr,
        batch: i32,
        heads: i32,
        seq_q: i32,
        seq_k: i32,
        head_dim: i32,
        q_seq_stride: i64,
        k_seq_stride: i64,
        v_seq_stride: i64,
        o_seq_stride: i64,
        scale: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self
            .sidecar
            .cudnn()
            .and_then(|c| c.sdpa_causal_bf16)
            .ok_or_else(|| {
                Error::Unsupported(
                    "loaded sidecar does not export cudnn_sdpa_causal_bf16".into(),
                )
            })?;
        // SAFETY: Caller supplies valid Q/K/V/O device buffers matching sequence lengths & strides.
        let mut rc = unsafe {
            func(
                q as *const c_void,
                k as *const c_void,
                v as *const c_void,
                out as *mut c_void,
                batch,
                heads,
                seq_q,
                seq_k,
                head_dim,
                q_seq_stride,
                k_seq_stride,
                v_seq_stride,
                o_seq_stride,
                scale,
                stream.raw(),
            )
        };
        if rc == CUDA_ERROR_MEMORY_ALLOCATION
            && prepare_cudnn_sdpa_with_varena(
                &self.sidecar,
                batch,
                heads,
                seq_q,
                seq_k,
                head_dim,
                q_seq_stride,
                k_seq_stride,
                v_seq_stride,
                o_seq_stride,
                true,
                stream.raw() as u64,
            )?
        {
            // SAFETY: `varena`-backed workspace was just bound for this causal SDPA plan.
            rc = unsafe {
                func(
                    q as *const c_void,
                    k as *const c_void,
                    v as *const c_void,
                    out as *mut c_void,
                    batch,
                    heads,
                    seq_q,
                    seq_k,
                    head_dim,
                    q_seq_stride,
                    k_seq_stride,
                    v_seq_stride,
                    o_seq_stride,
                    scale,
                    stream.raw(),
                )
            };
        }
        if rc == 0 {
            crate::v1::telemetry::inc_attn_cudnn9_causal();
            return Ok(());
        }
        if rc == 801 {
            return Err(Error::Unsupported(format!(
                "cudnn_sdpa_causal_bf16 declined shape (B={batch}, H={heads}, S_q={seq_q}, S_k={seq_k}, D={head_dim})"
            )));
        }
        check_cu("cudnn_sdpa_causal_bf16", rc)
    }

    /// Pre-build and cache a cuDNN 9 NHWC Graph Conv2d execution plan + NHWC scratch OUTSIDE
    /// CUDA Graph capture for NCHW callers (`cudnn_conv2d_bf16`).
    #[allow(clippy::too_many_arguments)]
    pub fn cudnn_conv2d_prepare(
        &self,
        n: i32,
        c_in: i32,
        h_in: i32,
        w_in: i32,
        c_out: i32,
        kh: i32,
        kw: i32,
        stride_h: i32,
        stride_w: i32,
        pad_h: i32,
        pad_w: i32,
        dilation_h: i32,
        dilation_w: i32,
    ) -> Result<()> {
        let cudnn = self.sidecar.cudnn().ok_or_else(|| {
            Error::Kernel("loaded sidecar does not export cudnn_conv2d_prepare".into())
        })?;
        if cudnn.conv2d_workspace_bytes.is_some() && cudnn.set_external_workspace.is_some() {
            if prepare_cudnn_conv2d_with_varena(
                &self.sidecar,
                n,
                c_in,
                h_in,
                w_in,
                c_out,
                kh,
                kw,
                stride_h,
                stride_w,
                pad_h,
                pad_w,
                dilation_h,
                dilation_w,
                false,
                0,
            )?
            .is_some()
            {
                return Ok(());
            }
            return Err(Error::Unsupported(
                "cudnn_conv2d_prepare declined shape".into(),
            ));
        }
        let func = cudnn.conv2d_prepare.ok_or_else(|| {
            Error::Kernel("loaded sidecar does not export cudnn_conv2d_prepare".into())
        })?;
        // SAFETY: Validated positive shape/kernel metadata for NHWC Graph plan caching outside capture.
        check_cu("cudnn_conv2d_prepare", unsafe {
            func(
                n, c_in, h_in, w_in, c_out, kh, kw, stride_h, stride_w, pad_h, pad_w, dilation_h,
                dilation_w,
            )
        })
    }

    /// Pre-build and cache a cuDNN 9 native NHWC Graph Conv2d execution plan OUTSIDE CUDA Graph capture.
    #[allow(clippy::too_many_arguments)]
    pub fn cudnn_conv2d_nhwc_prepare(
        &self,
        n: i32,
        c_in: i32,
        h_in: i32,
        w_in: i32,
        c_out: i32,
        kh: i32,
        kw: i32,
        stride_h: i32,
        stride_w: i32,
        pad_h: i32,
        pad_w: i32,
        dilation_h: i32,
        dilation_w: i32,
    ) -> Result<()> {
        let cudnn = self.sidecar.cudnn().ok_or_else(|| {
            Error::Kernel(
                "loaded sidecar does not export cudnn_conv2d_nhwc_prepare".into(),
            )
        })?;
        if cudnn.conv2d_workspace_bytes.is_some() && cudnn.set_external_workspace.is_some() {
            if prepare_cudnn_conv2d_with_varena(
                &self.sidecar,
                n,
                c_in,
                h_in,
                w_in,
                c_out,
                kh,
                kw,
                stride_h,
                stride_w,
                pad_h,
                pad_w,
                dilation_h,
                dilation_w,
                true,
                0,
            )?
            .is_some()
            {
                return Ok(());
            }
            return Err(Error::Unsupported(
                "cudnn_conv2d_nhwc_prepare declined shape".into(),
            ));
        }
        let func = cudnn.conv2d_nhwc_prepare.ok_or_else(|| {
            Error::Kernel(
                "loaded sidecar does not export cudnn_conv2d_nhwc_prepare".into(),
            )
        })?;
        // SAFETY: Validated positive shape/kernel metadata for native NHWC Graph plan caching outside capture.
        check_cu("cudnn_conv2d_nhwc_prepare", unsafe {
            func(
                n, c_in, h_in, w_in, c_out, kh, kw, stride_h, stride_w, pad_h, pad_w, dilation_h,
                dilation_w,
            )
        })
    }

    /// Run cuDNN 9 NHWC Graph Tensor Core BF16 Conv2d directly on channels-last `[N, H, W, C]`
    /// activations and `[C_out, kH, kW, C_in]` weights.
    #[allow(clippy::too_many_arguments)]
    pub fn cudnn_conv2d_nhwc_bf16(
        &self,
        x_nhwc: CuDevicePtr,
        w_nhwc: CuDevicePtr,
        y_nhwc: CuDevicePtr,
        n: i32,
        c_in: i32,
        h_in: i32,
        w_in: i32,
        c_out: i32,
        kh: i32,
        kw: i32,
        stride_h: i32,
        stride_w: i32,
        pad_h: i32,
        pad_w: i32,
        dilation_h: i32,
        dilation_w: i32,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self
            .sidecar
            .cudnn()
            .and_then(|c| c.conv2d_nhwc_bf16)
            .ok_or_else(|| {
                Error::Kernel("loaded sidecar does not export cudnn_conv2d_nhwc_bf16".into())
            })?;
        // SAFETY: Caller supplies valid NHWC BF16 `x_nhwc`, `w_nhwc`, `y_nhwc` and scratch `workspace` on `stream`.
        let mut rc = unsafe {
            func(
                x_nhwc as *const c_void,
                w_nhwc as *const c_void,
                y_nhwc as *mut c_void,
                n,
                c_in,
                h_in,
                w_in,
                c_out,
                kh,
                kw,
                stride_h,
                stride_w,
                pad_h,
                pad_w,
                dilation_h,
                dilation_w,
                workspace.ptr() as *mut c_void,
                workspace.bytes(),
                stream.raw(),
            )
        };
        if rc == CUDA_ERROR_MEMORY_ALLOCATION
            && prepare_cudnn_conv2d_with_varena(
                &self.sidecar,
                n,
                c_in,
                h_in,
                w_in,
                c_out,
                kh,
                kw,
                stride_h,
                stride_w,
                pad_h,
                pad_w,
                dilation_h,
                dilation_w,
                true,
                stream.raw() as u64,
            )?
            .is_some()
        {
            // SAFETY: `varena`-backed workspace was just bound for this NHWC Conv2d plan.
            rc = unsafe {
                func(
                    x_nhwc as *const c_void,
                    w_nhwc as *const c_void,
                    y_nhwc as *mut c_void,
                    n,
                    c_in,
                    h_in,
                    w_in,
                    c_out,
                    kh,
                    kw,
                    stride_h,
                    stride_w,
                    pad_h,
                    pad_w,
                    dilation_h,
                    dilation_w,
                    workspace.ptr() as *mut c_void,
                    workspace.bytes(),
                    stream.raw(),
                )
            };
        }
        if rc == 801 {
            return Err(Error::Unsupported(
                "cudnn_conv2d_nhwc_bf16 declined shape (CUresult 801)".into(),
            ));
        }
        check_cu("cudnn_conv2d_nhwc_bf16", rc)
    }

    /// Run cuDNN 9 Tensor Core BF16 NCHW Conv2d (NHWC Graph fast path + tiled transpose, falling
    /// back cleanly to classic cuDNN CNN NCHW Conv2d).
    /// Returns `Err` if cuDNN 9 is unavailable or declines the shape so callers fall back
    /// cleanly to strip-tiled `im2col + CublasLt`.
    #[allow(clippy::too_many_arguments)]
    pub fn cudnn_conv2d_bf16(
        &self,
        x: CuDevicePtr,
        w: CuDevicePtr,
        y: CuDevicePtr,
        n: i32,
        c_in: i32,
        h_in: i32,
        w_in: i32,
        c_out: i32,
        kh: i32,
        kw: i32,
        stride_h: i32,
        stride_w: i32,
        pad_h: i32,
        pad_w: i32,
        dilation_h: i32,
        dilation_w: i32,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        let cudnn = self.sidecar.cudnn().ok_or_else(|| {
            Error::Kernel("loaded sidecar does not export cudnn_conv2d_bf16".into())
        })?;
        let func = cudnn.conv2d_bf16.ok_or_else(|| {
            Error::Kernel("loaded sidecar does not export cudnn_conv2d_bf16".into())
        })?;
        // SAFETY: Caller supplies valid NCHW BF16 `x`, `w`, `y` and scratch `workspace` on `stream`.
        let mut rc = unsafe {
            func(
                x as *const c_void,
                w as *const c_void,
                y as *mut c_void,
                n,
                c_in,
                h_in,
                w_in,
                c_out,
                kh,
                kw,
                stride_h,
                stride_w,
                pad_h,
                pad_w,
                dilation_h,
                dilation_w,
                workspace.ptr() as *mut c_void,
                workspace.bytes(),
                stream.raw(),
            )
        };
        if rc == CUDA_ERROR_MEMORY_ALLOCATION
            && let Some((_ws_needed, nhwc_scratch_needed)) = prepare_cudnn_conv2d_with_varena(
                &self.sidecar,
                n,
                c_in,
                h_in,
                w_in,
                c_out,
                kh,
                kw,
                stride_h,
                stride_w,
                pad_h,
                pad_w,
                dilation_h,
                dilation_w,
                false,
                stream.raw() as u64,
            )?
        {
            if nhwc_scratch_needed > MAX_PERSISTENT_CUDNN_CONV_SCRATCH_BYTES
                && let Some(func_ex) = cudnn.conv2d_bf16_ex
            {
                let transient = TransientCudnnScratch::alloc(
                    cudnn_stream_device(stream.raw() as u64),
                    nhwc_scratch_needed,
                    stream.raw() as u64,
                )?;
                // SAFETY: `transient` is a live `varena::working` buffer valid for `nhwc_scratch_needed` on `stream`.
                rc = unsafe {
                    func_ex(
                        x as *const c_void,
                        w as *const c_void,
                        y as *mut c_void,
                        n,
                        c_in,
                        h_in,
                        w_in,
                        c_out,
                        kh,
                        kw,
                        stride_h,
                        stride_w,
                        pad_h,
                        pad_w,
                        dilation_h,
                        dilation_w,
                        transient.ptr as *mut c_void,
                        transient.bytes,
                        workspace.ptr() as *mut c_void,
                        workspace.bytes(),
                        stream.raw(),
                    )
                };
            } else {
                // SAFETY: Persistent `varena`-backed workspace & NHWC scratch were just bound.
                rc = unsafe {
                    func(
                        x as *const c_void,
                        w as *const c_void,
                        y as *mut c_void,
                        n,
                        c_in,
                        h_in,
                        w_in,
                        c_out,
                        kh,
                        kw,
                        stride_h,
                        stride_w,
                        pad_h,
                        pad_w,
                        dilation_h,
                        dilation_w,
                        workspace.ptr() as *mut c_void,
                        workspace.bytes(),
                        stream.raw(),
                    )
                };
            }
        }
        if rc == 801 {
            return Err(Error::Unsupported(
                "cudnn_conv2d_bf16 declined shape (CUresult 801)".into(),
            ));
        }
        check_cu("cudnn_conv2d_bf16", rc)
    }

    /// Run cuDNN 9 NHWC Graph Tensor Core FP16 Conv2d directly on channels-last `[N, H, W, C]`
    /// activations and `[C_out, kH, kW, C_in]` weights.
    #[allow(clippy::too_many_arguments)]
    pub fn cudnn_conv2d_nhwc_f16(
        &self,
        x_nhwc: CuDevicePtr,
        w_nhwc: CuDevicePtr,
        y_nhwc: CuDevicePtr,
        n: i32,
        c_in: i32,
        h_in: i32,
        w_in: i32,
        c_out: i32,
        kh: i32,
        kw: i32,
        stride_h: i32,
        stride_w: i32,
        pad_h: i32,
        pad_w: i32,
        dilation_h: i32,
        dilation_w: i32,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self
            .sidecar
            .cudnn()
            .and_then(|c| c.conv2d_nhwc_f16)
            .ok_or_else(|| {
                Error::Unsupported(
                    "loaded sidecar does not export cudnn_conv2d_nhwc_f16".into(),
                )
            })?;
        // SAFETY: Caller supplies valid NHWC FP16 `x_nhwc`, `w_nhwc`, `y_nhwc` and scratch `workspace` on `stream`.
        let mut rc = unsafe {
            func(
                x_nhwc as *const c_void,
                w_nhwc as *const c_void,
                y_nhwc as *mut c_void,
                n,
                c_in,
                h_in,
                w_in,
                c_out,
                kh,
                kw,
                stride_h,
                stride_w,
                pad_h,
                pad_w,
                dilation_h,
                dilation_w,
                workspace.ptr() as *mut c_void,
                workspace.bytes(),
                stream.raw(),
            )
        };
        if rc == CUDA_ERROR_MEMORY_ALLOCATION
            && prepare_cudnn_conv2d_f16_with_varena(
                &self.sidecar,
                n,
                c_in,
                h_in,
                w_in,
                c_out,
                kh,
                kw,
                stride_h,
                stride_w,
                pad_h,
                pad_w,
                dilation_h,
                dilation_w,
                true,
                stream.raw() as u64,
            )?
            .is_some()
        {
            // SAFETY: `varena`-backed workspace was just bound for this FP16 NHWC Conv2d plan.
            rc = unsafe {
                func(
                    x_nhwc as *const c_void,
                    w_nhwc as *const c_void,
                    y_nhwc as *mut c_void,
                    n,
                    c_in,
                    h_in,
                    w_in,
                    c_out,
                    kh,
                    kw,
                    stride_h,
                    stride_w,
                    pad_h,
                    pad_w,
                    dilation_h,
                    dilation_w,
                    workspace.ptr() as *mut c_void,
                    workspace.bytes(),
                    stream.raw(),
                )
            };
        }
        if rc == 801 {
            return Err(Error::Unsupported(
                "cudnn_conv2d_nhwc_f16 declined shape (CUresult 801)".into(),
            ));
        }
        check_cu("cudnn_conv2d_nhwc_f16", rc)
    }

    /// Run cuDNN 9 Tensor Core FP16 NCHW Conv2d (NHWC Graph fast path + tiled transpose, falling
    /// back cleanly to classic cuDNN CNN NCHW Conv2d).
    #[allow(clippy::too_many_arguments)]
    pub fn cudnn_conv2d_f16(
        &self,
        x: CuDevicePtr,
        w: CuDevicePtr,
        y: CuDevicePtr,
        n: i32,
        c_in: i32,
        h_in: i32,
        w_in: i32,
        c_out: i32,
        kh: i32,
        kw: i32,
        stride_h: i32,
        stride_w: i32,
        pad_h: i32,
        pad_w: i32,
        dilation_h: i32,
        dilation_w: i32,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        let cudnn = self.sidecar.cudnn().ok_or_else(|| {
            Error::Unsupported("loaded sidecar does not export cudnn_conv2d_f16".into())
        })?;
        let func = cudnn.conv2d_f16.ok_or_else(|| {
            Error::Unsupported("loaded sidecar does not export cudnn_conv2d_f16".into())
        })?;
        // SAFETY: Caller supplies valid NCHW FP16 `x`, `w`, `y` and scratch `workspace` on `stream`.
        let mut rc = unsafe {
            func(
                x as *const c_void,
                w as *const c_void,
                y as *mut c_void,
                n,
                c_in,
                h_in,
                w_in,
                c_out,
                kh,
                kw,
                stride_h,
                stride_w,
                pad_h,
                pad_w,
                dilation_h,
                dilation_w,
                workspace.ptr() as *mut c_void,
                workspace.bytes(),
                stream.raw(),
            )
        };
        if rc == CUDA_ERROR_MEMORY_ALLOCATION
            && let Some((_ws_needed, nhwc_scratch_needed)) = prepare_cudnn_conv2d_f16_with_varena(
                &self.sidecar,
                n,
                c_in,
                h_in,
                w_in,
                c_out,
                kh,
                kw,
                stride_h,
                stride_w,
                pad_h,
                pad_w,
                dilation_h,
                dilation_w,
                false,
                stream.raw() as u64,
            )?
        {
            if nhwc_scratch_needed > MAX_PERSISTENT_CUDNN_CONV_SCRATCH_BYTES
                && let Some(func_ex) = cudnn.conv2d_f16_ex
            {
                let transient = TransientCudnnScratch::alloc(
                    cudnn_stream_device(stream.raw() as u64),
                    nhwc_scratch_needed,
                    stream.raw() as u64,
                )?;
                // SAFETY: `transient` is a live `varena::working` buffer valid on `stream`.
                rc = unsafe {
                    func_ex(
                        x as *const c_void,
                        w as *const c_void,
                        y as *mut c_void,
                        n,
                        c_in,
                        h_in,
                        w_in,
                        c_out,
                        kh,
                        kw,
                        stride_h,
                        stride_w,
                        pad_h,
                        pad_w,
                        dilation_h,
                        dilation_w,
                        transient.ptr as *mut c_void,
                        transient.bytes,
                        workspace.ptr() as *mut c_void,
                        workspace.bytes(),
                        stream.raw(),
                    )
                };
            } else {
                // SAFETY: Persistent `varena`-backed workspace & NHWC scratch were just bound.
                rc = unsafe {
                    func(
                        x as *const c_void,
                        w as *const c_void,
                        y as *mut c_void,
                        n,
                        c_in,
                        h_in,
                        w_in,
                        c_out,
                        kh,
                        kw,
                        stride_h,
                        stride_w,
                        pad_h,
                        pad_w,
                        dilation_h,
                        dilation_w,
                        workspace.ptr() as *mut c_void,
                        workspace.bytes(),
                        stream.raw(),
                    )
                };
            }
        }
        if rc == 801 {
            return Err(Error::Unsupported(
                "cudnn_conv2d_f16 declined shape (CUresult 801)".into(),
            ));
        }
        check_cu("cudnn_conv2d_f16", rc)
    }

    /// In-place row-broadcast FP16 bias add: `y[r, c] += bias[c]`.
    pub fn add_bias_f16(
        &self,
        y: CuDevicePtr,
        bias: CuDevicePtr,
        rows: i64,
        dim: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self.ew().add_bias_f16.ok_or_else(|| {
            Error::Unsupported(
                "loaded sidecar does not export add_bias_f16; rebuild sidecar".into(),
            )
        })?;
        // SAFETY: Caller supplies valid FP16 device buffers `y[rows, dim]` and `bias[dim]`.
        check_cu("add_bias_f16", unsafe {
            func(y as *mut c_void, bias as *const c_void, rows, dim, stream.raw())
        })
    }

    /// In-place row-broadcast BF16 bias add: `y[r, c] += bias[c]`.
    pub fn add_bias_bf16(
        &self,
        y: CuDevicePtr,
        bias: CuDevicePtr,
        rows: i64,
        dim: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self.ew().add_bias_bf16.ok_or_else(|| {
            Error::Kernel(
                "loaded sidecar does not export add_bias_bf16; rebuild with crates/kernels/scripts/build_sidecar.sh"
                    .into(),
            )
        })?;
        // SAFETY: Caller supplies valid BF16 device buffers `y[rows, dim]` and `bias[dim]`.
        check_cu("add_bias_bf16", unsafe {
            func(y as *mut c_void, bias as *const c_void, rows, dim, stream.raw())
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_bf16(
        &self,
        x: CuDevicePtr,
        weight: Option<CuDevicePtr>,
        out: CuDevicePtr,
        rows: i64,
        dim: i32,
        eps: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        let w_ptr = weight.map_or(std::ptr::null(), |p| p as *const c_void);
        // SAFETY: Caller supplies valid device pointers matching `(rows, dim)` on `stream`.
        check_cu("rms_norm_bf16", unsafe {
            (self.ew().rms_norm_bf16)(
                x as *const c_void,
                w_ptr,
                out as *mut c_void,
                rows,
                dim,
                eps,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_f16(
        &self,
        x: CuDevicePtr,
        weight: Option<CuDevicePtr>,
        out: CuDevicePtr,
        rows: i64,
        dim: i32,
        eps: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self.ew().rms_norm_f16.ok_or_else(|| {
            Error::Unsupported("loaded sidecar does not export rms_norm_f16".into())
        })?;
        let w_ptr = weight.map_or(std::ptr::null(), |p| p as *const c_void);
        // SAFETY: Caller supplies valid FP16 device pointers matching `(rows, dim)` on `stream`.
        check_cu("rms_norm_f16", unsafe {
            func(
                x as *const c_void,
                w_ptr,
                out as *mut c_void,
                rows,
                dim,
                eps,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qk_rms_norm_bf16(
        &self,
        x: CuDevicePtr,
        weight: CuDevicePtr,
        out: CuDevicePtr,
        tokens: i64,
        heads: i32,
        head_dim: i32,
        token_stride: i64,
        eps: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        // SAFETY: Caller supplies valid device pointers matching `(tokens, heads, head_dim)`.
        check_cu("qk_rms_norm_bf16", unsafe {
            (self.ew().qk_rms_norm_bf16)(
                x as *const c_void,
                weight as *const c_void,
                out as *mut c_void,
                tokens,
                heads,
                head_dim,
                token_stride,
                eps,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn adaln_modulate_bf16(
        &self,
        x: CuDevicePtr,
        shift: CuDevicePtr,
        scale: CuDevicePtr,
        out: CuDevicePtr,
        rows: i64,
        dim: i32,
        rows_per_batch: i64,
        eps: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        let shift_opt = (shift != 0).then_some(shift);
        let scale_opt = (scale != 0).then_some(scale);
        self.fused_adaln_layernorm_bf16(
            out,
            x,
            None,
            None,
            shift_opt,
            scale_opt,
            rows,
            dim,
            rows_per_batch,
            eps,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gated_residual_bf16(
        &self,
        x: CuDevicePtr,
        sub: CuDevicePtr,
        gate: Option<CuDevicePtr>,
        rows: i64,
        dim: i32,
        rows_per_batch: i64,
        stream: StreamHandle,
    ) -> Result<()> {
        self.fused_gate_residual_bf16(x, x, sub, gate, rows, dim, rows_per_batch, stream)
    }

    pub fn silu_bf16(
        &self,
        x: CuDevicePtr,
        out: CuDevicePtr,
        count: i64,
        stream: StreamHandle,
    ) -> Result<()> {
        // SAFETY: Caller supplies valid BF16 device buffers of `count` elements.
        check_cu("silu_bf16", unsafe {
            (self.ew().silu_bf16)(x as *const c_void, out as *mut c_void, count, stream.raw())
        })
    }

    pub fn silu_f16(
        &self,
        x: CuDevicePtr,
        out: CuDevicePtr,
        count: i64,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self.ew().silu_f16.ok_or_else(|| {
            Error::Unsupported("loaded sidecar does not export silu_f16".into())
        })?;
        // SAFETY: Caller supplies valid FP16 device buffers of `count` elements.
        check_cu("silu_f16", unsafe {
            func(x as *const c_void, out as *mut c_void, count, stream.raw())
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gated_residual_f16(
        &self,
        x: CuDevicePtr,
        sub: CuDevicePtr,
        gate: Option<CuDevicePtr>,
        rows: i64,
        dim: i32,
        rows_per_batch: i64,
        stream: StreamHandle,
    ) -> Result<()> {
        self.fused_gate_residual_f16(x, x, sub, gate, rows, dim, rows_per_batch, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn silu_mul_bf16(
        &self,
        gate_up: CuDevicePtr,
        up: Option<CuDevicePtr>,
        out: CuDevicePtr,
        rows: i64,
        inner_dim: i32,
        in_row_stride: i64,
        out_row_stride: i64,
        gate_first: bool,
        stream: StreamHandle,
    ) -> Result<()> {
        let up_ptr = up.map_or(std::ptr::null(), |p| p as *const c_void);
        // SAFETY: Caller supplies valid device buffers matching row count and strides.
        check_cu("swiglu_bf16", unsafe {
            (self.ew().silu_mul_bf16)(
                gate_up as *const c_void,
                up_ptr,
                out as *mut c_void,
                rows,
                inner_dim,
                in_row_stride,
                out_row_stride,
                i32::from(gate_first),
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_4d_bf16(
        &self,
        q: CuDevicePtr,
        k: Option<CuDevicePtr>,
        cos_table: CuDevicePtr,
        sin_table: CuDevicePtr,
        batch: i32,
        seq: i32,
        heads: i32,
        head_dim: i32,
        q_seq_stride: i64,
        k_seq_stride: i64,
        interleaved: bool,
        stream: StreamHandle,
    ) -> Result<()> {
        let k_ptr = k.map_or(std::ptr::null_mut(), |p| p as *mut c_void);
        // SAFETY: Caller supplies valid Q/K and precomputed f32 cos/sin tables.
        check_cu("rope_4d_bf16", unsafe {
            (self.ew().rope_4d_bf16)(
                q as *mut c_void,
                k_ptr,
                cos_table as *const f32,
                sin_table as *const f32,
                batch,
                seq,
                heads,
                head_dim,
                q_seq_stride,
                k_seq_stride,
                i32::from(interleaved),
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_sdpa_bf16(
        &self,
        q: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        out: CuDevicePtr,
        batch: i32,
        heads: i32,
        seq_q: i32,
        seq_k: i32,
        head_dim: i32,
        q_seq_stride: i64,
        k_seq_stride: i64,
        v_seq_stride: i64,
        o_seq_stride: i64,
        scale: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        // SAFETY: Caller supplies valid Q/K/V/O device buffers matching sequence lengths & strides.
        check_cu("flash_attention_d128", unsafe {
            (self.ew().flash_sdpa_bf16)(
                q as *const c_void,
                k as *const c_void,
                v as *const c_void,
                out as *mut c_void,
                batch,
                heads,
                seq_q,
                seq_k,
                head_dim,
                q_seq_stride,
                k_seq_stride,
                v_seq_stride,
                o_seq_stride,
                scale,
                stream.raw(),
            )
        })?;
        crate::v1::telemetry::inc_attn_fa2_mma();
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_sdpa_bf16_scalar(
        &self,
        q: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        out: CuDevicePtr,
        batch: i32,
        heads: i32,
        seq_q: i32,
        seq_k: i32,
        head_dim: i32,
        q_seq_stride: i64,
        k_seq_stride: i64,
        v_seq_stride: i64,
        o_seq_stride: i64,
        scale: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self
            .ew()
            .flash_sdpa_bf16_scalar
            .unwrap_or(self.ew().flash_sdpa_bf16);
        // SAFETY: Caller supplies valid Q/K/V/O device buffers matching sequence lengths & strides.
        check_cu("flash_attention_bf16", unsafe {
            func(
                q as *const c_void,
                k as *const c_void,
                v as *const c_void,
                out as *mut c_void,
                batch,
                heads,
                seq_q,
                seq_k,
                head_dim,
                q_seq_stride,
                k_seq_stride,
                v_seq_stride,
                o_seq_stride,
                scale,
                stream.raw(),
            )
        })?;
        crate::v1::telemetry::inc_attn_fa2_scalar();
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_sdpa_f16_scalar(
        &self,
        q: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        out: CuDevicePtr,
        batch: i32,
        heads: i32,
        seq_q: i32,
        seq_k: i32,
        head_dim: i32,
        q_seq_stride: i64,
        k_seq_stride: i64,
        v_seq_stride: i64,
        o_seq_stride: i64,
        scale: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self.ew().flash_sdpa_f16_scalar.ok_or_else(|| {
            Error::Unsupported(
                "loaded sidecar does not export flash_attention_f16".into(),
            )
        })?;
        // SAFETY: Caller supplies valid FP16 Q/K/V/O device buffers matching sequence lengths & strides.
        check_cu("flash_attention_f16", unsafe {
            func(
                q as *const c_void,
                k as *const c_void,
                v as *const c_void,
                out as *mut c_void,
                batch,
                heads,
                seq_q,
                seq_k,
                head_dim,
                q_seq_stride,
                k_seq_stride,
                v_seq_stride,
                o_seq_stride,
                scale,
                stream.raw(),
            )
        })?;
        crate::v1::telemetry::inc_attn_fa2_scalar();
        Ok(())
    }

    /// Whether the loaded sidecar exports consumer GeForce FP16-accum FlashAttention-2
    /// (`flash_attention_fp16acc` in `attn/flash_sdpa_fp16acc.cu`).
    #[inline]
    pub fn has_flash_sdpa_bf16_fp16acc(&self) -> bool {
        self.sidecar.has_flash_sdpa_bf16_fp16acc()
    }

    /// Launch consumer GeForce FP16-accum FlashAttention-2 (`flash_attention_fp16acc`):
    /// full-rate `mma.m16n8k16.f16.f16.f16.f16` on `sm_86`/`sm_89`/`sm_120`/`sm_121` accepting
    /// BF16 Q/K/V/O (`head_dim == 128`) directly with dynamic per-warp/per-tile scaling and exact
    /// FP32 online softmax + FP32 cross-tile output accumulation.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_sdpa_bf16_fp16acc(
        &self,
        q: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        out: CuDevicePtr,
        batch: i32,
        heads: i32,
        seq_q: i32,
        seq_k: i32,
        head_dim: i32,
        q_seq_stride: i64,
        k_seq_stride: i64,
        v_seq_stride: i64,
        o_seq_stride: i64,
        scale: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self.ew().flash_sdpa_bf16_fp16acc.ok_or_else(|| {
            Error::Kernel(
                "loaded sidecar does not export flash_attention_fp16acc; rebuild sidecar"
                    .into(),
            )
        })?;
        // SAFETY: Caller supplies valid Q/K/V/O device buffers matching sequence lengths & strides.
        check_cu("flash_attention_fp16acc", unsafe {
            func(
                q as *const c_void,
                k as *const c_void,
                v as *const c_void,
                out as *mut c_void,
                batch,
                heads,
                seq_q,
                seq_k,
                head_dim,
                q_seq_stride,
                k_seq_stride,
                v_seq_stride,
                o_seq_stride,
                scale,
                stream.raw(),
            )
        })?;
        crate::v1::telemetry::inc_attn_fa2_fp16();
        Ok(())
    }

    /// Quantize BF16 activations `[m, k]` via ConvRot-256 Hadamard into INT8 `q` + per-row f32 `scales`.
    #[allow(clippy::too_many_arguments)]
    pub fn int8_rotate_quantize(
        &self,
        x: CuDevicePtr,
        q: CuDevicePtr,
        scales: CuDevicePtr,
        m: i32,
        k: i32,
        prologue: Option<&CozyInt8Prologue>,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self.sidecar.quant().int8_rotate_quantize.ok_or_else(|| {
            Error::Kernel(
                "loaded sidecar does not export quantize_int8_hadamard; rebuild with COZY_RUNTIME_DIR + CUTLASS_DIR"
                    .into(),
            )
        })?;
        let prologue_ptr = prologue.map_or(std::ptr::null(), |p| p as *const CozyInt8Prologue);
        // SAFETY: Caller supplies valid device pointers matching `(m, k)` on `stream`.
        check_cu("quantize_int8_hadamard", unsafe {
            func(
                x as *const c_void,
                false,
                q as *mut i8,
                scales as *mut f32,
                m,
                k,
                prologue_ptr,
                stream.raw(),
            )
        })
    }

    /// Fused Prologue + Hadamard-256 rotation + INT8 rowwise quantization (`quantize_int8_hadamard`):
    /// fuses LayerNorm/RMSNorm + AdaLN `(1 + scale) + shift` + GeLU/SwiGLU/SiTU + ConvRot-256 + INT8 quant
    /// into a single kernel launch.
    #[allow(clippy::too_many_arguments)]
    pub fn rotate_quantize_prologue(
        &self,
        x: CuDevicePtr,
        x_half: bool,
        q: CuDevicePtr,
        scales: CuDevicePtr,
        m: i32,
        k: i32,
        prologue: &CozyInt8Prologue,
        stream: StreamHandle,
    ) -> Result<()> {
        let quant = self.sidecar.quant();
        let func = quant
            .int8_rotate_quantize_prologue
            .or(quant.int8_rotate_quantize)
            .ok_or_else(|| {
                Error::Kernel(
                    "loaded sidecar does not export quantize_int8_hadamard; rebuild with COZY_RUNTIME_DIR"
                        .into(),
                )
            })?;
        // SAFETY: Caller supplies valid device pointers matching `(m, k)` and `prologue` on `stream`.
        check_cu("quantize_int8_hadamard", unsafe {
            func(
                x as *const c_void,
                x_half,
                q as *mut i8,
                scales as *mut f32,
                m,
                k,
                prologue as *const CozyInt8Prologue,
                stream.raw(),
            )
        })
    }

    /// Quantize BF16/FP16 activations `[m, k]` (with optional fused [`CozyInt8Prologue`]) to per-row
    /// FP8 E4M3 `q` + f32 `scales` (`quantize_fp8_rowwise` / `quantize_fp8_rowwise`).
    #[allow(clippy::too_many_arguments)]
    pub fn fp8_quantize(
        &self,
        x: CuDevicePtr,
        x_half: bool,
        q: CuDevicePtr,
        scales: CuDevicePtr,
        m: i32,
        k: i32,
        prologue: Option<&CozyInt8Prologue>,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self.sidecar.quant().fp8_quantize.ok_or_else(|| {
            Error::Kernel(
                "loaded sidecar does not export quantize_fp8_rowwise; rebuild with COZY_RUNTIME_DIR"
                    .into(),
            )
        })?;
        let prologue_ptr = prologue.map_or(std::ptr::null(), |p| p as *const CozyInt8Prologue);
        // SAFETY: Caller supplies valid device pointers matching `(m, k)` on `stream`.
        check_cu("quantize_fp8_rowwise", unsafe {
            func(
                x as *const c_void,
                x_half,
                q as *mut c_void,
                scales as *mut f32,
                m,
                k,
                prologue_ptr,
                stream.raw(),
            )
        })
    }

    /// Execute Cozy's zero-PyTorch FP8 E4M3 rowwise Tensor Core GEMM (`gemm_fp8_tma`):
    /// `out[m, n] = (q[m, k] @ w[n, k]^T) * scales[m] * w_scale[n] + bias[n]?`.
    /// Dispatches `sm_90a` WGMMA, `sm_100a`/`sm_103a` `tcgen05`, or `sm_120a`/`sm_121a` TMA `mma.sync`.
    #[allow(clippy::too_many_arguments)]
    pub fn fp8_gemm(
        &self,
        q: CuDevicePtr,
        w: CuDevicePtr,
        scales: CuDevicePtr,
        w_scale: CuDevicePtr,
        bias: Option<CuDevicePtr>,
        out: CuDevicePtr,
        ldo: i64,
        out_half: bool,
        m: i32,
        n: i32,
        k: i32,
        sms: i32,
        config: i32,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self.sidecar.quant().fp8_gemm.ok_or_else(|| {
            Error::Kernel(
                "loaded sidecar does not export gemm_fp8_tma; rebuild on Linux sm90/100/103/120 with COZY_RUNTIME_DIR + CUTLASS_DIR"
                    .into(),
            )
        })?;
        let bias_ptr = bias.map_or(std::ptr::null(), |p| p as *const c_void);
        // SAFETY: Caller supplies valid FP8 E4M3 / F32 / BF16-or-FP16 device pointers,
        // stream-owned workspace, and live stream.
        check_cu("gemm_fp8_tma", unsafe {
            func(
                q as *const c_void,
                w as *const c_void,
                scales as *const f32,
                w_scale as *const f32,
                bias_ptr,
                out as *mut c_void,
                ldo,
                out_half,
                m,
                n,
                k,
                sms,
                config,
                workspace.ptr() as *mut c_void,
                workspace.bytes(),
                stream.raw(),
            )
        })
    }

    /// Query deterministic caller-provided `varena` workspace bytes for
    /// [`Self::cutlass_fp8_gemm_evt_res_gate_sm120`] (cr-371).
    pub fn cutlass_fp8_gemm_evt_workspace_bytes(
        &self,
        m: i32,
        n: i32,
        k: i32,
        out_half: bool,
        has_residual: bool,
        tanh_gate: bool,
    ) -> Result<usize> {
        let func = self
            .sidecar
            .quant()
            .cutlass_fp8_gemm_evt_workspace_bytes
            .ok_or_else(|| {
                Error::Unsupported(
                    "loaded sidecar does not export gemm_fp8_gated_residual_tma_workspace_bytes; rebuild sm120/121 with CUTLASS_DIR"
                        .into(),
                )
            })?;
        let mut out_bytes: usize = 0;
        // SAFETY: `out_bytes` is a valid local pointer matching the C-ABI out-parameter.
        check_cu("gemm_fp8_gated_residual_tma_workspace_bytes", unsafe {
            func(m, n, k, out_half, has_residual, tanh_gate, &mut out_bytes)
        })?;
        Ok(out_bytes)
    }

    /// Execute the native CUTLASS 4.x `sm_120a` TMA warp-specialized FP8 E4M3 rowwise GEMM with
    /// fused `Sm90TreeVisitor` EVT residual + gate epilogue (`gemm_fp8_gated_residual_tma`, cr-371):
    /// `D[m, n] = residual?[m, n] + gate_eff[n] * (scale_a?[m] * scale_b?[n] * (A_fp8[m, k] @ B_fp8[n, k]^T) + bias?[n])`.
    #[allow(clippy::too_many_arguments)]
    pub fn cutlass_fp8_gemm_evt_res_gate_sm120(
        &self,
        a_fp8: CuDevicePtr,
        b_fp8: CuDevicePtr,
        scale_a: Option<CuDevicePtr>,
        scale_b: Option<CuDevicePtr>,
        bias: Option<CuDevicePtr>,
        gate: Option<CuDevicePtr>,
        residual: Option<CuDevicePtr>,
        out: CuDevicePtr,
        ldr: i64,
        ldo: i64,
        out_half: bool,
        tanh_gate: bool,
        m: i32,
        n: i32,
        k: i32,
        sms: i32,
        workspace: Option<CuDevicePtr>,
        workspace_bytes: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let func = self
            .sidecar
            .quant()
            .cutlass_fp8_gemm_evt_res_gate_sm120
            .ok_or_else(|| {
                Error::Unsupported(
                    "loaded sidecar does not export gemm_fp8_gated_residual_tma; rebuild sm120/121 with CUTLASS_DIR"
                        .into(),
                )
            })?;
        let scale_a_ptr = scale_a.map_or(std::ptr::null(), |p| p as *const f32);
        let scale_b_ptr = scale_b.map_or(std::ptr::null(), |p| p as *const f32);
        let bias_ptr = bias.map_or(std::ptr::null(), |p| p as *const c_void);
        let gate_ptr = gate.map_or(std::ptr::null(), |p| p as *const c_void);
        let residual_ptr = residual.map_or(std::ptr::null(), |p| p as *const c_void);
        let ws_ptr = workspace.map_or(std::ptr::null_mut(), |p| p as *mut c_void);
        // SAFETY: Caller supplies valid 16B-aligned FP8 E4M3 / F32 / BF16-or-FP16 device buffers,
        // `varena` workspace >= `cutlass_fp8_gemm_evt_workspace_bytes`, and live stream.
        check_cu("gemm_fp8_gated_residual_tma", unsafe {
            func(
                a_fp8 as *const c_void,
                b_fp8 as *const c_void,
                scale_a_ptr,
                scale_b_ptr,
                bias_ptr,
                gate_ptr,
                residual_ptr,
                out as *mut c_void,
                ldr,
                ldo,
                out_half,
                tanh_gate,
                m,
                n,
                k,
                sms,
                ws_ptr,
                workspace_bytes,
                stream.raw(),
            )
        })
    }

    /// Execute SM80+ `int8.convrot` MMA GEMM with optional row-broadcast bias:
    /// `out[m, n] = (q[m, k] @ w[n, k]^T) * scales[m] * w_scale[n] + bias[n]`.
    ///
    /// Uses `varena`-backed `cozy_int8_mma_sync_gemm` (`gemm_sm80.cu`) as the zero-alloc default.
    #[allow(clippy::too_many_arguments)]
    pub fn int8_mma_sync_gemm_with_bias(
        &self,
        q: CuDevicePtr,
        w: CuDevicePtr,
        scales: CuDevicePtr,
        w_scale: CuDevicePtr,
        bias: Option<CuDevicePtr>,
        out: CuDevicePtr,
        ldo: i64,
        out_half: bool,
        m: i32,
        n: i32,
        k: i32,
        sms: i32,
        config: i32,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        let bias_ptr = bias.map_or(std::ptr::null(), |p| p as *const c_void);
        let func = self.sidecar.quant().int8_mma_sync_gemm.ok_or_else(|| {
            Error::Kernel(
                "loaded sidecar does not export gemm_int8_mma; rebuild with COZY_RUNTIME_DIR + CUTLASS_DIR"
                    .into(),
            )
        })?;
        // SAFETY: Caller supplies valid INT8/F32/BF16 device pointers, workspace, and live stream.
        check_cu("gemm_int8_mma", unsafe {
            func(
                q as *const i8,
                w as *const i8,
                scales as *const f32,
                w_scale as *const f32,
                bias_ptr,
                out as *mut c_void,
                ldo,
                out_half,
                m,
                n,
                k,
                sms,
                config,
                workspace.ptr() as *mut c_void,
                workspace.bytes(),
                stream.raw(),
            )
        })
    }

    /// Execute Cozy's TMA INT8 GEMM (`gemm_int8_tma`, `sm_90a` WGMMA / `sm_100a` `tcgen05`):
    /// `out[m, n] = (q[m, k] @ w[n, k]^T) * scales[m] * w_scale[n] + bias[n]?`.
    #[allow(clippy::too_many_arguments)]
    pub fn int8_tma_gemm(
        &self,
        q: CuDevicePtr,
        w: CuDevicePtr,
        scales: CuDevicePtr,
        w_scale: CuDevicePtr,
        bias: Option<CuDevicePtr>,
        out: CuDevicePtr,
        ldo: i64,
        out_half: bool,
        m: i32,
        n: i32,
        k: i32,
        sms: i32,
        config: i32,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self.sidecar.quant().int8_tma_gemm.ok_or_else(|| {
            Error::Kernel(
                "loaded sidecar does not export gemm_int8_tma; rebuild on Linux sm90/sm100 with COZY_RUNTIME_DIR + CUTLASS_DIR"
                    .into(),
            )
        })?;
        let bias_ptr = bias.map_or(std::ptr::null(), |p| p as *const c_void);
        // SAFETY: Caller supplies valid INT8/F32/BF16-or-FP16 device pointers, workspace, and stream.
        check_cu("gemm_int8_tma", unsafe {
            func(
                q as *const i8,
                w as *const i8,
                scales as *const f32,
                w_scale as *const f32,
                bias_ptr,
                out as *mut c_void,
                ldo,
                out_half,
                m,
                n,
                k,
                sms,
                config,
                workspace.ptr() as *mut c_void,
                workspace.bytes(),
                stream.raw(),
            )
        })
    }

    /// Execute Cozy's single-launch rotate + quantize + INT8 GEMV (`gemv_int8_hadamard`) for low-batch
    /// `M <= 4` decode.
    #[allow(clippy::too_many_arguments)]
    pub fn int8_gemv(
        &self,
        x: CuDevicePtr,
        x_half: bool,
        w: CuDevicePtr,
        w_scale: CuDevicePtr,
        bias: Option<CuDevicePtr>,
        out: CuDevicePtr,
        out_half: bool,
        m: i32,
        n: i32,
        k: i32,
        sms: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self.sidecar.quant().int8_gemv.ok_or_else(|| {
            Error::Kernel(
                "loaded sidecar does not export gemv_int8_hadamard; rebuild with COZY_RUNTIME_DIR"
                    .into(),
            )
        })?;
        let bias_ptr = bias.map_or(std::ptr::null(), |p| p as *const c_void);
        // SAFETY: Caller supplies valid device pointers matching `(m, n, k)` on `stream`.
        check_cu("gemv_int8_hadamard", unsafe {
            func(
                x as *const c_void,
                x_half,
                w as *const i8,
                w_scale as *const f32,
                bias_ptr,
                out as *mut c_void,
                out_half,
                m,
                n,
                k,
                sms,
                stream.raw(),
            )
        })
    }

    /// Quantize activations `[m, k]` to Blackwell NVFP4 + low-rank projection `la = x @ down^T`
    /// (`svdquant_quantize`, `sm_120a`/`sm_121a`).
    #[allow(clippy::too_many_arguments)]
    pub fn svdq_quantize(
        &self,
        x: CuDevicePtr,
        x_half: bool,
        p: CuDevicePtr,
        g: CuDevicePtr,
        down: CuDevicePtr,
        act: CuDevicePtr,
        ascales: CuDevicePtr,
        la: CuDevicePtr,
        m: i32,
        k: i32,
        r: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self.sidecar.quant().svdq_quantize.ok_or_else(|| {
            Error::Kernel(
                "loaded sidecar does not export svdquant_quantize; rebuild for sm120/sm121 with COZY_RUNTIME_DIR"
                    .into(),
            )
        })?;
        // SAFETY: Caller supplies valid device pointers matching `(m, k, r)` on `stream`.
        check_cu("svdquant_quantize", unsafe {
            func(
                x as *const c_void,
                x_half,
                p as *const f32,
                g as *const f32,
                down as *const c_void,
                act as *mut c_void,
                ascales as *mut c_void,
                la as *mut c_void,
                m,
                k,
                r,
                stream.raw(),
            )
        })
    }

    /// Execute Blackwell NVFP4 SVDQuant GEMM + low-rank residual (`svdquant_gemm`, `sm_120a`/`sm_121a`):
    /// `out = (act @ w^T) * gx[0] * gw[0] * c[n]? + la @ up^T + bias[n]?`.
    #[allow(clippy::too_many_arguments)]
    pub fn svdq_gemm(
        &self,
        act: CuDevicePtr,
        ascales: CuDevicePtr,
        w: CuDevicePtr,
        wscales: CuDevicePtr,
        gx: CuDevicePtr,
        gw: CuDevicePtr,
        c: Option<CuDevicePtr>,
        la: CuDevicePtr,
        up: CuDevicePtr,
        bias: Option<CuDevicePtr>,
        out: CuDevicePtr,
        out_half: bool,
        m: i32,
        n: i32,
        k: i32,
        r: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self.sidecar.quant().svdq_gemm.ok_or_else(|| {
            Error::Kernel(
                "loaded sidecar does not export svdquant_gemm; rebuild for sm120/sm121 with COZY_RUNTIME_DIR"
                    .into(),
            )
        })?;
        let c_ptr = c.map_or(std::ptr::null(), |p| p as *const f32);
        let bias_ptr = bias.map_or(std::ptr::null(), |p| p as *const c_void);
        // SAFETY: Caller supplies valid NVFP4/BF16/F32 device pointers matching `(m, n, k, r)` on `stream`.
        check_cu("svdquant_gemm", unsafe {
            func(
                act as *const c_void,
                ascales as *const c_void,
                w as *const c_void,
                wscales as *const c_void,
                gx as *const f32,
                gw as *const f32,
                c_ptr,
                la as *const c_void,
                up as *const c_void,
                bias_ptr,
                out as *mut c_void,
                out_half,
                m,
                n,
                k,
                r,
                stream.raw(),
            )
        })
    }

    /// Execute group-16 W4A8 ConvRot-256 `mma.sync` GEMM (`gemm_w4a8_mma` / `cozy_w4a8_gemm`):
    /// `out[m, n] = (q[m, k] @ unpack(w[n, k/2], group_scale[n, k/16], codebook?)^T) * scales[m] * w_scale[n] + bias[n]?`.
    #[allow(clippy::too_many_arguments)]
    pub fn w4a8_gemm(
        &self,
        q: CuDevicePtr,
        w: CuDevicePtr,
        group_scale: CuDevicePtr,
        codebook: Option<CuDevicePtr>,
        scales: CuDevicePtr,
        w_scale: CuDevicePtr,
        bias: Option<CuDevicePtr>,
        out: CuDevicePtr,
        out_half: bool,
        m: i32,
        n: i32,
        k: i32,
        config: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self.sidecar.quant().w4a8_gemm.ok_or_else(|| {
            Error::Unsupported(
                "loaded sidecar does not export gemm_w4a8_mma/cozy_w4a8_gemm; rebuild with COZY_RUNTIME_DIR (sm80..sm121 except sm103)"
                    .into(),
            )
        })?;
        let cb_ptr = codebook.map_or(std::ptr::null(), |p| p as *const f32);
        let bias_ptr = bias.map_or(std::ptr::null(), |p| p as *const c_void);
        // SAFETY: Caller supplies valid I8/U8/F32/BF16/FP16 device pointers matching `(m, n, k)` on `stream`.
        check_cu("gemm_w4a8_mma", unsafe {
            func(
                q as *const i8,
                w as *const u8,
                group_scale as *const u8,
                cb_ptr,
                scales as *const f32,
                w_scale as *const f32,
                bias_ptr,
                out as *mut c_void,
                out_half,
                m,
                n,
                k,
                config,
                stream.raw(),
            )
        })
    }

    /// Unpack group-16 W4A8 ConvRot-256 weights to INT8 `[n, k]` (`w4a8_unpack`) so
    /// large-M projections can dispatch to the architecture's fastest INT8 Tensor Core GEMM.
    #[allow(clippy::too_many_arguments)]
    pub fn w4a8_unpack(
        &self,
        w: CuDevicePtr,
        group_scale: CuDevicePtr,
        codebook: Option<CuDevicePtr>,
        out_i8: CuDevicePtr,
        n: i32,
        k: i32,
        sms: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self.sidecar.quant().w4a8_unpack.ok_or_else(|| {
            Error::Unsupported(
                "loaded sidecar does not export w4a8_unpack/cozy_w4a8_unpack; rebuild with COZY_RUNTIME_DIR"
                    .into(),
            )
        })?;
        let cb_ptr = codebook.map_or(std::ptr::null(), |p| p as *const f32);
        // SAFETY: Caller supplies valid U8/F32/I8 device pointers matching `(n, k)` on `stream`.
        check_cu("w4a8_unpack", unsafe {
            func(
                w as *const u8,
                group_scale as *const u8,
                cb_ptr,
                out_i8 as *mut i8,
                n,
                k,
                sms,
                stream.raw(),
            )
        })
    }

    /// Execute plain block-scaled NVFP4 GEMM (`gemm_nvfp4` / `cozy_nvfp4_gemm`):
    /// `out[m, n] = (x[m, k] @ dequant(w[n, k/2], w_scale[n, k/16], w_scale_2[1])^T) + bias[n]?`.
    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_gemm(
        &self,
        x: CuDevicePtr,
        x_half: bool,
        w: CuDevicePtr,
        w_scale: CuDevicePtr,
        w_scale_2: CuDevicePtr,
        bias: Option<CuDevicePtr>,
        out: CuDevicePtr,
        out_half: bool,
        m: i32,
        n: i32,
        k: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self.sidecar.quant().nvfp4_gemm.ok_or_else(|| {
            Error::Unsupported(
                "loaded sidecar does not export gemm_nvfp4/cozy_nvfp4_gemm; plain NVFP4 linear kernel unavailable on this sidecar"
                    .into(),
            )
        })?;
        let bias_ptr = bias.map_or(std::ptr::null(), |p| p as *const c_void);
        // SAFETY: Caller supplies valid NVFP4/BF16/FP16/F32 device pointers matching `(m, n, k)` on `stream`.
        check_cu("gemm_nvfp4", unsafe {
            func(
                x as *const c_void,
                x_half,
                w as *const u8,
                w_scale as *const u8,
                w_scale_2 as *const f32,
                bias_ptr,
                out as *mut c_void,
                out_half,
                m,
                n,
                k,
                stream.raw(),
            )
        })
    }

    /// Query 256B-aligned `varena` scratch workspace bytes required by [`Self::nvfp4_sm100_gemm`].
    pub fn nvfp4_sm100_workspace_bytes(&self, m: i32, n: i32, k: i32) -> Result<usize> {
        let func = self
            .sidecar
            .quant()
            .nvfp4_sm100_workspace_bytes
            .ok_or_else(|| {
                Error::Unsupported(
                    "loaded sidecar does not export gemm_nvfp4_tcgen05_workspace_bytes; rebuild sm100/sm103 sidecar with CUTLASS_DIR"
                        .into(),
                )
            })?;
        let mut out_bytes: usize = 0;
        // SAFETY: Host-only workspace query writing a single `usize` out-parameter.
        check_cu("gemm_nvfp4_tcgen05_workspace_bytes", unsafe {
            func(m, n, k, &mut out_bytes)
        })?;
        Ok(out_bytes)
    }

    /// Query 256B-aligned byte size of a `128x4` `SfAtom` pre-swizzled UE4M3 scale-factor buffer
    /// for `[rows, k / 16]` (`gemm_nvfp4_tcgen05_swizzled_scale_bytes`).
    pub fn nvfp4_sm100_swizzled_scale_bytes(&self, rows: i32, k: i32) -> Result<usize> {
        let func = self
            .sidecar
            .quant()
            .nvfp4_sm100_swizzled_scale_bytes
            .ok_or_else(|| {
                Error::Unsupported(
                    "loaded sidecar does not export gemm_nvfp4_tcgen05_swizzled_scale_bytes; rebuild sm100/sm103 sidecar with CUTLASS_DIR"
                        .into(),
                )
            })?;
        let mut out_bytes: usize = 0;
        // SAFETY: Host-only size query writing a single `usize` out-parameter.
        check_cu("gemm_nvfp4_tcgen05_swizzled_scale_bytes", unsafe {
            func(rows, k, &mut out_bytes)
        })?;
        Ok(out_bytes)
    }

    /// Swizzle linear UE4M3 weight scales `[rows, k / 16]` into CUTLASS v4.9.0
    /// `Sm1xxBlkScaledConfig::SfAtom` `128x4` layout (`gemm_nvfp4_tcgen05_swizzle_scales`).
    pub fn nvfp4_sm100_swizzle_scales(
        &self,
        src_linear: CuDevicePtr,
        dst_swizzled: CuDevicePtr,
        rows: i32,
        k: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self
            .sidecar
            .quant()
            .nvfp4_sm100_swizzle_scales
            .ok_or_else(|| {
                Error::Unsupported(
                    "loaded sidecar does not export gemm_nvfp4_tcgen05_swizzle_scales; rebuild sm100/sm103 sidecar with CUTLASS_DIR"
                        .into(),
                )
            })?;
        // SAFETY: Caller supplies valid device buffers sized for `[rows, k / 16]` and
        // `nvfp4_sm100_swizzled_scale_bytes(rows, k)` on `stream`.
        check_cu("gemm_nvfp4_tcgen05_swizzle_scales", unsafe {
            func(
                src_linear as *const u8,
                dst_swizzled as *mut u8,
                rows,
                k,
                stream.raw(),
            )
        })
    }

    /// Execute native CUTLASS v4.9.0 `sm_100a`/`sm_103a` `tcgen05` block-scaled NVFP4 GEMM
    /// (`gemm_nvfp4_tcgen05`) using caller-provided `varena` scratch `workspace`:
    /// `out[m, n] = (quant_nvfp4(x[m, k]) @ w_nvfp4[n, k]^T) * w_scale_2[0] + bias[n]?`.
    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_sm100_gemm(
        &self,
        x: CuDevicePtr,
        x_half: bool,
        w: CuDevicePtr,
        w_scale: CuDevicePtr,
        w_scale_2: CuDevicePtr,
        bias: Option<CuDevicePtr>,
        out: CuDevicePtr,
        out_half: bool,
        w_scale_preswizzled: bool,
        m: i32,
        n: i32,
        k: i32,
        workspace: CuDevicePtr,
        workspace_bytes: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self.sidecar.quant().nvfp4_sm100_gemm.ok_or_else(|| {
            Error::Unsupported(
                "loaded sidecar does not export gemm_nvfp4_tcgen05; rebuild sm100/sm103 sidecar with CUTLASS_DIR"
                    .into(),
            )
        })?;
        let bias_ptr = bias.map_or(std::ptr::null(), |p| p as *const c_void);
        // SAFETY: Caller supplies valid device pointers matching `(m, n, k)` and a `varena`
        // workspace sized via `nvfp4_sm100_workspace_bytes(m, n, k)` on `stream`.
        check_cu("gemm_nvfp4_tcgen05", unsafe {
            func(
                x as *const c_void,
                x_half,
                w as *const u8,
                w_scale as *const u8,
                w_scale_2 as *const f32,
                bias_ptr,
                out as *mut c_void,
                out_half,
                w_scale_preswizzled,
                m,
                n,
                k,
                workspace as *mut c_void,
                workspace_bytes,
                stream.raw(),
            )
        })
    }

    /// Bake low-rank LoRA / LoKr / dense / DoRA deltas into an `fp8.rowwise` weight (`src -> dst`).
    ///
    /// Passing `dst != src` performs single-launch copy-on-write baking without touching `src`.
    #[allow(clippy::too_many_arguments)]
    pub fn lora_bake_fp8_rowwise(
        &self,
        src_weight: CuDevicePtr,
        src_scale: CuDevicePtr,
        dst_weight: CuDevicePtr,
        dst_scale: CuDevicePtr,
        rows: i32,
        cols: i32,
        delta: &LoraBakeDeltaArgs,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self.sidecar.quant().lora_bake_fp8_rowwise.ok_or_else(|| {
            Error::Unsupported(
                "loaded sidecar does not export lora_bake_fp8_rowwise; rebuild sidecar with strassen_lora_bake.cu"
                    .into(),
            )
        })?;
        let c_delta = delta.to_abi();
        // SAFETY: Caller supplies valid device pointers matching `[rows, cols]` FP8 E4M3 and `[rows]` F32 scales.
        check_cu("lora_bake_fp8_rowwise", unsafe {
            func(
                src_weight as *const u8,
                src_scale as *const f32,
                dst_weight as *mut u8,
                dst_scale as *mut f32,
                rows,
                cols,
                &c_delta,
                stream.raw(),
            )
        })
    }

    /// Bake unrotated LoRA / LoKr / dense / DoRA deltas into an `int8.convrot` weight in the
    /// rotated regular Hadamard-256 (`H4^⊗4 / 16`) basis (`src -> dst`, requires `cols % 256 == 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn lora_bake_int8_convrot(
        &self,
        src_weight: CuDevicePtr,
        src_scale: CuDevicePtr,
        dst_weight: CuDevicePtr,
        dst_scale: CuDevicePtr,
        rows: i32,
        cols: i32,
        delta: &LoraBakeDeltaArgs,
        stream: StreamHandle,
    ) -> Result<()> {
        if cols < 0 || (cols & 255) != 0 {
            return Err(Error::Config(format!(
                "lora_bake_int8_hadamard requires cols ({cols}) >= 0 and divisible by 256"
            )));
        }
        let func = self.sidecar.quant().lora_bake_int8_convrot.ok_or_else(|| {
            Error::Unsupported(
                "loaded sidecar does not export lora_bake_int8_hadamard; rebuild sidecar with strassen_lora_bake.cu"
                    .into(),
            )
        })?;
        let c_delta = delta.to_abi();
        // SAFETY: Caller supplies valid device pointers matching `[rows, cols]` INT8 and `[rows]` F32 scales.
        check_cu("lora_bake_int8_hadamard", unsafe {
            func(
                src_weight as *const i8,
                src_scale as *const f32,
                dst_weight as *mut i8,
                dst_scale as *mut f32,
                rows,
                cols,
                &c_delta,
                stream.raw(),
            )
        })
    }

    /// Bake LoRA / LoKr / dense / DoRA deltas into a canonical `nvfp4` weight (`low_first` E2M1
    /// nibbles + row-major E4M3 block scales + global `scale_2`, `src -> dst`, `cols % 16 == 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn lora_bake_nvfp4(
        &self,
        src_weight: CuDevicePtr,
        src_scale: CuDevicePtr,
        src_scale_2: CuDevicePtr,
        dst_weight: CuDevicePtr,
        dst_scale: CuDevicePtr,
        dst_scale_2: CuDevicePtr,
        global_amax_scratch: Option<CuDevicePtr>,
        rows: i32,
        cols: i32,
        delta: &LoraBakeDeltaArgs,
        stream: StreamHandle,
    ) -> Result<()> {
        if cols < 0 || (cols & 15) != 0 {
            return Err(Error::Config(format!(
                "lora_bake_nvfp4 requires cols ({cols}) >= 0 and divisible by 16"
            )));
        }
        let func = self.sidecar.quant().lora_bake_nvfp4.ok_or_else(|| {
            Error::Unsupported(
                "loaded sidecar does not export lora_bake_nvfp4; rebuild sidecar with strassen_lora_bake.cu"
                    .into(),
            )
        })?;
        let c_delta = delta.to_abi();
        let amax_ptr = global_amax_scratch.map_or(std::ptr::null_mut(), |p| p as *mut f32);
        // SAFETY: Caller supplies valid NVFP4 device pointers matching `[rows, cols/2]`, `[rows, cols/16]`, `[1]`.
        check_cu("lora_bake_nvfp4", unsafe {
            func(
                src_weight as *const u8,
                src_scale as *const u8,
                src_scale_2 as *const f32,
                dst_weight as *mut u8,
                dst_scale as *mut u8,
                dst_scale_2 as *mut f32,
                amax_ptr,
                rows,
                cols,
                &c_delta,
                stream.raw(),
            )
        })
    }

    /// Expand a row chunk `[row_start, row_start + chunk_rows)` of `scale * kron(w1, w2)` into
    /// a caller-provided BF16 or FP32 chunk buffer (`lokr_expand_chunk`).
    #[allow(clippy::too_many_arguments)]
    pub fn lokr_expand_chunk(
        &self,
        w1: CuDevicePtr,
        w2: CuDevicePtr,
        row_indices: Option<CuDevicePtr>,
        out: CuDevicePtr,
        out_is_bf16: bool,
        accumulate: bool,
        row_start: i32,
        chunk_rows: i32,
        w1_rows: i32,
        w1_cols: i32,
        w2_rows: i32,
        w2_cols: i32,
        scale: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self.sidecar.quant().lokr_expand_chunk.ok_or_else(|| {
            Error::Unsupported(
                "loaded sidecar does not export lokr_expand_chunk; rebuild sidecar with strassen_lora_bake.cu"
                    .into(),
            )
        })?;
        let idx_ptr = row_indices.map_or(std::ptr::null(), |p| p as *const i32);
        // SAFETY: Caller supplies valid device pointers matching `w1`, `w2`, optional `row_indices`, and `out`.
        check_cu("lokr_expand_chunk", unsafe {
            func(
                w1 as *const f32,
                w2 as *const f32,
                idx_ptr,
                out as *mut c_void,
                i32::from(out_is_bf16),
                i32::from(accumulate),
                row_start,
                chunk_rows,
                w1_rows,
                w1_cols,
                w2_rows,
                w2_cols,
                scale,
                stream.raw(),
            )
        })
    }

    /// Attempt NDHWC INT8 3D convolution (`strassen_conv8`) with tile `config`.
    ///
    /// Returns `Ok(true)` if launched, `Ok(false)` if `config` returned `-1` (unsupported shape or
    /// insufficient opt-in shared memory on this device so the caller can try a smaller tile), or
    /// `Err(...)` on a CUDA error.
    #[allow(clippy::too_many_arguments)]
    pub fn conv8_try(
        &self,
        x: CuDevicePtr,
        xs: CuDevicePtr,
        w: CuDevicePtr,
        ws: CuDevicePtr,
        bias: Option<CuDevicePtr>,
        res: Option<CuDevicePtr>,
        out: CuDevicePtr,
        n: i32,
        d: i32,
        h: i32,
        wd: i32,
        c: i32,
        k: i32,
        t: i32,
        r: i32,
        s: i32,
        pt: i32,
        pr: i32,
        ps: i32,
        z: i32,
        p: i32,
        q_out: i32,
        ws_tap: bool,
        half: bool,
        config: i32,
        stream: StreamHandle,
    ) -> Result<bool> {
        let func = self.sidecar.quant().conv8.ok_or_else(|| {
            Error::Kernel(
                "loaded sidecar does not export conv3d_int8_mma; rebuild with COZY_RUNTIME_DIR (sm80..121 excl. sm103)"
                    .into(),
            )
        })?;
        let bias_ptr = bias.map_or(std::ptr::null(), |ptr| ptr as *const f32);
        let res_ptr = res.map_or(std::ptr::null(), |ptr| ptr as *const c_void);
        // SAFETY: Caller supplies valid NDHWC INT8/F32/BF16-or-FP16 device buffers and stream.
        let code = unsafe {
            func(
                x as *const i8,
                xs as *const f32,
                w as *const i8,
                ws as *const f32,
                bias_ptr,
                res_ptr,
                out as *mut c_void,
                n,
                d,
                h,
                wd,
                c,
                k,
                t,
                r,
                s,
                pt,
                pr,
                ps,
                z,
                p,
                q_out,
                ws_tap,
                half,
                config,
                stream.raw(),
            )
        };
        if code == -1 {
            return Ok(false);
        }
        check_cu("conv3d_int8_mma", code)?;
        Ok(true)
    }

    pub fn euler_step_bf16(
        &self,
        x: CuDevicePtr,
        pred: CuDevicePtr,
        dt: f32,
        count: i64,
        stream: StreamHandle,
    ) -> Result<()> {
        // SAFETY: Caller supplies valid BF16 device buffers of `count` elements.
        check_cu("euler_step_bf16", unsafe {
            (self.ew().euler_step_bf16)(
                x as *mut c_void,
                pred as *const c_void,
                dt,
                count,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_table_mod_bf16(
        &self,
        temb: Option<CuDevicePtr>,
        table: CuDevicePtr,
        out: CuDevicePtr,
        frames: i64,
        num_params: i32,
        dim: i32,
        broadcast_temb: bool,
        stream: StreamHandle,
    ) -> Result<()> {
        let ltx = self.ltx()?;
        let temb_ptr = temb.map_or(std::ptr::null(), |p| p as *const c_void);
        // SAFETY: Caller supplies valid BF16 device buffers for table/temb/out.
        check_cu("add_scale_shift_table_bf16", unsafe {
            (ltx.add_table_mod_bf16)(
                temb_ptr,
                table as *const c_void,
                out as *mut c_void,
                frames,
                num_params,
                dim,
                i32::from(broadcast_temb),
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rms_adaln_modulate_bf16(
        &self,
        x: CuDevicePtr,
        shift: Option<CuDevicePtr>,
        scale: Option<CuDevicePtr>,
        out: CuDevicePtr,
        rows: i64,
        dim: i32,
        rows_per_frame: i64,
        eps: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        self.fused_adaln_rmsnorm_bf16(
            out,
            x,
            None,
            shift,
            scale,
            rows,
            dim,
            rows_per_frame,
            eps,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn affine_modulate_bf16(
        &self,
        x: CuDevicePtr,
        shift: Option<CuDevicePtr>,
        scale: Option<CuDevicePtr>,
        out: CuDevicePtr,
        rows: i64,
        dim: i32,
        rows_per_frame: i64,
        stream: StreamHandle,
    ) -> Result<()> {
        let ltx = self.ltx()?;
        let shift_ptr = shift.map_or(std::ptr::null(), |p| p as *const c_void);
        let scale_ptr = scale.map_or(std::ptr::null(), |p| p as *const c_void);
        // SAFETY: Caller supplies valid BF16 device buffers for `x`, optional `shift`/`scale`, and `out`.
        check_cu("modulate_bf16", unsafe {
            (ltx.affine_modulate_bf16)(
                x as *const c_void,
                shift_ptr,
                scale_ptr,
                out as *mut c_void,
                rows,
                dim,
                rows_per_frame,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_split_per_head_bf16(
        &self,
        q: CuDevicePtr,
        k: Option<CuDevicePtr>,
        cos_table: CuDevicePtr,
        sin_table: CuDevicePtr,
        batch: i32,
        seq: i32,
        heads: i32,
        head_dim: i32,
        q_seq_stride: i64,
        k_seq_stride: i64,
        stream: StreamHandle,
    ) -> Result<()> {
        let ltx = self.ltx()?;
        let k_ptr = k.map_or(std::ptr::null_mut(), |p| p as *mut c_void);
        // SAFETY: Caller supplies valid Q/K and precomputed per-head f32 cos/sin tables.
        check_cu("rope_split_per_head_bf16", unsafe {
            (ltx.rope_split_per_head_bf16)(
                q as *mut c_void,
                k_ptr,
                cos_table as *const f32,
                sin_table as *const f32,
                batch,
                seq,
                heads,
                head_dim,
                q_seq_stride,
                k_seq_stride,
                stream.raw(),
            )
        })
    }

    pub fn attn_head_gate_bf16(
        &self,
        attn_out: CuDevicePtr,
        gate_logits: CuDevicePtr,
        tokens: i64,
        heads: i32,
        head_dim: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let ltx = self.ltx()?;
        // SAFETY: Caller supplies valid BF16 device buffers for `attn_out` and `gate_logits`.
        check_cu("attention_head_gate_bf16", unsafe {
            (ltx.attn_head_gate_bf16)(
                attn_out as *mut c_void,
                gate_logits as *const c_void,
                tokens,
                heads,
                head_dim,
                stream.raw(),
            )
        })
    }

    pub fn gelu_tanh_bf16(
        &self,
        x: CuDevicePtr,
        out: CuDevicePtr,
        count: i64,
        stream: StreamHandle,
    ) -> Result<()> {
        let ltx = self.ltx()?;
        // SAFETY: Caller supplies valid BF16 device buffers of `count` elements.
        check_cu("gelu_tanh_bf16", unsafe {
            (ltx.gelu_tanh_bf16)(x as *const c_void, out as *mut c_void, count, stream.raw())
        })
    }

    /// Whether the loaded sidecar exports `adaln_rms_norm_bf16`.
    #[inline]
    pub fn has_fused_adaln_rmsnorm(&self) -> bool {
        self.ew().fused_adaln_rmsnorm_bf16.is_some()
    }

    /// Whether the loaded sidecar exports `adaln_layer_norm_bf16`.
    #[inline]
    pub fn has_fused_adaln_layernorm(&self) -> bool {
        self.ew().fused_adaln_layernorm_bf16.is_some()
    }

    /// Whether the loaded sidecar exports `gated_residual_bf16`.
    #[inline]
    pub fn has_fused_gate_residual(&self) -> bool {
        self.ew().fused_gate_residual_bf16.is_some()
    }

    /// Whether the loaded sidecar exports `tanh_gated_residual_bf16` (`GateMode::Tanh`).
    #[inline]
    pub fn has_fused_tanh_gate_residual(&self) -> bool {
        self.ew().fused_tanh_gate_residual_bf16.is_some()
    }

    /// Whether the loaded sidecar exports all cr-369 / cr-370 fused block kernels
    /// (`strassen_fused_blocks.cu`).
    #[inline]
    pub fn has_fused_blocks(&self) -> bool {
        self.sidecar.has_fused_blocks()
    }

    /// Whether the loaded sidecar exports all 4-for-1 H3 3D Video/2D ViT VAE kernels (`strassen_vae_3d.cu`).
    #[inline]
    pub fn has_vae_3d(&self) -> bool {
        self.sidecar.has_vae_3d()
    }

    /// Whether the loaded sidecar exports all strict-FP32 Audio VAE / Vocoder kernels (`strassen_audio_f32.cu`).
    #[inline]
    pub fn has_audio_f32(&self) -> bool {
        self.sidecar.has_audio_f32()
    }

    /// Whether the loaded sidecar exports single-pass BF16 zero-center RMSNorm.
    #[inline]
    pub fn has_zero_center_rms_norm_bf16(&self) -> bool {
        self.ew().zero_center_rms_norm_bf16.is_some()
    }

    /// Whether the loaded sidecar exports `cast`.
    #[inline]
    pub fn has_cast_dtype(&self) -> bool {
        self.sidecar.has_cast_dtype()
    }

    /// Whether the loaded sidecar exports `copy_strided`.
    #[inline]
    pub fn has_copy_strided(&self) -> bool {
        self.sidecar.has_copy_strided()
    }

    /// Whether the loaded sidecar exports dense FP32/BF16 `Conv3d`.
    #[inline]
    pub fn has_conv3d_dense(&self) -> bool {
        self.sidecar.has_conv3d_dense()
    }

    /// Whether the loaded sidecar exports `softmax_bf16`.
    #[inline]
    pub fn has_row_softmax_bf16(&self) -> bool {
        self.ew().row_softmax_bf16.is_some()
    }

    /// Whether the loaded sidecar exports `softmax_f16`.
    #[inline]
    pub fn has_row_softmax_f16(&self) -> bool {
        self.ew().row_softmax_f16.is_some()
    }

    /// Whether the loaded sidecar exports `rms_norm_zero_centered_f16`.
    #[inline]
    pub fn has_zero_center_rms_norm_f16(&self) -> bool {
        self.ew().zero_center_rms_norm_f16.is_some()
    }

    /// Whether the loaded sidecar exports `adaln_layer_norm_f16`.
    #[inline]
    pub fn has_fused_adaln_layernorm_f16(&self) -> bool {
        self.ew().fused_adaln_layernorm_f16.is_some()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn affine_modulate_f16(
        &self,
        x: CuDevicePtr,
        shift: Option<CuDevicePtr>,
        scale: Option<CuDevicePtr>,
        out: CuDevicePtr,
        rows: i64,
        dim: i32,
        rows_per_frame: i64,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self.ew().affine_modulate_f16.ok_or_else(|| {
            Error::Unsupported(
                "loaded sidecar does not export modulate_f16".into(),
            )
        })?;
        let shift_ptr = shift.map_or(std::ptr::null(), |p| p as *const c_void);
        let scale_ptr = scale.map_or(std::ptr::null(), |p| p as *const c_void);
        // SAFETY: Caller supplies valid FP16 device buffers for `x`, optional `shift`/`scale`, and `out`.
        check_cu("modulate_f16", unsafe {
            func(
                x as *const c_void,
                shift_ptr,
                scale_ptr,
                out as *mut c_void,
                rows,
                dim,
                rows_per_frame,
                stream.raw(),
            )
        })
    }

    pub fn attn_head_gate_f16(
        &self,
        attn_out: CuDevicePtr,
        gate_logits: CuDevicePtr,
        tokens: i64,
        heads: i32,
        head_dim: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self.ew().attn_head_gate_f16.ok_or_else(|| {
            Error::Unsupported("loaded sidecar does not export attention_head_gate_f16".into())
        })?;
        // SAFETY: Caller supplies valid FP16 device buffers for `attn_out` and `gate_logits`.
        check_cu("attention_head_gate_f16", unsafe {
            func(
                attn_out as *mut c_void,
                gate_logits as *const c_void,
                tokens,
                heads,
                head_dim,
                stream.raw(),
            )
        })
    }

    /// In-place exact FP32 row-wise softmax over contiguous FP16 `[rows, cols]`.
    pub fn row_softmax_f16(
        &self,
        data: CuDevicePtr,
        rows: i64,
        cols: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let func = self.ew().row_softmax_f16.ok_or_else(|| {
            Error::Unsupported(
                "loaded sidecar does not export softmax_f16; rebuild sidecar".into(),
            )
        })?;
        // SAFETY: Caller supplies a valid contiguous FP16 `[rows, cols]` device buffer on `stream`.
        check_cu("softmax_f16", unsafe {
            func(data as *mut c_void, rows, cols, stream.raw())
        })
    }

    /// Single-pass fused FP16 RMSNorm (+ optional weight) + AdaLN modulation.
    #[allow(clippy::too_many_arguments)]
    pub fn fused_adaln_rmsnorm_f16(
        &self,
        out: CuDevicePtr,
        x: CuDevicePtr,
        weight: Option<CuDevicePtr>,
        shift: Option<CuDevicePtr>,
        scale: Option<CuDevicePtr>,
        rows: i64,
        cols: i32,
        rows_per_mod: i64,
        eps: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        if let Some(func) = self.ew().fused_adaln_rmsnorm_f16 {
            let w_ptr = weight.map_or(std::ptr::null(), |p| p as *const c_void);
            let sh_ptr = shift.map_or(std::ptr::null(), |p| p as *const c_void);
            let sc_ptr = scale.map_or(std::ptr::null(), |p| p as *const c_void);
            // SAFETY: Caller supplies valid FP16 device buffers matching `(rows, cols)` and `rows_per_mod`.
            return check_cu("adaln_rms_norm_f16", unsafe {
                func(
                    out as *mut c_void,
                    x as *const c_void,
                    w_ptr,
                    sh_ptr,
                    sc_ptr,
                    rows,
                    cols,
                    rows_per_mod,
                    eps,
                    stream.raw(),
                )
            });
        }
        self.rms_norm_f16(x, weight, out, rows, cols, eps, stream)?;
        if shift.is_some() || scale.is_some() {
            self.affine_modulate_f16(out, shift, scale, out, rows, cols, rows_per_mod, stream)?;
        }
        Ok(())
    }

    /// Single-pass fused FP16 LayerNorm (+ optional weight/bias) + AdaLN modulation.
    #[allow(clippy::too_many_arguments)]
    pub fn fused_adaln_layernorm_f16(
        &self,
        out: CuDevicePtr,
        x: CuDevicePtr,
        weight: Option<CuDevicePtr>,
        bias: Option<CuDevicePtr>,
        shift: Option<CuDevicePtr>,
        scale: Option<CuDevicePtr>,
        rows: i64,
        cols: i32,
        rows_per_mod: i64,
        eps: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self.ew().fused_adaln_layernorm_f16.ok_or_else(|| {
            Error::Unsupported(
                "loaded sidecar does not export adaln_layer_norm_f16".into(),
            )
        })?;
        let w_ptr = weight.map_or(std::ptr::null(), |p| p as *const c_void);
        let b_ptr = bias.map_or(std::ptr::null(), |p| p as *const c_void);
        let sh_ptr = shift.map_or(std::ptr::null(), |p| p as *const c_void);
        let sc_ptr = scale.map_or(std::ptr::null(), |p| p as *const c_void);
        // SAFETY: Caller supplies valid FP16 device buffers matching `(rows, cols)` and `rows_per_mod`.
        check_cu("adaln_layer_norm_f16", unsafe {
            func(
                out as *mut c_void,
                x as *const c_void,
                w_ptr,
                b_ptr,
                sh_ptr,
                sc_ptr,
                rows,
                cols,
                rows_per_mod,
                eps,
                stream.raw(),
            )
        })
    }

    /// Single-pass fused FP16 gated residual (`half2` vectorized when aligned).
    #[allow(clippy::too_many_arguments)]
    pub fn fused_gate_residual_f16(
        &self,
        out: CuDevicePtr,
        residual: CuDevicePtr,
        x: CuDevicePtr,
        gate: Option<CuDevicePtr>,
        rows: i64,
        cols: i32,
        rows_per_gate: i64,
        stream: StreamHandle,
    ) -> Result<()> {
        if let Some(func) = self.ew().fused_gate_residual_f16 {
            let gate_ptr = gate.map_or(std::ptr::null(), |p| p as *const c_void);
            // SAFETY: Caller supplies valid FP16 device buffers matching `(rows, cols)` and `rows_per_gate`.
            return check_cu("gated_residual_f16", unsafe {
                func(
                    out as *mut c_void,
                    residual as *const c_void,
                    x as *const c_void,
                    gate_ptr,
                    rows,
                    cols,
                    rows_per_gate,
                    stream.raw(),
                )
            });
        }
        Err(Error::Unsupported(
            "loaded sidecar does not export gated_residual_f16".into(),
        ))
    }

    /// Single-pass fused FP16 `GateMode::Tanh` gated residual (`out = residual + tanh(gate) * x`).
    #[allow(clippy::too_many_arguments)]
    pub fn fused_tanh_gate_residual_f16(
        &self,
        out: CuDevicePtr,
        residual: CuDevicePtr,
        x: CuDevicePtr,
        gate: Option<CuDevicePtr>,
        rows: i64,
        cols: i32,
        rows_per_gate: i64,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self.ew().fused_tanh_gate_residual_f16.ok_or_else(|| {
            Error::Unsupported(
                "loaded sidecar does not export tanh_gated_residual_f16".into(),
            )
        })?;
        let gate_ptr = gate.map_or(std::ptr::null(), |p| p as *const c_void);
        // SAFETY: Caller supplies valid FP16 device buffers matching `(rows, cols)` and `rows_per_gate`.
        check_cu("tanh_gated_residual_f16", unsafe {
            func(
                out as *mut c_void,
                residual as *const c_void,
                x as *const c_void,
                gate_ptr,
                rows,
                cols,
                rows_per_gate,
                stream.raw(),
            )
        })
    }

    /// Whether the loaded sidecar exports single-launch MoE gather/combine kernels
    /// (`gather_rows_bf16` and `moe_combine`).
    #[inline]
    pub fn has_moe_ops(&self) -> bool {
        self.ew().gather_rows_bf16.is_some() && self.ew().moe_combine_bf16.is_some()
    }

    /// Whether the loaded sidecar exports GPU-native MoE routing, permutation, and Grouped GEMM
    /// kernels (`moe_topk_softmax`, `moe_permute`,
    /// `moe_grouped_gemm`).
    #[inline]
    pub fn has_moe_gpu_routing(&self) -> bool {
        self.ew().moe_route_topk_f32.is_some()
            && self.ew().moe_permute_indices_i32.is_some()
            && self.ew().moe_grouped_gemm_bf16.is_some()
    }

    /// Whether the loaded sidecar exports the fused SwiGLU MoE Grouped GEMM
    /// (`moe_grouped_gemm_swiglu`, cr-372).
    #[inline]
    pub fn has_moe_grouped_gemm_swiglu(&self) -> bool {
        self.ew().moe_grouped_gemm_swiglu_bf16.is_some()
    }

    /// GPU-native FP32 softmax + deterministic lowest-index tie-broken top-K MoE router.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_route_topk_f32(
        &self,
        logits: CuDevicePtr,
        topk_indices: CuDevicePtr,
        topk_weights: CuDevicePtr,
        expert_counts: CuDevicePtr,
        num_tokens: i32,
        num_experts: i32,
        top_k: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self.ew().moe_route_topk_f32.ok_or_else(|| {
            Error::Unsupported(
                "loaded sidecar does not export moe_topk_softmax; rebuild sidecar"
                    .into(),
            )
        })?;
        // SAFETY: Caller supplies valid device buffers matching `[T, E]`, `[T*K]`, and `[E]`.
        check_cu("moe_topk_softmax", unsafe {
            func(
                logits as *const f32,
                topk_indices as *mut i32,
                topk_weights as *mut f32,
                expert_counts as *mut i32,
                num_tokens,
                num_experts,
                top_k,
                stream.raw(),
            )
        })
    }

    /// GPU-native exclusive prefix sum (`expert_offsets[E+1]`) + deterministic stable permutation.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_permute_indices_i32(
        &self,
        topk_indices: CuDevicePtr,
        topk_weights: CuDevicePtr,
        expert_counts: CuDevicePtr,
        expert_offsets: CuDevicePtr,
        sorted_token_indices: CuDevicePtr,
        sorted_weights: CuDevicePtr,
        inv_pos: CuDevicePtr,
        num_tokens: i32,
        num_experts: i32,
        top_k: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self.ew().moe_permute_indices_i32.ok_or_else(|| {
            Error::Unsupported(
                "loaded sidecar does not export moe_permute; rebuild sidecar"
                    .into(),
            )
        })?;
        // SAFETY: Caller supplies valid device buffers matching `[T*K]`, `[E]`, and `[E+1]`.
        check_cu("moe_permute", unsafe {
            func(
                topk_indices as *const i32,
                topk_weights as *const f32,
                expert_counts as *const i32,
                expert_offsets as *mut i32,
                sorted_token_indices as *mut i32,
                sorted_weights as *mut f32,
                inv_pos as *mut i32,
                num_tokens,
                num_experts,
                top_k,
                stream.raw(),
            )
        })
    }

    /// Persistent Tensor Core BF16 Grouped GEMM executing all active experts in one launch
    /// reading `expert_offsets[0..E+1]` directly from device memory.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped_gemm_bf16(
        &self,
        x_sorted: CuDevicePtr,
        weights_stacked: Option<CuDevicePtr>,
        weight_ptrs: Option<CuDevicePtr>,
        biases_stacked: Option<CuDevicePtr>,
        bias_ptrs: Option<CuDevicePtr>,
        expert_offsets: CuDevicePtr,
        y_sorted: CuDevicePtr,
        num_experts: i32,
        total_tokens: i32,
        n_out: i32,
        k_in: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        if total_tokens == 0 || n_out == 0 || k_in == 0 {
            return Ok(());
        }
        let func = self.ew().moe_grouped_gemm_bf16.ok_or_else(|| {
            Error::Unsupported(
                "loaded sidecar does not export moe_grouped_gemm; rebuild sidecar"
                    .into(),
            )
        })?;
        let w_stacked_ptr = weights_stacked.map_or(std::ptr::null(), |p| p as *const c_void);
        let w_ptrs_ptr = weight_ptrs.map_or(std::ptr::null(), |p| p as *const *const c_void);
        let b_stacked_ptr = biases_stacked.map_or(std::ptr::null(), |p| p as *const c_void);
        let b_ptrs_ptr = bias_ptrs.map_or(std::ptr::null(), |p| p as *const *const c_void);
        // SAFETY: Caller supplies valid device buffers matching `[total_tokens, k_in]`, stacked
        // `[E, n_out, k_in]` weights (or device pointer array `[E]`), `[E+1]` offsets, and `[total_tokens, n_out]`.
        check_cu("moe_grouped_gemm", unsafe {
            func(
                x_sorted as *const c_void,
                w_stacked_ptr,
                w_ptrs_ptr,
                b_stacked_ptr,
                b_ptrs_ptr,
                expert_offsets as *const i32,
                y_sorted as *mut c_void,
                num_experts,
                total_tokens,
                n_out,
                k_in,
                stream.raw(),
            )
        })
    }

    /// Persistent Tensor Core BF16 Grouped GEMM with fused exact IEEE FP32 SwiGLU epilogue
    /// (`moe_grouped_gemm_swiglu`, cr-372): computes `[total_tokens, 2*inter_dim]`
    /// expert projection and reduces directly to `[total_tokens, inter_dim]` in one launch.
    /// Set `gate_first = false` for Hunyuan Image 3 `[up | gate]` layout, or `true` for `[gate | up]`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped_gemm_swiglu_bf16(
        &self,
        x_sorted: CuDevicePtr,
        weights_stacked: Option<CuDevicePtr>,
        weight_ptrs: Option<CuDevicePtr>,
        biases_stacked: Option<CuDevicePtr>,
        bias_ptrs: Option<CuDevicePtr>,
        expert_offsets: CuDevicePtr,
        y_sorted: CuDevicePtr,
        num_experts: i32,
        total_tokens: i32,
        inter_dim: i32,
        k_in: i32,
        gate_first: bool,
        stream: StreamHandle,
    ) -> Result<()> {
        if total_tokens == 0 || inter_dim == 0 || k_in == 0 {
            return Ok(());
        }
        let func = self.ew().moe_grouped_gemm_swiglu_bf16.ok_or_else(|| {
            Error::Unsupported(
                "loaded sidecar does not export moe_grouped_gemm_swiglu; rebuild sidecar"
                    .into(),
            )
        })?;
        let w_stacked_ptr = weights_stacked.map_or(std::ptr::null(), |p| p as *const c_void);
        let w_ptrs_ptr = weight_ptrs.map_or(std::ptr::null(), |p| p as *const *const c_void);
        let b_stacked_ptr = biases_stacked.map_or(std::ptr::null(), |p| p as *const c_void);
        let b_ptrs_ptr = bias_ptrs.map_or(std::ptr::null(), |p| p as *const *const c_void);
        // SAFETY: Caller supplies valid device buffers matching `[total_tokens, k_in]`, stacked
        // `[E, 2*inter_dim, k_in]` weights (or device pointer array `[E]`), `[E+1]` offsets, and
        // `[total_tokens, inter_dim]` output.
        check_cu("moe_grouped_gemm_swiglu", unsafe {
            func(
                x_sorted as *const c_void,
                w_stacked_ptr,
                w_ptrs_ptr,
                b_stacked_ptr,
                b_ptrs_ptr,
                expert_offsets as *const i32,
                y_sorted as *mut c_void,
                num_experts,
                total_tokens,
                inter_dim,
                k_in,
                c_int::from(gate_first),
                stream.raw(),
            )
        })
    }

    /// Single-launch BF16 row gather: `out[i] = src[indices[i]]`.
    pub fn gather_rows_bf16(
        &self,
        src: CuDevicePtr,
        indices: CuDevicePtr,
        out: CuDevicePtr,
        num_out_rows: i64,
        cols: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        if num_out_rows == 0 || cols == 0 {
            return Ok(());
        }
        let func = self.ew().gather_rows_bf16.ok_or_else(|| {
            Error::Unsupported(
                "loaded sidecar does not export gather_rows_bf16; rebuild sidecar".into(),
            )
        })?;
        // SAFETY: Caller supplies valid device buffers for `src`, `indices` (i32), and `out` (BF16).
        check_cu("gather_rows_bf16", unsafe {
            func(
                src as *const c_void,
                indices as *const i32,
                out as *mut c_void,
                num_out_rows,
                cols,
                stream.raw(),
            )
        })
    }

    /// Single-launch MoE weighted combine with exact FP32 accumulation and zero atomics:
    /// `out[tok, c] = bf16(sum_{k=0..top_k} tok_weight[tok, k] * f32(expert_out[tok_pos[tok, k], c]))`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_combine_bf16(
        &self,
        expert_out: CuDevicePtr,
        tok_pos: CuDevicePtr,
        tok_weight: CuDevicePtr,
        out: CuDevicePtr,
        num_tokens: i64,
        top_k: i32,
        cols: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        if num_tokens == 0 || cols == 0 {
            return Ok(());
        }
        let func = self.ew().moe_combine_bf16.ok_or_else(|| {
            Error::Unsupported(
                "loaded sidecar does not export moe_combine; rebuild sidecar".into(),
            )
        })?;
        // SAFETY: Caller supplies valid device buffers for `expert_out` (BF16), `tok_pos` (i32),
        // `tok_weight` (f32), and `out` (BF16).
        check_cu("moe_combine", unsafe {
            func(
                expert_out as *const c_void,
                tok_pos as *const i32,
                tok_weight as *const f32,
                out as *mut c_void,
                num_tokens,
                top_k,
                cols,
                stream.raw(),
            )
        })
    }

    /// In-place exact FP32 row-wise softmax over contiguous BF16 `[rows, cols]`.
    pub fn row_softmax_bf16(
        &self,
        data: CuDevicePtr,
        rows: i64,
        cols: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let func = self.ew().row_softmax_bf16.ok_or_else(|| {
            Error::Unsupported(
                "loaded sidecar does not export softmax_bf16; rebuild sidecar".into(),
            )
        })?;
        // SAFETY: Caller supplies a valid contiguous BF16 `[rows, cols]` device buffer on `stream`.
        check_cu("softmax_bf16", unsafe {
            func(data as *mut c_void, rows, cols, stream.raw())
        })
    }

    /// Whether the loaded sidecar exports `qk_norm_rope_bf16`.
    #[inline]
    pub fn has_fused_qk_rmsnorm_rope(&self) -> bool {
        self.ew().fused_qk_rmsnorm_rope_bf16.is_some()
    }

    /// Whether the loaded sidecar exports `qk_norm_rope_split_per_head_bf16`.
    #[inline]
    pub fn has_fused_rmsnorm_rope_split_per_head(&self) -> bool {
        self.ew().fused_rmsnorm_rope_split_per_head_bf16.is_some()
    }

    /// Single-pass fused RMSNorm (+ optional weight) + AdaLN modulation:
    /// `out[r, c] = (RMSNorm(x[r], eps) * weight[c]?) * (1 + scale[mod_r, c]?) + shift[mod_r, c]?`.
    ///
    /// Automatically falls back to unfused ops if an older sidecar lacks the fused symbol.
    #[allow(clippy::too_many_arguments)]
    pub fn fused_adaln_rmsnorm_bf16(
        &self,
        out: CuDevicePtr,
        x: CuDevicePtr,
        weight: Option<CuDevicePtr>,
        shift: Option<CuDevicePtr>,
        scale: Option<CuDevicePtr>,
        rows: i64,
        cols: i32,
        rows_per_mod: i64,
        eps: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        if let Some(func) = self.ew().fused_adaln_rmsnorm_bf16 {
            let w_ptr = weight.map_or(std::ptr::null(), |p| p as *const c_void);
            let sh_ptr = shift.map_or(std::ptr::null(), |p| p as *const c_void);
            let sc_ptr = scale.map_or(std::ptr::null(), |p| p as *const c_void);
            // SAFETY: Caller supplies valid BF16 device buffers matching `(rows, cols)` and `rows_per_mod`.
            return check_cu("adaln_rms_norm_bf16", unsafe {
                func(
                    out as *mut c_void,
                    x as *const c_void,
                    w_ptr,
                    sh_ptr,
                    sc_ptr,
                    rows,
                    cols,
                    rows_per_mod,
                    eps,
                    stream.raw(),
                )
            });
        }
        self.rms_norm_bf16(x, weight, out, rows, cols, eps, stream)?;
        if shift.is_some() || scale.is_some() {
            self.affine_modulate_bf16(out, shift, scale, out, rows, cols, rows_per_mod, stream)?;
        }
        Ok(())
    }

    /// Single-pass fused LayerNorm (+ optional weight/bias) + AdaLN modulation:
    /// `out[r, c] = (LayerNorm(x[r], eps) * weight[c]? + bias[c]?) * (1 + scale[mod_r, c]?) + shift[mod_r, c]?`.
    #[allow(clippy::too_many_arguments)]
    pub fn fused_adaln_layernorm_bf16(
        &self,
        out: CuDevicePtr,
        x: CuDevicePtr,
        weight: Option<CuDevicePtr>,
        bias: Option<CuDevicePtr>,
        shift: Option<CuDevicePtr>,
        scale: Option<CuDevicePtr>,
        rows: i64,
        cols: i32,
        rows_per_mod: i64,
        eps: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        if let Some(func) = self.ew().fused_adaln_layernorm_bf16 {
            let w_ptr = weight.map_or(std::ptr::null(), |p| p as *const c_void);
            let b_ptr = bias.map_or(std::ptr::null(), |p| p as *const c_void);
            let sh_ptr = shift.map_or(std::ptr::null(), |p| p as *const c_void);
            let sc_ptr = scale.map_or(std::ptr::null(), |p| p as *const c_void);
            // SAFETY: Caller supplies valid BF16 device buffers matching `(rows, cols)` and `rows_per_mod`.
            return check_cu("adaln_layer_norm_bf16", unsafe {
                func(
                    out as *mut c_void,
                    x as *const c_void,
                    w_ptr,
                    b_ptr,
                    sh_ptr,
                    sc_ptr,
                    rows,
                    cols,
                    rows_per_mod,
                    eps,
                    stream.raw(),
                )
            });
        }
        Err(Error::Kernel(
            "loaded sidecar is missing adaln_layer_norm_bf16; rebuild with crates/strassen-kernels/scripts/build_sidecar.sh"
                .into(),
        ))
    }

    /// Single-pass fused gated residual (`bf16x2` vectorized when aligned):
    /// `out[r, c] = residual[r, c] + gate[g_r, c]? * x[r, c]` (supports in-place `out == residual`).
    #[allow(clippy::too_many_arguments)]
    pub fn fused_gate_residual_bf16(
        &self,
        out: CuDevicePtr,
        residual: CuDevicePtr,
        x: CuDevicePtr,
        gate: Option<CuDevicePtr>,
        rows: i64,
        cols: i32,
        rows_per_gate: i64,
        stream: StreamHandle,
    ) -> Result<()> {
        if let Some(func) = self.ew().fused_gate_residual_bf16 {
            let gate_ptr = gate.map_or(std::ptr::null(), |p| p as *const c_void);
            // SAFETY: Caller supplies valid BF16 device buffers matching `(rows, cols)` and `rows_per_gate`.
            return check_cu("gated_residual_bf16", unsafe {
                func(
                    out as *mut c_void,
                    residual as *const c_void,
                    x as *const c_void,
                    gate_ptr,
                    rows,
                    cols,
                    rows_per_gate,
                    stream.raw(),
                )
            });
        }
        Err(Error::Kernel(
            "loaded sidecar is missing gated_residual_bf16; rebuild with crates/strassen-kernels/scripts/build_sidecar.sh"
                .into(),
        ))
    }

    /// Single-pass fused per-head Q/K RMSNorm + full/partial interleaved or split-half RoPE.
    ///
    /// Eliminates 2-3 separate kernel launches and 2-3 HBM round-trips over `[B, S, H, D]`.
    /// Automatically falls back to `qk_rms_norm_bf16` + `rope_4d_bf16` on older sidecars for full RoPE.
    #[allow(clippy::too_many_arguments)]
    pub fn fused_qk_rmsnorm_rope_bf16(
        &self,
        q: CuDevicePtr,
        k: Option<CuDevicePtr>,
        q_weight: Option<CuDevicePtr>,
        k_weight: Option<CuDevicePtr>,
        cos_table: CuDevicePtr,
        sin_table: CuDevicePtr,
        batch: i32,
        seq: i32,
        heads: i32,
        head_dim: i32,
        rotary_dim: i32,
        q_seq_stride: i64,
        k_seq_stride: i64,
        interleaved: bool,
        eps: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        if let Some(func) = self.ew().fused_qk_rmsnorm_rope_bf16 {
            let k_ptr = k.map_or(std::ptr::null_mut(), |p| p as *mut c_void);
            let qw_ptr = q_weight.map_or(std::ptr::null(), |p| p as *const c_void);
            let kw_ptr = k_weight.map_or(std::ptr::null(), |p| p as *const c_void);
            // SAFETY: Caller supplies valid Q/K, weight, and f32 cos/sin tables matching shape & strides.
            let rc = unsafe {
                func(
                    q as *mut c_void,
                    k_ptr,
                    qw_ptr,
                    kw_ptr,
                    cos_table as *const f32,
                    sin_table as *const f32,
                    batch,
                    seq,
                    heads,
                    head_dim,
                    rotary_dim,
                    q_seq_stride,
                    k_seq_stride,
                    i32::from(interleaved),
                    eps,
                    stream.raw(),
                )
            };
            if rc == 0 {
                return Ok(());
            }
            if rotary_dim > 0 && rotary_dim < head_dim {
                return check_cu("qk_norm_rope_bf16", rc);
            }
        }
        // Graceful fallback for older sidecars (or head_dim > 256) on full-head RoPE.
        if rotary_dim > 0 && rotary_dim < head_dim {
            return Err(Error::Kernel(
                "loaded sidecar is missing qk_norm_rope_bf16 for partial RoPE; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            ));
        }
        let tokens = i64::from(batch) * i64::from(seq);
        self.qk_rms_norm_bf16(
            q,
            q_weight.unwrap_or(0),
            q,
            tokens,
            heads,
            head_dim,
            q_seq_stride,
            eps,
            stream,
        )?;
        if let Some(k_ptr) = k {
            self.qk_rms_norm_bf16(
                k_ptr,
                k_weight.unwrap_or(0),
                k_ptr,
                tokens,
                heads,
                head_dim,
                k_seq_stride,
                eps,
                stream,
            )?;
        }
        self.rope_4d_bf16(
            q,
            k,
            cos_table,
            sin_table,
            batch,
            seq,
            heads,
            head_dim,
            q_seq_stride,
            k_seq_stride,
            interleaved,
            stream,
        )
    }

    /// Single-pass fused full-width RMSNorm (`heads * head_dim`) + per-head split-half RoPE
    /// (`LTX-2.5` self- and cross-modal attention).
    ///
    /// Automatically falls back to `rms_norm_bf16` + `rope_split_per_head_bf16` on older sidecars.
    #[allow(clippy::too_many_arguments)]
    pub fn fused_rmsnorm_rope_split_per_head_bf16(
        &self,
        q: CuDevicePtr,
        k: Option<CuDevicePtr>,
        q_weight: Option<CuDevicePtr>,
        k_weight: Option<CuDevicePtr>,
        cos_table: CuDevicePtr,
        sin_table: CuDevicePtr,
        batch: i32,
        seq: i32,
        heads: i32,
        head_dim: i32,
        q_seq_stride: i64,
        k_seq_stride: i64,
        eps: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        if let Some(func) = self.ew().fused_rmsnorm_rope_split_per_head_bf16 {
            let k_ptr = k.map_or(std::ptr::null_mut(), |p| p as *mut c_void);
            let qw_ptr = q_weight.map_or(std::ptr::null(), |p| p as *const c_void);
            let kw_ptr = k_weight.map_or(std::ptr::null(), |p| p as *const c_void);
            // SAFETY: Caller supplies valid Q/K, full-width weights, and per-head f32 cos/sin tables.
            return check_cu("qk_norm_rope_split_per_head_bf16", unsafe {
                func(
                    q as *mut c_void,
                    k_ptr,
                    qw_ptr,
                    kw_ptr,
                    cos_table as *const f32,
                    sin_table as *const f32,
                    batch,
                    seq,
                    heads,
                    head_dim,
                    q_seq_stride,
                    k_seq_stride,
                    eps,
                    stream.raw(),
                )
            });
        }
        // Graceful fallback for older sidecars without the fused symbol.
        let tokens = i64::from(batch) * i64::from(seq);
        let inner_dim = heads * head_dim;
        self.rms_norm_bf16(q, q_weight, q, tokens, inner_dim, eps, stream)?;
        if let Some(k_ptr) = k {
            self.rms_norm_bf16(k_ptr, k_weight, k_ptr, tokens, inner_dim, eps, stream)?;
        }
        self.rope_split_per_head_bf16(
            q,
            k,
            cos_table,
            sin_table,
            batch,
            seq,
            heads,
            head_dim,
            q_seq_stride,
            k_seq_stride,
            stream,
        )
    }

    /// Single-pass fused tanh-gated residual (`Qwen-Image-2` `GateMode::Tanh`):
    /// `out[r, c] = residual[r, c] + tanh(gate[g_r, c]?) * x[r, c]` (supports in-place `out == residual`).
    #[allow(clippy::too_many_arguments)]
    pub fn fused_tanh_gate_residual_bf16(
        &self,
        out: CuDevicePtr,
        residual: CuDevicePtr,
        x: CuDevicePtr,
        gate: Option<CuDevicePtr>,
        rows: i64,
        cols: i32,
        rows_per_gate: i64,
        stream: StreamHandle,
    ) -> Result<()> {
        let Some(func) = self.ew().fused_tanh_gate_residual_bf16 else {
            return Err(Error::Kernel(
                "loaded sidecar is missing tanh_gated_residual_bf16; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            ));
        };
        let gate_ptr = gate.map_or(std::ptr::null(), |p| p as *const c_void);
        // SAFETY: Caller supplies valid BF16 device buffers matching `(rows, cols)` and `rows_per_gate`.
        check_cu("tanh_gated_residual_bf16", unsafe {
            func(
                out as *mut c_void,
                residual as *const c_void,
                x as *const c_void,
                gate_ptr,
                rows,
                cols,
                rows_per_gate,
                stream.raw(),
            )
        })
    }

    /// cr-369: Single-pass packed QKV split + per-head QK-RMSNorm + 2D/3D/4D RoPE -> contiguous
    /// `[B, S, H_q, D]` / `[B, S, H_kv, D]` BF16 outputs (`strassen_fused_blocks.cu`).
    #[allow(clippy::too_many_arguments)]
    pub fn fused_qkv_norm_rope_bf16(
        &self,
        qkv: CuDevicePtr,
        q_norm_w: Option<CuDevicePtr>,
        k_norm_w: Option<CuDevicePtr>,
        cos_table: Option<CuDevicePtr>,
        sin_table: Option<CuDevicePtr>,
        q_out: CuDevicePtr,
        k_out: CuDevicePtr,
        v_out: Option<CuDevicePtr>,
        batch: i32,
        seq: i32,
        heads_q: i32,
        heads_kv: i32,
        head_dim: i32,
        rotary_dim: i32,
        qkv_seq_stride: i64,
        norm_mode: i32,
        interleaved: bool,
        eps: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        let Some(func) = self.ew().fused_qkv_norm_rope_bf16 else {
            return Err(Error::Kernel(
                "loaded sidecar is missing qkv_norm_rope_bf16; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            ));
        };
        let qw_ptr = q_norm_w.map_or(std::ptr::null(), |p| p as *const c_void);
        let kw_ptr = k_norm_w.map_or(std::ptr::null(), |p| p as *const c_void);
        let cos_ptr = cos_table.map_or(std::ptr::null(), |p| p as *const f32);
        let sin_ptr = sin_table.map_or(std::ptr::null(), |p| p as *const f32);
        let v_ptr = v_out.map_or(std::ptr::null_mut(), |p| p as *mut c_void);
        // SAFETY: Caller supplies valid BF16 QKV/output/weight buffers and F32 cos/sin tables.
        check_cu("qkv_norm_rope_bf16", unsafe {
            func(
                qkv as *const c_void,
                qw_ptr,
                kw_ptr,
                cos_ptr,
                sin_ptr,
                q_out as *mut c_void,
                k_out as *mut c_void,
                v_ptr,
                batch,
                seq,
                heads_q,
                heads_kv,
                head_dim,
                rotary_dim,
                qkv_seq_stride,
                norm_mode,
                i32::from(interleaved),
                eps,
                stream.raw(),
            )
        })
    }

    /// cr-369 (INT8): Single-pass packed QKV split + per-head QK-RMSNorm + RoPE + blockwise INT8
    /// Q/K quantization (`BHSD` padded) + optional BF16 V copy (`strassen_fused_blocks.cu`).
    #[allow(clippy::too_many_arguments)]
    pub fn fused_qkv_norm_rope_quant_int8(
        &self,
        qkv: CuDevicePtr,
        q_norm_w: Option<CuDevicePtr>,
        k_norm_w: Option<CuDevicePtr>,
        cos_table: Option<CuDevicePtr>,
        sin_table: Option<CuDevicePtr>,
        k_mean: Option<CuDevicePtr>,
        q_i8_out: CuDevicePtr,
        q_scale_out: CuDevicePtr,
        k_i8_out: CuDevicePtr,
        k_scale_out: CuDevicePtr,
        v_out: Option<CuDevicePtr>,
        batch: i32,
        seq: i32,
        heads_q: i32,
        heads_kv: i32,
        head_dim: i32,
        rotary_dim: i32,
        qkv_seq_stride: i64,
        norm_mode: i32,
        interleaved: bool,
        eps: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        let Some(func) = self.ew().fused_qkv_norm_rope_quant_int8 else {
            return Err(Error::Kernel(
                "loaded sidecar is missing qkv_norm_rope_quantize_int8; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            ));
        };
        let qw_ptr = q_norm_w.map_or(std::ptr::null(), |p| p as *const c_void);
        let kw_ptr = k_norm_w.map_or(std::ptr::null(), |p| p as *const c_void);
        let cos_ptr = cos_table.map_or(std::ptr::null(), |p| p as *const f32);
        let sin_ptr = sin_table.map_or(std::ptr::null(), |p| p as *const f32);
        let km_ptr = k_mean.map_or(std::ptr::null(), |p| p as *const f32);
        let v_ptr = v_out.map_or(std::ptr::null_mut(), |p| p as *mut c_void);
        // SAFETY: Caller supplies valid QKV, INT8 Q/K outputs, FP32 scale buffers, and optional V/k_mean.
        check_cu("qkv_norm_rope_quantize_int8", unsafe {
            func(
                qkv as *const c_void,
                qw_ptr,
                kw_ptr,
                cos_ptr,
                sin_ptr,
                km_ptr,
                q_i8_out as *mut i8,
                q_scale_out as *mut f32,
                k_i8_out as *mut i8,
                k_scale_out as *mut f32,
                v_ptr,
                batch,
                seq,
                heads_q,
                heads_kv,
                head_dim,
                rotary_dim,
                qkv_seq_stride,
                norm_mode,
                i32::from(interleaved),
                eps,
                stream.raw(),
            )
        })
    }

    /// cr-370: Single-pass gated residual + exact FP32 RMSNorm + AdaLN modulation (BF16)
    /// (`strassen_fused_blocks.cu`). `updated_res_out` may alias `residual` for in-place update.
    #[allow(clippy::too_many_arguments)]
    pub fn fused_residual_rmsnorm_adaln_bf16(
        &self,
        updated_res_out: Option<CuDevicePtr>,
        out: CuDevicePtr,
        residual: CuDevicePtr,
        x: CuDevicePtr,
        gate: Option<CuDevicePtr>,
        weight: Option<CuDevicePtr>,
        shift: Option<CuDevicePtr>,
        scale: Option<CuDevicePtr>,
        rows: i64,
        cols: i32,
        rows_per_gate: i64,
        rows_per_mod: i64,
        gate_mode: i32,
        zero_center: bool,
        eps: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        let Some(func) = self.ew().fused_residual_rmsnorm_adaln_bf16 else {
            return Err(Error::Kernel(
                "loaded sidecar is missing residual_rms_norm_adaln_bf16; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            ));
        };
        let upd_ptr = updated_res_out.map_or(std::ptr::null_mut(), |p| p as *mut c_void);
        let g_ptr = gate.map_or(std::ptr::null(), |p| p as *const c_void);
        let w_ptr = weight.map_or(std::ptr::null(), |p| p as *const c_void);
        let sh_ptr = shift.map_or(std::ptr::null(), |p| p as *const c_void);
        let sc_ptr = scale.map_or(std::ptr::null(), |p| p as *const c_void);
        // SAFETY: Caller supplies valid BF16 device buffers matching `(rows, cols)`.
        check_cu("residual_rms_norm_adaln_bf16", unsafe {
            func(
                upd_ptr,
                out as *mut c_void,
                residual as *const c_void,
                x as *const c_void,
                g_ptr,
                w_ptr,
                sh_ptr,
                sc_ptr,
                rows,
                cols,
                rows_per_gate,
                rows_per_mod,
                gate_mode,
                i32::from(zero_center),
                eps,
                stream.raw(),
            )
        })
    }

    /// cr-370 (FP8): Single-pass gated residual + exact FP32 RMSNorm + AdaLN + rowwise FP8 E4M3fn
    /// quantization + optional BF16 output (`strassen_fused_blocks.cu`).
    #[allow(clippy::too_many_arguments)]
    pub fn fused_residual_rmsnorm_adaln_fp8(
        &self,
        updated_res_out: Option<CuDevicePtr>,
        fp8_out: CuDevicePtr,
        row_scales_out: CuDevicePtr,
        bf16_out_opt: Option<CuDevicePtr>,
        residual: CuDevicePtr,
        x: CuDevicePtr,
        gate: Option<CuDevicePtr>,
        weight: Option<CuDevicePtr>,
        shift: Option<CuDevicePtr>,
        scale: Option<CuDevicePtr>,
        rows: i64,
        cols: i32,
        rows_per_gate: i64,
        rows_per_mod: i64,
        gate_mode: i32,
        zero_center: bool,
        eps: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        let Some(func) = self.ew().fused_residual_rmsnorm_adaln_fp8 else {
            return Err(Error::Kernel(
                "loaded sidecar is missing residual_rms_norm_adaln_quantize_fp8; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            ));
        };
        let upd_ptr = updated_res_out.map_or(std::ptr::null_mut(), |p| p as *mut c_void);
        let bf16_ptr = bf16_out_opt.map_or(std::ptr::null_mut(), |p| p as *mut c_void);
        let g_ptr = gate.map_or(std::ptr::null(), |p| p as *const c_void);
        let w_ptr = weight.map_or(std::ptr::null(), |p| p as *const c_void);
        let sh_ptr = shift.map_or(std::ptr::null(), |p| p as *const c_void);
        let sc_ptr = scale.map_or(std::ptr::null(), |p| p as *const c_void);
        // SAFETY: Caller supplies valid BF16 inputs, FP8 E4M3fn output `[rows, cols]`, and FP32 scales `[rows]`.
        check_cu("residual_rms_norm_adaln_quantize_fp8", unsafe {
            func(
                upd_ptr,
                fp8_out as *mut c_void,
                row_scales_out as *mut f32,
                bf16_ptr,
                residual as *const c_void,
                x as *const c_void,
                g_ptr,
                w_ptr,
                sh_ptr,
                sc_ptr,
                rows,
                cols,
                rows_per_gate,
                rows_per_mod,
                gate_mode,
                i32::from(zero_center),
                eps,
                stream.raw(),
            )
        })
    }

    /// 4-for-1 H3 3D Video/Image VAE asymmetric reflect spatial pad `(pad_l, pad_r, pad_t, pad_b)`
    /// + causal zero temporal prepend `pad_t_left` on 5D `[N, C, T, H, W]` (BF16 or FP32).
    #[allow(clippy::too_many_arguments)]
    pub fn causal_pad3d_bf16_f32(
        &self,
        src: CuDevicePtr,
        dst: CuDevicePtr,
        n: i32,
        c: i32,
        t_in: i32,
        h_in: i32,
        w_in: i32,
        pad_t_left: i32,
        pad_l: i32,
        pad_r: i32,
        pad_t: i32,
        pad_b: i32,
        is_fp32: bool,
        stream: StreamHandle,
    ) -> Result<()> {
        let vae = self.sidecar.require_vae_3d()?;
        // SAFETY: Caller supplies valid 5D `[N, C, T, H, W]` device buffers matching `is_fp32`.
        check_cu("causal_pad3d", unsafe {
            (vae.causal_pad3d_bf16_f32)(
                src as *const c_void,
                dst as *mut c_void,
                n,
                c,
                t_in,
                h_in,
                w_in,
                pad_t_left,
                pad_l,
                pad_r,
                pad_t,
                pad_b,
                i32::from(is_fp32),
                stream.raw(),
            )
        })
    }

    /// Strict-FP32 RMSNorm supporting both affine (`weight = Some(...)`) and affine-less
    /// (`weight = None`, e.g. H3 ViT decoder QK-RMSNorm). Supports in-place `out == x`.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_fp32(
        &self,
        x: CuDevicePtr,
        weight: Option<CuDevicePtr>,
        out: CuDevicePtr,
        rows: i64,
        dim: i32,
        eps: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        let vae = self.sidecar.require_vae_3d()?;
        let w_ptr = weight.map_or(std::ptr::null(), |p| p as *const f32);
        // SAFETY: Caller supplies valid FP32 device buffers matching `(rows, dim)`.
        check_cu("rms_norm_f32", unsafe {
            (vae.rmsnorm_fp32)(
                x as *const f32,
                w_ptr,
                out as *mut f32,
                rows,
                dim,
                eps,
                stream.raw(),
            )
        })
    }

    /// In-place LayerScale residual update (`x += y * scale`) with FP32 scale over FP32 or BF16 activations.
    #[allow(clippy::too_many_arguments)]
    pub fn layerscale_residual_bf16_f32(
        &self,
        x: CuDevicePtr,
        y: CuDevicePtr,
        scale: CuDevicePtr,
        rows: i64,
        dim: i32,
        act_is_fp32: bool,
        stream: StreamHandle,
    ) -> Result<()> {
        let vae = self.sidecar.require_vae_3d()?;
        // SAFETY: Caller supplies valid device buffers matching `(rows, dim)` and `act_is_fp32`.
        check_cu("layer_scale_residual_bf16_f32", unsafe {
            (vae.layerscale_residual_bf16_f32)(
                x as *mut c_void,
                y as *const c_void,
                scale as *const f32,
                rows,
                dim,
                i32::from(act_is_fp32),
                stream.raw(),
            )
        })
    }

    /// In-place LayerScale residual update (`x += y * scale`) with FP32 scale over FP16 activations.
    #[allow(clippy::too_many_arguments)]
    pub fn layerscale_residual_f16_f32(
        &self,
        x: CuDevicePtr,
        y: CuDevicePtr,
        scale: CuDevicePtr,
        rows: i64,
        dim: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let vae = self.sidecar.require_vae_3d()?;
        let func = vae.layerscale_residual_f16_f32.ok_or_else(|| {
            Error::Unsupported(
                "loaded sidecar does not export layer_scale_residual_f16_f32".into(),
            )
        })?;
        // SAFETY: Caller supplies valid FP16 `x`/`y` and FP32 `scale` buffers matching `(rows, dim)`.
        check_cu("layer_scale_residual_f16_f32", unsafe {
            func(
                x as *mut c_void,
                y as *const c_void,
                scale as *const f32,
                rows,
                dim,
                stream.raw(),
            )
        })
    }

    /// In-place 2D/3D ViT partial RoPE (`rot_dim <= head_dim`, leaving `num_suffix_tokens` unrotated)
    /// over FP32 or BF16 `[B, S, H, D]` Q (and optional K) tensors.
    #[allow(clippy::too_many_arguments)]
    pub fn vit_rope_nd_f32_bf16(
        &self,
        q: CuDevicePtr,
        k: Option<CuDevicePtr>,
        cos_table: CuDevicePtr,
        sin_table: CuDevicePtr,
        batch: i32,
        seq: i32,
        num_suffix_tokens: i32,
        heads: i32,
        head_dim: i32,
        rot_dim: i32,
        q_seq_stride: i64,
        k_seq_stride: i64,
        interleaved: bool,
        is_fp32: bool,
        stream: StreamHandle,
    ) -> Result<()> {
        let vae = self.sidecar.require_vae_3d()?;
        let k_ptr = k.map_or(std::ptr::null_mut(), |p| p as *mut c_void);
        // SAFETY: Caller supplies valid Q/K and FP32 cos/sin buffers matching geometry & strides.
        check_cu("rope_nd", unsafe {
            (vae.vit_rope_nd_f32_bf16)(
                q as *mut c_void,
                k_ptr,
                cos_table as *const f32,
                sin_table as *const f32,
                batch,
                seq,
                num_suffix_tokens,
                heads,
                head_dim,
                rot_dim,
                q_seq_stride,
                k_seq_stride,
                i32::from(interleaved),
                i32::from(is_fp32),
                stream.raw(),
            )
        })
    }

    /// Strict-FP32 channel-wise Snake1D activation (`x + (1 / (alpha + 1e-9)) * sin^2(alpha * x)`)
    /// on `[B, C, L]`.
    #[allow(clippy::too_many_arguments)]
    pub fn snake1d_f32(
        &self,
        x: CuDevicePtr,
        alpha: CuDevicePtr,
        out: CuDevicePtr,
        batch: i32,
        channels: i32,
        length: i64,
        stream: StreamHandle,
    ) -> Result<()> {
        let audio = self.sidecar.require_audio_f32()?;
        // SAFETY: Caller supplies valid FP32 device buffers matching `[batch, channels, length]`.
        check_cu("snake_f32", unsafe {
            (audio.snake1d_f32)(
                x as *const f32,
                alpha as *const f32,
                out as *mut f32,
                batch,
                channels,
                length,
                stream.raw(),
            )
        })
    }

    /// Strict-FP32 BigVGAN `SnakeBeta` activation on `[B, C, L]` with `alpha_logscale` mode flag.
    #[allow(clippy::too_many_arguments)]
    pub fn snake_beta_f32(
        &self,
        x: CuDevicePtr,
        alpha: CuDevicePtr,
        beta: Option<CuDevicePtr>,
        out: CuDevicePtr,
        batch: i32,
        channels: i32,
        length: i64,
        alpha_logscale: bool,
        stream: StreamHandle,
    ) -> Result<()> {
        let audio = self.sidecar.require_audio_f32()?;
        let beta_ptr = beta.map_or(std::ptr::null(), |p| p as *const f32);
        // SAFETY: Caller supplies valid FP32 device buffers matching `[batch, channels, length]`.
        check_cu("snake_beta_f32", unsafe {
            (audio.snake_beta_f32)(
                x as *const f32,
                alpha as *const f32,
                beta_ptr,
                out as *mut f32,
                batch,
                channels,
                length,
                i32::from(alpha_logscale),
                stream.raw(),
            )
        })
    }

    /// Strict-FP32 1D convolution (`[N, C_in, L] -> [N, C_out, L_out]`) with stride, dilation,
    /// groups, asymmetric `(pad_left, pad_right)`, and `pad_mode` (`0=zero, 1=replicate, 2=reflect`).
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_f32(
        &self,
        x: CuDevicePtr,
        weight: CuDevicePtr,
        bias: Option<CuDevicePtr>,
        out: CuDevicePtr,
        batch: i32,
        c_in: i32,
        l_in: i32,
        c_out: i32,
        kernel: i32,
        stride: i32,
        pad_left: i32,
        pad_right: i32,
        dilation: i32,
        groups: i32,
        pad_mode: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let audio = self.sidecar.require_audio_f32()?;
        let bias_ptr = bias.map_or(std::ptr::null(), |p| p as *const f32);
        // SAFETY: Caller supplies valid FP32 device buffers matching the validated 1D conv geometry.
        check_cu("conv1d_f32", unsafe {
            (audio.conv1d_f32)(
                x as *const f32,
                weight as *const f32,
                bias_ptr,
                out as *mut f32,
                batch,
                c_in,
                l_in,
                c_out,
                kernel,
                stride,
                pad_left,
                pad_right,
                dilation,
                groups,
                pad_mode,
                stream.raw(),
            )
        })
    }

    /// Strict-FP32 1D transposed convolution (`[N, C_in, L] -> [N, C_out, L_out]`) with stride,
    /// padding, output_padding, dilation, and groups.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_transpose1d_f32(
        &self,
        x: CuDevicePtr,
        weight: CuDevicePtr,
        bias: Option<CuDevicePtr>,
        out: CuDevicePtr,
        batch: i32,
        c_in: i32,
        l_in: i32,
        c_out: i32,
        kernel: i32,
        stride: i32,
        padding: i32,
        output_padding: i32,
        dilation: i32,
        groups: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let audio = self.sidecar.require_audio_f32()?;
        let bias_ptr = bias.map_or(std::ptr::null(), |p| p as *const f32);
        // SAFETY: Caller supplies valid FP32 device buffers matching the validated transpose-1D geometry.
        check_cu("conv_transpose1d_f32", unsafe {
            (audio.conv_transpose1d_f32)(
                x as *const f32,
                weight as *const f32,
                bias_ptr,
                out as *mut f32,
                batch,
                c_in,
                l_in,
                c_out,
                kernel,
                stride,
                padding,
                output_padding,
                dilation,
                groups,
                stream.raw(),
            )
        })
    }

    /// Whether the loaded sidecar exports cuBLASLt-backed strict-FP32 Conv1d helpers.
    pub fn has_conv1d_gemm_helpers(&self) -> bool {
        self.sidecar.audio_f32().is_some_and(|a| {
            a.im2col_1d_f32.is_some()
                && a.transpose_add_bias_1d_f32.is_some()
                && a.conv1d_depthwise_f32.is_some()
        })
    }

    /// Whether the loaded sidecar exports cuBLASLt-backed strict-FP32 ConvTranspose1d helpers.
    pub fn has_conv_transpose1d_gemm_helpers(&self) -> bool {
        self.sidecar.audio_f32().is_some_and(|a| {
            a.transpose_pack_1d_f32.is_some() && a.col2im_1d_f32.is_some()
        })
    }

    /// Whether the loaded sidecar exports `add_bias_f32` and `add_bias_nchw_f32`.
    pub fn has_add_bias_f32(&self) -> bool {
        self.sidecar
            .audio_f32()
            .is_some_and(|a| a.add_bias_f32.is_some() && a.add_nchw_bias_f32.is_some())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn im2col_1d_f32(
        &self,
        x: CuDevicePtr,
        col: CuDevicePtr,
        c_in: i32,
        l_in: i32,
        batch_idx: i32,
        c_in_start: i32,
        cin_g: i32,
        ox_start: i32,
        l_tile: i32,
        kernel: i32,
        stride: i32,
        pad_left: i32,
        dilation: i32,
        pad_mode: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self
            .sidecar
            .audio_f32()
            .and_then(|a| a.im2col_1d_f32)
            .ok_or_else(|| Error::Unsupported("sidecar missing im2col_1d_f32".into()))?;
        // SAFETY: Caller supplies valid FP32 device buffers matching the validated 1D strip geometry.
        check_cu("im2col_1d_f32", unsafe {
            func(
                x as *const f32,
                col as *mut f32,
                c_in,
                l_in,
                batch_idx,
                c_in_start,
                cin_g,
                ox_start,
                l_tile,
                kernel,
                stride,
                pad_left,
                dilation,
                pad_mode,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn transpose_add_bias_1d_f32(
        &self,
        y_t: CuDevicePtr,
        bias: Option<CuDevicePtr>,
        out: CuDevicePtr,
        c_out: i32,
        l_out: i32,
        batch_idx: i32,
        c_out_start: i32,
        cout_g: i32,
        ox_start: i32,
        l_tile: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self
            .sidecar
            .audio_f32()
            .and_then(|a| a.transpose_add_bias_1d_f32)
            .ok_or_else(|| {
                Error::Unsupported("sidecar missing nlc_to_ncl_add_bias_f32".into())
            })?;
        let bias_ptr = bias.map_or(std::ptr::null(), |p| p as *const f32);
        // SAFETY: Caller supplies valid FP32 device buffers matching `[l_tile, cout_g]` and `out`.
        check_cu("nlc_to_ncl_add_bias_f32", unsafe {
            func(
                y_t as *const f32,
                bias_ptr,
                out as *mut f32,
                c_out,
                l_out,
                batch_idx,
                c_out_start,
                cout_g,
                ox_start,
                l_tile,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn transpose_pack_1d_f32(
        &self,
        x: CuDevicePtr,
        x_t: CuDevicePtr,
        c_in: i32,
        l_in: i32,
        batch_idx: i32,
        c_in_start: i32,
        cin_g: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self
            .sidecar
            .audio_f32()
            .and_then(|a| a.transpose_pack_1d_f32)
            .ok_or_else(|| {
                Error::Unsupported("sidecar missing ncl_to_nlc_f32".into())
            })?;
        // SAFETY: Caller supplies valid FP32 device buffers matching `[c_in, l_in]` and `[l_in, cin_g]`.
        check_cu("ncl_to_nlc_f32", unsafe {
            func(
                x as *const f32,
                x_t as *mut f32,
                c_in,
                l_in,
                batch_idx,
                c_in_start,
                cin_g,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn col2im_1d_f32(
        &self,
        col: CuDevicePtr,
        bias: Option<CuDevicePtr>,
        out: CuDevicePtr,
        c_out: i32,
        l_in: i32,
        l_out: i32,
        batch_idx: i32,
        c_out_start: i32,
        cout_g: i32,
        kernel: i32,
        stride: i32,
        padding: i32,
        dilation: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self
            .sidecar
            .audio_f32()
            .and_then(|a| a.col2im_1d_f32)
            .ok_or_else(|| Error::Unsupported("sidecar missing col2im_1d_f32".into()))?;
        let bias_ptr = bias.map_or(std::ptr::null(), |p| p as *const f32);
        // SAFETY: Caller supplies valid FP32 device buffers matching `[l_in, cout_g * kernel]` and `out`.
        check_cu("col2im_1d_f32", unsafe {
            func(
                col as *const f32,
                bias_ptr,
                out as *mut f32,
                c_out,
                l_in,
                l_out,
                batch_idx,
                c_out_start,
                cout_g,
                kernel,
                stride,
                padding,
                dilation,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_depthwise_f32(
        &self,
        x: CuDevicePtr,
        weight: CuDevicePtr,
        bias: Option<CuDevicePtr>,
        out: CuDevicePtr,
        batch: i32,
        channels: i32,
        l_in: i32,
        kernel: i32,
        stride: i32,
        pad_left: i32,
        pad_right: i32,
        dilation: i32,
        pad_mode: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self
            .sidecar
            .audio_f32()
            .and_then(|a| a.conv1d_depthwise_f32)
            .ok_or_else(|| {
                Error::Unsupported("sidecar missing conv1d_depthwise_f32".into())
            })?;
        let bias_ptr = bias.map_or(std::ptr::null(), |p| p as *const f32);
        // SAFETY: Caller supplies valid FP32 device buffers matching depthwise 1D geometry.
        check_cu("conv1d_depthwise_f32", unsafe {
            func(
                x as *const f32,
                weight as *const f32,
                bias_ptr,
                out as *mut f32,
                batch,
                channels,
                l_in,
                kernel,
                stride,
                pad_left,
                pad_right,
                dilation,
                pad_mode,
                stream.raw(),
            )
        })
    }

    pub fn add_bias_f32(
        &self,
        y: CuDevicePtr,
        bias: CuDevicePtr,
        rows: i64,
        cols: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self
            .sidecar
            .audio_f32()
            .and_then(|a| a.add_bias_f32)
            .ok_or_else(|| Error::Unsupported("sidecar missing add_bias_f32".into()))?;
        // SAFETY: Caller supplies valid FP32 device buffers for `[rows, cols]` and `[cols]`.
        check_cu("add_bias_f32", unsafe {
            func(y as *mut f32, bias as *const f32, rows, cols, stream.raw())
        })
    }

    pub fn add_nchw_bias_f32(
        &self,
        y: CuDevicePtr,
        bias: CuDevicePtr,
        batch: i32,
        channels: i32,
        spatial: i64,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self
            .sidecar
            .audio_f32()
            .and_then(|a| a.add_nchw_bias_f32)
            .ok_or_else(|| {
                Error::Unsupported("sidecar missing add_bias_nchw_f32".into())
            })?;
        // SAFETY: Caller supplies valid FP32 device buffers for `[batch, channels, spatial]` and `[channels]`.
        check_cu("add_bias_nchw_f32", unsafe {
            func(
                y as *mut f32,
                bias as *const f32,
                batch,
                channels,
                spatial,
                stream.raw(),
            )
        })
    }

    /// Elementwise dtype cast across F32 (`0`), BF16 (`1`), and FP16 (`2`).
    #[allow(clippy::too_many_arguments)]
    pub fn cast_dtype(
        &self,
        src: CuDevicePtr,
        dst: CuDevicePtr,
        count: i64,
        src_dtype: i32,
        dst_dtype: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let vae = self.sidecar.require_vae_3d()?;
        let Some(func) = vae.cast_dtype else {
            return Err(Error::Kernel(
                "loaded sidecar is missing cast; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            ));
        };
        // SAFETY: Caller supplies valid device buffers matching `count`, `src_dtype`, and `dst_dtype`.
        check_cu("cast", unsafe {
            func(
                src as *const c_void,
                dst as *mut c_void,
                count,
                src_dtype,
                dst_dtype,
                stream.raw(),
            )
        })
    }

    /// General ND strided-to-contiguous copy (up to 6D, `elem_bytes` in `{1, 2, 4, 8}`).
    #[allow(clippy::too_many_arguments)]
    pub fn copy_strided(
        &self,
        src: CuDevicePtr,
        dst: CuDevicePtr,
        shape: &[i64],
        strides: &[i64],
        elem_bytes: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        if shape.len() != strides.len() || shape.len() > 6 {
            return Err(Error::Config(format!(
                "copy_strided invalid shape/strides ranks: shape={}, strides={}",
                shape.len(),
                strides.len()
            )));
        }
        let vae = self.sidecar.require_vae_3d()?;
        let Some(func) = vae.copy_strided else {
            return Err(Error::Kernel(
                "loaded sidecar is missing copy_strided; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            ));
        };
        let shape_ptr = if shape.is_empty() {
            std::ptr::null()
        } else {
            shape.as_ptr()
        };
        let strides_ptr = if strides.is_empty() {
            std::ptr::null()
        } else {
            strides.as_ptr()
        };
        // SAFETY: `shape` and `strides` point to valid host slices of length `shape.len() <= 6`,
        // copied by value inside the C launcher before kernel launch; device buffers are validated by caller.
        check_cu("copy_strided", unsafe {
            func(
                src as *const c_void,
                dst as *mut c_void,
                shape.len() as i32,
                shape_ptr,
                strides_ptr,
                elem_bytes,
                stream.raw(),
            )
        })
    }

    /// Dense NCDHW FP32 3D convolution with optional bias and asymmetric temporal padding.
    #[allow(clippy::too_many_arguments)]
    pub fn conv3d_f32(
        &self,
        x: CuDevicePtr,
        weight: CuDevicePtr,
        bias: Option<CuDevicePtr>,
        out: CuDevicePtr,
        n: i32,
        c_in: i32,
        t_in: i32,
        h_in: i32,
        w_in: i32,
        c_out: i32,
        kt: i32,
        kh: i32,
        kw: i32,
        stride_t: i32,
        stride_h: i32,
        stride_w: i32,
        pad_t_left: i32,
        pad_t_right: i32,
        pad_h: i32,
        pad_w: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let vae = self.sidecar.require_vae_3d()?;
        let Some(func) = vae.conv3d_f32 else {
            return Err(Error::Kernel(
                "loaded sidecar is missing conv3d_f32; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            ));
        };
        let bias_ptr = bias.map_or(std::ptr::null(), |p| p as *const f32);
        // SAFETY: Caller supplies valid FP32 device buffers matching the validated NCDHW Conv3d geometry.
        check_cu("conv3d_f32", unsafe {
            func(
                x as *const f32,
                weight as *const f32,
                bias_ptr,
                out as *mut f32,
                n,
                c_in,
                t_in,
                h_in,
                w_in,
                c_out,
                kt,
                kh,
                kw,
                stride_t,
                stride_h,
                stride_w,
                pad_t_left,
                pad_t_right,
                pad_h,
                pad_w,
                stream.raw(),
            )
        })
    }

    /// Dense NCDHW BF16 3D convolution with FP32 accumulation, optional bias, and asymmetric temporal padding.
    #[allow(clippy::too_many_arguments)]
    pub fn conv3d_bf16(
        &self,
        x: CuDevicePtr,
        weight: CuDevicePtr,
        bias: Option<CuDevicePtr>,
        out: CuDevicePtr,
        n: i32,
        c_in: i32,
        t_in: i32,
        h_in: i32,
        w_in: i32,
        c_out: i32,
        kt: i32,
        kh: i32,
        kw: i32,
        stride_t: i32,
        stride_h: i32,
        stride_w: i32,
        pad_t_left: i32,
        pad_t_right: i32,
        pad_h: i32,
        pad_w: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let vae = self.sidecar.require_vae_3d()?;
        let Some(func) = vae.conv3d_bf16 else {
            return Err(Error::Kernel(
                "loaded sidecar is missing conv3d_bf16; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            ));
        };
        let bias_ptr = bias.map_or(std::ptr::null(), |p| p as *const c_void);
        // SAFETY: Caller supplies valid BF16 device buffers matching the validated NCDHW Conv3d geometry.
        check_cu("conv3d_bf16", unsafe {
            func(
                x as *const c_void,
                weight as *const c_void,
                bias_ptr,
                out as *mut c_void,
                n,
                c_in,
                t_in,
                h_in,
                w_in,
                c_out,
                kt,
                kh,
                kw,
                stride_t,
                stride_h,
                stride_w,
                pad_t_left,
                pad_t_right,
                pad_h,
                pad_w,
                stream.raw(),
            )
        })
    }

    /// Dense NCDHW FP16 3D convolution with FP32 accumulation, optional bias, and asymmetric temporal padding.
    #[allow(clippy::too_many_arguments)]
    pub fn conv3d_f16(
        &self,
        x: CuDevicePtr,
        weight: CuDevicePtr,
        bias: Option<CuDevicePtr>,
        out: CuDevicePtr,
        n: i32,
        c_in: i32,
        t_in: i32,
        h_in: i32,
        w_in: i32,
        c_out: i32,
        kt: i32,
        kh: i32,
        kw: i32,
        stride_t: i32,
        stride_h: i32,
        stride_w: i32,
        pad_t_left: i32,
        pad_t_right: i32,
        pad_h: i32,
        pad_w: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let vae = self.sidecar.require_vae_3d()?;
        let func = vae.conv3d_f16.ok_or_else(|| {
            Error::Unsupported(
                "loaded sidecar does not export conv3d_f16; rebuild sidecar".into(),
            )
        })?;
        let bias_ptr = bias.map_or(std::ptr::null(), |p| p as *const c_void);
        // SAFETY: Caller supplies valid FP16 device buffers matching the validated NCDHW Conv3d geometry.
        check_cu("conv3d_f16", unsafe {
            func(
                x as *const c_void,
                weight as *const c_void,
                bias_ptr,
                out as *mut c_void,
                n,
                c_in,
                t_in,
                h_in,
                w_in,
                c_out,
                kt,
                kh,
                kw,
                stride_t,
                stride_h,
                stride_w,
                pad_t_left,
                pad_t_right,
                pad_h,
                pad_w,
                stream.raw(),
            )
        })
    }

    /// Single-pass zero-center FP32 RMSNorm: `(1 + weight) * rms_norm(x)`.
    #[allow(clippy::too_many_arguments)]
    pub fn zero_center_rms_norm_f32(
        &self,
        x: CuDevicePtr,
        weight: Option<CuDevicePtr>,
        out: CuDevicePtr,
        rows: i64,
        dim: i32,
        eps: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        let vae = self.sidecar.require_vae_3d()?;
        let Some(func) = vae.zero_center_rms_norm_f32 else {
            return Err(Error::Kernel(
                "loaded sidecar is missing rms_norm_zero_centered_f32; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            ));
        };
        let w_ptr = weight.map_or(std::ptr::null(), |p| p as *const f32);
        // SAFETY: Caller supplies valid FP32 device buffers matching `(rows, dim)`.
        check_cu("rms_norm_zero_centered_f32", unsafe {
            func(
                x as *const f32,
                w_ptr,
                out as *mut f32,
                rows,
                dim,
                eps,
                stream.raw(),
            )
        })
    }

    /// Single-pass zero-center BF16 RMSNorm: `(1 + weight) * rms_norm(x)`.
    #[allow(clippy::too_many_arguments)]
    pub fn zero_center_rms_norm_bf16(
        &self,
        x: CuDevicePtr,
        weight: Option<CuDevicePtr>,
        out: CuDevicePtr,
        rows: i64,
        dim: i32,
        eps: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        let Some(func) = self.ew().zero_center_rms_norm_bf16 else {
            return Err(Error::Kernel(
                "loaded sidecar is missing rms_norm_zero_centered_bf16; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            ));
        };
        let w_ptr = weight.map_or(std::ptr::null(), |p| p as *const c_void);
        // SAFETY: Caller supplies valid BF16 device buffers matching `(rows, dim)`.
        check_cu("rms_norm_zero_centered_bf16", unsafe {
            func(
                x as *const c_void,
                w_ptr,
                out as *mut c_void,
                rows,
                dim,
                eps,
                stream.raw(),
            )
        })
    }

    /// Single-pass zero-center FP16 RMSNorm: `(1 + weight) * rms_norm(x)`.
    #[allow(clippy::too_many_arguments)]
    pub fn zero_center_rms_norm_f16(
        &self,
        x: CuDevicePtr,
        weight: Option<CuDevicePtr>,
        out: CuDevicePtr,
        rows: i64,
        dim: i32,
        eps: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self.ew().zero_center_rms_norm_f16.ok_or_else(|| {
            Error::Unsupported(
                "loaded sidecar does not export rms_norm_zero_centered_f16".into(),
            )
        })?;
        let w_ptr = weight.map_or(std::ptr::null(), |p| p as *const c_void);
        // SAFETY: Caller supplies valid FP16 device buffers matching `(rows, dim)`.
        check_cu("rms_norm_zero_centered_f16", unsafe {
            func(
                x as *const c_void,
                w_ptr,
                out as *mut c_void,
                rows,
                dim,
                eps,
                stream.raw(),
            )
        })
    }

    /// Strict-FP32 in-place elementwise addition: `x += y`.
    pub fn add_f32_inplace(
        &self,
        x: CuDevicePtr,
        y: CuDevicePtr,
        count: i64,
        stream: StreamHandle,
    ) -> Result<()> {
        let audio = self.sidecar.require_audio_f32()?;
        let Some(func) = audio.add_f32_inplace else {
            return Err(Error::Kernel(
                "loaded sidecar is missing add_f32; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            ));
        };
        // SAFETY: Caller supplies valid FP32 device buffers of `count` elements.
        check_cu("add_f32", unsafe {
            func(x as *mut f32, y as *const f32, count, stream.raw())
        })
    }

    /// Strict-FP32 in-place scalar multiplication: `x *= scale`.
    pub fn scale_f32_inplace(
        &self,
        x: CuDevicePtr,
        scale: f32,
        count: i64,
        stream: StreamHandle,
    ) -> Result<()> {
        let audio = self.sidecar.require_audio_f32()?;
        let Some(func) = audio.scale_f32_inplace else {
            return Err(Error::Kernel(
                "loaded sidecar is missing scale_f32; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            ));
        };
        // SAFETY: Caller supplies a valid FP32 device buffer of `count` elements.
        check_cu("scale_f32", unsafe {
            func(x as *mut f32, scale, count, stream.raw())
        })
    }

    /// Strict-FP32 in-place clamp: `x = clamp(x, min_val, max_val)`.
    pub fn clamp_f32_inplace(
        &self,
        x: CuDevicePtr,
        min_val: f32,
        max_val: f32,
        count: i64,
        stream: StreamHandle,
    ) -> Result<()> {
        let audio = self.sidecar.require_audio_f32()?;
        let Some(func) = audio.clamp_f32_inplace else {
            return Err(Error::Kernel(
                "loaded sidecar is missing clamp_f32; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            ));
        };
        // SAFETY: Caller supplies a valid FP32 device buffer of `count` elements.
        check_cu("clamp_f32", unsafe {
            func(x as *mut f32, min_val, max_val, count, stream.raw())
        })
    }

    /// BF16 in-place clamp: `x = clamp(x, min_val, max_val)`.
    pub fn clamp_bf16_inplace(
        &self,
        x: CuDevicePtr,
        min_val: f32,
        max_val: f32,
        count: i64,
        stream: StreamHandle,
    ) -> Result<()> {
        let Some(func) = self.ew().clamp_bf16_inplace else {
            return Err(Error::Kernel(
                "loaded sidecar is missing clamp_bf16; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            ));
        };
        // SAFETY: Caller supplies a valid BF16 device buffer of `count` elements.
        check_cu("clamp_bf16", unsafe {
            func(x as *mut c_void, min_val, max_val, count, stream.raw())
        })
    }

    /// FP16 in-place clamp: `x = clamp(x, min_val, max_val)`.
    pub fn clamp_f16_inplace(
        &self,
        x: CuDevicePtr,
        min_val: f32,
        max_val: f32,
        count: i64,
        stream: StreamHandle,
    ) -> Result<()> {
        let func = self.ew().clamp_f16_inplace.ok_or_else(|| {
            Error::Unsupported(
                "loaded sidecar does not export clamp_f16".into(),
            )
        })?;
        // SAFETY: Caller supplies a valid FP16 device buffer of `count` elements.
        check_cu("clamp_f16", unsafe {
            func(x as *mut c_void, min_val, max_val, count, stream.raw())
        })
    }

    /// Strict-FP32 SiLU activation: `out = x / (1 + exp(-x))`.
    pub fn silu_f32(
        &self,
        x: CuDevicePtr,
        out: CuDevicePtr,
        count: i64,
        stream: StreamHandle,
    ) -> Result<()> {
        let audio = self.sidecar.require_audio_f32()?;
        let Some(func) = audio.silu_f32 else {
            return Err(Error::Kernel(
                "loaded sidecar is missing silu_f32; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            ));
        };
        // SAFETY: Caller supplies valid FP32 device buffers of `count` elements.
        check_cu("silu_f32", unsafe {
            func(x as *const f32, out as *mut f32, count, stream.raw())
        })
    }

    /// 1D boundary-replicate pad on `[B, C, L]` (`elem_bytes` in `{1, 2, 4, 8}`).
    #[allow(clippy::too_many_arguments)]
    pub fn pad_1d_replicate(
        &self,
        src: CuDevicePtr,
        dst: CuDevicePtr,
        batch: i32,
        channels: i32,
        l_in: i32,
        pad_left: i32,
        pad_right: i32,
        elem_bytes: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let audio = self.sidecar.require_audio_f32()?;
        let Some(func) = audio.pad_1d_replicate else {
            return Err(Error::Kernel(
                "loaded sidecar is missing pad_replicate_1d; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            ));
        };
        // SAFETY: Caller supplies valid `[batch, channels, l_in]` and `[batch, channels, l_in + pad_left + pad_right]` device buffers.
        check_cu("pad_replicate_1d", unsafe {
            func(
                src as *const c_void,
                dst as *mut c_void,
                batch,
                channels,
                l_in,
                pad_left,
                pad_right,
                elem_bytes,
                stream.raw(),
            )
        })
    }

    /// Strict-FP32 Kaiser-sinc 1D upsample or downsample with shared filter `[filter_len]`.
    #[allow(clippy::too_many_arguments)]
    pub fn kaiser_sinc_resample1d_f32(
        &self,
        x: CuDevicePtr,
        filter: CuDevicePtr,
        out: CuDevicePtr,
        batch: i32,
        channels: i32,
        l_in: i32,
        filter_len: i32,
        ratio: i32,
        upsample: bool,
        stream: StreamHandle,
    ) -> Result<()> {
        let audio = self.sidecar.require_audio_f32()?;
        let Some(func) = audio.kaiser_sinc_resample1d_f32 else {
            return Err(Error::Kernel(
                "loaded sidecar is missing resample_1d_sinc_f32; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            ));
        };
        // SAFETY: Caller supplies valid FP32 input, filter, and output device buffers matching geometry.
        check_cu("resample_1d_sinc_f32", unsafe {
            func(
                x as *const f32,
                filter as *const f32,
                out as *mut f32,
                batch,
                channels,
                l_in,
                filter_len,
                ratio,
                i32::from(upsample),
                stream.raw(),
            )
        })
    }

    /// BF16 SiTU activation (`(4 * tanh(g / 4) * sig(g)) * (25 * tanh(u / 25))`), packed or split.
    #[allow(clippy::too_many_arguments)]
    pub fn situ_bf16(
        &self,
        gate_up: CuDevicePtr,
        up: Option<CuDevicePtr>,
        out: CuDevicePtr,
        rows: i64,
        inner_dim: i32,
        in_row_stride: i64,
        out_row_stride: i64,
        gate_first: bool,
        stream: StreamHandle,
    ) -> Result<()> {
        let Some(func) = self.ew().situ_bf16 else {
            return Err(Error::Kernel(
                "loaded sidecar is missing situ_bf16; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            ));
        };
        let up_ptr = up.map_or(std::ptr::null(), |p| p as *const c_void);
        // SAFETY: Caller supplies valid BF16 device buffers matching `(rows, inner_dim)` and strides.
        check_cu("situ_bf16", unsafe {
            func(
                gate_up as *const c_void,
                up_ptr,
                out as *mut c_void,
                rows,
                inner_dim,
                in_row_stride,
                out_row_stride,
                i32::from(gate_first),
                stream.raw(),
            )
        })
    }

    /// BF16 gated sigmoid multiply: `out = x * sigmoid(gate)`.
    pub fn sigmoid_mul_bf16(
        &self,
        x: CuDevicePtr,
        gate: CuDevicePtr,
        out: CuDevicePtr,
        count: i64,
        stream: StreamHandle,
    ) -> Result<()> {
        let Some(func) = self.ew().sigmoid_mul_bf16 else {
            return Err(Error::Kernel(
                "loaded sidecar is missing sigmoid_gate_bf16; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            ));
        };
        // SAFETY: Caller supplies valid BF16 device buffers of `count` elements.
        check_cu("sigmoid_gate_bf16", unsafe {
            func(
                x as *const c_void,
                gate as *const c_void,
                out as *mut c_void,
                count,
                stream.raw(),
            )
        })
    }

    /// Fused GDN log-decay & optional beta sigmoid:
    /// `g[r, h] = -exp(clamp(A_log[h], -20, 20)) * softplus(a[r, h] + dt_bias[h])`,
    /// and optionally `beta[r, h] = sigmoid(b[r, h])`.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_decay_gate(
        &self,
        a: CuDevicePtr,
        a_log: CuDevicePtr,
        dt_bias: CuDevicePtr,
        b_opt: Option<CuDevicePtr>,
        g_out: CuDevicePtr,
        beta_out_opt: Option<CuDevicePtr>,
        rows: i64,
        num_v_heads: i32,
        a_log_dtype: i32,
        dt_bias_dtype: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let Some(func) = self.ew().gdn_decay_gate else {
            return Err(Error::Kernel(
                "loaded sidecar is missing strassen_gdn_decay_gate; rebuild sidecar".into(),
            ));
        };
        let b_ptr = b_opt.map_or(std::ptr::null(), |p| p as *const f32);
        let beta_ptr = beta_out_opt.map_or(std::ptr::null_mut(), |p| p as *mut f32);
        // SAFETY: Caller supplies valid device buffers matching `[rows, num_v_heads]` and dtype tags.
        check_cu("strassen_gdn_decay_gate", unsafe {
            func(
                a as *const f32,
                a_log as *const c_void,
                dt_bias as *const c_void,
                b_ptr,
                g_out as *mut f32,
                beta_ptr,
                rows,
                num_v_heads,
                a_log_dtype,
                dt_bias_dtype,
                stream.raw(),
            )
        })
    }

    /// Weighted MoE expert combine: `dst[t, c] (+)= sum_k expert_out[t, k, c] * weights[t, k]`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_weighted_sum_f32(
        &self,
        expert_out: CuDevicePtr,
        weights: CuDevicePtr,
        dst: CuDevicePtr,
        m: i32,
        top_k: i32,
        hidden: i32,
        accumulate: bool,
        stream: StreamHandle,
    ) -> Result<()> {
        let Some(func) = self.ew().moe_weighted_sum_f32 else {
            return Err(Error::Kernel(
                "loaded sidecar is missing strassen_moe_weighted_sum_f32; rebuild sidecar".into(),
            ));
        };
        // SAFETY: Caller supplies valid FP32 device buffers `[m, top_k, hidden]`, `[m, top_k]`, `[m, hidden]`.
        check_cu("strassen_moe_weighted_sum_f32", unsafe {
            func(
                expert_out as *const f32,
                weights as *const f32,
                dst as *mut f32,
                m,
                top_k,
                hidden,
                i32::from(accumulate),
                stream.raw(),
            )
        })
    }

    /// Qwen4Exp PLE multi-head table gather + dilated causal Conv1d + optional shifted history output.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_gather_conv_f32(
        &self,
        table: CuDevicePtr,
        hash_rows: CuDevicePtr,
        conv_w: CuDevicePtr,
        hist_in: Option<CuDevicePtr>,
        conved_out: CuDevicePtr,
        hist_out: Option<CuDevicePtr>,
        table_rows: i32,
        table_dtype: i32,
        conv_w_dtype: i32,
        m: i32,
        num_heads: i32,
        d_ple: i32,
        kernel_size: i32,
        dilation: i32,
        hist_w: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let Some(func) = self.ew().ple_gather_conv_f32 else {
            return Err(Error::Kernel(
                "loaded sidecar is missing strassen_ple_gather_conv_f32; rebuild sidecar".into(),
            ));
        };
        let hist_in_ptr = hist_in.map_or(std::ptr::null(), |p| p as *const f32);
        let hist_out_ptr = hist_out.map_or(std::ptr::null_mut(), |p| p as *mut f32);
        // SAFETY: Caller supplies valid device buffers matching table/conv dtypes, shapes, and non-aliasing hist_out.
        check_cu("strassen_ple_gather_conv_f32", unsafe {
            func(
                table as *const c_void,
                hash_rows as *const i32,
                conv_w as *const c_void,
                hist_in_ptr,
                conved_out as *mut f32,
                hist_out_ptr,
                table_rows,
                table_dtype,
                conv_w_dtype,
                m,
                num_heads,
                d_ple,
                kernel_size,
                dilation,
                hist_w,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ple_gate_value_f32(&self, key: CuDevicePtr, query: CuDevicePtr, value: CuDevicePtr, gated_out: CuDevicePtr, n_tokens: i32, hc: i32, d: i32, stream: StreamHandle) -> Result<()> {
        let func = self.ew().ple_gate_value_f32.ok_or_else(|| Error::Kernel("sidecar missing strassen_ple_gate_value_f32".into()))?;
        // SAFETY: Caller supplies valid F32 device buffers `[n_tokens, hc, d]` and `[n_tokens, d]`.
        check_cu("strassen_ple_gate_value_f32", unsafe { func(key as _, query as _, value as _, gated_out as _, n_tokens, hc, d, stream.raw()) })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dilated_causal_conv1d_silu_f32(&self, x: CuDevicePtr, conv_w: CuDevicePtr, conv_w_dtype: i32, hist_in: Option<CuDevicePtr>, out: CuDevicePtr, hist_out: Option<CuDevicePtr>, n_tokens: i32, channels: i32, kernel_size: i32, dilation: i32, stream: StreamHandle) -> Result<()> {
        let func = self.ew().dilated_causal_conv1d_silu_f32.ok_or_else(|| Error::Kernel("sidecar missing strassen_dilated_causal_conv1d_silu_f32".into()))?;
        // SAFETY: Caller supplies valid non-aliasing F32 x/out/hist buffers and typed conv_w `[channels, kernel_size]`.
        check_cu("strassen_dilated_causal_conv1d_silu_f32", unsafe { func(x as _, conv_w as _, conv_w_dtype, hist_in.map_or(std::ptr::null(), |p| p as _), out as _, hist_out.map_or(std::ptr::null_mut(), |p| p as _), n_tokens, channels, kernel_size, dilation, stream.raw()) })
    }

    /// Multi-SM 2-stage device-side greedy argmax over FP32 logits (`strassen_argmax_f32`):
    /// writes lowest-index winning token ID (`i32`) into `dst_token_id` using caller-owned scratch.
    #[allow(clippy::too_many_arguments)]
    pub fn argmax_f32(
        &self,
        logits: CuDevicePtr,
        vocab_size: i32,
        dst_token_id: CuDevicePtr,
        scratch_vals: Option<CuDevicePtr>,
        scratch_idxs: Option<CuDevicePtr>,
        max_blocks: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let Some(func) = self.ew().argmax_f32 else {
            return Err(Error::Kernel(
                "loaded sidecar is missing strassen_argmax_f32; rebuild sidecar".into(),
            ));
        };
        let sv_ptr = scratch_vals.map_or(std::ptr::null_mut(), |p| p as *mut f32);
        let si_ptr = scratch_idxs.map_or(std::ptr::null_mut(), |p| p as *mut i32);
        // SAFETY: Caller supplies valid FP32 logits `[vocab_size]`, 4-byte I32 `dst_token_id`,
        // and caller-owned scratch buffers (`[max_blocks]` when `vocab_size > 2048`).
        check_cu("strassen_argmax_f32", unsafe {
            func(
                logits as *const f32,
                vocab_size,
                dst_token_id as *mut i32,
                sv_ptr,
                si_ptr,
                max_blocks,
                stream.raw(),
            )
        })
    }

    // ========================================================================
    // Category B Opt-In Block-Sparse / INT8 Attention
    // ========================================================================

    /// Whether the loaded sidecar exports unified `strassen_attn_{workspace_bytes,fwd}`.
    #[inline]
    pub fn has_attn_fwd(&self) -> bool {
        self.sidecar.has_attn_fwd()
    }

    /// Whether the loaded sidecar exports Category B Sol block-sparse attention (`crates/strassen/csrc/attn/`).
    #[inline]
    pub fn has_sol_attn(&self) -> bool {
        self.sidecar.has_sol_attn()
    }

    /// Whether the loaded sidecar exports Category B dense INT8 attention (`csrc/custom/attention_int8_mma.cu`).
    #[inline]
    pub fn has_int8_attn(&self) -> bool {
        self.sidecar.has_int8_attn()
    }

    /// Whether the loaded sidecar exports `comfy-kitchen` SageAttention INT8 dense compact-GQA
    /// (`ck_attention_int8_workspace_bytes`, `ck_attention_int8_mma`).
    #[inline]
    pub fn has_ck_sage_int8_attn(&self) -> bool {
        self.sidecar.has_ck_sage_int8_attn()
    }

    /// Query deterministic workspace bytes for `comfy-kitchen` SageAttention INT8 dense attention
    /// with compact GQA KV heads (`heads % kv_heads == 0`). Returns `Ok(None)` if the symbol is
    /// absent or declines the shape with `cudaErrorNotSupported` (801).
    #[allow(clippy::too_many_arguments)]
    pub fn try_ck_sage_int8_workspace_bytes(
        &self,
        batch: i32,
        heads: i32,
        kv_heads: i32,
        seq_q: i32,
        seq_k: i32,
        head_dim: i32,
    ) -> Result<Option<usize>> {
        let Some(func) = self.sidecar.attn_sol().ck_sage_workspace_bytes else {
            return Ok(None);
        };
        let mut out_bytes: usize = 0;
        // SAFETY: Pure host size calculation writing to stack `out_bytes`.
        let rc = unsafe { func(batch, heads, kv_heads, seq_q, seq_k, head_dim, &mut out_bytes) };
        if rc == 0 {
            return Ok(Some(out_bytes));
        }
        let valid_shape = batch > 0
            && heads > 0
            && kv_heads > 0
            && heads % kv_heads == 0
            && seq_q > 0
            && seq_k > 0;
        if crate::cuda_errors::is_int8_attn_unsupported_rc(rc, head_dim, valid_shape) {
            return Ok(None);
        }
        check_cu("ck_attention_int8_workspace_bytes", rc)?;
        Ok(Some(out_bytes))
    }

    /// Attempt `comfy-kitchen` SageAttention INT8 dense attention with compact GQA KV heads
    /// (`heads % kv_heads == 0`) directly without repeating K/V. Returns `Ok(true)` on execution
    /// (recording `attn_int8_dense` telemetry) or `Ok(false)` when the symbol is absent or the
    /// shim declines the alignment/stride/shape with `cudaErrorNotSupported` (801).
    #[allow(clippy::too_many_arguments)]
    pub fn try_ck_sage_int8_bf16(
        &self,
        q: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        out: CuDevicePtr,
        workspace: CuDevicePtr,
        workspace_bytes: usize,
        batch: i32,
        heads: i32,
        kv_heads: i32,
        seq_q: i32,
        seq_k: i32,
        head_dim: i32,
        q_start_row: i32,
        q_seq_stride: i64,
        k_seq_stride: i64,
        v_seq_stride: i64,
        o_seq_stride: i64,
        scale: f32,
        stream: StreamHandle,
    ) -> Result<bool> {
        let Some(func) = self.sidecar.attn_sol().ck_sage_int8_bf16 else {
            return Ok(false);
        };
        // SAFETY: Caller supplies valid BF16 Q/K/V/O device pointers and caller-allocated workspace.
        let rc = unsafe {
            func(
                q as *const c_void,
                k as *const c_void,
                v as *const c_void,
                out as *mut c_void,
                workspace as *mut c_void,
                workspace_bytes,
                batch,
                heads,
                kv_heads,
                seq_q,
                seq_k,
                head_dim,
                q_start_row,
                q_seq_stride,
                k_seq_stride,
                v_seq_stride,
                o_seq_stride,
                scale,
                stream.raw(),
            )
        };
        if rc == 0 {
            crate::v1::telemetry::inc_attn_int8_dense();
            return Ok(true);
        }
        let valid_shape = q != 0
            && k != 0
            && v != 0
            && out != 0
            && workspace != 0
            && batch > 0
            && heads > 0
            && kv_heads > 0
            && heads % kv_heads == 0
            && seq_q > 0
            && seq_k > 0;
        if crate::cuda_errors::is_int8_attn_unsupported_rc(rc, head_dim, valid_shape) {
            return Ok(false);
        }
        check_cu("ck_attention_int8_mma", rc)?;
        Ok(true)
    }

    /// Compute deterministic scratch workspace bytes via unified `attention_workspace_bytes`.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_workspace_bytes(
        &self,
        batch: i32,
        heads: i32,
        seq_q: i32,
        seq_k: i32,
        head_dim: i32,
        mode: i32,
    ) -> Result<usize> {
        let Some(func) = self.sidecar.attn_sol().attn_workspace_bytes else {
            return Err(Error::Kernel(
                "loaded sidecar is missing attention_workspace_bytes; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            ));
        };
        let desc = crate::kernels::abi::StrassenAttnDesc {
            q: std::ptr::null(),
            k: std::ptr::null(),
            v: std::ptr::null(),
            out: std::ptr::null_mut(),
            lse_out: std::ptr::null_mut(),
            prev_k_mean: std::ptr::null(),
            next_k_mean: std::ptr::null_mut(),
            batch,
            heads,
            seq_q,
            seq_k,
            head_dim,
            mode,
            q_start_row: 0,
            sink_q_tokens: 0,
            sink_k_tokens: 0,
            q_seq_stride: 0,
            k_seq_stride: 0,
            v_seq_stride: 0,
            o_seq_stride: 0,
            scale: 0.0,
            tau: 0.0,
        };
        let mut out_bytes: usize = 0;
        // SAFETY: Pure host size calculation writing to stack `out_bytes`.
        let rc = unsafe { func(&desc, &mut out_bytes) };
        let valid_int8_dense = mode == crate::kernels::abi::StrassenAttnDesc::MODE_INT8_DENSE
            && batch > 0
            && heads > 0
            && seq_q > 0
            && seq_k > 0;
        if crate::cuda_errors::is_int8_attn_unsupported_rc(rc, head_dim, valid_int8_dense) {
            return Err(Error::Unsupported(format!(
                "attention_workspace_bytes declined shape (B={batch}, H={heads}, S_q={seq_q}, S_k={seq_k}, D={head_dim}, mode={mode}, rc={rc})"
            )));
        }
        check_cu("attention_workspace_bytes", rc)?;
        Ok(out_bytes)
    }

    /// Execute unified quantized dense or block-sparse attention via `attention_forward`
    /// (`Int8Mma`/`BlockSparseInt8Mma` on SM80+, `Int8Fp8Wgmma`/`BlockSparseInt8Fp8Wgmma` on SM90a,
    /// `Fp8Tcgen05`/`BlockSparseFp8Tcgen05` on SM100a/103a) with explicit native `q_start_row` prefix-skip.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_fwd(
        &self,
        q: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        out: CuDevicePtr,
        lse_out: Option<CuDevicePtr>,
        prev_k_mean: Option<CuDevicePtr>,
        next_k_mean: Option<CuDevicePtr>,
        workspace: CuDevicePtr,
        workspace_bytes: usize,
        batch: i32,
        heads: i32,
        seq_q: i32,
        seq_k: i32,
        head_dim: i32,
        mode: i32,
        q_start_row: i32,
        sink_q_tokens: i32,
        sink_k_tokens: i32,
        q_seq_stride: i64,
        k_seq_stride: i64,
        v_seq_stride: i64,
        o_seq_stride: i64,
        scale: f32,
        tau: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        let Some(func) = self.sidecar.attn_sol().attn_fwd else {
            return Err(Error::Kernel(
                "loaded sidecar is missing attention_forward; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            ));
        };
        let desc = crate::kernels::abi::StrassenAttnDesc {
            q: q as *const c_void,
            k: k as *const c_void,
            v: v as *const c_void,
            out: out as *mut c_void,
            lse_out: lse_out.map_or(std::ptr::null_mut(), |p| p as *mut f32),
            prev_k_mean: prev_k_mean.map_or(std::ptr::null(), |p| p as *const f32),
            next_k_mean: next_k_mean.map_or(std::ptr::null_mut(), |p| p as *mut f32),
            batch,
            heads,
            seq_q,
            seq_k,
            head_dim,
            mode,
            q_start_row,
            sink_q_tokens,
            sink_k_tokens,
            q_seq_stride,
            k_seq_stride,
            v_seq_stride,
            o_seq_stride,
            scale,
            tau,
        };
        // SAFETY: Caller supplies valid BF16 Q/K/V/O and workspace buffers matching sizes & strides.
        let rc = unsafe { func(&desc, workspace as *mut c_void, workspace_bytes, stream.raw()) };
        let valid_int8_dense = mode == crate::kernels::abi::StrassenAttnDesc::MODE_INT8_DENSE
            && q != 0
            && k != 0
            && v != 0
            && out != 0
            && workspace != 0
            && batch > 0
            && heads > 0
            && seq_q > 0
            && seq_k > 0;
        if crate::cuda_errors::is_int8_attn_unsupported_rc(rc, head_dim, valid_int8_dense) {
            return Err(Error::Unsupported(format!(
                "attention_forward declined shape (B={batch}, H={heads}, S_q={seq_q}, S_k={seq_k}, D={head_dim}, mode={mode}, rc={rc})"
            )));
        }
        check_cu("attention_forward", rc)?;
        match mode {
            crate::kernels::abi::StrassenAttnDesc::MODE_INT8_DENSE => {
                crate::v1::telemetry::inc_attn_int8_dense();
            }
            crate::kernels::abi::StrassenAttnDesc::MODE_SAGE2_FP8 => {
                crate::v1::telemetry::inc_attn_sage2_fp8();
            }
            crate::kernels::abi::StrassenAttnDesc::MODE_FP8_DENSE => {
                crate::v1::telemetry::inc_attn_fp8_dense();
            }
            crate::kernels::abi::StrassenAttnDesc::MODE_SOL_INT8 => {
                crate::v1::telemetry::inc_attn_sol_int8();
            }
            crate::kernels::abi::StrassenAttnDesc::MODE_SOL_WGMMA => {
                crate::v1::telemetry::inc_attn_sol_wgmma();
            }
            crate::kernels::abi::StrassenAttnDesc::MODE_SOL_FP8 => {
                crate::v1::telemetry::inc_attn_sol_fp8();
            }
            _ => {}
        }
        Ok(())
    }

    /// Compute deterministic scratch workspace bytes for `strassen_attn_{int8_dense,sol}_bf16`.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_sol_workspace_bytes(
        &self,
        batch: i32,
        heads: i32,
        seq_q: i32,
        seq_k: i32,
        head_dim: i32,
        sparse_mode: bool,
        return_lse: bool,
    ) -> Result<usize> {
        let Some(func) = self.sidecar.attn_sol().workspace_bytes else {
            return Err(Error::Kernel(
                "loaded sidecar is missing block_sparse_attention_workspace_bytes; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            ));
        };
        let mut out_bytes: usize = 0;
        // SAFETY: Pure host size calculation writing to stack `out_bytes`.
        let rc = unsafe {
            func(
                batch,
                heads,
                seq_q,
                seq_k,
                head_dim,
                i32::from(sparse_mode),
                1, // Reserved ABI slot. Class A always uses INT8 PV.
                i32::from(return_lse),
                &mut out_bytes,
            )
        };
        let valid_int8_dense = !sparse_mode && batch > 0 && heads > 0 && seq_q > 0 && seq_k > 0;
        if crate::cuda_errors::is_int8_attn_unsupported_rc(rc, head_dim, valid_int8_dense) {
            return Err(Error::Unsupported(format!(
                "block_sparse_attention_workspace_bytes declined shape (B={batch}, H={heads}, S_q={seq_q}, S_k={seq_k}, D={head_dim}, sparse={sparse_mode}, rc={rc})"
            )));
        }
        check_cu("block_sparse_attention_workspace_bytes", rc)?;
        Ok(out_bytes)
    }

    /// Execute Category B dense INT8 QK^T and INT8 PV attention.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_int8_dense_bf16(
        &self,
        q: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        out: CuDevicePtr,
        lse_out: Option<CuDevicePtr>,
        workspace: CuDevicePtr,
        workspace_bytes: usize,
        batch: i32,
        heads: i32,
        seq_q: i32,
        seq_k: i32,
        head_dim: i32,
        q_seq_stride: i64,
        k_seq_stride: i64,
        v_seq_stride: i64,
        o_seq_stride: i64,
        scale: f32,
        prev_k_mean: Option<CuDevicePtr>,
        next_k_mean: Option<CuDevicePtr>,
        stream: StreamHandle,
    ) -> Result<()> {
        let Some(func) = self.sidecar.attn_sol().int8_dense_bf16 else {
            return Err(Error::Kernel(
                "loaded sidecar is missing attention_int8_mma; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            ));
        };
        let lse_ptr = lse_out.map_or(std::ptr::null_mut(), |p| p as *mut f32);
        let prev_ptr = prev_k_mean.map_or(std::ptr::null(), |p| p as *const f32);
        let next_ptr = next_k_mean.map_or(std::ptr::null_mut(), |p| p as *mut f32);
        // SAFETY: Caller supplies valid BF16 Q/K/V/O and workspace buffers matching sizes & strides.
        let rc = unsafe {
            func(
                q as *const c_void,
                k as *const c_void,
                v as *const c_void,
                out as *mut c_void,
                lse_ptr,
                workspace as *mut c_void,
                workspace_bytes,
                batch,
                heads,
                seq_q,
                seq_k,
                head_dim,
                q_seq_stride,
                k_seq_stride,
                v_seq_stride,
                o_seq_stride,
                scale,
                1, // Reserved ABI slot. Class A always uses INT8 PV.
                prev_ptr,
                next_ptr,
                stream.raw(),
            )
        };
        let valid_shape = q != 0
            && k != 0
            && v != 0
            && out != 0
            && workspace != 0
            && batch > 0
            && heads > 0
            && seq_q > 0
            && seq_k > 0;
        if crate::cuda_errors::is_int8_attn_unsupported_rc(rc, head_dim, valid_shape) {
            return Err(Error::Unsupported(format!(
                "attention_int8_mma declined shape (B={batch}, H={heads}, S_q={seq_q}, S_k={seq_k}, D={head_dim}, rc={rc})"
            )));
        }
        check_cu("attention_int8_mma", rc)?;
        crate::v1::telemetry::inc_attn_int8_dense();
        Ok(())
    }

    /// Execute Category B Sol block-sparse (64x64 exact FP32 threshold + fused approx K_c/V_m) attention.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_sol_bf16(
        &self,
        q: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        out: CuDevicePtr,
        lse_out: Option<CuDevicePtr>,
        workspace: CuDevicePtr,
        workspace_bytes: usize,
        batch: i32,
        heads: i32,
        seq_q: i32,
        seq_k: i32,
        head_dim: i32,
        q_seq_stride: i64,
        k_seq_stride: i64,
        v_seq_stride: i64,
        o_seq_stride: i64,
        scale: f32,
        tau: f32,
        sink_q_tokens: i32,
        sink_k_tokens: i32,
        prev_k_mean: Option<CuDevicePtr>,
        next_k_mean: Option<CuDevicePtr>,
        stream: StreamHandle,
    ) -> Result<()> {
        let Some(func) = self.sidecar.attn_sol().sol_bf16 else {
            return Err(Error::Kernel(
                "loaded sidecar is missing block_sparse_attention_int8_mma; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            ));
        };
        let lse_ptr = lse_out.map_or(std::ptr::null_mut(), |p| p as *mut f32);
        let prev_ptr = prev_k_mean.map_or(std::ptr::null(), |p| p as *const f32);
        let next_ptr = next_k_mean.map_or(std::ptr::null_mut(), |p| p as *mut f32);
        // SAFETY: Caller supplies valid BF16 Q/K/V/O and workspace buffers matching sizes & strides.
        check_cu("block_sparse_attention_int8_mma", unsafe {
            func(
                q as *const c_void,
                k as *const c_void,
                v as *const c_void,
                out as *mut c_void,
                lse_ptr,
                workspace as *mut c_void,
                workspace_bytes,
                batch,
                heads,
                seq_q,
                seq_k,
                head_dim,
                q_seq_stride,
                k_seq_stride,
                v_seq_stride,
                o_seq_stride,
                scale,
                tau,
                sink_q_tokens,
                sink_k_tokens,
                1, // Reserved ABI slot. Class A always uses INT8 PV.
                prev_ptr,
                next_ptr,
                stream.raw(),
            )
        })?;
        crate::v1::telemetry::inc_attn_sol_int8();
        Ok(())
    }

    /// Returns `true` if the loaded per-SM sidecar exports `window_attention_3d`
    /// (`comfy-kitchen` `ops/na3d.cu` fused 3D windowed / local GQA attention).
    #[inline]
    pub fn has_window_attention_na3d(&self) -> bool {
        self.sidecar.attn_sol().window_attention_na3d.is_some()
    }

    /// Execute fused windowed / local grouped-query attention over stacked key planes
    /// (`comfy-kitchen` `ops/na3d.cu` via `window_attention_3d`).
    ///
    /// Layout:
    /// - `q`, `out`: contiguous `(batch, tq, h_size, w_size, num_heads, head_dim)`
    /// - `k`, `v`: contiguous `(batch, tk, h_size, w_size, kv_heads, head_dim)`
    /// - `dtype_code`: `1 = FP16`, `2 = BF16`
    /// - `clamp`: `true` = shifted-inward WanVSR window, `false` = half-open FlashVSR window
    #[allow(clippy::too_many_arguments)]
    pub fn window_attention_na3d(
        &self,
        q: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        out: CuDevicePtr,
        batch: i32,
        tq: i32,
        tk: i32,
        h_size: i32,
        w_size: i32,
        num_heads: i32,
        kv_heads: i32,
        head_dim: i32,
        kh: &[i32],
        kw: &[i32],
        temporal_window: i32,
        clamp: bool,
        scale: f32,
        dtype_code: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let Some(func) = self.sidecar.attn_sol().window_attention_na3d else {
            return Err(Error::Kernel(
                "loaded sidecar is missing window_attention_3d; rebuild with crates/strassen/scripts/build_sidecar.sh --comfy-kitchen-dir ..."
                    .into(),
            ));
        };
        if kh.is_empty() || kh.len() != kw.len() || kh.len() > 8 {
            return Err(Error::Config(format!(
                "window_attention_3d invalid window table lengths: kh={}, kw={} (expected 1..=8 and equal)",
                kh.len(),
                kw.len()
            )));
        }
        // SAFETY: Caller supplies valid contiguous FP16/BF16 Q/K/V/O device buffers matching
        // `(batch, tq/tk, h_size, w_size, num_heads/kv_heads, head_dim)`; `kh` and `kw` are
        // host slices copied synchronously into kernel-arg structs before launch returns.
        check_cu("window_attention_3d", unsafe {
            func(
                q as *const c_void,
                k as *const c_void,
                v as *const c_void,
                out as *mut c_void,
                batch,
                tq,
                tk,
                h_size,
                w_size,
                num_heads,
                kv_heads,
                head_dim,
                kh.as_ptr() as *const c_int,
                kw.as_ptr() as *const c_int,
                kh.len() as c_int,
                temporal_window,
                i32::from(clamp),
                scale,
                dtype_code,
                stream.raw(),
            )
        })
    }

    /// Returns `true` if the loaded sidecar exports `comfy-kitchen v0.2.44` `ops/adaln.cu`
    /// (`ck_adaln_layer_norm_bf16` and `ck_adaln_rms_norm_bf16`).
    #[inline]
    pub fn has_ck_adaln_bf16(&self) -> bool {
        let ew = self.ew();
        ew.ck_adaln_bf16.is_some() && ew.ck_rms_adaln_bf16.is_some()
    }

    /// Execute `comfy-kitchen v0.2.44` `ops/adaln.cu` fused BF16 LayerNorm AdaLN (#349):
    /// `out[r, c] = LayerNorm(x[r], eps)[c] * (1 + scale[r / scale_group, c]) + shift[r / shift_group, c]`.
    #[allow(clippy::too_many_arguments)]
    pub fn ck_adaln_bf16(
        &self,
        x: CuDevicePtr,
        scale: CuDevicePtr,
        shift: CuDevicePtr,
        out: CuDevicePtr,
        n_rows: i64,
        dim: i64,
        scale_group: i64,
        shift_group: i64,
        eps: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        let Some(func) = self.ew().ck_adaln_bf16 else {
            return Err(Error::Kernel(
                "loaded sidecar is missing ck_adaln_layer_norm_bf16; rebuild with --comfy-kitchen-dir"
                    .into(),
            ));
        };
        // SAFETY: Caller supplies valid contiguous BF16 device buffers matching `(n_rows, dim)` and groups.
        check_cu("ck_adaln_layer_norm_bf16", unsafe {
            func(
                x as *const c_void,
                scale as *const c_void,
                shift as *const c_void,
                out as *mut c_void,
                n_rows,
                dim,
                scale_group,
                shift_group,
                eps,
                stream.raw(),
            )
        })
    }

    /// Execute `comfy-kitchen v0.2.44` `ops/adaln.cu` fused BF16 RMSNorm AdaLN (#349):
    /// `out[r, c] = RMSNorm(x[r], eps)[c] * (1 + scale[r / scale_group, c]) + shift[r / shift_group, c]`.
    #[allow(clippy::too_many_arguments)]
    pub fn ck_rms_adaln_bf16(
        &self,
        x: CuDevicePtr,
        scale: CuDevicePtr,
        shift: CuDevicePtr,
        out: CuDevicePtr,
        n_rows: i64,
        dim: i64,
        scale_group: i64,
        shift_group: i64,
        eps: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        let Some(func) = self.ew().ck_rms_adaln_bf16 else {
            return Err(Error::Kernel(
                "loaded sidecar is missing ck_adaln_rms_norm_bf16; rebuild with --comfy-kitchen-dir"
                    .into(),
            ));
        };
        // SAFETY: Caller supplies valid contiguous BF16 device buffers matching `(n_rows, dim)` and groups.
        check_cu("ck_adaln_rms_norm_bf16", unsafe {
            func(
                x as *const c_void,
                scale as *const c_void,
                shift as *const c_void,
                out as *mut c_void,
                n_rows,
                dim,
                scale_group,
                shift_group,
                eps,
                stream.raw(),
            )
        })
    }

    /// Returns `true` if the loaded sidecar exports `comfy-kitchen v0.2.44` `ops/group_norm_pad3d.cu`.
    #[inline]
    pub fn has_ck_group_norm_pad3d(&self) -> bool {
        let q = self.sidecar.quant();
        q.ck_group_norm_pad3d_workspace_bytes.is_some()
            && q.ck_group_norm_stats3d.is_some()
            && q.ck_group_norm_pad3d.is_some()
    }

    /// Query deterministic workspace bytes for `comfy-kitchen v0.2.44` `ops/group_norm_pad3d.cu`.
    pub fn ck_group_norm_pad3d_workspace_bytes(
        &self,
        batch: i32,
        channels: i32,
        t_in: i32,
        h_in: i32,
        w_in: i32,
        groups: i32,
    ) -> Result<usize> {
        let Some(func) = self.sidecar.quant().ck_group_norm_pad3d_workspace_bytes else {
            return Err(Error::Kernel(
                "loaded sidecar is missing group_norm_silu_pad3d_workspace_bytes; rebuild with --comfy-kitchen-dir"
                    .into(),
            ));
        };
        let mut bytes: usize = 0;
        // SAFETY: Pure host-side workspace calculation writing into stack `bytes`.
        check_cu("group_norm_silu_pad3d_workspace_bytes", unsafe {
            func(batch, channels, t_in, h_in, w_in, groups, &mut bytes)
        })?;
        Ok(bytes)
    }

    /// Execute fused per-frame 3D GroupNorm + optional SiLU + causal 3D pad (`ops/group_norm_pad3d.cu`).
    #[allow(clippy::too_many_arguments)]
    pub fn ck_group_norm_pad3d(
        &self,
        x: CuDevicePtr,
        gamma: Option<CuDevicePtr>,
        beta: Option<CuDevicePtr>,
        out: CuDevicePtr,
        workspace: Option<CuDevicePtr>,
        workspace_bytes: usize,
        stats_in: Option<CuDevicePtr>,
        batch: i32,
        channels: i32,
        t_in: i32,
        h_in: i32,
        w_in: i32,
        groups: i32,
        eps: f32,
        pad_left: i32,
        pad_right: i32,
        pad_top: i32,
        pad_bottom: i32,
        pad_front: i32,
        silu: bool,
        zero_pad: bool,
        row_stride: i64,
        dtype_code: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let Some(func) = self.sidecar.quant().ck_group_norm_pad3d else {
            return Err(Error::Kernel(
                "loaded sidecar is missing group_norm_silu_pad3d; rebuild with --comfy-kitchen-dir"
                    .into(),
            ));
        };
        // SAFETY: Caller supplies valid FP16/BF16 device buffers matching shape/padding and workspace sizing.
        check_cu("group_norm_silu_pad3d", unsafe {
            func(
                x as *const c_void,
                gamma.map_or(std::ptr::null(), |p| p as *const c_void),
                beta.map_or(std::ptr::null(), |p| p as *const c_void),
                out as *mut c_void,
                workspace.map_or(std::ptr::null_mut(), |p| p as *mut c_void),
                workspace_bytes,
                stats_in.map_or(std::ptr::null(), |p| p as *const c_void),
                batch,
                channels,
                t_in,
                h_in,
                w_in,
                groups,
                eps,
                pad_left,
                pad_right,
                pad_top,
                pad_bottom,
                pad_front,
                i32::from(silu),
                i32::from(zero_pad),
                row_stride,
                dtype_code,
                stream.raw(),
            )
        })
    }
}

// ============================================================================
// Safe `varena` bridge isolating unsafe `use_on` / `commit_completed` / `into_fenced_region`
// ============================================================================

/// Safe helpers around `varena`'s unsafe stream-ordering and fill-commit transitions.
pub mod varena_bridge {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Condvar, Mutex};

    use super::{
        CU_EVENT_DISABLE_TIMING, CU_STREAM_NON_BLOCKING, CuContext, CuDevicePtr, CuEvent,
        CuStream, CudaBlockGraphRuntime, CudaDriver, PinnedHostBuf, RawUninitPinnedHostBuf,
        StreamHandle,
    };
    use crate::{Error, Result};

    const STAGING_SLOT_COUNT: usize = 2;
    const MAX_STAGING_PAIRS: usize = 2;
    const PAGEABLE_STAGING_BYTES: usize = 32 * 1024 * 1024;
    const FALLBACK_STAGING_BYTES: usize = 16 * 1024 * 1024;
    const ADAPTIVE_HALF_WINDOW_THRESHOLD: usize = 128 * 1024 * 1024;
    const ADAPTIVE_HALF_WINDOW_BYTES: usize = 16 * 1024 * 1024;
    const PARALLEL_PAGEABLE_COPY_MIN_BYTES: usize = 8 * 1024 * 1024;

    /// One page-locked host staging buffer paired with a per-buffer CUDA completion event for
    /// ping-pong double-buffered H2D DMA (`fill_from_windowed_reader` / `fill_from_pageable`).
    struct StagingSlot {
        buf: PinnedHostBuf,
        done_event: CuEvent,
        in_flight: bool,
    }

    // SAFETY: `PinnedHostBuf` is portable page-locked host memory (`Send`), and `done_event` is
    // owned exclusively by the checked-out `StagingPairGuard` (recorded under `VarenaUploadContext::lock`
    // and synchronized/destroyed with `VarenaUploadContext::context` pushed current).
    unsafe impl Send for StagingSlot {}

    struct StagingPoolState {
        free: Vec<Vec<StagingSlot>>,
        created_pairs: usize,
        alloc_failed: bool,
    }

    struct StagingPool {
        state: Mutex<StagingPoolState>,
        avail: Condvar,
    }

    /// RAII checkout guard for one ping-pong pair of [`StagingSlot`]s (`RS-4`).
    ///
    /// Synchronizes only its own in-flight `done_event`s (outside `VarenaUploadContext::lock`)
    /// on early return, cancellation, or unwind before returning the pair to the pool.
    struct StagingPairGuard<'a> {
        ctx: &'a VarenaUploadContext,
        slots: Vec<StagingSlot>,
        needs_stream_sync: bool,
    }

    impl Drop for StagingPairGuard<'_> {
        fn drop(&mut self) {
            if self.needs_stream_sync || self.slots.iter().any(|s| s.in_flight) {
                // SAFETY: Primary context is live for `self.ctx`'s lifetime; push/pop balances cleanly.
                let _ctx = unsafe { self.ctx.driver.ctx_push_current(self.ctx.context) };
                if self.needs_stream_sync {
                    // SAFETY: `self.ctx.copy_stream` is a live CUDA stream owned by `self.ctx` on the active context.
                    let _ = unsafe { self.ctx.driver.stream_synchronize(self.ctx.copy_stream) };
                    for slot in self.slots.iter_mut() {
                        slot.in_flight = false;
                    }
                } else {
                    let mut synced_stream = false;
                    for slot in self.slots.iter_mut() {
                        if slot.in_flight {
                            if !synced_stream
                                // SAFETY: `slot.done_event` is a valid CUDA event owned by `self.ctx` on the active context.
                                && unsafe { self.ctx.driver.event_synchronize(slot.done_event) }
                                    .is_err()
                            {
                                // SAFETY: `self.ctx.copy_stream` is a live CUDA stream owned by `self.ctx`.
                                let _ = unsafe {
                                    self.ctx.driver.stream_synchronize(self.ctx.copy_stream)
                                };
                                synced_stream = true;
                            }
                            slot.in_flight = false;
                        }
                    }
                }
            }
            let returned = std::mem::take(&mut self.slots);
            if !returned.is_empty() {
                let mut state = self
                    .ctx
                    .staging_pool
                    .state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                state.free.push(returned);
                self.ctx.staging_pool.avail.notify_one();
            }
        }
    }

    fn allocate_staging_pair(driver: &Arc<CudaDriver>, context: CuContext) -> Vec<StagingSlot> {
        // SAFETY: `context` is the live primary context retained by `VarenaUploadContext`.
        let Ok(_ctx) = (unsafe { driver.ctx_push_current(context) }) else {
            return Vec::new();
        };
        let mut pair = Vec::with_capacity(STAGING_SLOT_COUNT);
        for _ in 0..STAGING_SLOT_COUNT {
            let buf = PinnedHostBuf::alloc(Arc::clone(driver), PAGEABLE_STAGING_BYTES)
                .or_else(|_| PinnedHostBuf::alloc(Arc::clone(driver), FALLBACK_STAGING_BYTES));
            let Ok(buf) = buf else {
                break;
            };
            match driver.event_create(CU_EVENT_DISABLE_TIMING) {
                Ok(done_event) => pair.push(StagingSlot {
                    buf,
                    done_event,
                    in_flight: false,
                }),
                Err(_) => break,
            }
        }
        pair
    }

    /// Copy `src` into `dst` using parallel slices when the transfer is large enough to benefit
    /// from multi-channel host memory bandwidth into page-locked staging memory.
    fn copy_slice_parallel(src: &[u8], dst: &mut [u8]) {
        debug_assert_eq!(src.len(), dst.len());
        let len = src.len();
        if len < PARALLEL_PAGEABLE_COPY_MIN_BYTES {
            dst.copy_from_slice(src);
            return;
        }
        let workers = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(4);
        if workers <= 1 {
            dst.copy_from_slice(src);
            return;
        }
        let chunk = len.div_ceil(workers);
        std::thread::scope(|s| {
            let mut src_rem = src;
            let mut dst_rem = dst;
            let mut tasks: Vec<(&[u8], &mut [u8])> = Vec::with_capacity(workers);
            while !dst_rem.is_empty() {
                let take = dst_rem.len().min(chunk);
                let (sp, st) = src_rem.split_at(take);
                let (dp, dt) = dst_rem.split_at_mut(take);
                tasks.push((sp, dp));
                src_rem = st;
                dst_rem = dt;
            }
            let mut iter = tasks.into_iter();
            let first = iter.next();
            for (sp, dp) in iter {
                s.spawn(move || dp.copy_from_slice(sp));
            }
            if let Some((sp, dp)) = first {
                dp.copy_from_slice(sp);
            }
        });
    }

    /// Retained host/stream custody for an in-flight `varena::Fill::into_async` DMA transfer.
    struct RetainedAsyncFill {
        _pinned: Vec<Arc<PinnedHostBuf>>,
        _upload: Arc<VarenaUploadContext>,
    }

    // SAFETY: `RetainedAsyncFill::retire` runs only after `varena` has proven every producer
    // stream event complete; dropping `Arc<PinnedHostBuf>` and `Arc<VarenaUploadContext>`
    // requires no CUDA wait or GIL and immediately releases custody.
    unsafe impl varena::FillResource for RetainedAsyncFill {
        fn retire(&mut self) -> varena::Result<varena::FillRetirement> {
            self._pinned.clear();
            Ok(varena::FillRetirement::Complete)
        }
    }

    /// Thread-safe CUDA upload context owned by `varena::Source` implementations.
    ///
    /// Binds the device's primary CUDA context on whichever thread (`main` or `varena-ahead-*`)
    /// executes `Source::fill`, queues full-speed pinned PCIe DMA onto a dedicated non-blocking
    /// `copy_stream`, and supports both synchronous capture-safe commits (`commit_completed`) and
    /// zero-stall hardware-event-ordered asynchronous fills (`Fill::into_async` + `publish` /
    /// `publish_to`).
    pub struct VarenaUploadContext {
        driver: Arc<CudaDriver>,
        context: CuContext,
        copy_stream: CuStream,
        /// Narrow mutex serializing ONLY stream enqueue + event-record pairs on `copy_stream`
        /// (never held across disk I/O, `event_synchronize`, or `stream_synchronize`; `RS-4`).
        lock: Mutex<()>,
        staging_pool: StagingPool,
        explicit_staging: bool,
        async_enabled: AtomicBool,
        ahead_enabled: AtomicBool,
        streaming_hint: AtomicBool,
        h2d_bytes_moved: AtomicU64,
    }

    // SAFETY: All CUDA calls on `copy_stream` are serialized by `self.lock` after binding
    // `self.context` to the calling thread.
    unsafe impl Send for VarenaUploadContext {}
    // SAFETY: Same lock-serialized CUDA primary-context discipline as `Send`.
    unsafe impl Sync for VarenaUploadContext {}

    impl VarenaUploadContext {
        pub fn from_runtime(runtime: &CudaBlockGraphRuntime) -> Result<Self> {
            Self::from_runtime_with_priority(runtime, false)
        }

        /// Construct an upload context backed by a dedicated **low-priority** `CU_STREAM_NON_BLOCKING`
        /// CUDA transfer stream for background next-model H2D pre-uploads (`#4301`), with async
        /// non-blocking publishing enabled by default so Model A's GPU stream is never stalled.
        pub fn from_runtime_low_priority(runtime: &CudaBlockGraphRuntime) -> Result<Self> {
            let ctx = Self::from_runtime_with_priority(runtime, true)?;
            ctx.set_async_enabled(true);
            Ok(ctx)
        }

        fn from_runtime_with_priority(
            runtime: &CudaBlockGraphRuntime,
            low_priority: bool,
        ) -> Result<Self> {
            let driver = runtime.driver_arc();
            let context = runtime.context();
            let (copy_stream, initial_pair, explicit_staging) = {
                // SAFETY: `context` is the live primary context retained by `runtime`.
                let _ctx = unsafe { driver.ctx_push_current(context) }?;
                let copy_stream = if low_priority {
                    driver.stream_create_low_priority(CU_STREAM_NON_BLOCKING)?
                } else {
                    driver.stream_create(CU_STREAM_NON_BLOCKING)?
                };
                let explicit_staging = false;
                let pair = allocate_staging_pair(&driver, context);
                (copy_stream, pair, explicit_staging)
            };
            let (free, created_pairs, alloc_failed) = if initial_pair.is_empty() {
                (Vec::new(), 0, true)
            } else {
                (vec![initial_pair], 1, false)
            };
            Ok(Self {
                driver,
                context,
                copy_stream,
                lock: Mutex::new(()),
                staging_pool: StagingPool {
                    state: Mutex::new(StagingPoolState {
                        free,
                        created_pairs,
                        alloc_failed,
                    }),
                    avail: Condvar::new(),
                },
                explicit_staging,
                async_enabled: AtomicBool::new(false),
                ahead_enabled: AtomicBool::new(false),
                streaming_hint: AtomicBool::new(false),
                h2d_bytes_moved: AtomicU64::new(0),
            })
        }

        /// Toggle asynchronous `varena::Fill::into_async` publishing (disable during step 0 CUDA
        /// graph capture so `enter_capture` never waits on retirement polling, enable on steady-state
        /// replay steps for 100% hardware-overlapped PCIe DMA!).
        pub fn set_async_enabled(&self, enabled: bool) {
            self.async_enabled.store(enabled, Ordering::Release);
        }

        pub fn is_async_enabled(&self) -> bool {
            self.async_enabled.load(Ordering::Acquire)
        }

        /// Toggle background `varena-ahead` lookahead prefetching (`Source::ahead`).
        ///
        /// Keep `false` during step-0 CUDA graph capture (preventing background producer threads
        /// from racing with `varena::enter_capture` on large blocks) and under strict single-slot
        /// streaming (`<= 6.25 GiB` cap with `> 512 MiB` blocks).
        pub fn set_ahead_enabled(&self, enabled: bool) {
            self.ahead_enabled.store(enabled, Ordering::Release);
        }

        pub fn is_ahead_enabled(&self) -> bool {
            self.ahead_enabled.load(Ordering::Acquire)
        }

        /// Signal whether blocks attached to this upload context are streaming (`!= FullResident`),
        /// allowing `DirectChunkSource` to promote blocks into budgeted pinned host RAM on first
        /// streaming fill rather than waiting for a second refill.
        pub fn set_streaming_hint(&self, streaming: bool) {
            self.streaming_hint.store(streaming, Ordering::Release);
        }

        pub fn is_streaming_hint(&self) -> bool {
            self.streaming_hint.load(Ordering::Acquire)
        }

        /// Fallibly allocate a zero-initialized page-locked [`PinnedHostBuf`] bounded by
        /// `global_pinned_host_budget()` and the live host-RAM admission safety floor.
        ///
        /// Pushes this upload context's retained primary CUDA context so `cuMemHostAlloc` succeeds
        /// even when invoked from a `varena-ahead-*` background prefetch worker thread.
        pub fn try_alloc_pinned_host_budgeted(&self, bytes: usize) -> Option<PinnedHostBuf> {
            // SAFETY: `self.context` is a retained primary CUDA context valid for `self`'s lifetime.
            let _ctx = unsafe { self.driver.ctx_push_current(self.context) }.ok()?;
            PinnedHostBuf::try_alloc_zeroed_budgeted(
                Arc::clone(&self.driver),
                bytes,
                crate::raw_weights::global_pinned_host_budget(),
            )
            .ok()
            .flatten()
        }

        /// Fallibly allocate an uninitialized page-locked [`RawUninitPinnedHostBuf`] (`RS-9`)
        /// bounded by `global_pinned_host_budget()` and the atomic cross-process host ledger
        /// (`RS-10`), avoiding wasted `write_bytes(0)` before a full fill.
        pub(crate) fn try_alloc_pinned_host_uninit_budgeted(
            &self,
            bytes: usize,
        ) -> Option<RawUninitPinnedHostBuf> {
            // SAFETY: `self.context` is a retained primary CUDA context valid for `self`'s lifetime.
            let _ctx = unsafe { self.driver.ctx_push_current(self.context) }.ok()?;
            RawUninitPinnedHostBuf::try_alloc_budgeted(
                Arc::clone(&self.driver),
                bytes,
                crate::raw_weights::global_pinned_host_budget(),
            )
            .ok()
            .flatten()
        }

        fn has_staging_pairs(&self) -> bool {
            let state = self
                .staging_pool
                .state
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            state.created_pairs > 0 || !state.alloc_failed
        }

        /// Check out one ping-pong staging pair independently of `self.lock`, lazily allocating a
        /// second pair (up to [`MAX_STAGING_PAIRS`]) when demand and `varena-ahead` overlap (`RS-4`).
        fn checkout_staging_pair(&self) -> Option<StagingPairGuard<'_>> {
            let mut state = self
                .staging_pool
                .state
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(slots) = state.free.pop() {
                    return Some(StagingPairGuard {
                        ctx: self,
                        slots,
                        needs_stream_sync: false,
                    });
                }
                if state.created_pairs < MAX_STAGING_PAIRS && !state.alloc_failed {
                    state.created_pairs += 1;
                    drop(state);
                    let pair = allocate_staging_pair(&self.driver, self.context);
                    if !pair.is_empty() {
                        return Some(StagingPairGuard {
                            ctx: self,
                            slots: pair,
                            needs_stream_sync: false,
                        });
                    }
                    state = self
                        .staging_pool
                        .state
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    state.created_pairs = state.created_pairs.saturating_sub(1);
                    state.alloc_failed = true;
                    if state.created_pairs == 0 {
                        return None;
                    }
                    continue;
                }
                if state.created_pairs == 0 {
                    return None;
                }
                state = self
                    .staging_pool
                    .avail
                    .wait(state)
                    .unwrap_or_else(|e| e.into_inner());
            }
        }

        /// Total H2D bytes transferred through this upload context.
        pub fn h2d_bytes_moved(&self) -> u64 {
            self.h2d_bytes_moved.load(Ordering::Acquire)
        }

        /// Synchronize `copy_stream` (used before teardown).
        pub fn sync_copy_stream(&self) -> Result<()> {
            let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: Primary context is live and `self.copy_stream` is owned by `self`.
            unsafe {
                let _ctx = self.driver.ctx_push_current(self.context)?;
                self.driver.stream_synchronize(self.copy_stream)?;
            }
            Ok(())
        }

        /// Fill a `varena::Fill` from one contiguous page-locked `PinnedHostBuf`.
        ///
        /// When `async_enabled` is true, submits ONE non-blocking `cuMemcpyHtoDAsync` on
        /// `copy_stream` and publishes via `varena::Fill::into_async` (hardware event-ordered
        /// behind `copy_stream` with ZERO host `cuStreamSynchronize` stall!).
        pub fn fill_from_pinned(
            self: &Arc<Self>,
            fill: varena::Fill,
            buf: Arc<PinnedHostBuf>,
            consumer: Option<u64>,
        ) -> varena::Result<Option<varena::Pin>> {
            let copy_len = fill.len().min(buf.len());
            if copy_len == 0 {
                let pin = commit_completed(fill)?;
                return Ok(Some(pin));
            }

            if self.is_async_enabled() {
                let stream_u64 = self.copy_stream as usize as u64;
                let res = Box::new(RetainedAsyncFill {
                    _pinned: vec![Arc::clone(&buf)],
                    _upload: Arc::clone(self),
                });
                // SAFETY: `self.copy_stream` is live in the device's primary context; `RetainedAsyncFill`
                // retains both `buf` and `self` (which owns `copy_stream`) until `varena` proves DMA complete.
                let owners = unsafe { varena::FillOwners::new(vec![stream_u64], vec![res]) };
                // SAFETY: `fill` has no earlier producer; all writes use `self.copy_stream` before publish.
                let mut session = unsafe { fill.into_async(owners) };
                let dest = session.begin()?;
                run_with_abort(
                    || {
                        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
                        // SAFETY: `dest.ptr` maps `dest.bytes`, `buf` is pinned and retained in `owners`
                        // until `copy_stream` finishes; `_ctx` pops on exit.
                        unsafe {
                            let _ctx = self.driver.ctx_push_current(self.context).map_err(|e| {
                                varena::Error::Source {
                                    status: -1,
                                    detail: e.to_string(),
                                    bytes: copy_len as u64,
                                }
                            })?;
                            self.driver
                                .memcpy_htod_async(
                                    dest.ptr,
                                    buf.as_ptr().cast(),
                                    copy_len,
                                    self.copy_stream,
                                )
                                .map_err(|e| varena::Error::Source {
                                    status: -1,
                                    detail: e.to_string(),
                                    bytes: copy_len as u64,
                                })
                        }
                    },
                    |err| {
                        // SAFETY: Copy submission failed; no further writes will be enqueued and any
                        // partial write used only `self.copy_stream` declared in `owners`.
                        unsafe { session.abort(err).map(|_| ()) }
                    },
                )?;
                self.h2d_bytes_moved
                    .fetch_add(copy_len as u64, Ordering::Relaxed);
                return match consumer {
                    Some(c_stream) => {
                        // SAFETY: Every byte was enqueued on `self.copy_stream` and no further host write occurs.
                        let pin = unsafe { session.publish_to(c_stream) }?;
                        Ok(Some(pin))
                    }
                    None => {
                        // SAFETY: Same publication contract for background prefetch worker.
                        let _ticket = unsafe { session.publish() }?;
                        Ok(None)
                    }
                };
            }

            {
                // SAFETY: Primary context pushed/popped; `self.lock` held ONLY during enqueue,
                // released before `stream_synchronize` so concurrent async fills are never blocked.
                unsafe {
                    let _ctx = self.driver.ctx_push_current(self.context).map_err(|e| {
                        varena::Error::Source {
                            status: -1,
                            detail: e.to_string(),
                            bytes: copy_len as u64,
                        }
                    })?;
                    {
                        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
                        self.driver
                            .memcpy_htod_async(
                                fill.ptr(),
                                buf.as_ptr().cast(),
                                copy_len,
                                self.copy_stream,
                            )
                            .map_err(|e| varena::Error::Source {
                                status: -1,
                                detail: e.to_string(),
                                bytes: copy_len as u64,
                            })?;
                    }
                    self.driver.stream_synchronize(self.copy_stream).map_err(|e| {
                        varena::Error::Source {
                            status: -1,
                            detail: e.to_string(),
                            bytes: copy_len as u64,
                        }
                    })?;
                }
            }
            self.h2d_bytes_moved
                .fetch_add(copy_len as u64, Ordering::Relaxed);
            let pin = commit_completed(fill)?;
            Ok(Some(pin))
        }

        /// Fill a `varena::Fill` from a tiled pinned buffer plus optional 1D-norm overrides
        /// (used for zero-CPU-cost deterministic synthetic weights).
        pub fn fill_from_tiled_pinned(
            self: &Arc<Self>,
            fill: varena::Fill,
            tile: Arc<PinnedHostBuf>,
            overrides: &[(usize, Arc<PinnedHostBuf>)],
            consumer: Option<u64>,
        ) -> varena::Result<Option<varena::Pin>> {
            let total = fill.len();
            if total == 0 || tile.is_empty() {
                let pin = commit_completed(fill)?;
                return Ok(Some(pin));
            }

            if self.is_async_enabled() {
                let stream_u64 = self.copy_stream as usize as u64;
                let mut retained = Vec::with_capacity(1 + overrides.len());
                retained.push(Arc::clone(&tile));
                for (_, ov) in overrides {
                    retained.push(Arc::clone(ov));
                }
                let res = Box::new(RetainedAsyncFill {
                    _pinned: retained,
                    _upload: Arc::clone(self),
                });
                // SAFETY: `self.copy_stream` and every source pinned buffer are retained in `owners`
                // until `varena` confirms DMA completion.
                let owners = unsafe { varena::FillOwners::new(vec![stream_u64], vec![res]) };
                // SAFETY: `fill` has no earlier producer; all writes use `self.copy_stream` before publish.
                let mut session = unsafe { fill.into_async(owners) };
                let dest = session.begin()?;
                let moved = run_with_abort(
                    || {
                        let mut moved = 0u64;
                        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
                        // SAFETY: All pointers are in-bounds and retained until `copy_stream` completes;
                        // `_ctx` pops on exit.
                        unsafe {
                            let _ctx = self.driver.ctx_push_current(self.context).map_err(|e| {
                                varena::Error::Source {
                                    status: -1,
                                    detail: e.to_string(),
                                    bytes: total as u64,
                                }
                            })?;
                            let mut offset = 0usize;
                            while offset < total {
                                let n = (total - offset).min(tile.len());
                                self.driver
                                    .memcpy_htod_async(
                                        dest.ptr + offset as u64,
                                        tile.as_ptr().cast(),
                                        n,
                                        self.copy_stream,
                                    )
                                    .map_err(|e| varena::Error::Source {
                                        status: -1,
                                        detail: e.to_string(),
                                        bytes: n as u64,
                                    })?;
                                offset += n;
                                moved += n as u64;
                            }
                            for (off, ov) in overrides {
                                if *off + ov.len() <= total {
                                    self.driver
                                        .memcpy_htod_async(
                                            dest.ptr + *off as u64,
                                            ov.as_ptr().cast(),
                                            ov.len(),
                                            self.copy_stream,
                                        )
                                        .map_err(|e| varena::Error::Source {
                                            status: -1,
                                            detail: e.to_string(),
                                            bytes: ov.len() as u64,
                                        })?;
                                    moved += ov.len() as u64;
                                }
                            }
                        }
                        Ok(moved)
                    },
                    |err| {
                        // SAFETY: Copy submission failed; no further writes will be enqueued and any
                        // partial write used only `self.copy_stream` declared in `owners`.
                        unsafe { session.abort(err).map(|_| ()) }
                    },
                )?;
                self.h2d_bytes_moved.fetch_add(moved, Ordering::Relaxed);
                return match consumer {
                    Some(c_stream) => {
                        // SAFETY: Every byte was enqueued on `self.copy_stream` before publication.
                        let pin = unsafe { session.publish_to(c_stream) }?;
                        Ok(Some(pin))
                    }
                    None => {
                        // SAFETY: Same publication contract for background prefetch worker.
                        let _ticket = unsafe { session.publish() }?;
                        Ok(None)
                    }
                };
            }

            let mut moved = 0u64;
            {
                // SAFETY: Primary context pushed/popped; `self.lock` held ONLY during enqueue,
                // released before `stream_synchronize`.
                unsafe {
                    let _ctx = self.driver.ctx_push_current(self.context).map_err(|e| {
                        varena::Error::Source {
                            status: -1,
                            detail: e.to_string(),
                            bytes: total as u64,
                        }
                    })?;
                    {
                        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
                        let mut offset = 0usize;
                        while offset < total {
                            let n = (total - offset).min(tile.len());
                            self.driver
                                .memcpy_htod_async(
                                    fill.ptr() + offset as u64,
                                    tile.as_ptr().cast(),
                                    n,
                                    self.copy_stream,
                                )
                                .map_err(|e| varena::Error::Source {
                                    status: -1,
                                    detail: e.to_string(),
                                    bytes: n as u64,
                                })?;
                            offset += n;
                            moved += n as u64;
                        }
                        for (off, ov) in overrides {
                            if *off + ov.len() <= total {
                                self.driver
                                    .memcpy_htod_async(
                                        fill.ptr() + *off as u64,
                                        ov.as_ptr().cast(),
                                        ov.len(),
                                        self.copy_stream,
                                    )
                                    .map_err(|e| varena::Error::Source {
                                        status: -1,
                                        detail: e.to_string(),
                                        bytes: ov.len() as u64,
                                    })?;
                                moved += ov.len() as u64;
                            }
                        }
                    }
                    self.driver.stream_synchronize(self.copy_stream).map_err(|e| {
                        varena::Error::Source {
                            status: -1,
                            detail: e.to_string(),
                            bytes: total as u64,
                        }
                    })?;
                }
            }
            self.h2d_bytes_moved.fetch_add(moved, Ordering::Relaxed);
            let pin = commit_completed(fill)?;
            Ok(Some(pin))
        }

        /// Fill a `varena::Fill` from pageable host bytes using a checked-out double-buffered pinned
        /// staging pair (high-bandwidth fallback when host pinned RAM budget is exceeded on large models).
        pub fn fill_from_pageable(
            &self,
            fill: varena::Fill,
            data: &[u8],
        ) -> varena::Result<Option<varena::Pin>> {
            self.fill_from_pageable_cancellable(fill, data, None)
        }

        /// Same as [`Self::fill_from_pageable`], polling `cancel` between staging windows so
        /// speculative read-ahead aborts promptly with `varena::Error::Busy` (`RS-4`).
        pub fn fill_from_pageable_cancellable(
            &self,
            fill: varena::Fill,
            data: &[u8],
            cancel: Option<&AtomicBool>,
        ) -> varena::Result<Option<varena::Pin>> {
            let copy_len = fill.len().min(data.len());
            if copy_len == 0 {
                let pin = commit_completed(fill)?;
                return Ok(Some(pin));
            }
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                return Err(varena::Error::Busy);
            }
            if self.has_staging_pairs() {
                return self.fill_from_windowed_reader_cancellable(
                    fill,
                    copy_len,
                    cancel,
                    |offset, dst| {
                        copy_slice_parallel(&data[offset..offset + dst.len()], dst);
                        Ok(())
                    },
                );
            }
            // SAFETY: Primary context pushed/popped; `self.lock` held ONLY during enqueue;
            // `stream_synchronize` finishes before `data` is released.
            unsafe {
                let _ctx = self
                    .driver
                    .ctx_push_current(self.context)
                    .map_err(|e| varena::Error::Source {
                        status: -1,
                        detail: e.to_string(),
                        bytes: copy_len as u64,
                    })?;
                {
                    let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
                    self.driver
                        .memcpy_htod_async(
                            fill.ptr(),
                            data.as_ptr().cast(),
                            copy_len,
                            self.copy_stream,
                        )
                        .map_err(|e| varena::Error::Source {
                            status: -1,
                            detail: e.to_string(),
                            bytes: copy_len as u64,
                        })?;
                }
                self.driver
                    .stream_synchronize(self.copy_stream)
                    .map_err(|e| varena::Error::Source {
                        status: -1,
                        detail: e.to_string(),
                        bytes: copy_len as u64,
                    })?;
            }
            self.h2d_bytes_moved
                .fetch_add(copy_len as u64, Ordering::Relaxed);
            let pin = commit_completed(fill)?;
            Ok(Some(pin))
        }

        /// Fill a `varena::Fill` by streaming contiguous windows directly from a producer callback
        /// (e.g. `DirectChunkPlan::fill_window` reading TensorFS chunk files via parallel `pread`)
        /// through a checked-out ping-pong pair of page-locked staging buffers with per-buffer
        /// `CUevent`s (`RS-4`).
        pub fn fill_from_windowed_reader<F>(
            &self,
            fill: varena::Fill,
            region_len: usize,
            fill_window: F,
        ) -> varena::Result<Option<varena::Pin>>
        where
            F: FnMut(usize, &mut [u8]) -> std::result::Result<(), String>,
        {
            self.fill_from_windowed_reader_cancellable(fill, region_len, None, fill_window)
        }

        /// Same as [`Self::fill_from_windowed_reader`], narrowing `self.lock` strictly to async H2D
        /// submission + `cuEventRecord` (never held across disk `pread` or waits) and polling
        /// `cancel` between windows so `Source::stop` aborts speculative read-ahead immediately
        /// with `varena::Error::Busy` (`RS-4`).
        pub fn fill_from_windowed_reader_cancellable<F>(
            &self,
            fill: varena::Fill,
            region_len: usize,
            cancel: Option<&AtomicBool>,
            mut fill_window: F,
        ) -> varena::Result<Option<varena::Pin>>
        where
            F: FnMut(usize, &mut [u8]) -> std::result::Result<(), String>,
        {
            let copy_len = fill.len().min(region_len);
            if copy_len == 0 {
                let pin = commit_completed(fill)?;
                return Ok(Some(pin));
            }
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                return Err(varena::Error::Busy);
            }
            // SAFETY: Primary context pushed for CUDA calls on this thread; `StagingPairGuard::drop`
            // also pushes the context when draining any in-flight events on early exit/unwind.
            unsafe {
                let _ctx = self
                    .driver
                    .ctx_push_current(self.context)
                    .map_err(|e| varena::Error::Source {
                        status: -1,
                        detail: e.to_string(),
                        bytes: copy_len as u64,
                    })?;
                if let Some(mut pair) = self.checkout_staging_pair() {
                    let num_slots = pair.slots.len();
                    let adaptive_cap = if !self.explicit_staging
                        && num_slots >= 2
                        && copy_len < ADAPTIVE_HALF_WINDOW_THRESHOLD
                        && copy_len > ADAPTIVE_HALF_WINDOW_BYTES
                    {
                        ADAPTIVE_HALF_WINDOW_BYTES
                    } else {
                        usize::MAX
                    };
                    let mut slot_idx = 0usize;
                    let mut offset = 0usize;
                    while offset < copy_len {
                        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                            return Err(varena::Error::Busy);
                        }
                        let slot = &mut pair.slots[slot_idx];
                        let chunk_cap = slot.buf.len().min(adaptive_cap);
                        let n = (copy_len - offset).min(chunk_cap);
                        if slot.in_flight {
                            // Wait ONLY on this staging slot's completion event, OUTSIDE `self.lock`.
                            self.driver
                                .event_synchronize(slot.done_event)
                                .map_err(|e| varena::Error::Source {
                                    status: -1,
                                    detail: e.to_string(),
                                    bytes: n as u64,
                                })?;
                            slot.in_flight = false;
                        }
                        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                            return Err(varena::Error::Busy);
                        }
                        // Disk `pread` / copy runs completely OUTSIDE `self.lock` so concurrent
                        // demand fills never stall behind speculative read-ahead I/O.
                        fill_window(offset, &mut slot.buf.as_mut_slice()[..n]).map_err(
                            |detail| varena::Error::Source {
                                status: -1,
                                detail,
                                bytes: n as u64,
                            },
                        )?;
                        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                            return Err(varena::Error::Busy);
                        }
                        // Hold `self.lock` ONLY while submitting the async H2D copy + recording its
                        // completion event on `copy_stream`.
                        {
                            let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
                            self.driver
                                .memcpy_htod_async(
                                    fill.ptr() + offset as u64,
                                    slot.buf.as_ptr().cast(),
                                    n,
                                    self.copy_stream,
                                )
                                .map_err(|e| varena::Error::Source {
                                    status: -1,
                                    detail: e.to_string(),
                                    bytes: n as u64,
                                })?;
                            slot.in_flight = true;
                            if let Err(e) = self
                                .driver
                                .event_record(slot.done_event, self.copy_stream)
                            {
                                pair.needs_stream_sync = true;
                                return Err(varena::Error::Source {
                                    status: -1,
                                    detail: e.to_string(),
                                    bytes: n as u64,
                                });
                            }
                        }
                        offset += n;
                        slot_idx = (slot_idx + 1) % num_slots;
                    }
                    // Wait ONLY on this pair's recorded completion events (outside `self.lock`),
                    // proving every window of THIS fill has landed in VRAM before `commit_completed`.
                    for slot in pair.slots.iter_mut() {
                        if slot.in_flight {
                            self.driver
                                .event_synchronize(slot.done_event)
                                .map_err(|e| varena::Error::Source {
                                    status: -1,
                                    detail: e.to_string(),
                                    bytes: copy_len as u64,
                                })?;
                            slot.in_flight = false;
                        }
                    }
                } else {
                    const FALLBACK_WINDOW_BYTES: usize = 4 * 1024 * 1024;
                    let mut bounce = vec![0u8; copy_len.min(FALLBACK_WINDOW_BYTES)];
                    let mut offset = 0usize;
                    while offset < copy_len {
                        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                            return Err(varena::Error::Busy);
                        }
                        let n = (copy_len - offset).min(bounce.len());
                        fill_window(offset, &mut bounce[..n]).map_err(|detail| {
                            varena::Error::Source {
                                status: -1,
                                detail,
                                bytes: n as u64,
                            }
                        })?;
                        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                            return Err(varena::Error::Busy);
                        }
                        {
                            let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
                            self.driver
                                .memcpy_htod_async(
                                    fill.ptr() + offset as u64,
                                    bounce.as_ptr().cast(),
                                    n,
                                    self.copy_stream,
                                )
                                .map_err(|e| varena::Error::Source {
                                    status: -1,
                                    detail: e.to_string(),
                                    bytes: n as u64,
                                })?;
                        }
                        self.driver
                            .stream_synchronize(self.copy_stream)
                            .map_err(|e| varena::Error::Source {
                                status: -1,
                                detail: e.to_string(),
                                bytes: n as u64,
                            })?;
                        offset += n;
                    }
                }
            }
            self.h2d_bytes_moved
                .fetch_add(copy_len as u64, Ordering::Relaxed);
            let pin = commit_completed(fill)?;
            Ok(Some(pin))
        }

        /// Synchronously upload `data` into a mapped `varena::Fill` at `byte_offset`.
        pub fn upload_slice(
            &self,
            fill: &varena::Fill,
            byte_offset: usize,
            data: &[u8],
        ) -> std::result::Result<(), varena::Error> {
            if data.is_empty() {
                return Ok(());
            }
            let end = byte_offset.saturating_add(data.len());
            if end > fill.len() {
                return Err(varena::Error::Invalid(
                    "VarenaUploadContext::upload_slice exceeds varena Fill length",
                ));
            }
            let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            let dst: CuDevicePtr = fill.ptr() + byte_offset as u64;
            // SAFETY: Primary context pushed/popped on this thread; `fill` maps `[ptr..ptr+len)`;
            // `stream_synchronize` finishes before `data` is dropped.
            unsafe {
                let _ctx = self
                    .driver
                    .ctx_push_current(self.context)
                    .map_err(|e| varena::Error::Source {
                        status: -1,
                        detail: e.to_string(),
                        bytes: data.len() as u64,
                    })?;
                self.driver
                    .memcpy_htod_async(dst, data.as_ptr().cast(), data.len(), self.copy_stream)
                    .map_err(|e| varena::Error::Source {
                        status: -1,
                        detail: e.to_string(),
                        bytes: data.len() as u64,
                    })?;
                self.driver
                    .stream_synchronize(self.copy_stream)
                    .map_err(|e| varena::Error::Source {
                        status: -1,
                        detail: e.to_string(),
                        bytes: data.len() as u64,
                    })?;
            }
            self.h2d_bytes_moved
                .fetch_add(data.len() as u64, Ordering::Relaxed);
            Ok(())
        }

        /// Synchronously zero-fill an entire mapped `varena::Fill`.
        pub fn zero_fill(&self, fill: &varena::Fill) -> std::result::Result<(), varena::Error> {
            if fill.is_empty() {
                return Ok(());
            }
            let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: Primary context pushed/popped on this thread; `fill` owns `[ptr..ptr+len)`.
            unsafe {
                let _ctx = self
                    .driver
                    .ctx_push_current(self.context)
                    .map_err(|e| varena::Error::Source {
                        status: -1,
                        detail: e.to_string(),
                        bytes: fill.len() as u64,
                    })?;
                self.driver
                    .memset_d8_async(fill.ptr(), 0, fill.len(), self.copy_stream)
                    .map_err(|e| varena::Error::Source {
                        status: -1,
                        detail: e.to_string(),
                        bytes: fill.len() as u64,
                    })?;
                self.driver
                    .stream_synchronize(self.copy_stream)
                    .map_err(|e| varena::Error::Source {
                        status: -1,
                        detail: e.to_string(),
                        bytes: fill.len() as u64,
                    })?;
            }
            Ok(())
        }
    }

    impl Drop for VarenaUploadContext {
        fn drop(&mut self) {
            if !self.copy_stream.is_null() {
                // SAFETY: Primary context is still retained by `CudaBlockGraphRuntime`; push/pop
                // restores the calling thread's prior context cleanly.
                let _ctx = unsafe { self.driver.ctx_push_current(self.context) };
                // SAFETY: `self.copy_stream` is a live stream owned exclusively by `self`.
                // Synchronize BEFORE destroying any staging events or freeing `PinnedHostBuf`s.
                let _ = unsafe { self.driver.stream_synchronize(self.copy_stream) };
                let state = self
                    .staging_pool
                    .state
                    .get_mut()
                    .unwrap_or_else(|e| e.into_inner());
                for mut pair in state.free.drain(..) {
                    for mut slot in pair.drain(..) {
                        slot.in_flight = false;
                        if !slot.done_event.is_null() {
                            // SAFETY: `copy_stream` is quiescent and `done_event` is owned by `slot`.
                            let _ = unsafe { self.driver.event_destroy(slot.done_event) };
                            slot.done_event = std::ptr::null_mut();
                        }
                    }
                }
                // SAFETY: `self.copy_stream` is quiescent and destroyed once here.
                let _ = unsafe { self.driver.stream_destroy(self.copy_stream) };
                self.copy_stream = std::ptr::null_mut();
            }
        }
    }

    /// Execute `submit` for an active async `FillSession`, guaranteeing `abort` runs on any
    /// submission failure so an unsealed `FillSession` is never dropped while `writing == true`.
    pub(super) fn run_with_abort<T, E: Clone>(
        submit: impl FnOnce() -> std::result::Result<T, E>,
        abort: impl FnOnce(E) -> std::result::Result<(), E>,
    ) -> std::result::Result<T, E> {
        match submit() {
            Ok(val) => Ok(val),
            Err(err) => {
                abort(err.clone())?;
                Err(err)
            }
        }
    }

    /// Map `varena::Error` into `strassen::Error` with translated CUDA error codes and human-readable VRAM sizes.
    pub fn map_varena_err(err: varena::Error) -> Error {
        match err {
            varena::Error::OutOfMemory { requested_bytes } => Error::OutOfMemory(format!(
                "varena VMM could not allocate {} ({requested_bytes} B) of GPU VRAM",
                crate::cuda_errors::format_bytes_human(requested_bytes as u64)
            )),
            varena::Error::Exhausted {
                requested_bytes,
                available_bytes,
            } => Error::OutOfMemory(format!(
                "varena VMM budget exhausted: requested {} ({requested_bytes} B), only {} ({available_bytes} B) available",
                crate::cuda_errors::format_bytes_human(requested_bytes as u64),
                crate::cuda_errors::format_bytes_human(available_bytes as u64)
            )),
            varena::Error::ForeignMemoryPressure {
                requested_bytes,
                available_driver_bytes,
                cap_remaining_bytes,
                foreign_used_bytes,
            } => Error::ForeignMemoryPressure {
                requested_bytes,
                available_driver_bytes,
                cap_remaining_bytes,
                foreign_used_bytes,
            },
            varena::Error::NcclPinned { va, bytes } => Error::Schedule(format!(
                "refusing to unmap NCCL-registered range 0x{va:x} ({bytes} B) until deregistered"
            )),
            varena::Error::InsufficientPhysicalVram {
                required_bytes,
                available_bytes,
            } => Error::OutOfMemory(format!(
                "insufficient physical GPU VRAM: minimum atomic requirement {} ({required_bytes} B) exceeds {} ({available_bytes} B) available",
                crate::cuda_errors::format_bytes_human(required_bytes as u64),
                crate::cuda_errors::format_bytes_human(available_bytes as u64)
            )),
            varena::Error::DeviceFault { operation, code } => Error::DeviceFault(format!(
                "varena VMM GPU device fault: {}",
                crate::cuda_errors::format_cu_error(operation, code)
            )),
            varena::Error::Poisoned(reason) => Error::DeviceFault(format!(
                "cuda_context_poisoned: varena GPU memory manager poisoned: {reason}"
            )),
            varena::Error::Cuda { operation, code } => {
                let msg = format!(
                    "varena VMM CUDA driver failure: {}",
                    crate::cuda_errors::format_cu_error(operation, code)
                );
                if code == 2 {
                    Error::OutOfMemory(msg)
                } else if varena::Error::is_sticky_cu_result(code) {
                    Error::DeviceFault(msg)
                } else {
                    Error::Kernel(msg)
                }
            }
            other => Error::Kernel(format!("varena VMM error: {other}")),
        }
    }

    /// Ensure `region` is physically resident on `consumer_stream`, invoking its `Source` on
    /// demand and triggering `varena`'s background prefetch of the next block automatically.
    pub fn use_region_on(
        region: &Arc<varena::Region>,
        consumer_stream: StreamHandle,
    ) -> Result<varena::Pin> {
        // SAFETY: `consumer_stream` is a live CUDA stream on this device's primary context.
        unsafe { region.use_on(consumer_stream.as_u64()) }.map_err(map_varena_err)
    }

    /// Opportunistically prefetch `region` asynchronously ahead of demand on `consumer_stream`
    /// outside CUDA Graph capture (`varena::Region::use_ahead`), returning `Ok(Some(pin))` if
    /// admitted and stream-ordered or `Ok(None)` if already resident, capture is active, or VRAM
    /// headroom declined prefetch (`cr-373`).
    pub fn prefetch_region_on(
        region: &Arc<varena::Region>,
        consumer_stream: StreamHandle,
    ) -> Result<Option<varena::Pin>> {
        if region.holds_contents() {
            return Ok(None);
        }
        // SAFETY: `consumer_stream` is a live CUDA stream on this device's primary context and no
        // dependent kernels referencing `region` are submitted before the returned pin is held.
        match unsafe { region.use_ahead(consumer_stream.as_u64()) } {
            Ok(pin) => Ok(pin),
            Err(varena::Error::Poisoned(reason)) => {
                Err(map_varena_err(varena::Error::Poisoned(reason)))
            }
            Err(_) => Ok(None),
        }
    }

    /// Release `pin` with a stream fence on `consumer_stream` so `varena` only waits on that
    /// stream if it later reclaims this region (zero context-join stall).
    ///
    /// If recording the CUDA fence fails, `varena` quarantines the region and poisons the device.
    pub fn release_pin_fenced(pin: varena::Pin, consumer_stream: StreamHandle) {
        let streams = [consumer_stream.as_u64()];
        // SAFETY: All GPU kernels referencing `pin` were submitted to `consumer_stream`.
        if let Err(err) = unsafe { pin.try_into_fenced_region(&streams) } {
            tracing::error!(
                error = %err,
                stream = consumer_stream.as_u64(),
                "varena release_pin_fenced failed to record consumer CUDA event; region quarantined"
            );
        }
    }

    /// Commit a `varena::Fill` whose synchronous copies have already completed on the GPU.
    pub fn commit_completed(fill: varena::Fill) -> std::result::Result<varena::Pin, varena::Error> {
        // SAFETY: Every byte of `fill` was initialized and synchronized before calling this.
        unsafe { fill.commit_completed() }
    }
}

fn check_cu(op: &'static str, code: CuResult) -> Result<()> {
    crate::cuda_errors::check_cu(op, code)
}

fn check_cublas(op: &'static str, code: c_int) -> Result<()> {
    crate::cuda_errors::check_cublas(op, code)
}

/// Validated kernel parameter value passed to [`CudaCustomModule::launch`].
///
/// Device pointers are unpacked exclusively from validated [`crate::v1::tensor::Tensor`] handles
/// owned by the target [`crate::v1::engine::Engine`]; raw integer pointer arithmetic is never
/// accepted from `.wasm` guests.
#[derive(Debug, Clone, Copy)]
pub enum CustomCudaArg {
    DevicePtr(CuDevicePtr),
    I32(i32),
    U32(u32),
    I64(i64),
    U64(u64),
    F32(f32),
    F64(f64),
}

/// Safe RAII wrapper around a custom-kernel `CUmodule` loaded via `cuModuleLoadDataEx` and
/// unloaded via `cuModuleUnload` on drop (`#4591`).
pub struct CudaCustomModule {
    driver: Arc<CudaDriver>,
    context: ContextHandle,
    stream: StreamHandle,
    module: CuModule,
    functions: Mutex<HashMap<String, CuFunction>>,
}

// SAFETY: `CUmodule` and resolved `CUfunction` handles belong to `self.context`, which is pushed
// onto the calling thread before every driver API call; the function cache is guarded by `Mutex`.
unsafe impl Send for CudaCustomModule {}
// SAFETY: Read-only module invocation after construction with `Mutex`-guarded function lookup and
// per-call context push is thread-safe.
unsafe impl Sync for CudaCustomModule {}

impl std::fmt::Debug for CudaCustomModule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let cached = self
            .functions
            .lock()
            .map(|guard| guard.len())
            .unwrap_or(0);
        f.debug_struct("CudaCustomModule")
            .field("loaded", &(!self.module.is_null()))
            .field("cached_functions", &cached)
            .finish()
    }
}

impl CudaCustomModule {
    /// Load a validated `.fatbin`, `.cubin`, or NUL-terminated `.ptx` buffer onto `context` via
    /// `cuModuleLoadDataEx`.
    pub fn load_data(
        driver: Arc<CudaDriver>,
        context: ContextHandle,
        stream: StreamHandle,
        image: &[u8],
    ) -> Result<Self> {
        let module = {
            let _ctx = driver.push_context(context)?;
            // SAFETY: `context` is pushed current on this thread and `image` has been validated by
            // `strassen::v1::custom_kernel::detect_and_validate_kernel_module` (with NUL
            // termination guaranteed for PTX).
            unsafe { driver.module_load_data_ex(image) }?
        };
        if module.is_null() {
            return Err(Error::Kernel(
                "cuModuleLoadDataEx succeeded but returned a null CUmodule handle".into(),
            ));
        }
        Ok(Self {
            driver,
            context,
            stream,
            module,
            functions: Mutex::new(HashMap::new()),
        })
    }

    fn resolve_function(&self, fn_name: &str) -> Result<CuFunction> {
        {
            let cache = self.functions.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(&func) = cache.get(fn_name) {
                return Ok(func);
            }
        }
        let c_name = CString::new(fn_name)
            .map_err(|_| Error::Config("custom kernel function name contains NUL byte".into()))?;
        // SAFETY: `self.module` is live, owned by `self`, and `self.context` is current on the
        // calling thread (pushed by `launch`).
        let func = unsafe { self.driver.module_get_function(self.module, &c_name) }?;
        if func.is_null() {
            return Err(Error::Kernel(format!(
                "cuModuleGetFunction returned null handle for {fn_name:?}"
            )));
        }
        let mut cache = self.functions.lock().unwrap_or_else(|e| e.into_inner());
        cache.insert(fn_name.to_owned(), func);
        Ok(func)
    }

    /// Launch kernel `fn_name` on `stream` using validated `CustomCudaArg` values.
    pub fn launch(
        &self,
        fn_name: &str,
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem_bytes: u32,
        stream: StreamHandle,
        args: &[CustomCudaArg],
    ) -> Result<()> {
        let _ctx = self.driver.push_context(self.context)?;
        let func = self.resolve_function(fn_name)?;
        let mut storage: Vec<CustomCudaArg> = args.to_vec();
        let mut ptrs: Vec<*mut c_void> = storage
            .iter_mut()
            .map(|arg| match arg {
                CustomCudaArg::DevicePtr(v) => (v as *mut CuDevicePtr).cast::<c_void>(),
                CustomCudaArg::I32(v) => (v as *mut i32).cast::<c_void>(),
                CustomCudaArg::U32(v) => (v as *mut u32).cast::<c_void>(),
                CustomCudaArg::I64(v) => (v as *mut i64).cast::<c_void>(),
                CustomCudaArg::U64(v) => (v as *mut u64).cast::<c_void>(),
                CustomCudaArg::F32(v) => (v as *mut f32).cast::<c_void>(),
                CustomCudaArg::F64(v) => (v as *mut f64).cast::<c_void>(),
            })
            .collect();
        // SAFETY: `func` belongs to live `self.module`, `self.context` is current, `ptrs` points
        // into live `storage` elements for the entire duration of `cuLaunchKernel`, and `stream`
        // is a valid stream handle owned by the same `Engine`.
        unsafe {
            self.driver.launch_kernel(
                func,
                grid,
                block,
                shared_mem_bytes,
                stream.raw(),
                ptrs.as_mut_ptr(),
            )
        }
    }
}

impl Drop for CudaCustomModule {
    fn drop(&mut self) {
        if !self.module.is_null() {
            if let Ok(_ctx) = self.driver.push_context(self.context) {
                // Synchronize the active stream and context before unloading so zero kernels from
                // `self.module` remain in flight (`CudaDriver::module_unload` safety contract).
                let _ = self.driver.synchronize_stream(self.stream);
                // SAFETY: `self.context` is pushed current on this thread above.
                let _ = unsafe { self.driver.ctx_synchronize() };
                // SAFETY: `self.module` was loaded by `cuModuleLoadDataEx`, is owned exclusively
                // by `self`, and all kernels on `self.stream`/`self.context` have been quiesced.
                let _ = unsafe { self.driver.module_unload(self.module) };
            }
            self.module = std::ptr::null_mut();
        }
    }
}

// ============================================================================
// Safe Conv2d / GroupNorm / GEGLU / Upsample / VAE sidecar wrapper
// ============================================================================

/// Safe Rust wrapper around the `strassen_elementwise` + `strassen_conv_vae` + optional `strassen_cudnn`
/// symbols loaded from `libstrassen_kernels_sm{arch}.so`.
///
/// Owns [`KernelSidecarBundle`] directly and borrows resolved function tables through `&self`
/// so no function pointer can ever outlive the loaded `Library`.
pub struct StrassenConvVaeOps {
    sidecar: Arc<KernelSidecarBundle>,
    cudnn_conv2d_ready: bool,
    cudnn_sdpa_ready: bool,
}

impl Drop for StrassenConvVaeOps {
    fn drop(&mut self) {
        clear_cudnn_sidecar_ptrs_if_last(&self.sidecar);
    }
}

impl StrassenConvVaeOps {
    /// Wrap an already-loaded [`KernelSidecarBundle`] without invoking `dlopen` again (`cr-403`).
    /// Verifies both `elementwise` and `conv_vae` symbol tables exist and eagerly probes runtime
    /// `libcudnn.so.9` Conv2d and SDPA availability (outside CUDA Graph capture).
    pub fn from_bundle(sidecar: Arc<KernelSidecarBundle>) -> Result<Self> {
        let _ = sidecar.require_elementwise()?;
        let _ = sidecar.require_conv_vae()?;
        register_loaded_cudnn_sidecar(&sidecar);
        let cudnn_conv2d_ready = sidecar
            .cudnn()
            .and_then(|c| c.conv2d_available)
            .is_some_and(|avail| {
                // SAFETY: `cudnn_conv2d_available` probes `libcudnn.so.9` readiness.
                unsafe { avail() != 0 }
            });
        let cudnn_sdpa_ready = sidecar.cudnn().is_some_and(|c| {
            // SAFETY: `cudnn_sdpa_available` probes `libcudnn.so.9` Graph API readiness.
            unsafe { (c.sdpa_available)() != 0 }
        });
        Ok(Self {
            sidecar,
            cudnn_conv2d_ready,
            cudnn_sdpa_ready,
        })
    }

    /// Load `libstrassen_kernels_sm{arch}.so` and verify both `strassen_elementwise` and
    /// `strassen_conv_vae` symbol tables exist. Eagerly probes runtime `libcudnn.so.9` Conv2d and
    /// SDPA availability (outside CUDA Graph capture).
    pub fn load(path: &Path) -> Result<Self> {
        Self::from_bundle(Arc::new(KernelSidecarBundle::load(path)?))
    }

    /// Load a Conv2d/VAE sidecar library and verify its embedded `built_sm` matches `arch`.
    pub fn load_for_arch(path: &Path, arch: crate::kernels::SmArch) -> Result<Self> {
        Self::from_bundle(Arc::new(KernelSidecarBundle::load_for_arch(
            path,
            Some(arch),
        )?))
    }

    /// Auto-discover and load the OS-appropriate Conv2d/VAE sidecar for `arch`.
    pub fn discover_and_load(arch: crate::kernels::SmArch) -> Result<Self> {
        Self::from_bundle(Arc::new(KernelSidecarBundle::discover_and_load(arch)?))
    }

    #[inline]
    fn ew(&self) -> &StrassenElementwiseBundle {
        self.sidecar
            .require_elementwise()
            .expect("StrassenConvVaeOps::load validated elementwise bundle")
    }

    #[inline]
    fn cv(&self) -> &StrassenConvVaeBundle {
        self.sidecar
            .require_conv_vae()
            .expect("StrassenConvVaeOps::load validated conv_vae bundle")
    }

    /// Whether runtime-loaded cuDNN 9 Tensor Core BF16 Conv2d is available on this host.
    pub fn cudnn_conv2d_ready(&self) -> bool {
        self.cudnn_conv2d_ready
    }

    /// Whether runtime-loaded cuDNN 9 Flash SDPA is available on this host.
    pub fn cudnn_sdpa_ready(&self) -> bool {
        self.cudnn_sdpa_ready
    }

    /// Pre-build and cache a cuDNN 9 Flash SDPA execution plan outside CUDA Graph capture.
    pub fn prepare_cudnn_sdpa(
        &self,
        batch: usize,
        heads: usize,
        seq_q: usize,
        seq_k: usize,
        head_dim: usize,
    ) -> bool {
        if !self.cudnn_sdpa_ready {
            return false;
        }
        let Some(cudnn) = self.sidecar.cudnn() else {
            return false;
        };
        let stride = (heads * head_dim) as i64;
        if cudnn.sdpa_workspace_bytes.is_some() && cudnn.set_external_workspace.is_some() {
            return prepare_cudnn_sdpa_with_varena(
                &self.sidecar,
                batch as c_int,
                heads as c_int,
                seq_q as c_int,
                seq_k as c_int,
                head_dim as c_int,
                stride,
                stride,
                stride,
                stride,
                false,
                0,
            )
            .unwrap_or(false);
        }
        // SAFETY: Pre-finalizes cuDNN 9 SDPA execution plan for contiguous `[B, S, H, D]`.
        unsafe {
            (cudnn.sdpa_prepare)(
                batch as c_int,
                heads as c_int,
                seq_q as c_int,
                seq_k as c_int,
                head_dim as c_int,
                stride,
                stride,
                stride,
                stride,
            ) == 0
        }
    }

    /// Pre-build and cache a cuDNN 9 NHWC Graph Conv2d execution plan (+ NHWC scratch) OUTSIDE
    /// CUDA Graph capture so captured NCHW `conv2d_bf16` stages execute on NHWC Tensor Cores.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_cudnn_conv2d(
        &self,
        batch: usize,
        c_in: usize,
        h_in: usize,
        w_in: usize,
        c_out: usize,
        k_h: usize,
        k_w: usize,
        stride: usize,
        pad: usize,
    ) -> bool {
        if !self.cudnn_conv2d_ready {
            return false;
        }
        let Some(cudnn) = self.sidecar.cudnn() else {
            return false;
        };
        if cudnn.conv2d_workspace_bytes.is_some() && cudnn.set_external_workspace.is_some() {
            return prepare_cudnn_conv2d_with_varena(
                &self.sidecar,
                batch as c_int,
                c_in as c_int,
                h_in as c_int,
                w_in as c_int,
                c_out as c_int,
                k_h as c_int,
                k_w as c_int,
                stride as c_int,
                stride as c_int,
                pad as c_int,
                pad as c_int,
                1,
                1,
                false,
                0,
            )
            .ok()
            .flatten()
            .is_some();
        }
        let Some(prepare) = cudnn.conv2d_prepare else {
            return false;
        };
        // SAFETY: Pre-finalizes cuDNN 9 NHWC Graph Conv2d plan and pre-sizes device scratch outside capture.
        unsafe {
            prepare(
                batch as c_int,
                c_in as c_int,
                h_in as c_int,
                w_in as c_int,
                c_out as c_int,
                k_h as c_int,
                k_w as c_int,
                stride as c_int,
                stride as c_int,
                pad as c_int,
                pad as c_int,
                1,
                1,
            ) == 0
        }
    }

    /// GroupNorm (`[B, C, HW]`, NCHW) with optional fused SiLU activation.
    #[allow(clippy::too_many_arguments)]
    pub fn group_norm_bf16(
        &self,
        x: CuDevicePtr,
        weight: Option<CuDevicePtr>,
        bias: Option<CuDevicePtr>,
        out: CuDevicePtr,
        batch: usize,
        channels: usize,
        hw: usize,
        groups: usize,
        eps: f32,
        apply_silu: bool,
        stream: StreamHandle,
    ) -> Result<()> {
        let w_ptr = weight.map_or(std::ptr::null(), |p| p as *const c_void);
        let b_ptr = bias.map_or(std::ptr::null(), |p| p as *const c_void);
        // SAFETY: Caller provides valid BF16 device buffers sized for `(batch, channels, hw)`.
        check_cu("group_norm_bf16", unsafe {
            (self.cv().group_norm_bf16)(
                x as *const c_void,
                w_ptr,
                b_ptr,
                out as *mut c_void,
                batch as c_int,
                channels as c_int,
                hw as i64,
                groups as c_int,
                eps,
                c_int::from(apply_silu),
                stream.raw(),
            )
        })
    }

    /// FP16 GroupNorm (`[B, C, HW]`, NCHW) with exact FP32 stats and optional fused SiLU activation.
    #[allow(clippy::too_many_arguments)]
    pub fn group_norm_f16(
        &self,
        x: CuDevicePtr,
        weight: Option<CuDevicePtr>,
        bias: Option<CuDevicePtr>,
        out: CuDevicePtr,
        batch: usize,
        channels: usize,
        hw: usize,
        groups: usize,
        eps: f32,
        apply_silu: bool,
        stream: StreamHandle,
    ) -> Result<()> {
        let f = self
            .cv()
            .group_norm_f16
            .ok_or_else(|| Self::missing_sym("group_norm_f16"))?;
        let w_ptr = weight.map_or(std::ptr::null(), |p| p as *const c_void);
        let b_ptr = bias.map_or(std::ptr::null(), |p| p as *const c_void);
        // SAFETY: Caller provides valid FP16 device buffers sized for `(batch, channels, hw)`.
        check_cu("group_norm_f16", unsafe {
            f(
                x as *const c_void,
                w_ptr,
                b_ptr,
                out as *mut c_void,
                batch as c_int,
                channels as c_int,
                hw as i64,
                groups as c_int,
                eps,
                c_int::from(apply_silu),
                stream.raw(),
            )
        })
    }

    /// FP16 2D convolution on NCHW tensors: uses cuDNN 9 Tensor Core FP16 Conv2d whenever available,
    /// falling back seamlessly to strip-tiled `im2col_f16` + `cuBLASLt::linear_fp16` (FP32 accum).
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_f16(
        &self,
        cublas: &CublasLt,
        x: CuDevicePtr,
        weight: CuDevicePtr,
        bias: Option<CuDevicePtr>,
        out: CuDevicePtr,
        batch: usize,
        c_in: usize,
        h_in: usize,
        w_in: usize,
        c_out: usize,
        k_h: usize,
        k_w: usize,
        pad: usize,
        stride: usize,
        im2col_buf: &impl DeviceMemView,
        conv_out_buf: &impl DeviceMemView,
        cublas_ws: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        let h_out = (h_in + 2 * pad - k_h) / stride + 1;
        let w_out = (w_in + 2 * pad - k_w) / stride + 1;

        if self.cudnn_conv2d_ready
            && (bias.is_none() || self.cv().add_nchw_bias_f16.is_some())
            && let Some(cudnn) = self.sidecar.cudnn()
            && let Some(cudnn_conv2d) = cudnn.conv2d_f16
        {
            // SAFETY: Caller supplies valid NCHW FP16 device buffers for `x`, `weight`, `out`,
            // and a valid workspace buffer (`cublas_ws`).
            let mut rc = unsafe {
                cudnn_conv2d(
                    x as *const c_void,
                    weight as *const c_void,
                    out as *mut c_void,
                    batch as c_int,
                    c_in as c_int,
                    h_in as c_int,
                    w_in as c_int,
                    c_out as c_int,
                    k_h as c_int,
                    k_w as c_int,
                    stride as c_int,
                    stride as c_int,
                    pad as c_int,
                    pad as c_int,
                    1,
                    1,
                    cublas_ws.ptr() as *mut c_void,
                    cublas_ws.bytes(),
                    stream.raw(),
                )
            };
            if rc == CUDA_ERROR_MEMORY_ALLOCATION
                && let Ok(Some((_ws_needed, nhwc_scratch_needed))) =
                    prepare_cudnn_conv2d_f16_with_varena(
                        &self.sidecar,
                        batch as c_int,
                        c_in as c_int,
                        h_in as c_int,
                        w_in as c_int,
                        c_out as c_int,
                        k_h as c_int,
                        k_w as c_int,
                        stride as c_int,
                        stride as c_int,
                        pad as c_int,
                        pad as c_int,
                        1,
                        1,
                        false,
                        stream.raw() as u64,
                    )
            {
                if nhwc_scratch_needed > MAX_PERSISTENT_CUDNN_CONV_SCRATCH_BYTES
                    && let Some(func_ex) = cudnn.conv2d_f16_ex
                {
                    if let Ok(transient) = TransientCudnnScratch::alloc(
                        cudnn_stream_device(stream.raw() as u64),
                        nhwc_scratch_needed,
                        stream.raw() as u64,
                    ) {
                        // SAFETY: `transient` is a live `varena::working` buffer valid on `stream`.
                        rc = unsafe {
                            func_ex(
                                x as *const c_void,
                                weight as *const c_void,
                                out as *mut c_void,
                                batch as c_int,
                                c_in as c_int,
                                h_in as c_int,
                                w_in as c_int,
                                c_out as c_int,
                                k_h as c_int,
                                k_w as c_int,
                                stride as c_int,
                                stride as c_int,
                                pad as c_int,
                                pad as c_int,
                                1,
                                1,
                                transient.ptr as *mut c_void,
                                transient.bytes,
                                cublas_ws.ptr() as *mut c_void,
                                cublas_ws.bytes(),
                                stream.raw(),
                            )
                        };
                    }
                } else {
                    // SAFETY: Persistent `varena`-backed workspace & NHWC scratch were just bound.
                    rc = unsafe {
                        cudnn_conv2d(
                            x as *const c_void,
                            weight as *const c_void,
                            out as *mut c_void,
                            batch as c_int,
                            c_in as c_int,
                            h_in as c_int,
                            w_in as c_int,
                            c_out as c_int,
                            k_h as c_int,
                            k_w as c_int,
                            stride as c_int,
                            stride as c_int,
                            pad as c_int,
                            pad as c_int,
                            1,
                            1,
                            cublas_ws.ptr() as *mut c_void,
                            cublas_ws.bytes(),
                            stream.raw(),
                        )
                    };
                }
            }
            if rc == 0 {
                if let Some(b) = bias {
                    self.add_nchw_bias_f16(out, b, batch, c_out, h_out * w_out, stream)?;
                }
                return Ok(());
            }
        }

        self.conv2d_f16_im2col(
            cublas,
            x,
            weight,
            bias,
            out,
            batch,
            c_in,
            h_in,
            w_in,
            c_out,
            k_h,
            k_w,
            pad,
            pad,
            stride,
            stride,
            im2col_buf,
            conv_out_buf,
            cublas_ws,
            stream,
        )
    }

    /// Strip-tiled FP16 `im2col + cuBLASLt` NCHW Conv2d fallback supporting asymmetric
    /// `(pad_h, pad_w)` and `(stride_h, stride_w)` (`dilation == (1, 1)`).
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_f16_im2col(
        &self,
        cublas: &CublasLt,
        x: CuDevicePtr,
        weight: CuDevicePtr,
        bias: Option<CuDevicePtr>,
        out: CuDevicePtr,
        batch: usize,
        c_in: usize,
        h_in: usize,
        w_in: usize,
        c_out: usize,
        k_h: usize,
        k_w: usize,
        pad_h: usize,
        pad_w: usize,
        stride_h: usize,
        stride_w: usize,
        im2col_buf: &impl DeviceMemView,
        conv_out_buf: &impl DeviceMemView,
        cublas_ws: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        let h_out = (h_in + 2 * pad_h - k_h) / stride_h + 1;
        let w_out = (w_in + 2 * pad_w - k_w) / stride_w + 1;
        let im2col_fn = self
            .cv()
            .im2col_nchw_strip_f16
            .ok_or_else(|| Self::missing_sym("im2col_f16"))?;
        let scatter_fn = self
            .cv()
            .bias_nhwc_to_nchw_strip_f16
            .ok_or_else(|| Self::missing_sym("nhwc_to_nchw_add_bias_f16"))?;

        let plan = plan_conv2d_im2col_fallback(
            batch,
            c_in,
            c_out,
            k_h,
            k_w,
            h_out,
            w_out,
            im2col_buf.bytes(),
            conv_out_buf.bytes(),
        )?;
        let driver = cublas_ws.driver();
        let needs_weight_pad = plan.k_pad != plan.k_dim || plan.n_pad != c_out;
        let w_in_ptr = if needs_weight_pad {
            let w_pad_ptr = im2col_buf.ptr();
            driver.memset_d8_on_stream(w_pad_ptr, 0, plan.w_pad_bytes, stream)?;
            driver.memcpy_2d_dtod_on_stream(
                w_pad_ptr,
                plan.k_pad * 2,
                0,
                weight,
                plan.k_dim * 2,
                0,
                plan.k_dim * 2,
                c_out,
                stream,
            )?;
            w_pad_ptr
        } else {
            weight
        };

        let raw_col_ptr = im2col_buf.ptr() + plan.raw_col_offset as u64;
        let pad_col_ptr = im2col_buf.ptr() + plan.pad_col_offset as u64;
        let matmul_out_ptr = conv_out_buf.ptr();
        let packed_out_ptr = conv_out_buf.ptr() + plan.packed_out_offset as u64;

        let b_ptr = bias.map_or(std::ptr::null(), |p| p as *const c_void);
        let mut h_start = 0usize;
        while h_start < h_out {
            let strip_h = (h_out - h_start).min(plan.strip_cap);
            let m_rows = batch * strip_h * w_out;

            // SAFETY: Strip bounds verified against `im2col_buf.bytes()` in `plan_conv2d_im2col_fallback`.
            check_cu("im2col_f16", unsafe {
                im2col_fn(
                    x as *const c_void,
                    raw_col_ptr as *mut c_void,
                    batch as c_int,
                    c_in as c_int,
                    h_in as c_int,
                    w_in as c_int,
                    k_h as c_int,
                    k_w as c_int,
                    pad_h as c_int,
                    pad_w as c_int,
                    stride_h as c_int,
                    stride_w as c_int,
                    h_start as c_int,
                    strip_h as c_int,
                    stream.raw(),
                )
            })?;

            let col_in_ptr = if plan.k_pad != plan.k_dim {
                driver.memset_d8_on_stream(pad_col_ptr, 0, m_rows * plan.k_pad * 2, stream)?;
                driver.memcpy_2d_dtod_on_stream(
                    pad_col_ptr,
                    plan.k_pad * 2,
                    0,
                    raw_col_ptr,
                    plan.k_dim * 2,
                    0,
                    plan.k_dim * 2,
                    m_rows,
                    stream,
                )?;
                pad_col_ptr
            } else {
                raw_col_ptr
            };

            cublas.linear_fp16(
                col_in_ptr,
                w_in_ptr,
                matmul_out_ptr,
                m_rows,
                plan.n_pad,
                plan.k_pad,
                cublas_ws,
                stream,
            )?;

            let bias_src_ptr = if plan.n_pad != c_out {
                driver.memcpy_2d_dtod_on_stream(
                    packed_out_ptr,
                    c_out * 2,
                    0,
                    matmul_out_ptr,
                    plan.n_pad * 2,
                    0,
                    c_out * 2,
                    m_rows,
                    stream,
                )?;
                packed_out_ptr
            } else {
                matmul_out_ptr
            };

            // SAFETY: Strip bounds verified against `conv_out_buf.bytes()` and `out` above.
            check_cu("nhwc_to_nchw_add_bias_f16", unsafe {
                scatter_fn(
                    bias_src_ptr as *const c_void,
                    b_ptr,
                    out as *mut c_void,
                    batch as c_int,
                    c_out as c_int,
                    h_out as c_int,
                    w_out as c_int,
                    h_start as c_int,
                    strip_h as c_int,
                    stream.raw(),
                )
            })?;

            h_start += strip_h;
        }
        Ok(())
    }

    /// BF16 2D convolution on NCHW tensors: uses cuDNN 9 Tensor Core Conv2d whenever available,
    /// falling back seamlessly to strip-tiled `im2col` + `cuBLASLt`.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_bf16(
        &self,
        cublas: &CublasLt,
        x: CuDevicePtr,
        weight: CuDevicePtr,
        bias: Option<CuDevicePtr>,
        out: CuDevicePtr,
        batch: usize,
        c_in: usize,
        h_in: usize,
        w_in: usize,
        c_out: usize,
        k_h: usize,
        k_w: usize,
        pad: usize,
        stride: usize,
        im2col_buf: &impl DeviceMemView,
        conv_out_buf: &impl DeviceMemView,
        cublas_ws: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        let h_out = (h_in + 2 * pad - k_h) / stride + 1;
        let w_out = (w_in + 2 * pad - k_w) / stride + 1;

        if self.cudnn_conv2d_ready
            && (bias.is_none() || self.cv().add_nchw_bias_bf16.is_some())
            && let Some(cudnn) = self.sidecar.cudnn()
            && let Some(cudnn_conv2d) = cudnn.conv2d_bf16
        {
            // SAFETY: Caller supplies valid NCHW BF16 device buffers for `x`, `weight`, `out`,
            // and a valid workspace buffer (`cublas_ws`).
            let mut rc = unsafe {
                cudnn_conv2d(
                    x as *const c_void,
                    weight as *const c_void,
                    out as *mut c_void,
                    batch as c_int,
                    c_in as c_int,
                    h_in as c_int,
                    w_in as c_int,
                    c_out as c_int,
                    k_h as c_int,
                    k_w as c_int,
                    stride as c_int,
                    stride as c_int,
                    pad as c_int,
                    pad as c_int,
                    1,
                    1,
                    cublas_ws.ptr() as *mut c_void,
                    cublas_ws.bytes(),
                    stream.raw(),
                )
            };
            if rc == CUDA_ERROR_MEMORY_ALLOCATION
                && let Ok(Some((_ws_needed, nhwc_scratch_needed))) =
                    prepare_cudnn_conv2d_with_varena(
                        &self.sidecar,
                        batch as c_int,
                        c_in as c_int,
                        h_in as c_int,
                        w_in as c_int,
                        c_out as c_int,
                        k_h as c_int,
                        k_w as c_int,
                        stride as c_int,
                        stride as c_int,
                        pad as c_int,
                        pad as c_int,
                        1,
                        1,
                        false,
                        stream.raw() as u64,
                    )
            {
                if nhwc_scratch_needed > MAX_PERSISTENT_CUDNN_CONV_SCRATCH_BYTES
                    && let Some(func_ex) = cudnn.conv2d_bf16_ex
                {
                    if let Ok(transient) = TransientCudnnScratch::alloc(
                        cudnn_stream_device(stream.raw() as u64),
                        nhwc_scratch_needed,
                        stream.raw() as u64,
                    ) {
                        // SAFETY: `transient` is a live `varena::working` buffer valid on `stream`.
                        rc = unsafe {
                            func_ex(
                                x as *const c_void,
                                weight as *const c_void,
                                out as *mut c_void,
                                batch as c_int,
                                c_in as c_int,
                                h_in as c_int,
                                w_in as c_int,
                                c_out as c_int,
                                k_h as c_int,
                                k_w as c_int,
                                stride as c_int,
                                stride as c_int,
                                pad as c_int,
                                pad as c_int,
                                1,
                                1,
                                transient.ptr as *mut c_void,
                                transient.bytes,
                                cublas_ws.ptr() as *mut c_void,
                                cublas_ws.bytes(),
                                stream.raw(),
                            )
                        };
                    }
                } else {
                    // SAFETY: Persistent `varena`-backed workspace & NHWC scratch were just bound.
                    rc = unsafe {
                        cudnn_conv2d(
                            x as *const c_void,
                            weight as *const c_void,
                            out as *mut c_void,
                            batch as c_int,
                            c_in as c_int,
                            h_in as c_int,
                            w_in as c_int,
                            c_out as c_int,
                            k_h as c_int,
                            k_w as c_int,
                            stride as c_int,
                            stride as c_int,
                            pad as c_int,
                            pad as c_int,
                            1,
                            1,
                            cublas_ws.ptr() as *mut c_void,
                            cublas_ws.bytes(),
                            stream.raw(),
                        )
                    };
                }
            }
            if rc == 0 {
                if let Some(b) = bias {
                    self.add_nchw_bias_bf16(out, b, batch, c_out, h_out * w_out, stream)?;
                }
                return Ok(());
            }
        }

        self.conv2d_bf16_im2col(
            cublas,
            x,
            weight,
            bias,
            out,
            batch,
            c_in,
            h_in,
            w_in,
            c_out,
            k_h,
            k_w,
            pad,
            pad,
            stride,
            stride,
            im2col_buf,
            conv_out_buf,
            cublas_ws,
            stream,
        )
    }

    /// Strip-tiled BF16 `im2col + cuBLASLt` NCHW Conv2d fallback supporting asymmetric
    /// `(pad_h, pad_w)` and `(stride_h, stride_w)` (`dilation == (1, 1)`).
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_bf16_im2col(
        &self,
        cublas: &CublasLt,
        x: CuDevicePtr,
        weight: CuDevicePtr,
        bias: Option<CuDevicePtr>,
        out: CuDevicePtr,
        batch: usize,
        c_in: usize,
        h_in: usize,
        w_in: usize,
        c_out: usize,
        k_h: usize,
        k_w: usize,
        pad_h: usize,
        pad_w: usize,
        stride_h: usize,
        stride_w: usize,
        im2col_buf: &impl DeviceMemView,
        conv_out_buf: &impl DeviceMemView,
        cublas_ws: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        let h_out = (h_in + 2 * pad_h - k_h) / stride_h + 1;
        let w_out = (w_in + 2 * pad_w - k_w) / stride_w + 1;
        let plan = plan_conv2d_im2col_fallback(
            batch,
            c_in,
            c_out,
            k_h,
            k_w,
            h_out,
            w_out,
            im2col_buf.bytes(),
            conv_out_buf.bytes(),
        )?;
        let driver = cublas_ws.driver();
        let needs_weight_pad = plan.k_pad != plan.k_dim || plan.n_pad != c_out;
        let w_in_ptr = if needs_weight_pad {
            let w_pad_ptr = im2col_buf.ptr();
            driver.memset_d8_on_stream(w_pad_ptr, 0, plan.w_pad_bytes, stream)?;
            driver.memcpy_2d_dtod_on_stream(
                w_pad_ptr,
                plan.k_pad * 2,
                0,
                weight,
                plan.k_dim * 2,
                0,
                plan.k_dim * 2,
                c_out,
                stream,
            )?;
            w_pad_ptr
        } else {
            weight
        };

        let raw_col_ptr = im2col_buf.ptr() + plan.raw_col_offset as u64;
        let pad_col_ptr = im2col_buf.ptr() + plan.pad_col_offset as u64;
        let matmul_out_ptr = conv_out_buf.ptr();
        let packed_out_ptr = conv_out_buf.ptr() + plan.packed_out_offset as u64;

        let b_ptr = bias.map_or(std::ptr::null(), |p| p as *const c_void);
        let mut h_start = 0usize;
        while h_start < h_out {
            let strip_h = (h_out - h_start).min(plan.strip_cap);
            let m_rows = batch * strip_h * w_out;

            // SAFETY: Strip bounds verified against `im2col_buf.bytes()` in `plan_conv2d_im2col_fallback`.
            check_cu("im2col_bf16", unsafe {
                (self.cv().im2col_nchw_strip_bf16)(
                    x as *const c_void,
                    raw_col_ptr as *mut c_void,
                    batch as c_int,
                    c_in as c_int,
                    h_in as c_int,
                    w_in as c_int,
                    k_h as c_int,
                    k_w as c_int,
                    pad_h as c_int,
                    pad_w as c_int,
                    stride_h as c_int,
                    stride_w as c_int,
                    h_start as c_int,
                    strip_h as c_int,
                    stream.raw(),
                )
            })?;

            let col_in_ptr = if plan.k_pad != plan.k_dim {
                driver.memset_d8_on_stream(pad_col_ptr, 0, m_rows * plan.k_pad * 2, stream)?;
                driver.memcpy_2d_dtod_on_stream(
                    pad_col_ptr,
                    plan.k_pad * 2,
                    0,
                    raw_col_ptr,
                    plan.k_dim * 2,
                    0,
                    plan.k_dim * 2,
                    m_rows,
                    stream,
                )?;
                pad_col_ptr
            } else {
                raw_col_ptr
            };

            cublas.linear_bf16(
                col_in_ptr,
                w_in_ptr,
                matmul_out_ptr,
                m_rows,
                plan.n_pad,
                plan.k_pad,
                cublas_ws,
                stream,
            )?;

            let bias_src_ptr = if plan.n_pad != c_out {
                driver.memcpy_2d_dtod_on_stream(
                    packed_out_ptr,
                    c_out * 2,
                    0,
                    matmul_out_ptr,
                    plan.n_pad * 2,
                    0,
                    c_out * 2,
                    m_rows,
                    stream,
                )?;
                packed_out_ptr
            } else {
                matmul_out_ptr
            };

            // SAFETY: Strip bounds verified against `conv_out_buf.bytes()` and `out` above.
            check_cu("nhwc_to_nchw_add_bias_bf16", unsafe {
                (self.cv().bias_nhwc_to_nchw_strip_bf16)(
                    bias_src_ptr as *const c_void,
                    b_ptr,
                    out as *mut c_void,
                    batch as c_int,
                    c_out as c_int,
                    h_out as c_int,
                    w_out as c_int,
                    h_start as c_int,
                    strip_h as c_int,
                    stream.raw(),
                )
            })?;

            h_start += strip_h;
        }
        Ok(())
    }

    pub fn add_bias_bf16(
        &self,
        x: CuDevicePtr,
        bias: CuDevicePtr,
        rows: usize,
        cols: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        // SAFETY: Caller provides valid BF16 device buffers for `x[rows, cols]` and `bias[cols]`.
        check_cu("add_bias_bf16", unsafe {
            (self.cv().add_bias_bf16)(
                x as *mut c_void,
                bias as *const c_void,
                rows as i64,
                cols as c_int,
                stream.raw(),
            )
        })
    }

    pub fn add_nchw_bias_bf16(
        &self,
        y: CuDevicePtr,
        bias: CuDevicePtr,
        batch: usize,
        channels: usize,
        hw: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        let f = self.cv().add_nchw_bias_bf16.ok_or_else(|| {
            Error::Kernel(
                "sidecar missing add_bias_nchw_bf16; rebuild with crates/strassen/scripts/build_sidecar.sh"
                    .into(),
            )
        })?;
        // SAFETY: Caller provides valid BF16 device buffers for `y[batch, channels, hw]` and `bias[channels]`.
        check_cu("add_bias_nchw_bf16", unsafe {
            f(
                y as *mut c_void,
                bias as *const c_void,
                batch as c_int,
                channels as c_int,
                hw as i64,
                stream.raw(),
            )
        })
    }

    pub fn add_bias_f16(
        &self,
        x: CuDevicePtr,
        bias: CuDevicePtr,
        rows: usize,
        cols: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        let f = self
            .cv()
            .add_bias_f16
            .ok_or_else(|| Self::missing_sym("add_bias_f16"))?;
        // SAFETY: Caller provides valid FP16 device buffers for `x[rows, cols]` and `bias[cols]`.
        check_cu("add_bias_f16", unsafe {
            f(
                x as *mut c_void,
                bias as *const c_void,
                rows as i64,
                cols as c_int,
                stream.raw(),
            )
        })
    }

    pub fn add_nchw_bias_f16(
        &self,
        y: CuDevicePtr,
        bias: CuDevicePtr,
        batch: usize,
        channels: usize,
        hw: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        let f = self
            .cv()
            .add_nchw_bias_f16
            .ok_or_else(|| Self::missing_sym("add_bias_nchw_f16"))?;
        // SAFETY: Caller provides valid FP16 device buffers for `y[batch, channels, hw]` and `bias[channels]`.
        check_cu("add_bias_nchw_f16", unsafe {
            f(
                y as *mut c_void,
                bias as *const c_void,
                batch as c_int,
                channels as c_int,
                hw as i64,
                stream.raw(),
            )
        })
    }

    pub fn nchw_to_nhwc_bf16(
        &self,
        src: CuDevicePtr,
        dst: CuDevicePtr,
        batch: usize,
        channels: usize,
        hw: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        // SAFETY: Caller supplies valid non-aliasing device buffers sized `batch * channels * hw`.
        check_cu("nchw_to_nhwc_bf16", unsafe {
            (self.cv().nchw_to_nhwc_bf16)(
                src as *const c_void,
                dst as *mut c_void,
                batch as c_int,
                channels as c_int,
                hw as i64,
                stream.raw(),
            )
        })
    }

    pub fn nhwc_to_nchw_bf16(
        &self,
        src: CuDevicePtr,
        dst: CuDevicePtr,
        batch: usize,
        channels: usize,
        hw: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        // SAFETY: Caller supplies valid non-aliasing device buffers sized `batch * channels * hw`.
        check_cu("nhwc_to_nchw_bf16", unsafe {
            (self.cv().nhwc_to_nchw_bf16)(
                src as *const c_void,
                dst as *mut c_void,
                batch as c_int,
                channels as c_int,
                hw as i64,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn layer_norm_affine_bf16(
        &self,
        x: CuDevicePtr,
        weight: Option<CuDevicePtr>,
        bias: Option<CuDevicePtr>,
        out: CuDevicePtr,
        rows: usize,
        dim: usize,
        eps: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        let w_ptr = weight.map_or(std::ptr::null(), |p| p as *const c_void);
        let b_ptr = bias.map_or(std::ptr::null(), |p| p as *const c_void);
        // SAFETY: Caller provides valid BF16 device buffers sized `[rows, dim]` and `[dim]`.
        check_cu("layer_norm_bf16", unsafe {
            (self.cv().layer_norm_affine_bf16)(
                x as *const c_void,
                w_ptr,
                b_ptr,
                out as *mut c_void,
                rows as i64,
                dim as c_int,
                eps,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn layer_norm_affine_f16(
        &self,
        x: CuDevicePtr,
        weight: Option<CuDevicePtr>,
        bias: Option<CuDevicePtr>,
        out: CuDevicePtr,
        rows: usize,
        dim: usize,
        eps: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        let f = self
            .cv()
            .layer_norm_affine_f16
            .ok_or_else(|| Self::missing_sym("layer_norm_f16"))?;
        let w_ptr = weight.map_or(std::ptr::null(), |p| p as *const c_void);
        let b_ptr = bias.map_or(std::ptr::null(), |p| p as *const c_void);
        // SAFETY: Caller provides valid FP16 device buffers sized `[rows, dim]` and `[dim]`.
        check_cu("layer_norm_f16", unsafe {
            f(
                x as *const c_void,
                w_ptr,
                b_ptr,
                out as *mut c_void,
                rows as i64,
                dim as c_int,
                eps,
                stream.raw(),
            )
        })
    }

    pub fn geglu_bf16(
        &self,
        proj: CuDevicePtr,
        out: CuDevicePtr,
        rows: usize,
        inner_dim: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        // SAFETY: Caller supplies `proj[rows, 2*inner_dim]` and `out[rows, inner_dim]`.
        check_cu("geglu_bf16", unsafe {
            (self.cv().geglu_bf16)(
                proj as *const c_void,
                out as *mut c_void,
                rows as i64,
                inner_dim as c_int,
                stream.raw(),
            )
        })
    }

    pub fn silu_bf16(
        &self,
        x: CuDevicePtr,
        out: CuDevicePtr,
        count: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        // SAFETY: Caller supplies valid BF16 buffers of `count` elements.
        check_cu("silu_bf16", unsafe {
            (self.ew().silu_bf16)(
                x as *const c_void,
                out as *mut c_void,
                count as i64,
                stream.raw(),
            )
        })
    }

    pub fn broadcast_time_emb_add_bf16(
        &self,
        x: CuDevicePtr,
        temb: CuDevicePtr,
        batch: usize,
        channels: usize,
        hw: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        // SAFETY: Caller supplies `x[batch, channels, hw]` and `temb[batch, channels]`.
        check_cu("add_timestep_embedding_bf16", unsafe {
            (self.cv().broadcast_time_emb_add_bf16)(
                x as *mut c_void,
                temb as *const c_void,
                batch as c_int,
                channels as c_int,
                hw as i64,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upsample_nearest_2x_bf16(
        &self,
        src: CuDevicePtr,
        dst: CuDevicePtr,
        batch: usize,
        channels: usize,
        h_in: usize,
        w_in: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        // SAFETY: Caller supplies `src[B, C, H, W]` and `dst[B, C, 2H, 2W]`.
        check_cu("upsample_nearest_2x_bf16", unsafe {
            (self.cv().upsample_nearest_2x_bf16)(
                src as *const c_void,
                dst as *mut c_void,
                batch as c_int,
                channels as c_int,
                h_in as c_int,
                w_in as c_int,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn channel_concat_bf16(
        &self,
        a: CuDevicePtr,
        b: CuDevicePtr,
        out: CuDevicePtr,
        batch: usize,
        c_a: usize,
        c_b: usize,
        hw: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        // SAFETY: Caller supplies `a[B, c_a, hw]`, `b[B, c_b, hw]`, `out[B, c_a+c_b, hw]`.
        check_cu("concat_channels_bf16", unsafe {
            (self.cv().channel_concat_bf16)(
                a as *const c_void,
                b as *const c_void,
                out as *mut c_void,
                batch as c_int,
                c_a as c_int,
                c_b as c_int,
                hw as i64,
                stream.raw(),
            )
        })
    }

    pub fn add_residual_bf16(
        &self,
        dst: CuDevicePtr,
        a: CuDevicePtr,
        b: CuDevicePtr,
        count: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        // SAFETY: Caller supplies valid BF16 buffers of `count` elements.
        check_cu("add_bf16", unsafe {
            (self.cv().add_residual_bf16)(
                dst as *mut c_void,
                a as *const c_void,
                b as *const c_void,
                count as i64,
                stream.raw(),
            )
        })
    }

    pub fn add_residual_f16(
        &self,
        dst: CuDevicePtr,
        a: CuDevicePtr,
        b: CuDevicePtr,
        count: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        let f = self
            .cv()
            .add_residual_f16
            .ok_or_else(|| Self::missing_sym("add_f16"))?;
        // SAFETY: Caller supplies valid FP16 buffers of `count` elements.
        check_cu("add_f16", unsafe {
            f(
                dst as *mut c_void,
                a as *const c_void,
                b as *const c_void,
                count as i64,
                stream.raw(),
            )
        })
    }

    pub fn scale_bf16(
        &self,
        src: CuDevicePtr,
        dst: CuDevicePtr,
        scale: f32,
        count: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        // SAFETY: Caller supplies valid BF16 buffers of `count` elements.
        check_cu("scale_bf16", unsafe {
            (self.cv().scale_bf16)(
                src as *const c_void,
                dst as *mut c_void,
                scale,
                count as i64,
                stream.raw(),
            )
        })
    }

    pub fn scale_f16(
        &self,
        src: CuDevicePtr,
        dst: CuDevicePtr,
        scale: f32,
        count: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        let f = self
            .cv()
            .scale_f16
            .ok_or_else(|| Self::missing_sym("scale_f16"))?;
        // SAFETY: Caller supplies valid FP16 buffers of `count` elements.
        check_cu("scale_f16", unsafe {
            f(
                src as *const c_void,
                dst as *mut c_void,
                scale,
                count as i64,
                stream.raw(),
            )
        })
    }

    pub fn cfg_blend_bf16(
        &self,
        uncond: CuDevicePtr,
        cond: CuDevicePtr,
        out: CuDevicePtr,
        guidance: f32,
        count: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        // SAFETY: Caller supplies valid BF16 buffers of `count` elements.
        check_cu("cfg_blend_bf16", unsafe {
            (self.cv().cfg_blend_bf16)(
                uncond as *const c_void,
                cond as *const c_void,
                out as *mut c_void,
                guidance,
                count as i64,
                stream.raw(),
            )
        })
    }

    pub fn euler_step_bf16(
        &self,
        x: CuDevicePtr,
        pred: CuDevicePtr,
        dt: f32,
        count: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        // SAFETY: Caller supplies valid BF16 buffers of `count` elements.
        check_cu("euler_step_bf16", unsafe {
            (self.ew().euler_step_bf16)(
                x as *mut c_void,
                pred as *const c_void,
                dt,
                count as i64,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_sdpa_bf16(
        &self,
        q: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        out: CuDevicePtr,
        batch: usize,
        heads: usize,
        seq_q: usize,
        seq_k: usize,
        head_dim: usize,
        scale: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        if head_dim <= 256 {
            let stride = (heads * head_dim) as i64;
            if self.cudnn_sdpa_ready
                && let Some(cudnn) = self.sidecar.cudnn()
            {
                // SAFETY: Caller supplies valid 16-byte-aligned `[batch, seq, heads * head_dim]`
                // BF16 device buffers; falls back cleanly to `flash_attention_d128` if unsupported.
                let mut rc = unsafe {
                    (cudnn.sdpa_bf16)(
                        q as *const c_void,
                        k as *const c_void,
                        v as *const c_void,
                        out as *mut c_void,
                        batch as c_int,
                        heads as c_int,
                        seq_q as c_int,
                        seq_k as c_int,
                        head_dim as c_int,
                        stride,
                        stride,
                        stride,
                        stride,
                        scale,
                        stream.raw(),
                    )
                };
                if rc == CUDA_ERROR_MEMORY_ALLOCATION
                    && prepare_cudnn_sdpa_with_varena(
                        &self.sidecar,
                        batch as c_int,
                        heads as c_int,
                        seq_q as c_int,
                        seq_k as c_int,
                        head_dim as c_int,
                        stride,
                        stride,
                        stride,
                        stride,
                        false,
                        stream.raw() as u64,
                    )
                    .unwrap_or(false)
                {
                    // SAFETY: `varena`-backed workspace was just bound for this SDPA plan.
                    rc = unsafe {
                        (cudnn.sdpa_bf16)(
                            q as *const c_void,
                            k as *const c_void,
                            v as *const c_void,
                            out as *mut c_void,
                            batch as c_int,
                            heads as c_int,
                            seq_q as c_int,
                            seq_k as c_int,
                            head_dim as c_int,
                            stride,
                            stride,
                            stride,
                            stride,
                            scale,
                            stream.raw(),
                        )
                    };
                }
                if rc == 0 {
                    return Ok(());
                }
            }
            // SAFETY: Caller supplies valid `[batch, seq, heads * head_dim]` BF16 buffers.
            check_cu("flash_attention_d128", unsafe {
                (self.ew().flash_sdpa_bf16)(
                    q as *const c_void,
                    k as *const c_void,
                    v as *const c_void,
                    out as *mut c_void,
                    batch as c_int,
                    heads as c_int,
                    seq_q as c_int,
                    seq_k as c_int,
                    head_dim as c_int,
                    stride,
                    stride,
                    stride,
                    stride,
                    scale,
                    stream.raw(),
                )
            })
        } else {
            // SAFETY: Caller supplies valid `[batch, seq, heads * head_dim]` BF16 buffers (hd <= 512).
            check_cu("flash_attention_d512_bf16", unsafe {
                (self.cv().flash_sdpa_hd512_bf16)(
                    q as *const c_void,
                    k as *const c_void,
                    v as *const c_void,
                    out as *mut c_void,
                    batch as c_int,
                    heads as c_int,
                    seq_q as c_int,
                    seq_k as c_int,
                    head_dim as c_int,
                    scale,
                    stream.raw(),
                )
            })
        }
    }

    // ------------------------------------------------------------------------
    // Optional vision & strict-FP32 ops (BiRefNet BF16 + DAT2 FP32)
    // ------------------------------------------------------------------------

    fn missing_sym(name: &str) -> Error {
        Error::Kernel(format!(
            "sidecar missing {name}; rebuild with crates/strassen/scripts/build_sidecar.sh"
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_sdpa_f16(
        &self,
        q: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        out: CuDevicePtr,
        batch: usize,
        heads: usize,
        seq_q: usize,
        seq_k: usize,
        head_dim: usize,
        scale: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        if head_dim <= 256 {
            let stride = (heads * head_dim) as i64;
            if self.cudnn_sdpa_ready
                && let Some(cudnn) = self.sidecar.cudnn()
                && let Some(func) = cudnn.sdpa_f16
            {
                // SAFETY: Caller supplies valid 16-byte-aligned `[batch, seq, heads * head_dim]`
                // FP16 device buffers; falls back cleanly to `flash_attention_f16` if unsupported.
                let mut rc = unsafe {
                    func(
                        q as *const c_void,
                        k as *const c_void,
                        v as *const c_void,
                        out as *mut c_void,
                        batch as c_int,
                        heads as c_int,
                        seq_q as c_int,
                        seq_k as c_int,
                        head_dim as c_int,
                        stride,
                        stride,
                        stride,
                        stride,
                        scale,
                        stream.raw(),
                    )
                };
                if rc == CUDA_ERROR_MEMORY_ALLOCATION
                    && prepare_cudnn_sdpa_f16_with_varena(
                        &self.sidecar,
                        batch as c_int,
                        heads as c_int,
                        seq_q as c_int,
                        seq_k as c_int,
                        head_dim as c_int,
                        stride,
                        stride,
                        stride,
                        stride,
                        false,
                        stream.raw() as u64,
                    )
                    .unwrap_or(false)
                {
                    // SAFETY: `varena`-backed workspace was just bound for this FP16 SDPA plan.
                    rc = unsafe {
                        func(
                            q as *const c_void,
                            k as *const c_void,
                            v as *const c_void,
                            out as *mut c_void,
                            batch as c_int,
                            heads as c_int,
                            seq_q as c_int,
                            seq_k as c_int,
                            head_dim as c_int,
                            stride,
                            stride,
                            stride,
                            stride,
                            scale,
                            stream.raw(),
                        )
                    };
                }
                if rc == 0 {
                    return Ok(());
                }
            }
            let scalar_fn = self
                .ew()
                .flash_sdpa_f16_scalar
                .ok_or_else(|| Self::missing_sym("flash_attention_f16"))?;
            // SAFETY: Caller supplies valid `[batch, seq, heads * head_dim]` FP16 buffers.
            check_cu("flash_attention_f16", unsafe {
                scalar_fn(
                    q as *const c_void,
                    k as *const c_void,
                    v as *const c_void,
                    out as *mut c_void,
                    batch as c_int,
                    heads as c_int,
                    seq_q as c_int,
                    seq_k as c_int,
                    head_dim as c_int,
                    stride,
                    stride,
                    stride,
                    stride,
                    scale,
                    stream.raw(),
                )
            })
        } else {
            let hd512_fn = self
                .cv()
                .flash_sdpa_hd512_f16
                .ok_or_else(|| Self::missing_sym("flash_attention_d512_f16"))?;
            // SAFETY: Caller supplies valid `[batch, seq, heads * head_dim]` FP16 buffers (hd <= 512).
            check_cu("flash_attention_d512_f16", unsafe {
                hd512_fn(
                    q as *const c_void,
                    k as *const c_void,
                    v as *const c_void,
                    out as *mut c_void,
                    batch as c_int,
                    heads as c_int,
                    seq_q as c_int,
                    seq_k as c_int,
                    head_dim as c_int,
                    scale,
                    stream.raw(),
                )
            })
        }
    }

    pub fn has_deform_im2col_bf16(&self) -> bool {
        self.cv().deform_im2col_bf16.is_some()
    }

    pub fn has_window_attn_bf16(&self) -> bool {
        self.cv().window_attn_bf16.is_some()
            && self.cv().window_partition_shift_bf16.is_some()
            && self.cv().window_unpartition_unshift_bf16.is_some()
    }

    pub fn has_unary_bf16(&self) -> bool {
        self.cv().unary_bf16.is_some()
    }

    pub fn has_batch_norm_eval_bf16(&self) -> bool {
        self.cv().batch_norm_eval_nchw_bf16.is_some()
    }

    pub fn has_bilinear_interpolate_bf16(&self) -> bool {
        self.cv().bilinear_interpolate_nchw_bf16.is_some()
    }

    pub fn has_bicubic_interpolate(&self, dtype: crate::tensor::DType) -> bool {
        match dtype {
            crate::tensor::DType::Bf16 => self.cv().bicubic_interpolate_nchw_bf16.is_some(),
            crate::tensor::DType::Fp16 => self.cv().bicubic_interpolate_nchw_f16.is_some(),
            crate::tensor::DType::F32 => self.cv().bicubic_interpolate_nchw_f32.is_some(),
            _ => false,
        }
    }

    pub fn has_nchw_to_rgb8(&self, dtype: crate::tensor::DType) -> bool {
        match dtype {
            crate::tensor::DType::Bf16 => self.cv().nchw_to_rgb8_bf16.is_some(),
            crate::tensor::DType::Fp16 => self.cv().nchw_to_rgb8_f16.is_some(),
            crate::tensor::DType::F32 => self.cv().nchw_to_rgb8_f32.is_some(),
            _ => false,
        }
    }

    pub fn has_mul_spatial_gate_bf16(&self) -> bool {
        self.cv().mul_spatial_gate_nchw_bf16.is_some()
    }

    pub fn has_adaptive_avg_pool2d_1x1_bf16(&self) -> bool {
        self.cv().adaptive_avg_pool2d_1x1_bf16.is_some()
    }

    pub fn add_bias_f32(
        &self,
        x: CuDevicePtr,
        bias: CuDevicePtr,
        rows: usize,
        cols: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        let f = self.cv().add_bias_f32.ok_or_else(|| Self::missing_sym("add_bias_f32"))?;
        // SAFETY: Caller supplies valid F32 device buffers for `x[rows, cols]` and `bias[cols]`.
        check_cu("add_bias_f32", unsafe {
            f(x as *mut f32, bias as *const f32, rows as i64, cols as c_int, stream.raw())
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn layer_norm_affine_f32(
        &self,
        x: CuDevicePtr,
        weight: Option<CuDevicePtr>,
        bias: Option<CuDevicePtr>,
        out: CuDevicePtr,
        rows: usize,
        dim: usize,
        eps: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        let f = self
            .cv()
            .layer_norm_affine_f32
            .ok_or_else(|| Self::missing_sym("layer_norm_f32"))?;
        let w_ptr = weight.map_or(std::ptr::null(), |p| p as *const c_void);
        let b_ptr = bias.map_or(std::ptr::null(), |p| p as *const c_void);
        // SAFETY: Caller supplies valid F32 buffers for `[rows, dim]` and optional `[dim]` affine params.
        check_cu("layer_norm_f32", unsafe {
            f(
                x as *const c_void,
                w_ptr,
                b_ptr,
                out as *mut c_void,
                rows as i64,
                dim as c_int,
                eps,
                stream.raw(),
            )
        })
    }

    /// Strict-FP32 2D convolution on NCHW tensors (`groups == 1`) via strip-tiled im2col +
    /// `cuBLASLt` `CUBLAS_COMPUTE_32F` (exact IEEE FP32, never TF32).
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_f32(
        &self,
        cublas: &CublasLt,
        x: CuDevicePtr,
        weight: CuDevicePtr,
        bias: Option<CuDevicePtr>,
        out: CuDevicePtr,
        batch: usize,
        c_in: usize,
        h_in: usize,
        w_in: usize,
        c_out: usize,
        k_h: usize,
        k_w: usize,
        pad_h: usize,
        pad_w: usize,
        stride_h: usize,
        stride_w: usize,
        dil_h: usize,
        dil_w: usize,
        im2col_buf: &impl DeviceMemView,
        conv_out_buf: &impl DeviceMemView,
        cublas_ws: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        let im2col_fn = self
            .cv()
            .im2col_nchw_strip_f32
            .ok_or_else(|| Self::missing_sym("im2col_f32"))?;
        let scatter_fn = self
            .cv()
            .bias_nhwc_to_nchw_strip_f32
            .ok_or_else(|| Self::missing_sym("nhwc_to_nchw_add_bias_f32"))?;
        let eff_kh = dil_h * (k_h - 1) + 1;
        let eff_kw = dil_w * (k_w - 1) + 1;
        let h_out = (h_in + 2 * pad_h - eff_kh) / stride_h + 1;
        let w_out = (w_in + 2 * pad_w - eff_kw) / stride_w + 1;
        let k_dim = c_in
            .checked_mul(k_h)
            .and_then(|v| v.checked_mul(k_w))
            .ok_or_else(|| Error::Kernel("conv2d_f32 k_dim overflow".into()))?;
        let (min_col, min_out) =
            conv2d_f32_im2col_min_scratch_bytes(batch, c_in, c_out, k_h, k_w, w_out)?;
        let strip_cap = (im2col_buf.bytes() / min_col.max(1))
            .min(conv_out_buf.bytes() / min_out.max(1))
            .min(h_out.max(1));
        if strip_cap == 0 {
            return Err(Error::Kernel(format!(
                "conv2d_f32 scratch too small: need col>={min_col} B (have {}), out>={min_out} B (have {})",
                im2col_buf.bytes(),
                conv_out_buf.bytes()
            )));
        }
        let col_ptr = im2col_buf.ptr();
        let out_nhwc_ptr = conv_out_buf.ptr();
        let b_ptr = bias.map_or(std::ptr::null(), |p| p as *const c_void);

        let mut h_start = 0usize;
        while h_start < h_out {
            let strip_h = (h_out - h_start).min(strip_cap);
            let m_rows = batch * strip_h * w_out;
            // SAFETY: Strip bounds verified against `im2col_buf.bytes()`.
            check_cu("im2col_f32", unsafe {
                im2col_fn(
                    x as *const c_void,
                    col_ptr as *mut c_void,
                    batch as c_int,
                    c_in as c_int,
                    h_in as c_int,
                    w_in as c_int,
                    k_h as c_int,
                    k_w as c_int,
                    pad_h as c_int,
                    pad_w as c_int,
                    stride_h as c_int,
                    stride_w as c_int,
                    dil_h as c_int,
                    dil_w as c_int,
                    h_start as c_int,
                    strip_h as c_int,
                    stream.raw(),
                )
            })?;
            cublas.linear_f32(
                col_ptr,
                weight,
                out_nhwc_ptr,
                m_rows,
                c_out,
                k_dim,
                cublas_ws,
                stream,
            )?;
            // SAFETY: Strip bounds verified against `conv_out_buf.bytes()` and `out`.
            check_cu("nhwc_to_nchw_add_bias_f32", unsafe {
                scatter_fn(
                    out_nhwc_ptr as *const c_void,
                    b_ptr,
                    out as *mut c_void,
                    batch as c_int,
                    c_out as c_int,
                    h_out as c_int,
                    w_out as c_int,
                    h_start as c_int,
                    strip_h as c_int,
                    stream.raw(),
                )
            })?;
            h_start += strip_h;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn depthwise_conv2d(
        &self,
        dtype: crate::tensor::DType,
        x: CuDevicePtr,
        weight: CuDevicePtr,
        bias: Option<CuDevicePtr>,
        out: CuDevicePtr,
        batch: usize,
        channels: usize,
        h_in: usize,
        w_in: usize,
        k_h: usize,
        k_w: usize,
        pad_h: usize,
        pad_w: usize,
        stride_h: usize,
        stride_w: usize,
        dil_h: usize,
        dil_w: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        let (name, f) = match dtype {
            crate::tensor::DType::Bf16 => (
                "conv2d_depthwise_bf16",
                self.cv()
                    .depthwise_conv2d_bf16
                    .ok_or_else(|| Self::missing_sym("conv2d_depthwise_bf16"))?,
            ),
            crate::tensor::DType::Fp16 => (
                "conv2d_depthwise_f16",
                self.cv()
                    .depthwise_conv2d_f16
                    .ok_or_else(|| Self::missing_sym("conv2d_depthwise_f16"))?,
            ),
            crate::tensor::DType::F32 => (
                "conv2d_depthwise_f32",
                self.cv()
                    .depthwise_conv2d_f32
                    .ok_or_else(|| Self::missing_sym("conv2d_depthwise_f32"))?,
            ),
            other => {
                return Err(Error::Unsupported(format!(
                    "CUDA depthwise Conv2d requires BF16, FP16, or F32 (got {other})"
                )));
            }
        };
        let b_ptr = bias.map_or(std::ptr::null(), |p| p as *const c_void);
        // SAFETY: Caller supplies valid device buffers matching `dtype` and NCHW depthwise shapes.
        check_cu(name, unsafe {
            f(
                x as *const c_void,
                weight as *const c_void,
                b_ptr,
                out as *mut c_void,
                batch as c_int,
                channels as c_int,
                h_in as c_int,
                w_in as c_int,
                k_h as c_int,
                k_w as c_int,
                pad_h as c_int,
                pad_w as c_int,
                stride_h as c_int,
                stride_w as c_int,
                dil_h as c_int,
                dil_w as c_int,
                stream.raw(),
            )
        })
    }

    /// Strip-tiled modulated deformable 2D convolution (`groups == 1`) on CUDA (`DType::Bf16` or `DType::F32`).
    #[allow(clippy::too_many_arguments)]
    pub fn deform_conv2d(
        &self,
        cublas: &CublasLt,
        dtype: crate::tensor::DType,
        input: CuDevicePtr,
        offset: CuDevicePtr,
        weight: CuDevicePtr,
        bias: Option<CuDevicePtr>,
        mask: Option<CuDevicePtr>,
        out: CuDevicePtr,
        batch: usize,
        c_in: usize,
        h_in: usize,
        w_in: usize,
        c_out: usize,
        k_h: usize,
        k_w: usize,
        pad_h: usize,
        pad_w: usize,
        stride_h: usize,
        stride_w: usize,
        dil_h: usize,
        dil_w: usize,
        offset_groups: usize,
        h_out: usize,
        w_out: usize,
        im2col_buf: &impl DeviceMemView,
        conv_out_buf: &impl DeviceMemView,
        cublas_ws: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<()> {
        let mask_ptr = mask.map_or(std::ptr::null(), |p| p as *const c_void);
        let b_ptr = bias.map_or(std::ptr::null(), |p| p as *const c_void);
        match dtype {
            crate::tensor::DType::Bf16 => {
                let deform_fn = self
                    .cv()
                    .deform_im2col_bf16
                    .ok_or_else(|| Self::missing_sym("deformable_im2col_bf16"))?;
                let plan = plan_conv2d_im2col_fallback(
                    batch,
                    c_in,
                    c_out,
                    k_h,
                    k_w,
                    h_out,
                    w_out,
                    im2col_buf.bytes(),
                    conv_out_buf.bytes(),
                )?;
                let driver = cublas_ws.driver();
                let needs_weight_pad = plan.k_pad != plan.k_dim || plan.n_pad != c_out;
                let w_in_ptr = if needs_weight_pad {
                    let w_pad_ptr = im2col_buf.ptr();
                    driver.memset_d8_on_stream(w_pad_ptr, 0, plan.w_pad_bytes, stream)?;
                    driver.memcpy_2d_dtod_on_stream(
                        w_pad_ptr,
                        plan.k_pad * 2,
                        0,
                        weight,
                        plan.k_dim * 2,
                        0,
                        plan.k_dim * 2,
                        c_out,
                        stream,
                    )?;
                    w_pad_ptr
                } else {
                    weight
                };
                let raw_col_ptr = im2col_buf.ptr() + plan.raw_col_offset as u64;
                let pad_col_ptr = im2col_buf.ptr() + plan.pad_col_offset as u64;
                let matmul_out_ptr = conv_out_buf.ptr();
                let packed_out_ptr = conv_out_buf.ptr() + plan.packed_out_offset as u64;

                let mut h_start = 0usize;
                while h_start < h_out {
                    let strip_h = (h_out - h_start).min(plan.strip_cap);
                    let m_rows = batch * strip_h * w_out;
                    // SAFETY: Strip bounds verified against `im2col_buf.bytes()` in `plan_conv2d_im2col_fallback`.
                    check_cu("deformable_im2col_bf16", unsafe {
                        deform_fn(
                            input as *const c_void,
                            offset as *const c_void,
                            mask_ptr,
                            raw_col_ptr as *mut c_void,
                            batch as c_int,
                            c_in as c_int,
                            h_in as c_int,
                            w_in as c_int,
                            k_h as c_int,
                            k_w as c_int,
                            pad_h as c_int,
                            pad_w as c_int,
                            stride_h as c_int,
                            stride_w as c_int,
                            dil_h as c_int,
                            dil_w as c_int,
                            offset_groups as c_int,
                            h_out as c_int,
                            w_out as c_int,
                            h_start as c_int,
                            strip_h as c_int,
                            stream.raw(),
                        )
                    })?;
                    let col_in_ptr = if plan.k_pad != plan.k_dim {
                        driver.memset_d8_on_stream(pad_col_ptr, 0, m_rows * plan.k_pad * 2, stream)?;
                        driver.memcpy_2d_dtod_on_stream(
                            pad_col_ptr,
                            plan.k_pad * 2,
                            0,
                            raw_col_ptr,
                            plan.k_dim * 2,
                            0,
                            plan.k_dim * 2,
                            m_rows,
                            stream,
                        )?;
                        pad_col_ptr
                    } else {
                        raw_col_ptr
                    };
                    cublas.linear_bf16(
                        col_in_ptr,
                        w_in_ptr,
                        matmul_out_ptr,
                        m_rows,
                        plan.n_pad,
                        plan.k_pad,
                        cublas_ws,
                        stream,
                    )?;
                    let bias_src_ptr = if plan.n_pad != c_out {
                        driver.memcpy_2d_dtod_on_stream(
                            packed_out_ptr,
                            c_out * 2,
                            0,
                            matmul_out_ptr,
                            plan.n_pad * 2,
                            0,
                            c_out * 2,
                            m_rows,
                            stream,
                        )?;
                        packed_out_ptr
                    } else {
                        matmul_out_ptr
                    };
                    // SAFETY: Strip bounds verified against `conv_out_buf.bytes()` and `out`.
                    check_cu("nhwc_to_nchw_add_bias_bf16", unsafe {
                        (self.cv().bias_nhwc_to_nchw_strip_bf16)(
                            bias_src_ptr as *const c_void,
                            b_ptr,
                            out as *mut c_void,
                            batch as c_int,
                            c_out as c_int,
                            h_out as c_int,
                            w_out as c_int,
                            h_start as c_int,
                            strip_h as c_int,
                            stream.raw(),
                        )
                    })?;
                    h_start += strip_h;
                }
                Ok(())
            }
            crate::tensor::DType::F32 => {
                let deform_fn = self
                    .cv()
                    .deform_im2col_f32
                    .ok_or_else(|| Self::missing_sym("deformable_im2col_f32"))?;
                let scatter_fn = self
                    .cv()
                    .bias_nhwc_to_nchw_strip_f32
                    .ok_or_else(|| Self::missing_sym("nhwc_to_nchw_add_bias_f32"))?;
                let k_dim = c_in
                    .checked_mul(k_h)
                    .and_then(|v| v.checked_mul(k_w))
                    .ok_or_else(|| Error::Kernel("deform_conv2d_f32 k_dim overflow".into()))?;
                let (min_col, min_out) =
                    conv2d_f32_im2col_min_scratch_bytes(batch, c_in, c_out, k_h, k_w, w_out)?;
                let strip_cap = (im2col_buf.bytes() / min_col.max(1))
                    .min(conv_out_buf.bytes() / min_out.max(1))
                    .min(h_out.max(1));
                if strip_cap == 0 {
                    return Err(Error::Kernel(format!(
                        "deform_conv2d_f32 scratch too small: need col>={min_col} B, out>={min_out} B"
                    )));
                }
                let col_ptr = im2col_buf.ptr();
                let out_nhwc_ptr = conv_out_buf.ptr();
                let mut h_start = 0usize;
                while h_start < h_out {
                    let strip_h = (h_out - h_start).min(strip_cap);
                    let m_rows = batch * strip_h * w_out;
                    // SAFETY: Strip bounds verified against `im2col_buf.bytes()`.
                    check_cu("deformable_im2col_f32", unsafe {
                        deform_fn(
                            input as *const c_void,
                            offset as *const c_void,
                            mask_ptr,
                            col_ptr as *mut c_void,
                            batch as c_int,
                            c_in as c_int,
                            h_in as c_int,
                            w_in as c_int,
                            k_h as c_int,
                            k_w as c_int,
                            pad_h as c_int,
                            pad_w as c_int,
                            stride_h as c_int,
                            stride_w as c_int,
                            dil_h as c_int,
                            dil_w as c_int,
                            offset_groups as c_int,
                            h_out as c_int,
                            w_out as c_int,
                            h_start as c_int,
                            strip_h as c_int,
                            stream.raw(),
                        )
                    })?;
                    cublas.linear_f32(
                        col_ptr,
                        weight,
                        out_nhwc_ptr,
                        m_rows,
                        c_out,
                        k_dim,
                        cublas_ws,
                        stream,
                    )?;
                    // SAFETY: Strip bounds verified against `conv_out_buf.bytes()` and `out`.
                    check_cu("nhwc_to_nchw_add_bias_f32", unsafe {
                        scatter_fn(
                            out_nhwc_ptr as *const c_void,
                            b_ptr,
                            out as *mut c_void,
                            batch as c_int,
                            c_out as c_int,
                            h_out as c_int,
                            w_out as c_int,
                            h_start as c_int,
                            strip_h as c_int,
                            stream.raw(),
                        )
                    })?;
                    h_start += strip_h;
                }
                Ok(())
            }
            other => Err(Error::Unsupported(format!(
                "CUDA deform_conv2d requires BF16 or F32 (got {other})"
            ))),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn window_attn(
        &self,
        dtype: crate::tensor::DType,
        qkv: CuDevicePtr,
        rpb_table: Option<CuDevicePtr>,
        out: CuDevicePtr,
        b_win: usize,
        num_heads: usize,
        head_dim: usize,
        h_sp: usize,
        w_sp: usize,
        hp: usize,
        wp: usize,
        shift_h: usize,
        shift_w: usize,
        scale: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        let (name, f) = match dtype {
            crate::tensor::DType::Bf16 => (
                "window_attention_bf16",
                self.cv()
                    .window_attn_bf16
                    .ok_or_else(|| Self::missing_sym("window_attention_bf16"))?,
            ),
            crate::tensor::DType::F32 => (
                "window_attention_f32",
                self.cv()
                    .window_attn_f32
                    .ok_or_else(|| Self::missing_sym("window_attention_f32"))?,
            ),
            other => {
                return Err(Error::Unsupported(format!(
                    "CUDA window_attn requires BF16 or F32 (got {other})"
                )));
            }
        };
        let rpb_ptr = rpb_table.map_or(std::ptr::null(), |p| p as *const f32);
        // SAFETY: Caller supplies valid QKV/out buffers matching `dtype` and optional F32 RPB table.
        check_cu(name, unsafe {
            f(
                qkv as *const c_void,
                rpb_ptr,
                out as *mut c_void,
                b_win as c_int,
                num_heads as c_int,
                head_dim as c_int,
                h_sp as c_int,
                w_sp as c_int,
                hp as c_int,
                wp as c_int,
                shift_h as c_int,
                shift_w as c_int,
                scale,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn window_partition_shift(
        &self,
        dtype: crate::tensor::DType,
        src: CuDevicePtr,
        dst: CuDevicePtr,
        batch: usize,
        h: usize,
        w: usize,
        hp: usize,
        wp: usize,
        c: usize,
        h_sp: usize,
        w_sp: usize,
        shift_h: usize,
        shift_w: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        let (name, f) = match dtype {
            crate::tensor::DType::Bf16 => (
                "window_partition_bf16",
                self.cv()
                    .window_partition_shift_bf16
                    .ok_or_else(|| Self::missing_sym("window_partition_bf16"))?,
            ),
            crate::tensor::DType::F32 => (
                "window_partition_f32",
                self.cv()
                    .window_partition_shift_f32
                    .ok_or_else(|| Self::missing_sym("window_partition_f32"))?,
            ),
            other => {
                return Err(Error::Unsupported(format!(
                    "CUDA window_partition_shift requires BF16 or F32 (got {other})"
                )));
            }
        };
        // SAFETY: Caller supplies valid non-aliasing device buffers matching `dtype` and window dims.
        check_cu(name, unsafe {
            f(
                src as *const c_void,
                dst as *mut c_void,
                batch as c_int,
                h as c_int,
                w as c_int,
                hp as c_int,
                wp as c_int,
                c as c_int,
                h_sp as c_int,
                w_sp as c_int,
                shift_h as c_int,
                shift_w as c_int,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn window_unpartition_unshift(
        &self,
        dtype: crate::tensor::DType,
        src: CuDevicePtr,
        dst: CuDevicePtr,
        batch: usize,
        h: usize,
        w: usize,
        hp: usize,
        wp: usize,
        c: usize,
        h_sp: usize,
        w_sp: usize,
        shift_h: usize,
        shift_w: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        let (name, f) = match dtype {
            crate::tensor::DType::Bf16 => (
                "window_reverse_bf16",
                self.cv()
                    .window_unpartition_unshift_bf16
                    .ok_or_else(|| Self::missing_sym("window_reverse_bf16"))?,
            ),
            crate::tensor::DType::F32 => (
                "window_reverse_f32",
                self.cv()
                    .window_unpartition_unshift_f32
                    .ok_or_else(|| Self::missing_sym("window_reverse_f32"))?,
            ),
            other => {
                return Err(Error::Unsupported(format!(
                    "CUDA window_unpartition_unshift requires BF16 or F32 (got {other})"
                )));
            }
        };
        // SAFETY: Caller supplies valid non-aliasing device buffers matching `dtype` and window dims.
        check_cu(name, unsafe {
            f(
                src as *const c_void,
                dst as *mut c_void,
                batch as c_int,
                h as c_int,
                w as c_int,
                hp as c_int,
                wp as c_int,
                c as c_int,
                h_sp as c_int,
                w_sp as c_int,
                shift_h as c_int,
                shift_w as c_int,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn unary(
        &self,
        dtype: crate::tensor::DType,
        src: CuDevicePtr,
        dst: CuDevicePtr,
        op: i32,
        param: f32,
        count: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        let (name, f) = match dtype {
            crate::tensor::DType::Bf16 => (
                "unary_activation_bf16",
                self.cv()
                    .unary_bf16
                    .ok_or_else(|| Self::missing_sym("unary_activation_bf16"))?,
            ),
            crate::tensor::DType::Fp16 => (
                "unary_activation_f16",
                self.cv()
                    .unary_f16
                    .ok_or_else(|| Self::missing_sym("unary_activation_f16"))?,
            ),
            crate::tensor::DType::F32 => (
                "unary_activation_f32",
                self.cv()
                    .unary_f32
                    .ok_or_else(|| Self::missing_sym("unary_activation_f32"))?,
            ),
            other => {
                return Err(Error::Unsupported(format!(
                    "CUDA unary requires BF16, FP16, or F32 (got {other})"
                )));
            }
        };
        // SAFETY: Caller supplies valid buffers of `count` elements matching `dtype`.
        check_cu(name, unsafe {
            f(src as *const c_void, dst as *mut c_void, op as c_int, param, count as i64, stream.raw())
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn batch_norm_eval_nchw(
        &self,
        dtype: crate::tensor::DType,
        x: CuDevicePtr,
        weight: CuDevicePtr,
        bias: CuDevicePtr,
        running_mean: CuDevicePtr,
        running_var: CuDevicePtr,
        out: CuDevicePtr,
        batch: usize,
        channels: usize,
        hw: usize,
        eps: f32,
        abs_var: bool,
        stream: StreamHandle,
    ) -> Result<()> {
        let (name, f) = match dtype {
            crate::tensor::DType::Bf16 => (
                "batch_norm_eval_bf16",
                self.cv()
                    .batch_norm_eval_nchw_bf16
                    .ok_or_else(|| Self::missing_sym("batch_norm_eval_bf16"))?,
            ),
            crate::tensor::DType::Fp16 => (
                "batch_norm_eval_f16",
                self.cv()
                    .batch_norm_eval_nchw_f16
                    .ok_or_else(|| Self::missing_sym("batch_norm_eval_f16"))?,
            ),
            crate::tensor::DType::F32 => (
                "batch_norm_eval_f32",
                self.cv()
                    .batch_norm_eval_nchw_f32
                    .ok_or_else(|| Self::missing_sym("batch_norm_eval_f32"))?,
            ),
            other => {
                return Err(Error::Unsupported(format!(
                    "CUDA batch_norm_eval_nchw requires BF16, FP16, or F32 (got {other})"
                )));
            }
        };
        // SAFETY: Caller supplies valid NCHW activation buffers and F32 BN param buffers of length `channels`.
        check_cu(name, unsafe {
            f(
                x as *const c_void,
                weight as *const f32,
                bias as *const f32,
                running_mean as *const f32,
                running_var as *const f32,
                out as *mut c_void,
                batch as c_int,
                channels as c_int,
                hw as i64,
                eps,
                c_int::from(abs_var),
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bilinear_interpolate_nchw(
        &self,
        dtype: crate::tensor::DType,
        src: CuDevicePtr,
        dst: CuDevicePtr,
        batch: usize,
        channels: usize,
        in_h: usize,
        in_w: usize,
        out_h: usize,
        out_w: usize,
        align_corners: bool,
        stream: StreamHandle,
    ) -> Result<()> {
        let (name, f) = match dtype {
            crate::tensor::DType::Bf16 => (
                "interpolate_bilinear_bf16",
                self.cv()
                    .bilinear_interpolate_nchw_bf16
                    .ok_or_else(|| Self::missing_sym("interpolate_bilinear_bf16"))?,
            ),
            crate::tensor::DType::Fp16 => (
                "interpolate_bilinear_f16",
                self.cv()
                    .bilinear_interpolate_nchw_f16
                    .ok_or_else(|| Self::missing_sym("interpolate_bilinear_f16"))?,
            ),
            crate::tensor::DType::F32 => (
                "interpolate_bilinear_f32",
                self.cv()
                    .bilinear_interpolate_nchw_f32
                    .ok_or_else(|| Self::missing_sym("interpolate_bilinear_f32"))?,
            ),
            other => {
                return Err(Error::Unsupported(format!(
                    "CUDA bilinear_interpolate_nchw requires BF16, FP16, or F32 (got {other})"
                )));
            }
        };
        // SAFETY: Caller supplies valid NCHW src/dst device buffers matching `dtype`.
        check_cu(name, unsafe {
            f(
                src as *const c_void,
                dst as *mut c_void,
                batch as c_int,
                channels as c_int,
                in_h as c_int,
                in_w as c_int,
                out_h as c_int,
                out_w as c_int,
                c_int::from(align_corners),
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bicubic_interpolate_nchw(
        &self,
        dtype: crate::tensor::DType,
        src: CuDevicePtr,
        dst: CuDevicePtr,
        batch: usize,
        channels: usize,
        in_h: usize,
        in_w: usize,
        out_h: usize,
        out_w: usize,
        align_corners: bool,
        stream: StreamHandle,
    ) -> Result<()> {
        let (name, f) = match dtype {
            crate::tensor::DType::Bf16 => (
                "interpolate_bicubic_bf16",
                self.cv()
                    .bicubic_interpolate_nchw_bf16
                    .ok_or_else(|| Self::missing_sym("interpolate_bicubic_bf16"))?,
            ),
            crate::tensor::DType::Fp16 => (
                "interpolate_bicubic_f16",
                self.cv()
                    .bicubic_interpolate_nchw_f16
                    .ok_or_else(|| Self::missing_sym("interpolate_bicubic_f16"))?,
            ),
            crate::tensor::DType::F32 => (
                "interpolate_bicubic_f32",
                self.cv()
                    .bicubic_interpolate_nchw_f32
                    .ok_or_else(|| Self::missing_sym("interpolate_bicubic_f32"))?,
            ),
            other => {
                return Err(Error::Unsupported(format!(
                    "CUDA bicubic_interpolate_nchw requires BF16, FP16, or F32 (got {other})"
                )));
            }
        };
        // SAFETY: Caller supplies valid NCHW src/dst device buffers matching `dtype`.
        check_cu(name, unsafe {
            f(
                src as *const c_void,
                dst as *mut c_void,
                batch as c_int,
                channels as c_int,
                in_h as c_int,
                in_w as c_int,
                out_h as c_int,
                out_w as c_int,
                c_int::from(align_corners),
                stream.raw(),
            )
        })
    }

    pub fn nchw_to_rgb8(
        &self,
        dtype: crate::tensor::DType,
        src: CuDevicePtr,
        dst: CuDevicePtr,
        batch: usize,
        hw: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        let (name, f) = match dtype {
            crate::tensor::DType::Bf16 => (
                "nchw_to_rgb8_bf16",
                self.cv()
                    .nchw_to_rgb8_bf16
                    .ok_or_else(|| Self::missing_sym("nchw_to_rgb8_bf16"))?,
            ),
            crate::tensor::DType::Fp16 => (
                "nchw_to_rgb8_f16",
                self.cv()
                    .nchw_to_rgb8_f16
                    .ok_or_else(|| Self::missing_sym("nchw_to_rgb8_f16"))?,
            ),
            crate::tensor::DType::F32 => (
                "nchw_to_rgb8_f32",
                self.cv()
                    .nchw_to_rgb8_f32
                    .ok_or_else(|| Self::missing_sym("nchw_to_rgb8_f32"))?,
            ),
            other => {
                return Err(Error::Unsupported(format!(
                    "CUDA nchw_to_rgb8 requires BF16, FP16, or F32 (got {other})"
                )));
            }
        };
        // SAFETY: Caller supplies valid NCHW `[batch, 3, hw]` src and `[batch, hw, 3]` U8 dst buffers.
        check_cu(name, unsafe {
            f(
                src as *const c_void,
                dst as *mut c_void,
                batch as c_int,
                hw as i64,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mul_spatial_gate_nchw(
        &self,
        dtype: crate::tensor::DType,
        x: CuDevicePtr,
        gate: CuDevicePtr,
        out: CuDevicePtr,
        batch: usize,
        channels: usize,
        hw: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        let (name, f) = match dtype {
            crate::tensor::DType::Bf16 => (
                "spatial_gate_bf16",
                self.cv()
                    .mul_spatial_gate_nchw_bf16
                    .ok_or_else(|| Self::missing_sym("spatial_gate_bf16"))?,
            ),
            crate::tensor::DType::Fp16 => (
                "spatial_gate_f16",
                self.cv()
                    .mul_spatial_gate_nchw_f16
                    .ok_or_else(|| Self::missing_sym("spatial_gate_f16"))?,
            ),
            crate::tensor::DType::F32 => (
                "spatial_gate_f32",
                self.cv()
                    .mul_spatial_gate_nchw_f32
                    .ok_or_else(|| Self::missing_sym("spatial_gate_f32"))?,
            ),
            other => {
                return Err(Error::Unsupported(format!(
                    "CUDA mul_spatial_gate_nchw requires BF16, FP16, or F32 (got {other})"
                )));
            }
        };
        // SAFETY: Caller supplies valid `[batch, channels, hw]` and `[batch, 1, hw]` buffers.
        check_cu(name, unsafe {
            f(
                x as *const c_void,
                gate as *const c_void,
                out as *mut c_void,
                batch as c_int,
                channels as c_int,
                hw as i64,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn adaptive_avg_pool2d_1x1(
        &self,
        dtype: crate::tensor::DType,
        x: CuDevicePtr,
        out: CuDevicePtr,
        batch: usize,
        channels: usize,
        hw: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        let (name, f) = match dtype {
            crate::tensor::DType::Bf16 => (
                "global_avg_pool2d_bf16",
                self.cv()
                    .adaptive_avg_pool2d_1x1_bf16
                    .ok_or_else(|| Self::missing_sym("global_avg_pool2d_bf16"))?,
            ),
            crate::tensor::DType::Fp16 => (
                "global_avg_pool2d_f16",
                self.cv()
                    .adaptive_avg_pool2d_1x1_f16
                    .ok_or_else(|| Self::missing_sym("global_avg_pool2d_f16"))?,
            ),
            crate::tensor::DType::F32 => (
                "global_avg_pool2d_f32",
                self.cv()
                    .adaptive_avg_pool2d_1x1_f32
                    .ok_or_else(|| Self::missing_sym("global_avg_pool2d_f32"))?,
            ),
            other => {
                return Err(Error::Unsupported(format!(
                    "CUDA adaptive_avg_pool2d_1x1 requires BF16, FP16, or F32 (got {other})"
                )));
            }
        };
        // SAFETY: Caller supplies valid `[batch, channels, hw]` and `[batch, channels, 1, 1]` buffers.
        check_cu(name, unsafe {
            f(
                x as *const c_void,
                out as *mut c_void,
                batch as c_int,
                channels as c_int,
                hw as i64,
                stream.raw(),
            )
        })
    }

    pub fn mul_elementwise(
        &self,
        dtype: crate::tensor::DType,
        a: CuDevicePtr,
        b: CuDevicePtr,
        out: CuDevicePtr,
        count: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        let (name, f) = match dtype {
            crate::tensor::DType::Bf16 => (
                "mul_bf16",
                self.cv()
                    .mul_bf16
                    .ok_or_else(|| Self::missing_sym("mul_bf16"))?,
            ),
            crate::tensor::DType::Fp16 => (
                "mul_f16",
                self.cv()
                    .mul_f16
                    .ok_or_else(|| Self::missing_sym("mul_f16"))?,
            ),
            crate::tensor::DType::F32 => (
                "mul_f32",
                self.cv()
                    .mul_f32
                    .ok_or_else(|| Self::missing_sym("mul_f32"))?,
            ),
            other => {
                return Err(Error::Unsupported(format!(
                    "CUDA mul requires BF16, FP16, or F32 (got {other})"
                )));
            }
        };
        // SAFETY: Caller supplies valid buffers of `count` elements matching `dtype`.
        check_cu(name, unsafe {
            f(a as *const c_void, b as *const c_void, out as *mut c_void, count as i64, stream.raw())
        })
    }

    pub fn l2_normalize_rows_f32(
        &self,
        src: CuDevicePtr,
        dst: CuDevicePtr,
        rows: usize,
        cols: usize,
        eps: f32,
        stream: StreamHandle,
    ) -> Result<()> {
        let f = self
            .cv()
            .l2_normalize_rows_f32
            .ok_or_else(|| Self::missing_sym("l2_normalize_f32"))?;
        // SAFETY: Caller supplies valid F32 device buffers of `[rows, cols]`.
        check_cu("l2_normalize_f32", unsafe {
            f(src as *const c_void, dst as *mut c_void, rows as i64, cols as c_int, eps, stream.raw())
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn scale_softmax_rows_f32(
        &self,
        x: CuDevicePtr,
        scales: Option<CuDevicePtr>,
        batch: usize,
        num_heads: usize,
        rows_per_head: usize,
        cols: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        let f = self
            .cv()
            .scale_softmax_rows_f32
            .ok_or_else(|| Self::missing_sym("scaled_softmax_f32"))?;
        let s_ptr = scales.map_or(std::ptr::null(), |p| p as *const f32);
        // SAFETY: Caller supplies valid F32 `[batch, num_heads, rows_per_head, cols]` and optional `[num_heads]` scales.
        check_cu("scaled_softmax_f32", unsafe {
            f(
                x as *mut c_void,
                s_ptr,
                batch as c_int,
                num_heads as c_int,
                rows_per_head as c_int,
                cols as c_int,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn aim_gate_fuse_f32(
        &self,
        attened_blc: CuDevicePtr,
        conv_nchw: CuDevicePtr,
        c_map: CuDevicePtr,
        s_map: CuDevicePtr,
        out_blc: CuDevicePtr,
        batch: usize,
        channels: usize,
        hw: usize,
        swapped: bool,
        stream: StreamHandle,
    ) -> Result<()> {
        let f = self
            .cv()
            .aim_gate_fuse_f32
            .ok_or_else(|| Self::missing_sym("dat2_aim_gate_f32"))?;
        // SAFETY: Caller supplies valid F32 device buffers sized for DAT2 AIM fusion.
        check_cu("dat2_aim_gate_f32", unsafe {
            f(
                attened_blc as *const c_void,
                conv_nchw as *const c_void,
                c_map as *const c_void,
                s_map as *const c_void,
                out_blc as *mut c_void,
                batch as c_int,
                channels as c_int,
                hw as i64,
                c_int::from(swapped),
                stream.raw(),
            )
        })
    }
}

/// Minimum `(im2col_bytes, conv_out_bytes)` scratch sizes required by
/// [`StrassenConvVaeOps::conv2d_f32`] / `deform_conv2d(F32)` for at least one output row strip.
pub(crate) fn conv2d_f32_im2col_min_scratch_bytes(
    batch: usize,
    c_in: usize,
    c_out: usize,
    k_h: usize,
    k_w: usize,
    w_out: usize,
) -> Result<(usize, usize)> {
    let k_dim = c_in
        .checked_mul(k_h)
        .and_then(|v| v.checked_mul(k_w))
        .ok_or_else(|| Error::Kernel("conv2d_f32 k_dim overflow".into()))?;
    let min_col = batch
        .checked_mul(w_out)
        .and_then(|v| v.checked_mul(k_dim))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| Error::Kernel("conv2d_f32 im2col row size overflow".into()))?;
    let min_out = batch
        .checked_mul(w_out)
        .and_then(|v| v.checked_mul(c_out))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| Error::Kernel("conv2d_f32 output row size overflow".into()))?;
    Ok((min_col, min_out))
}

const CONV_SUBBUF_ALIGN: usize = 256;

#[inline]
fn align_up_conv_subbuf(n: usize) -> Option<usize> {
    n.checked_add(CONV_SUBBUF_ALIGN - 1)
        .map(|v| v & !(CONV_SUBBUF_ALIGN - 1))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Conv2dIm2ColPlan {
    k_dim: usize,
    k_pad: usize,
    n_pad: usize,
    w_pad_bytes: usize,
    raw_col_offset: usize,
    pad_col_offset: usize,
    packed_out_offset: usize,
    strip_cap: usize,
}

/// Minimum `(im2col_bytes, conv_out_bytes)` scratch sizes required by
/// [`StrassenConvVaeOps::conv2d_bf16`] for at least one output row strip, including 8-aligned
/// zero-padding sub-buffers when `c_in * k_h * k_w` or `c_out` is not a multiple of 8 (e.g.
/// `encoder.conv_in` with `K = 27` or `decoder.conv_out` with `N = 3`).
pub(crate) fn conv2d_im2col_min_scratch_bytes(
    batch: usize,
    c_in: usize,
    c_out: usize,
    k_h: usize,
    k_w: usize,
    w_out: usize,
) -> Result<(usize, usize)> {
    let k_dim = c_in
        .checked_mul(k_h)
        .and_then(|v| v.checked_mul(k_w))
        .ok_or_else(|| Error::Kernel("conv2d k_dim overflow".into()))?;
    let k_pad = k_dim.next_multiple_of(8);
    let n_pad = c_out.next_multiple_of(8);
    let raw_col_row = batch
        .checked_mul(w_out)
        .and_then(|v| v.checked_mul(k_dim))
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| Error::Kernel("conv2d im2col row size overflow".into()))?;
    let pad_col_row = batch
        .checked_mul(w_out)
        .and_then(|v| v.checked_mul(k_pad))
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| Error::Kernel("conv2d padded im2col row size overflow".into()))?;
    let packed_out_row = batch
        .checked_mul(w_out)
        .and_then(|v| v.checked_mul(c_out))
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| Error::Kernel("conv2d output row size overflow".into()))?;
    let pad_out_row = batch
        .checked_mul(w_out)
        .and_then(|v| v.checked_mul(n_pad))
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| Error::Kernel("conv2d padded output row size overflow".into()))?;

    let needs_k_pad = k_pad != k_dim;
    let needs_n_pad = n_pad != c_out;
    let min_col = if needs_k_pad || needs_n_pad {
        let w_pad_bytes = n_pad
            .checked_mul(k_pad)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| Error::Kernel("conv2d padded weight size overflow".into()))?;
        let w_pad_aligned = align_up_conv_subbuf(w_pad_bytes)
            .ok_or_else(|| Error::Kernel("conv2d padded weight align overflow".into()))?;
        if needs_k_pad {
            w_pad_aligned
                .checked_add(raw_col_row)
                .and_then(|v| v.checked_add(pad_col_row))
                .and_then(|v| v.checked_add(CONV_SUBBUF_ALIGN))
                .ok_or_else(|| Error::Kernel("conv2d padded im2col scratch overflow".into()))?
        } else {
            w_pad_aligned
                .checked_add(raw_col_row)
                .ok_or_else(|| Error::Kernel("conv2d im2col scratch overflow".into()))?
        }
    } else {
        raw_col_row
    };
    let min_out = if needs_n_pad {
        pad_out_row
            .checked_add(packed_out_row)
            .and_then(|v| v.checked_add(CONV_SUBBUF_ALIGN))
            .ok_or_else(|| Error::Kernel("conv2d padded output scratch overflow".into()))?
    } else {
        packed_out_row
    };
    Ok((min_col, min_out))
}

#[allow(clippy::too_many_arguments)]
fn plan_conv2d_im2col_fallback(
    batch: usize,
    c_in: usize,
    c_out: usize,
    k_h: usize,
    k_w: usize,
    h_out: usize,
    w_out: usize,
    im2col_bytes: usize,
    conv_out_bytes: usize,
) -> Result<Conv2dIm2ColPlan> {
    let k_dim = c_in
        .checked_mul(k_h)
        .and_then(|v| v.checked_mul(k_w))
        .ok_or_else(|| Error::Kernel("conv2d k_dim overflow".into()))?;
    let k_pad = k_dim.next_multiple_of(8);
    let n_pad = c_out.next_multiple_of(8);
    let raw_col_row = batch
        .checked_mul(w_out)
        .and_then(|v| v.checked_mul(k_dim))
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| Error::Kernel("conv2d im2col row size overflow".into()))?;
    let pad_col_row = batch
        .checked_mul(w_out)
        .and_then(|v| v.checked_mul(k_pad))
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| Error::Kernel("conv2d padded im2col row size overflow".into()))?;
    let packed_out_row = batch
        .checked_mul(w_out)
        .and_then(|v| v.checked_mul(c_out))
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| Error::Kernel("conv2d output row size overflow".into()))?;
    let pad_out_row = batch
        .checked_mul(w_out)
        .and_then(|v| v.checked_mul(n_pad))
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| Error::Kernel("conv2d padded output row size overflow".into()))?;

    let needs_k_pad = k_pad != k_dim;
    let needs_n_pad = n_pad != c_out;

    if !needs_k_pad && !needs_n_pad {
        let max_by_col = im2col_bytes / raw_col_row.max(1);
        let max_by_out = conv_out_bytes / packed_out_row.max(1);
        let strip_cap = max_by_col.min(max_by_out).min(h_out.max(1));
        if strip_cap == 0 {
            return Err(Error::Kernel(format!(
                "conv2d scratch too small for (B={batch}, Cin={c_in}, Cout={c_out}, Hout={h_out}, Wout={w_out}, K={k_h}x{k_w}): need col>={raw_col_row} B (have {im2col_bytes}), out>={packed_out_row} B (have {conv_out_bytes})"
            )));
        }
        return Ok(Conv2dIm2ColPlan {
            k_dim,
            k_pad,
            n_pad,
            w_pad_bytes: 0,
            raw_col_offset: 0,
            pad_col_offset: 0,
            packed_out_offset: 0,
            strip_cap,
        });
    }

    let w_pad_bytes = n_pad
        .checked_mul(k_pad)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| Error::Kernel("conv2d padded weight size overflow".into()))?;
    let w_pad_aligned = align_up_conv_subbuf(w_pad_bytes)
        .ok_or_else(|| Error::Kernel("conv2d padded weight align overflow".into()))?;
    let rem_im2col = im2col_bytes.saturating_sub(w_pad_aligned);
    let max_by_col = if needs_k_pad {
        rem_im2col.saturating_sub(CONV_SUBBUF_ALIGN) / raw_col_row.saturating_add(pad_col_row).max(1)
    } else {
        rem_im2col / raw_col_row.max(1)
    };
    let max_by_out = if needs_n_pad {
        conv_out_bytes.saturating_sub(CONV_SUBBUF_ALIGN)
            / pad_out_row.saturating_add(packed_out_row).max(1)
    } else {
        conv_out_bytes / packed_out_row.max(1)
    };
    let strip_cap = max_by_col.min(max_by_out).min(h_out.max(1));
    if strip_cap == 0 {
        let (min_col, min_out) =
            conv2d_im2col_min_scratch_bytes(batch, c_in, c_out, k_h, k_w, w_out)?;
        return Err(Error::Kernel(format!(
            "conv2d padded scratch too small for (B={batch}, Cin={c_in}, Cout={c_out}, Hout={h_out}, Wout={w_out}, K={k_h}x{k_w}, Kpad={k_pad}, Npad={n_pad}): need col>={min_col} B (have {im2col_bytes}), out>={min_out} B (have {conv_out_bytes})"
        )));
    }

    let raw_col_offset = w_pad_aligned;
    let pad_col_offset = if needs_k_pad {
        raw_col_offset
            .checked_add(
                align_up_conv_subbuf(strip_cap * raw_col_row)
                    .ok_or_else(|| Error::Kernel("conv2d pad_col_offset overflow".into()))?,
            )
            .ok_or_else(|| Error::Kernel("conv2d pad_col_offset overflow".into()))?
    } else {
        raw_col_offset
    };
    let packed_out_offset = if needs_n_pad {
        align_up_conv_subbuf(strip_cap * pad_out_row)
            .ok_or_else(|| Error::Kernel("conv2d packed_out_offset overflow".into()))?
    } else {
        0
    };

    Ok(Conv2dIm2ColPlan {
        k_dim,
        k_pad,
        n_pad,
        w_pad_bytes,
        raw_col_offset,
        pad_col_offset,
        packed_out_offset,
        strip_cap,
    })
}

// ============================================================================
// Sidecar-delegated cuDNN 9 GQA & Biased Composite Flash SDPA (`cr-360`)
// ============================================================================
//
// Single cuDNN loader, single per-device `cudnnHandle_t`, and single bounded
// execution-plan LRU cache live in `crates/strassen/csrc/strassen_cudnn.cu`
// (`strassen_cudnn_sdpa_{bf16,f16}_ex`). Rust performs alignment validation and
// distinguishes genuinely unsupported shapes (`cudaErrorNotSupported` /
// `cudaErrorInvalidValue` -> `Ok(false)`) from transient workspace/execution
// failures (`cudaErrorMemoryAllocation` / `cudaErrorUnknown` -> `Err(...)`)
// without maintaining a second divergent status cache (ST-3).

/// Optional additive attention logit bias descriptor for cuDNN 9 Composite Flash SDPA
/// (`[bb, hb, qb, sk]` contiguous tensor in `F32` or `BF16`, broadcast across `[B, H_q, S_q, S_k]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct CudnnSdpaBiasKey {
    pub dims: [i32; 4],
    pub is_f32: bool,
}

/// Required byte alignment for a cuDNN 9 SDPA additive `row_bias` tensor of inner dimension
/// `seq_k`: 16 bytes whenever a row's byte length is a multiple of 16, else element-size aligned.
#[inline]
pub(crate) const fn cudnn_sdpa_bias_required_alignment(seq_k: i32, is_f32: bool) -> u64 {
    let elem_bytes = if is_f32 { 4u64 } else { 2u64 };
    if seq_k > 0 && ((seq_k as u64) * elem_bytes).is_multiple_of(16) {
        16
    } else {
        elem_bytes
    }
}

/// Validate 16-byte pointer alignment and 8-BF16-element stride alignment required by cuDNN 9 GQA SDPA.
#[inline]
pub(crate) fn validate_cudnn_gqa_alignment(
    q: CuDevicePtr,
    k: CuDevicePtr,
    v: CuDevicePtr,
    out: CuDevicePtr,
    q_batch_stride: i64,
    q_seq_stride: i64,
    k_batch_stride: i64,
    k_seq_stride: i64,
    v_batch_stride: i64,
    v_seq_stride: i64,
    o_batch_stride: i64,
    o_seq_stride: i64,
) -> bool {
    if q == 0 || k == 0 || v == 0 || out == 0 {
        return false;
    }
    if ((q | k | v | out) & 15) != 0 {
        return false;
    }
    if q_seq_stride <= 0 || k_seq_stride <= 0 || v_seq_stride <= 0 || o_seq_stride <= 0 {
        return false;
    }
    if q_batch_stride < 0 || k_batch_stride < 0 || v_batch_stride < 0 || o_batch_stride < 0 {
        return false;
    }
    ((q_seq_stride
        | k_seq_stride
        | v_seq_stride
        | o_seq_stride
        | q_batch_stride
        | k_batch_stride
        | v_batch_stride
        | o_batch_stride)
        & 7)
        == 0
}

impl StrassenKernelOps {
    /// Execute native cuDNN 9 GQA BF16 Flash SDPA (`H_q != H_kv`, `H_q % H_kv == 0`) through the
    /// sidecar's single cuDNN handle (`cudnn_sdpa_bf16_ex`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_cudnn_gqa_sdpa_bf16(
        &self,
        device: CuDevice,
        q: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        out: CuDevicePtr,
        batch: i32,
        h_q: i32,
        h_kv: i32,
        seq_q: i32,
        seq_k: i32,
        head_dim: i32,
        q_batch_stride: i64,
        q_seq_stride: i64,
        k_batch_stride: i64,
        k_seq_stride: i64,
        v_batch_stride: i64,
        v_seq_stride: i64,
        o_batch_stride: i64,
        o_seq_stride: i64,
        scale: f32,
        causal: bool,
        capturing: bool,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<bool> {
        self.try_cudnn_sdpa_bf16_ex(
            device,
            q,
            k,
            v,
            out,
            batch,
            h_q,
            h_kv,
            seq_q,
            seq_k,
            head_dim,
            q_batch_stride,
            q_seq_stride,
            k_batch_stride,
            k_seq_stride,
            v_batch_stride,
            v_seq_stride,
            o_batch_stride,
            o_seq_stride,
            scale,
            causal,
            None,
            capturing,
            workspace,
            stream,
        )
    }

    /// Execute native cuDNN 9 GQA FP16 Flash SDPA (`H_q != H_kv`, `H_q % H_kv == 0`) through the
    /// sidecar's single cuDNN handle (`cudnn_sdpa_f16_ex`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_cudnn_gqa_sdpa_f16(
        &self,
        device: CuDevice,
        q: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        out: CuDevicePtr,
        batch: i32,
        h_q: i32,
        h_kv: i32,
        seq_q: i32,
        seq_k: i32,
        head_dim: i32,
        q_batch_stride: i64,
        q_seq_stride: i64,
        k_batch_stride: i64,
        k_seq_stride: i64,
        v_batch_stride: i64,
        v_seq_stride: i64,
        o_batch_stride: i64,
        o_seq_stride: i64,
        scale: f32,
        causal: bool,
        capturing: bool,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<bool> {
        self.try_cudnn_sdpa_f16_ex(
            device,
            q,
            k,
            v,
            out,
            batch,
            h_q,
            h_kv,
            seq_q,
            seq_k,
            head_dim,
            q_batch_stride,
            q_seq_stride,
            k_batch_stride,
            k_seq_stride,
            v_batch_stride,
            v_seq_stride,
            o_batch_stride,
            o_seq_stride,
            scale,
            causal,
            None,
            capturing,
            workspace,
            stream,
        )
    }

    /// Execute native cuDNN 9 Composite Flash SDPA (`H_q == H_kv` MHA or `H_q % H_kv == 0` GQA)
    /// in FP16 with optional additive logit `row_bias` (`[bb, hb, qb, sk]` in `F32` or `FP16`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_cudnn_sdpa_f16_ex(
        &self,
        device: CuDevice,
        q: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        out: CuDevicePtr,
        batch: i32,
        h_q: i32,
        h_kv: i32,
        seq_q: i32,
        seq_k: i32,
        head_dim: i32,
        q_batch_stride: i64,
        q_seq_stride: i64,
        k_batch_stride: i64,
        k_seq_stride: i64,
        v_batch_stride: i64,
        v_seq_stride: i64,
        o_batch_stride: i64,
        o_seq_stride: i64,
        scale: f32,
        causal: bool,
        bias: Option<(CuDevicePtr, CudnnSdpaBiasKey)>,
        capturing: bool,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<bool> {
        self.try_cudnn_sdpa_ex_impl(
            true,
            device,
            q,
            k,
            v,
            out,
            batch,
            h_q,
            h_kv,
            seq_q,
            seq_k,
            head_dim,
            q_batch_stride,
            q_seq_stride,
            k_batch_stride,
            k_seq_stride,
            v_batch_stride,
            v_seq_stride,
            o_batch_stride,
            o_seq_stride,
            scale,
            causal,
            bias,
            capturing,
            workspace,
            stream,
        )
    }

    /// Execute native cuDNN 9 Composite Flash SDPA (`H_q == H_kv` MHA or `H_q % H_kv == 0` GQA)
    /// with optional additive logit `row_bias` (`[bb, hb, qb, sk]` in `F32` or `BF16`) and
    /// optional causal masking via the sidecar's single cuDNN loader & handle (`cr-360`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_cudnn_sdpa_bf16_ex(
        &self,
        device: CuDevice,
        q: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        out: CuDevicePtr,
        batch: i32,
        h_q: i32,
        h_kv: i32,
        seq_q: i32,
        seq_k: i32,
        head_dim: i32,
        q_batch_stride: i64,
        q_seq_stride: i64,
        k_batch_stride: i64,
        k_seq_stride: i64,
        v_batch_stride: i64,
        v_seq_stride: i64,
        o_batch_stride: i64,
        o_seq_stride: i64,
        scale: f32,
        causal: bool,
        bias: Option<(CuDevicePtr, CudnnSdpaBiasKey)>,
        capturing: bool,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<bool> {
        self.try_cudnn_sdpa_ex_impl(
            false,
            device,
            q,
            k,
            v,
            out,
            batch,
            h_q,
            h_kv,
            seq_q,
            seq_k,
            head_dim,
            q_batch_stride,
            q_seq_stride,
            k_batch_stride,
            k_seq_stride,
            v_batch_stride,
            v_seq_stride,
            o_batch_stride,
            o_seq_stride,
            scale,
            causal,
            bias,
            capturing,
            workspace,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_cudnn_sdpa_ex_impl(
        &self,
        is_f16: bool,
        device: CuDevice,
        q: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        out: CuDevicePtr,
        batch: i32,
        h_q: i32,
        h_kv: i32,
        seq_q: i32,
        seq_k: i32,
        head_dim: i32,
        q_batch_stride: i64,
        q_seq_stride: i64,
        k_batch_stride: i64,
        k_seq_stride: i64,
        v_batch_stride: i64,
        v_seq_stride: i64,
        o_batch_stride: i64,
        o_seq_stride: i64,
        scale: f32,
        causal: bool,
        bias: Option<(CuDevicePtr, CudnnSdpaBiasKey)>,
        capturing: bool,
        workspace: &DeviceBuf,
        stream: StreamHandle,
    ) -> Result<bool> {
        if batch <= 0
            || h_q <= 0
            || h_kv <= 0
            || h_q % h_kv != 0
            || seq_q <= 0
            || seq_k <= 0
            || head_dim <= 0
            || (causal && seq_q > seq_k)
        {
            return Ok(false);
        }
        if let Some((b_ptr, b_key)) = bias {
            let req_align = cudnn_sdpa_bias_required_alignment(b_key.dims[3], b_key.is_f32);
            if b_ptr == 0 || !b_ptr.is_multiple_of(req_align) || b_key.dims[3] != seq_k {
                return Ok(false);
            }
        }
        if !validate_cudnn_gqa_alignment(
            q,
            k,
            v,
            out,
            q_batch_stride,
            q_seq_stride,
            k_batch_stride,
            k_seq_stride,
            v_batch_stride,
            v_seq_stride,
            o_batch_stride,
            o_seq_stride,
        ) {
            return Ok(false);
        }
        let Some(cudnn) = self.sidecar.cudnn() else {
            return Ok(false);
        };
        let Some(sdpa_ex_fn) = (if is_f16 {
            cudnn.sdpa_f16_ex
        } else {
            cudnn.sdpa_bf16_ex
        }) else {
            return Ok(false);
        };

        let (bias_ptr, bias_b, bias_h, bias_q, bias_k, bias_is_f32) = match bias {
            Some((ptr, b_key)) => (
                ptr as *const c_void,
                b_key.dims[0] as c_int,
                b_key.dims[1] as c_int,
                b_key.dims[2] as c_int,
                b_key.dims[3] as c_int,
                c_int::from(b_key.is_f32),
            ),
            None => (std::ptr::null(), 0, 0, 0, 0, 0),
        };

        const CUDA_ERROR_INVALID_VALUE: c_int = 1;
        const CUDA_ERROR_NOT_SUPPORTED: c_int = 801;

        // Plan & query the exact workspace bytes for this complete SDPA descriptor (GQA,
        // explicit batch/seq strides, causal, bias shape & dtype) before launching.
        let desc = StrassenCudnnSdpaDesc {
            dtype: if is_f16 {
                StrassenCudnnSdpaDesc::DTYPE_F16
            } else {
                StrassenCudnnSdpaDesc::DTYPE_BF16
            },
            batch,
            h_q,
            h_kv,
            seq_q,
            seq_k,
            head_dim,
            causal: i32::from(causal),
            q_batch_stride,
            q_seq_stride,
            k_batch_stride,
            k_seq_stride,
            v_batch_stride,
            v_seq_stride,
            o_batch_stride,
            o_seq_stride,
            has_bias: i32::from(bias.is_some()),
            bias_b,
            bias_h,
            bias_q,
            bias_k,
            bias_is_f32,
        };
        let mut needed_ws: usize = 0;
        // SAFETY: `desc` and `needed_ws` are valid stack values for the duration of the call;
        // `cudnn.sdpa_prepare_desc` performs zero GPU allocations and returns exact workspace bytes.
        let prep_rc = unsafe { (cudnn.sdpa_prepare_desc)(&desc, &mut needed_ws) };
        match prep_rc {
            0 => {}
            CUDA_ERROR_NOT_SUPPORTED | CUDA_ERROR_INVALID_VALUE => return Ok(false),
            _ => {
                check_cu("cudnn_sdpa_prepare_desc", prep_rc)?;
                unreachable!("check_cu returns Err for nonzero rc")
            }
        }

        // Use caller's workspace when large enough; otherwise allocate an exact lane-scoped
        // `varena::GpuMemoryManager` persistent scratch buffer (never relying on an assumed 32 MiB cuBLAS buffer).
        let stream_u64 = stream.raw() as u64;
        let (ws_ptr, ws_bytes, temp_ws_guard): (*mut c_void, usize, Option<TransientCudnnScratch>) =
            if needed_ws <= workspace.bytes() {
                (workspace.ptr() as *mut c_void, workspace.bytes(), None)
            } else if capturing {
                return Ok(false);
            } else {
                let guard = TransientCudnnScratch::alloc(device, needed_ws, stream_u64)?;
                let ptr = guard.ptr as *mut c_void;
                let bytes = guard.bytes;
                (ptr, bytes, Some(guard))
            };

        // SAFETY: All device pointers, strides, optional bias, exact-sized workspace, and stream
        // have been validated above and are live for the duration of the sidecar call.
        let rc = unsafe {
            sdpa_ex_fn(
                q as *const c_void,
                k as *const c_void,
                v as *const c_void,
                out as *mut c_void,
                batch as c_int,
                h_q as c_int,
                h_kv as c_int,
                seq_q as c_int,
                seq_k as c_int,
                head_dim as c_int,
                q_batch_stride,
                q_seq_stride,
                k_batch_stride,
                k_seq_stride,
                v_batch_stride,
                v_seq_stride,
                o_batch_stride,
                o_seq_stride,
                scale,
                c_int::from(causal),
                bias_ptr,
                bias_b,
                bias_h,
                bias_q,
                bias_k,
                bias_is_f32,
                ws_ptr,
                ws_bytes,
                stream.raw(),
            )
        };
        drop(temp_ws_guard);
        match rc {
            0 => {
                crate::v1::telemetry::inc_attn_cudnn9_gqa();
                Ok(true)
            }
            CUDA_ERROR_NOT_SUPPORTED | CUDA_ERROR_INVALID_VALUE => Ok(false),
            _ => {
                let op_name = if is_f16 {
                    "strassen_cudnn_sdpa_f16_ex"
                } else {
                    "strassen_cudnn_sdpa_bf16_ex"
                };
                check_cu(op_name, rc)?;
                unreachable!("check_cu returns Err for nonzero rc")
            }
        }
    }

    // ========================================================================
    // Vendored MIT `ggml-cuda` LLM kernel launchers (`cr-401` M2A)
    // ========================================================================

    /// Whether the loaded sidecar exports the full vendored `ggml-cuda` LLM bundle.
    #[inline]
    pub fn has_ggml(&self) -> bool {
        self.sidecar.has_ggml()
    }

    #[inline]
    fn require_ggml(&self) -> Result<&StrassenGgmlBundle> {
        self.sidecar
            .ggml()
            .ok_or_else(|| Error::Unsupported("loaded sidecar does not export ggml-cuda LLM kernels; rebuild sidecar".into()))
    }

    /// Quantize FP32/BF16 activations into padded `block_q8_1` layout for `ggml_mmvq`.
    #[allow(clippy::too_many_arguments)]
    pub fn ggml_quantize_q8_1(
        &self,
        x: CuDevicePtr,
        x_type: i32,
        vy: CuDevicePtr,
        ne00: i64,
        s01: i64,
        s02: i64,
        s03: i64,
        ne0_padded: i64,
        ne1: i64,
        ne2: i64,
        ne3: i64,
        stream: StreamHandle,
    ) -> Result<()> {
        let g = self.require_ggml()?;
        // SAFETY: Caller supplies valid device buffers matching `x` (`x_type`) and padded `vy` (`block_q8_1`).
        check_cu("strassen_ggml_quantize_q8_1", unsafe {
            (g.quantize_q8_1)(
                x as *const c_void,
                x_type,
                vy as *mut c_void,
                ne00,
                s01,
                s02,
                s03,
                ne0_padded,
                ne1,
                ne2,
                ne3,
                stream.raw(),
            )
        })
    }

    /// Fused RMSNorm (`F32` input, `F32`/`F16`/`BF16` weight, optional `+1.0` zero-center offset)
    /// + padded `block_q8_1` activation quantization (+ optional FP32 normed output).
    #[allow(clippy::too_many_arguments)]
    pub fn ggml_rms_norm_q8_1(
        &self,
        x: CuDevicePtr,
        weight: Option<CuDevicePtr>,
        weight_dtype: i32,
        eps: f32,
        add_one_offset: bool,
        nrows: i32,
        ncols: i32,
        dst_q8_1: CuDevicePtr,
        dst_norm_opt: Option<CuDevicePtr>,
        stream: StreamHandle,
    ) -> Result<()> {
        let g = self.require_ggml()?;
        let weight_ptr = weight.map_or(std::ptr::null(), |p| p as *const c_void);
        let norm_ptr = dst_norm_opt.map_or(std::ptr::null_mut(), |p| p as *mut f32);
        // SAFETY: Caller supplies valid FP32 `x`, optional typed weight, padded `dst_q8_1`, and optional FP32 `dst_norm_opt`.
        check_cu("strassen_ggml_rms_norm_q8_1", unsafe {
            (g.rms_norm_q8_1)(
                x as *const f32,
                weight_ptr,
                weight_dtype,
                eps,
                i32::from(add_one_offset),
                nrows,
                ncols,
                dst_q8_1 as *mut c_void,
                norm_ptr,
                stream.raw(),
            )
        })
    }

    /// Fused in-place residual add (`hidden_inout += residual`) + RMSNorm (`F32`/`F16`/`BF16`
    /// weight, optional `+1.0` zero-center offset) + padded `block_q8_1` activation quantization
    /// (+ optional FP32 normed output) (`strassen_ggml_add_rms_norm_q8_1`, `cr-401` M2E).
    #[allow(clippy::too_many_arguments)]
    pub fn ggml_add_rms_norm_q8_1(
        &self,
        hidden_inout: CuDevicePtr,
        residual: CuDevicePtr,
        weight: Option<CuDevicePtr>,
        weight_dtype: i32,
        eps: f32,
        add_one_offset: bool,
        nrows: i32,
        ncols: i32,
        dst_q8_1: CuDevicePtr,
        dst_norm_opt: Option<CuDevicePtr>,
        stream: StreamHandle,
    ) -> Result<()> {
        let g = self.require_ggml()?;
        let weight_ptr = weight.map_or(std::ptr::null(), |p| p as *const c_void);
        let norm_ptr = dst_norm_opt.map_or(std::ptr::null_mut(), |p| p as *mut f32);
        // SAFETY: Caller supplies valid FP32 `hidden_inout` and `residual`, optional typed weight,
        // padded `dst_q8_1`, and optional FP32 `dst_norm_opt`.
        check_cu("strassen_ggml_add_rms_norm_q8_1", unsafe {
            (g.add_rms_norm_q8_1)(
                hidden_inout as *mut f32,
                residual as *const f32,
                weight_ptr,
                weight_dtype,
                eps,
                i32::from(add_one_offset),
                nrows,
                ncols,
                dst_q8_1 as *mut c_void,
                norm_ptr,
                stream.raw(),
            )
        })
    }

    /// Quantize FP32/BF16 activations into MMQ `block_q8_1_mmq` layout for prefill `ggml_mmq`.
    #[allow(clippy::too_many_arguments)]
    pub fn ggml_quantize_mmq_q8_1(
        &self,
        x: CuDevicePtr,
        x_type: i32,
        ids: Option<CuDevicePtr>,
        vy: CuDevicePtr,
        weight_type: i32,
        ne00: i64,
        s01: i64,
        s02: i64,
        s03: i64,
        ne0_padded: i64,
        ne1: i64,
        ne2: i64,
        ne3: i64,
        scatter_dedup: bool,
        n_expert_used: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let g = self.require_ggml()?;
        let ids_ptr = ids.map_or(std::ptr::null(), |p| p as *const i32);
        // SAFETY: Caller supplies valid device buffers for `x`, optional `ids`, and padded `vy`.
        check_cu("strassen_ggml_quantize_mmq_q8_1", unsafe {
            (g.quantize_mmq_q8_1)(
                x as *const c_void,
                x_type,
                ids_ptr,
                vy as *mut c_void,
                weight_type,
                ne00,
                s01,
                s02,
                s03,
                ne0_padded,
                ne1,
                ne2,
                ne3,
                i32::from(scatter_dedup),
                n_expert_used,
                stream.raw(),
            )
        })
    }

    /// Launch quantized matrix-vector multiply (`mmvq`) for dense decode or MoE `mul_mat_id`.
    pub fn ggml_mmvq(&self, params: &GgmlMmvqLaunch, stream: StreamHandle) -> Result<()> {
        let g = self.require_ggml()?;
        let desc = StrassenGgmlMmvqDesc {
            vx: params.vx as *const c_void,
            vy_q8_1: params.vy_q8_1 as *const c_void,
            ids: params.ids.map_or(std::ptr::null(), |p| p as *const i32),
            dst: params.dst as *mut f32,
            gate: params.gate.map_or(std::ptr::null(), |p| p as *const c_void),
            x_bias: params.x_bias.map_or(std::ptr::null(), |p| p as *const f32),
            gate_bias: params
                .gate_bias
                .map_or(std::ptr::null(), |p| p as *const f32),
            weight_type: params.weight_type,
            glu_op: params.glu_op,
            glu_limit: params.glu_limit,
            ncols_x: params.ncols_x,
            nrows_x: params.nrows_x,
            ncols_dst: params.ncols_dst,
            stride_row_x: params.stride_row_x,
            stride_col_y: params.stride_col_y,
            stride_col_dst: params.stride_col_dst,
            nchannels_x: params.nchannels_x,
            nchannels_y: params.nchannels_y,
            nchannels_dst: params.nchannels_dst,
            stride_channel_x: params.stride_channel_x,
            stride_channel_y: params.stride_channel_y,
            stride_channel_dst: params.stride_channel_dst,
            nsamples_x: params.nsamples_x,
            nsamples_dst: params.nsamples_dst,
            stride_sample_x: params.stride_sample_x,
            stride_sample_y: params.stride_sample_y,
            stride_sample_dst: params.stride_sample_dst,
            ids_stride: params.ids_stride,
        };
        // SAFETY: `desc` points to caller-validated device buffers matching its dimensions/strides.
        check_cu("strassen_ggml_mmvq", unsafe { (g.mmvq)(&desc, stream.raw()) })
    }

    /// Query required Stream-K fixup bytes, optimal tile width `j_best`, and activation tail padding
    /// for prefill `ggml_mmq`.
    #[allow(clippy::too_many_arguments)]
    pub fn ggml_mmq_workspace_bytes(
        &self,
        weight_type: i32,
        ncols_x: i32,
        nrows_x: i32,
        ncols_opt: i32,
        ntj_override: i32,
        nchannels_y: i32,
        nsamples_y: i32,
        has_fusion: bool,
    ) -> Result<GgmlMmqWorkspace> {
        let g = self.require_ggml()?;
        let mut fixup_bytes = 0usize;
        let mut j_best = 0i32;
        let mut src1_pad_bytes = 0usize;
        // SAFETY: Output pointers are valid stack references.
        check_cu("strassen_ggml_mmq_workspace_bytes", unsafe {
            (g.mmq_workspace_bytes)(
                weight_type,
                ncols_x,
                nrows_x,
                ncols_opt,
                ntj_override,
                nchannels_y,
                nsamples_y,
                i32::from(has_fusion),
                &mut fixup_bytes,
                &mut j_best,
                &mut src1_pad_bytes,
            )
        })?;
        Ok(GgmlMmqWorkspace {
            fixup_bytes,
            j_best,
            src1_pad_bytes,
        })
    }

    /// Launch quantized prefill GEMM (`mmq`) with caller-owned varena Stream-K fixup scratch.
    pub fn ggml_mmq(&self, params: &GgmlMmqLaunch, stream: StreamHandle) -> Result<()> {
        let g = self.require_ggml()?;
        let desc = StrassenGgmlMmqDesc {
            vx: params.vx as *const c_void,
            vy_mmq_q8_1: params.vy_mmq_q8_1 as *const c_void,
            ids_dst: params.ids_dst.map_or(std::ptr::null(), |p| p as *const i32),
            tile_spec: params
                .tile_spec
                .map_or(std::ptr::null(), |p| p as *const c_void),
            dst: params.dst as *mut f32,
            tmp_fixup: params
                .tmp_fixup
                .map_or(std::ptr::null_mut(), |p| p as *mut f32),
            gate: params.gate.map_or(std::ptr::null(), |p| p as *const c_void),
            tmp_fixup_bytes: params.tmp_fixup_bytes,
            weight_type: params.weight_type,
            glu_op: params.glu_op,
            glu_limit: params.glu_limit,
            ncols_x: params.ncols_x,
            nrows_x: params.nrows_x,
            ncols_dst: params.ncols_dst,
            stride_row_x: params.stride_row_x,
            ncols_y: params.ncols_y,
            nrows_dst: params.nrows_dst,
            nchannels_x: params.nchannels_x,
            nchannels_y: params.nchannels_y,
            stride_channel_x: params.stride_channel_x,
            stride_channel_y: params.stride_channel_y,
            stride_channel_dst: params.stride_channel_dst,
            nsamples_x: params.nsamples_x,
            nsamples_y: params.nsamples_y,
            stride_sample_x: params.stride_sample_x,
            stride_sample_y: params.stride_sample_y,
            stride_sample_dst: params.stride_sample_dst,
            ntj: params.ntj,
            j_best: params.j_best,
        };
        // SAFETY: `desc` points to caller-validated device buffers and workspace capacity.
        check_cu("strassen_ggml_mmq", unsafe { (g.mmq)(&desc, stream.raw()) })
    }

    /// Build MoE `mul_mat_id` tile plan (`ids_src1`, `ids_dst`, `tile_spec`) on device.
    #[allow(clippy::too_many_arguments)]
    pub fn ggml_mmid_plan(
        &self,
        ids: CuDevicePtr,
        ids_src1: CuDevicePtr,
        ids_dst: CuDevicePtr,
        tile_spec: CuDevicePtr,
        n_experts: i32,
        n_tokens: i32,
        n_expert_used: i32,
        nchannels_y: i32,
        tile_width: i32,
        si1: i32,
        sis1: i32,
        write_inverse: bool,
        dst: Option<CuDevicePtr>,
        nrows: i32,
        stride_channel_dst: i64,
        stride_col_dst: i64,
        stream: StreamHandle,
    ) -> Result<()> {
        let g = self.require_ggml()?;
        let dst_ptr = dst.map_or(std::ptr::null_mut(), |p| p as *mut f32);
        // SAFETY: Caller supplies valid device buffers matching `n_tokens * n_expert_used` and `ntj`.
        check_cu("strassen_ggml_mmid_plan", unsafe {
            (g.mmid_plan)(
                ids as *const i32,
                ids_src1 as *mut i32,
                ids_dst as *mut i32,
                tile_spec as *mut c_void,
                n_experts,
                n_tokens,
                n_expert_used,
                nchannels_y,
                tile_width,
                si1,
                sis1,
                i32::from(write_inverse),
                dst_ptr,
                nrows,
                stride_channel_dst,
                stride_col_dst,
                stream.raw(),
            )
        })
    }

    /// Update device `KV_max[]` (and optional causal FP16 mask) from device `d_seq_len[]`
    /// for whole-token CUDA graph capture of `fattn-vec`.
    #[allow(clippy::too_many_arguments)]
    pub fn ggml_set_kv_max(
        &self,
        d_seq_len: CuDevicePtr,
        kv_max_out: CuDevicePtr,
        mask_f16_out: Option<CuDevicePtr>,
        n_seqs: i32,
        ntiles_x: i32,
        n_q: i32,
        kv_capacity: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let g = self.require_ggml()?;
        let mask_ptr = mask_f16_out.map_or(std::ptr::null_mut(), |p| p as *mut c_void);
        // SAFETY: Caller supplies valid device buffers for `d_seq_len`, `kv_max_out`, and optional `mask_f16_out`.
        check_cu("strassen_ggml_set_kv_max", unsafe {
            (g.set_kv_max)(
                d_seq_len as *const i32,
                kv_max_out as *mut i32,
                mask_ptr,
                n_seqs,
                ntiles_x,
                n_q,
                kv_capacity,
                stream.raw(),
            )
        })
    }

    /// Graph-capturable device-indexed KV scatter supporting `F16`, `BF16`, `FP8 E4M3`, `Q8_0`,
    /// and `Q4_0` KV caches (plus sliding-window ring modulo when `is_ring == true`).
    #[allow(clippy::too_many_arguments)]
    pub fn ggml_kv_scatter(
        &self,
        k_src: CuDevicePtr,
        v_src: CuDevicePtr,
        d_pos: CuDevicePtr,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        kv_type: i32,
        n_seqs: i32,
        n_q: i32,
        n_head_kv: i32,
        head_dim: i32,
        kv_capacity: i32,
        is_ring: bool,
        stream: StreamHandle,
    ) -> Result<()> {
        let g = self.require_ggml()?;
        // SAFETY: Caller supplies valid device buffers for FP32 K/V inputs, I32 `d_pos`, and K/V caches.
        check_cu("strassen_ggml_kv_scatter", unsafe {
            (g.kv_scatter)(
                k_src as *const f32,
                v_src as *const f32,
                d_pos as *const i32,
                k_cache as *mut c_void,
                v_cache as *mut c_void,
                kv_type,
                n_seqs,
                n_q,
                n_head_kv,
                head_dim,
                kv_capacity,
                i32::from(is_ring),
                stream.raw(),
            )
        })
    }

    /// Graph-capturable Qwen4Exp QSA sparse indexer update + causal top-k FP16 mask builder.
    #[allow(clippy::too_many_arguments)]
    pub fn ggml_qsa_sparse_mask(
        &self,
        iq: Option<CuDevicePtr>,
        ik: CuDevicePtr,
        d_pos: CuDevicePtr,
        key_cache: CuDevicePtr,
        pooled_keys: CuDevicePtr,
        mask_f16_out: Option<CuDevicePtr>,
        m: i32,
        indexer_dim: i32,
        pool_size: i32,
        top_k_blocks: i32,
        kv_capacity: i32,
        stream: StreamHandle,
    ) -> Result<()> {
        let g = self.require_ggml()?;
        let iq_ptr = iq.map_or(std::ptr::null(), |p| p as *const f32);
        let mask_ptr = mask_f16_out.map_or(std::ptr::null_mut(), |p| p as *mut c_void);
        // SAFETY: Caller supplies valid device buffers matching `[m, indexer_dim]`, `[kv_capacity, indexer_dim]`, and optional FP16 mask.
        check_cu("strassen_ggml_qsa_sparse_mask", unsafe {
            (g.qsa_sparse_mask)(
                iq_ptr,
                ik as *const f32,
                d_pos as *const i32,
                key_cache as *mut f32,
                pooled_keys as *mut f32,
                mask_ptr,
                m,
                indexer_dim,
                pool_size,
                top_k_blocks,
                kv_capacity,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ggml_grouped_rms_norm_q8_1(&self, x: CuDevicePtr, x_dtype: i32, weight: Option<CuDevicePtr>, weight_dtype: i32, eps: f32, add_one: bool, n_tokens: i32, hc: i32, d: i32, nblocks_padded: i32, dst_q8_1: Option<CuDevicePtr>, dst_norm: Option<CuDevicePtr>, dst_norm_dtype: i32, stream: StreamHandle) -> Result<()> {
        let g = self.require_ggml()?;
        // SAFETY: Caller supplies valid device buffers matching `[n_tokens, hc, d]` and optional Q8_1/norm outputs.
        check_cu("strassen_ggml_grouped_rms_norm_q8_1", unsafe { (g.grouped_rms_norm_q8_1)(x as _, x_dtype, weight.map_or(std::ptr::null(), |p| p as _), weight_dtype, eps, i32::from(add_one), n_tokens, hc, d, nblocks_padded, dst_q8_1.map_or(std::ptr::null_mut(), |p| p as _), dst_norm.map_or(std::ptr::null_mut(), |p| p as _), dst_norm_dtype, stream.raw()) })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ggml_hc_pre_gated(&self, x: CuDevicePtr, gate: CuDevicePtr, dst: CuDevicePtr, dtype: i32, n_embd: i32, hc: i32, n_tokens: i32, scale: f32, stream: StreamHandle) -> Result<()> {
        let g = self.require_ggml()?;
        // SAFETY: Caller supplies valid F32/BF16 device buffers `[n_tokens, hc, n_embd]` and `[n_tokens, n_embd]`.
        check_cu("strassen_ggml_hc_pre_gated", unsafe { (g.hc_pre_gated)(x as _, gate as _, dst as _, dtype, n_embd, hc, n_tokens, scale, stream.raw()) })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ggml_hc_post_add(&self, block_out: CuDevicePtr, residual: CuDevicePtr, raw_inject: CuDevicePtr, dst: CuDevicePtr, dtype: i32, n_embd: i32, hc: i32, n_tokens: i32, gate_scale_out: f32, stream: StreamHandle) -> Result<()> {
        let g = self.require_ggml()?;
        // SAFETY: Caller supplies valid F32/BF16 device buffers (`dst` may safely alias `residual`).
        check_cu("strassen_ggml_hc_post_add", unsafe { (g.hc_post_add)(block_out as _, residual as _, raw_inject as _, dst as _, dtype, n_embd, hc, n_tokens, gate_scale_out, stream.raw()) })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ggml_qsa_scatter_and_pool_norm(&self, k_raw: CuDevicePtr, d_pos: CuDevicePtr, k_norm_w: Option<CuDevicePtr>, k_norm_dtype: i32, eps: f32, add_one: bool, key_cache: CuDevicePtr, new_pool_scratch: CuDevicePtr, new_pool_ids_out: CuDevicePtr, new_pool_pos4_out: CuDevicePtr, m: i32, idx_dim: i32, kpool: i32, kv_capacity: i32, stream: StreamHandle) -> Result<()> {
        let g = self.require_ggml()?;
        // SAFETY: Caller supplies valid F32/I32 device buffers matching `[m, idx_dim]`, `[kv_capacity, idx_dim]`, `[4, m]`.
        check_cu("strassen_ggml_qsa_scatter_and_pool_norm", unsafe { (g.qsa_scatter_and_pool_norm)(k_raw as _, d_pos as _, k_norm_w.map_or(std::ptr::null(), |p| p as _), k_norm_dtype, eps, i32::from(add_one), key_cache as _, new_pool_scratch as _, new_pool_ids_out as _, new_pool_pos4_out as _, m, idx_dim, kpool, kv_capacity, stream.raw()) })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ggml_qsa_scatter_pooled(&self, new_pool_scratch: CuDevicePtr, new_pool_ids: CuDevicePtr, pooled_keys: CuDevicePtr, m: i32, idx_dim: i32, max_pools: i32, stream: StreamHandle) -> Result<()> {
        let g = self.require_ggml()?;
        // SAFETY: Caller supplies valid F32 `[m, idx_dim]`, I32 `[m]`, and F32 `[max_pools, idx_dim]` device buffers.
        check_cu("strassen_ggml_qsa_scatter_pooled", unsafe { (g.qsa_scatter_pooled)(new_pool_scratch as _, new_pool_ids as _, pooled_keys as _, m, idx_dim, max_pools, stream.raw()) })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ggml_lightning_indexer(&self, q: CuDevicePtr, k_pooled: CuDevicePtr, d_pos: CuDevicePtr, scores_out: CuDevicePtr, n_tokens: i32, n_idx_heads: i32, idx_dim: i32, n_pools: i32, kpool: i32, stream: StreamHandle) -> Result<()> {
        let g = self.require_ggml()?;
        // SAFETY: Caller supplies valid F32 `q`/`k_pooled`/`scores_out` and I32 `d_pos` device buffers.
        check_cu("strassen_ggml_lightning_indexer", unsafe { (g.lightning_indexer)(q as _, k_pooled as _, d_pos as _, scores_out as _, n_tokens, n_idx_heads, idx_dim, n_pools, kpool, stream.raw()) })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ggml_qsa_build_mask_from_topk(&self, top_k_ids: CuDevicePtr, scores: CuDevicePtr, d_pos: CuDevicePtr, mask_out: CuDevicePtr, mask_dtype: i32, m: i32, n_pools: i32, n_top_pool: i32, top_k_stride: i32, kpool: i32, kv_len: i32, stream: StreamHandle) -> Result<()> {
        let g = self.require_ggml()?;
        // SAFETY: Caller supplies valid I32/F32 inputs and typed `mask_out` `[m, kv_len]` device buffer.
        check_cu("strassen_ggml_qsa_build_mask_from_topk", unsafe { (g.qsa_build_mask_from_topk)(top_k_ids as _, scores as _, d_pos as _, mask_out as _, mask_dtype, m, n_pools, n_top_pool, top_k_stride, kpool, kv_len, stream.raw()) })
    }

    /// Query required varena workspace bytes and split-K `parallel_blocks` for `fattn-vec`.
    pub fn ggml_fattn_vec_workspace_bytes(
        &self,
        params: &GgmlFattnVecLaunch,
    ) -> Result<GgmlFattnVecWorkspace> {
        let g = self.require_ggml()?;
        let desc = params.to_abi();
        let mut bytes = 0usize;
        let mut parallel_blocks = 0i32;
        // SAFETY: Output pointers are valid stack references; pointers in `desc` are not dereferenced.
        check_cu("strassen_ggml_fattn_vec_workspace_bytes", unsafe {
            (g.fattn_vec_workspace_bytes)(&desc, &mut bytes, &mut parallel_blocks)
        })?;
        Ok(GgmlFattnVecWorkspace {
            workspace_bytes: bytes,
            parallel_blocks,
        })
    }

    /// Launch decode FlashAttention (`fattn-vec`) with optional device `KV_max[]` and caller varena scratch.
    pub fn ggml_fattn_vec(
        &self,
        params: &GgmlFattnVecLaunch,
        stream: StreamHandle,
    ) -> Result<()> {
        let g = self.require_ggml()?;
        let desc = params.to_abi();
        // SAFETY: `desc` points to caller-validated device buffers and workspace capacity.
        check_cu("strassen_ggml_fattn_vec", unsafe {
            (g.fattn_vec)(&desc, stream.raw())
        })
    }

    /// Launch Gated Delta Net step (recurrent decode or chunked Tensor Core MMA prefill).
    pub fn ggml_gdn(&self, params: &GgmlGdnLaunch, stream: StreamHandle) -> Result<()> {
        let g = self.require_ggml()?;
        let desc = StrassenGgmlGdnDesc {
            q: params.q as *const f32,
            k: params.k as *const f32,
            v: params.v as *const f32,
            g: params.g as *const f32,
            beta: params.beta as *const f32,
            state_in: params.state_in as *const f32,
            dst: params.dst as *mut f32,
            state_out: params.state_out as *mut f32,
            sq1: params.sq1,
            sq2: params.sq2,
            sq3: params.sq3,
            sv1: params.sv1,
            sv2: params.sv2,
            sv3: params.sv3,
            sb1: params.sb1,
            sb2: params.sb2,
            sb3: params.sb3,
            scale: params.scale,
            s_v: params.s_v,
            h_v: params.h_v,
            h_qk: params.h_qk,
            n_tokens: params.n_tokens,
            n_seqs: params.n_seqs,
            rq3: params.rq3,
            kda: i32::from(params.kda),
            allow_mma_prefill: i32::from(params.allow_mma_prefill),
        };
        // SAFETY: `desc` points to caller-validated FP32 device buffers.
        check_cu("strassen_ggml_gdn", unsafe { (g.gdn)(&desc, stream.raw()) })
    }

    /// Launch depthwise causal `ssm_conv` (with optional fused bias + SiLU).
    pub fn ggml_ssm_conv(&self, params: &GgmlSsmConvLaunch, stream: StreamHandle) -> Result<()> {
        let g = self.require_ggml()?;
        let desc = StrassenGgmlSsmConvDesc {
            src0: params.src0 as *const f32,
            src1: params.src1 as *const f32,
            bias: params.bias.map_or(std::ptr::null(), |p| p as *const f32),
            dst: params.dst as *mut f32,
            src0_nb0: params.src0_nb0,
            src0_nb1: params.src0_nb1,
            src0_nb2: params.src0_nb2,
            src1_nb1: params.src1_nb1,
            dst_nb0: params.dst_nb0,
            dst_nb1: params.dst_nb1,
            dst_nb2: params.dst_nb2,
            nc: params.nc,
            nr: params.nr,
            n_t: params.n_t,
            n_s: params.n_s,
            apply_silu: i32::from(params.apply_silu),
        };
        // SAFETY: `desc` points to caller-validated FP32 device buffers.
        check_cu("strassen_ggml_ssm_conv", unsafe {
            (g.ssm_conv)(&desc, stream.raw())
        })
    }

    /// Launch fused recurrent-state `ssm_conv_state` (d_conv == 4 + SiLU + ring-state update).
    pub fn ggml_ssm_conv_state(
        &self,
        params: &GgmlSsmConvStateLaunch,
        stream: StreamHandle,
    ) -> Result<()> {
        let g = self.require_ggml()?;
        let desc = StrassenGgmlSsmConvStateDesc {
            state: params.state as *const f32,
            cols: params.cols.map_or(std::ptr::null(), |p| p as *const i32),
            x: params.x as *const f32,
            conv_w: params.conv_w as *const f32,
            store: params.store as *mut f32,
            silu_dst: params.silu_dst as *mut f32,
            state_sc: params.state_sc,
            state_sj: params.state_sj,
            state_ss: params.state_ss,
            cols_ss: params.cols_ss,
            x_st: params.x_st,
            x_ss: params.x_ss,
            store_sc: params.store_sc,
            store_sj: params.store_sj,
            store_ss: params.store_ss,
            n_dst: params.n_dst,
            conv_w_nb1: params.conv_w_nb1,
            silu_dst_nb1: params.silu_dst_nb1,
            silu_dst_nb2: params.silu_dst_nb2,
            nr: params.nr,
            n_t: params.n_t,
            n_s: params.n_s,
            d_conv: params.d_conv,
        };
        // SAFETY: `desc` points to caller-validated FP32/I32 device buffers.
        check_cu("strassen_ggml_ssm_conv_state", unsafe {
            (g.ssm_conv_state)(&desc, stream.raw())
        })
    }

    /// Launch fused Top-K MoE router (`topk-moe`).
    pub fn ggml_topk_moe(&self, params: &GgmlTopkMoeLaunch, stream: StreamHandle) -> Result<()> {
        let g = self.require_ggml()?;
        let desc = StrassenGgmlTopkMoeDesc {
            logits: params.logits as *const f32,
            bias: params.bias.map_or(std::ptr::null(), |p| p as *const f32),
            weights_out: params.weights_out as *mut f32,
            ids_out: params.ids_out as *mut i32,
            n_rows: params.n_rows,
            n_experts: params.n_experts,
            n_expert_used: params.n_expert_used,
            use_sigmoid: i32::from(params.use_sigmoid),
            use_sqrt_softplus: i32::from(params.use_sqrt_softplus),
            with_norm: i32::from(params.with_norm),
            delayed_softmax: i32::from(params.delayed_softmax),
            n_groups: params.n_groups,
            n_group_used: params.n_group_used,
            clamp_val: params.clamp_val,
            norm_bias: params.norm_bias,
            scale_val: params.scale_val,
        };
        // SAFETY: `desc` points to caller-validated device buffers matching `[n_rows, n_experts]`.
        check_cu("strassen_ggml_topk_moe", unsafe {
            (g.topk_moe)(&desc, stream.raw())
        })
    }

    /// Launch per-row bitonic FP32 argsort (`argsort`).
    pub fn ggml_argsort_f32(
        &self,
        x: CuDevicePtr,
        dst: CuDevicePtr,
        ncols: i32,
        nrows: i32,
        descending: bool,
        stream: StreamHandle,
    ) -> Result<()> {
        let g = self.require_ggml()?;
        // SAFETY: Caller supplies valid `[nrows, ncols]` FP32 `x` and I32 `dst` device buffers.
        check_cu("strassen_ggml_argsort_f32", unsafe {
            (g.argsort_f32)(
                x as *const f32,
                dst as *mut i32,
                ncols,
                nrows,
                i32::from(descending),
                stream.raw(),
            )
        })
    }

    /// Launch quantized or dense embedding row gather (`get_rows`).
    #[allow(clippy::too_many_arguments)]
    pub fn ggml_get_rows(
        &self,
        src0: CuDevicePtr,
        src0_type: i32,
        ids: CuDevicePtr,
        dst: CuDevicePtr,
        dst_type: i32,
        ne00: i64,
        nb01: usize,
        nb02: usize,
        nb03: usize,
        ne10: i64,
        ne11: i64,
        ne12: i64,
        nb10: usize,
        nb11: usize,
        nb12: usize,
        nb1: usize,
        nb2: usize,
        nb3: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        let g = self.require_ggml()?;
        // SAFETY: Caller supplies valid device buffers matching `src0_type`, `dst_type`, and strides.
        check_cu("strassen_ggml_get_rows", unsafe {
            (g.get_rows)(
                src0 as *const c_void,
                src0_type,
                ids as *const i32,
                dst as *mut c_void,
                dst_type,
                ne00,
                nb01,
                nb02,
                nb03,
                ne10,
                ne11,
                ne12,
                nb10,
                nb11,
                nb12,
                nb1,
                nb2,
                nb3,
                stream.raw(),
            )
        })
    }

    /// Launch RoPE / NeoX / M-RoPE / IM-RoPE / Vision RoPE (`rope`).
    pub fn ggml_rope(&self, params: &GgmlRopeLaunch, stream: StreamHandle) -> Result<()> {
        let g = self.require_ggml()?;
        let desc = StrassenGgmlRopeDesc {
            src: params.src as *const c_void,
            pos: params.pos as *const i32,
            freq_factors: params
                .freq_factors
                .map_or(std::ptr::null(), |p| p as *const f32),
            row_indices: params
                .row_indices
                .map_or(std::ptr::null(), |p| p as *const i64),
            dst: params.dst as *mut c_void,
            src_type: params.src_type,
            dst_type: params.dst_type,
            mode: params.mode,
            ne00: params.ne00,
            ne01: params.ne01,
            ne02: params.ne02,
            ne03: params.ne03,
            s01: params.s01,
            s02: params.s02,
            s03: params.s03,
            s1: params.s1,
            s2: params.s2,
            s3: params.s3,
            n_dims: params.n_dims,
            n_ctx_orig: params.n_ctx_orig,
            freq_base: params.freq_base,
            freq_scale: params.freq_scale,
            ext_factor: params.ext_factor,
            attn_factor: params.attn_factor,
            beta_fast: params.beta_fast,
            beta_slow: params.beta_slow,
            truncate: i32::from(params.truncate),
            section0: params.sections[0],
            section1: params.sections[1],
            section2: params.sections[2],
            section3: params.sections[3],
            set_rows_stride: params.set_rows_stride,
            inplace: i32::from(params.inplace),
        };
        // SAFETY: `desc` points to caller-validated device buffers matching its strides and dtypes.
        check_cu("strassen_ggml_rope", unsafe { (g.rope)(&desc, stream.raw()) })
    }
}

/// Safe device-address launch parameters for `StrassenKernelOps::ggml_mmvq`.
#[derive(Debug, Clone, Copy)]
pub struct GgmlMmvqLaunch {
    pub vx: CuDevicePtr,
    pub vy_q8_1: CuDevicePtr,
    pub ids: Option<CuDevicePtr>,
    pub dst: CuDevicePtr,
    pub gate: Option<CuDevicePtr>,
    pub x_bias: Option<CuDevicePtr>,
    pub gate_bias: Option<CuDevicePtr>,
    pub weight_type: i32,
    pub glu_op: i32,
    pub glu_limit: f32,
    pub ncols_x: i32,
    pub nrows_x: i32,
    pub ncols_dst: i32,
    pub stride_row_x: i32,
    pub stride_col_y: i32,
    pub stride_col_dst: i32,
    pub nchannels_x: i32,
    pub nchannels_y: i32,
    pub nchannels_dst: i32,
    pub stride_channel_x: i32,
    pub stride_channel_y: i32,
    pub stride_channel_dst: i32,
    pub nsamples_x: i32,
    pub nsamples_dst: i32,
    pub stride_sample_x: i32,
    pub stride_sample_y: i32,
    pub stride_sample_dst: i32,
    pub ids_stride: i32,
}

/// Workspace sizing query result for `StrassenKernelOps::ggml_mmq`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgmlMmqWorkspace {
    pub fixup_bytes: usize,
    pub j_best: i32,
    pub src1_pad_bytes: usize,
}

/// Safe device-address launch parameters for `StrassenKernelOps::ggml_mmq`.
#[derive(Debug, Clone, Copy)]
pub struct GgmlMmqLaunch {
    pub vx: CuDevicePtr,
    pub vy_mmq_q8_1: CuDevicePtr,
    pub ids_dst: Option<CuDevicePtr>,
    pub tile_spec: Option<CuDevicePtr>,
    pub dst: CuDevicePtr,
    pub tmp_fixup: Option<CuDevicePtr>,
    pub tmp_fixup_bytes: usize,
    pub gate: Option<CuDevicePtr>,
    pub weight_type: i32,
    pub glu_op: i32,
    pub glu_limit: f32,
    pub ncols_x: i32,
    pub nrows_x: i32,
    pub ncols_dst: i32,
    pub stride_row_x: i32,
    pub ncols_y: i32,
    pub nrows_dst: i32,
    pub nchannels_x: i32,
    pub nchannels_y: i32,
    pub stride_channel_x: i32,
    pub stride_channel_y: i32,
    pub stride_channel_dst: i32,
    pub nsamples_x: i32,
    pub nsamples_y: i32,
    pub stride_sample_x: i32,
    pub stride_sample_y: i32,
    pub stride_sample_dst: i32,
    pub ntj: i32,
    pub j_best: i32,
}

/// Workspace sizing query result for `StrassenKernelOps::ggml_fattn_vec`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgmlFattnVecWorkspace {
    pub workspace_bytes: usize,
    pub parallel_blocks: i32,
}

/// Safe device-address launch parameters for `StrassenKernelOps::ggml_fattn_vec`.
#[derive(Debug, Clone, Copy)]
pub struct GgmlFattnVecLaunch {
    pub q: CuDevicePtr,
    pub k: CuDevicePtr,
    pub v: CuDevicePtr,
    pub mask: Option<CuDevicePtr>,
    pub sinks: Option<CuDevicePtr>,
    pub kv_max: Option<CuDevicePtr>,
    pub dst: CuDevicePtr,
    pub workspace: Option<CuDevicePtr>,
    pub workspace_bytes: usize,
    pub q_nb1: i64,
    pub q_nb2: i64,
    pub q_nb3: i64,
    pub k_nb1: i64,
    pub k_nb2: i64,
    pub k_nb3: i64,
    pub v_nb1: i64,
    pub v_nb2: i64,
    pub v_nb3: i64,
    pub mask_nb1: i64,
    pub mask_nb2: i64,
    pub mask_nb3: i64,
    pub scale: f32,
    pub max_bias: f32,
    pub logit_softcap: f32,
    pub head_dim: i32,
    pub type_k: i32,
    pub type_v: i32,
    pub n_q: i32,
    pub n_head_q: i32,
    pub n_head_kv: i32,
    pub n_seqs: i32,
    pub kv_capacity: i32,
    pub mask_ne1: i32,
    pub mask_ne2: i32,
    pub mask_ne3: i32,
    pub parallel_blocks: i32,
}

impl GgmlFattnVecLaunch {
    fn to_abi(&self) -> StrassenGgmlFattnVecDesc {
        StrassenGgmlFattnVecDesc {
            q: self.q as *const f32,
            k: self.k as *const c_void,
            v: self.v as *const c_void,
            mask: self.mask.map_or(std::ptr::null(), |p| p as *const c_void),
            sinks: self.sinks.map_or(std::ptr::null(), |p| p as *const f32),
            kv_max: self.kv_max.map_or(std::ptr::null(), |p| p as *const i32),
            dst: self.dst as *mut f32,
            workspace: self
                .workspace
                .map_or(std::ptr::null_mut(), |p| p as *mut c_void),
            workspace_bytes: self.workspace_bytes,
            q_nb1: self.q_nb1,
            q_nb2: self.q_nb2,
            q_nb3: self.q_nb3,
            k_nb1: self.k_nb1,
            k_nb2: self.k_nb2,
            k_nb3: self.k_nb3,
            v_nb1: self.v_nb1,
            v_nb2: self.v_nb2,
            v_nb3: self.v_nb3,
            mask_nb1: self.mask_nb1,
            mask_nb2: self.mask_nb2,
            mask_nb3: self.mask_nb3,
            scale: self.scale,
            max_bias: self.max_bias,
            logit_softcap: self.logit_softcap,
            head_dim: self.head_dim,
            type_k: self.type_k,
            type_v: self.type_v,
            n_q: self.n_q,
            n_head_q: self.n_head_q,
            n_head_kv: self.n_head_kv,
            n_seqs: self.n_seqs,
            kv_capacity: self.kv_capacity,
            mask_ne1: self.mask_ne1,
            mask_ne2: self.mask_ne2,
            mask_ne3: self.mask_ne3,
            parallel_blocks: self.parallel_blocks,
        }
    }
}

/// Safe device-address launch parameters for `StrassenKernelOps::ggml_gdn`.
#[derive(Debug, Clone, Copy)]
pub struct GgmlGdnLaunch {
    pub q: CuDevicePtr,
    pub k: CuDevicePtr,
    pub v: CuDevicePtr,
    pub g: CuDevicePtr,
    pub beta: CuDevicePtr,
    pub state_in: CuDevicePtr,
    pub dst: CuDevicePtr,
    pub state_out: CuDevicePtr,
    pub sq1: i64,
    pub sq2: i64,
    pub sq3: i64,
    pub sv1: i64,
    pub sv2: i64,
    pub sv3: i64,
    pub sb1: i64,
    pub sb2: i64,
    pub sb3: i64,
    pub scale: f32,
    pub s_v: i32,
    pub h_v: i32,
    pub h_qk: i32,
    pub n_tokens: i32,
    pub n_seqs: i32,
    pub rq3: i32,
    pub kda: bool,
    pub allow_mma_prefill: bool,
}

/// Safe device-address launch parameters for `StrassenKernelOps::ggml_ssm_conv`.
#[derive(Debug, Clone, Copy)]
pub struct GgmlSsmConvLaunch {
    pub src0: CuDevicePtr,
    pub src1: CuDevicePtr,
    pub bias: Option<CuDevicePtr>,
    pub dst: CuDevicePtr,
    pub src0_nb0: i32,
    pub src0_nb1: i32,
    pub src0_nb2: i32,
    pub src1_nb1: i32,
    pub dst_nb0: i32,
    pub dst_nb1: i32,
    pub dst_nb2: i32,
    pub nc: i32,
    pub nr: i32,
    pub n_t: i32,
    pub n_s: i32,
    pub apply_silu: bool,
}

/// Safe device-address launch parameters for `StrassenKernelOps::ggml_ssm_conv_state`.
#[derive(Debug, Clone, Copy)]
pub struct GgmlSsmConvStateLaunch {
    pub state: CuDevicePtr,
    pub cols: Option<CuDevicePtr>,
    pub x: CuDevicePtr,
    pub conv_w: CuDevicePtr,
    pub store: CuDevicePtr,
    pub silu_dst: CuDevicePtr,
    pub state_sc: i64,
    pub state_sj: i64,
    pub state_ss: i64,
    pub cols_ss: i64,
    pub x_st: i64,
    pub x_ss: i64,
    pub store_sc: i64,
    pub store_sj: i64,
    pub store_ss: i64,
    pub n_dst: i64,
    pub conv_w_nb1: i32,
    pub silu_dst_nb1: i32,
    pub silu_dst_nb2: i32,
    pub nr: i32,
    pub n_t: i32,
    pub n_s: i32,
    pub d_conv: i32,
}

/// Safe device-address launch parameters for `StrassenKernelOps::ggml_topk_moe`.
#[derive(Debug, Clone, Copy)]
pub struct GgmlTopkMoeLaunch {
    pub logits: CuDevicePtr,
    pub bias: Option<CuDevicePtr>,
    pub weights_out: CuDevicePtr,
    pub ids_out: CuDevicePtr,
    pub n_rows: i32,
    pub n_experts: i32,
    pub n_expert_used: i32,
    pub use_sigmoid: bool,
    pub use_sqrt_softplus: bool,
    pub with_norm: bool,
    pub delayed_softmax: bool,
    pub n_groups: i32,
    pub n_group_used: i32,
    pub clamp_val: f32,
    pub norm_bias: f32,
    pub scale_val: f32,
}

/// Safe device-address launch parameters for `StrassenKernelOps::ggml_rope`.
#[derive(Debug, Clone, Copy)]
pub struct GgmlRopeLaunch {
    pub src: CuDevicePtr,
    pub pos: CuDevicePtr,
    pub freq_factors: Option<CuDevicePtr>,
    pub row_indices: Option<CuDevicePtr>,
    pub dst: CuDevicePtr,
    pub src_type: i32,
    pub dst_type: i32,
    pub mode: i32,
    pub ne00: i32,
    pub ne01: i32,
    pub ne02: i32,
    pub ne03: i32,
    pub s01: i32,
    pub s02: i32,
    pub s03: i32,
    pub s1: i32,
    pub s2: i32,
    pub s3: i32,
    pub n_dims: i32,
    pub n_ctx_orig: i32,
    pub freq_base: f32,
    pub freq_scale: f32,
    pub ext_factor: f32,
    pub attn_factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub truncate: bool,
    pub sections: [i32; 4],
    pub set_rows_stride: i32,
    pub inplace: bool,
}

#[cfg(test)]
mod perf_fuse_ffi_tests {
    use super::*;

    #[test]
    fn cublaslt_bias_epilogue_abi_constants_match_cuda_headers() {
        assert_eq!(CUBLASLT_MATMUL_DESC_TRANSA, 3);
        assert_eq!(CUBLASLT_MATMUL_DESC_TRANSB, 4);
        assert_eq!(CUBLASLT_MATMUL_DESC_EPILOGUE, 7);
        assert_eq!(CUBLASLT_MATMUL_DESC_BIAS_POINTER, 8);
        assert_eq!(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, 17);
        assert_eq!(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, 18);
        assert_eq!(CUBLASLT_MATMUL_DESC_FAST_ACCUM, 25);
        assert_eq!(CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, 26);
        assert_eq!(CUBLASLT_MATMUL_DESC_A_SCALE_MODE, 31);
        assert_eq!(CUBLASLT_MATMUL_DESC_B_SCALE_MODE, 32);
        assert_eq!(CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F, 3);
        assert_eq!(CUBLASLT_EPILOGUE_BIAS, 4);
        assert_eq!(CUBLAS_STATUS_INVALID_VALUE, 7);
        assert_eq!(CUBLAS_STATUS_NOT_SUPPORTED, 15);
    }

    #[test]
    fn cublaslt_plan_key_distinguishes_fp8_scale_modes_alignment_bias_and_workspace() {
        let base = CublasLtPlanKey {
            a_type: CublasDataType::Fp8E4M3,
            b_type: CublasDataType::Fp8E4M3,
            out_type: CublasDataType::Bf16,
            compute_type: CublasComputeType::F32,
            scale_type: CublasDataType::F32,
            trans_w: true,
            has_bias: false,
            scale_mode: CublasLtScaleMode::None,
            m: 4096,
            n: 3072,
            k: 3072,
            x_stride: 3072,
            w_stride: 3072,
            y_stride: 3072,
            max_workspace_bytes: 32 * 1024 * 1024,
        };
        let scalar_ab = CublasLtPlanKey {
            scale_mode: CublasLtScaleMode::Scalar {
                has_a_scale: true,
                has_b_scale: true,
            },
            ..base
        };
        let scalar_a_only = CublasLtPlanKey {
            scale_mode: CublasLtScaleMode::Scalar {
                has_a_scale: true,
                has_b_scale: false,
            },
            ..base
        };
        let rowwise_fast_aligned = CublasLtPlanKey {
            scale_mode: CublasLtScaleMode::OuterVec32F {
                fast_accum: true,
                scale_aligned_16: true,
            },
            ..base
        };
        let rowwise_accurate = CublasLtPlanKey {
            scale_mode: CublasLtScaleMode::OuterVec32F {
                fast_accum: false,
                scale_aligned_16: true,
            },
            ..base
        };
        let rowwise_unaligned_scale = CublasLtPlanKey {
            scale_mode: CublasLtScaleMode::OuterVec32F {
                fast_accum: true,
                scale_aligned_16: false,
            },
            ..base
        };
        let rowwise_bias = CublasLtPlanKey {
            has_bias: true,
            ..rowwise_fast_aligned
        };
        let rowwise_f16 = CublasLtPlanKey {
            out_type: CublasDataType::F16,
            ..rowwise_fast_aligned
        };
        let rowwise_small_ws = CublasLtPlanKey {
            max_workspace_bytes: 4 * 1024 * 1024,
            ..rowwise_fast_aligned
        };

        let keys = [
            base,
            scalar_ab,
            scalar_a_only,
            rowwise_fast_aligned,
            rowwise_accurate,
            rowwise_unaligned_scale,
            rowwise_bias,
            rowwise_f16,
            rowwise_small_ws,
        ];
        let mut set = std::collections::HashSet::new();
        for key in keys {
            assert!(
                set.insert(key),
                "duplicate CublasLtPlanKey collision for {key:?}"
            );
        }
        assert_eq!(set.len(), keys.len());
        assert!(is_cublas_unsupported(CUBLAS_STATUS_NOT_SUPPORTED));
        assert!(is_cublas_unsupported(CUBLAS_STATUS_INVALID_VALUE));
        assert!(!is_cublas_unsupported(0));

        let neg = CachedCublasLtPlan::unsupported();
        assert!(!neg.supported);
        assert!(neg.desc.is_null());
        assert!(neg.a_layout.is_null());
        assert!(neg.b_layout.is_null());
        assert!(neg.c_layout.is_null());
        assert!(neg.algo.is_none());
        assert!(neg.desc_lock.is_none());
    }

    #[test]
    fn cudnn_sdpa_bias_key_and_alignment_contract() {
        let bias_f32 = CudnnSdpaBiasKey {
            dims: [1, 1, 4096, 4096],
            is_f32: true,
        };
        let bias_bf16 = CudnnSdpaBiasKey {
            dims: [1, 1, 4096, 4096],
            is_f32: false,
        };
        assert_ne!(bias_f32, bias_bf16);

        // Alignment contract shared by `build_sdpa_plan_locked` and `try_cudnn_sdpa_bf16_ex`:
        assert_eq!(cudnn_sdpa_bias_required_alignment(4096, true), 16);
        assert_eq!(cudnn_sdpa_bias_required_alignment(4096, false), 16);
        assert_eq!(cudnn_sdpa_bias_required_alignment(4, true), 16);
        assert_eq!(cudnn_sdpa_bias_required_alignment(4, false), 2);
        assert_eq!(cudnn_sdpa_bias_required_alignment(8, false), 16);
        assert_eq!(cudnn_sdpa_bias_required_alignment(3, true), 4);
        assert_eq!(cudnn_sdpa_bias_required_alignment(3, false), 2);
    }

    #[test]
    fn cublaslt_plan_key_distinguishes_bias_and_non_bias_plans() {
        let base = CublasLtPlanKey {
            a_type: CublasDataType::Bf16,
            b_type: CublasDataType::Bf16,
            out_type: CublasDataType::Bf16,
            compute_type: CublasComputeType::F32,
            scale_type: CublasDataType::F32,
            trans_w: true,
            has_bias: false,
            scale_mode: CublasLtScaleMode::None,
            m: 1024,
            n: 3072,
            k: 3072,
            x_stride: 3072,
            w_stride: 3072,
            y_stride: 3072,
            max_workspace_bytes: 32 * 1024 * 1024,
        };
        let biased = CublasLtPlanKey {
            has_bias: true,
            ..base
        };
        assert_ne!(base, biased);
    }

    #[test]
    fn cudnn_gqa_alignment_validator_checks_pointers_and_strides() {
        // Krea-2 GQA: B=1, S=4096, H_q=48, H_kv=12, D=128 -> q_stride=6144, kv_stride=1536
        assert!(validate_cudnn_gqa_alignment(
            0x1000,
            0x2000,
            0x3000,
            0x4000,
            4096 * 6144,
            6144,
            4096 * 1536,
            1536,
            4096 * 1536,
            1536,
            4096 * 6144,
            6144,
        ));
        // Unaligned pointer rejected
        assert!(!validate_cudnn_gqa_alignment(
            0x1008, 0x2000, 0x3000, 0x4000, 6144, 6144, 1536, 1536, 1536, 1536, 6144, 6144
        ));
        // Null pointer rejected
        assert!(!validate_cudnn_gqa_alignment(
            0, 0x2000, 0x3000, 0x4000, 6144, 6144, 1536, 1536, 1536, 1536, 6144, 6144
        ));
        // Odd seq stride (not multiple of 8 BF16 elements = 16 bytes) rejected
        assert!(!validate_cudnn_gqa_alignment(
            0x1000, 0x2000, 0x3000, 0x4000, 6144, 6144, 1536, 1532, 1536, 1536, 6144, 6144
        ));
    }
}

#[cfg(test)]
mod conv2d_fallback_tests {
    use super::*;

    #[test]
    fn conv2d_odd_k_and_odd_n_fallback_plan_is_aligned_and_disjoint() {
        // encoder.conv_in: B=1, Cin=3, Cout=128, 3x3 -> K=27 -> Kpad=32, Npad=128
        let (min_col, min_out) =
            conv2d_im2col_min_scratch_bytes(1, 3, 128, 3, 3, 1024).unwrap();
        let plan = plan_conv2d_im2col_fallback(
            1,
            3,
            128,
            3,
            3,
            1024,
            1024,
            min_col.max(16 * 1024 * 1024),
            min_out.max(16 * 1024 * 1024),
        )
        .unwrap();
        assert_eq!(plan.k_dim, 27);
        assert_eq!(plan.k_pad, 32);
        assert_eq!(plan.n_pad, 128);
        assert!(plan.strip_cap >= 1);
        assert_eq!(plan.raw_col_offset % CONV_SUBBUF_ALIGN, 0);
        assert_eq!(plan.pad_col_offset % CONV_SUBBUF_ALIGN, 0);
        assert!(plan.w_pad_bytes <= plan.raw_col_offset);
        assert!(plan.raw_col_offset + plan.strip_cap * 1024 * 27 * 2 <= plan.pad_col_offset);
        assert!(plan.pad_col_offset + plan.strip_cap * 1024 * 32 * 2 <= 16 * 1024 * 1024);

        // decoder.conv_out: B=1, Cin=128, Cout=3, 3x3 -> K=1152 (8-aligned), N=3 -> Npad=8
        let (min_col2, min_out2) =
            conv2d_im2col_min_scratch_bytes(1, 128, 3, 3, 3, 1024).unwrap();
        let plan2 =
            plan_conv2d_im2col_fallback(1, 128, 3, 3, 3, 1024, 1024, min_col2, min_out2).unwrap();
        assert_eq!(plan2.k_dim, 1152);
        assert_eq!(plan2.k_pad, 1152);
        assert_eq!(plan2.n_pad, 8);
        assert_eq!(plan2.strip_cap, 1);
        assert_eq!(plan2.packed_out_offset % CONV_SUBBUF_ALIGN, 0);
        assert!(plan2.packed_out_offset + 1024 * 3 * 2 <= min_out2);

        // Regular 8-aligned conv: zero padding overhead.
        let plan3 = plan_conv2d_im2col_fallback(
            1,
            128,
            128,
            3,
            3,
            64,
            64,
            16 * 1024 * 1024,
            16 * 1024 * 1024,
        )
        .unwrap();
        assert_eq!(plan3.w_pad_bytes, 0);
        assert_eq!(plan3.raw_col_offset, 0);
        assert_eq!(plan3.pad_col_offset, 0);
        assert_eq!(plan3.packed_out_offset, 0);
    }

    #[test]
    fn async_fill_run_with_abort_seals_session_on_copy_error() {
        // Success path: abort must never run.
        let mut aborted = None;
        let ok = varena_bridge::run_with_abort::<usize, &'static str>(
            || Ok(42),
            |e| {
                aborted = Some(e);
                Ok(())
            },
        );
        assert_eq!(ok, Ok(42));
        assert_eq!(aborted, None);

        // Submission failure: abort receives the exact cause and original error is returned.
        let mut aborted_err = None;
        let err = varena_bridge::run_with_abort::<usize, &'static str>(
            || Err("memcpy_htod_async failed"),
            |e| {
                aborted_err = Some(e);
                Ok(())
            },
        );
        assert_eq!(err, Err("memcpy_htod_async failed"));
        assert_eq!(aborted_err, Some("memcpy_htod_async failed"));

        // Abort failure itself propagates cleanly instead of being silently swallowed.
        let err = varena_bridge::run_with_abort::<usize, &'static str>(
            || Err("memcpy_htod_async failed"),
            |_| Err("session.abort failed"),
        );
        assert_eq!(err, Err("session.abort failed"));
    }

    #[test]
    fn cuda_graph_instantiate_params_abi_layout_matches_cuda_h() {
        assert_eq!(std::mem::size_of::<CudaGraphInstantiateParams>(), 32);
        assert_eq!(std::mem::align_of::<CudaGraphInstantiateParams>(), 8);
        assert_eq!(std::mem::offset_of!(CudaGraphInstantiateParams, flags), 0);
        assert_eq!(
            std::mem::offset_of!(CudaGraphInstantiateParams, h_upload_stream),
            8
        );
        assert_eq!(
            std::mem::offset_of!(CudaGraphInstantiateParams, h_err_node_out),
            16
        );
        assert_eq!(
            std::mem::offset_of!(CudaGraphInstantiateParams, result_out),
            24
        );
    }

    #[test]
    fn map_varena_err_classifies_poisoned_and_device_fault_as_sticky_device_fault() {
        let poisoned = varena_bridge::map_varena_err(varena::Error::Poisoned("boom".into()));
        assert!(poisoned.is_device_fault());
        assert!(poisoned.to_string().contains("cuda_context_poisoned"));

        let dev_fault = varena_bridge::map_varena_err(varena::Error::DeviceFault {
            operation: "cuEventSynchronize",
            code: 700,
        });
        assert!(dev_fault.is_device_fault());

        let sticky_cuda = varena_bridge::map_varena_err(varena::Error::Cuda {
            operation: "cuEventQuery",
            code: 719,
        });
        assert!(sticky_cuda.is_device_fault());

        let non_sticky = varena_bridge::map_varena_err(varena::Error::Cuda {
            operation: "cuEventRecord",
            code: 1,
        });
        assert!(!non_sticky.is_device_fault());
    }

    #[test]
    fn registered_host_slab_fallback_preserves_zero_copy_slice_and_flags() {
        assert_eq!((CU_MEMHOSTREGISTER_PORTABLE, CU_MEMHOSTREGISTER_READ_ONLY), (0x01, 0x08));
        let backing = Arc::new(vec![0x5Au8; 4096]);
        let ptr = backing.as_ptr();
        let slab = RegisteredHostSlab::register_or_fallback(None, backing);
        assert!(!slab.is_cuda_registered() && slab.len() == 4096 && slab.as_ptr() == ptr && slab.as_slice()[0] == 0x5A);
    }
}
