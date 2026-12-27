//! VMM hardware backend trait (`VmmBackend`), live CUDA Driver API implementation (`CudaBackend`),
//! and deterministic CPU `MockBackend` for unit tests.
//!
//! All `unsafe` CUDA Driver FFI is strictly isolated inside `CudaBackend`.
#![allow(unsafe_code)]

use std::ffi::{c_int, c_uchar, c_uint, c_void};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use libloading::Library;

use crate::error::{Error, Result};
use crate::stream_tail::other_work;

/// Standard 2 MiB VMM physical slab granularity used everywhere in `varena`.
pub const SLAB_GRANULARITY: usize = 2 * 1024 * 1024;

/// Round `bytes` up to a multiple of `granularity` (minimum 1 slab if `bytes > 0`).
#[inline]
pub fn align_up(bytes: usize, granularity: usize) -> Result<usize> {
    if bytes == 0 {
        return Ok(0);
    }
    let rem = bytes % granularity;
    if rem == 0 {
        Ok(bytes)
    } else {
        bytes
            .checked_add(granularity - rem)
            .ok_or(Error::Invalid("byte size alignment overflow"))
    }
}

/// Hardware/mock Virtual Memory Management backend owned by one [`crate::GpuMemoryManager`].
pub trait VmmBackend: Send + Sync + 'static {
    /// Physical GPU ordinal (`0..N-1`).
    fn device_ordinal(&self) -> i32;

    /// VMM physical allocation granularity in bytes (always `>= 2 MiB`).
    fn granularity(&self) -> usize;

    /// NVML free VRAM measured at `open()` before retaining primary context (bytes).
    fn nvml_free_at_open(&self) -> usize;

    /// Measured CUDA primary-context overhead at `open()` (`nvml_free_before - nvml_free_after`).
    fn measured_ctx_overhead(&self) -> usize;

    /// Reserve a contiguous virtual address range of `bytes` (aligned to granularity).
    /// Zero physical VRAM is allocated.
    fn reserve_va(&self, bytes: usize) -> Result<u64>;

    /// Release a previously reserved virtual address range.
    fn free_va(&self, va: u64, bytes: usize) -> Result<()>;

    /// Allocate `bytes` (multiple of granularity) of physical VRAM, returning an opaque handle.
    fn create_physical(&self, bytes: usize) -> Result<u64>;

    /// Map `handle` (`bytes`) into `[va .. va + bytes)` and enable read/write access on this GPU.
    fn map(&self, va: u64, bytes: usize, handle: u64) -> Result<()>;

    /// Unmap `[va .. va + bytes)` from the virtual address space (VA remains reserved).
    fn unmap(&self, va: u64, bytes: usize) -> Result<()>;

    /// Release a physical allocation handle back to the GPU driver.
    fn release_physical(&self, handle: u64) -> Result<()>;

    /// Create and record a non-timing GPU event on `stream`, returning its opaque handle.
    fn record_event(&self, stream: u64) -> Result<u64>;

    /// Non-blocking poll of `event`: `Ok(true)` if complete, `Ok(false)` if still pending.
    fn query_event(&self, event: u64) -> Result<bool>;

    /// Blocking wait for `event` to complete on the GPU.
    /// MUST NEVER be called while `GpuMemoryManager::state` Mutex is held!
    fn sync_event(&self, event: u64) -> Result<()>;

    /// Destroy an event handle created by [`Self::record_event`].
    fn destroy_event(&self, event: u64) -> Result<()>;

    /// Order `stream` to wait on `event` on the GPU (zero host stall).
    fn stream_wait_event(&self, stream: u64, event: u64) -> Result<()>;

    /// Returns `true` if `stream` is currently undergoing CUDA Graph capture.
    fn stream_is_capturing(&self, stream: u64) -> Result<bool>;

    /// Synchronize the primary CUDA context.
    fn ctx_synchronize(&self) -> Result<()>;

    /// Synchronous D2H copy from mapped device VA into host slice on `stream`.
    fn copy_dtoh_sync(&self, dst: &mut [u8], src_va: u64, stream: u64) -> Result<()>;

    /// Synchronous H2D copy from host slice into mapped device VA on `stream`.
    fn copy_htod_sync(&self, dst_va: u64, src: &[u8], stream: u64) -> Result<()>;

    /// Asynchronous device memset on `stream`.
    fn memset_async(&self, dst_va: u64, value: u8, bytes: usize, stream: u64) -> Result<()>;

    /// Synchronize a single CUDA stream (`cuStreamSynchronize`).
    /// MUST NEVER be called while `GpuMemoryManager::state` Mutex is held!
    fn stream_synchronize(&self, stream: u64) -> Result<()> {
        let ev = self.record_event(stream)?;
        let res = self.sync_event(ev);
        let _ = self.destroy_event(ev);
        res
    }

    /// Query live `(free_bytes, total_bytes)` on the device.
    fn mem_info(&self) -> Result<(usize, usize)>;

    /// Query live NVML free bytes (without touching a CUDA context), if available.
    fn nvml_free_bytes(&self) -> Option<u64>;

    /// Query live NVML VRAM used by `pid` on this device, if available.
    fn nvml_process_used_bytes(&self, pid: u32) -> Option<u64>;

    /// Trim the CUDA driver's per-device graph memory pool (`cuDeviceGraphMemTrim`).
    fn device_graph_mem_trim(&self) -> Result<()>;
}

// ---------------------------------------------------------------------------
// CUDA Driver API + NVML live backend
// ---------------------------------------------------------------------------

type Status = c_int;
type Context = *mut c_void;
type Object = *mut c_void;
type Handle = u64;
type Pointer = u64;

#[repr(C)]
#[derive(Clone, Copy)]
struct Location {
    kind: c_int,
    id: c_int,
}

#[repr(C)]
struct AllocationProperties {
    kind: c_int,
    handles: c_int,
    location: Location,
    windows_metadata: *mut c_void,
    flags: [u8; 8],
}

#[repr(C)]
struct Access {
    location: Location,
    flags: c_int,
}

type Init = unsafe extern "system" fn(c_uint) -> Status;
type DeviceGet = unsafe extern "system" fn(*mut c_int, c_int) -> Status;
type DeviceGetUuid = unsafe extern "system" fn(*mut [u8; 16], c_int) -> Status;
type Retain = unsafe extern "system" fn(*mut Context, c_int) -> Status;
type ReleaseCtx = unsafe extern "system" fn(c_int) -> Status;
type Push = unsafe extern "system" fn(Context) -> Status;
type Pop = unsafe extern "system" fn(*mut Context) -> Status;
type Synchronize = unsafe extern "system" fn() -> Status;
type Granularity =
    unsafe extern "system" fn(*mut usize, *const AllocationProperties, c_int) -> Status;
type Reserve = unsafe extern "system" fn(*mut Pointer, usize, usize, Pointer, u64) -> Status;
type AddressFree = unsafe extern "system" fn(Pointer, usize) -> Status;
type Create =
    unsafe extern "system" fn(*mut Handle, usize, *const AllocationProperties, u64) -> Status;
type Map = unsafe extern "system" fn(Pointer, usize, usize, Handle, u64) -> Status;
type SetAccess = unsafe extern "system" fn(Pointer, usize, *const Access, usize) -> Status;
type Unmap = unsafe extern "system" fn(Pointer, usize) -> Status;
type Release = unsafe extern "system" fn(Handle) -> Status;
type CopyHostAsync = unsafe extern "system" fn(Pointer, *const c_void, usize, Object) -> Status;
type CopyToHostAsync = unsafe extern "system" fn(*mut c_void, Pointer, usize, Object) -> Status;
type MemsetD8Async = unsafe extern "system" fn(Pointer, c_uchar, usize, Object) -> Status;
type EventCreate = unsafe extern "system" fn(*mut Object, c_uint) -> Status;
type EventRecord = unsafe extern "system" fn(Object, Object) -> Status;
type EventOp = unsafe extern "system" fn(Object) -> Status;
type StreamWaitEvent = unsafe extern "system" fn(Object, Object, c_uint) -> Status;
type IsCapturing = unsafe extern "system" fn(Object, *mut c_int) -> Status;
type MemoryInfo = unsafe extern "system" fn(*mut usize, *mut usize) -> Status;
type DeviceGraphMemTrim = unsafe extern "system" fn(c_int) -> Status;

const CUDA_SUCCESS: Status = 0;
const CUDA_ERROR_OUT_OF_MEMORY: Status = 2;
const CUDA_ERROR_NOT_READY: Status = 600;
const CUDA_ERROR_ILLEGAL_ADDRESS: Status = 700;
const CUDA_ERROR_LAUNCH_FAILED: Status = 719;
const CUDA_ERROR_ECC_UNCORRECTABLE: Status = 214;
const CUDA_ERROR_UNCORRECTABLE_NVLINK: Status = 721;
const CU_EVENT_DISABLE_TIMING: c_uint = 0x2;
const CU_MEM_ALLOCATION_TYPE_PINNED: c_int = 1;
const CU_MEM_LOCATION_TYPE_DEVICE: c_int = 1;
const CU_MEM_ALLOC_GRANULARITY_MINIMUM: c_int = 0;
const CU_MEM_ACCESS_FLAGS_PROT_READWRITE: c_int = 3;

fn check_status(operation: &'static str, code: Status) -> Result<()> {
    match code {
        CUDA_SUCCESS => Ok(()),
        CUDA_ERROR_OUT_OF_MEMORY => Err(Error::OutOfMemory { requested_bytes: 0 }),
        CUDA_ERROR_ILLEGAL_ADDRESS
        | CUDA_ERROR_LAUNCH_FAILED
        | CUDA_ERROR_ECC_UNCORRECTABLE
        | CUDA_ERROR_UNCORRECTABLE_NVLINK => Err(Error::DeviceFault { operation, code }),
        other => Err(Error::Cuda {
            operation,
            code: other,
        }),
    }
}

/// Format a raw 16-byte `CUuuid` into NVIDIA's canonical NVML UUID string
/// (`"GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx"`).
pub fn format_cuda_uuid(b: [u8; 16]) -> String {
    format!(
        "GPU-{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13],
        b[14], b[15],
    )
}

/// Pure selector resolving a logical CUDA ordinal against an optional `CUDA_VISIBLE_DEVICES`
/// environment value when `cuDeviceGetUuid` is unavailable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum NvmlDeviceSelector {
    Uuid(String),
    Index(u32),
    Invalid,
}

/// Resolve logical CUDA `ordinal` under `CUDA_VISIBLE_DEVICES` (comma-separated physical indices
/// or `"GPU-..."` UUIDs). Returns `Invalid` for negative ordinals or out-of-range mappings.
pub(crate) fn resolve_visible_device_selector(
    ordinal: i32,
    cuda_visible_devices: Option<&str>,
) -> NvmlDeviceSelector {
    if ordinal < 0 {
        return NvmlDeviceSelector::Invalid;
    }
    let idx = ordinal as usize;
    let Some(raw) = cuda_visible_devices else {
        return NvmlDeviceSelector::Index(ordinal as u32);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return NvmlDeviceSelector::Index(ordinal as u32);
    }
    if trimmed.eq_ignore_ascii_case("NoDevFiles") || trimmed == "-1" {
        return NvmlDeviceSelector::Invalid;
    }
    let Some(token) = trimmed.split(',').map(str::trim).nth(idx) else {
        return NvmlDeviceSelector::Invalid;
    };
    if token.is_empty() {
        return NvmlDeviceSelector::Invalid;
    }
    if token.starts_with("GPU-") || token.starts_with("MIG-") {
        return NvmlDeviceSelector::Uuid(token.to_owned());
    }
    match token.parse::<u32>() {
        Ok(phys_idx) => NvmlDeviceSelector::Index(phys_idx),
        Err(_) => NvmlDeviceSelector::Invalid,
    }
}

/// Query the physical hardware UUID for logical CUDA `ordinal` via `cuDeviceGet` +
/// `cuDeviceGetUuid` (WITHOUT creating or retaining any CUDA primary context!).
fn query_cuda_device_uuid(ordinal: i32) -> Option<String> {
    if ordinal < 0 {
        return None;
    }
    static UUID_CACHE: OnceLock<std::sync::Mutex<std::collections::BTreeMap<i32, Option<String>>>> =
        OnceLock::new();
    let cache = UUID_CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::BTreeMap::new()));
    if let Some(cached) = cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&ordinal)
        .cloned()
    {
        return cached;
    }
    let uuid = load_cuda_symbols().ok().and_then(|syms| {
        let get_uuid = syms.device_get_uuid?;
        let mut cu_dev: c_int = 0;
        if unsafe { (syms.get_device)(&mut cu_dev, ordinal) } != CUDA_SUCCESS {
            return None;
        }
        let mut bytes = [0u8; 16];
        if unsafe { get_uuid(&mut bytes, cu_dev) } != CUDA_SUCCESS {
            return None;
        }
        Some(format_cuda_uuid(bytes))
    });
    cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(ordinal, uuid.clone());
    uuid
}

/// Process-wide NVML handle (initialized lazily once without creating any CUDA context).
#[cfg(any(target_os = "linux", target_os = "windows"))]
fn nvml_handle() -> Option<&'static nvml_wrapper::Nvml> {
    static NVML: OnceLock<Option<nvml_wrapper::Nvml>> = OnceLock::new();
    NVML.get_or_init(|| nvml_wrapper::Nvml::init().ok())
        .as_ref()
}

/// Resolve the NVML physical device corresponding to logical CUDA `ordinal` by hardware UUID
/// (`cuDeviceGetUuid` -> `nvmlDeviceGetHandleByUUID`), falling back to `CUDA_VISIBLE_DEVICES`
/// remapping only if `cuDeviceGetUuid` is unavailable. NEVER blindly assumes NVML index == CUDA
/// ordinal when `CUDA_VISIBLE_DEVICES` is set!
#[cfg(any(target_os = "linux", target_os = "windows"))]
fn nvml_device_for_ordinal<'a>(
    nvml: &'a nvml_wrapper::Nvml,
    ordinal: i32,
) -> Option<nvml_wrapper::Device<'a>> {
    if ordinal < 0 {
        return None;
    }
    if let Some(uuid) = query_cuda_device_uuid(ordinal)
        && let Ok(dev) = nvml.device_by_uuid(uuid.as_str())
    {
        return Some(dev);
    }
    let env_val = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    match resolve_visible_device_selector(ordinal, env_val.as_deref()) {
        NvmlDeviceSelector::Uuid(uuid) => nvml.device_by_uuid(uuid.as_str()).ok(),
        NvmlDeviceSelector::Index(phys_idx) => nvml.device_by_index(phys_idx).ok(),
        NvmlDeviceSelector::Invalid => None,
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn nvml_device_by_uuid_or_ordinal<'a>(
    nvml: &'a nvml_wrapper::Nvml,
    uuid: Option<&str>,
    ordinal: i32,
) -> Option<nvml_wrapper::Device<'a>> {
    if let Some(u) = uuid
        && let Ok(dev) = nvml.device_by_uuid(u)
    {
        return Some(dev);
    }
    nvml_device_for_ordinal(nvml, ordinal)
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn query_nvml_free_bytes_for(uuid: Option<&str>, ordinal: i32) -> Option<u64> {
    let nvml = nvml_handle()?;
    let dev = nvml_device_by_uuid_or_ordinal(nvml, uuid, ordinal)?;
    let mem = dev.memory_info().ok()?;
    Some(mem.free)
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn query_nvml_free_bytes_for(_uuid: Option<&str>, _ordinal: i32) -> Option<u64> {
    None
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn query_nvml_process_used_bytes_for(uuid: Option<&str>, ordinal: i32, pid: u32) -> Option<u64> {
    if ordinal < 0 || pid == 0 {
        return None;
    }
    let nvml = nvml_handle()?;
    let dev = nvml_device_by_uuid_or_ordinal(nvml, uuid, ordinal)?;
    let procs = dev.running_compute_processes().ok()?;
    for p in procs {
        if p.pid == pid {
            return match p.used_gpu_memory {
                nvml_wrapper::enums::device::UsedGpuMemory::Used(b) => Some(b),
                nvml_wrapper::enums::device::UsedGpuMemory::Unavailable => None,
            };
        }
    }
    Some(0)
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn query_nvml_process_used_bytes_for(_uuid: Option<&str>, _ordinal: i32, _pid: u32) -> Option<u64> {
    None
}

/// Query NVML free VRAM bytes for logical CUDA `ordinal` by physical GPU UUID without creating
/// or touching a CUDA primary context.
pub fn query_nvml_free_bytes(ordinal: i32) -> Option<u64> {
    query_nvml_free_bytes_for(None, ordinal)
}

/// Query NVML total physical VRAM bytes for logical CUDA `ordinal` by physical GPU UUID without
/// touching a CUDA primary context.
pub fn query_nvml_total_bytes(ordinal: i32) -> Option<u64> {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        if ordinal < 0 {
            return None;
        }
        let nvml = nvml_handle()?;
        let dev = nvml_device_for_ordinal(nvml, ordinal)?;
        let mem = dev.memory_info().ok()?;
        Some(mem.total)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = ordinal;
        None
    }
}

/// Query NVML per-process VRAM usage on logical CUDA `ordinal` (resolved by hardware UUID) for `pid`.
pub fn query_nvml_process_used_bytes(ordinal: i32, pid: u32) -> Option<u64> {
    query_nvml_process_used_bytes_for(None, ordinal, pid)
}

struct CudaSymbols {
    init: Init,
    get_device: DeviceGet,
    device_get_uuid: Option<DeviceGetUuid>,
    retain: Retain,
    release_ctx: ReleaseCtx,
    push: Push,
    pop: Pop,
    synchronize: Synchronize,
    granularity: Granularity,
    reserve: Reserve,
    address_free: AddressFree,
    create: Create,
    map: Map,
    set_access: SetAccess,
    unmap: Unmap,
    release: Release,
    copy_host_async: CopyHostAsync,
    copy_to_host_async: CopyToHostAsync,
    memset_d8_async: MemsetD8Async,
    stream_synchronize: EventOp,
    event_create: EventCreate,
    event_record: EventRecord,
    event_query: EventOp,
    event_synchronize: EventOp,
    event_destroy: EventOp,
    stream_wait_event: StreamWaitEvent,
    is_capturing: IsCapturing,
    memory_info: MemoryInfo,
    device_graph_mem_trim: Option<DeviceGraphMemTrim>,
}

fn load_cuda_symbols() -> Result<&'static CudaSymbols> {
    static SYMS: OnceLock<Result<CudaSymbols>> = OnceLock::new();
    let res = SYMS.get_or_init(|| {
        #[cfg(windows)]
        let name = "nvcuda.dll";
        #[cfg(not(windows))]
        let name = "libcuda.so.1";
        let library =
            unsafe { Library::new(name) }.map_err(|e| Error::Unsupported(e.to_string()))?;
        macro_rules! sym {
            ($name:literal, $ty:ty) => {{
                unsafe { library.get::<$ty>(concat!($name, "\0").as_bytes()) }
                    .map(|s| *s)
                    .map_err(|e| Error::Unsupported(format!("{}: {e}", $name)))?
            }};
        }
        let init = sym!("cuInit", Init);
        check_status("cuInit", unsafe { init(0) })?;
        let device_get_uuid = unsafe {
            library
                .get::<DeviceGetUuid>(b"cuDeviceGetUuid_v2\0")
                .or_else(|_| library.get::<DeviceGetUuid>(b"cuDeviceGetUuid\0"))
                .ok()
                .map(|s| *s)
        };
        let device_graph_mem_trim = unsafe {
            library
                .get::<DeviceGraphMemTrim>(b"cuDeviceGraphMemTrim\0")
                .ok()
                .map(|s| *s)
        };
        let syms = CudaSymbols {
            init,
            get_device: sym!("cuDeviceGet", DeviceGet),
            device_get_uuid,
            retain: sym!("cuDevicePrimaryCtxRetain", Retain),
            release_ctx: sym!("cuDevicePrimaryCtxRelease_v2", ReleaseCtx),
            push: sym!("cuCtxPushCurrent_v2", Push),
            pop: sym!("cuCtxPopCurrent_v2", Pop),
            synchronize: sym!("cuCtxSynchronize", Synchronize),
            granularity: sym!("cuMemGetAllocationGranularity", Granularity),
            reserve: sym!("cuMemAddressReserve", Reserve),
            address_free: sym!("cuMemAddressFree", AddressFree),
            create: sym!("cuMemCreate", Create),
            map: sym!("cuMemMap", Map),
            set_access: sym!("cuMemSetAccess", SetAccess),
            unmap: sym!("cuMemUnmap", Unmap),
            release: sym!("cuMemRelease", Release),
            copy_host_async: sym!("cuMemcpyHtoDAsync_v2", CopyHostAsync),
            copy_to_host_async: sym!("cuMemcpyDtoHAsync_v2", CopyToHostAsync),
            memset_d8_async: sym!("cuMemsetD8Async", MemsetD8Async),
            stream_synchronize: sym!("cuStreamSynchronize", EventOp),
            event_create: sym!("cuEventCreate", EventCreate),
            event_record: sym!("cuEventRecord", EventRecord),
            event_query: sym!("cuEventQuery", EventOp),
            event_synchronize: sym!("cuEventSynchronize", EventOp),
            event_destroy: sym!("cuEventDestroy_v2", EventOp),
            stream_wait_event: sym!("cuStreamWaitEvent", StreamWaitEvent),
            is_capturing: sym!("cuStreamIsCapturing", IsCapturing),
            memory_info: sym!("cuMemGetInfo_v2", MemoryInfo),
            device_graph_mem_trim,
        };
        // CUDA registers process exit handlers; unloading libcuda after cuInit is unsafe.
        std::mem::forget(library);
        Ok(syms)
    });
    res.as_ref().map_err(Clone::clone)
}

/// Live CUDA Driver VMM backend bound to one physical GPU ordinal.
pub struct CudaBackend {
    ordinal: i32,
    cu_device: c_int,
    uuid: Option<String>,
    context: usize,
    granularity: usize,
    nvml_free_at_open: usize,
    measured_ctx_overhead: usize,
    syms: &'static CudaSymbols,
}

struct CtxGuard {
    pop: Pop,
}

impl Drop for CtxGuard {
    fn drop(&mut self) {
        let mut popped: Context = std::ptr::null_mut();
        unsafe {
            let _ = (self.pop)(&mut popped);
        }
    }
}

impl CudaBackend {
    /// Open a live CUDA VMM backend on `ordinal`, measuring primary-context overhead via NVML
    /// before and after `cuDevicePrimaryCtxRetain`.
    pub fn open(ordinal: i32) -> Result<Self> {
        if ordinal < 0 {
            return Err(Error::Invalid("CUDA device ordinal must be non-negative"));
        }
        let syms = load_cuda_symbols()?;
        let _ = syms.init;

        // Resolve CUDA device handle and physical GPU UUID BEFORE retaining the primary context
        // (zero context VRAM) so NVML queries bind to the exact physical GPU even under
        // `CUDA_VISIBLE_DEVICES` remapping.
        let mut cu_device: c_int = 0;
        check_status("cuDeviceGet", unsafe {
            (syms.get_device)(&mut cu_device, ordinal)
        })?;
        let uuid = syms.device_get_uuid.and_then(|get_uuid| {
            let mut bytes = [0u8; 16];
            if unsafe { get_uuid(&mut bytes, cu_device) } == CUDA_SUCCESS {
                Some(format_cuda_uuid(bytes))
            } else {
                None
            }
        });

        // Measure NVML free VRAM BEFORE retaining the primary context.
        let nvml_before = query_nvml_free_bytes_for(uuid.as_deref(), ordinal);

        let mut ctx: Context = std::ptr::null_mut();
        check_status("cuDevicePrimaryCtxRetain", unsafe {
            (syms.retain)(&mut ctx, cu_device)
        })?;

        // Measure NVML free VRAM AFTER retaining the primary context on the same physical UUID.
        let nvml_after = query_nvml_free_bytes_for(uuid.as_deref(), ordinal);

        let props = Self::alloc_props(cu_device);
        let mut min_gran: usize = 0;
        let gran_status =
            unsafe { (syms.granularity)(&mut min_gran, &props, CU_MEM_ALLOC_GRANULARITY_MINIMUM) };
        if gran_status != CUDA_SUCCESS {
            unsafe {
                let _ = (syms.release_ctx)(cu_device);
            }
            return Err(Error::Unsupported(format!(
                "CUDA VMM cuMemGetAllocationGranularity failed with CUresult {gran_status}"
            )));
        }
        let granularity = min_gran.max(SLAB_GRANULARITY);

        let backend = Self {
            ordinal,
            cu_device,
            uuid,
            context: ctx as usize,
            granularity,
            nvml_free_at_open: 0,
            measured_ctx_overhead: 0,
            syms,
        };

        // Fallback to cuMemGetInfo if NVML is unavailable in this environment.
        let free_fallback = backend.mem_info().map(|(free, _)| free).unwrap_or(0);
        let nvml_free_at_open = nvml_before
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(free_fallback);
        let measured_ctx_overhead = match (nvml_before, nvml_after) {
            (Some(b), Some(a)) => usize::try_from(b.saturating_sub(a)).unwrap_or(0),
            _ => 0,
        };

        Ok(Self {
            nvml_free_at_open,
            measured_ctx_overhead,
            ..backend
        })
    }

    #[inline]
    fn alloc_props(cu_device: c_int) -> AllocationProperties {
        AllocationProperties {
            kind: CU_MEM_ALLOCATION_TYPE_PINNED,
            handles: 0,
            location: Location {
                kind: CU_MEM_LOCATION_TYPE_DEVICE,
                id: cu_device,
            },
            windows_metadata: std::ptr::null_mut(),
            flags: [0; 8],
        }
    }

    fn push_ctx(&self) -> Result<CtxGuard> {
        check_status("cuCtxPushCurrent_v2", unsafe {
            (self.syms.push)(self.context as Context)
        })?;
        Ok(CtxGuard { pop: self.syms.pop })
    }
}

impl VmmBackend for CudaBackend {
    fn device_ordinal(&self) -> i32 {
        self.ordinal
    }

    fn granularity(&self) -> usize {
        self.granularity
    }

    fn nvml_free_at_open(&self) -> usize {
        self.nvml_free_at_open
    }

    fn measured_ctx_overhead(&self) -> usize {
        self.measured_ctx_overhead
    }

    fn reserve_va(&self, bytes: usize) -> Result<u64> {
        let _ctx = self.push_ctx()?;
        let mut ptr: Pointer = 0;
        check_status("cuMemAddressReserve", unsafe {
            (self.syms.reserve)(&mut ptr, bytes, self.granularity, 0, 0)
        })?;
        Ok(ptr)
    }

    fn free_va(&self, va: u64, bytes: usize) -> Result<()> {
        let _ctx = self.push_ctx()?;
        check_status("cuMemAddressFree", unsafe {
            (self.syms.address_free)(va, bytes)
        })
    }

    fn create_physical(&self, bytes: usize) -> Result<u64> {
        let _ctx = self.push_ctx()?;
        let props = Self::alloc_props(self.cu_device);
        let mut handle: Handle = 0;
        let code = unsafe { (self.syms.create)(&mut handle, bytes, &props, 0) };
        if code == CUDA_ERROR_OUT_OF_MEMORY {
            return Err(Error::OutOfMemory {
                requested_bytes: bytes,
            });
        }
        check_status("cuMemCreate", code)?;
        Ok(handle)
    }

    fn map(&self, va: u64, bytes: usize, handle: u64) -> Result<()> {
        let _ctx = self.push_ctx()?;
        check_status("cuMemMap", unsafe {
            (self.syms.map)(va, bytes, 0, handle, 0)
        })?;
        let access = Access {
            location: Location {
                kind: CU_MEM_LOCATION_TYPE_DEVICE,
                id: self.cu_device,
            },
            flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        };
        if let Err(err) = check_status("cuMemSetAccess", unsafe {
            (self.syms.set_access)(va, bytes, &access, 1)
        }) {
            unsafe {
                let _ = (self.syms.unmap)(va, bytes);
            }
            return Err(err);
        }
        Ok(())
    }

    fn unmap(&self, va: u64, bytes: usize) -> Result<()> {
        let _ctx = self.push_ctx()?;
        check_status("cuMemUnmap", unsafe { (self.syms.unmap)(va, bytes) })
    }

    fn release_physical(&self, handle: u64) -> Result<()> {
        let _ctx = self.push_ctx()?;
        check_status("cuMemRelease", unsafe { (self.syms.release)(handle) })
    }

    fn record_event(&self, stream: u64) -> Result<u64> {
        let _ctx = self.push_ctx()?;
        let mut event: Object = std::ptr::null_mut();
        check_status("cuEventCreate", unsafe {
            (self.syms.event_create)(&mut event, CU_EVENT_DISABLE_TIMING)
        })?;
        if let Err(err) = check_status("cuEventRecord", other_work(stream, || unsafe {
            (self.syms.event_record)(event, stream as usize as Object)
        })) {
            unsafe {
                let _ = (self.syms.event_destroy)(event);
            }
            return Err(err);
        }
        Ok(event as usize as u64)
    }

    fn query_event(&self, event: u64) -> Result<bool> {
        let _ctx = self.push_ctx()?;
        let code = unsafe { (self.syms.event_query)(event as usize as Object) };
        match code {
            CUDA_SUCCESS => Ok(true),
            CUDA_ERROR_NOT_READY => Ok(false),
            other => {
                check_status("cuEventQuery", other)?;
                Ok(true)
            }
        }
    }

    fn sync_event(&self, event: u64) -> Result<()> {
        let _ctx = self.push_ctx()?;
        check_status("cuEventSynchronize", unsafe {
            (self.syms.event_synchronize)(event as usize as Object)
        })
    }

    fn destroy_event(&self, event: u64) -> Result<()> {
        let _ctx = self.push_ctx()?;
        check_status("cuEventDestroy_v2", unsafe {
            (self.syms.event_destroy)(event as usize as Object)
        })
    }

    fn stream_wait_event(&self, stream: u64, event: u64) -> Result<()> {
        let _ctx = self.push_ctx()?;
        check_status("cuStreamWaitEvent", other_work(stream, || unsafe {
            (self.syms.stream_wait_event)(stream as usize as Object, event as usize as Object, 0)
        }))
    }

    fn stream_is_capturing(&self, stream: u64) -> Result<bool> {
        let _ctx = self.push_ctx()?;
        let mut status: c_int = 0;
        check_status("cuStreamIsCapturing", unsafe {
            (self.syms.is_capturing)(stream as usize as Object, &mut status)
        })?;
        Ok(status != 0)
    }

    fn ctx_synchronize(&self) -> Result<()> {
        let _ctx = self.push_ctx()?;
        check_status("cuCtxSynchronize", unsafe { (self.syms.synchronize)() })
    }

    fn copy_dtoh_sync(&self, dst: &mut [u8], src_va: u64, stream: u64) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let _ctx = self.push_ctx()?;
        let stream_obj = stream as usize as Object;
        check_status("cuMemcpyDtoHAsync_v2", other_work(stream, || unsafe {
            (self.syms.copy_to_host_async)(dst.as_mut_ptr().cast(), src_va, dst.len(), stream_obj)
        }))?;
        check_status("cuStreamSynchronize", unsafe {
            (self.syms.stream_synchronize)(stream_obj)
        })
    }

    fn copy_htod_sync(&self, dst_va: u64, src: &[u8], stream: u64) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        let _ctx = self.push_ctx()?;
        let stream_obj = stream as usize as Object;
        check_status("cuMemcpyHtoDAsync_v2", other_work(stream, || unsafe {
            (self.syms.copy_host_async)(dst_va, src.as_ptr().cast(), src.len(), stream_obj)
        }))?;
        check_status("cuStreamSynchronize", unsafe {
            (self.syms.stream_synchronize)(stream_obj)
        })
    }

    fn memset_async(&self, dst_va: u64, value: u8, bytes: usize, stream: u64) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let _ctx = self.push_ctx()?;
        check_status("cuMemsetD8Async", other_work(stream, || unsafe {
            (self.syms.memset_d8_async)(dst_va, value, bytes, stream as usize as Object)
        }))
    }

    fn stream_synchronize(&self, stream: u64) -> Result<()> {
        let _ctx = self.push_ctx()?;
        check_status("cuStreamSynchronize", unsafe {
            (self.syms.stream_synchronize)(stream as usize as Object)
        })
    }

    fn mem_info(&self) -> Result<(usize, usize)> {
        let _ctx = self.push_ctx()?;
        let (mut free, mut total) = (0usize, 0usize);
        check_status("cuMemGetInfo_v2", unsafe {
            (self.syms.memory_info)(&mut free, &mut total)
        })?;
        Ok((free, total))
    }

    fn nvml_free_bytes(&self) -> Option<u64> {
        query_nvml_free_bytes_for(self.uuid.as_deref(), self.ordinal)
    }

    fn nvml_process_used_bytes(&self, pid: u32) -> Option<u64> {
        query_nvml_process_used_bytes_for(self.uuid.as_deref(), self.ordinal, pid)
    }

    fn device_graph_mem_trim(&self) -> Result<()> {
        let Some(trim) = self.syms.device_graph_mem_trim else {
            return Ok(());
        };
        let _ctx = self.push_ctx()?;
        check_status("cuDeviceGraphMemTrim", unsafe { trim(self.cu_device) })
    }
}

// ---------------------------------------------------------------------------
// Deterministic CPU MockBackend for unit testing
// ---------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod mock {
    use super::*;
    use std::collections::{BTreeMap, HashMap};
    use std::sync::{Arc, Mutex};
    use std::sync::atomic::AtomicBool;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct MemsetRecord {
        pub(crate) dst_va: u64,
        pub(crate) value: u8,
        pub(crate) bytes: usize,
        pub(crate) stream: u64,
    }

    #[derive(Clone, Copy)]
    struct PendingMemset {
        seq: u64,
        dst_va: u64,
        bytes: usize,
        stream: u64,
    }

    #[derive(Clone, Copy)]
    struct MockEvent {
        stream: u64,
        seq: u64,
        complete: bool,
    }

    fn is_range_fully_mapped(
        mapped: &BTreeMap<u64, (usize, u64)>,
        start: u64,
        bytes: usize,
    ) -> bool {
        if bytes == 0 {
            return true;
        }
        let Some(end) = start.checked_add(bytes as u64) else {
            return false;
        };
        let mut cursor = start;
        for (&r_start, &(r_len, _)) in mapped.range(..end) {
            let r_end = r_start.saturating_add(r_len as u64);
            if r_end <= cursor {
                continue;
            }
            if r_start > cursor {
                return false;
            }
            cursor = r_end.min(end);
            if cursor >= end {
                return true;
            }
        }
        cursor >= end
    }

    fn ranges_overlap(a_start: u64, a_len: usize, b_start: u64, b_len: usize) -> bool {
        if a_len == 0 || b_len == 0 {
            return false;
        }
        let a_end = a_start.saturating_add(a_len as u64);
        let b_end = b_start.saturating_add(b_len as u64);
        a_start < b_end && b_start < a_end
    }

    struct MockState {
        next_va: u64,
        next_handle: u64,
        next_event: u64,
        next_op_seq: u64,
        reserved_vas: BTreeMap<u64, usize>,
        physical_handles: HashMap<u64, usize>,
        mapped_ranges: BTreeMap<u64, (usize, u64)>,
        events: HashMap<u64, MockEvent>,
        memset_calls: Vec<MemsetRecord>,
        pending_memsets: Vec<PendingMemset>,
        stream_sync_calls: Vec<u64>,
        allocated_bytes: usize,
        extra_driver_used_bytes: usize,
        foreign_used_bytes: usize,
        graph_mem_trim_calls: usize,
        sync_event_calls: usize,
        ctx_synchronize_calls: usize,
        dtoh_calls: usize,
        unmap_counts: HashMap<u64, usize>,
        stream_wait_events: Vec<(u64, u64)>,
        fail_next_record_event: Option<Error>,
        fail_next_query_event: Option<Error>,
        fail_next_sync_event: Option<Error>,
        fail_next_stream_wait: Option<Error>,
        fail_next_memset: Option<Error>,
        fail_next_stream_sync: Option<Error>,
        fail_next_map_on_call: Option<usize>,
        map_calls: usize,
        create_physical_calls: usize,
        total_map_calls: usize,
        total_unmap_calls: usize,
        total_release_physical_calls: usize,
        total_free_va_calls: usize,
        on_create_physical: Option<Arc<dyn Fn() + Send + Sync>>,
    }

    pub(crate) struct MockBackend {
        ordinal: i32,
        granularity: usize,
        total_capacity: usize,
        ctx_overhead: usize,
        events_start_pending: AtomicBool,
        state: Mutex<MockState>,
        on_sync_event: Mutex<Option<Box<dyn Fn(u64) + Send + Sync>>>,
        on_stream_sync: Mutex<Option<Box<dyn Fn(u64) + Send + Sync>>>,
    }

    impl MockBackend {
        pub(crate) fn new(ordinal: i32, total_capacity: usize, ctx_overhead: usize) -> Self {
            Self {
                ordinal,
                granularity: SLAB_GRANULARITY,
                total_capacity,
                ctx_overhead,
                events_start_pending: AtomicBool::new(false),
                state: Mutex::new(MockState {
                    next_va: 0x1000_0000_0000,
                    next_handle: 1,
                    next_event: 1,
                    next_op_seq: 1,
                    reserved_vas: BTreeMap::new(),
                    physical_handles: HashMap::new(),
                    mapped_ranges: BTreeMap::new(),
                    events: HashMap::new(),
                    memset_calls: Vec::new(),
                    pending_memsets: Vec::new(),
                    stream_sync_calls: Vec::new(),
                    allocated_bytes: 0,
                    extra_driver_used_bytes: 0,
                    foreign_used_bytes: 0,
                    graph_mem_trim_calls: 0,
                    sync_event_calls: 0,
                    ctx_synchronize_calls: 0,
                    dtoh_calls: 0,
                    unmap_counts: HashMap::new(),
                    stream_wait_events: Vec::new(),
                    fail_next_record_event: None,
                    fail_next_query_event: None,
                    fail_next_sync_event: None,
                    fail_next_stream_wait: None,
                    fail_next_memset: None,
                    fail_next_stream_sync: None,
                    fail_next_map_on_call: None,
                    map_calls: 0,
                    create_physical_calls: 0,
                    total_map_calls: 0,
                    total_unmap_calls: 0,
                    total_release_physical_calls: 0,
                    total_free_va_calls: 0,
                    on_create_physical: None,
                }),
                on_sync_event: Mutex::new(None),
                on_stream_sync: Mutex::new(None),
            }
        }

        pub(crate) fn set_events_start_pending(&self, pending: bool) {
            self.events_start_pending.store(pending, Ordering::Release);
        }

        pub(crate) fn set_on_sync_event(&self, cb: impl Fn(u64) + Send + Sync + 'static) {
            *self.on_sync_event.lock().unwrap() = Some(Box::new(cb));
        }

        pub(crate) fn set_on_stream_sync(&self, cb: impl Fn(u64) + Send + Sync + 'static) {
            *self.on_stream_sync.lock().unwrap() = Some(Box::new(cb));
        }

        pub(crate) fn memset_calls(&self) -> Vec<MemsetRecord> {
            self.state.lock().unwrap().memset_calls.clone()
        }

        pub(crate) fn clear_memset_calls(&self) {
            self.state.lock().unwrap().memset_calls.clear();
        }

        pub(crate) fn stream_sync_calls(&self) -> Vec<u64> {
            self.state.lock().unwrap().stream_sync_calls.clone()
        }

        pub(crate) fn set_fail_next_stream_wait(&self, err: Option<Error>) {
            self.state.lock().unwrap().fail_next_stream_wait = err;
        }

        pub(crate) fn set_fail_next_memset(&self, err: Option<Error>) {
            self.state.lock().unwrap().fail_next_memset = err;
        }

        pub(crate) fn set_fail_next_stream_sync(&self, err: Option<Error>) {
            self.state.lock().unwrap().fail_next_stream_sync = err;
        }

        pub(crate) fn allocated_bytes(&self) -> usize {
            self.state.lock().unwrap().allocated_bytes
        }

        pub(crate) fn physical_handle_count(&self) -> usize {
            self.state.lock().unwrap().physical_handles.len()
        }

        #[allow(dead_code)]
        pub(crate) fn sync_event_calls(&self) -> usize {
            self.state.lock().unwrap().sync_event_calls
        }

        pub(crate) fn graph_mem_trim_calls(&self) -> usize {
            self.state.lock().unwrap().graph_mem_trim_calls
        }

        #[allow(dead_code)]
        pub(crate) fn dtoh_calls(&self) -> usize {
            self.state.lock().unwrap().dtoh_calls
        }

        pub(crate) fn unmap_count(&self, va: u64) -> usize {
            *self.state.lock().unwrap().unmap_counts.get(&va).unwrap_or(&0)
        }

        pub(crate) fn is_mapped(&self, va: u64) -> bool {
            self.state.lock().unwrap().mapped_ranges.contains_key(&va)
        }

        pub(crate) fn stream_wait_events(&self) -> Vec<(u64, u64)> {
            self.state.lock().unwrap().stream_wait_events.clone()
        }

        pub(crate) fn set_event_complete(&self, event: u64, complete: bool) {
            let mut st = self.state.lock().unwrap();
            if let Some(ev) = st.events.get_mut(&event) {
                ev.complete = complete;
                if complete {
                    let (stream, seq) = (ev.stream, ev.seq);
                    st.pending_memsets
                        .retain(|m| !(m.stream == stream && m.seq <= seq));
                }
            }
        }

        pub(crate) fn complete_all_pending_events(&self) {
            let mut st = self.state.lock().unwrap();
            let completed: Vec<(u64, u64)> = st
                .events
                .values_mut()
                .map(|ev| {
                    ev.complete = true;
                    (ev.stream, ev.seq)
                })
                .collect();
            for (stream, seq) in completed {
                st.pending_memsets
                    .retain(|m| !(m.stream == stream && m.seq <= seq));
            }
        }

        pub(crate) fn set_fail_next_record_event(&self, err: Option<Error>) {
            self.state.lock().unwrap().fail_next_record_event = err;
        }

        pub(crate) fn set_fail_next_query_event(&self, err: Option<Error>) {
            self.state.lock().unwrap().fail_next_query_event = err;
        }

        pub(crate) fn set_fail_next_sync_event(&self, err: Option<Error>) {
            self.state.lock().unwrap().fail_next_sync_event = err;
        }

        pub(crate) fn set_fail_map_on_call(&self, call_idx_1based: Option<usize>) {
            let mut st = self.state.lock().unwrap();
            st.map_calls = 0;
            st.fail_next_map_on_call = call_idx_1based;
        }

        pub(crate) fn set_on_create_physical(&self, cb: Option<Arc<dyn Fn() + Send + Sync>>) {
            self.state.lock().unwrap().on_create_physical = cb;
        }

        pub(crate) fn set_extra_driver_used_bytes(&self, bytes: usize) {
            self.state.lock().unwrap().extra_driver_used_bytes = bytes;
        }

        pub(crate) fn set_foreign_used_bytes(&self, bytes: usize) {
            self.state.lock().unwrap().foreign_used_bytes = bytes;
        }

        pub(crate) fn ctx_synchronize_calls(&self) -> usize {
            self.state.lock().unwrap().ctx_synchronize_calls
        }

        pub(crate) fn create_physical_calls(&self) -> usize {
            self.state.lock().unwrap().create_physical_calls
        }

        pub(crate) fn total_map_calls(&self) -> usize {
            self.state.lock().unwrap().total_map_calls
        }

        pub(crate) fn total_unmap_calls(&self) -> usize {
            self.state.lock().unwrap().total_unmap_calls
        }

        pub(crate) fn total_release_physical_calls(&self) -> usize {
            self.state.lock().unwrap().total_release_physical_calls
        }

        pub(crate) fn total_free_va_calls(&self) -> usize {
            self.state.lock().unwrap().total_free_va_calls
        }
    }

    impl VmmBackend for MockBackend {
        fn device_ordinal(&self) -> i32 {
            self.ordinal
        }

        fn granularity(&self) -> usize {
            self.granularity
        }

        fn nvml_free_at_open(&self) -> usize {
            self.total_capacity
        }

        fn measured_ctx_overhead(&self) -> usize {
            self.ctx_overhead
        }

        fn reserve_va(&self, bytes: usize) -> Result<u64> {
            let mut st = self.state.lock().unwrap();
            let va = st.next_va;
            st.next_va = st
                .next_va
                .saturating_add(bytes.max(self.granularity) as u64);
            st.reserved_vas.insert(va, bytes);
            Ok(va)
        }

        fn free_va(&self, va: u64, bytes: usize) -> Result<()> {
            let mut st = self.state.lock().unwrap();
            if st.reserved_vas.get(&va).is_some_and(|&reserved| reserved != bytes) {
                return Err(Error::Invalid("mock free of a part of the reserved addresses"));
            }
            st.reserved_vas.remove(&va);
            st.total_free_va_calls += 1;
            Ok(())
        }

        fn create_physical(&self, bytes: usize) -> Result<u64> {
            let hook = self.state.lock().unwrap().on_create_physical.clone();
            if let Some(cb) = hook {
                cb();
            }
            let mut st = self.state.lock().unwrap();
            let used = st
                .allocated_bytes
                .saturating_add(self.ctx_overhead)
                .saturating_add(st.extra_driver_used_bytes)
                .saturating_add(st.foreign_used_bytes);
            if used.saturating_add(bytes) > self.total_capacity {
                return Err(Error::OutOfMemory {
                    requested_bytes: bytes,
                });
            }
            let h = st.next_handle;
            st.next_handle += 1;
            st.create_physical_calls += 1;
            st.physical_handles.insert(h, bytes);
            st.allocated_bytes += bytes;
            Ok(h)
        }

        fn map(&self, va: u64, bytes: usize, handle: u64) -> Result<()> {
            let mut st = self.state.lock().unwrap();
            st.map_calls += 1;
            st.total_map_calls += 1;
            if st.fail_next_map_on_call == Some(st.map_calls) {
                st.fail_next_map_on_call = None;
                return Err(Error::Cuda {
                    operation: "mock_cuMemMap",
                    code: 999,
                });
            }
            if !st.physical_handles.contains_key(&handle) {
                return Err(Error::Invalid("mock map of unknown handle"));
            }
            st.mapped_ranges.insert(va, (bytes, handle));
            Ok(())
        }

        fn unmap(&self, va: u64, bytes: usize) -> Result<()> {
            let mut st = self.state.lock().unwrap();
            if st
                .pending_memsets
                .iter()
                .any(|m| ranges_overlap(va, bytes, m.dst_va, m.bytes))
            {
                return Err(Error::DeviceFault {
                    operation: "mock_cuMemUnmap_with_unsynchronized_memset",
                    code: 700,
                });
            }
            st.mapped_ranges.remove(&va);
            st.total_unmap_calls += 1;
            *st.unmap_counts.entry(va).or_insert(0) += 1;
            Ok(())
        }

        fn release_physical(&self, handle: u64) -> Result<()> {
            let mut st = self.state.lock().unwrap();
            st.total_release_physical_calls += 1;
            if let Some(bytes) = st.physical_handles.remove(&handle) {
                st.allocated_bytes = st.allocated_bytes.saturating_sub(bytes);
            }
            Ok(())
        }

        fn record_event(&self, stream: u64) -> Result<u64> {
            let mut st = self.state.lock().unwrap();
            if let Some(err) = st.fail_next_record_event.take() {
                return Err(err);
            }
            let ev = st.next_event;
            st.next_event += 1;
            let seq = st.next_op_seq;
            st.next_op_seq += 1;
            let complete = !self.events_start_pending.load(Ordering::Acquire);
            st.events.insert(
                ev,
                MockEvent {
                    stream,
                    seq,
                    complete,
                },
            );
            Ok(ev)
        }

        fn query_event(&self, event: u64) -> Result<bool> {
            let mut st = self.state.lock().unwrap();
            if let Some(err) = st.fail_next_query_event.take() {
                return Err(err);
            }
            if let Some(&ev) = st.events.get(&event) {
                if ev.complete {
                    st.pending_memsets
                        .retain(|m| !(m.stream == ev.stream && m.seq <= ev.seq));
                }
                Ok(ev.complete)
            } else {
                Ok(true)
            }
        }

        fn sync_event(&self, event: u64) -> Result<()> {
            if let Some(cb) = self.on_sync_event.lock().unwrap().as_ref() {
                cb(event);
            }
            let mut st = self.state.lock().unwrap();
            st.sync_event_calls += 1;
            if let Some(err) = st.fail_next_sync_event.take() {
                return Err(err);
            }
            if let Some(ev) = st.events.get_mut(&event) {
                ev.complete = true;
                let (stream, seq) = (ev.stream, ev.seq);
                st.pending_memsets
                    .retain(|m| !(m.stream == stream && m.seq <= seq));
            }
            Ok(())
        }

        fn destroy_event(&self, event: u64) -> Result<()> {
            let mut st = self.state.lock().unwrap();
            st.events.remove(&event);
            Ok(())
        }

        fn stream_wait_event(&self, stream: u64, event: u64) -> Result<()> {
            let mut st = self.state.lock().unwrap();
            if let Some(err) = st.fail_next_stream_wait.take() {
                return Err(err);
            }
            st.stream_wait_events.push((stream, event));
            Ok(())
        }

        fn stream_is_capturing(&self, _stream: u64) -> Result<bool> {
            Ok(false)
        }

        fn ctx_synchronize(&self) -> Result<()> {
            let mut st = self.state.lock().unwrap();
            st.ctx_synchronize_calls += 1;
            for ev in st.events.values_mut() {
                ev.complete = true;
            }
            st.pending_memsets.clear();
            Ok(())
        }

        fn copy_dtoh_sync(&self, dst: &mut [u8], _src_va: u64, _stream: u64) -> Result<()> {
            let mut st = self.state.lock().unwrap();
            st.dtoh_calls += 1;
            for (i, b) in dst.iter_mut().enumerate() {
                *b = (i & 0xff) as u8;
            }
            Ok(())
        }

        fn copy_htod_sync(&self, _dst_va: u64, _src: &[u8], _stream: u64) -> Result<()> {
            Ok(())
        }

        fn memset_async(
            &self,
            dst_va: u64,
            value: u8,
            bytes: usize,
            stream: u64,
        ) -> Result<()> {
            if bytes == 0 {
                return Ok(());
            }
            let mut st = self.state.lock().unwrap();
            if let Some(err) = st.fail_next_memset.take() {
                return Err(err);
            }
            if !is_range_fully_mapped(&st.mapped_ranges, dst_va, bytes) {
                return Err(Error::DeviceFault {
                    operation: "mock_cuMemsetD8Async_unmapped",
                    code: 700,
                });
            }
            let seq = st.next_op_seq;
            st.next_op_seq += 1;
            st.memset_calls.push(MemsetRecord {
                dst_va,
                value,
                bytes,
                stream,
            });
            st.pending_memsets.push(PendingMemset {
                seq,
                dst_va,
                bytes,
                stream,
            });
            Ok(())
        }

        fn stream_synchronize(&self, stream: u64) -> Result<()> {
            if let Some(cb) = self.on_stream_sync.lock().unwrap().as_ref() {
                cb(stream);
            }
            let mut st = self.state.lock().unwrap();
            st.stream_sync_calls.push(stream);
            if let Some(err) = st.fail_next_stream_sync.take() {
                return Err(err);
            }
            st.pending_memsets.retain(|m| m.stream != stream);
            for ev in st.events.values_mut() {
                if ev.stream == stream {
                    ev.complete = true;
                }
            }
            Ok(())
        }

        fn mem_info(&self) -> Result<(usize, usize)> {
            let st = self.state.lock().unwrap();
            let used = st
                .allocated_bytes
                .saturating_add(self.ctx_overhead)
                .saturating_add(st.extra_driver_used_bytes)
                .saturating_add(st.foreign_used_bytes);
            let free = self.total_capacity.saturating_sub(used);
            Ok((free, self.total_capacity))
        }

        fn nvml_free_bytes(&self) -> Option<u64> {
            self.mem_info().ok().map(|(free, _)| free as u64)
        }

        fn nvml_process_used_bytes(&self, _pid: u32) -> Option<u64> {
            let st = self.state.lock().unwrap();
            Some(
                st.allocated_bytes
                    .saturating_add(self.ctx_overhead)
                    .saturating_add(st.extra_driver_used_bytes) as u64,
            )
        }

        fn device_graph_mem_trim(&self) -> Result<()> {
            self.state.lock().unwrap().graph_mem_trim_calls += 1;
            Ok(())
        }
    }
}

/// Process-wide monotonic identity generator for regions, plans, arenas, and owners.
pub(crate) fn next_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}
