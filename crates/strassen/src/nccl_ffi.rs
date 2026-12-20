//! Localized FFI boundary for NVIDIA NCCL 2.x (`libnccl.so.2`), dynamically loaded via
//! `libloading` with zero compile-time NCCL SDK dependency and zero Python/PyTorch involvement.
//!
//! Together with `cuda_ffi`, this is the only module in `strassen` permitted to contain `unsafe`
//! code; all callers (`ulysses`, `bench_ulysses`, etc.) remain `#![deny(unsafe_code)]`.

#![allow(unsafe_code)]

use std::cell::Cell;
use std::collections::BTreeMap;
use std::ffi::{CStr, c_char, c_int, c_void};
#[cfg(not(target_os = "windows"))]
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, RwLockReadGuard};
use std::time::{Duration, Instant};

use libloading::Library;

use crate::cuda_ffi::{CuDevicePtr, CuStream, StreamHandle};
use crate::{Error, Result};

/// Default upper bound on simultaneously live NCCL communicators per physical GPU (`var-047`).
pub const DEFAULT_MAX_LIVE_COMMS_PER_GPU: usize = 2;

/// NVIDIA `ncclCommMemStat_t` numeric codes (NCCL 2.x C ABI).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NcclCommMemStat {
    /// Allocated GPU memory that can be suspended (bytes).
    GpuMemSuspend = 0,
    /// Whether GPU memory is currently suspended (`0 = active`, `1 = suspended`).
    GpuMemSuspended = 1,
    /// Allocated GPU memory that cannot be suspended (bytes).
    GpuMemPersist = 2,
    /// Total allocated GPU memory tracked by NCCL for this communicator (bytes).
    GpuMemTotal = 3,
}

/// Configuration for initializing an [`NcclWorld`] clique (`var-047`).
///
/// NCCL graph/local buffer registration (`NCCL_GRAPH_REGISTER=0`, `NCCL_LOCAL_REGISTER=0`) and
/// upfront peer connect (`NCCL_RUNTIME_CONNECT=0`) are unconditionally imposed by Engine's launch
/// seal before worker `exec` to prevent NVIDIA/nccl#2362 multi-segment VMM aliasing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NcclWorldConfig {
    /// Run a 1-byte warm-up `ncclAllReduce` plus pairwise grouped `ncclSend`/`ncclRecv` immediately
    /// after `ncclCommInitAll` so NCCL connects all collective and P2P peer channels and allocates
    /// its GPU buffers before we debit `ExternalVramKind::NcclComm`.
    pub warmup_exchange: bool,
    /// Maximum simultaneously live communicators allowed on any participating GPU (`None` uses
    /// [`DEFAULT_MAX_LIVE_COMMS_PER_GPU`]).
    pub max_live_comms_per_gpu: Option<usize>,
}

impl Default for NcclWorldConfig {
    fn default() -> Self {
        Self {
            warmup_exchange: true,
            max_live_comms_per_gpu: None,
        }
    }
}

/// Bounded per-GPU tracker of simultaneously live NCCL communicators (`var-047`).
#[derive(Debug)]
pub struct LiveCommLimiter {
    default_max_per_gpu: usize,
    counts: Mutex<BTreeMap<c_int, usize>>,
}

/// RAII slot lease decrementing per-GPU live communicator counts on drop.
#[derive(Debug)]
pub struct LiveCommSlotGuard {
    limiter: Arc<LiveCommLimiter>,
    devices: Vec<c_int>,
}

impl Drop for LiveCommSlotGuard {
    fn drop(&mut self) {
        let mut counts = self
            .limiter
            .counts
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for &dev in &self.devices {
            if let Some(c) = counts.get_mut(&dev) {
                if *c <= 1 {
                    counts.remove(&dev);
                } else {
                    *c -= 1;
                }
            }
        }
    }
}

impl LiveCommLimiter {
    /// Construct a per-GPU live communicator limiter with `default_max_per_gpu` (`>= 1`).
    pub fn new(default_max_per_gpu: usize) -> Arc<Self> {
        Arc::new(Self {
            default_max_per_gpu: default_max_per_gpu.max(1),
            counts: Mutex::new(BTreeMap::new()),
        })
    }

    /// Current live communicator count on `device`.
    pub fn live_count(&self, device: c_int) -> usize {
        self.counts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&device)
            .copied()
            .unwrap_or(0)
    }

    /// Atomically reserve one communicator slot on every GPU in `devices`, rejecting cleanly if
    /// any GPU is already at its per-GPU live communicator limit (`var-047`).
    pub fn try_acquire(
        self: &Arc<Self>,
        devices: &[c_int],
        max_override: Option<usize>,
    ) -> Result<LiveCommSlotGuard> {
        let limit = max_override.unwrap_or(self.default_max_per_gpu).max(1);
        let mut counts = self.counts.lock().unwrap_or_else(|e| e.into_inner());
        for &dev in devices {
            let cur = counts.get(&dev).copied().unwrap_or(0);
            if cur >= limit {
                return Err(Error::Config(format!(
                    "GPU {dev} already has {cur} live NCCL communicators (max {limit} per GPU); evict idle cliques before creating another communicator"
                )));
            }
        }
        for &dev in devices {
            *counts.entry(dev).or_insert(0) += 1;
        }
        Ok(LiveCommSlotGuard {
            limiter: Arc::clone(self),
            devices: devices.to_vec(),
        })
    }
}

/// Process-wide per-GPU live NCCL communicator limiter (`var-047`).
pub fn global_live_comm_limiter() -> &'static Arc<LiveCommLimiter> {
    static LIMITER: OnceLock<Arc<LiveCommLimiter>> = OnceLock::new();
    LIMITER.get_or_init(|| LiveCommLimiter::new(DEFAULT_MAX_LIVE_COMMS_PER_GPU))
}

fn next_nccl_world_tag() -> u64 {
    static NEXT_TAG: AtomicU64 = AtomicU64::new(1);
    NEXT_TAG.fetch_add(1, Ordering::Relaxed)
}

/// NCCL result code (`0 == ncclSuccess`).
pub type NcclResult = c_int;
/// Opaque NCCL communicator handle (`ncclComm_t`).
pub type NcclComm = *mut c_void;

/// `ncclSuccess`.
const NCCL_SUCCESS: NcclResult = 0;

/// `ncclInProgress` (NCCL 2.x async/revoke operation still executing).
pub const NCCL_IN_PROGRESS: NcclResult = 7;

/// Default flags value passed to `ncclCommRevoke` (NCCL >= 2.28 / 2.32.3).
pub const NCCL_REVOKE_DEFAULT: c_int = 0;

/// NVIDIA `ncclDataType_t` numeric codes (NCCL 2.x C ABI).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NcclDataType {
    Int8 = 0,
    Uint8 = 1,
    Int32 = 2,
    Uint32 = 3,
    Int64 = 4,
    Uint64 = 5,
    Float16 = 6,
    Float32 = 7,
    Float64 = 8,
    Bfloat16 = 9,
}

impl NcclDataType {
    /// Element size in bytes for this NCCL datatype.
    #[inline]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::Int8 | Self::Uint8 => 1,
            Self::Float16 | Self::Bfloat16 => 2,
            Self::Int32 | Self::Uint32 | Self::Float32 => 4,
            Self::Int64 | Self::Uint64 | Self::Float64 => 8,
        }
    }
}

/// NVIDIA `ncclRedOp_t` numeric codes (NCCL 2.x C ABI).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NcclRedOp {
    Sum = 0,
    Prod = 1,
    Max = 2,
    Min = 3,
    Avg = 4,
}

/// Exact `ncclUniqueId` C ABI layout (`char internal[128]` in `nccl.h`).
/// Minted ONLY by the gang's rank-0 worker process (`cl-1444`, Owner decision D2 2026-12-18) so
/// `Engine::NodeScheduler` stays 100% zero-CUDA / zero-libnccl.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NcclUniqueId {
    pub internal: [u8; 128],
}

impl Default for NcclUniqueId {
    fn default() -> Self {
        Self { internal: [0u8; 128] }
    }
}

/// Conservative per-rank NCCL communicator VRAM estimate (`var-047`, PCIe/NVLink measured baseline)
/// debited from each GPU's capacity when `ncclCommMemStats` is unavailable.
pub fn estimated_nccl_comm_vram_bytes(world_size: usize) -> u64 {
    match world_size {
        0 | 1 => 0,
        2 => 24 << 20,
        3..=4 => 64 << 20,
        _ => 144 << 20,
    }
}

type FnNcclGetVersion = unsafe extern "C" fn(*mut c_int) -> NcclResult;
type FnNcclGetErrorString = unsafe extern "C" fn(NcclResult) -> *const c_char;
type FnNcclGetUniqueId = unsafe extern "C" fn(*mut NcclUniqueId) -> NcclResult;
type FnNcclCommInitRank =
    unsafe extern "C" fn(*mut NcclComm, c_int, NcclUniqueId, c_int) -> NcclResult;
type FnNcclCommInitAll = unsafe extern "C" fn(*mut NcclComm, c_int, *const c_int) -> NcclResult;
type FnNcclCommDestroy = unsafe extern "C" fn(NcclComm) -> NcclResult;
type FnNcclCommAbort = unsafe extern "C" fn(NcclComm) -> NcclResult;
type FnNcclCommGetAsyncError = unsafe extern "C" fn(NcclComm, *mut NcclResult) -> NcclResult;
type FnNcclCommRevoke = unsafe extern "C" fn(NcclComm, c_int) -> NcclResult;
type FnNcclCommMemStats = unsafe extern "C" fn(NcclComm, c_int, *mut u64) -> NcclResult;
type FnNcclGroupStart = unsafe extern "C" fn() -> NcclResult;
type FnNcclGroupEnd = unsafe extern "C" fn() -> NcclResult;
type FnNcclSend =
    unsafe extern "C" fn(*const c_void, usize, c_int, c_int, NcclComm, CuStream) -> NcclResult;
type FnNcclRecv =
    unsafe extern "C" fn(*mut c_void, usize, c_int, c_int, NcclComm, CuStream) -> NcclResult;
type FnNcclAllReduce = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    usize,
    c_int,
    c_int,
    NcclComm,
    CuStream,
) -> NcclResult;
type FnNcclAllGather = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    usize,
    c_int,
    NcclComm,
    CuStream,
) -> NcclResult;
type FnNcclBroadcast = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    usize,
    c_int,
    c_int,
    NcclComm,
    CuStream,
) -> NcclResult;

/// Dynamically loaded NVIDIA NCCL 2.x C-ABI dispatch table (`libnccl.so.2`).
pub struct NcclLib {
    _lib: Library,
    loaded_from: String,
    nccl_get_version: FnNcclGetVersion,
    nccl_get_error_string: FnNcclGetErrorString,
    nccl_get_unique_id: Option<FnNcclGetUniqueId>,
    nccl_comm_init_rank: Option<FnNcclCommInitRank>,
    nccl_comm_init_all: FnNcclCommInitAll,
    nccl_comm_destroy: FnNcclCommDestroy,
    nccl_comm_abort: Option<FnNcclCommAbort>,
    nccl_comm_get_async_error: Option<FnNcclCommGetAsyncError>,
    nccl_comm_revoke: Option<FnNcclCommRevoke>,
    nccl_comm_mem_stats: Option<FnNcclCommMemStats>,
    nccl_group_start: FnNcclGroupStart,
    nccl_group_end: FnNcclGroupEnd,
    nccl_send: FnNcclSend,
    nccl_recv: FnNcclRecv,
    nccl_all_reduce: FnNcclAllReduce,
    nccl_all_gather: FnNcclAllGather,
    nccl_broadcast: FnNcclBroadcast,
}

// SAFETY: NCCL C-ABI function pointers are process-global and thread-safe when invoked following
// NCCL's per-rank/per-thread group and stream ordering rules.
unsafe impl Send for NcclLib {}
// SAFETY: Same process-global NCCL symbol table guarantee as `Send`.
unsafe impl Sync for NcclLib {}

impl NcclLib {
    /// Dynamically load and pin `libnccl.so.2` in a process-wide [`OnceLock`], checking standard
    /// loader paths and common CUDA / system library directories when `LD_LIBRARY_PATH` is unset.
    ///
    /// Keeping `libnccl.so.2` pinned for the lifetime of the process guarantees `dlclose` is never
    /// called while NCCL background threads (such as `bootstrapRoot` spawned by `ncclGetUniqueId`)
    /// are still executing.
    ///
    /// On Windows, returns [`Error::Unsupported`] because NVIDIA NCCL is Linux-only.
    pub fn load() -> Result<&'static Self> {
        #[cfg(target_os = "windows")]
        {
            Err(Error::Unsupported(
                "NCCL multi-GPU Ulysses is Linux-only".to_owned(),
            ))
        }
        #[cfg(not(target_os = "windows"))]
        {
            static GLOBAL: OnceLock<std::result::Result<NcclLib, String>> = OnceLock::new();
            match GLOBAL.get_or_init(Self::load_uncached) {
                Ok(lib) => Ok(lib),
                Err(msg) => Err(Error::CudaUnavailable(msg.clone())),
            }
        }
    }

    #[cfg(not(target_os = "windows"))]
    fn load_uncached() -> std::result::Result<Self, String> {
        let candidates = discover_nccl_candidates();
        let mut errors = Vec::new();
        let mut loaded: Option<(Library, String)> = None;

        for candidate in candidates {
            // SAFETY: Loading NVIDIA's `libnccl.so.2` shared library using OS dynamic loader.
            match unsafe { Library::new(&candidate) } {
                Ok(lib) => {
                    loaded = Some((lib, candidate));
                    break;
                }
                Err(err) if errors.len() < 4 => errors.push(format!("{candidate}: {err}")),
                Err(_) => {}
            }
        }

        let (lib, loaded_from) = loaded.ok_or_else(|| {
            format!(
                "failed to dynamically load libnccl.so.2 (set LD_LIBRARY_PATH): {}",
                errors.join("; ")
            )
        })?;

        macro_rules! sym {
            ($name:literal, $ty:ty) => {{
                // SAFETY: Symbol names and C-ABI signatures match NVIDIA `nccl.h` 2.x.
                *unsafe { lib.get::<$ty>($name) }.map_err(|e| {
                    format!(
                        "missing NCCL symbol {} in {loaded_from}: {e}",
                        String::from_utf8_lossy($name)
                    )
                })?
            }};
        }

        macro_rules! opt_sym {
            ($name:literal, $ty:ty) => {{
                // SAFETY: Optional symbol names and C-ABI signatures match NVIDIA `nccl.h` 2.x.
                unsafe { lib.get::<$ty>($name) }.ok().map(|s| *s)
            }};
        }

        Ok(Self {
            nccl_get_version: sym!(b"ncclGetVersion\0", FnNcclGetVersion),
            nccl_get_error_string: sym!(b"ncclGetErrorString\0", FnNcclGetErrorString),
            nccl_get_unique_id: opt_sym!(b"ncclGetUniqueId\0", FnNcclGetUniqueId),
            nccl_comm_init_rank: opt_sym!(b"ncclCommInitRank\0", FnNcclCommInitRank),
            nccl_comm_init_all: sym!(b"ncclCommInitAll\0", FnNcclCommInitAll),
            nccl_comm_destroy: sym!(b"ncclCommDestroy\0", FnNcclCommDestroy),
            nccl_comm_abort: opt_sym!(b"ncclCommAbort\0", FnNcclCommAbort),
            nccl_comm_get_async_error: opt_sym!(b"ncclCommGetAsyncError\0", FnNcclCommGetAsyncError),
            nccl_comm_revoke: opt_sym!(b"ncclCommRevoke\0", FnNcclCommRevoke),
            nccl_comm_mem_stats: opt_sym!(b"ncclCommMemStats\0", FnNcclCommMemStats),
            nccl_group_start: sym!(b"ncclGroupStart\0", FnNcclGroupStart),
            nccl_group_end: sym!(b"ncclGroupEnd\0", FnNcclGroupEnd),
            nccl_send: sym!(b"ncclSend\0", FnNcclSend),
            nccl_recv: sym!(b"ncclRecv\0", FnNcclRecv),
            nccl_all_reduce: sym!(b"ncclAllReduce\0", FnNcclAllReduce),
            nccl_all_gather: sym!(b"ncclAllGather\0", FnNcclAllGather),
            nccl_broadcast: sym!(b"ncclBroadcast\0", FnNcclBroadcast),
            loaded_from,
            _lib: lib,
        })
    }

    /// Library name or path from which `libnccl.so.2` was loaded.
    pub fn loaded_from(&self) -> &str {
        &self.loaded_from
    }

    /// True if the loaded `libnccl.so.2` exports `ncclCommRevoke` (NCCL >= 2.28 / 2.32.3).
    #[inline]
    pub fn has_comm_revoke(&self) -> bool {
        self.nccl_comm_revoke.is_some()
    }

    /// True if the loaded `libnccl.so.2` exports `ncclCommAbort`.
    #[inline]
    pub fn has_comm_abort(&self) -> bool {
        self.nccl_comm_abort.is_some()
    }

    /// True if the loaded `libnccl.so.2` exports `ncclCommMemStats` (`var-047`).
    #[inline]
    pub fn has_comm_mem_stats(&self) -> bool {
        self.nccl_comm_mem_stats.is_some()
    }

    /// Query `ncclCommMemStats(comm, stat, &value)` when exported by `libnccl.so.2`.
    /// Returns `Ok(None)` cleanly on older NCCL versions that do not export `ncclCommMemStats`.
    ///
    /// # Safety
    /// `comm` must either be null or a valid, live NCCL communicator handle created by this library.
    pub unsafe fn comm_mem_stat(
        &self,
        comm: NcclComm,
        stat: NcclCommMemStat,
    ) -> Result<Option<u64>> {
        let Some(f) = self.nccl_comm_mem_stats else {
            return Ok(None);
        };
        if comm.is_null() {
            return Ok(None);
        }
        let mut value: u64 = 0;
        // SAFETY: `comm` is a live communicator handle and `value` is a valid out-pointer.
        let rc = unsafe { f(comm, stat as c_int, &mut value) };
        if rc != NCCL_SUCCESS {
            return Err(Error::Kernel(format!(
                "ncclCommMemStats({stat:?}) failed with ncclResult {rc}: {}",
                self.error_string(rc)
            )));
        }
        Ok(Some(value))
    }

    /// Query the linked NCCL version integer (e.g. `22105` for NCCL 2.21.5).
    pub fn version(&self) -> Result<i32> {
        let mut version: c_int = 0;
        // SAFETY: `version` is a valid out-pointer.
        let rc = unsafe { (self.nccl_get_version)(&mut version) };
        self.check("ncclGetVersion", rc)?;
        Ok(version)
    }

    /// Resolve a human-readable NCCL error string via `ncclGetErrorString`.
    pub fn error_string(&self, code: NcclResult) -> String {
        // SAFETY: `ncclGetErrorString` returns a static NUL-terminated C string.
        let ptr = unsafe { (self.nccl_get_error_string)(code) };
        if ptr.is_null() {
            return format!("ncclResult({code})");
        }
        // SAFETY: Non-null static string owned by `libnccl`.
        unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned()
    }

    fn check(&self, op: &'static str, code: NcclResult) -> Result<()> {
        if code == NCCL_SUCCESS {
            Ok(())
        } else {
            Err(Error::Kernel(format!(
                "{op} failed with ncclResult {code}: {}",
                self.error_string(code)
            )))
        }
    }

    /// Begin a thread-local NCCL group (`ncclGroupStart`).
    pub fn group_start(&self) -> Result<()> {
        // SAFETY: `ncclGroupStart` maintains thread-local group depth.
        let rc = unsafe { (self.nccl_group_start)() };
        self.check("ncclGroupStart", rc)
    }

    /// End a thread-local NCCL group (`ncclGroupEnd`), launching all queued operations.
    pub fn group_end(&self) -> Result<()> {
        // SAFETY: Must balance a prior `ncclGroupStart` on the same thread.
        let rc = unsafe { (self.nccl_group_end)() };
        self.check("ncclGroupEnd", rc)
    }

    /// Mint a fresh 128-byte `ncclUniqueId` in this rank-0 worker process (`cl-1444`, Owner
    /// decision D2 2026-12-18). The calling process hosts NCCL's bootstrap listener root.
    pub fn get_unique_id(&self) -> Result<NcclUniqueId> {
        let f = self.nccl_get_unique_id.ok_or_else(|| {
            Error::Unsupported(format!(
                "loaded {} does not export ncclGetUniqueId",
                self.loaded_from
            ))
        })?;
        let mut id = NcclUniqueId::default();
        // SAFETY: `id` is a valid aligned `ncclUniqueId` out-pointer matching `nccl.h`.
        let rc = unsafe { f(&mut id) };
        self.check("ncclGetUniqueId", rc)?;
        Ok(id)
    }

    unsafe fn raw_send(&self, comm: NcclComm, ptr: CuDevicePtr, count: usize, dtype: NcclDataType, peer: usize, stream: CuStream) -> Result<()> {
        // SAFETY: Caller validates live comm under read lock, non-null ptr, valid peer, and stream.
        self.check("ncclSend", unsafe { (self.nccl_send)(ptr as *const c_void, count, dtype as c_int, peer as c_int, comm, stream) })
    }

    unsafe fn raw_recv(&self, comm: NcclComm, ptr: CuDevicePtr, count: usize, dtype: NcclDataType, peer: usize, stream: CuStream) -> Result<()> {
        // SAFETY: Caller validates live comm under read lock, non-null ptr, valid peer, and stream.
        self.check("ncclRecv", unsafe { (self.nccl_recv)(ptr as *mut c_void, count, dtype as c_int, peer as c_int, comm, stream) })
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn raw_all_reduce(&self, comm: NcclComm, send_ptr: CuDevicePtr, recv_ptr: CuDevicePtr, count: usize, dtype: NcclDataType, op: NcclRedOp, stream: CuStream) -> Result<()> {
        // SAFETY: Caller validates live comm under read lock, non-null ptrs, and valid stream.
        self.check("ncclAllReduce", unsafe { (self.nccl_all_reduce)(send_ptr as *const c_void, recv_ptr as *mut c_void, count, dtype as c_int, op as c_int, comm, stream) })
    }

    unsafe fn raw_all_gather(&self, comm: NcclComm, send_ptr: CuDevicePtr, recv_ptr: CuDevicePtr, send_count: usize, dtype: NcclDataType, stream: CuStream) -> Result<()> {
        // SAFETY: Caller validates live comm under read lock, non-null ptrs, and valid stream.
        self.check("ncclAllGather", unsafe { (self.nccl_all_gather)(send_ptr as *const c_void, recv_ptr as *mut c_void, send_count, dtype as c_int, comm, stream) })
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn raw_broadcast(&self, comm: NcclComm, send_ptr: CuDevicePtr, recv_ptr: CuDevicePtr, count: usize, dtype: NcclDataType, root: usize, stream: CuStream) -> Result<()> {
        // SAFETY: Caller validates live comm under read lock, valid root, non-null ptrs, and stream.
        self.check("ncclBroadcast", unsafe { (self.nccl_broadcast)(send_ptr as *const c_void, recv_ptr as *mut c_void, count, dtype as c_int, root as c_int, comm, stream) })
    }

    unsafe fn destroy_raw_comm(&self, raw: NcclComm, prefer_abort: bool) {
        if raw.is_null() { return; }
        if prefer_abort && let Some(abort) = self.nccl_comm_abort {
            // SAFETY: Caller owns `raw` exclusively (nulled under write lock or Drop).
            let _ = unsafe { abort(raw) };
        } else {
            // SAFETY: Caller owns `raw` exclusively (nulled under write lock or Drop).
            let _ = unsafe { (self.nccl_comm_destroy)(raw) };
        }
    }
}

fn validate_peer(op: &'static str, peer: usize, world_size: usize) -> Result<()> {
    if peer >= world_size { Err(Error::Config(format!("{op} peer {peer} >= world_size {world_size}"))) } else { Ok(()) }
}

fn validate_non_null(op: &'static str, ptr: CuDevicePtr) -> Result<()> {
    if ptr == 0 { Err(Error::Kernel(format!("null device pointer in {op}"))) } else { Ok(()) }
}

fn validate_init_rank_args(world_size: usize, rank: usize, device: c_int, ordered_physical_ranks: &[u32]) -> Result<()> {
    if world_size < 2 || rank >= world_size {
        return Err(Error::Config(format!("invalid NCCL rank {rank} for world_size {world_size}")));
    }
    if device < 0 { return Err(Error::Config(format!("invalid negative CUDA device ordinal {device}"))); }
    if ordered_physical_ranks.len() != world_size {
        return Err(Error::Config(format!("ordered_physical_ranks len ({}) != world_size ({world_size})", ordered_physical_ranks.len())));
    }
    if let Some((i, &p)) = ordered_physical_ranks.iter().enumerate().find(|&(i, p)| ordered_physical_ranks[..i].contains(p)) {
        return Err(Error::Config(format!("duplicate physical rank {p} at index {i}")));
    }
    Ok(())
}

fn checked_elem_slice_ptr(op: &'static str, base: CuDevicePtr, elem_off: usize, elem_count: usize, elem_bytes: usize) -> Result<CuDevicePtr> {
    if elem_count == 0 { return Ok(base); }
    validate_non_null(op, base)?;
    let byte_off = elem_off.checked_mul(elem_bytes).ok_or_else(|| Error::Config(format!("{op} offset overflow")))?;
    let byte_len = elem_count.checked_mul(elem_bytes).ok_or_else(|| Error::Config(format!("{op} count overflow")))?;
    let end = byte_off.checked_add(byte_len).and_then(|e| u64::try_from(e).ok()).ok_or_else(|| Error::Config(format!("{op} end overflow")))?;
    base.checked_add(end).ok_or_else(|| Error::Config(format!("{op} pointer overflow")))?;
    Ok(base + byte_off as u64)
}

fn validate_all_to_all_equal(send_ptr: CuDevicePtr, recv_ptr: CuDevicePtr, count_per_rank: usize, dtype: NcclDataType, world_size: usize) -> Result<usize> {
    if count_per_rank == 0 { return Ok(0); }
    let chunk_bytes = count_per_rank.checked_mul(dtype.byte_size()).ok_or_else(|| Error::Config("ncclAllToAll chunk overflow".into()))?;
    let total = count_per_rank.checked_mul(world_size).ok_or_else(|| Error::Config("ncclAllToAll total overflow".into()))?;
    checked_elem_slice_ptr("ncclAllToAll", send_ptr, 0, total, dtype.byte_size())?;
    checked_elem_slice_ptr("ncclAllToAll", recv_ptr, 0, total, dtype.byte_size())?;
    Ok(chunk_bytes)
}

#[allow(clippy::too_many_arguments)]
fn validate_all_to_all_ragged(rank: usize, world_size: usize, send_ptr: CuDevicePtr, send_counts: &[usize], send_displs: &[usize], recv_ptr: CuDevicePtr, recv_counts: &[usize], recv_displs: &[usize], dtype: NcclDataType) -> Result<bool> {
    if send_counts.len() != world_size || send_displs.len() != world_size || recv_counts.len() != world_size || recv_displs.len() != world_size {
        return Err(Error::Config(format!("ncclAllToAllRagged slice length mismatch for world_size {world_size}")));
    }
    if send_counts[rank] != recv_counts[rank] {
        return Err(Error::Config(format!("ncclAllToAllRagged self rank {rank} count mismatch ({} != {})", send_counts[rank], recv_counts[rank])));
    }
    let elem_bytes = dtype.byte_size();
    let mut has_ops = false;
    for peer in 0..world_size {
        let s = checked_elem_slice_ptr("ncclAllToAllRagged", send_ptr, send_displs[peer], send_counts[peer], elem_bytes)?;
        let r = checked_elem_slice_ptr("ncclAllToAllRagged", recv_ptr, recv_displs[peer], recv_counts[peer], elem_bytes)?;
        has_ops |= (peer == rank && send_counts[peer] > 0 && s != r) || (peer != rank && (send_counts[peer] > 0 || recv_counts[peer] > 0));
    }
    Ok(has_ops)
}

#[allow(clippy::too_many_arguments)]
fn validate_send_recv(rank: usize, world_size: usize, send_ptr: CuDevicePtr, send_count: usize, send_peer: usize, recv_ptr: CuDevicePtr, recv_count: usize, recv_peer: usize) -> Result<bool> {
    if send_count > 0 { validate_peer("ncclSendRecv", send_peer, world_size)?; validate_non_null("ncclSendRecv", send_ptr)?; }
    if recv_count > 0 { validate_peer("ncclSendRecv", recv_peer, world_size)?; validate_non_null("ncclSendRecv", recv_ptr)?; }
    let (self_s, self_r) = (send_count > 0 && send_peer == rank, recv_count > 0 && recv_peer == rank);
    if self_s != self_r || (self_s && send_count != recv_count) {
        return Err(Error::Config(format!("ncclSendRecv unbalanced self-transfer on rank {rank}")));
    }
    Ok(!(self_s && self_r && send_ptr == recv_ptr) && (send_count > 0 || recv_count > 0))
}

fn validate_all_gather_ragged(rank: usize, world_size: usize, send_ptr: CuDevicePtr, rank_counts: &[usize], recv_ptr: CuDevicePtr, dtype: NcclDataType) -> Result<(Vec<usize>, usize)> {
    if rank_counts.len() != world_size {
        return Err(Error::Config(format!("ncclAllGatherRagged rank_counts len ({}) != world_size ({world_size})", rank_counts.len())));
    }
    let (mut offsets, mut total) = (Vec::with_capacity(world_size), 0usize);
    for &c in rank_counts {
        offsets.push(total);
        total = total.checked_add(c).ok_or_else(|| Error::Config("ncclAllGatherRagged element overflow".into()))?;
    }
    if total > 0 {
        checked_elem_slice_ptr("ncclAllGatherRagged", recv_ptr, 0, total, dtype.byte_size())?;
        checked_elem_slice_ptr("ncclAllGatherRagged", send_ptr, 0, rank_counts[rank], dtype.byte_size())?;
    }
    Ok((offsets, total))
}

fn validate_broadcast(rank: usize, world_size: usize, send_ptr: CuDevicePtr, recv_ptr: CuDevicePtr, count: usize, root: usize) -> Result<bool> {
    if count == 0 { return Ok(false); }
    if root >= world_size { return Err(Error::Config(format!("ncclBroadcast root {root} >= world_size {world_size}"))); }
    if (rank == root && send_ptr == 0) || recv_ptr == 0 { return Err(Error::Kernel("null device pointer in ncclBroadcast".into())); }
    Ok(true)
}

fn validate_warm_connect_buffer(scratch_ptr: CuDevicePtr, scratch_bytes: usize, world_size: usize) -> Result<()> {
    validate_non_null("ncclWarmConnect", scratch_ptr)?;
    let min_bytes = world_size.max(1);
    if scratch_bytes < min_bytes {
        return Err(Error::Config(format!("ncclWarmConnect scratch_bytes ({scratch_bytes}) < required ({min_bytes})")));
    }
    let len = u64::try_from(scratch_bytes).map_err(|_| Error::Config("ncclWarmConnect scratch_bytes overflow".into()))?;
    scratch_ptr.checked_add(len).ok_or_else(|| Error::Config("ncclWarmConnect pointer overflow".into()))?;
    Ok(())
}

fn resolve_nccl_comm_vram_bytes(from_stats: Option<u64>, free_before: Option<u64>, free_after: Option<u64>, world_size: usize) -> u64 {
    if let Some(bytes) = from_stats.filter(|&b| b > 0) { return bytes; }
    let fallback = estimated_nccl_comm_vram_bytes(world_size);
    free_before.zip(free_after).map_or(fallback, |(b, a)| b.saturating_sub(a).max(fallback))
}

/// Per-GPU worker process NCCL communicator initialized via `ncclCommInitRank` (`cl-1444`,
/// `var-047`, Owner decision D2). Strictly honors spawn-sealed `NCCL_GRAPH_REGISTER=0` &
/// `NCCL_LOCAL_REGISTER=0` (never registers VMM buffers or mutates env) and never shares an abort
/// flag with communicators for disjoint GPU sets.
pub struct NcclProcessRankComm {
    lib: Option<&'static NcclLib>,
    rank: usize,
    world_size: usize,
    device: c_int,
    version: i32,
    comm_generation: u64,
    ordered_physical_ranks: Vec<u32>,
    comm: RwLock<NcclComm>,
    revoked: AtomicBool,
    aborted: AtomicBool,
    warmed: AtomicBool,
    vram_tag: u64,
    vram_debited_device: AtomicI32,
    comm_mem_bytes: AtomicU64,
    estimated_vram_bytes: u64,
}

// SAFETY: `NcclProcessRankComm` owns one `ncclComm_t` guarded by `RwLock<NcclComm>` + atomic
// revoke/abort latches; collectives & `ncclCommRevoke` take read lock, `abort`/`Drop` take write lock.
unsafe impl Send for NcclProcessRankComm {}
// SAFETY: Same synchronization guarantee as `Send`.
unsafe impl Sync for NcclProcessRankComm {}

impl NcclProcessRankComm {
    /// Initialize this rank's communicator on local CUDA device `0` with default physical ranks
    /// `[0..world_size]` using rank-0's `unique_id` (`cl-1444`).
    pub fn init_rank(comm_generation: u64, world_size: usize, rank: usize, unique_id: NcclUniqueId) -> Result<Self> {
        let phys = (0..world_size).map(|r| u32::try_from(r).map_err(|_| Error::Config("world_size overflows u32".into()))).collect::<Result<Vec<_>>>()?;
        Self::init_rank_with_physical_ranks(comm_generation, world_size, rank, 0, phys, unique_id)
    }

    /// Initialize this rank's communicator on `device` with canonical `ordered_physical_ranks`.
    pub fn init_rank_with_physical_ranks(comm_generation: u64, world_size: usize, rank: usize, device: c_int, ordered_physical_ranks: Vec<u32>, unique_id: NcclUniqueId) -> Result<Self> {
        validate_init_rank_args(world_size, rank, device, &ordered_physical_ranks)?;
        let lib = NcclLib::load()?;
        let version = lib.version()?;
        let init_fn = lib.nccl_comm_init_rank.ok_or_else(|| Error::Unsupported(format!("{} lacks ncclCommInitRank", lib.loaded_from())))?;
        let nranks = c_int::try_from(world_size).map_err(|_| Error::Config("world_size overflows c_int".into()))?;
        let my_rank = c_int::try_from(rank).map_err(|_| Error::Config("rank overflows c_int".into()))?;
        let mgr = varena::GpuMemoryManager::open(device).ok();
        let free_before = mgr.as_ref().and_then(|m| m.raw_mem_info().ok()).map(|(f, _)| f as u64);

        let mut comm: NcclComm = std::ptr::null_mut();
        // SAFETY: `comm` is a valid out-pointer; `nranks`, `unique_id`, and `my_rank` match `nccl.h`.
        lib.check("ncclCommInitRank", unsafe { init_fn(&mut comm, nranks, unique_id, my_rank) })?;
        if comm.is_null() { return Err(Error::Kernel(format!("ncclCommInitRank(rank={rank}, world_size={world_size}) returned null"))); }

        // SAFETY: `comm` was just initialized by `ncclCommInitRank` and is live.
        let from_stats = unsafe { lib.comm_mem_stat(comm, NcclCommMemStat::GpuMemTotal) }.ok().flatten();
        let free_after = mgr.as_ref().and_then(|m| m.raw_mem_info().ok()).map(|(f, _)| f as u64);
        let estimated_vram_bytes = estimated_nccl_comm_vram_bytes(world_size);
        let initial_bytes = resolve_nccl_comm_vram_bytes(from_stats, free_before, free_after, world_size);
        let vram_tag = next_nccl_world_tag();
        let debited_dev = if let Some(ref m) = mgr && initial_bytes > 0 {
            m.debit_external_vram(varena::ExternalVramKind::NcclComm, vram_tag, initial_bytes);
            device
        } else { -1 };

        Ok(Self {
            lib: Some(lib), rank, world_size, device, version, comm_generation, ordered_physical_ranks,
            comm: RwLock::new(comm), revoked: AtomicBool::new(false), aborted: AtomicBool::new(false),
            warmed: AtomicBool::new(false), vram_tag, vram_debited_device: AtomicI32::new(debited_dev),
            comm_mem_bytes: AtomicU64::new(initial_bytes), estimated_vram_bytes,
        })
    }

    #[cfg(test)]
    fn new_mock_for_test(comm_generation: u64, world_size: usize, rank: usize, device: c_int, ordered_physical_ranks: Vec<u32>) -> Result<Self> {
        validate_init_rank_args(world_size, rank, device, &ordered_physical_ranks)?;
        let est = estimated_nccl_comm_vram_bytes(world_size);
        Ok(Self {
            lib: None, rank, world_size, device, version: 0, comm_generation, ordered_physical_ranks,
            comm: RwLock::new(std::ptr::null_mut()), revoked: AtomicBool::new(false), aborted: AtomicBool::new(false),
            warmed: AtomicBool::new(false), vram_tag: next_nccl_world_tag(), vram_debited_device: AtomicI32::new(-1),
            comm_mem_bytes: AtomicU64::new(est), estimated_vram_bytes: est,
        })
    }

    #[inline] pub fn comm_generation(&self) -> u64 { self.comm_generation }
    #[inline] pub fn rank(&self) -> usize { self.rank }
    #[inline] pub fn world_size(&self) -> usize { self.world_size }
    #[inline] pub fn device(&self) -> c_int { self.device }
    #[inline] pub fn version(&self) -> i32 { self.version }
    #[inline] pub fn ordered_physical_ranks(&self) -> &[u32] { &self.ordered_physical_ranks }
    #[inline] pub fn estimated_vram_bytes(&self) -> u64 { self.estimated_vram_bytes }
    #[inline] pub fn is_aborted(&self) -> bool { self.aborted.load(Ordering::Acquire) }
    #[inline] pub fn is_revoked(&self) -> bool { self.revoked.load(Ordering::Acquire) }
    #[inline] pub fn is_live(&self) -> bool { !self.is_aborted() && !self.is_revoked() }
    #[inline] pub fn is_warmed(&self) -> bool { self.warmed.load(Ordering::Acquire) }
    #[inline] pub fn accounted_vram_bytes(&self) -> u64 { let r = self.comm_mem_bytes.load(Ordering::Acquire); if r > 0 { r } else { self.estimated_vram_bytes } }
    #[inline] fn ensure_live(&self) -> Result<()> { if self.is_live() { Ok(()) } else { Err(Error::Cancelled) } }

    /// Query live `ncclCommMemStats(GpuMemTotal)` when exported (`var-047`).
    pub fn query_live_comm_mem_bytes(&self) -> Result<Option<u64>> {
        self.ensure_live()?;
        let Some(lib) = self.lib else { return Ok(None); };
        let guard = self.comm.read().unwrap_or_else(|e| e.into_inner());
        if !self.is_live() || guard.is_null() { return Err(Error::Cancelled); }
        // SAFETY: `guard` holds the read lock on a live communicator created by `lib`.
        unsafe { lib.comm_mem_stat(*guard, NcclCommMemStat::GpuMemTotal) }
    }

    /// Query `ncclCommMemStats(GpuMemTotal)` or fall back to conservative estimate (`var-047`).
    pub fn mem_stats_bytes(&self) -> Result<u64> {
        if let Some(b) = self.query_live_comm_mem_bytes()?.filter(|&b| b > 0) {
            self.comm_mem_bytes.store(b, Ordering::Release);
            return Ok(b);
        }
        Ok(self.accounted_vram_bytes())
    }

    /// Debit `varena::ExternalVramKind::NcclComm` on `self.device` (credited on `abort`/`Drop`, `var-047`).
    pub fn debit_external_vram(&self) -> Result<u64> {
        let bytes = self.mem_stats_bytes()?;
        self.apply_varena_debit(bytes);
        Ok(bytes)
    }

    fn apply_varena_debit(&self, bytes: u64) {
        self.comm_mem_bytes.store(bytes, Ordering::Release);
        if bytes > 0 && let Ok(mgr) = varena::GpuMemoryManager::open(self.device) {
            mgr.debit_external_vram(varena::ExternalVramKind::NcclComm, self.vram_tag, bytes);
            self.vram_debited_device.store(self.device, Ordering::Release);
        }
    }

    fn credit_varena_vram(&self) {
        let dev = self.vram_debited_device.swap(-1, Ordering::AcqRel);
        if dev >= 0 && let Some(mgr) = varena::GpuMemoryManager::get(dev) {
            mgr.credit_external_vram(varena::ExternalVramKind::NcclComm, self.vram_tag);
        }
    }

    /// Borrow a `!Sync` [`NcclRankComm`] sharing the exact same raw-comm dispatch as [`NcclWorld::rank`].
    pub fn as_rank_comm(&self) -> Result<NcclRankComm<'_>> {
        self.ensure_live()?;
        Ok(NcclRankComm::new(RankCommBacking {
            lib: self.lib, comm: &self.comm, aborted: &self.aborted, revoked: Some(&self.revoked),
            rank: self.rank, world_size: self.world_size, device: self.device,
        }))
    }

    pub fn group<F: FnOnce(&NcclRankComm<'_>) -> Result<()>>(&self, body: F) -> Result<()> { self.as_rank_comm()?.group(body) }
    pub fn send(&self, send_ptr: CuDevicePtr, count: usize, dtype: NcclDataType, peer: usize, stream: StreamHandle) -> Result<()> { self.as_rank_comm()?.send(send_ptr, count, dtype, peer, stream) }
    pub fn recv(&self, recv_ptr: CuDevicePtr, count: usize, dtype: NcclDataType, peer: usize, stream: StreamHandle) -> Result<()> { self.as_rank_comm()?.recv(recv_ptr, count, dtype, peer, stream) }
    #[allow(clippy::too_many_arguments)]
    pub fn send_recv(&self, send_ptr: CuDevicePtr, send_count: usize, send_peer: usize, recv_ptr: CuDevicePtr, recv_count: usize, recv_peer: usize, dtype: NcclDataType, stream: StreamHandle) -> Result<()> { self.as_rank_comm()?.send_recv(send_ptr, send_count, send_peer, recv_ptr, recv_count, recv_peer, dtype, stream) }
    pub fn all_to_all(&self, send_ptr: CuDevicePtr, recv_ptr: CuDevicePtr, count_per_rank: usize, dtype: NcclDataType, stream: StreamHandle) -> Result<()> { self.as_rank_comm()?.all_to_all(send_ptr, recv_ptr, count_per_rank, dtype, stream) }
    #[allow(clippy::too_many_arguments)]
    pub fn all_to_all_ragged(&self, send_ptr: CuDevicePtr, send_counts: &[usize], send_displs: &[usize], recv_ptr: CuDevicePtr, recv_counts: &[usize], recv_displs: &[usize], dtype: NcclDataType, stream: StreamHandle) -> Result<()> { self.as_rank_comm()?.all_to_all_ragged(send_ptr, send_counts, send_displs, recv_ptr, recv_counts, recv_displs, dtype, stream) }
    pub fn all_reduce(&self, send_ptr: CuDevicePtr, recv_ptr: CuDevicePtr, count: usize, dtype: NcclDataType, op: NcclRedOp, stream: StreamHandle) -> Result<()> { self.as_rank_comm()?.all_reduce(send_ptr, recv_ptr, count, dtype, op, stream) }
    pub fn all_gather(&self, send_ptr: CuDevicePtr, recv_ptr: CuDevicePtr, send_count: usize, dtype: NcclDataType, stream: StreamHandle) -> Result<()> { self.as_rank_comm()?.all_gather(send_ptr, recv_ptr, send_count, dtype, stream) }
    pub fn all_gather_ragged(&self, send_ptr: CuDevicePtr, rank_counts: &[usize], recv_ptr: CuDevicePtr, dtype: NcclDataType, stream: StreamHandle) -> Result<()> { self.as_rank_comm()?.all_gather_ragged(send_ptr, rank_counts, recv_ptr, dtype, stream) }
    pub fn broadcast(&self, send_ptr: CuDevicePtr, recv_ptr: CuDevicePtr, count: usize, dtype: NcclDataType, root: usize, stream: StreamHandle) -> Result<()> { self.as_rank_comm()?.broadcast(send_ptr, recv_ptr, count, dtype, root, stream) }

    /// Warm NCCL channels using a caller-supplied scratch buffer (`>= world_size` bytes).
    pub fn warm_connect_with_buffer(&self, scratch_ptr: CuDevicePtr, scratch_bytes: usize, stream: StreamHandle) -> Result<()> {
        self.as_rank_comm()?.warm_connect_on_raw_stream(scratch_ptr, scratch_bytes, stream.raw())?;
        self.warmed.store(true, Ordering::Release);
        Ok(())
    }

    /// Execute a 1-byte warm-up collective + pairwise P2P exchange after [`Self::init_rank`],
    /// aborting before freeing scratch on error and refreshing/debiting `varena` VRAM (`var-047`).
    pub fn warm_connect(&self, stream: Option<StreamHandle>) -> Result<u64> {
        self.ensure_live()?;
        if self.lib.is_none() { return Err(Error::CudaUnavailable("NCCL library unavailable".into())); }
        let driver = crate::cuda_ffi::CudaDriver::load()?;
        let mgr = varena::GpuMemoryManager::open(self.device).map_err(crate::cuda_ffi::varena_bridge::map_varena_err)?;
        let free_before = mgr.raw_mem_info().ok().map(|(f, _)| f as u64);
        let ctx = driver.device_primary_ctx_retain(self.device)?;
        if ctx.is_null() {
            // SAFETY: Balances `device_primary_ctx_retain`.
            let _ = unsafe { driver.device_primary_ctx_release(self.device) };
            return Err(Error::Kernel(format!("null primary context for device {}", self.device)));
        }
        struct WarmGuard<'a> { driver: &'a crate::cuda_ffi::CudaDriver, mgr: Arc<varena::GpuMemoryManager>, device: c_int, owned_stream: Option<CuStream>, temp_buf: Option<(u64, u64)> }
        impl Drop for WarmGuard<'_> {
            fn drop(&mut self) {
                if let Some((ptr, s)) = self.temp_buf.take() { let _ = self.mgr.free_persistent(ptr, s); let _ = self.mgr.trim_fast_on_stream(s); }
                if let Some(s) = self.owned_stream.take() {
                    // SAFETY: Context is retained for `self.device`; `s` is exclusively owned.
                    let _ = unsafe { self.driver.stream_destroy(s) };
                }
                // SAFETY: Balances `device_primary_ctx_retain(self.device)`.
                let _ = unsafe { self.driver.device_primary_ctx_release(self.device) };
            }
        }
        let mut guard = WarmGuard { driver: &driver, mgr: Arc::clone(&mgr), device: self.device, owned_stream: None, temp_buf: None };
        // SAFETY: `ctx` is retained in `guard` and released only after `_push` drops.
        let _push = unsafe { driver.ctx_push_current(ctx) }?;
        let raw_stream = match stream {
            Some(s) => s.raw(),
            None => {
                let s = driver.stream_create(crate::cuda_ffi::CU_STREAM_NON_BLOCKING)?;
                if s.is_null() { return Err(Error::Kernel(format!("null warm_connect stream for device {}", self.device))); }
                guard.owned_stream = Some(s);
                s
            }
        };
        let (buf_bytes, stream_u64) = (self.world_size.max(256), raw_stream as usize as u64);
        let ptr = mgr.alloc_persistent(buf_bytes, stream_u64).map_err(crate::cuda_ffi::varena_bridge::map_varena_err)?;
        if ptr == 0 { return Err(Error::Kernel(format!("null warm_connect buffer on device {}", self.device))); }
        guard.temp_buf = Some((ptr, stream_u64));
        let res = self.as_rank_comm()
            .and_then(|c| c.warm_connect_on_raw_stream(ptr, buf_bytes, raw_stream))
            // SAFETY: `raw_stream` is live on `self.device` with `ctx` pushed.
            .and_then(|()| unsafe { driver.stream_synchronize(raw_stream) });
        if let Err(err) = res { self.abort(); return Err(err); }
        self.warmed.store(true, Ordering::Release);
        drop(_push);
        drop(guard);

        let from_stats = self.query_live_comm_mem_bytes().ok().flatten();
        let free_after = mgr.raw_mem_info().ok().map(|(f, _)| f as u64);
        let prev = self.comm_mem_bytes.load(Ordering::Acquire);
        let measured = from_stats.filter(|&b| b > 0)
            .unwrap_or_else(|| resolve_nccl_comm_vram_bytes(None, free_before, free_after, self.world_size).max(prev));
        self.apply_varena_debit(measured);
        Ok(measured)
    }

    /// Off-thread-safe idempotent `ncclCommRevoke` under read lock to unblock in-flight collectives.
    pub fn revoke(&self) {
        if self.revoked.swap(true, Ordering::AcqRel) { return; }
        let Some(revoke) = self.lib.and_then(|l| l.nccl_comm_revoke) else { return; };
        let guard = self.comm.read().unwrap_or_else(|e| e.into_inner());
        if !guard.is_null() && !self.aborted.load(Ordering::Acquire) {
            // SAFETY: `guard` holds read lock; `ncclCommRevoke` is safe to invoke asynchronously.
            let _ = unsafe { revoke(*guard, NCCL_REVOKE_DEFAULT) };
        }
    }

    /// Abort and destroy this rank's communicator (idempotent), revoking under read lock first,
    /// then aborting under write lock and crediting `varena` external VRAM back cleanly.
    pub fn abort(&self) {
        self.revoke();
        if self.aborted.swap(true, Ordering::AcqRel) { return; }
        let raw = std::mem::replace(&mut *self.comm.write().unwrap_or_else(|e| e.into_inner()), std::ptr::null_mut());
        // SAFETY: `raw` was nulled exclusively under write lock above.
        if let Some(lib) = self.lib { unsafe { lib.destroy_raw_comm(raw, true) }; }
        self.credit_varena_vram();
    }
}

impl Drop for NcclProcessRankComm {
    fn drop(&mut self) {
        let raw = std::mem::replace(&mut *self.comm.write().unwrap_or_else(|e| e.into_inner()), std::ptr::null_mut());
        // SAFETY: Exclusive access during Drop; `raw` nulled above.
        if let Some(lib) = self.lib { unsafe { lib.destroy_raw_comm(raw, !self.is_live()) }; }
        self.credit_varena_vram();
    }
}

/// Cached startup probe describing whether `libnccl.so.2` loaded cleanly and exports
/// `ncclCommRevoke` (NCCL >= 2.28, required for deadlock-free multi-GPU gang cancellation).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NcclProbe {
    /// True if `libnccl.so.2` loaded cleanly and resolved all required core NCCL symbols.
    pub available: bool,
    /// Linked NCCL version integer reported by `ncclGetVersion` (e.g. `22803` for 2.28.3).
    pub version: Option<i32>,
    /// True if the loaded `libnccl.so.2` exports `ncclCommRevoke` (NCCL >= 2.28).
    pub has_comm_revoke: bool,
    /// True if the loaded `libnccl.so.2` exports `ncclCommMemStats` (`var-047`).
    pub has_comm_mem_stats: bool,
    /// Library name or path from which `libnccl.so.2` was loaded, if available.
    pub loaded_from: Option<String>,
    /// Human-readable reason why NCCL multi-GPU is unavailable or lacks `ncclCommRevoke`.
    pub unavailable_reason: Option<String>,
}

impl NcclProbe {
    /// True iff NCCL loaded cleanly AND exports `ncclCommRevoke`.
    #[inline]
    pub fn supports_multi_gpu(&self) -> bool {
        self.available && self.has_comm_revoke
    }
}

/// Cheap, process-wide cached startup probe of NVIDIA NCCL (`libnccl.so.2`) and `ncclCommRevoke`.
///
/// On non-Linux platforms (Windows/macOS), returns an unavailable [`NcclProbe`] cleanly without error.
pub fn probe_nccl() -> &'static NcclProbe {
    static PROBE: OnceLock<NcclProbe> = OnceLock::new();
    PROBE.get_or_init(|| {
        #[cfg(not(target_os = "linux"))]
        {
            NcclProbe {
                available: false,
                version: None,
                has_comm_revoke: false,
                has_comm_mem_stats: false,
                loaded_from: None,
                unavailable_reason: Some("NCCL multi-GPU Ulysses is Linux-only".to_owned()),
            }
        }
        #[cfg(target_os = "linux")]
        {
            match NcclLib::load() {
                Ok(lib) => {
                    let loaded_from = Some(lib.loaded_from().to_owned());
                    let version = lib.version().ok();
                    let has_comm_revoke = lib.has_comm_revoke();
                    let has_comm_mem_stats = lib.has_comm_mem_stats();
                    let unavailable_reason = if has_comm_revoke {
                        None
                    } else {
                        Some(match version {
                            Some(v) => format!(
                                "loaded {} (NCCL version {v}) lacks ncclCommRevoke (requires NCCL >= 2.28 for safe multi-GPU cancellation)",
                                lib.loaded_from()
                            ),
                            None => format!(
                                "loaded {} lacks ncclCommRevoke (requires NCCL >= 2.28 for safe multi-GPU cancellation)",
                                lib.loaded_from()
                            ),
                        })
                    };
                    NcclProbe {
                        available: true,
                        version,
                        has_comm_revoke,
                        has_comm_mem_stats,
                        loaded_from,
                        unavailable_reason,
                    }
                }
                Err(err) => NcclProbe {
                    available: false,
                    version: None,
                    has_comm_revoke: false,
                    has_comm_mem_stats: false,
                    loaded_from: None,
                    unavailable_reason: Some(err.to_string()),
                },
            }
        }
    })
}

/// Owns a single-process multi-GPU NCCL communicator clique created via `ncclCommInitAll`.
///
/// Destroyed cleanly via RAII `Drop` (`ncclCommDestroy` / `ncclCommAbort` for every initialized
/// rank). Intended to be shared across `world_size` OS threads (one thread per GPU) via
/// [`Self::rank`].
///
/// Concurrency & cancellation invariants:
/// - Each rank's `ncclComm_t` handle is guarded by its own [`RwLock`].
/// - Every NCCL collective / group (`NcclRankComm::group`, `send`, `recv`, `all_reduce`,
///   `all_gather`, `broadcast`) and asynchronous revoke/poll (`ncclCommRevoke`,
///   `ncclCommGetAsyncError`) acquires the per-rank read lock and refuses to start once the world
///   is `revoked` or that rank is `aborted`.
/// - `ncclCommAbort` acquires the per-rank write lock, atomically marks `aborted[rank] = true`,
///   and nulls the handle so a freed communicator can never be used or double-freed.
/// - Off-thread cancellation (`revoke_and_wait` / `revoke_and_wait_for_rank(None, ..)`) NEVER
///   calls `ncclCommAbort` on peer ranks; each rank thread aborts only its own communicator on
///   its error/unwind path via [`Self::abort_rank_if_needed`] (with final [`Drop`] cleaning up
///   any remaining `needs_abort` ranks once all rank threads have exited).
pub struct NcclWorld {
    lib: &'static NcclLib,
    devices: Vec<c_int>,
    comms: Vec<RwLock<NcclComm>>,
    revoked: AtomicBool,
    revoke_completed: AtomicBool,
    aborted: Vec<AtomicBool>,
    needs_abort: Vec<AtomicBool>,
    revoke_lock: Mutex<()>,
    version: i32,
    world_tag: u64,
    comm_mem_bytes: Vec<u64>,
    _live_slot_guard: LiveCommSlotGuard,
}

// SAFETY: `NcclWorld` owns disjoint per-rank `ncclComm_t` handles initialized by `ncclCommInitAll`,
// each protected by its own `RwLock<NcclComm>` plus atomic revocation/abort state. Each GPU thread
// accesses only its own rank's communicator via `NcclRankComm`, matching NCCL's documented
// single-process multi-threaded ("one thread per GPU") concurrency model.
unsafe impl Send for NcclWorld {}
// SAFETY: Concurrent access to distinct rank communicators and off-thread revocation/async-error
// polling is synchronized via per-rank `RwLock`s, `revoke_lock`, and atomic state flags; group
// APIs (`ncclGroupStart`/`ncclGroupEnd`) are thread-local.
unsafe impl Sync for NcclWorld {}

impl NcclWorld {
    /// Initialize a multi-GPU NCCL communicator world across device ordinals `[0..world_size]`.
    pub fn new_range(world_size: usize) -> Result<Self> {
        if world_size == 0 {
            return Err(Error::Config(
                "NcclWorld requires world_size >= 1".to_owned(),
            ));
        }
        let devices = (0..world_size)
            .map(|i| {
                c_int::try_from(i)
                    .map_err(|_| Error::Config(format!("device ordinal {i} overflows c_int")))
            })
            .collect::<Result<Vec<_>>>()?;
        Self::new(&devices)
    }

    /// Initialize a multi-GPU NCCL communicator world over the explicit CUDA device ordinals
    /// using default [`NcclWorldConfig`] (`NCCL_GRAPH_REGISTER=0`/`NCCL_LOCAL_REGISTER=0`,
    /// warm-up exchange + `ExternalVramKind::NcclComm` debit, bounded live comms per GPU).
    pub fn new(devices: &[c_int]) -> Result<Self> {
        Self::new_with_config(devices, NcclWorldConfig::default())
    }

    /// Initialize a multi-GPU NCCL communicator world with explicit [`NcclWorldConfig`] (`var-047`).
    pub fn new_with_config(devices: &[c_int], config: NcclWorldConfig) -> Result<Self> {
        validate_device_list(devices)?;
        let live_slot_guard = global_live_comm_limiter()
            .try_acquire(devices, config.max_live_comms_per_gpu)?;
        let lib = NcclLib::load()?;
        let version = lib.version()?;
        let ndev = c_int::try_from(devices.len())
            .map_err(|_| Error::Config("device list length overflows c_int".to_owned()))?;

        // Snapshot pre-init free VRAM per GPU so older NCCL builds lacking `ncclCommMemStats`
        // can fall back cleanly to the `cuMemGetInfo` delta across comm init + warm-up exchange.
        let managers: Vec<Option<Arc<varena::GpuMemoryManager>>> = devices
            .iter()
            .map(|&dev| varena::GpuMemoryManager::open(dev).ok())
            .collect();
        let free_before: Vec<Option<u64>> = managers
            .iter()
            .map(|m| {
                m.as_ref()
                    .and_then(|mgr| mgr.raw_mem_info().ok())
                    .map(|(free, _)| free as u64)
            })
            .collect();

        let mut comms = vec![std::ptr::null_mut(); devices.len()];
        // SAFETY: `comms` and `devices` both have length `ndev` and valid alignment.
        let rc = unsafe { (lib.nccl_comm_init_all)(comms.as_mut_ptr(), ndev, devices.as_ptr()) };
        if rc != NCCL_SUCCESS {
            unwind_nccl_comms(lib, &mut comms);
            return Err(Error::Kernel(format!(
                "ncclCommInitAll(ndev={ndev}, devices={devices:?}) failed with ncclResult {rc}: {}",
                lib.error_string(rc)
            )));
        }
        if let Some(rank) = comms.iter().position(|comm| comm.is_null()) {
            unwind_nccl_comms(lib, &mut comms);
            return Err(Error::Kernel(format!(
                "ncclCommInitAll(ndev={ndev}, devices={devices:?}) returned null communicator for rank {rank}"
            )));
        }

        // Perform a tiny 1-byte warm-up collective + pairwise P2P exchange so NCCL establishes all
        // collective and peer P2P channels and allocates its buffers up front before plan admission
        // (`var-047`).
        if config.warmup_exchange && devices.len() > 1 {
            if let Err(err) = run_warmup_exchange(lib, devices, &mut comms, &managers) {
                // Defensive idempotent unwind in case `run_warmup_exchange` returned before
                // nulling every communicator in `comms` (e.g. driver load failure).
                unwind_nccl_comms(lib, &mut comms);
                return Err(err);
            }
        }

        // Measure communicator GPU memory via `ncclCommMemStats(ncclStatGpuMemTotal)` when
        // available, falling back to the `cuMemGetInfo` delta across init + warm-up exchange, and
        // debit `ExternalVramKind::NcclComm` in each GPU's `varena::GpuMemoryManager` (`var-047`).
        let world_tag = next_nccl_world_tag();
        let mut comm_mem_bytes = Vec::with_capacity(devices.len());
        for (idx, &comm) in comms.iter().enumerate() {
            // SAFETY: `comm` was just initialized in `comms` and has not been destroyed.
            let from_stats = unsafe { lib.comm_mem_stat(comm, NcclCommMemStat::GpuMemTotal) }
                .ok()
                .flatten()
                .filter(|&b| b > 0);
            let measured = match from_stats {
                Some(b) => b,
                None => {
                    let free_after = managers[idx]
                        .as_ref()
                        .and_then(|mgr| mgr.raw_mem_info().ok())
                        .map(|(free, _)| free as u64);
                    match (free_before[idx], free_after) {
                        (Some(before), Some(after)) => before.saturating_sub(after),
                        _ => 0,
                    }
                }
            };
            comm_mem_bytes.push(measured);
            if let Some(ref mgr) = managers[idx]
                && measured > 0
            {
                mgr.debit_external_vram(varena::ExternalVramKind::NcclComm, world_tag, measured);
            }
        }

        let world_size = comms.len();
        let comms = comms.into_iter().map(RwLock::new).collect();
        let aborted = (0..world_size).map(|_| AtomicBool::new(false)).collect();
        let needs_abort = (0..world_size).map(|_| AtomicBool::new(false)).collect();
        Ok(Self {
            lib,
            devices: devices.to_vec(),
            comms,
            revoked: AtomicBool::new(false),
            revoke_completed: AtomicBool::new(false),
            aborted,
            needs_abort,
            revoke_lock: Mutex::new(()),
            version,
            world_tag,
            comm_mem_bytes,
            _live_slot_guard: live_slot_guard,
        })
    }

    /// Recorded communicator GPU memory (bytes) debited to `GpuMemoryManager` for `rank`.
    #[inline]
    pub fn comm_mem_bytes(&self, rank: usize) -> Option<u64> {
        self.comm_mem_bytes.get(rank).copied()
    }

    /// Query live `ncclCommMemStats(comm, ncclStatGpuMemTotal)` for `rank` if exported.
    pub fn query_live_comm_mem_bytes(&self, rank: usize) -> Result<Option<u64>> {
        let guard = self.read_live_comm(rank)?;
        // SAFETY: `guard` holds a read lock on a live communicator handle created by `self.lib`.
        unsafe { self.lib.comm_mem_stat(*guard, NcclCommMemStat::GpuMemTotal) }
    }

    /// Number of GPUs / ranks in this NCCL world.
    #[inline]
    pub fn world_size(&self) -> usize {
        self.comms.len()
    }

    /// CUDA device ordinals managed by this world (`devices[rank]`).
    #[inline]
    pub fn devices(&self) -> &[c_int] {
        &self.devices
    }

    /// NCCL library version integer reported by `ncclGetVersion`.
    #[inline]
    pub fn version(&self) -> i32 {
        self.version
    }

    /// Path/soname from which `libnccl.so.2` was loaded.
    #[inline]
    pub fn library_path(&self) -> &str {
        self.lib.loaded_from()
    }

    /// True if the loaded NCCL library exports `ncclCommRevoke` (NCCL >= 2.28).
    #[inline]
    pub fn supports_revoke(&self) -> bool {
        self.lib.has_comm_revoke()
    }

    /// True once revocation has been triggered on this clique.
    #[inline]
    pub fn is_revoked(&self) -> bool {
        self.revoked.load(Ordering::Acquire)
    }

    /// True once `rank`'s communicator has been aborted via `ncclCommAbort`.
    #[inline]
    pub fn is_rank_aborted(&self, rank: usize) -> bool {
        self.aborted
            .get(rank)
            .is_some_and(|flag| flag.load(Ordering::Acquire))
    }

    fn ensure_rank_live(&self, rank: usize) -> Result<()> {
        if rank >= self.comms.len() {
            return Err(Error::Config(format!(
                "NCCL rank {rank} out of bounds for world_size {}",
                self.comms.len()
            )));
        }
        if self.revoked.load(Ordering::Acquire) || self.aborted[rank].load(Ordering::Acquire) {
            return Err(Error::Cancelled);
        }
        Ok(())
    }

    fn read_live_comm(&self, rank: usize) -> Result<RwLockReadGuard<'_, NcclComm>> {
        self.ensure_rank_live(rank)?;
        let guard = self.comms[rank]
            .read()
            .unwrap_or_else(|e| e.into_inner());
        if self.revoked.load(Ordering::Acquire)
            || self.aborted[rank].load(Ordering::Acquire)
            || guard.is_null()
        {
            return Err(Error::Cancelled);
        }
        Ok(guard)
    }

    /// Abort `rank`'s own NCCL communicator (`ncclCommAbort`) if revocation marked it as needing
    /// abort.
    ///
    /// Must only be called from `rank`'s owning thread on its error or unwind path (after
    /// returning from any in-flight NCCL collective). Acquires the per-rank write lock so
    /// `ncclCommAbort` never races an active collective or `ncclCommRevoke`/`ncclCommGetAsyncError`,
    /// and atomically marks `aborted[rank] = true` and nulls the handle so it can never be reused
    /// or double-freed.
    pub fn abort_rank_if_needed(&self, rank: usize) {
        let Some(slot) = self.comms.get(rank) else {
            return;
        };
        if !self.needs_abort[rank].load(Ordering::Acquire)
            || self.aborted[rank].load(Ordering::Acquire)
        {
            return;
        }
        let Some(abort_fn) = self.lib.nccl_comm_abort else {
            return;
        };
        let mut guard = slot.write().unwrap_or_else(|e| e.into_inner());
        if guard.is_null() || self.aborted[rank].swap(true, Ordering::AcqRel) {
            return;
        }
        let comm = *guard;
        *guard = std::ptr::null_mut();
        // SAFETY: `guard` holds the exclusive per-rank write lock, so no collective or revoke
        // poll is using `comm`. `aborted[rank]` is now `true` and `*guard` is null, preventing
        // any future use or `ncclCommDestroy` in `Drop`.
        let _ = unsafe { abort_fn(comm) };
    }

    /// Safely revoke all communicators in this clique on cancellation (`ncclCommRevoke` -> poll
    /// `ncclCommGetAsyncError` until `!= NCCL_IN_PROGRESS`), marking any rank that errored,
    /// timed out, or lacks `ncclCommRevoke` for `ncclCommAbort` on its own thread / final `Drop`.
    ///
    /// Safe to invoke from any thread (including an off-thread cancel watcher): never calls
    /// `ncclCommAbort` on any rank.
    pub fn revoke_and_wait(&self, timeout: Duration) -> Result<()> {
        self.revoke_and_wait_for_rank(None, timeout)
    }

    /// Serialized, cross-thread-safe communicator revocation for multi-GPU cancellation.
    ///
    /// - Sets `revoked = true` immediately so live rank threads stop entering new collectives.
    /// - Acquires `self.revoke_lock` so concurrent cancellations across ranks run revocation at
    ///   most once.
    /// - Calls `ncclCommRevoke(comm, 0)` under each rank's read lock on all non-aborted ranks to
    ///   unblock stuck peers, then polls `ncclCommGetAsyncError` until `!= NCCL_IN_PROGRESS` or
    ///   `timeout` elapses.
    /// - Marks any rank where `ncclCommRevoke` is absent/failed, `ncclCommGetAsyncError` reports
    ///   an error, or `NCCL_IN_PROGRESS` persists past `timeout` with `needs_abort[idx] = true`.
    /// - After releasing `self.revoke_lock`, calls [`Self::abort_rank_if_needed`] **only** on
    ///   `calling_rank` (never on a peer rank whose thread may still be inside an active
    ///   collective, eliminating cross-thread UAF). Off-thread callers MUST pass `None`; remaining
    ///   `needs_abort` ranks are aborted on their own thread's unwind via
    ///   [`Self::abort_rank_if_needed`] or in [`Drop`] once every rank thread has finished and the
    ///   clique hits refcount 0.
    pub fn revoke_and_wait_for_rank(
        &self,
        calling_rank: Option<usize>,
        timeout: Duration,
    ) -> Result<()> {
        if self.comms.is_empty() {
            return Ok(());
        }
        // On older NCCL (< 2.28) without `ncclCommRevoke`, mark all live ranks `needs_abort`
        // BEFORE setting `revoked` so any rank observing `revoked` and immediately unwinding sees
        // `needs_abort[rank] == true` without waiting for `revoke_lock`.
        if self.lib.nccl_comm_revoke.is_none() {
            for (aborted, needs_abort) in self.aborted.iter().zip(self.needs_abort.iter()) {
                if !aborted.load(Ordering::Acquire) {
                    needs_abort.store(true, Ordering::Release);
                }
            }
        }
        self.revoked.store(true, Ordering::Release);

        {
            let _lock = self.revoke_lock.lock().unwrap_or_else(|e| e.into_inner());
            if !self.revoke_completed.load(Ordering::Acquire) {
                let mut pending_poll = vec![false; self.comms.len()];
                if let Some(revoke_fn) = self.lib.nccl_comm_revoke {
                    for (idx, slot) in self.comms.iter().enumerate() {
                        let guard = slot.read().unwrap_or_else(|e| e.into_inner());
                        let comm = *guard;
                        if comm.is_null() || self.aborted[idx].load(Ordering::Acquire) {
                            continue;
                        }
                        // SAFETY: `guard` holds the per-rank read lock, preventing concurrent
                        // `ncclCommAbort` free on `comm`. `ncclCommRevoke` is designed to be
                        // invoked asynchronously to unblock collectives.
                        let rc = unsafe { revoke_fn(comm, NCCL_REVOKE_DEFAULT) };
                        drop(guard);
                        if rc == NCCL_SUCCESS || rc == NCCL_IN_PROGRESS {
                            pending_poll[idx] = true;
                        } else {
                            self.needs_abort[idx].store(true, Ordering::Release);
                        }
                    }

                    if let Some(get_async_err) = self.lib.nccl_comm_get_async_error {
                        let deadline = Instant::now() + timeout;
                        loop {
                            let mut any_in_progress = false;
                            for (idx, slot) in self.comms.iter().enumerate() {
                                if !pending_poll[idx]
                                    || self.aborted[idx].load(Ordering::Acquire)
                                {
                                    pending_poll[idx] = false;
                                    continue;
                                }
                                let guard = slot.read().unwrap_or_else(|e| e.into_inner());
                                let comm = *guard;
                                if comm.is_null() || self.aborted[idx].load(Ordering::Acquire) {
                                    pending_poll[idx] = false;
                                    continue;
                                }
                                let mut async_err: NcclResult = NCCL_SUCCESS;
                                // SAFETY: `guard` holds the per-rank read lock so `comm` is live,
                                // and `async_err` is a valid out-pointer.
                                let rc = unsafe { get_async_err(comm, &mut async_err) };
                                drop(guard);
                                if rc == NCCL_SUCCESS && async_err == NCCL_IN_PROGRESS {
                                    any_in_progress = true;
                                } else {
                                    pending_poll[idx] = false;
                                    if rc != NCCL_SUCCESS || async_err != NCCL_SUCCESS {
                                        self.needs_abort[idx].store(true, Ordering::Release);
                                    }
                                }
                            }
                            if !any_in_progress || Instant::now() >= deadline {
                                break;
                            }
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        // Any rank still reporting `NCCL_IN_PROGRESS` past `timeout` requires abort.
                        for (idx, &still_pending) in pending_poll.iter().enumerate() {
                            if still_pending {
                                self.needs_abort[idx].store(true, Ordering::Release);
                            }
                        }
                    } else {
                        // Without `ncclCommGetAsyncError`, conservatively mark revoked ranks for abort.
                        for (idx, &was_revoked) in pending_poll.iter().enumerate() {
                            if was_revoked {
                                self.needs_abort[idx].store(true, Ordering::Release);
                            }
                        }
                    }
                } else {
                    // Older NCCL (< 2.28) without `ncclCommRevoke`: mark every live rank for abort.
                    for (aborted, needs_abort) in self.aborted.iter().zip(self.needs_abort.iter()) {
                        if !aborted.load(Ordering::Acquire) {
                            needs_abort.store(true, Ordering::Release);
                        }
                    }
                }
                self.revoke_completed.store(true, Ordering::Release);
            }
        }

        // Only abort the calling thread's OWN rank communicator here so we never race a peer
        // thread that may still be executing `ncclSend`/`ncclRecv`/`ncclGroupEnd`.
        if let Some(my_rank) = calling_rank {
            self.abort_rank_if_needed(my_rank);
        }
        Ok(())
    }

    /// Borrow the safe per-rank communicator handle for `rank` (`0..world_size`).
    ///
    /// Returns [`Error::Cancelled`] immediately if this world has been revoked or `rank`'s
    /// communicator has already been aborted.
    pub fn rank(&self, rank: usize) -> Result<NcclRankComm<'_>> {
        self.ensure_rank_live(rank)?;
        Ok(NcclRankComm::new(RankCommBacking {
            lib: Some(self.lib), comm: &self.comms[rank], aborted: &self.aborted[rank],
            revoked: Some(&self.revoked), rank, world_size: self.comms.len(), device: self.devices[rank],
        }))
    }
}

impl Drop for NcclWorld {
    fn drop(&mut self) {
        for (idx, slot) in self.comms.iter_mut().enumerate() {
            let comm = slot.get_mut().unwrap_or_else(|e| e.into_inner());
            if !comm.is_null() {
                if !self.aborted[idx].swap(true, Ordering::AcqRel) {
                    if self.needs_abort[idx].load(Ordering::Acquire)
                        && let Some(abort_fn) = self.lib.nccl_comm_abort
                    {
                        // SAFETY: All rank threads have exited before `Drop` runs on the final
                        // clique owner; aborting errored/timed-out comms avoids `ncclCommDestroy` hangs.
                        let _ = unsafe { abort_fn(*comm) };
                    } else {
                        // SAFETY: `comm` was created by `ncclCommInitAll`, is owned exclusively by
                        // `self`, and has not been destroyed by `ncclCommAbort`.
                        let _ = unsafe { (self.lib.nccl_comm_destroy)(*comm) };
                    }
                }
                *comm = std::ptr::null_mut();
            }
        }
        // Credit NCCL communicator GPU memory back to each GPU's `varena::GpuMemoryManager`
        // once all communicators have been destroyed (`var-047`).
        for &dev in &self.devices {
            if let Some(mgr) = varena::GpuMemoryManager::get(dev) {
                mgr.credit_external_vram(varena::ExternalVramKind::NcclComm, self.world_tag);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct RankCommBacking<'a> {
    lib: Option<&'static NcclLib>,
    comm: &'a RwLock<NcclComm>,
    aborted: &'a AtomicBool,
    revoked: Option<&'a AtomicBool>,
    rank: usize,
    world_size: usize,
    device: c_int,
}

impl<'a> RankCommBacking<'a> {
    #[inline] fn is_cancelled(&self) -> bool { self.aborted.load(Ordering::Acquire) || self.revoked.is_some_and(|r| r.load(Ordering::Acquire)) }
    #[inline] fn lib(&self) -> Result<&'static NcclLib> { self.lib.ok_or_else(|| Error::CudaUnavailable("NCCL library unavailable".into())) }
    #[inline]
    fn ensure_live(&self) -> Result<()> {
        if self.rank >= self.world_size { return Err(Error::Config(format!("NCCL rank {} >= world_size {}", self.rank, self.world_size))); }
        if self.is_cancelled() { Err(Error::Cancelled) } else { Ok(()) }
    }
    fn read_live_comm(&self) -> Result<RwLockReadGuard<'a, NcclComm>> {
        self.ensure_live()?;
        let guard = self.comm.read().unwrap_or_else(|e| e.into_inner());
        if self.is_cancelled() || guard.is_null() { Err(Error::Cancelled) } else { Ok(guard) }
    }
}

/// Safe borrowed handle to one rank's NCCL communicator inside an [`NcclWorld`] or [`NcclProcessRankComm`].
///
/// Designed to be passed into a dedicated OS thread per GPU (e.g. inside `std::thread::scope`).
/// Deliberately neither `Sync`, `Clone`, nor `Copy` so two threads can never race concurrent
/// collectives on the same rank's communicator. Every NCCL call takes the per-rank `RwLock` read
/// guard (or reuses the enclosing [`Self::group`] guard) and fails with [`Error::Cancelled`] once
/// the world is revoked or the rank is aborted.
pub struct NcclRankComm<'a> {
    backing: RankCommBacking<'a>,
    active_group_comm: Cell<Option<NcclComm>>,
    group_depth: Cell<usize>,
}

// SAFETY: Each `NcclRankComm` references one rank's synchronized `RwLock<NcclComm>` + atomic
// latches. Because `NcclRankComm` is `!Sync`, it can only move across threads while no group runs.
unsafe impl Send for NcclRankComm<'_> {}

impl<'a> NcclRankComm<'a> {
    fn new(backing: RankCommBacking<'a>) -> Self {
        Self { backing, active_group_comm: Cell::new(None), group_depth: Cell::new(0) }
    }

    /// Rank ordinal (`0..world_size`).
    #[inline] pub fn rank(&self) -> usize { self.backing.rank }

    /// Total world size.
    #[inline] pub fn world_size(&self) -> usize { self.backing.world_size }

    /// CUDA device ordinal bound to this rank.
    #[inline] pub fn device(&self) -> c_int { self.backing.device }

    #[inline]
    fn with_live_comm<F: FnOnce(&'static NcclLib, NcclComm) -> Result<()>>(&self, f: F) -> Result<()> {
        self.backing.ensure_live()?;
        let lib = self.backing.lib()?;
        if self.group_depth.get() > 0 {
            let comm = self.active_group_comm.get().ok_or(Error::Cancelled)?;
            if comm.is_null() { return Err(Error::Cancelled); }
            f(lib, comm)
        } else {
            let guard = self.backing.read_live_comm()?;
            f(lib, *guard)
        }
    }

    /// Execute `body` inside a balanced `ncclGroupStart()` .. `ncclGroupEnd()` pair on the calling
    /// thread. Holds the per-rank `RwLock` read guard across the entire group so `ncclCommAbort`
    /// can never free the communicator between enqueuing ops and launching them in `ncclGroupEnd`,
    /// and uses RAII drop guards so `ncclGroupEnd()` always executes even if `body` returns an
    /// error or unwinds on panic.
    pub fn group<F>(&self, body: F) -> Result<()>
    where
        F: FnOnce(&Self) -> Result<()>,
    {
        self.backing.ensure_live()?;
        let lib = self.backing.lib()?;
        let outer_guard = if self.group_depth.get() == 0 {
            let guard = self.backing.read_live_comm()?;
            self.active_group_comm.set(Some(*guard));
            Some(guard)
        } else {
            None
        };
        let reset_active = outer_guard.is_some();

        struct GroupDepthGuard<'g, 'w> {
            comm: &'g NcclRankComm<'w>,
            reset_active: bool,
        }
        impl Drop for GroupDepthGuard<'_, '_> {
            fn drop(&mut self) {
                let prev = self.comm.group_depth.get();
                self.comm.group_depth.set(prev.saturating_sub(1));
                if self.reset_active {
                    self.comm.active_group_comm.set(None);
                }
            }
        }

        let prev_depth = self.group_depth.get();
        self.group_depth.set(prev_depth + 1);
        let _depth_guard = GroupDepthGuard {
            comm: self,
            reset_active,
        };

        struct GroupEndGuard<'g> {
            lib: &'g NcclLib,
            active: bool,
        }
        impl Drop for GroupEndGuard<'_> {
            fn drop(&mut self) {
                if self.active {
                    let _ = self.lib.group_end();
                }
            }
        }

        lib.group_start()?;
        let mut guard = GroupEndGuard {
            lib,
            active: true,
        };
        let body_res = body(self);
        guard.active = false;
        let end_res = lib.group_end();
        body_res.and(end_res)
    }

    fn send_raw(&self, send_ptr: CuDevicePtr, count: usize, dtype: NcclDataType, peer: usize, stream: CuStream) -> Result<()> {
        self.backing.ensure_live()?;
        if count == 0 { return Ok(()); }
        validate_peer("ncclSend", peer, self.world_size())?;
        validate_non_null("ncclSend", send_ptr)?;
        // SAFETY: Validated non-null device buffer, valid peer, live comm under read lock, valid stream.
        self.with_live_comm(|lib, comm| unsafe { lib.raw_send(comm, send_ptr, count, dtype, peer, stream) })
    }

    fn recv_raw(&self, recv_ptr: CuDevicePtr, count: usize, dtype: NcclDataType, peer: usize, stream: CuStream) -> Result<()> {
        self.backing.ensure_live()?;
        if count == 0 { return Ok(()); }
        validate_peer("ncclRecv", peer, self.world_size())?;
        validate_non_null("ncclRecv", recv_ptr)?;
        // SAFETY: Validated non-null device buffer, valid peer, live comm under read lock, valid stream.
        self.with_live_comm(|lib, comm| unsafe { lib.raw_recv(comm, recv_ptr, count, dtype, peer, stream) })
    }

    fn all_reduce_raw(&self, send_ptr: CuDevicePtr, recv_ptr: CuDevicePtr, count: usize, dtype: NcclDataType, op: NcclRedOp, stream: CuStream) -> Result<()> {
        self.backing.ensure_live()?;
        if count == 0 { return Ok(()); }
        validate_non_null("ncclAllReduce", send_ptr)?;
        validate_non_null("ncclAllReduce", recv_ptr)?;
        // SAFETY: Validated non-null device buffers, live comm under read lock, valid stream.
        self.with_live_comm(|lib, comm| unsafe { lib.raw_all_reduce(comm, send_ptr, recv_ptr, count, dtype, op, stream) })
    }

    pub fn send(&self, send_ptr: CuDevicePtr, count: usize, dtype: NcclDataType, peer: usize, stream: StreamHandle) -> Result<()> {
        self.send_raw(send_ptr, count, dtype, peer, stream.raw())
    }

    pub fn recv(&self, recv_ptr: CuDevicePtr, count: usize, dtype: NcclDataType, peer: usize, stream: StreamHandle) -> Result<()> {
        self.recv_raw(recv_ptr, count, dtype, peer, stream.raw())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn send_recv(&self, send_ptr: CuDevicePtr, send_count: usize, send_peer: usize, recv_ptr: CuDevicePtr, recv_count: usize, recv_peer: usize, dtype: NcclDataType, stream: StreamHandle) -> Result<()> {
        self.backing.ensure_live()?;
        if !validate_send_recv(self.rank(), self.world_size(), send_ptr, send_count, send_peer, recv_ptr, recv_count, recv_peer)? { return Ok(()); }
        self.group(|g| {
            if send_count > 0 { g.send(send_ptr, send_count, dtype, send_peer, stream)?; }
            if recv_count > 0 { g.recv(recv_ptr, recv_count, dtype, recv_peer, stream)?; }
            Ok(())
        })
    }

    pub fn all_to_all(&self, send_ptr: CuDevicePtr, recv_ptr: CuDevicePtr, count_per_rank: usize, dtype: NcclDataType, stream: StreamHandle) -> Result<()> {
        self.backing.ensure_live()?;
        let chunk_bytes = validate_all_to_all_equal(send_ptr, recv_ptr, count_per_rank, dtype, self.world_size())?;
        if chunk_bytes == 0 || (self.world_size() == 1 && send_ptr == recv_ptr) { return Ok(()); }
        let (rank, world_size) = (self.rank(), self.world_size());
        self.group(|g| {
            for peer in 0..world_size {
                if peer == rank && send_ptr == recv_ptr { continue; }
                let off = (peer * chunk_bytes) as u64;
                g.send(send_ptr + off, count_per_rank, dtype, peer, stream)?;
                g.recv(recv_ptr + off, count_per_rank, dtype, peer, stream)?;
            }
            Ok(())
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn all_to_all_ragged(&self, send_ptr: CuDevicePtr, send_counts: &[usize], send_displs: &[usize], recv_ptr: CuDevicePtr, recv_counts: &[usize], recv_displs: &[usize], dtype: NcclDataType, stream: StreamHandle) -> Result<()> {
        self.backing.ensure_live()?;
        let (rank, world_size) = (self.rank(), self.world_size());
        if !validate_all_to_all_ragged(rank, world_size, send_ptr, send_counts, send_displs, recv_ptr, recv_counts, recv_displs, dtype)? { return Ok(()); }
        let elem_bytes = dtype.byte_size();
        self.group(|g| {
            for peer in 0..world_size {
                let (sc, rc) = (send_counts[peer], recv_counts[peer]);
                let (sp, rp) = (send_ptr + (send_displs[peer] * elem_bytes) as u64, recv_ptr + (recv_displs[peer] * elem_bytes) as u64);
                if peer == rank && sc > 0 && sp == rp { continue; }
                if sc > 0 { g.send(sp, sc, dtype, peer, stream)?; }
                if rc > 0 { g.recv(rp, rc, dtype, peer, stream)?; }
            }
            Ok(())
        })
    }

    pub fn all_reduce(&self, send_ptr: CuDevicePtr, recv_ptr: CuDevicePtr, count: usize, dtype: NcclDataType, op: NcclRedOp, stream: StreamHandle) -> Result<()> {
        self.all_reduce_raw(send_ptr, recv_ptr, count, dtype, op, stream.raw())
    }

    pub fn all_gather(&self, send_ptr: CuDevicePtr, recv_ptr: CuDevicePtr, send_count: usize, dtype: NcclDataType, stream: StreamHandle) -> Result<()> {
        self.backing.ensure_live()?;
        if send_count == 0 { return Ok(()); }
        validate_non_null("ncclAllGather", send_ptr)?;
        validate_non_null("ncclAllGather", recv_ptr)?;
        // SAFETY: Validated non-null device buffers, live comm under read lock, valid stream.
        self.with_live_comm(|lib, comm| unsafe { lib.raw_all_gather(comm, send_ptr, recv_ptr, send_count, dtype, stream.raw()) })
    }

    pub fn all_gather_ragged(&self, send_ptr: CuDevicePtr, rank_counts: &[usize], recv_ptr: CuDevicePtr, dtype: NcclDataType, stream: StreamHandle) -> Result<()> {
        self.backing.ensure_live()?;
        let (rank, world_size) = (self.rank(), self.world_size());
        let (offsets, total) = validate_all_gather_ragged(rank, world_size, send_ptr, rank_counts, recv_ptr, dtype)?;
        if total == 0 { return Ok(()); }
        let my_count = rank_counts[rank];
        if my_count > 0 && rank_counts.iter().all(|&c| c == my_count) {
            return self.all_gather(send_ptr, recv_ptr, my_count, dtype, stream);
        }
        let elem_bytes = dtype.byte_size();
        let self_dst = recv_ptr + (offsets[rank] * elem_bytes) as u64;
        let need_self = my_count > 0 && send_ptr != self_dst;
        let need_remote = (0..world_size).any(|p| p != rank && (my_count > 0 || rank_counts[p] > 0));
        if !need_self && !need_remote { return Ok(()); }
        self.group(|g| {
            for (peer, &pc) in rank_counts.iter().enumerate() {
                if peer == rank {
                    if need_self { g.send(send_ptr, my_count, dtype, rank, stream)?; g.recv(self_dst, my_count, dtype, rank, stream)?; }
                    continue;
                }
                if my_count > 0 { g.send(send_ptr, my_count, dtype, peer, stream)?; }
                if pc > 0 { g.recv(recv_ptr + (offsets[peer] * elem_bytes) as u64, pc, dtype, peer, stream)?; }
            }
            Ok(())
        })
    }

    pub fn broadcast(&self, send_ptr: CuDevicePtr, recv_ptr: CuDevicePtr, count: usize, dtype: NcclDataType, root: usize, stream: StreamHandle) -> Result<()> {
        self.backing.ensure_live()?;
        if !validate_broadcast(self.rank(), self.world_size(), send_ptr, recv_ptr, count, root)? { return Ok(()); }
        // SAFETY: Validated non-null pointers, in-bounds root, live comm under read lock, valid stream.
        self.with_live_comm(|lib, comm| unsafe { lib.raw_broadcast(comm, send_ptr, recv_ptr, count, dtype, root, stream.raw()) })
    }

    fn warm_connect_on_raw_stream(&self, scratch_ptr: CuDevicePtr, scratch_bytes: usize, stream: CuStream) -> Result<()> {
        self.backing.ensure_live()?;
        validate_warm_connect_buffer(scratch_ptr, scratch_bytes, self.world_size())?;
        self.all_reduce_raw(scratch_ptr, scratch_ptr, 1, NcclDataType::Uint8, NcclRedOp::Sum, stream)?;
        let (rank, world_size) = (self.rank(), self.world_size());
        if world_size > 1 {
            self.group(|g| {
                for peer in 0..world_size {
                    if peer != rank {
                        g.send_raw(scratch_ptr + rank as u64, 1, NcclDataType::Uint8, peer, stream)?;
                        g.recv_raw(scratch_ptr + peer as u64, 1, NcclDataType::Uint8, peer, stream)?;
                    }
                }
                Ok(())
            })?;
        }
        Ok(())
    }
}

/// Abort (falling back to destroy when `ncclCommAbort` is unavailable) every non-null communicator
/// in `comms`, nulling each slot in place so no communicator is ever reused or double-freed.
///
/// Strictly scoped to `comms` so disjoint healthy cliques are never affected.
fn abort_nccl_comms(lib: &NcclLib, comms: &mut [NcclComm]) {
    for comm in comms.iter_mut() {
        if !comm.is_null() {
            let raw = *comm;
            *comm = std::ptr::null_mut();
            if let Some(abort_fn) = lib.nccl_comm_abort {
                // SAFETY: `raw` is exclusively owned by this failing init group and nulled above;
                // `ncclCommAbort` tears down errored/partial communicators without hanging.
                let _ = unsafe { abort_fn(raw) };
            } else {
                // SAFETY: Fallback cleanup when `ncclCommAbort` is unavailable; handle nulled above.
                let _ = unsafe { (lib.nccl_comm_destroy)(raw) };
            }
        }
    }
}

/// Revoke and abort (falling back to destroy) every non-null communicator in `comms`, nulling each
/// slot in place. Strictly scoped to `comms` so disjoint healthy cliques are never affected.
fn unwind_nccl_comms(lib: &NcclLib, comms: &mut [NcclComm]) {
    if let Some(revoke_fn) = lib.nccl_comm_revoke {
        for &comm in comms.iter() {
            if !comm.is_null() {
                // SAFETY: `comm` is an exclusively owned non-null communicator handle in this
                // failing init group; revoking unblocks any pending/partial group state before abort.
                let _ = unsafe { revoke_fn(comm, NCCL_REVOKE_DEFAULT) };
            }
        }
    }
    abort_nccl_comms(lib, comms);
}

/// Operations required to validate, execute, drain, and unwind an NCCL clique warm-up exchange.
///
/// Implemented by [`CudaNcclWarmupOps`] for live CUDA + NCCL execution and by deterministic CPU
/// fault-injection mocks in unit tests so the exact same validation, group-launch, drain, and
/// unwind state machine is verified without GPU hardware.
trait WarmupOps {
    type CtxGuard;

    fn nranks(&self) -> usize;
    fn validate_comm(&self, rank: usize) -> Result<()>;
    fn retain_context(&mut self, rank: usize) -> Result<()>;
    fn push_context(&mut self, rank: usize) -> Result<Self::CtxGuard>;
    fn pop_context(&mut self, rank: usize, guard: Self::CtxGuard) -> Result<()>;
    fn create_stream(&mut self, rank: usize) -> Result<()>;
    fn alloc_buffer(&mut self, rank: usize, buf_bytes: usize) -> Result<()>;
    fn validate_rank_ready(&self, rank: usize) -> Result<()>;
    fn group_start(&mut self) -> Result<()>;
    fn group_end(&mut self) -> Result<()>;
    fn enqueue_all_reduce(&mut self, rank: usize) -> Result<()>;
    fn enqueue_send(&mut self, rank: usize, peer: usize) -> Result<()>;
    fn enqueue_recv(&mut self, rank: usize, peer: usize) -> Result<()>;
    fn synchronize_stream(&mut self, rank: usize) -> Result<()>;
    fn revoke_group(&mut self) -> bool;
    fn unwind_group(&mut self);
    fn release_resources(&mut self);
}

struct CudaNcclWarmupOps<'a> {
    lib: &'a NcclLib,
    driver: &'a crate::cuda_ffi::CudaDriver,
    devices: &'a [c_int],
    comms: &'a mut [NcclComm],
    managers: &'a [Option<Arc<varena::GpuMemoryManager>>],
    retained_ctxs: Vec<Option<crate::cuda_ffi::CuContext>>,
    streams: Vec<Option<CuStream>>,
    temp_bufs: Vec<Option<u64>>,
    revoked_group: bool,
    unwound_group: bool,
}

impl<'a> CudaNcclWarmupOps<'a> {
    fn new(
        lib: &'a NcclLib,
        driver: &'a crate::cuda_ffi::CudaDriver,
        devices: &'a [c_int],
        comms: &'a mut [NcclComm],
        managers: &'a [Option<Arc<varena::GpuMemoryManager>>],
    ) -> Self {
        let nranks = devices.len();
        Self {
            lib,
            driver,
            devices,
            comms,
            managers,
            retained_ctxs: vec![None; nranks],
            streams: vec![None; nranks],
            temp_bufs: vec![None; nranks],
            revoked_group: false,
            unwound_group: false,
        }
    }
    fn rank_launch_handles(&self, rank: usize) -> Result<(NcclComm, u64, CuStream)> {
        let comm = self.comms[rank];
        if comm.is_null() {
            return Err(Error::Kernel(format!(
                "NCCL warm-up null communicator for rank {rank}"
            )));
        }
        let ptr = self.temp_bufs[rank]
            .ok_or_else(|| Error::Kernel(format!("NCCL warm-up missing buffer for rank {rank}")))?;
        let stream = self.streams[rank]
            .ok_or_else(|| Error::Kernel(format!("NCCL warm-up missing stream for rank {rank}")))?;
        Ok((comm, ptr, stream))
    }
}

impl<'a> WarmupOps for CudaNcclWarmupOps<'a> {
    type CtxGuard = crate::cuda_ffi::CtxPushGuard<'a>;

    fn nranks(&self) -> usize {
        self.devices.len()
    }

    fn validate_comm(&self, rank: usize) -> Result<()> {
        let Some(&comm) = self.comms.get(rank) else {
            return Err(Error::Config(format!(
                "NCCL warm-up rank {rank} out of bounds for {} communicators",
                self.comms.len()
            )));
        };
        if comm.is_null() {
            return Err(Error::Kernel(format!(
                "NCCL warm-up encountered null communicator handle at rank {rank} (device {})",
                self.devices[rank]
            )));
        }
        Ok(())
    }

    fn retain_context(&mut self, rank: usize) -> Result<()> {
        let dev = self.devices[rank];
        let ctx = self.driver.device_primary_ctx_retain(dev)?;
        if ctx.is_null() {
            // SAFETY: Balances `device_primary_ctx_retain(dev)` if a broken driver returned null.
            let _ = unsafe { self.driver.device_primary_ctx_release(dev) };
            return Err(Error::Kernel(format!(
                "cuDevicePrimaryCtxRetain returned null context for rank {rank} (device {dev})"
            )));
        }
        self.retained_ctxs[rank] = Some(ctx);
        Ok(())
    }

    fn push_context(&mut self, rank: usize) -> Result<Self::CtxGuard> {
        let ctx = self.retained_ctxs[rank].ok_or_else(|| {
            Error::Kernel(format!(
                "NCCL warm-up missing retained CUDA context for rank {rank} (device {})",
                self.devices[rank]
            ))
        })?;
        let driver: &'a crate::cuda_ffi::CudaDriver = self.driver;
        // SAFETY: `ctx` is a non-null primary context retained in `self.retained_ctxs[rank]` and
        // released only in `release_resources` / `Drop`, strictly after every `CtxPushGuard` drops.
        unsafe { driver.ctx_push_current(ctx) }
    }

    fn pop_context(&mut self, _rank: usize, guard: Self::CtxGuard) -> Result<()> {
        drop(guard);
        Ok(())
    }

    fn create_stream(&mut self, rank: usize) -> Result<()> {
        let stream = self
            .driver
            .stream_create(crate::cuda_ffi::CU_STREAM_NON_BLOCKING)?;
        if stream.is_null() {
            return Err(Error::Kernel(format!(
                "cuStreamCreate returned null warm-up stream for rank {rank} (device {})",
                self.devices[rank]
            )));
        }
        self.streams[rank] = Some(stream);
        Ok(())
    }

    fn alloc_buffer(&mut self, rank: usize, buf_bytes: usize) -> Result<()> {
        let mgr = self.managers[rank].as_ref().ok_or_else(|| {
            Error::CudaUnavailable(format!(
                "NCCL warm-up requires varena::GpuMemoryManager on rank {rank} (device {})",
                self.devices[rank]
            ))
        })?;
        let stream = self.streams[rank].ok_or_else(|| {
            Error::Kernel(format!(
                "NCCL warm-up missing validated stream before buffer allocation for rank {rank} (device {})",
                self.devices[rank]
            ))
        })?;
        let ptr = mgr
            .alloc_persistent(buf_bytes, stream as usize as u64)
            .map_err(crate::cuda_ffi::varena_bridge::map_varena_err)?;
        if ptr == 0 {
            return Err(Error::Kernel(format!(
                "NCCL warm-up allocated null device buffer for rank {rank} (device {})",
                self.devices[rank]
            )));
        }
        self.temp_bufs[rank] = Some(ptr);
        Ok(())
    }

    fn validate_rank_ready(&self, rank: usize) -> Result<()> {
        let _ = self.rank_launch_handles(rank)?;
        if self
            .retained_ctxs
            .get(rank)
            .copied()
            .flatten()
            .is_none_or(|c| c.is_null())
            || self
                .streams
                .get(rank)
                .copied()
                .flatten()
                .is_none_or(|s| s.is_null())
            || self
                .temp_bufs
                .get(rank)
                .copied()
                .flatten()
                .is_none_or(|p| p == 0)
        {
            return Err(Error::Kernel(format!(
                "NCCL warm-up rank {rank} failed precondition validation (device {})",
                self.devices[rank]
            )));
        }
        Ok(())
    }

    fn group_start(&mut self) -> Result<()> {
        self.lib.group_start()
    }

    fn group_end(&mut self) -> Result<()> {
        self.lib.group_end()
    }

    fn enqueue_all_reduce(&mut self, rank: usize) -> Result<()> {
        let (comm, ptr, stream) = self.rank_launch_handles(rank)?;
        // SAFETY: `ptr` is a live `buf_bytes`-byte buffer on `self.devices[rank]`, `comm` is a
        // validated non-null communicator, `stream` is a validated non-blocking stream on
        // `self.devices[rank]`, and `rank`'s primary CUDA context is currently pushed.
        let rc = unsafe {
            (self.lib.nccl_all_reduce)(
                ptr as *const c_void,
                ptr as *mut c_void,
                1,
                NcclDataType::Uint8 as c_int,
                NcclRedOp::Sum as c_int,
                comm,
                stream,
            )
        };
        self.lib.check("ncclAllReduce(warmup)", rc)
    }

    fn enqueue_send(&mut self, rank: usize, peer: usize) -> Result<()> {
        let (comm, ptr, stream) = self.rank_launch_handles(rank)?;
        let send_ptr = (ptr + rank as u64) as *const c_void;
        // SAFETY: `send_ptr` (`ptr + rank`) is strictly within `[ptr, ptr + buf_bytes)` and
        // disjoint from every `recv_ptr` (`ptr + peer`, `peer != rank`), `comm` and `stream` are
        // validated on `self.devices[rank]`, and `rank`'s primary CUDA context is currently pushed.
        let rc = unsafe {
            (self.lib.nccl_send)(
                send_ptr,
                1,
                NcclDataType::Uint8 as c_int,
                peer as c_int,
                comm,
                stream,
            )
        };
        self.lib.check("ncclSend(warmup)", rc)
    }

    fn enqueue_recv(&mut self, rank: usize, peer: usize) -> Result<()> {
        let (comm, ptr, stream) = self.rank_launch_handles(rank)?;
        let recv_ptr = (ptr + peer as u64) as *mut c_void;
        // SAFETY: `recv_ptr` (`ptr + peer`) is strictly within `[ptr, ptr + buf_bytes)` and
        // disjoint from `send_ptr` (`ptr + rank`), `comm` and `stream` are validated on
        // `self.devices[rank]`, and `rank`'s primary CUDA context is currently pushed.
        let rc = unsafe {
            (self.lib.nccl_recv)(
                recv_ptr,
                1,
                NcclDataType::Uint8 as c_int,
                peer as c_int,
                comm,
                stream,
            )
        };
        self.lib.check("ncclRecv(warmup)", rc)
    }

    fn synchronize_stream(&mut self, rank: usize) -> Result<()> {
        let stream = self.streams[rank].ok_or_else(|| {
            Error::Kernel(format!(
                "NCCL warm-up missing stream during drain for rank {rank}"
            ))
        })?;
        // SAFETY: `stream` is a live validated warm-up stream owned by `self.devices[rank]`, and
        // `rank`'s primary CUDA context is currently pushed on this thread.
        unsafe { self.driver.stream_synchronize(stream) }
    }

    fn revoke_group(&mut self) -> bool {
        let Some(revoke_fn) = self.lib.nccl_comm_revoke else {
            return false;
        };
        if !self.revoked_group {
            self.revoked_group = true;
            for &comm in self.comms.iter() {
                if !comm.is_null() {
                    // SAFETY: `comm` is an exclusively owned non-null communicator belonging
                    // strictly to this failing warm-up group; revoking signals NCCL to abort any
                    // queued partial group work without affecting disjoint cliques.
                    let _ = unsafe { revoke_fn(comm, NCCL_REVOKE_DEFAULT) };
                }
            }
        }
        true
    }

    fn unwind_group(&mut self) {
        if self.unwound_group {
            return;
        }
        self.unwound_group = true;
        if !self.revoked_group {
            let _ = self.revoke_group();
        }
        abort_nccl_comms(self.lib, self.comms);
    }

    fn release_resources(&mut self) {
        let nranks = self.devices.len();
        // 1. Free and trim temporary warm-up buffers while each rank's warm-up stream is still live.
        for rank in 0..nranks {
            if let Some(ptr) = self.temp_bufs[rank].take()
                && let Some(ref mgr) = self.managers[rank]
            {
                let stream_u64 = self.streams[rank].map_or(0, |s| s as usize as u64);
                let _ = mgr.free_persistent(ptr, stream_u64);
                let _ = mgr.trim_fast_on_stream(stream_u64);
            }
        }
        // 2. Destroy temporary warm-up streams while each rank's primary context is still retained.
        for rank in 0..nranks {
            if let Some(stream) = self.streams[rank].take()
                && let Some(ctx) = self.retained_ctxs[rank]
            {
                // SAFETY: `ctx` is still retained for `self.devices[rank]`, and `stream` was
                // created on `ctx` and is no longer referenced after drain or communicator unwind.
                if let Ok(_guard) = unsafe { self.driver.ctx_push_current(ctx) } {
                    // SAFETY: `ctx` is current on this thread and `stream` is exclusively owned here.
                    let _ = unsafe { self.driver.stream_destroy(stream) };
                }
            }
        }
        // 3. Release retained primary CUDA contexts last (after all streams on them are destroyed).
        for rank in 0..nranks {
            if self.retained_ctxs[rank].take().is_some() {
                // SAFETY: Balances `device_primary_ctx_retain(self.devices[rank])` from Phase 0.
                let _ = unsafe { self.driver.device_primary_ctx_release(self.devices[rank]) };
            }
        }
    }
}

impl Drop for CudaNcclWarmupOps<'_> {
    fn drop(&mut self) {
        self.release_resources();
    }
}

fn run_warmup_group_phase<O, F>(ops: &mut O, first_err: &mut Option<Error>, mut enqueue_rank: F)
where
    O: WarmupOps,
    F: FnMut(&mut O, usize, &mut bool) -> Result<()>,
{
    let record_err = |slot: &mut Option<Error>, err: Error| {
        if slot.is_none() {
            *slot = Some(err);
        }
    };

    if let Err(err) = ops.group_start() {
        record_err(first_err, err);
        return;
    }

    let nranks = ops.nranks();
    let mut enqueued_any = false;
    let mut phase_failed = false;

    for rank in 0..nranks {
        let guard = match ops.push_context(rank) {
            Ok(g) => g,
            Err(err) => {
                record_err(first_err, err);
                phase_failed = true;
                break;
            }
        };
        let enqueue_res = enqueue_rank(ops, rank, &mut enqueued_any);
        let pop_res = ops.pop_context(rank, guard);
        if let Err(err) = enqueue_res {
            record_err(first_err, err);
            phase_failed = true;
        }
        if let Err(err) = pop_res {
            record_err(first_err, err);
            phase_failed = true;
        }
        if phase_failed {
            break;
        }
    }

    if !phase_failed {
        if let Err(err) = ops.group_end() {
            record_err(first_err, err);
        }
    } else if !enqueued_any {
        // Failed before any rank enqueued an NCCL operation into this group: balance `group_start`
        // cleanly with zero launches.
        if let Err(err) = ops.group_end() {
            record_err(first_err, err);
        }
    } else {
        // At least one rank already enqueued an NCCL operation into this open group. Never launch
        // an unmatched partial group on live communicators (which wedges healthy peers waiting on
        // missing ranks): revoke THIS group's communicators first, and only call `group_end` when
        // revocation is supported so NCCL aborts the partial group and resets group depth cleanly.
        if ops.revoke_group() {
            let _ = ops.group_end();
        }
    }
}

fn run_warmup_exchange_with_ops<O: WarmupOps>(ops: &mut O) -> Result<()> {
    let nranks = ops.nranks();
    if nranks <= 1 {
        return Ok(());
    }
    let buf_bytes = nranks.max(256);

    let mut first_err: Option<Error> = None;
    let record_err = |slot: &mut Option<Error>, err: Error| {
        if slot.is_none() {
            *slot = Some(err);
        }
    };

    // Phase 0: Validate EVERY rank's communicator, CUDA context (retain + push + pop), dedicated
    // non-blocking stream, and temporary device buffer BEFORE launching any grouped NCCL operation.
    for rank in 0..nranks {
        if let Err(err) = ops.validate_comm(rank) {
            record_err(&mut first_err, err);
            break;
        }
        if let Err(err) = ops.retain_context(rank) {
            record_err(&mut first_err, err);
            break;
        }
        let guard = match ops.push_context(rank) {
            Ok(g) => g,
            Err(err) => {
                record_err(&mut first_err, err);
                break;
            }
        };
        let stream_res = ops.create_stream(rank);
        let pop_res = ops.pop_context(rank, guard);
        if let Err(err) = stream_res {
            record_err(&mut first_err, err);
        }
        if let Err(err) = pop_res {
            record_err(&mut first_err, err);
        }
        if first_err.is_some() {
            break;
        }
        if let Err(err) = ops.alloc_buffer(rank, buf_bytes) {
            record_err(&mut first_err, err);
            break;
        }
        if let Err(err) = ops.validate_rank_ready(rank) {
            record_err(&mut first_err, err);
            break;
        }
    }

    // Phase 1: 1-byte collective `ncclAllReduce` warm-up across all ranks.
    if first_err.is_none() {
        run_warmup_group_phase(ops, &mut first_err, |ops, rank, enqueued_any| {
            ops.enqueue_all_reduce(rank)?;
            *enqueued_any = true;
            Ok(())
        });
    }

    // Phase 2: Grouped pairwise 1-byte `ncclSend`/`ncclRecv` across every `(rank, peer)` pair so
    // NCCL connects all P2P channels (required by Ulysses All-to-All, not just Ring/Tree
    // collective neighbors) before `ncclCommMemStats` / `cuMemGetInfo` accounting.
    if first_err.is_none() {
        run_warmup_group_phase(ops, &mut first_err, |ops, rank, enqueued_any| {
            for peer in (0..nranks).filter(|&p| p != rank) {
                ops.enqueue_send(rank, peer)?;
                *enqueued_any = true;
                ops.enqueue_recv(rank, peer)?;
                *enqueued_any = true;
            }
            Ok(())
        });
    }

    // Phase 3: Drain EVERY rank's warm-up stream and propagate any push, sync, or pop failure
    // cleanly (never discard synchronization errors!). Stop on the first drain error so we do not
    // hang synchronizing peer streams whose partner faulted.
    if first_err.is_none() {
        for rank in 0..nranks {
            let guard = match ops.push_context(rank) {
                Ok(g) => g,
                Err(err) => {
                    record_err(&mut first_err, err);
                    break;
                }
            };
            let sync_res = ops.synchronize_stream(rank);
            let pop_res = ops.pop_context(rank, guard);
            if let Err(err) = sync_res {
                record_err(&mut first_err, err);
            }
            if let Err(err) = pop_res {
                record_err(&mut first_err, err);
            }
            if first_err.is_some() {
                break;
            }
        }
    }

    // On any failure, unwind/abort THIS group's communicators BEFORE releasing temporary warm-up
    // buffers/streams so no in-flight kernel can access freed memory and no peer remains wedged.
    if first_err.is_some() {
        ops.unwind_group();
    }

    // Always free temporary buffers, destroy temporary streams, and release retained contexts so
    // `cuMemGetInfo` fallback delta reflects ONLY NCCL's retained comm memory on success and zero
    // resources leak on failure.
    ops.release_resources();

    match first_err {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

/// Execute a tiny 1-byte `ncclAllReduce` plus grouped pairwise `ncclSend`/`ncclRecv` warm-up
/// exchange across all newly initialized ranks (`nranks > 1`) so NCCL connects all collective and
/// point-to-point peer channels and allocates its per-peer/per-channel buffers up front before
/// `ncclCommMemStats` / `cuMemGetInfo` delta accounting (`var-047`).
fn run_warmup_exchange(
    lib: &NcclLib,
    devices: &[c_int],
    comms: &mut [NcclComm],
    managers: &[Option<Arc<varena::GpuMemoryManager>>],
) -> Result<()> {
    let nranks = devices.len();
    if nranks <= 1 {
        return Ok(());
    }
    if comms.len() != nranks || managers.len() != nranks {
        unwind_nccl_comms(lib, comms);
        return Err(Error::Config(format!(
            "NCCL warm-up rank count mismatch: devices={nranks}, comms={}, managers={}",
            comms.len(),
            managers.len()
        )));
    }
    let driver = match crate::cuda_ffi::CudaDriver::load() {
        Ok(d) => d,
        Err(err) => {
            unwind_nccl_comms(lib, comms);
            return Err(err);
        }
    };
    let mut ops = CudaNcclWarmupOps::new(lib, &driver, devices, comms, managers);
    run_warmup_exchange_with_ops(&mut ops)
}

fn validate_device_list(devices: &[c_int]) -> Result<()> {
    if devices.is_empty() {
        return Err(Error::Config(
            "NcclWorld requires at least 1 CUDA device".to_owned(),
        ));
    }
    for (idx, &dev) in devices.iter().enumerate() {
        if dev < 0 {
            return Err(Error::Config(format!(
                "invalid negative CUDA device ordinal {dev} at rank {idx}"
            )));
        }
        if devices[..idx].contains(&dev) {
            return Err(Error::Config(format!(
                "duplicate CUDA device ordinal {dev} in NcclWorld device list {devices:?}"
            )));
        }
    }
    Ok(())
}

/// Build an ordered list of candidate `libnccl.so.2` names/paths via the standard dynamic loader
/// and system library directories only (no env overrides or retired Python/conda/venv paths, `cl-1379`).
#[cfg(not(target_os = "windows"))]
fn discover_nccl_candidates() -> Vec<String> {
    let mut out = Vec::new();
    let mut push_unique = |candidate: String| {
        if !candidate.is_empty() && !out.contains(&candidate) {
            out.push(candidate);
        }
    };

    // 1. Standard OS dynamic linker search (`/etc/ld.so.cache`, loader path).
    push_unique("libnccl.so.2".to_owned());
    push_unique("libnccl.so".to_owned());

    // 2. Standard system / CUDA / NGC container paths.
    for static_path in [
        "/usr/lib/x86_64-linux-gnu/libnccl.so.2",
        "/usr/lib/aarch64-linux-gnu/libnccl.so.2",
        "/usr/local/cuda/lib64/libnccl.so.2",
        "/usr/local/nvidia/lib64/libnccl.so.2",
        "/usr/lib64/libnccl.so.2",
        "/usr/lib/libnccl.so.2",
    ] {
        if Path::new(static_path).is_file() {
            push_unique(static_path.to_owned());
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nccl_abi_enum_discriminants_match_nccl_h() {
        assert_eq!(NcclDataType::Int8 as i32, 0);
        assert_eq!(NcclDataType::Uint8 as i32, 1);
        assert_eq!(NcclDataType::Int32 as i32, 2);
        assert_eq!(NcclDataType::Uint32 as i32, 3);
        assert_eq!(NcclDataType::Int64 as i32, 4);
        assert_eq!(NcclDataType::Uint64 as i32, 5);
        assert_eq!(NcclDataType::Float16 as i32, 6);
        assert_eq!(NcclDataType::Float32 as i32, 7);
        assert_eq!(NcclDataType::Float64 as i32, 8);
        assert_eq!(NcclDataType::Bfloat16 as i32, 9);
        assert_eq!(NcclDataType::Uint8.byte_size(), 1);
        assert_eq!(NcclDataType::Bfloat16.byte_size(), 2);
        assert_eq!(NcclDataType::Float32.byte_size(), 4);

        assert_eq!(NcclRedOp::Sum as i32, 0);
        assert_eq!(NcclRedOp::Prod as i32, 1);
        assert_eq!(NcclRedOp::Max as i32, 2);
        assert_eq!(NcclRedOp::Min as i32, 3);
        assert_eq!(NcclRedOp::Avg as i32, 4);

        assert_eq!(NCCL_IN_PROGRESS, 7);
        assert_eq!(NCCL_REVOKE_DEFAULT, 0);
        assert_eq!(NcclCommMemStat::GpuMemSuspend as i32, 0);
        assert_eq!(NcclCommMemStat::GpuMemSuspended as i32, 1);
        assert_eq!(NcclCommMemStat::GpuMemPersist as i32, 2);
        assert_eq!(NcclCommMemStat::GpuMemTotal as i32, 3);
    }

    #[test]
    fn var047_world_config_defaults_to_warmup_exchange() {
        let cfg = NcclWorldConfig::default();
        assert!(cfg.warmup_exchange);
        assert_eq!(cfg.max_live_comms_per_gpu, None);
    }

    #[test]
    fn nccl_lib_load_returns_process_wide_static_reference() {
        let first: Result<&'static NcclLib> = NcclLib::load();
        if let Ok(a) = first {
            let b: &'static NcclLib = NcclLib::load().expect("cached NcclLib must remain Ok");
            assert!(
                std::ptr::eq(a, b),
                "NcclLib::load() must return the same OnceLock-pinned static instance"
            );
        }
    }

    #[test]
    fn var047_live_comm_limiter_enforces_per_gpu_bound_atomically() {
        let limiter = LiveCommLimiter::new(2);
        assert_eq!(limiter.live_count(0), 0);
        assert_eq!(limiter.live_count(1), 0);

        let g1 = limiter.try_acquire(&[0, 1], None).unwrap();
        assert_eq!(limiter.live_count(0), 1);
        assert_eq!(limiter.live_count(1), 1);

        let g2 = limiter.try_acquire(&[0, 2], None).unwrap();
        assert_eq!(limiter.live_count(0), 2);
        assert_eq!(limiter.live_count(1), 1);
        assert_eq!(limiter.live_count(2), 1);

        // GPU 0 is at max=2 -> acquiring [0, 3] MUST reject cleanly AND NOT leak count on GPU 3!
        let err = limiter
            .try_acquire(&[0, 3], None)
            .expect_err("GPU 0 at live comm cap must reject");
        assert!(matches!(err, Error::Config(ref msg) if msg.contains("max 2 per GPU")));
        assert_eq!(limiter.live_count(0), 2);
        assert_eq!(limiter.live_count(3), 0);

        // Dropping g1 frees slots on GPUs 0 & 1 -> now [0, 3] succeeds!
        drop(g1);
        assert_eq!(limiter.live_count(0), 1);
        assert_eq!(limiter.live_count(1), 0);
        let g3 = limiter.try_acquire(&[0, 3], None).unwrap();
        assert_eq!(limiter.live_count(0), 2);
        assert_eq!(limiter.live_count(3), 1);

        drop(g2);
        drop(g3);
        assert_eq!(limiter.live_count(0), 0);
        assert_eq!(limiter.live_count(2), 0);
        assert_eq!(limiter.live_count(3), 0);
    }

    #[test]
    fn validate_device_list_rejects_empty_negative_and_duplicate() {
        assert!(validate_device_list(&[]).is_err());
        assert!(validate_device_list(&[-1]).is_err());
        assert!(validate_device_list(&[0, 1, 0]).is_err());
        assert!(validate_device_list(&[0]).is_ok());
        assert!(validate_device_list(&[0, 1, 2, 3, 4, 5, 6]).is_ok());
    }

    #[cfg(not(target_os = "windows"))]
    #[test]
    fn discover_nccl_candidates_includes_standard_sonames() {
        let candidates = discover_nccl_candidates();
        assert!(candidates.iter().any(|c| c == "libnccl.so.2"));
        assert!(candidates.iter().any(|c| c == "libnccl.so"));
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn nccl_load_returns_unsupported_on_windows() {
        let err = NcclLib::load().err().expect("NCCL must fail cleanly on Windows");
        assert!(
            matches!(err, Error::Unsupported(ref msg) if msg.contains("Linux-only")),
            "expected Unsupported Linux-only error, got {err:?}"
        );
    }

    type RankCallHook = Box<dyn FnMut(usize, usize) -> Result<()>>;
    type RankHook = Box<dyn FnMut(usize) -> Result<()>>;
    type PeerHook = Box<dyn FnMut(usize, usize) -> Result<()>>;

    #[derive(Debug, Clone)]
    struct MockCommState {
        gang: String,
        device: c_int,
        rank: usize,
        world_size: usize,
        revoked: bool,
        aborted: bool,
        all_reduce_enqueued: usize,
        send_enqueued: usize,
        recv_enqueued: usize,
        all_reduce_launched: usize,
        p2p_launched: usize,
        stream_synced: usize,
        stream_live: bool,
        buffer_live: bool,
        ctx_retained: bool,
    }

    #[derive(Debug)]
    struct PublishedMockClique {
        comm_ids: Vec<u64>,
        _slot_guard: LiveCommSlotGuard,
    }

    struct MockFabric {
        limiter: Arc<LiveCommLimiter>,
        next_comm_id: u64,
        comms: BTreeMap<u64, MockCommState>,
        published_cliques: BTreeMap<String, PublishedMockClique>,
        group_depth: usize,
        open_group_comms: Vec<u64>,
        open_group_is_p2p: bool,
        group_start_calls: usize,
        group_end_calls: usize,
        launched_complete_groups: usize,
        launched_partial_groups: usize,
        revoked_group_unwinds: usize,
        active_ctx_stack: Vec<c_int>,
    }

    impl MockFabric {
        fn new(max_live_comms_per_gpu: usize) -> Self {
            Self {
                limiter: LiveCommLimiter::new(max_live_comms_per_gpu),
                next_comm_id: 1,
                comms: BTreeMap::new(),
                published_cliques: BTreeMap::new(),
                group_depth: 0,
                open_group_comms: Vec::new(),
                open_group_is_p2p: false,
                group_start_calls: 0,
                group_end_calls: 0,
                launched_complete_groups: 0,
                launched_partial_groups: 0,
                revoked_group_unwinds: 0,
                active_ctx_stack: Vec::new(),
            }
        }

        fn init_and_publish_clique(
            &mut self,
            gang: &str,
            devices: &[c_int],
            hooks: MockWarmupHooks,
        ) -> Result<Vec<u64>> {
            validate_device_list(devices)?;
            let slot_guard = self.limiter.try_acquire(devices, None)?;
            let mut comm_ids = Vec::with_capacity(devices.len());
            for (rank, &device) in devices.iter().enumerate() {
                let id = self.next_comm_id;
                self.next_comm_id += 1;
                self.comms.insert(
                    id,
                    MockCommState {
                        gang: gang.to_owned(),
                        device,
                        rank,
                        world_size: devices.len(),
                        revoked: false,
                        aborted: false,
                        all_reduce_enqueued: 0,
                        send_enqueued: 0,
                        recv_enqueued: 0,
                        all_reduce_launched: 0,
                        p2p_launched: 0,
                        stream_synced: 0,
                        stream_live: false,
                        buffer_live: false,
                        ctx_retained: false,
                    },
                );
                comm_ids.push(id);
            }

            if devices.len() > 1 {
                let warmup_res = {
                    let mut ops =
                        MockWarmupOps::new(self, devices.to_vec(), comm_ids.clone(), hooks);
                    run_warmup_exchange_with_ops(&mut ops)
                };
                // On `Err`, `slot_guard` drops here without publishing `gang` into `published_cliques`.
                warmup_res?;
            }

            self.published_cliques.insert(
                gang.to_owned(),
                PublishedMockClique {
                    comm_ids: comm_ids.clone(),
                    _slot_guard: slot_guard,
                },
            );
            Ok(comm_ids)
        }

        fn gang_comms(&self, gang: &str) -> Vec<&MockCommState> {
            self.comms.values().filter(|c| c.gang == gang).collect()
        }

        fn assert_failed_gang_unwound(
            &self,
            gang: &str,
            devices: &[c_int],
            expect_revoked: bool,
        ) {
            assert!(!self.published_cliques.contains_key(gang));
            assert_eq!(self.launched_partial_groups, 0);
            assert!(self.active_ctx_stack.is_empty());
            for &dev in devices {
                assert_eq!(self.limiter.live_count(dev), 0);
            }
            let comms = self.gang_comms(gang);
            assert_eq!(comms.len(), devices.len());
            for st in comms {
                assert!(st.aborted);
                assert_eq!(st.revoked, expect_revoked);
                assert!(!st.buffer_live && !st.stream_live && !st.ctx_retained);
            }
        }
    }

    struct MockWarmupHooks {
        supports_revoke: bool,
        on_push: Option<RankCallHook>,
        on_pop: Option<RankCallHook>,
        on_all_reduce: Option<RankHook>,
        on_send: Option<PeerHook>,
        on_recv: Option<PeerHook>,
        on_drain_sync: Option<RankHook>,
    }

    impl Default for MockWarmupHooks {
        fn default() -> Self {
            Self {
                supports_revoke: true,
                on_push: None,
                on_pop: None,
                on_all_reduce: None,
                on_send: None,
                on_recv: None,
                on_drain_sync: None,
            }
        }
    }

    struct MockCtxGuard {
        device: c_int,
    }

    struct MockWarmupOps<'a> {
        fabric: &'a mut MockFabric,
        devices: Vec<c_int>,
        comm_ids: Vec<u64>,
        hooks: MockWarmupHooks,
        push_counts: Vec<usize>,
        pop_counts: Vec<usize>,
        unwound: bool,
    }

    impl<'a> MockWarmupOps<'a> {
        fn new(
            fabric: &'a mut MockFabric,
            devices: Vec<c_int>,
            comm_ids: Vec<u64>,
            hooks: MockWarmupHooks,
        ) -> Self {
            let nranks = devices.len();
            Self {
                fabric,
                devices,
                comm_ids,
                hooks,
                push_counts: vec![0; nranks],
                pop_counts: vec![0; nranks],
                unwound: false,
            }
        }

        fn assert_group_launch_ready(&self, rank: usize) -> u64 {
            assert!(self.fabric.group_depth > 0);
            assert_eq!(
                self.fabric.active_ctx_stack.last().copied(),
                Some(self.devices[rank])
            );
            let id = self.comm_ids[rank];
            let st = &self.fabric.comms[&id];
            assert!(st.ctx_retained && st.stream_live && st.buffer_live);
            assert!(!st.aborted && !st.revoked);
            id
        }
    }

    impl WarmupOps for MockWarmupOps<'_> {
        type CtxGuard = MockCtxGuard;

        fn nranks(&self) -> usize {
            self.devices.len()
        }

        fn validate_comm(&self, rank: usize) -> Result<()> {
            let id = self
                .comm_ids
                .get(rank)
                .ok_or_else(|| Error::Config(format!("mock rank {rank} missing comm id")))?;
            let st = self
                .fabric
                .comms
                .get(id)
                .ok_or_else(|| Error::Kernel(format!("mock rank {rank} comm {id} missing")))?;
            if st.aborted {
                return Err(Error::Kernel(format!("mock comm {id} already aborted")));
            }
            Ok(())
        }

        fn retain_context(&mut self, rank: usize) -> Result<()> {
            self.fabric.comms.get_mut(&self.comm_ids[rank]).unwrap().ctx_retained = true;
            Ok(())
        }

        fn push_context(&mut self, rank: usize) -> Result<Self::CtxGuard> {
            assert!(self.fabric.comms[&self.comm_ids[rank]].ctx_retained);
            let call_idx = self.push_counts[rank];
            self.push_counts[rank] += 1;
            if let Some(ref mut hook) = self.hooks.on_push {
                hook(rank, call_idx)?;
            }
            let device = self.devices[rank];
            self.fabric.active_ctx_stack.push(device);
            Ok(MockCtxGuard { device })
        }

        fn pop_context(&mut self, rank: usize, guard: Self::CtxGuard) -> Result<()> {
            assert_eq!(self.fabric.active_ctx_stack.pop(), Some(guard.device));
            let call_idx = self.pop_counts[rank];
            self.pop_counts[rank] += 1;
            if let Some(ref mut hook) = self.hooks.on_pop {
                hook(rank, call_idx)?;
            }
            Ok(())
        }

        fn create_stream(&mut self, rank: usize) -> Result<()> {
            assert_eq!(
                self.fabric.active_ctx_stack.last().copied(),
                Some(self.devices[rank])
            );
            self.fabric.comms.get_mut(&self.comm_ids[rank]).unwrap().stream_live = true;
            Ok(())
        }

        fn alloc_buffer(&mut self, rank: usize, buf_bytes: usize) -> Result<()> {
            assert!(buf_bytes >= self.devices.len());
            let st = self.fabric.comms.get_mut(&self.comm_ids[rank]).unwrap();
            assert!(st.stream_live);
            st.buffer_live = true;
            Ok(())
        }

        fn validate_rank_ready(&self, rank: usize) -> Result<()> {
            let st = &self.fabric.comms[&self.comm_ids[rank]];
            if !st.ctx_retained || !st.stream_live || !st.buffer_live || st.aborted {
                return Err(Error::Kernel(format!("mock rank {rank} not ready")));
            }
            Ok(())
        }

        fn group_start(&mut self) -> Result<()> {
            self.fabric.group_depth += 1;
            self.fabric.group_start_calls += 1;
            Ok(())
        }

        fn group_end(&mut self) -> Result<()> {
            assert!(self.fabric.group_depth > 0);
            self.fabric.group_depth -= 1;
            self.fabric.group_end_calls += 1;
            let queued = std::mem::take(&mut self.fabric.open_group_comms);
            let is_p2p = self.fabric.open_group_is_p2p;
            self.fabric.open_group_is_p2p = false;
            if !queued.is_empty() {
                let mut unique_ids = Vec::new();
                for id in queued {
                    if !unique_ids.contains(&id) {
                        unique_ids.push(id);
                    }
                }
                if unique_ids.iter().all(|id| self.fabric.comms[id].revoked) {
                    self.fabric.revoked_group_unwinds += 1;
                } else if unique_ids.len() < self.fabric.comms[&unique_ids[0]].world_size {
                    self.fabric.launched_partial_groups += 1;
                } else {
                    self.fabric.launched_complete_groups += 1;
                    for id in unique_ids {
                        let st = self.fabric.comms.get_mut(&id).unwrap();
                        if is_p2p {
                            st.p2p_launched += 1;
                        } else {
                            st.all_reduce_launched += 1;
                        }
                    }
                }
            }
            Ok(())
        }

        fn enqueue_all_reduce(&mut self, rank: usize) -> Result<()> {
            let id = self.assert_group_launch_ready(rank);
            if let Some(ref mut hook) = self.hooks.on_all_reduce {
                hook(rank)?;
            }
            self.fabric.comms.get_mut(&id).unwrap().all_reduce_enqueued += 1;
            self.fabric.open_group_is_p2p = false;
            self.fabric.open_group_comms.push(id);
            Ok(())
        }

        fn enqueue_send(&mut self, rank: usize, peer: usize) -> Result<()> {
            let id = self.assert_group_launch_ready(rank);
            assert!(peer != rank && peer < self.devices.len());
            if let Some(ref mut hook) = self.hooks.on_send {
                hook(rank, peer)?;
            }
            self.fabric.comms.get_mut(&id).unwrap().send_enqueued += 1;
            self.fabric.open_group_is_p2p = true;
            self.fabric.open_group_comms.push(id);
            Ok(())
        }

        fn enqueue_recv(&mut self, rank: usize, peer: usize) -> Result<()> {
            let id = self.assert_group_launch_ready(rank);
            assert!(peer != rank && peer < self.devices.len());
            if let Some(ref mut hook) = self.hooks.on_recv {
                hook(rank, peer)?;
            }
            self.fabric.comms.get_mut(&id).unwrap().recv_enqueued += 1;
            self.fabric.open_group_is_p2p = true;
            self.fabric.open_group_comms.push(id);
            Ok(())
        }

        fn synchronize_stream(&mut self, rank: usize) -> Result<()> {
            assert_eq!(self.fabric.group_depth, 0);
            assert_eq!(
                self.fabric.active_ctx_stack.last().copied(),
                Some(self.devices[rank])
            );
            let id = self.comm_ids[rank];
            {
                let st = self.fabric.comms.get_mut(&id).unwrap();
                assert!(st.ctx_retained && st.stream_live && st.buffer_live && !st.aborted);
                st.stream_synced += 1;
            }
            if let Some(ref mut hook) = self.hooks.on_drain_sync {
                hook(rank)?;
            }
            Ok(())
        }

        fn revoke_group(&mut self) -> bool {
            if !self.hooks.supports_revoke {
                return false;
            }
            for &id in &self.comm_ids {
                if let Some(st) = self.fabric.comms.get_mut(&id) {
                    st.revoked = true;
                }
            }
            true
        }

        fn unwind_group(&mut self) {
            if self.unwound {
                return;
            }
            self.unwound = true;
            if self.hooks.supports_revoke {
                let _ = self.revoke_group();
            }
            for &id in &self.comm_ids {
                if let Some(st) = self.fabric.comms.get_mut(&id) {
                    st.aborted = true;
                }
            }
        }

        fn release_resources(&mut self) {
            for &id in &self.comm_ids {
                if let Some(st) = self.fabric.comms.get_mut(&id) {
                    st.buffer_live = false;
                    st.stream_live = false;
                    st.ctx_retained = false;
                }
            }
        }
    }

    #[test]
    fn s4_warmup_happy_path_validates_launches_drains_and_publishes() {
        let mut fabric = MockFabric::new(2);
        let comm_ids = fabric
            .init_and_publish_clique("gang-ok", &[0, 1], MockWarmupHooks::default())
            .expect("healthy 2-GPU clique warm-up must succeed");

        assert_eq!(fabric.published_cliques["gang-ok"].comm_ids, comm_ids);
        assert_eq!(fabric.limiter.live_count(0), 1);
        assert_eq!(fabric.limiter.live_count(1), 1);
        assert_eq!((fabric.group_start_calls, fabric.group_end_calls), (2, 2));
        assert_eq!(fabric.launched_complete_groups, 2);
        assert_eq!(fabric.launched_partial_groups, 0);
        assert_eq!(fabric.group_depth, 0);
        assert!(fabric.active_ctx_stack.is_empty());

        for (expected_rank, &id) in comm_ids.iter().enumerate() {
            let st = &fabric.comms[&id];
            assert_eq!((st.gang.as_str(), st.device, st.rank), ("gang-ok", expected_rank as c_int, expected_rank));
            assert!(!st.revoked && !st.aborted);
            assert_eq!((st.all_reduce_enqueued, st.send_enqueued, st.recv_enqueued), (1, 1, 1));
            assert_eq!((st.all_reduce_launched, st.p2p_launched, st.stream_synced), (1, 1, 1));
            assert!(!st.buffer_live && !st.stream_live && !st.ctx_retained);
        }
    }

    #[test]
    fn s4_failed_second_rank_pregroup_context_push_aborts_before_any_group_and_prevents_publication()
    {
        let mut fabric = MockFabric::new(2);
        let hooks = MockWarmupHooks {
            on_push: Some(Box::new(|rank, call_idx| {
                if rank == 1 && call_idx == 0 {
                    return Err(Error::DeviceFault("injected rank-1 pre-group push".into()));
                }
                Ok(())
            })),
            ..MockWarmupHooks::default()
        };

        let err = fabric
            .init_and_publish_clique("gang-pregroup-fail", &[0, 1], hooks)
            .expect_err("failed rank-1 pre-group context push must abort clique init");
        assert!(matches!(err, Error::DeviceFault(ref m) if m.contains("rank-1 pre-group")));
        assert_eq!((fabric.group_start_calls, fabric.group_end_calls), (0, 0));
        assert_eq!(fabric.launched_complete_groups, 0);
        assert_eq!(fabric.group_depth, 0);
        fabric.assert_failed_gang_unwound("gang-pregroup-fail", &[0, 1], true);
        assert!(fabric.gang_comms("gang-pregroup-fail").iter().all(|c| {
            c.all_reduce_enqueued == 0 && c.send_enqueued == 0 && c.recv_enqueued == 0 && c.stream_synced == 0
        }));
    }

    #[test]
    fn s4_failed_second_rank_ingroup_context_push_never_launches_partial_group_and_unwinds() {
        for (phase_name, fail_push_idx, expected_complete_groups) in [
            ("allreduce-phase", 1usize, 0usize),
            ("pairwise-phase", 2usize, 1usize),
        ] {
            for supports_revoke in [true, false] {
                let mut fabric = MockFabric::new(2);
                let hooks = MockWarmupHooks {
                    supports_revoke,
                    on_push: Some(Box::new(move |rank, call_idx| {
                        if rank == 1 && call_idx == fail_push_idx {
                            return Err(Error::DeviceFault(format!(
                                "injected rank-1 {phase_name} push failure"
                            )));
                        }
                        Ok(())
                    })),
                    ..MockWarmupHooks::default()
                };

                let err = fabric
                    .init_and_publish_clique(phase_name, &[0, 1], hooks)
                    .expect_err("failed rank-1 in-group push must return Err");
                assert!(matches!(err, Error::DeviceFault(ref m) if m.contains(phase_name)));
                assert_eq!(fabric.launched_complete_groups, expected_complete_groups);
                if supports_revoke {
                    assert_eq!(fabric.revoked_group_unwinds, 1);
                    assert_eq!(fabric.group_depth, 0);
                } else {
                    assert_eq!(fabric.revoked_group_unwinds, 0);
                    assert_eq!(fabric.group_end_calls, expected_complete_groups);
                }
                fabric.assert_failed_gang_unwound(phase_name, &[0, 1], supports_revoke);
                assert!(fabric.gang_comms(phase_name).iter().all(|c| c.stream_synced == 0));
            }
        }
    }

    #[test]
    fn s4_failed_ingroup_launch_or_context_pop_aborts_cleanly_and_prevents_publication() {
        // Subcase 1: `ncclAllReduce` fails on rank 1 after rank 0 already enqueued.
        let mut fabric = MockFabric::new(2);
        let err = fabric
            .init_and_publish_clique(
                "allreduce-err",
                &[0, 1],
                MockWarmupHooks {
                    on_all_reduce: Some(Box::new(|rank| {
                        if rank == 1 {
                            return Err(Error::Kernel("injected rank-1 ncclAllReduce".into()));
                        }
                        Ok(())
                    })),
                    ..MockWarmupHooks::default()
                },
            )
            .expect_err("rank-1 ncclAllReduce error must abort init");
        assert!(matches!(err, Error::Kernel(ref m) if m.contains("ncclAllReduce")));
        assert_eq!((fabric.revoked_group_unwinds, fabric.group_depth), (1, 0));
        fabric.assert_failed_gang_unwound("allreduce-err", &[0, 1], true);

        // Subcase 2: `cuCtxPopCurrent` fails on rank 0 inside Phase 1 (after rank 0 enqueued).
        let mut fabric = MockFabric::new(2);
        let err = fabric
            .init_and_publish_clique(
                "pop-err",
                &[0, 1],
                MockWarmupHooks {
                    on_pop: Some(Box::new(|rank, call_idx| {
                        if rank == 0 && call_idx == 1 {
                            return Err(Error::DeviceFault("injected rank-0 context pop".into()));
                        }
                        Ok(())
                    })),
                    ..MockWarmupHooks::default()
                },
            )
            .expect_err("in-group context pop error must abort init");
        assert!(matches!(err, Error::DeviceFault(ref m) if m.contains("context pop")));
        assert_eq!((fabric.revoked_group_unwinds, fabric.group_depth), (1, 0));
        fabric.assert_failed_gang_unwound("pop-err", &[0, 1], true);
        let rank1 = fabric.gang_comms("pop-err").into_iter().find(|c| c.rank == 1).unwrap();
        assert_eq!(rank1.all_reduce_enqueued, 0);

        // Subcase 3: `ncclRecv` fails on rank 1 inside Phase 2 pairwise exchange.
        let mut fabric = MockFabric::new(2);
        let err = fabric
            .init_and_publish_clique(
                "recv-err",
                &[0, 1],
                MockWarmupHooks {
                    on_recv: Some(Box::new(|rank, _peer| {
                        if rank == 1 {
                            return Err(Error::Kernel("injected rank-1 ncclRecv".into()));
                        }
                        Ok(())
                    })),
                    ..MockWarmupHooks::default()
                },
            )
            .expect_err("rank-1 ncclRecv error must abort init");
        assert!(matches!(err, Error::Kernel(ref m) if m.contains("ncclRecv")));
        assert_eq!(fabric.launched_complete_groups, 1);
        assert_eq!((fabric.revoked_group_unwinds, fabric.group_depth), (1, 0));
        fabric.assert_failed_gang_unwound("recv-err", &[0, 1], true);
    }

    #[test]
    fn s4_failed_drain_sync_propagates_error_unwinds_and_prevents_publication() {
        // Subcase 1: `cuStreamSynchronize` fails on rank 1 of a 3-GPU clique `[0, 1, 2]`.
        let mut fabric = MockFabric::new(2);
        let err = fabric
            .init_and_publish_clique(
                "gang-drain-fail",
                &[0, 1, 2],
                MockWarmupHooks {
                    on_drain_sync: Some(Box::new(|rank| {
                        if rank == 1 {
                            return Err(Error::DeviceFault("injected rank-1 stream drain".into()));
                        }
                        Ok(())
                    })),
                    ..MockWarmupHooks::default()
                },
            )
            .expect_err("failed drain sync must propagate Err and refuse publication");
        assert!(matches!(err, Error::DeviceFault(ref m) if m.contains("rank-1 stream drain")));
        assert_eq!((fabric.launched_complete_groups, fabric.group_depth), (2, 0));
        fabric.assert_failed_gang_unwound("gang-drain-fail", &[0, 1, 2], true);
        let comms = fabric.gang_comms("gang-drain-fail");
        assert_eq!(comms.iter().find(|c| c.rank == 0).unwrap().stream_synced, 1);
        assert_eq!(comms.iter().find(|c| c.rank == 1).unwrap().stream_synced, 1);
        assert_eq!(comms.iter().find(|c| c.rank == 2).unwrap().stream_synced, 0);

        // Subcase 2: context push fails during Phase 3 drain (`call_idx == 3`) on rank 1.
        let mut fabric = MockFabric::new(2);
        let err = fabric
            .init_and_publish_clique(
                "gang-drain-push-fail",
                &[0, 1],
                MockWarmupHooks {
                    on_push: Some(Box::new(|rank, call_idx| {
                        if rank == 1 && call_idx == 3 {
                            return Err(Error::DeviceFault("injected rank-1 drain push".into()));
                        }
                        Ok(())
                    })),
                    ..MockWarmupHooks::default()
                },
            )
            .expect_err("failed drain context push must propagate Err");
        assert!(matches!(err, Error::DeviceFault(ref m) if m.contains("drain push")));
        fabric.assert_failed_gang_unwound("gang-drain-push-fail", &[0, 1], true);
    }

    #[test]
    fn s4_disjoint_healthy_gang_survives_failed_push_and_failed_drain_unwinds() {
        let mut fabric = MockFabric::new(2);

        // 1. Initialize and publish healthy Gang A on GPUs [0, 1].
        let gang_a_ids = fabric
            .init_and_publish_clique("gang-a", &[0, 1], MockWarmupHooks::default())
            .expect("healthy Gang A must initialize and publish");

        // 2. Fail Gang B on disjoint GPUs [2, 3] with a second-rank in-group context push error.
        let err_b = fabric
            .init_and_publish_clique(
                "gang-b",
                &[2, 3],
                MockWarmupHooks {
                    on_push: Some(Box::new(|rank, call_idx| {
                        if rank == 1 && call_idx == 1 {
                            return Err(Error::DeviceFault("injected gang-b rank-1 push".into()));
                        }
                        Ok(())
                    })),
                    ..MockWarmupHooks::default()
                },
            )
            .expect_err("Gang B failed rank-1 push must return Err");
        assert!(matches!(err_b, Error::DeviceFault(ref m) if m.contains("gang-b")));
        assert_eq!(fabric.group_depth, 0);
        fabric.assert_failed_gang_unwound("gang-b", &[2, 3], true);

        // Gang A on [0, 1] must remain 100% live, published, unrevoked, and unaborted.
        assert!(fabric.published_cliques.contains_key("gang-a"));
        assert_eq!((fabric.limiter.live_count(0), fabric.limiter.live_count(1)), (1, 1));
        assert!(gang_a_ids.iter().all(|id| {
            let st = &fabric.comms[id];
            st.gang == "gang-a" && !st.revoked && !st.aborted
        }));

        // 3. Fail Gang C on disjoint GPUs [2, 3] with a second-rank drain synchronization error.
        let err_c = fabric
            .init_and_publish_clique(
                "gang-c",
                &[2, 3],
                MockWarmupHooks {
                    on_drain_sync: Some(Box::new(|rank| {
                        if rank == 1 {
                            return Err(Error::DeviceFault("injected gang-c rank-1 drain".into()));
                        }
                        Ok(())
                    })),
                    ..MockWarmupHooks::default()
                },
            )
            .expect_err("Gang C failed drain sync must return Err");
        assert!(matches!(err_c, Error::DeviceFault(ref m) if m.contains("gang-c")));
        assert_eq!(fabric.group_depth, 0);
        fabric.assert_failed_gang_unwound("gang-c", &[2, 3], true);
        assert!(fabric.published_cliques.contains_key("gang-a"));
        assert_eq!((fabric.limiter.live_count(0), fabric.limiter.live_count(1)), (1, 1));
        assert!(gang_a_ids.iter().all(|id| !fabric.comms[id].revoked && !fabric.comms[id].aborted));

        // 4. Healthy Gang D on [2, 3] initializes cleanly, proving slots & group depth recovered.
        let gang_d_ids = fabric
            .init_and_publish_clique("gang-d", &[2, 3], MockWarmupHooks::default())
            .expect("healthy Gang D on [2, 3] must succeed after earlier unwinds");
        assert!(fabric.published_cliques.contains_key("gang-a"));
        assert!(fabric.published_cliques.contains_key("gang-d"));
        for dev in 0..4 {
            assert_eq!(fabric.limiter.live_count(dev), 1);
        }
        assert!(gang_a_ids.iter().chain(gang_d_ids.iter()).all(|id| {
            !fabric.comms[id].revoked && !fabric.comms[id].aborted
        }));
    }

    #[test]
    fn process_rank_comm_metadata_init_validation_and_abort_isolation() {
        let uid = NcclUniqueId::default();
        assert!(matches!(NcclProcessRankComm::init_rank(1, 1, 0, uid), Err(Error::Config(_))));
        assert!(matches!(NcclProcessRankComm::init_rank(1, 2, 2, uid), Err(Error::Config(_))));
        assert!(matches!(NcclProcessRankComm::init_rank_with_physical_ranks(1, 2, 0, -1, vec![0, 1], uid), Err(Error::Config(_))));
        assert!(matches!(NcclProcessRankComm::init_rank_with_physical_ranks(1, 2, 0, 0, vec![0], uid), Err(Error::Config(_))));
        assert!(matches!(NcclProcessRankComm::init_rank_with_physical_ranks(1, 2, 0, 0, vec![3, 3], uid), Err(Error::Config(_))));

        let comm_a = NcclProcessRankComm::new_mock_for_test(41, 4, 1, 0, vec![2, 3, 5, 7]).unwrap();
        let comm_b = NcclProcessRankComm::new_mock_for_test(42, 2, 0, 0, vec![0, 1]).unwrap();
        assert_eq!((comm_a.comm_generation(), comm_a.rank(), comm_a.world_size(), comm_a.device()), (41, 1, 4, 0));
        assert_eq!(comm_a.ordered_physical_ranks(), &[2, 3, 5, 7]);
        assert!(comm_a.is_live() && !comm_a.is_aborted() && !comm_a.is_revoked() && !comm_a.is_warmed());
        assert_eq!(comm_a.mem_stats_bytes().unwrap(), 64 << 20);
        assert_eq!(comm_a.accounted_vram_bytes(), 64 << 20);
        let borrowed = comm_a.as_rank_comm().unwrap();
        assert_eq!((borrowed.rank(), borrowed.world_size(), borrowed.device()), (1, 4, 0));
        assert!(borrowed.send_raw(0, 0, NcclDataType::Uint8, 99, std::ptr::null_mut()).is_ok());
        assert!(borrowed.all_reduce_raw(0, 0, 0, NcclDataType::Float32, NcclRedOp::Sum, std::ptr::null_mut()).is_ok());
        assert!(matches!(borrowed.send_raw(0x1000, 4, NcclDataType::Float32, 4, std::ptr::null_mut()), Err(Error::Config(_))));
        assert!(matches!(borrowed.send_raw(0, 4, NcclDataType::Float32, 2, std::ptr::null_mut()), Err(Error::Kernel(_))));
        assert!(matches!(borrowed.all_reduce_raw(0, 0x1000, 4, NcclDataType::Float32, NcclRedOp::Avg, std::ptr::null_mut()), Err(Error::Kernel(_))));
        assert!(matches!(borrowed.warm_connect_on_raw_stream(0x1000, 3, std::ptr::null_mut()), Err(Error::Config(_))));
        assert!(matches!(comm_a.warm_connect(None), Err(Error::CudaUnavailable(_))));

        // Revoking/aborting comm_a must cancel all ops on comm_a without disturbing disjoint comm_b.
        comm_a.revoke();
        assert!(comm_a.is_revoked() && !comm_a.is_aborted() && !comm_a.is_live());
        assert!(matches!(comm_a.as_rank_comm(), Err(Error::Cancelled)));
        assert!(matches!(comm_a.mem_stats_bytes(), Err(Error::Cancelled)));
        assert!(matches!(comm_a.debit_external_vram(), Err(Error::Cancelled)));
        assert!(matches!(comm_a.warm_connect(None), Err(Error::Cancelled)));
        assert!(matches!(comm_a.group(|_| Ok(())), Err(Error::Cancelled)));
        assert!(matches!(borrowed.send_raw(0, 0, NcclDataType::Uint8, 0, std::ptr::null_mut()), Err(Error::Cancelled)));
        assert!(matches!(borrowed.all_reduce_raw(0, 0, 0, NcclDataType::Float32, NcclRedOp::Max, std::ptr::null_mut()), Err(Error::Cancelled)));
        comm_a.abort();
        comm_a.abort();
        assert!(comm_a.is_aborted() && comm_a.is_revoked());
        assert!(comm_b.is_live() && !comm_b.is_aborted() && comm_b.mem_stats_bytes().unwrap() == (24 << 20));
    }

    #[test]
    fn process_rank_comm_collective_bounds_and_vram_accounting_validation() {
        assert_eq!(validate_all_to_all_equal(0, 0, 0, NcclDataType::Float32, 4).unwrap(), 0);
        assert_eq!(validate_all_to_all_equal(0x1000, 0x2000, 8, NcclDataType::Bfloat16, 4).unwrap(), 16);
        assert!(matches!(validate_all_to_all_equal(0, 0x2000, 8, NcclDataType::Float32, 2), Err(Error::Kernel(_))));
        assert!(matches!(validate_all_to_all_equal(u64::MAX - 4, 0x2000, 4, NcclDataType::Float32, 2), Err(Error::Config(_))));

        assert!(matches!(validate_all_to_all_ragged(0, 2, 0x1000, &[1], &[0, 1], 0x2000, &[1, 1], &[0, 1], NcclDataType::Uint8), Err(Error::Config(_))));
        assert!(matches!(validate_all_to_all_ragged(1, 2, 0x1000, &[2, 3], &[0, 2], 0x2000, &[2, 4], &[0, 2], NcclDataType::Uint8), Err(Error::Config(_))));
        assert!(!validate_all_to_all_ragged(0, 2, 0x1000, &[4, 0], &[0, 4], 0x1000, &[4, 0], &[0, 4], NcclDataType::Float16).unwrap());
        assert!(validate_all_to_all_ragged(0, 2, 0x1000, &[2, 3], &[0, 2], 0x2000, &[2, 5], &[0, 2], NcclDataType::Float32).unwrap());

        assert!(!validate_send_recv(0, 2, 0, 0, 99, 0, 0, 99).unwrap());
        assert!(validate_send_recv(0, 2, 0x1000, 8, 1, 0, 0, 0).unwrap());
        assert!(matches!(validate_send_recv(0, 2, 0x1000, 8, 2, 0x2000, 8, 1), Err(Error::Config(_))));
        assert!(matches!(validate_send_recv(0, 2, 0x1000, 8, 0, 0, 0, 1), Err(Error::Config(_))));
        assert!(!validate_send_recv(1, 2, 0x1000, 4, 1, 0x1000, 4, 1).unwrap());

        assert_eq!(validate_all_gather_ragged(0, 3, 0, &[0, 4, 6], 0x4000, NcclDataType::Float32).unwrap(), (vec![0, 0, 4], 10));
        assert!(matches!(validate_all_gather_ragged(1, 3, 0, &[0, 4, 6], 0x4000, NcclDataType::Float32), Err(Error::Kernel(_))));
        assert!(matches!(validate_all_gather_ragged(0, 2, 0x1000, &[usize::MAX, 1], 0x4000, NcclDataType::Uint8), Err(Error::Config(_))));
        assert!(!validate_broadcast(0, 2, 0, 0, 0, 9).unwrap());
        assert!(validate_broadcast(0, 2, 0, 0x2000, 4, 1).unwrap());
        assert!(matches!(validate_broadcast(1, 2, 0, 0x2000, 4, 1), Err(Error::Kernel(_))));
        assert!(matches!(validate_broadcast(0, 2, 0x1000, 0x2000, 4, 2), Err(Error::Config(_))));

        assert!(validate_warm_connect_buffer(0x1000, 4, 4).is_ok());
        assert!(matches!(validate_warm_connect_buffer(0, 256, 2), Err(Error::Kernel(_))));
        assert!(matches!(validate_warm_connect_buffer(0x1000, 1, 2), Err(Error::Config(_))));
        assert_eq!(resolve_nccl_comm_vram_bytes(Some(16 << 20), Some(100), Some(90), 2), 16 << 20);
        assert_eq!(resolve_nccl_comm_vram_bytes(None, Some(200 << 20), Some(120 << 20), 2), 80 << 20);
        assert_eq!(resolve_nccl_comm_vram_bytes(None, None, None, 4), 64 << 20);
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires >=2 CUDA GPUs and libnccl.so.2"]
    fn process_rank_comm_multi_rank_collective_parity() {
        let lib = NcclLib::load().expect("libnccl.so.2 required for GPU parity test");
        let uid = lib.get_unique_id().expect("rank-0 ncclGetUniqueId");
        let results: Vec<Result<()>> = std::thread::scope(|scope| {
            (0..2usize).map(|rank| scope.spawn(move || -> Result<()> {
                let rt = crate::cuda_ffi::CudaBlockGraphRuntime::new_on_device(rank as c_int, 0)?;
                let stream = rt.compute_stream_handle();
                let comm = NcclProcessRankComm::init_rank_with_physical_ranks(1, 2, rank, rank as c_int, vec![0, 1], uid)?;
                assert!(comm.warm_connect(Some(stream))? > 0 && comm.mem_stats_bytes()? > 0);
                let (src, dst) = (rt.alloc_buf(64)?, rt.alloc_buf(64)?);
                let vals: [f32; 4] = if rank == 0 { [1.0, 2.0, 3.0, 4.0] } else { [5.0, 6.0, 7.0, 8.0] };
                src.upload_sync(&vals.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(), stream)?;
                let read_f32 = |n: usize| -> Result<Vec<f32>> {
                    rt.sync_compute()?;
                    let mut out = vec![0u8; n * 4];
                    dst.download_sync(&mut out, stream)?;
                    Ok(out.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect())
                };
                for (op, expect) in [(NcclRedOp::Sum, [6.0, 8.0, 10.0, 12.0]), (NcclRedOp::Max, [5.0, 6.0, 7.0, 8.0]), (NcclRedOp::Min, [1.0, 2.0, 3.0, 4.0]), (NcclRedOp::Avg, [3.0, 4.0, 5.0, 6.0])] {
                    comm.all_reduce(src.ptr(), dst.ptr(), 4, NcclDataType::Float32, op, stream)?;
                    assert_eq!(read_f32(4)?, expect);
                }
                comm.broadcast(src.ptr(), dst.ptr(), 4, NcclDataType::Float32, 1, stream)?;
                assert_eq!(read_f32(4)?, [5.0, 6.0, 7.0, 8.0]);
                comm.all_gather(src.ptr(), dst.ptr(), 4, NcclDataType::Float32, stream)?;
                assert_eq!(read_f32(8)?, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
                comm.all_gather_ragged(src.ptr(), &[2, 4], dst.ptr(), NcclDataType::Float32, stream)?;
                assert_eq!(read_f32(6)?, [1.0, 2.0, 5.0, 6.0, 7.0, 8.0]);
                comm.all_to_all(src.ptr(), dst.ptr(), 2, NcclDataType::Float32, stream)?;
                assert_eq!(read_f32(4)?, if rank == 0 { [1.0, 2.0, 5.0, 6.0] } else { [3.0, 4.0, 7.0, 8.0] });
                let (sc, sd, rc, rd, expect_r) = if rank == 0 { ([1, 2], [0, 1], [1, 3], [0, 1], vec![1.0, 5.0, 6.0, 7.0]) } else { ([3, 1], [0, 3], [2, 1], [0, 2], vec![2.0, 3.0, 8.0]) };
                comm.all_to_all_ragged(src.ptr(), &sc, &sd, dst.ptr(), &rc, &rd, NcclDataType::Float32, stream)?;
                assert_eq!(read_f32(expect_r.len())?, expect_r);
                comm.send_recv(src.ptr(), 4, 1 - rank, dst.ptr(), 4, 1 - rank, NcclDataType::Float32, stream)?;
                assert_eq!(read_f32(4)?, if rank == 0 { [5.0, 6.0, 7.0, 8.0] } else { [1.0, 2.0, 3.0, 4.0] });
                comm.abort();
                assert!(matches!(comm.all_reduce(src.ptr(), dst.ptr(), 4, NcclDataType::Float32, NcclRedOp::Sum, stream), Err(Error::Cancelled)));
                Ok(())
            })).collect::<Vec<_>>().into_iter().map(|h| h.join().expect("rank thread panicked")).collect()
        });
        for r in results { r.expect("rank collective parity failed"); }
    }
}
