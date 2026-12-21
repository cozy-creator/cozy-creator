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

fn next_nccl_comm_tag() -> u64 {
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
type FnNcclCommDestroy = unsafe extern "C" fn(NcclComm) -> NcclResult;
type FnNcclCommAbort = unsafe extern "C" fn(NcclComm) -> NcclResult;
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
    nccl_comm_destroy: FnNcclCommDestroy,
    nccl_comm_abort: Option<FnNcclCommAbort>,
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
            nccl_comm_destroy: sym!(b"ncclCommDestroy\0", FnNcclCommDestroy),
            nccl_comm_abort: opt_sym!(b"ncclCommAbort\0", FnNcclCommAbort),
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
            let msg = format!(
                "{op} failed with ncclResult {code}: {}",
                self.error_string(code)
            );
            if code == 1 {
                Err(Error::DeviceFault(msg))
            } else {
                Err(Error::Kernel(msg))
            }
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
    live_slot_guard: Mutex<Option<LiveCommSlotGuard>>,
    primary_ctx_lease: Mutex<Option<crate::cuda_ffi::PrimaryCtxLease>>,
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
        let live_slot_guard = global_live_comm_limiter().try_acquire(&[device], None)?;
        let lib = NcclLib::load()?;
        let version = lib.version()?;
        let init_fn = lib.nccl_comm_init_rank.ok_or_else(|| Error::Unsupported(format!("{} lacks ncclCommInitRank", lib.loaded_from())))?;
        let nranks = c_int::try_from(world_size).map_err(|_| Error::Config("world_size overflows c_int".into()))?;
        let my_rank = c_int::try_from(rank).map_err(|_| Error::Config("rank overflows c_int".into()))?;
        let primary_ctx_lease = crate::cuda_ffi::PrimaryCtxLease::retain_checked(device, "ncclCommInitRank")?;
        let (comm, mgr, free_before, from_stats, free_after) = primary_ctx_lease.with_pushed(|| {
            let mgr = varena::GpuMemoryManager::open(device).ok();
            let free_before = mgr.as_ref().and_then(|m| m.raw_mem_info().ok()).map(|(f, _)| f as u64);
            let mut comm: NcclComm = std::ptr::null_mut();
            // SAFETY: `comm` is a valid out-pointer; `nranks`, `unique_id`, and `my_rank` match `nccl.h`;
            // `device`'s primary CUDA context is retained by `primary_ctx_lease`, pushed, and verified healthy.
            lib.check("ncclCommInitRank", unsafe { init_fn(&mut comm, nranks, unique_id, my_rank) })?;
            if comm.is_null() { return Err(Error::Kernel(format!("ncclCommInitRank(rank={rank}, world_size={world_size}) returned null"))); }
            // SAFETY: `comm` was just initialized by `ncclCommInitRank` and is live.
            let from_stats = unsafe { lib.comm_mem_stat(comm, NcclCommMemStat::GpuMemTotal) }.ok().flatten();
            let free_after = mgr.as_ref().and_then(|m| m.raw_mem_info().ok()).map(|(f, _)| f as u64);
            Ok((comm, mgr, free_before, from_stats, free_after))
        })?;
        let estimated_vram_bytes = estimated_nccl_comm_vram_bytes(world_size);
        let initial_bytes = resolve_nccl_comm_vram_bytes(from_stats, free_before, free_after, world_size);
        let vram_tag = next_nccl_comm_tag();
        let debited_dev = if let Some(ref m) = mgr && initial_bytes > 0 {
            m.debit_external_vram(varena::ExternalVramKind::NcclComm, vram_tag, initial_bytes);
            device
        } else { -1 };

        Ok(Self {
            lib: Some(lib), rank, world_size, device, version, comm_generation, ordered_physical_ranks,
            comm: RwLock::new(comm), revoked: AtomicBool::new(false), aborted: AtomicBool::new(false),
            warmed: AtomicBool::new(false), vram_tag, vram_debited_device: AtomicI32::new(debited_dev),
            comm_mem_bytes: AtomicU64::new(initial_bytes), estimated_vram_bytes,
            live_slot_guard: Mutex::new(Some(live_slot_guard)),
            primary_ctx_lease: Mutex::new(Some(primary_ctx_lease)),
        })
    }

    #[cfg(test)]
    fn new_mock_with_limiter_for_test(
        comm_generation: u64,
        world_size: usize,
        rank: usize,
        device: c_int,
        ordered_physical_ranks: Vec<u32>,
        limiter: Option<&Arc<LiveCommLimiter>>,
    ) -> Result<Self> {
        validate_init_rank_args(world_size, rank, device, &ordered_physical_ranks)?;
        let live_slot_guard = match limiter {
            Some(lim) => Some(lim.try_acquire(&[device], None)?),
            None => None,
        };
        let est = estimated_nccl_comm_vram_bytes(world_size);
        Ok(Self {
            lib: None, rank, world_size, device, version: 0, comm_generation, ordered_physical_ranks,
            comm: RwLock::new(std::ptr::null_mut()), revoked: AtomicBool::new(false), aborted: AtomicBool::new(false),
            warmed: AtomicBool::new(false), vram_tag: next_nccl_comm_tag(), vram_debited_device: AtomicI32::new(-1),
            comm_mem_bytes: AtomicU64::new(est), estimated_vram_bytes: est,
            live_slot_guard: Mutex::new(live_slot_guard),
            primary_ctx_lease: Mutex::new(None),
        })
    }

    #[cfg(test)]
    fn new_mock_for_test(comm_generation: u64, world_size: usize, rank: usize, device: c_int, ordered_physical_ranks: Vec<u32>) -> Result<Self> {
        Self::new_mock_with_limiter_for_test(comm_generation, world_size, rank, device, ordered_physical_ranks, None)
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

    /// Borrow a `!Sync` [`NcclRankComm`] backed by this [`NcclProcessRankComm`].
    pub fn as_rank_comm(&self) -> Result<NcclRankComm<'_>> {
        self.ensure_live()?;
        Ok(NcclRankComm::new(RankCommBacking {
            lib: self.lib, comm: &self.comm, aborted: &self.aborted, revoked: &self.revoked,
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
    /// then aborting under write lock, crediting `varena` external VRAM back, and releasing the
    /// per-GPU live communicator slot cleanly.
    pub fn abort(&self) {
        self.revoke();
        if self.aborted.swap(true, Ordering::AcqRel) { return; }
        let raw = std::mem::replace(&mut *self.comm.write().unwrap_or_else(|e| e.into_inner()), std::ptr::null_mut());
        // SAFETY: `raw` was nulled exclusively under write lock above.
        if let Some(lib) = self.lib { unsafe { lib.destroy_raw_comm(raw, true) }; }
        self.credit_varena_vram();
        self.live_slot_guard.lock().unwrap_or_else(|e| e.into_inner()).take();
        self.primary_ctx_lease.lock().unwrap_or_else(|e| e.into_inner()).take();
    }
}

impl Drop for NcclProcessRankComm {
    fn drop(&mut self) {
        let raw = std::mem::replace(&mut *self.comm.write().unwrap_or_else(|e| e.into_inner()), std::ptr::null_mut());
        // SAFETY: Exclusive access during Drop; `raw` nulled above.
        if let Some(lib) = self.lib { unsafe { lib.destroy_raw_comm(raw, !self.is_live()) }; }
        self.credit_varena_vram();
        self.live_slot_guard.get_mut().unwrap_or_else(|e| e.into_inner()).take();
        self.primary_ctx_lease.get_mut().unwrap_or_else(|e| e.into_inner()).take();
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

#[derive(Clone, Copy)]
struct RankCommBacking<'a> {
    lib: Option<&'static NcclLib>,
    comm: &'a RwLock<NcclComm>,
    aborted: &'a AtomicBool,
    revoked: &'a AtomicBool,
    rank: usize,
    world_size: usize,
    device: c_int,
}

impl<'a> RankCommBacking<'a> {
    #[inline] fn is_cancelled(&self) -> bool { self.aborted.load(Ordering::Acquire) || self.revoked.load(Ordering::Acquire) }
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

/// Safe borrowed handle to one rank's NCCL communicator inside an [`NcclProcessRankComm`].
///
/// Designed to be passed into a dedicated OS thread per GPU (e.g. inside `std::thread::scope`).
/// Deliberately neither `Sync`, `Clone`, nor `Copy` so two threads can never race concurrent
/// collectives on the same rank's communicator. Every NCCL call takes the per-rank `RwLock` read
/// guard (or reuses the enclosing [`Self::group`] guard) and fails with [`Error::Cancelled`] once
/// the communicator is revoked or aborted.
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
    fn var047_process_rank_comm_enforces_live_comm_limiter_and_releases_on_abort_or_drop() {
        let limiter = LiveCommLimiter::new(2);
        let c1 = NcclProcessRankComm::new_mock_with_limiter_for_test(1, 2, 0, 0, vec![0, 1], Some(&limiter)).unwrap();
        let c2 = NcclProcessRankComm::new_mock_with_limiter_for_test(2, 2, 0, 0, vec![0, 1], Some(&limiter)).unwrap();
        assert_eq!(limiter.live_count(0), 2);
        let err = NcclProcessRankComm::new_mock_with_limiter_for_test(3, 2, 0, 0, vec![0, 1], Some(&limiter))
            .err()
            .expect("3rd live communicator on same GPU must fail");
        assert!(matches!(err, Error::Config(ref msg) if msg.contains("max 2 per GPU")));

        // `abort()` releases the live slot immediately even while `c1` is still owned.
        c1.abort();
        assert_eq!(limiter.live_count(0), 1);
        let c3 = NcclProcessRankComm::new_mock_with_limiter_for_test(4, 2, 0, 0, vec![0, 1], Some(&limiter)).unwrap();
        assert_eq!(limiter.live_count(0), 2);
        drop(c2);
        assert_eq!(limiter.live_count(0), 1);
        drop(c3);
        drop(c1);
        assert_eq!(limiter.live_count(0), 0);

        // Verify `init_rank_with_physical_ranks` enforces `global_live_comm_limiter()` before FFI.
        let synthetic_dev: c_int = 947_047;
        let _g1 = global_live_comm_limiter().try_acquire(&[synthetic_dev], None).unwrap();
        let _g2 = global_live_comm_limiter().try_acquire(&[synthetic_dev], None).unwrap();
        let cap_err = NcclProcessRankComm::init_rank_with_physical_ranks(
            99,
            2,
            0,
            synthetic_dev,
            vec![0, 1],
            NcclUniqueId::default(),
        )
        .err()
        .expect("init_rank_with_physical_ranks must reject once per-GPU live comm cap is full");
        assert!(matches!(cap_err, Error::Config(ref msg) if msg.contains("max 2 per GPU")));
        drop(_g1);
        drop(_g2);
        assert_eq!(global_live_comm_limiter().live_count(synthetic_dev), 0);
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
