//! Localized FFI boundary for NVIDIA NCCL 2.x (`libnccl.so.2`), dynamically loaded via
//! `libloading` with zero compile-time NCCL SDK dependency and zero Python/PyTorch involvement.
//!
//! Together with `cuda_ffi`, this is the only module in `strassen` permitted to contain `unsafe`
//! code; all callers (`ulysses`, `bench_ulysses`, etc.) remain `#![deny(unsafe_code)]`.

#![allow(unsafe_code)]

use std::cell::Cell;
use std::ffi::{CStr, c_char, c_int, c_void};
#[cfg(not(target_os = "windows"))]
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock, RwLock, RwLockReadGuard};
use std::time::{Duration, Instant};

use libloading::Library;

use crate::cuda_ffi::{CuDevicePtr, CuStream, StreamHandle};
use crate::{Error, Result};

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

type FnNcclGetVersion = unsafe extern "C" fn(*mut c_int) -> NcclResult;
type FnNcclGetErrorString = unsafe extern "C" fn(NcclResult) -> *const c_char;
type FnNcclCommInitAll = unsafe extern "C" fn(*mut NcclComm, c_int, *const c_int) -> NcclResult;
type FnNcclCommDestroy = unsafe extern "C" fn(NcclComm) -> NcclResult;
type FnNcclCommAbort = unsafe extern "C" fn(NcclComm) -> NcclResult;
type FnNcclCommGetAsyncError = unsafe extern "C" fn(NcclComm, *mut NcclResult) -> NcclResult;
type FnNcclCommRevoke = unsafe extern "C" fn(NcclComm, c_int) -> NcclResult;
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
    nccl_comm_init_all: FnNcclCommInitAll,
    nccl_comm_destroy: FnNcclCommDestroy,
    nccl_comm_abort: Option<FnNcclCommAbort>,
    nccl_comm_get_async_error: Option<FnNcclCommGetAsyncError>,
    nccl_comm_revoke: Option<FnNcclCommRevoke>,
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
    /// Dynamically load `libnccl.so.2`, checking explicit env overrides, standard loader paths,
    /// and common CUDA / system / conda / wheel library directories when `LD_LIBRARY_PATH` is unset.
    ///
    /// On Windows, returns [`Error::Unsupported`] because NVIDIA NCCL is Linux-only.
    pub fn load() -> Result<Self> {
        #[cfg(target_os = "windows")]
        {
            Err(Error::Unsupported(
                "NCCL multi-GPU Ulysses is Linux-only".to_owned(),
            ))
        }
        #[cfg(not(target_os = "windows"))]
        {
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
                    Err(err) => {
                        if errors.len() < 4 {
                            errors.push(format!("{candidate}: {err}"));
                        }
                    }
                }
            }

            let (lib, loaded_from) = loaded.ok_or_else(|| {
                Error::CudaUnavailable(format!(
                    "failed to dynamically load libnccl.so.2 (set STRASSEN_NCCL_PATH or LD_LIBRARY_PATH): {}",
                    errors.join("; ")
                ))
            })?;

            macro_rules! sym {
                ($name:literal, $ty:ty) => {{
                    // SAFETY: Symbol names and C-ABI signatures match NVIDIA `nccl.h` 2.x.
                    let s = unsafe { lib.get::<$ty>($name) }.map_err(|e| {
                        Error::CudaUnavailable(format!(
                            "missing NCCL symbol {} in {loaded_from}: {e}",
                            String::from_utf8_lossy($name)
                        ))
                    })?;
                    *s
                }};
            }

            macro_rules! opt_sym {
                ($name:literal, $ty:ty) => {{
                    // SAFETY: Optional symbol names and C-ABI signatures match NVIDIA `nccl.h` 2.x
                    // (including `ncclCommRevoke` added in NCCL 2.28 / 2.32.3).
                    unsafe { lib.get::<$ty>($name) }.ok().map(|s| *s)
                }};
            }

            Ok(Self {
                nccl_get_version: sym!(b"ncclGetVersion\0", FnNcclGetVersion),
                nccl_get_error_string: sym!(b"ncclGetErrorString\0", FnNcclGetErrorString),
                nccl_comm_init_all: sym!(b"ncclCommInitAll\0", FnNcclCommInitAll),
                nccl_comm_destroy: sym!(b"ncclCommDestroy\0", FnNcclCommDestroy),
                nccl_comm_abort: opt_sym!(b"ncclCommAbort\0", FnNcclCommAbort),
                nccl_comm_get_async_error: opt_sym!(
                    b"ncclCommGetAsyncError\0",
                    FnNcclCommGetAsyncError
                ),
                nccl_comm_revoke: opt_sym!(b"ncclCommRevoke\0", FnNcclCommRevoke),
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
                        loaded_from,
                        unavailable_reason,
                    }
                }
                Err(err) => NcclProbe {
                    available: false,
                    version: None,
                    has_comm_revoke: false,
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
    lib: NcclLib,
    devices: Vec<c_int>,
    comms: Vec<RwLock<NcclComm>>,
    revoked: AtomicBool,
    revoke_completed: AtomicBool,
    aborted: Vec<AtomicBool>,
    needs_abort: Vec<AtomicBool>,
    revoke_lock: Mutex<()>,
    version: i32,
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

    /// Initialize a multi-GPU NCCL communicator world over the explicit CUDA device ordinals.
    pub fn new(devices: &[c_int]) -> Result<Self> {
        validate_device_list(devices)?;
        let lib = NcclLib::load()?;
        let version = lib.version()?;
        let ndev = c_int::try_from(devices.len())
            .map_err(|_| Error::Config("device list length overflows c_int".to_owned()))?;
        let mut comms = vec![std::ptr::null_mut(); devices.len()];
        // SAFETY: `comms` and `devices` both have length `ndev` and valid alignment.
        let rc = unsafe { (lib.nccl_comm_init_all)(comms.as_mut_ptr(), ndev, devices.as_ptr()) };
        if rc != NCCL_SUCCESS {
            for comm in &mut comms {
                if !comm.is_null() {
                    // SAFETY: Clean up any partially initialized communicators on error.
                    let _ = unsafe { (lib.nccl_comm_destroy)(*comm) };
                    *comm = std::ptr::null_mut();
                }
            }
            return Err(Error::Kernel(format!(
                "ncclCommInitAll(ndev={ndev}, devices={devices:?}) failed with ncclResult {rc}: {}",
                lib.error_string(rc)
            )));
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
        })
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
        Ok(NcclRankComm {
            world: self,
            rank,
            device: self.devices[rank],
            active_group_comm: Cell::new(None),
            group_depth: Cell::new(0),
        })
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
    }
}

/// Safe borrowed handle to one rank's NCCL communicator inside an [`NcclWorld`].
///
/// Designed to be passed into a dedicated OS thread per GPU (e.g. inside `std::thread::scope`).
/// Deliberately neither `Sync`, `Clone`, nor `Copy` so two threads can never race concurrent
/// collectives on the same rank's communicator. Every NCCL call takes the per-rank `RwLock` read
/// guard (or reuses the enclosing [`Self::group`] guard) and fails with [`Error::Cancelled`] once
/// the world is revoked or the rank is aborted.
pub struct NcclRankComm<'a> {
    world: &'a NcclWorld,
    rank: usize,
    device: c_int,
    active_group_comm: Cell<Option<NcclComm>>,
    group_depth: Cell<usize>,
}

// SAFETY: Each `NcclRankComm` references one rank inside `NcclWorld` and is used by its dedicated
// GPU thread after binding `self.device`'s primary CUDA context. Because `NcclRankComm` is `!Sync`,
// it can only be moved across threads while no `&self` method (`group`) is active.
unsafe impl Send for NcclRankComm<'_> {}

impl<'a> NcclRankComm<'a> {
    /// Rank ordinal (`0..world_size`).
    #[inline]
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Total world size.
    #[inline]
    pub fn world_size(&self) -> usize {
        self.world.world_size()
    }

    /// CUDA device ordinal bound to this rank.
    #[inline]
    pub fn device(&self) -> c_int {
        self.device
    }

    /// Invoke `f` with this rank's live `ncclComm_t` while holding the per-rank `RwLock` read
    /// guard (either acquired here for standalone calls or already held by the enclosing
    /// [`Self::group`] frame).
    #[inline]
    fn with_live_comm<F>(&self, f: F) -> Result<NcclResult>
    where
        F: FnOnce(NcclComm) -> NcclResult,
    {
        if self.group_depth.get() > 0 {
            self.world.ensure_rank_live(self.rank)?;
            let comm = self.active_group_comm.get().ok_or(Error::Cancelled)?;
            if comm.is_null() {
                return Err(Error::Cancelled);
            }
            Ok(f(comm))
        } else {
            let guard = self.world.read_live_comm(self.rank)?;
            Ok(f(*guard))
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
        let outer_guard = if self.group_depth.get() == 0 {
            let guard = self.world.read_live_comm(self.rank)?;
            self.active_group_comm.set(Some(*guard));
            Some(guard)
        } else {
            self.world.ensure_rank_live(self.rank)?;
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

        self.world.lib.group_start()?;
        let mut guard = GroupEndGuard {
            lib: &self.world.lib,
            active: true,
        };
        let body_res = body(self);
        guard.active = false;
        let end_res = self.world.lib.group_end();
        match (body_res, end_res) {
            (Ok(()), Ok(())) => Ok(()),
            (Err(err), _) => Err(err),
            (Ok(()), Err(err)) => Err(err),
        }
    }

    /// Point-to-point send (`ncclSend`) of `count` elements of `dtype` to `peer` on `stream`.
    /// No-op if `count == 0` on a live communicator.
    pub fn send(
        &self,
        send_ptr: CuDevicePtr,
        count: usize,
        dtype: NcclDataType,
        peer: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        self.world.ensure_rank_live(self.rank)?;
        if count == 0 {
            return Ok(());
        }
        if peer >= self.world_size() {
            return Err(Error::Config(format!(
                "ncclSend peer {peer} out of bounds for world_size {}",
                self.world_size()
            )));
        }
        if send_ptr == 0 {
            return Err(Error::Kernel("null device pointer in ncclSend".to_owned()));
        }
        let rc = self.with_live_comm(|comm| {
            // SAFETY: Non-null device buffer, valid peer, live communicator guarded by the
            // per-rank `RwLock` read lock, and valid stream on this rank.
            unsafe {
                (self.world.lib.nccl_send)(
                    send_ptr as *const c_void,
                    count,
                    dtype as c_int,
                    peer as c_int,
                    comm,
                    stream.raw(),
                )
            }
        })?;
        self.world.lib.check("ncclSend", rc)
    }

    /// Point-to-point receive (`ncclRecv`) of `count` elements of `dtype` from `peer` on `stream`.
    /// No-op if `count == 0` on a live communicator.
    pub fn recv(
        &self,
        recv_ptr: CuDevicePtr,
        count: usize,
        dtype: NcclDataType,
        peer: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        self.world.ensure_rank_live(self.rank)?;
        if count == 0 {
            return Ok(());
        }
        if peer >= self.world_size() {
            return Err(Error::Config(format!(
                "ncclRecv peer {peer} out of bounds for world_size {}",
                self.world_size()
            )));
        }
        if recv_ptr == 0 {
            return Err(Error::Kernel("null device pointer in ncclRecv".to_owned()));
        }
        let rc = self.with_live_comm(|comm| {
            // SAFETY: Non-null device buffer, valid peer, live communicator guarded by the
            // per-rank `RwLock` read lock, and valid stream on this rank.
            unsafe {
                (self.world.lib.nccl_recv)(
                    recv_ptr as *mut c_void,
                    count,
                    dtype as c_int,
                    peer as c_int,
                    comm,
                    stream.raw(),
                )
            }
        })?;
        self.world.lib.check("ncclRecv", rc)
    }

    /// Collective All-Reduce (`ncclAllReduce`) across all ranks in the world.
    pub fn all_reduce(
        &self,
        send_ptr: CuDevicePtr,
        recv_ptr: CuDevicePtr,
        count: usize,
        dtype: NcclDataType,
        op: NcclRedOp,
        stream: StreamHandle,
    ) -> Result<()> {
        self.world.ensure_rank_live(self.rank)?;
        if count == 0 {
            return Ok(());
        }
        if send_ptr == 0 || recv_ptr == 0 {
            return Err(Error::Kernel(
                "null device pointer in ncclAllReduce".to_owned(),
            ));
        }
        let rc = self.with_live_comm(|comm| {
            // SAFETY: Valid device pointers, live communicator guarded by the per-rank `RwLock`
            // read lock, and valid stream on this rank.
            unsafe {
                (self.world.lib.nccl_all_reduce)(
                    send_ptr as *const c_void,
                    recv_ptr as *mut c_void,
                    count,
                    dtype as c_int,
                    op as c_int,
                    comm,
                    stream.raw(),
                )
            }
        })?;
        self.world.lib.check("ncclAllReduce", rc)
    }

    /// Collective All-Gather (`ncclAllGather`) of `send_count` elements per rank into `recv_ptr`.
    pub fn all_gather(
        &self,
        send_ptr: CuDevicePtr,
        recv_ptr: CuDevicePtr,
        send_count: usize,
        dtype: NcclDataType,
        stream: StreamHandle,
    ) -> Result<()> {
        self.world.ensure_rank_live(self.rank)?;
        if send_count == 0 {
            return Ok(());
        }
        if send_ptr == 0 || recv_ptr == 0 {
            return Err(Error::Kernel(
                "null device pointer in ncclAllGather".to_owned(),
            ));
        }
        let rc = self.with_live_comm(|comm| {
            // SAFETY: Valid device pointers, live communicator guarded by the per-rank `RwLock`
            // read lock, and valid stream on this rank.
            unsafe {
                (self.world.lib.nccl_all_gather)(
                    send_ptr as *const c_void,
                    recv_ptr as *mut c_void,
                    send_count,
                    dtype as c_int,
                    comm,
                    stream.raw(),
                )
            }
        })?;
        self.world.lib.check("ncclAllGather", rc)
    }

    /// Collective Broadcast (`ncclBroadcast`) of `count` elements from `root` to all ranks.
    pub fn broadcast(
        &self,
        send_ptr: CuDevicePtr,
        recv_ptr: CuDevicePtr,
        count: usize,
        dtype: NcclDataType,
        root: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        self.world.ensure_rank_live(self.rank)?;
        if count == 0 {
            return Ok(());
        }
        if root >= self.world_size() {
            return Err(Error::Config(format!(
                "ncclBroadcast root {root} out of bounds for world_size {}",
                self.world_size()
            )));
        }
        if (self.rank == root && send_ptr == 0) || recv_ptr == 0 {
            return Err(Error::Kernel(
                "null device pointer in ncclBroadcast".to_owned(),
            ));
        }
        let rc = self.with_live_comm(|comm| {
            // SAFETY: Valid device pointers, root rank, live communicator guarded by the per-rank
            // `RwLock` read lock, and valid stream on this rank.
            unsafe {
                (self.world.lib.nccl_broadcast)(
                    send_ptr as *const c_void,
                    recv_ptr as *mut c_void,
                    count,
                    dtype as c_int,
                    root as c_int,
                    comm,
                    stream.raw(),
                )
            }
        })?;
        self.world.lib.check("ncclBroadcast", rc)
    }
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
}
