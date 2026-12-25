//! Single-authority per-GPU [`GpuMemoryManager`] with ONE 3-rung `reclaim()` ladder.
//!
//! Replaces all split-brain VRAM authorities (`vram_authority.rs`, `plan_vram_pressure_evictions`,
//! legacy 16 MiB `working.rs`, `cooperative.rs` `/var/tmp` learned files, `cache_owner.rs`,
//! `working/split.rs`, `working/escape.rs`) with ONE deterministic manager per GPU ordinal.
#![forbid(unsafe_code)]

use std::any::{Any, TypeId};
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Debug;
use std::hash::Hash;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};

use crate::backend::{
    CudaBackend, VmmBackend, align_up, next_id, query_nvml_free_bytes,
    query_nvml_process_used_bytes,
};
use crate::error::{Error, Result};
use crate::hooks::{FnReclaimHook, HookGuard, HookPriority, HookRegistry, ReclaimHook};
use crate::persistent::{Growth, PendingWaitEntry, PersistentPool, PersistentPoolStats};
use crate::regime::{
    FALLBACK_PHYSICAL_RESERVE_BYTES, MEASURED_BASELINE_SLACK_BYTES, RegimeDecision, RegimeInput,
    select_regime as select_regime_pure,
};

/// Category of GPU VRAM residing outside `varena`'s own VMM slabs that is accounted against
/// the single device-level capacity table (`var-047`, `var-048`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ExternalVramKind {
    /// Measured baseline CUDA/cuBLAS/cuDNN context & runtime overhead after eager library init.
    LibraryBaseline,
    /// Loaded CUDA kernel modules (`.cubin` / PTX / sidecar libraries).
    ModuleCode,
    /// Instantiated `CUgraphExec` device memory.
    GraphExec,
    /// NCCL communicator per-peer/per-channel GPU memory (`ncclCommMemStats` / `cuMemGetInfo` delta).
    NcclComm,
    /// Observed VRAM occupied by foreign processes on a shared GPU.
    ForeignProcess,
}

/// Caller-scoped exclusions passed into `reclaim()` so an allocation or growth operation can
/// NEVER re-enter its own owner's destructive reclaim hooks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReclaimProtect {
    /// Exclude `ReclaimHook`s tagged with this `OwnerHandle::id()`.
    pub hook_owner_id: Option<u64>,
}

impl ReclaimProtect {
    /// No explicit exclusions.
    pub const NONE: Self = Self {
        hook_owner_id: None,
    };

    /// Exclude `ReclaimHook`s belonging to `owner_id`.
    #[inline]
    pub const fn with_hook_owner(mut self, owner_id: u64) -> Self {
        self.hook_owner_id = Some(owner_id);
        self
    }
}

thread_local! {
    /// Re-entrancy depth inside `ReclaimHook::reclaim` on the current OS thread.
    static IN_RECLAIM_HOOK_DEPTH: Cell<usize> = const { Cell::new(0) };
    /// Thread-local stack of active [`ReclaimProtect`] scopes (e.g. an active engine excluding
    /// its own `WarmCache` hook during self-triggered allocations).
    static ACTIVE_RECLAIM_PROTECTS: RefCell<Vec<ReclaimProtect>> = const { RefCell::new(Vec::new()) };
}

#[inline]
pub(crate) fn is_in_reclaim_hook() -> bool {
    IN_RECLAIM_HOOK_DEPTH.with(|d| d.get() > 0)
}

#[inline]
fn is_hook_owner_protected(owner_id: Option<u64>, explicit: ReclaimProtect) -> bool {
    let Some(oid) = owner_id else {
        return false;
    };
    if explicit.hook_owner_id == Some(oid) {
        return true;
    }
    ACTIVE_RECLAIM_PROTECTS
        .with(|stack| stack.borrow().iter().any(|p| p.hook_owner_id == Some(oid)))
}

struct ReclaimHookScopeGuard;

impl ReclaimHookScopeGuard {
    fn enter() -> Self {
        IN_RECLAIM_HOOK_DEPTH.with(|d| d.set(d.get().saturating_add(1)));
        Self
    }
}

impl Drop for ReclaimHookScopeGuard {
    fn drop(&mut self) {
        IN_RECLAIM_HOOK_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

/// RAII thread-local guard excluding a caller's `ReclaimHook` owner from any `reclaim()` triggered
/// on this thread until dropped.
#[must_use = "dropping ReclaimProtectGuard immediately removes the reclaim protection"]
pub struct ReclaimProtectGuard {
    _private: (),
}

impl ReclaimProtectGuard {
    pub(crate) fn push(protect: ReclaimProtect) -> Self {
        ACTIVE_RECLAIM_PROTECTS.with(|stack| stack.borrow_mut().push(protect));
        Self { _private: () }
    }
}

impl Drop for ReclaimProtectGuard {
    fn drop(&mut self) {
        ACTIVE_RECLAIM_PROTECTS.with(|stack| {
            let _ = stack.borrow_mut().pop();
        });
    }
}

/// RAII physical VRAM reservation transaction (`Reserve(total_bytes) -> Allocate -> Map -> Commit`,
/// `Drop/Failure -> Rollback`) preventing multi-slab or concurrent allocations from exceeding
/// `--vram-cap` and guaranteeing 1-to-1 accounting tokens with zero underflow.
pub(crate) struct VramReservation<'a> {
    manager: &'a GpuMemoryManager,
    remaining_bytes: usize,
    stream: Option<u64>,
}

impl<'a> VramReservation<'a> {
    /// Allocate ONE physical slab of `bytes` under this reservation, checking for shared-GPU
    /// foreign-process pressure and running protected reclaim once if the GPU driver reports
    /// physical OOM despite local cap headroom.
    pub(crate) fn allocate_physical_slab(
        &mut self,
        bytes: usize,
        protect: ReclaimProtect,
    ) -> Result<u64> {
        self.manager.check_not_poisoned()?;
        if self.manager.is_capturing_for_stream_opt(self.stream) {
            return Err(Error::CaptureMap {
                requested_bytes: bytes,
            });
        }
        if is_in_reclaim_hook() {
            return Err(Error::Invalid(
                "recursive varena allocation inside ReclaimHook is forbidden",
            ));
        }
        match self.manager.backend.create_physical(bytes) {
            Ok(h) => Ok(h),
            Err(err) if err.is_oom() => {
                // Reclaim own idle memory FIRST before surfacing ForeignMemoryPressure on a shared
                // GPU so we never stall while hoarding reclaimable local slabs.
                let _ = self.manager.reclaim_on_stream_opt(bytes, protect, self.stream)?;
                match self.manager.backend.create_physical(bytes) {
                    Ok(h) => Ok(h),
                    Err(err2) if err2.is_oom() && self.manager.is_shared() => {
                        let cap_rem = self
                            .manager
                            .cap_remaining_for_reserved_bytes(self.remaining_bytes);
                        if let Some(fp) = self.manager.check_foreign_pressure(
                            bytes,
                            cap_rem,
                            self.remaining_bytes,
                        ) {
                            return Err(fp);
                        }
                        Err(err2)
                    }
                    Err(err2) => Err(err2),
                }
            }
            Err(err) => Err(err),
        }
    }

    /// Atomically transfer `bytes` from pending reservation into committed `persistent_mapped_bytes`.
    pub(crate) fn commit_to_persistent(&mut self, bytes: usize) {
        debug_assert!(
            self.remaining_bytes >= bytes,
            "VramReservation::commit_to_persistent({bytes}) exceeded remaining {}",
            self.remaining_bytes
        );
        let transfer = bytes.min(self.remaining_bytes);
        self.remaining_bytes -= transfer;
        // Increment committed BEFORE decrementing pending so `committed + pending` never dips.
        self.manager.account_persistent_add(bytes);
        if transfer > 0 {
            self.manager.account_pending_sub(transfer);
        }
    }
}

impl Drop for VramReservation<'_> {
    fn drop(&mut self) {
        if self.remaining_bytes > 0 {
            self.manager.account_pending_sub(self.remaining_bytes);
            self.remaining_bytes = 0;
        }
    }
}

/// What one [`GpuMemoryManager::reclaim`] gave back. Its rungs, in the order of what they cost:
/// 1. Without waiting: allocations whose last use is over, and `ZeroCost` hooks.
/// 2. What the owners of `WarmCache` hooks keep (LoRA cache, cuDNN scratch, shared VAE).
/// 3. Waits on single fences, then `LastResort` hooks. Never `ctx_synchronize()`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReclaimReport {
    pub requested_bytes: usize,
    pub reclaimed_bytes: usize,
    pub rung1_bytes: usize,
    pub rung2_bytes: usize,
    pub rung3_bytes: usize,
    pub rung_reached: u8,
}

/// Live accounting snapshot for one [`GpuMemoryManager`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub device: i32,
    pub granularity: usize,
    pub nvml_free_at_open_bytes: usize,
    pub measured_ctx_overhead_bytes: usize,
    /// Measured library/context baseline overhead recorded via `measure_baseline_overhead()` /
    /// `record_baseline_overhead()`.
    pub baseline_overhead_bytes: usize,
    /// Fixed safety slack (`MEASURED_BASELINE_SLACK_BYTES` once measured, fallback before).
    pub physical_reserve_bytes: usize,
    /// Total external VRAM bytes debited against this GPU (`LibraryBaseline`, `ModuleCode`,
    /// `GraphExec`, `NcclComm`, `ForeignProcess`).
    pub external_vram_bytes: usize,
    pub vram_cap_bytes: Option<usize>,
    pub usable_capacity_bytes: usize,
    /// Mapped physical bytes across `PersistentPool` (2 MiB slabs + dedicated 2 MiB ranges).
    pub persistent_mapped_bytes: usize,
    /// Total physical VMM bytes tracked by this `GpuMemoryManager`.
    pub resident_bytes: usize,
    /// Advisory free bytes remaining under `usable_capacity_bytes` and live driver free VRAM.
    pub free_bytes: usize,
    pub reclaimed_bytes: u64,
    pub poisoned: bool,
}

pub(crate) struct ManagerState {
    pub(crate) persistent: PersistentPool,
    pub(crate) vram_cap_bytes: Option<usize>,
}

/// Per-stream CUDA graph capture, replay, and in-flight VMM map coordination state (`var-048`).
#[derive(Default)]
struct CaptureState {
    capturing_streams: HashMap<u64, usize>,
    replaying_streams: HashMap<u64, usize>,
    in_flight_maps: HashMap<u64, usize>,
    capture_pending_streams: HashMap<u64, usize>,
}

/// RAII guard marking an in-flight VMM physical create/map/unmap operation on `stream`.
/// Coordinates with [`GpuMemoryManager::enter_capture`] to close the TOCTOU gap between
/// `is_stream_capturing(stream)` and `cuMemCreate`/`cuMemMap` (`var-048`).
pub(crate) struct StreamVmmOpGuard<'a> {
    manager: &'a GpuMemoryManager,
    stream: u64,
}

impl Drop for StreamVmmOpGuard<'_> {
    fn drop(&mut self) {
        let (lock, cv) = &self.manager.capture_cv;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(cnt) = st.in_flight_maps.get_mut(&self.stream) {
            if *cnt <= 1 {
                st.in_flight_maps.remove(&self.stream);
            } else {
                *cnt -= 1;
            }
        }
        cv.notify_all();
    }
}

/// RAII guard for off-lock `PersistentPool` event synchronization in Rung 3.
///
/// Marks every selected retirement with `waiters_in_flight += 1` under the pool lock before
/// releasing it, preventing any concurrent `poll`/`trim` from finalizing, recycling, or unmapping
/// the retirement while the off-lock wait is in flight. If dropped without reconciling (e.g.
/// panic/unwind during `sync_event`), marks every affected retirement and its `TrackedEvent`s
/// failed, permanently quarantines them, poisons the manager, and decrements `waiters_in_flight`
/// without leaking.
struct PersistentWaitGuard<'a> {
    manager: &'a GpuMemoryManager,
    excluded_streams: &'a HashSet<u64>,
    target_bytes: usize,
    entries: Vec<PendingWaitEntry>,
    reconciled: bool,
}

impl<'a> PersistentWaitGuard<'a> {
    fn begin(
        manager: &'a GpuMemoryManager,
        target_bytes: usize,
        excluded_streams: &'a HashSet<u64>,
        skip_ids: &HashSet<u64>,
    ) -> Self {
        let entries = {
            let mut st = manager.state.lock().unwrap_or_else(|e| e.into_inner());
            st.persistent.begin_pending_waits_excluding(
                target_bytes,
                excluded_streams,
                skip_ids,
                |va, len| manager.is_va_range_nccl_pinned(va, len),
            )
        };
        Self {
            manager,
            excluded_streams,
            target_bytes,
            entries,
            reconciled: false,
        }
    }

    fn reconcile(
        mut self,
        synced_ids: &HashSet<u64>,
        failed_ids: &HashSet<u64>,
    ) -> (usize, Option<Error>) {
        self.reconciled = true;
        if self.entries.is_empty() {
            return (0, None);
        }
        let waited_ids: HashSet<u64> = self.entries.iter().map(|e| e.pending_id).collect();
        let (pool_freed, mut finish_err, dropped_events) = {
            let mut st = self.manager.state.lock().unwrap_or_else(|e| e.into_inner());
            let (err, dropped) = st.persistent.reconcile_pending_waits(
                &waited_ids,
                synced_ids,
                failed_ids,
                self.excluded_streams,
                |va, len| self.manager.is_va_range_nccl_pinned(va, len),
            );
            let (freed, trim_err) =
                if err.is_none() && failed_ids.is_empty() && !self.manager.is_poisoned() {
                    self.manager.trim_idle_locked(&mut st, self.target_bytes)
                } else {
                    (0, None)
                };
            (freed, err.or(trim_err), dropped)
        };
        if finish_err.is_none() {
            'outer: for entry in &self.entries {
                for ev in &entry.events {
                    if let Some(err) = ev.sticky_error() {
                        finish_err = Some(err);
                        break 'outer;
                    }
                }
            }
        }
        drop(dropped_events);
        self.entries.clear();
        (pool_freed, finish_err)
    }
}

impl Drop for PersistentWaitGuard<'_> {
    fn drop(&mut self) {
        if self.reconciled || self.entries.is_empty() {
            return;
        }
        let err = Error::Poisoned(
            "off-lock persistent event wait aborted before reconciliation".into(),
        );
        let mut failed_ids = HashSet::with_capacity(self.entries.len());
        for entry in &self.entries {
            failed_ids.insert(entry.pending_id);
            for ev in &entry.events {
                let _ = ev.record_failure(err.clone());
            }
        }
        self.manager.mark_poisoned(&err);
        let dropped_events = {
            let mut st = self.manager.state.lock().unwrap_or_else(|e| e.into_inner());
            st.persistent.abort_pending_waits(&failed_ids)
        };
        drop(dropped_events);
        self.entries.clear();
        self.reconciled = true;
    }
}

/// RAII guard unregistering an NCCL-pinned VA range on drop (`var-047`).
#[must_use = "dropping NcclPinnedRangeGuard immediately unregisters the NCCL-pinned VA range"]
pub struct NcclPinnedRangeGuard {
    manager: Arc<GpuMemoryManager>,
    registration_id: u64,
}

impl NcclPinnedRangeGuard {
    #[inline]
    pub fn id(&self) -> u64 {
        self.registration_id
    }
}

impl Drop for NcclPinnedRangeGuard {
    fn drop(&mut self) {
        self.manager
            .unregister_nccl_pinned_range(self.registration_id);
    }
}

#[derive(Default)]
struct AdaptiveCache {
    entries: HashMap<(String, TypeId), (u64, usize, Box<dyn Any + Send + Sync>)>,
}

const ADAPTIVE_HEADROOM_RECOVERY_BYTES: usize = 128 << 20;

impl AdaptiveCache {
    fn get<L: Copy + Send + Sync + 'static>(
        &self,
        key: &str,
        epoch: u64,
        headroom_bytes: usize,
    ) -> Option<L> {
        let (stored_epoch, stored_headroom, boxed) =
            self.entries.get(&(key.to_owned(), TypeId::of::<L>()))?;
        if *stored_epoch != epoch {
            return None;
        }
        if headroom_bytes >= stored_headroom.saturating_add(ADAPTIVE_HEADROOM_RECOVERY_BYTES) {
            return None;
        }
        boxed.downcast_ref::<L>().copied()
    }

    fn set<L: Copy + Send + Sync + 'static>(
        &mut self,
        key: &str,
        epoch: u64,
        headroom_bytes: usize,
        level: L,
    ) {
        self.entries.insert(
            (key.to_owned(), TypeId::of::<L>()),
            (epoch, headroom_bytes, Box::new(level)),
        );
    }
}

/// Process-wide singleton table mapping CUDA GPU ordinal -> `Arc<GpuMemoryManager>`.
fn global_managers() -> &'static Mutex<BTreeMap<i32, Arc<GpuMemoryManager>>> {
    static MANAGERS: OnceLock<Mutex<BTreeMap<i32, Arc<GpuMemoryManager>>>> = OnceLock::new();
    MANAGERS.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Single authoritative GPU memory manager for one physical GPU.
pub struct GpuMemoryManager {
    backend: Arc<dyn VmmBackend>,
    /// Physical total VRAM of this GPU (`cuMemGetInfo_v2` total, falling back to `nvml_free_at_open`).
    total_vram_bytes: usize,
    /// Non-varena VRAM already resident on this GPU before `open()` (`total - nvml_free_at_open`).
    preexisting_external_at_open: usize,
    /// Live unaccounted non-varena VRAM (`total - (driver_free + tracked_vmm + own_external)`),
    /// refreshed strictly outside `reserve_lock` so pre-existing external allocations
    /// are NEVER subtracted twice once debited as own external VRAM and freed external VRAM
    /// recovers automatically without restarting the worker.
    unaccounted_external_bytes: AtomicUsize,
    /// True if constructed with an explicit test/caller physical reserve (`with_backend_and_reserve`).
    custom_reserve: bool,
    /// Safety slack subtracted on top of measured baseline overhead (`FALLBACK_PHYSICAL_RESERVE_BYTES`
    /// until `measure_baseline_overhead()` / `record_baseline_overhead()` runs, then
    /// `MEASURED_BASELINE_SLACK_BYTES` = 192 MiB unless `custom_reserve == true`).
    safety_slack_bytes: AtomicUsize,
    baseline_measured: AtomicBool,
    shared_gpu: AtomicBool,
    state: Mutex<ManagerState>,
    /// Short-lived lock linearizing atomic VRAM cap checks + `pending_reserved_bytes` updates
    /// (NEVER held across driver calls, event syncs, or reclaim hooks).
    reserve_lock: Mutex<()>,
    /// Device-level external VRAM table (`(ExternalVramKind, tag) -> bytes`, `var-047`/`var-048`).
    external_vram_table: Mutex<BTreeMap<(ExternalVramKind, u64), u64>>,
    own_external_vram_bytes: AtomicUsize,
    foreign_external_vram_bytes: AtomicUsize,
    /// Active NCCL-registered VA ranges (`reg_id -> (base_va, bytes)`, `var-047`).
    nccl_pinned_ranges: Mutex<BTreeMap<u64, (u64, usize)>>,
    nccl_pinned_count: AtomicUsize,
    hooks: Arc<HookRegistry>,
    /// Keep the built-in `cuDeviceGraphMemTrim` ZeroCost hook alive for the manager's lifetime.
    _builtin_hooks: Mutex<Vec<HookGuard>>,
    capture_cv: (Mutex<CaptureState>, Condvar),
    has_deferred_persistent_frees: AtomicBool,
    room_epoch: AtomicU64,
    persistent_mapped_bytes: AtomicUsize,
    pending_reserved_bytes: AtomicUsize,
    reclaimed_bytes: AtomicU64,
    poisoned: AtomicBool,
    poison_reason: Mutex<Option<String>>,
    adaptive_cache: Mutex<AdaptiveCache>,
}

impl GpuMemoryManager {
    /// Open or return the singleton [`GpuMemoryManager`] for CUDA device `ordinal`.
    ///
    /// Measures `nvml_free_at_open` and initial `measured_ctx_overhead` at `open()` (call
    /// [`Self::measure_baseline_overhead`] after eager cuBLAS/cuDNN init to replace the
    /// fallback reserve with measured library baseline + `192 MiB` slack), and registers the
    /// built-in `cuDeviceGraphMemTrim` `HookPriority::ZeroCost` reclaim hook.
    pub fn open(ordinal: i32) -> Result<Arc<Self>> {
        let mut map = global_managers().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = map.get(&ordinal) {
            return Ok(Arc::clone(existing));
        }
        let backend: Arc<dyn VmmBackend> = Arc::new(CudaBackend::open(ordinal)?);
        let mgr = Self::with_backend(backend);
        map.insert(ordinal, Arc::clone(&mgr));
        Ok(mgr)
    }

    /// Return an already-opened [`GpuMemoryManager`] for `ordinal` without creating a CUDA context.
    pub fn get(ordinal: i32) -> Option<Arc<Self>> {
        global_managers()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&ordinal)
            .cloned()
    }

    /// Construct a standalone [`GpuMemoryManager`] over any [`VmmBackend`] (live CUDA or CPU mock).
    pub fn with_backend(backend: Arc<dyn VmmBackend>) -> Arc<Self> {
        Self::build_manager(backend, FALLBACK_PHYSICAL_RESERVE_BYTES, false)
    }

    /// Construct a [`GpuMemoryManager`] with an explicit physical reserve (useful in unit tests).
    pub fn with_backend_and_reserve(
        backend: Arc<dyn VmmBackend>,
        physical_reserve_bytes: usize,
    ) -> Arc<Self> {
        Self::build_manager(backend, physical_reserve_bytes, true)
    }

    fn build_manager(
        backend: Arc<dyn VmmBackend>,
        initial_reserve_bytes: usize,
        custom_reserve: bool,
    ) -> Arc<Self> {
        let gran = backend.granularity();
        let hooks = HookRegistry::new();
        let open_free = backend.nvml_free_at_open();
        let total_vram_bytes = backend
            .mem_info()
            .map(|(_, total)| total)
            .unwrap_or(open_free)
            .max(open_free);
        let preexisting_external_at_open = total_vram_bytes.saturating_sub(open_free);
        let initial_ctx = backend.measured_ctx_overhead();
        let mut ext_table = BTreeMap::new();
        if initial_ctx > 0 {
            ext_table.insert((ExternalVramKind::LibraryBaseline, 0), initial_ctx as u64);
        }

        let mgr = Arc::new_cyclic(|weak_mgr: &Weak<Self>| {
            let backend_for_trim = Arc::clone(&backend);
            let weak_for_trim = weak_mgr.clone();
            let graph_trim_guard = hooks.register(Arc::new(FnReclaimHook::new(
                format!("gpu{}:cuDeviceGraphMemTrim", backend.device_ordinal()),
                HookPriority::ZeroCost,
                move |_| {
                    if weak_for_trim
                        .upgrade()
                        .is_some_and(|m| m.is_any_stream_capturing())
                    {
                        return 0;
                    }
                    let _ = backend_for_trim.device_graph_mem_trim();
                    0
                },
            )));

            Self {
                backend,
                total_vram_bytes,
                preexisting_external_at_open,
                unaccounted_external_bytes: AtomicUsize::new(preexisting_external_at_open),
                custom_reserve,
                safety_slack_bytes: AtomicUsize::new(initial_reserve_bytes),
                baseline_measured: AtomicBool::new(false),
                shared_gpu: AtomicBool::new(false),
                state: Mutex::new(ManagerState {
                    persistent: PersistentPool::new(gran),
                    vram_cap_bytes: None,
                }),
                reserve_lock: Mutex::new(()),
                external_vram_table: Mutex::new(ext_table),
                own_external_vram_bytes: AtomicUsize::new(initial_ctx),
                foreign_external_vram_bytes: AtomicUsize::new(0),
                nccl_pinned_ranges: Mutex::new(BTreeMap::new()),
                nccl_pinned_count: AtomicUsize::new(0),
                hooks,
                _builtin_hooks: Mutex::new(vec![graph_trim_guard]),
                capture_cv: (Mutex::new(CaptureState::default()), Condvar::new()),
                has_deferred_persistent_frees: AtomicBool::new(false),
                room_epoch: AtomicU64::new(1),
                persistent_mapped_bytes: AtomicUsize::new(0),
                pending_reserved_bytes: AtomicUsize::new(0),
                reclaimed_bytes: AtomicU64::new(0),
                poisoned: AtomicBool::new(false),
                poison_reason: Mutex::new(None),
                adaptive_cache: Mutex::new(AdaptiveCache::default()),
            }
        });
        mgr
    }

    #[inline]
    pub fn device_ordinal(&self) -> i32 {
        self.backend.device_ordinal()
    }

    #[inline]
    pub fn ordinal(&self) -> i32 {
        self.backend.device_ordinal()
    }

    #[inline]
    pub fn granularity(&self) -> usize {
        self.backend.granularity()
    }

    #[inline]
    pub fn room_epoch(&self) -> u64 {
        self.room_epoch.load(Ordering::Acquire)
    }

    /// Returns `true` if `stream` is currently in CUDA Graph capture (or waiting to enter capture).
    #[inline]
    pub fn is_stream_capturing(&self, stream: u64) -> bool {
        let st = self.capture_cv.0.lock().unwrap_or_else(|e| e.into_inner());
        st.capturing_streams.get(&stream).copied().unwrap_or(0) > 0
            || st
                .capture_pending_streams
                .get(&stream)
                .copied()
                .unwrap_or(0)
                > 0
    }

    /// Returns `true` if ANY stream on this GPU is currently inside CUDA Graph capture.
    #[inline]
    pub fn is_any_stream_capturing(&self) -> bool {
        let st = self.capture_cv.0.lock().unwrap_or_else(|e| e.into_inner());
        !st.capturing_streams.is_empty()
    }

    /// Returns `true` if ANY stream is capturing or draining in-flight maps to enter capture.
    #[inline]
    pub fn is_any_stream_capturing_or_pending(&self) -> bool {
        let st = self.capture_cv.0.lock().unwrap_or_else(|e| e.into_inner());
        !st.capturing_streams.is_empty() || !st.capture_pending_streams.is_empty()
    }

    #[inline]
    pub(crate) fn is_capturing_for_stream_opt(&self, stream: Option<u64>) -> bool {
        match stream {
            Some(s) => self.is_stream_capturing(s),
            None => self.is_any_stream_capturing(),
        }
    }

    /// Snapshot the set of currently capturing stream handles (plus pending-capture streams).
    pub(crate) fn capturing_stream_set(&self) -> HashSet<u64> {
        let st = self.capture_cv.0.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = HashSet::with_capacity(
            st.capturing_streams.len() + st.capture_pending_streams.len(),
        );
        out.extend(st.capturing_streams.keys().copied());
        out.extend(st.capture_pending_streams.keys().copied());
        out
    }

    /// Atomically verify `stream` is not capturing (nor pending capture) and register an in-flight
    /// VMM physical map/unmap operation on `stream` so [`Self::enter_capture`] waits for it to
    /// settle before capture begins (closing the capture/map TOCTOU gap, `var-048`).
    pub(crate) fn begin_stream_vmm_op(
        &self,
        stream: u64,
        requested_bytes: usize,
    ) -> Result<StreamVmmOpGuard<'_>> {
        let mut st = self.capture_cv.0.lock().unwrap_or_else(|e| e.into_inner());
        if st.capturing_streams.get(&stream).copied().unwrap_or(0) > 0
            || st
                .capture_pending_streams
                .get(&stream)
                .copied()
                .unwrap_or(0)
                > 0
        {
            return Err(Error::CaptureMap { requested_bytes });
        }
        *st.in_flight_maps.entry(stream).or_insert(0) += 1;
        Ok(StreamVmmOpGuard {
            manager: self,
            stream,
        })
    }

    /// Returns `true` if `stream` is capturing according to EITHER `varena`'s per-stream capture
    /// tracker OR the live CUDA driver (`cuStreamIsCapturing`), treating stream `0` as capturing
    /// whenever any stream on this GPU is capturing (global-mode implicit capture safety).
    pub fn is_stream_capturing_live(&self, stream: u64) -> bool {
        if self.is_stream_capturing(stream) {
            return true;
        }
        if stream == 0 && self.is_any_stream_capturing_or_pending() {
            return true;
        }
        match self.backend.stream_is_capturing(stream) {
            Ok(true) => true,
            Ok(false) => false,
            Err(Error::Cuda { code, .. }) if Error::is_capture_cu_result(code) => true,
            Err(_) => false,
        }
    }

    /// Returns `true` if a sticky CUDA fence/device fault or accounting lifecycle fault occurred.
    #[inline]
    pub fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }

    /// Record a genuine sticky CUDA context fault or internal accounting corruption so future
    /// allocations fail closed without recycling uncertain slabs. Non-sticky user, OOM, or
    /// stream-capture errors never poison the manager.
    pub(crate) fn mark_poisoned(&self, err: &Error) {
        if !err.should_poison_manager() {
            return;
        }
        let mut reason = self.poison_reason.lock().unwrap_or_else(|e| e.into_inner());
        if reason.is_none() {
            *reason = Some(err.to_string());
        }
        self.poisoned.store(true, Ordering::Release);
    }

    /// Fail closed with [`Error::Poisoned`] if this device has recorded a sticky fault.
    pub(crate) fn check_not_poisoned(&self) -> Result<()> {
        if self.poisoned.load(Ordering::Acquire) {
            let reason = self
                .poison_reason
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
                .unwrap_or_else(|| "sticky GPU memory manager fault".to_owned());
            return Err(Error::Poisoned(reason));
        }
        Ok(())
    }

    /// Push a thread-local [`ReclaimProtect`] scope (e.g. excluding an active engine's own
    /// `WarmCache` hook during self-triggered allocations).
    pub fn protect_reclaim(&self, protect: ReclaimProtect) -> ReclaimProtectGuard {
        ReclaimProtectGuard::push(protect)
    }

    fn checked_atomic_sub(&self, counter: &AtomicUsize, bytes: usize, label: &'static str) {
        if bytes == 0 {
            return;
        }
        let res = counter.try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
            cur.checked_sub(bytes)
        });
        if res.is_err() {
            // Underflow is a lifecycle accounting error: clamp to 0 and poison device!
            let cur = counter.swap(0, Ordering::AcqRel);
            let err = Error::Poisoned(format!(
                "varena {label} accounting underflow: attempted -{bytes} B from {cur} B"
            ));
            self.mark_poisoned(&err);
            debug_assert!(
                false,
                "varena {label} accounting underflow: attempted -{bytes} B from {cur} B"
            );
        }
    }

    #[inline]
    pub(crate) fn account_persistent_add(&self, bytes: usize) {
        self.persistent_mapped_bytes
            .fetch_add(bytes, Ordering::AcqRel);
    }

    #[inline]
    pub(crate) fn account_persistent_sub(&self, bytes: usize) {
        self.checked_atomic_sub(
            &self.persistent_mapped_bytes,
            bytes,
            "persistent_mapped_bytes",
        );
    }

    #[inline]
    pub(crate) fn account_pending_sub(&self, bytes: usize) {
        self.checked_atomic_sub(
            &self.pending_reserved_bytes,
            bytes,
            "pending_reserved_bytes",
        );
    }

    #[cfg(test)]
    pub(crate) fn pending_reserved_bytes(&self) -> usize {
        self.pending_reserved_bytes.load(Ordering::Acquire)
    }

    /// Configure whether this GPU is shared with foreign processes (`var-048`).
    pub fn set_shared(&self, shared: bool) {
        self.shared_gpu.store(shared, Ordering::Release);
        if shared {
            self.unaccounted_external_bytes
                .fetch_min(self.preexisting_external_at_open, Ordering::AcqRel);
        }
    }

    /// Returns `true` if this GPU is marked shared with foreign processes.
    #[inline]
    pub fn is_shared(&self) -> bool {
        self.shared_gpu.load(Ordering::Acquire)
    }

    /// Set or clear the optional `--vram-cap` ceiling on this GPU.
    pub fn set_vram_cap(&self, cap_bytes: Option<usize>) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let normalized = cap_bytes.filter(|&c| c > 0);
        if st.vram_cap_bytes != normalized {
            let shrinking =
                normalized.unwrap_or(usize::MAX) < st.vram_cap_bytes.unwrap_or(usize::MAX);
            st.vram_cap_bytes = normalized;
            self.room_epoch.fetch_add(1, Ordering::AcqRel);
            if shrinking && !self.is_poisoned() && !self.is_any_stream_capturing_or_pending() {
                let (freed, err) = self.trim_idle_locked(&mut st, usize::MAX);
                self.account_persistent_sub(freed);
                if let Some(err) = err {
                    drop(st);
                    self.mark_poisoned(&err);
                }
            }
        }
    }

    /// Currently configured `--vram-cap` ceiling (bytes), if any.
    pub fn vram_cap_bytes(&self) -> Option<usize> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .vram_cap_bytes
    }

    // -----------------------------------------------------------------------
    // Device-level external VRAM accounting & measured library baseline (`var-047`, `var-048`)
    // -----------------------------------------------------------------------

    fn recompute_external_totals_locked(
        &self,
        table: &BTreeMap<(ExternalVramKind, u64), u64>,
    ) {
        let mut own: u64 = 0;
        let mut foreign: u64 = 0;
        for (&(kind, _), &bytes) in table {
            if kind == ExternalVramKind::ForeignProcess {
                foreign = foreign.saturating_add(bytes);
            } else {
                own = own.saturating_add(bytes);
            }
        }
        self.own_external_vram_bytes
            .store(usize::try_from(own).unwrap_or(usize::MAX), Ordering::Release);
        self.foreign_external_vram_bytes.store(
            usize::try_from(foreign).unwrap_or(usize::MAX),
            Ordering::Release,
        );
    }

    /// Debit `bytes` of external (non-VMM) GPU VRAM under `(kind, tag)` against this device's
    /// single capacity table (`var-047`, `var-048`). Replaces any previous value for `(kind, tag)`.
    pub fn debit_external_vram(&self, kind: ExternalVramKind, tag: u64, bytes: u64) {
        let changed = {
            let mut table = self
                .external_vram_table
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let prev = if bytes == 0 {
                table.remove(&(kind, tag))
            } else {
                table.insert((kind, tag), bytes)
            };
            self.recompute_external_totals_locked(&table);
            prev.unwrap_or(0) != bytes
        };
        self.refresh_device_ceiling();
        if changed {
            self.room_epoch.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Credit back previously debited external GPU VRAM for `(kind, tag)` and return the credited
    /// byte count (`0` if not present).
    pub fn credit_external_vram(&self, kind: ExternalVramKind, tag: u64) -> u64 {
        let removed = {
            let mut table = self
                .external_vram_table
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let prev = table.remove(&(kind, tag)).unwrap_or(0);
            if prev > 0 {
                self.recompute_external_totals_locked(&table);
            }
            prev
        };
        self.refresh_device_ceiling();
        if removed > 0 {
            self.room_epoch.fetch_add(1, Ordering::AcqRel);
        }
        removed
    }

    /// Total external VRAM bytes currently debited across all [`ExternalVramKind`] categories.
    #[inline]
    pub fn external_vram_bytes(&self) -> usize {
        self.own_external_vram_bytes
            .load(Ordering::Acquire)
            .saturating_add(self.foreign_external_vram_bytes.load(Ordering::Acquire))
    }

    /// Total external VRAM bytes owned by this process/runtime (excluding `ForeignProcess`).
    #[inline]
    pub fn own_external_vram_bytes(&self) -> usize {
        self.own_external_vram_bytes.load(Ordering::Acquire)
    }

    /// Sum of external VRAM bytes currently debited for `kind`.
    pub fn external_vram_bytes_by_kind(&self, kind: ExternalVramKind) -> u64 {
        let table = self
            .external_vram_table
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        table
            .iter()
            .filter(|&(&(k, _), _)| k == kind)
            .map(|(_, &b)| b)
            .fold(0u64, u64::saturating_add)
    }

    /// Per-category external VRAM breakdown on this GPU.
    pub fn external_vram_breakdown(&self) -> BTreeMap<ExternalVramKind, u64> {
        let table = self
            .external_vram_table
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut out = BTreeMap::new();
        for (&(kind, _), &bytes) in table.iter() {
            *out.entry(kind).or_insert(0) += bytes;
        }
        out
    }

    /// Record the measured CUDA/cuBLAS/cuDNN baseline overhead after eager library initialization
    /// (`var-048`), replacing the fallback reserve with `MEASURED_BASELINE_SLACK_BYTES` (`192 MiB`)
    /// on live managers while preserving explicit custom test reserves.
    pub fn record_baseline_overhead(&self, baseline_bytes: usize) {
        self.debit_external_vram(ExternalVramKind::LibraryBaseline, 0, baseline_bytes as u64);
        self.baseline_measured.store(true, Ordering::Release);
        if !self.custom_reserve {
            self.safety_slack_bytes
                .store(MEASURED_BASELINE_SLACK_BYTES, Ordering::Release);
        }
        self.room_epoch.fetch_add(1, Ordering::AcqRel);
    }

    /// Measure and record live CUDA/cuBLAS/cuDNN library baseline overhead, excluding `varena`'s
    /// own VMM slabs and non-baseline external debits (including pre-existing or exited external
    /// allocations, `var-048`). Returns the recorded baseline overhead in bytes.
    pub fn measure_baseline_overhead(&self) -> usize {
        let live_free = self
            .backend
            .nvml_free_bytes()
            .and_then(|v| usize::try_from(v).ok())
            .or_else(|| self.backend.mem_info().ok().map(|(free, _)| free));
        let measured = match live_free {
            Some(free_now) => {
                let open_free = self.backend.nvml_free_at_open();
                let vmm_mapped = self.persistent_mapped_bytes.load(Ordering::Acquire);
                let non_baseline_external = {
                    let table = self
                        .external_vram_table
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    let sum: u64 = table
                        .iter()
                        .filter(|&(&(k, _), _)| k != ExternalVramKind::LibraryBaseline)
                        .map(|(_, &b)| b)
                        .fold(0u64, u64::saturating_add);
                    usize::try_from(sum).unwrap_or(usize::MAX)
                };
                let delta_from_total = self
                    .total_vram_bytes
                    .saturating_sub(free_now)
                    .saturating_sub(vmm_mapped)
                    .saturating_sub(non_baseline_external);
                let raw = if free_now <= open_free {
                    let delta_since_open = open_free
                        .saturating_sub(free_now)
                        .saturating_sub(vmm_mapped);
                    delta_since_open.min(delta_from_total)
                } else {
                    delta_from_total
                };
                raw.max(self.backend.measured_ctx_overhead())
            }
            None => self.backend.measured_ctx_overhead(),
        };
        self.record_baseline_overhead(measured);
        measured
    }

    /// Currently recorded `ExternalVramKind::LibraryBaseline` bytes.
    pub fn baseline_overhead_bytes(&self) -> usize {
        usize::try_from(self.external_vram_bytes_by_kind(ExternalVramKind::LibraryBaseline))
            .unwrap_or(usize::MAX)
    }

    /// Returns `true` once [`Self::record_baseline_overhead`] or [`Self::measure_baseline_overhead`]
    /// has run on this manager.
    #[inline]
    pub fn is_baseline_measured(&self) -> bool {
        self.baseline_measured.load(Ordering::Acquire)
    }

    #[inline]
    fn safety_slack_bytes(&self) -> usize {
        self.safety_slack_bytes.load(Ordering::Acquire)
    }

    /// Refresh live unaccounted non-varena GPU usage strictly outside `reserve_lock` from a
    /// freshly observed `(driver_free, driver_total)` pair so:
    /// - Pre-existing external allocations (another process already holding VRAM at `open()`) are
    ///   NEVER subtracted twice once debited via `debit_external_vram`.
    /// - Freed external VRAM recovers the device ceiling automatically without restarting the
    ///   worker.
    /// - On shared GPUs (`is_shared() == true`), post-open foreign growth does NOT shrink the
    ///   local cap ceiling so `Error::ForeignMemoryPressure` continues to surface cleanly.
    fn refresh_unaccounted_external_from_driver(&self, driver_free: usize, driver_total: usize) {
        let total = driver_total.max(self.total_vram_bytes);
        let accounted_plus_free = driver_free
            .saturating_add(self.tracked_resident_bytes())
            .saturating_add(self.own_external_vram_bytes.load(Ordering::Acquire));
        let observed = total.saturating_sub(accounted_plus_free);
        let (prev, next) = if self.is_shared() {
            let prev = self
                .unaccounted_external_bytes
                .fetch_min(observed, Ordering::AcqRel);
            (prev, prev.min(observed))
        } else {
            let prev = self
                .unaccounted_external_bytes
                .swap(observed, Ordering::AcqRel);
            (prev, observed)
        };
        if prev != next {
            self.room_epoch.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Refresh the live device capacity ceiling against current driver free VRAM strictly outside
    /// `reserve_lock`.
    pub fn refresh_device_ceiling(&self) {
        let live = self
            .backend
            .mem_info()
            .ok()
            .or_else(|| {
                self.backend
                    .nvml_free_bytes()
                    .and_then(|f| usize::try_from(f).ok())
                    .map(|free| (free, self.total_vram_bytes))
            });
        if let Some((driver_free, driver_total)) = live {
            self.refresh_unaccounted_external_from_driver(driver_free, driver_total);
        }
    }

    /// Physical total VRAM of this GPU (bytes).
    #[inline]
    pub fn total_vram_bytes(&self) -> usize {
        self.total_vram_bytes
    }

    /// Device-level ceiling before subtracting tracked VMM & `own_external` VRAM:
    /// `min(total_vram_bytes - unaccounted_external_bytes, vram_cap) - safety_slack`.
    #[inline]
    pub fn effective_ceiling_bytes(&self) -> usize {
        self.effective_ceiling_for_cap(self.vram_cap_bytes())
    }

    fn effective_ceiling_for_cap(&self, cap_bytes: Option<usize>) -> usize {
        let available_device = self
            .total_vram_bytes
            .saturating_sub(self.unaccounted_external_bytes.load(Ordering::Acquire));
        let capped = match cap_bytes {
            Some(cap) => available_device.min(cap),
            None => available_device,
        };
        capped.saturating_sub(self.safety_slack_bytes())
    }

    // -----------------------------------------------------------------------
    // NCCL-registered non-evictable page range protection (`var-047`)
    // -----------------------------------------------------------------------

    /// Protect `[base_va .. base_va + bytes)` from unmapping by `reclaim()`, `trim_fast()`, Pause,
    /// and Tier-2 suspend until [`Self::unregister_nccl_pinned_range`] is called (`var-047`).
    pub fn register_nccl_pinned_range(&self, base_va: u64, bytes: usize) -> Result<u64> {
        if base_va == 0 || bytes == 0 {
            return Err(Error::Invalid(
                "NCCL pinned range requires non-zero base_va and bytes",
            ));
        }
        let id = next_id();
        let mut map = self
            .nccl_pinned_ranges
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        map.insert(id, (base_va, bytes));
        self.nccl_pinned_count.store(map.len(), Ordering::Release);
        Ok(id)
    }

    /// RAII variant of [`Self::register_nccl_pinned_range`] returning [`NcclPinnedRangeGuard`].
    pub fn register_nccl_pinned_range_guard(
        self: &Arc<Self>,
        base_va: u64,
        bytes: usize,
    ) -> Result<NcclPinnedRangeGuard> {
        let registration_id = self.register_nccl_pinned_range(base_va, bytes)?;
        Ok(NcclPinnedRangeGuard {
            manager: Arc::clone(self),
            registration_id,
        })
    }

    /// Release a previously registered NCCL-pinned range (`var-047`). Returns `true` if removed.
    pub fn unregister_nccl_pinned_range(&self, registration_id: u64) -> bool {
        let mut map = self
            .nccl_pinned_ranges
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let removed = map.remove(&registration_id).is_some();
        self.nccl_pinned_count.store(map.len(), Ordering::Release);
        removed
    }

    /// Returns `true` if `[base_va .. base_va + bytes)` overlaps ANY active NCCL-pinned VA range.
    pub fn is_va_range_nccl_pinned(&self, base_va: u64, bytes: usize) -> bool {
        if bytes == 0 || self.nccl_pinned_count.load(Ordering::Acquire) == 0 {
            return false;
        }
        let end = base_va.saturating_add(bytes as u64);
        let map = self
            .nccl_pinned_ranges
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        map.values().any(|&(r_start, r_len)| {
            let r_end = r_start.saturating_add(r_len as u64);
            base_va < r_end && r_start < end
        })
    }

    /// Measured usable VRAM capacity available for VMM slabs on this GPU:
    /// `min(vram_cap, nvml_free_at_open) - safety_slack - own_external_vram_bytes`
    /// (covering `LibraryBaseline`, `ModuleCode`, `GraphExec`, `NcclComm`).
    pub fn usable_capacity_bytes(&self) -> usize {
        self.effective_ceiling_bytes()
            .saturating_sub(self.own_external_vram_bytes.load(Ordering::Acquire))
    }

    /// Total physical VMM bytes currently mapped or reserved in-flight by this manager
    /// (`persistent + pending_reservations`).
    pub fn tracked_resident_bytes(&self) -> usize {
        self.persistent_mapped_bytes
            .load(Ordering::Acquire)
            .saturating_add(self.pending_reserved_bytes.load(Ordering::Acquire))
    }

    /// Total device bytes accounted to this process (`vmm_mapped + pending + own_external_vram`).
    #[inline]
    pub fn total_accounted_bytes(&self) -> usize {
        self.tracked_resident_bytes()
            .saturating_add(self.own_external_vram_bytes.load(Ordering::Acquire))
    }

    /// Exact cap shortfall needed so `tracked_resident_bytes() + bytes <= usable_capacity_bytes()`,
    /// preserving any over-ceiling deficit (`used > usable`) instead of clamping `usable - used`
    /// to `0` when external driver allocations (e.g. `CUgraphExec`) shrink `usable_capacity_bytes()`.
    #[inline]
    pub(crate) fn cap_shortfall_bytes(&self, bytes: usize) -> usize {
        self.tracked_resident_bytes()
            .saturating_add(bytes)
            .saturating_sub(self.usable_capacity_bytes())
    }

    /// Cap-remaining bytes for an in-flight `VramReservation` (adding back `reserved_bytes` that
    /// this reservation already holds in `pending_reserved_bytes`).
    #[inline]
    pub(crate) fn cap_remaining_for_reserved_bytes(&self, reserved_bytes: usize) -> usize {
        let usable = self.usable_capacity_bytes();
        let used_without_self = self
            .tracked_resident_bytes()
            .saturating_sub(reserved_bytes);
        usable.saturating_sub(used_without_self)
    }

    /// Detect foreign-process VRAM pressure on a shared GPU (`var-048`): when `shared_gpu == true`
    /// and live driver free VRAM cannot satisfy `requested_bytes` despite local cap headroom,
    /// returns `Some(Error::ForeignMemoryPressure { .. })` (a typed wait signal, NOT `OutOfMemory`).
    pub(crate) fn check_foreign_pressure(
        &self,
        requested_bytes: usize,
        cap_remaining_bytes: usize,
        self_pending_bytes: usize,
    ) -> Option<Error> {
        if !self.is_shared() {
            return None;
        }
        let slack = self.safety_slack_bytes();
        let (driver_free_raw, driver_total) = match self.backend.mem_info() {
            Ok(info) => info,
            Err(_) => {
                let free = self
                    .backend
                    .nvml_free_bytes()
                    .and_then(|v| usize::try_from(v).ok())?;
                (free, self.backend.nvml_free_at_open())
            }
        };
        let available_driver_bytes = driver_free_raw.saturating_sub(slack);
        if available_driver_bytes >= requested_bytes {
            return None;
        }
        let explicit_foreign = self.foreign_external_vram_bytes.load(Ordering::Acquire);
        let total_driver_used = driver_total.saturating_sub(driver_free_raw);
        let own_proc_used = self
            .backend
            .nvml_process_used_bytes(std::process::id())
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or_else(|| {
                self.total_accounted_bytes()
                    .saturating_sub(self_pending_bytes)
            });
        let observed_foreign = total_driver_used.saturating_sub(own_proc_used);
        let foreign_used_bytes = explicit_foreign.max(observed_foreign);
        if available_driver_bytes < cap_remaining_bytes || foreign_used_bytes > 0 {
            Some(Error::ForeignMemoryPressure {
                requested_bytes,
                available_driver_bytes,
                cap_remaining_bytes,
                foreign_used_bytes,
            })
        } else {
            None
        }
    }

    /// Cap-aware free VRAM bytes available for new allocations:
    /// `min(driver_free_after_slack, cap_remaining)` — ALWAYS respects `--vram-cap` and all
    /// external VRAM debits (`var-047`, `var-048`), refreshing the device ceiling from the live
    /// driver reading with zero extra ioctls.
    pub fn free_bytes(&self) -> usize {
        let slack = self.safety_slack_bytes();
        let live_driver_free = match self.backend.mem_info() {
            Ok((free, total)) => {
                self.refresh_unaccounted_external_from_driver(free, total);
                Some(free.saturating_sub(slack))
            }
            Err(_) => None,
        };
        let cap_remaining = self
            .usable_capacity_bytes()
            .saturating_sub(self.tracked_resident_bytes());
        live_driver_free.map_or(cap_remaining, |df| cap_remaining.min(df))
    }

    /// What has to be given back before `bytes` more fit, within the cap and beside what other programs hold.
    pub fn shortfall_bytes(&self, bytes: usize) -> usize {
        let free = self.free_bytes();
        self.cap_shortfall_bytes(bytes).max(bytes.saturating_sub(free))
    }

    /// Ensure at least `min_free_bytes` are available under `min(driver_free, cap_remaining)`:
    /// always obeys `vram_cap_bytes` (`var-048`) and reclaims only the exact aligned shortfall
    /// needed (never bypassing the cap via raw NVML free memory alone).
    pub fn ensure_free_vram(&self, min_free_bytes: usize) -> Result<usize> {
        self.ensure_free_vram_on_stream_opt(min_free_bytes, None)
    }

    /// Stream-scoped variant of [`Self::ensure_free_vram`]: refuses with [`Error::CaptureMap`]
    /// ONLY if `stream` itself is capturing, allowing a non-capturing lane to ensure headroom
    /// while a sibling lane captures (`var-048`).
    pub fn ensure_free_vram_on_stream(&self, min_free_bytes: usize, stream: u64) -> Result<usize> {
        self.ensure_free_vram_on_stream_opt(min_free_bytes, Some(stream))
    }

    fn ensure_free_vram_on_stream_opt(
        &self,
        min_free_bytes: usize,
        stream: Option<u64>,
    ) -> Result<usize> {
        self.check_not_poisoned()?;
        let mut freed = self.trim_fast_on_stream_opt(stream)?;
        if min_free_bytes == 0 {
            return Ok(freed);
        }
        let free_now = self.free_bytes();
        if free_now >= min_free_bytes {
            return Ok(freed);
        }
        let raw_shortfall = self
            .cap_shortfall_bytes(min_free_bytes)
            .max(min_free_bytes.saturating_sub(free_now));
        let shortfall = align_up(raw_shortfall, self.granularity())?;
        let report = self.reclaim_on_stream_opt(shortfall, ReclaimProtect::NONE, stream)?;
        freed = freed.saturating_add(report.reclaimed_bytes);
        Ok(freed)
    }

    /// Raw live `(free_bytes, total_bytes)` reported by the backend (`cuMemGetInfo_v2`).
    pub fn raw_mem_info(&self) -> Result<(usize, usize)> {
        self.backend.mem_info()
    }

    /// Deterministically select one of the 4 execution regimes (`FullResident`,
    /// `DoubleBuffered`, `SingleBlock`, `TiledFallback`) against this manager's usable VRAM.
    pub fn select_regime(&self, mut input: RegimeInput) -> RegimeDecision {
        if input.usable_vram_bytes == 0 {
            input.usable_vram_bytes = self.usable_capacity_bytes();
        }
        select_regime_pure(input)
    }

    /// Register a [`ReclaimHook`] (cuDNN scratch, cuBLAS workspace, captured graphs, shared VAE
    /// cache, idle sidecar) and return an RAII [`HookGuard`].
    pub fn register_hook(&self, hook: Arc<dyn ReclaimHook>) -> HookGuard {
        self.hooks.register(hook)
    }

    /// Register a weak [`ReclaimHook`] that self-prunes when its owner drops.
    pub fn register_hook_weak(&self, hook: Weak<dyn ReclaimHook>, priority: HookPriority) -> u64 {
        self.hooks.register_weak(hook, priority)
    }

    /// What stays on the card when `owner_id` needs it: all that is mapped, less what is freed already and what the
    /// hooks of other owners would give back.
    pub fn bytes_in_use_for(&self, owner_id: Option<u64>) -> usize {
        let pool = self.persistent_stats();
        let freed = pool.idle_mapped_bytes.saturating_add(pool.pending_fence_bytes);
        self.tracked_resident_bytes()
            .saturating_sub(freed)
            .saturating_sub(self.hooks.reclaimable_bytes_beside(owner_id))
    }

    /// Create a scoped [`OwnerHandle`], which names one engine's hooks.
    pub fn register_owner(self: &Arc<Self>, label: &'static str) -> OwnerHandle {
        OwnerHandle {
            manager: Arc::clone(self),
            owner_id: next_id(),
            label,
        }
    }

    /// Enter per-stream CUDA Graph capture mode on `stream` (`var-048`):
    /// 1. Marks `stream` pending capture so no new VMM maps can begin on `stream`.
    /// 2. Waits for any in-flight replay or VMM map on `stream` to settle (`in_flight_maps[stream] == 0`),
    ///    closing the TOCTOU gap completely.
    /// 3. Marks ONLY `stream` capturing — sibling streams on the same GPU remain free to allocate
    ///    without [`Error::CaptureMap`].
    pub fn enter_capture(self: &Arc<Self>, stream: u64) -> Result<CaptureGuard> {
        struct PendingRollback<'a> {
            mgr: &'a GpuMemoryManager,
            stream: u64,
            armed: bool,
        }
        impl Drop for PendingRollback<'_> {
            fn drop(&mut self) {
                if self.armed {
                    let (lock, cv) = &self.mgr.capture_cv;
                    let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(cnt) = st.capture_pending_streams.get_mut(&self.stream) {
                        if *cnt <= 1 {
                            st.capture_pending_streams.remove(&self.stream);
                        } else {
                            *cnt -= 1;
                        }
                    }
                    cv.notify_all();
                }
            }
        }

        {
            let (lock, _) = &self.capture_cv;
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            *st.capture_pending_streams.entry(stream).or_insert(0) += 1;
        }
        let mut pending_guard = PendingRollback {
            mgr: self,
            stream,
            armed: true,
        };

        let (lock, cv) = &self.capture_cv;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        while st.replaying_streams.get(&stream).copied().unwrap_or(0) > 0
            || st.in_flight_maps.get(&stream).copied().unwrap_or(0) > 0
        {
            st = cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        if let Some(cnt) = st.capture_pending_streams.get_mut(&stream) {
            if *cnt <= 1 {
                st.capture_pending_streams.remove(&stream);
            } else {
                *cnt -= 1;
            }
        }
        pending_guard.armed = false;
        *st.capturing_streams.entry(stream).or_insert(0) += 1;
        cv.notify_all();
        drop(st);
        Ok(CaptureGuard {
            manager: Arc::clone(self),
            stream,
        })
    }

    /// Exit per-stream CUDA Graph capture mode on `stream` (called automatically by
    /// [`CaptureGuard::drop`]), flushing any capture-deferred `free_persistent` fences now that
    /// capture has ended.
    pub fn exit_capture(&self, stream: u64) {
        let (lock, cv) = &self.capture_cv;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(cnt) = st.capturing_streams.get_mut(&stream) {
            if *cnt <= 1 {
                st.capturing_streams.remove(&stream);
            } else {
                *cnt -= 1;
            }
        }
        cv.notify_all();
        drop(st);
        if self.has_deferred_persistent_frees.load(Ordering::Acquire) {
            let flush_err = {
                let mut mgr_st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                let err = mgr_st
                    .persistent
                    .flush_deferred_fences(&self.backend, |s| self.is_stream_capturing_live(s));
                self.has_deferred_persistent_frees
                    .store(mgr_st.persistent.has_deferred_frees(), Ordering::Release);
                err
            };
            if let Some(err) = flush_err {
                self.mark_poisoned(&err);
            }
        }
    }

    /// Enter per-stream CUDA Graph replay mode on `stream`: waits for any active or pending
    /// capture on `stream` to finish (sibling streams remain independent).
    pub fn enter_replay(self: &Arc<Self>, stream: u64) -> Result<ReplayGuard> {
        let (lock, cv) = &self.capture_cv;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        while st.capturing_streams.get(&stream).copied().unwrap_or(0) > 0
            || st
                .capture_pending_streams
                .get(&stream)
                .copied()
                .unwrap_or(0)
                > 0
        {
            st = cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        *st.replaying_streams.entry(stream).or_insert(0) += 1;
        drop(st);
        Ok(ReplayGuard {
            manager: Arc::clone(self),
            stream,
        })
    }

    // -----------------------------------------------------------------------
    // 2 MiB PersistentPool API (replaces legacy 16 MiB `working.rs`)
    // -----------------------------------------------------------------------

    fn trim_idle_locked(&self, st: &mut ManagerState, target: usize) -> (usize, Option<Error>) {
        st.persistent.trim_idle(&self.backend, target, |va, len| {
            self.is_va_range_nccl_pinned(va, len)
        })
    }

    fn poll_persistent_locked(
        &self,
        st: &mut ManagerState,
        excluded_streams: &HashSet<u64>,
    ) -> (usize, Option<Error>) {
        self.poll_persistent_up_to_locked(st, excluded_streams, usize::MAX)
    }

    fn poll_persistent_up_to_locked(
        &self,
        st: &mut ManagerState,
        excluded_streams: &HashSet<u64>,
        target: usize,
    ) -> (usize, Option<Error>) {
        let err = self.complete_persistent_locked(st, excluded_streams);
        if err.is_some() || self.is_poisoned() {
            return (0, err);
        }
        self.trim_idle_locked(st, target)
    }

    fn complete_persistent_locked(
        &self,
        st: &mut ManagerState,
        excluded_streams: &HashSet<u64>,
    ) -> Option<Error> {
        let res = st.persistent.poll_fences(
            &self.backend,
            excluded_streams,
            |s| self.is_stream_capturing_live(s),
            |va, len| self.is_va_range_nccl_pinned(va, len),
        );
        self.has_deferred_persistent_frees
            .store(st.persistent.has_deferred_frees(), Ordering::Release);
        res
    }

    /// Number of non-empty [`Self::alloc_persistent`] requests made on `stream` of this device,
    /// so an executor can prove nothing allocated on its streams between reserving and finishing
    /// a run, including allocations made inside library calls.
    pub fn persistent_allocations_on(&self, stream: u64) -> u64 {
        let counts = PERSISTENT_ALLOCS.lock().unwrap_or_else(|e| e.into_inner());
        counts
            .get(&(self.device_ordinal(), stream))
            .copied()
            .unwrap_or(0)
    }

    /// Allocate uninitialized storage. A retired address is never evidence of valid contents.
    /// The normal caller must initialize its new logical allocation before reading it.
    pub fn alloc_persistent(&self, bytes: usize, stream: u64) -> Result<u64> {
        self.alloc_persistent_to_grow(bytes, bytes, stream)
    }

    /// [`Self::alloc_persistent`] with addresses for `reserve_bytes`, so that
    /// [`Self::grow_persistent`] can later put memory behind them. Up to 1 MiB nothing is reserved:
    /// such an allocation shares its 2 MiB with others.
    pub fn alloc_persistent_to_grow(
        &self,
        bytes: usize,
        reserve_bytes: usize,
        stream: u64,
    ) -> Result<u64> {
        if bytes == 0 {
            return Ok(0);
        }
        *PERSISTENT_ALLOCS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry((self.device_ordinal(), stream))
            .or_insert(0) += 1;
        self.check_not_poisoned()?;
        if is_in_reclaim_hook() {
            return Err(Error::Invalid(
                "recursive varena allocation inside ReclaimHook is forbidden",
            ));
        }
        let try_reuse = |st: &mut ManagerState, allow_idle| {
            // Already charged to persistent_mapped_bytes. Check for a shrunken ceiling,
            // including reservations and external charges, without recursively locking state.
            if self.total_accounted_bytes() > self.effective_ceiling_for_cap(st.vram_cap_bytes) {
                return None;
            }
            st.persistent
                .try_alloc_mapped(bytes, reserve_bytes, allow_idle, |va, len| {
                    self.is_va_range_nccl_pinned(va, len)
                })
        };
        let phys_bytes = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let allow_idle = !self.is_stream_capturing(stream);
            if let Some(ptr) = try_reuse(&mut st, allow_idle) {
                return Ok(ptr);
            }
            st.persistent.physical_bytes_for_new(bytes)?
        };
        if self.is_stream_capturing(stream) {
            return Err(Error::CaptureMap {
                requested_bytes: phys_bytes,
            });
        }

        // Coordinate with `enter_capture(stream)` to close any TOCTOU window (`var-048`).
        let _vmm_guard = self.begin_stream_vmm_op(stream, phys_bytes)?;

        // Poll on a miss, then try the completed mappings before returning them to CUDA.
        // On a hit the pool can only shrink or stay flat. Never grow it while holding
        // unused mappings for other shapes. Explicit reclaim and flush always trim.
        {
            let excluded = self.capturing_stream_set();
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let fence_err = self.complete_persistent_locked(&mut st, &excluded);
            if let Some(err) = fence_err {
                drop(st);
                self.mark_poisoned(&err);
                return Err(err);
            }
            if self.is_poisoned() {
                drop(st);
                self.check_not_poisoned()?;
                return Err(Error::Poisoned("sticky GPU memory manager fault".into()));
            }
            if let Some(ptr) = try_reuse(&mut st, true) {
                return Ok(ptr);
            }
            let (freed, trim_err) = self.trim_idle_locked(&mut st, usize::MAX);
            self.account_persistent_sub(freed);
            if let Some(err) = trim_err {
                drop(st);
                self.mark_poisoned(&err);
                return Err(err);
            }
        }

        // Reserve the ENTIRE multi-slab physical delta atomically upfront against `--vram-cap`
        // + committed + pending + external VRAM bytes so multi-page or concurrent allocations can
        // NEVER exceed the device-wide cap (`var-046`, `var-048`).
        let mut reservation = self.reserve_vram_with_reclaim_on_stream(
            phys_bytes,
            ReclaimProtect::NONE,
            Some(stream),
        )?;
        let gran = self.backend.granularity();

        if phys_bytes == gran && bytes <= 1024 * 1024 {
            let handle = reservation.allocate_physical_slab(gran, ReclaimProtect::NONE)?;
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            match st
                .persistent
                .install_small_slab_and_alloc(&self.backend, bytes, handle)
            {
                Ok(ptr) => {
                    reservation.commit_to_persistent(gran);
                    Ok(ptr)
                }
                Err(err) => {
                    drop(st);
                    let _ = self.backend.release_physical(handle);
                    Err(err)
                }
            }
        } else {
            let handle = reservation.allocate_physical_slab(phys_bytes, ReclaimProtect::NONE)?;
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            match st
                .persistent
                .install_large_alloc(&self.backend, bytes, reserve_bytes, phys_bytes, handle)
            {
                Ok(ptr) => {
                    reservation.commit_to_persistent(phys_bytes);
                    Ok(ptr)
                }
                Err(err) => {
                    drop(st);
                    let _ = self.backend.release_physical(handle);
                    Err(err)
                }
            }
        }
    }

    /// Makes the live allocation at `ptr` hold `bytes` without moving it, and says whether it could.
    /// What was in it stays; the rest is uninitialized. Work that runs on it isn't waited for.
    pub fn grow_persistent(&self, ptr: u64, bytes: usize, stream: u64) -> Result<bool> {
        let lock = || self.state.lock().unwrap_or_else(|e| e.into_inner());
        let more = match lock().persistent.grow(ptr, bytes)? {
            Growth::Done => return Ok(true),
            Growth::Move => return Ok(false),
            Growth::Map(more) => more,
        };
        *PERSISTENT_ALLOCS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry((self.device_ordinal(), stream))
            .or_insert(0) += 1;
        let _vmm_guard = self.begin_stream_vmm_op(stream, more)?;
        let mut reservation =
            self.reserve_vram_with_reclaim_on_stream(more, ReclaimProtect::NONE, Some(stream))?;
        let handle = reservation.allocate_physical_slab(more, ReclaimProtect::NONE)?;
        let mut st = lock();
        match st.persistent.extend_large(&self.backend, ptr, handle, more) {
            Ok(()) => reservation.commit_to_persistent(more),
            Err(err) => {
                drop(st);
                let _ = self.backend.release_physical(handle);
                return Err(err);
            }
        }
        Ok(st.persistent.grow(ptr, bytes)? == Growth::Done)
    }

    /// Record an additional consumer stream on a live persistent allocation.
    pub fn record_stream_persistent(&self, ptr: u64, stream: u64) -> Result<()> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.persistent.record_stream(ptr, stream)
    }

    /// Stream-fenced free for a persistent allocation (`drop_on_stream`).
    ///
    /// If `stream` (or any extra recorded stream) is currently undergoing CUDA Graph capture,
    /// defers event recording cleanly until capture ends (avoiding `CUDA_ERROR_CAPTURED_EVENT`
    /// and never poisoning the manager).
    ///
    /// Refuses with [`Error::NcclPinned`] if the allocation overlaps an NCCL-registered range.
    /// If recording the completion fence fails with a sticky CUDA fault, the allocation is
    /// quarantined, this manager is marked poisoned, and the original CUDA error is propagated.
    pub fn free_persistent(&self, ptr: u64, stream: u64) -> Result<()> {
        let res = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let r = st.persistent.drop_on_stream(
                &self.backend,
                ptr,
                stream,
                |s| self.is_stream_capturing_live(s),
                |va, len| self.is_va_range_nccl_pinned(va, len),
            );
            if st.persistent.has_deferred_frees() {
                self.has_deferred_persistent_frees
                    .store(true, Ordering::Release);
            }
            r
        };
        if let Err(ref err) = res {
            self.mark_poisoned(err);
        }
        res
    }

    /// Snapshot of [`PersistentPool`] statistics.
    pub fn persistent_stats(&self) -> PersistentPoolStats {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .persistent
            .stats()
    }

    // -----------------------------------------------------------------------
    // Atomic VRAM reservation transaction + ONE cost-ordered 3-rung `reclaim()` ladder
    // -----------------------------------------------------------------------

    /// Atomically reserve `bytes` of physical VRAM capacity against committed VMM + pending +
    /// external VRAM bytes without invoking `reclaim()`. Checks shared-GPU foreign-process
    /// pressure before failing (`var-048`).
    pub(crate) fn try_reserve_vram_no_reclaim_on_stream(
        &self,
        bytes: usize,
        stream: Option<u64>,
    ) -> Result<VramReservation<'_>> {
        self.check_not_poisoned()?;
        if self.is_capturing_for_stream_opt(stream) {
            return Err(Error::CaptureMap {
                requested_bytes: bytes,
            });
        }
        if bytes == 0 {
            return Ok(VramReservation {
                manager: self,
                remaining_bytes: 0,
                stream,
            });
        }
        let cap_remaining = {
            let _guard = self.reserve_lock.lock().unwrap_or_else(|e| e.into_inner());
            let usable = self.usable_capacity_bytes();
            let used = self.tracked_resident_bytes();
            let cap_remaining = usable.saturating_sub(used);
            if bytes > cap_remaining {
                return Err(Error::Exhausted {
                    requested_bytes: bytes,
                    available_bytes: cap_remaining,
                });
            }
            self.pending_reserved_bytes
                .fetch_add(bytes, Ordering::AcqRel);
            cap_remaining
        };
        let reservation = VramReservation {
            manager: self,
            remaining_bytes: bytes,
            stream,
        };
        // Check shared-GPU driver free / NVML strictly OUTSIDE `reserve_lock`.
        // Dropping `reservation` on `Err(fp_err)` automatically rolls back `pending_reserved_bytes`.
        if self.is_shared()
            && let Some(fp_err) = self.check_foreign_pressure(bytes, cap_remaining, bytes)
        {
            return Err(fp_err);
        }
        Ok(reservation)
    }

    /// Atomically reserve `bytes` of physical VRAM capacity, running the protected cost-ordered
    /// `reclaim()` ladder for the exact shortfall whenever local cap headroom OR shared-GPU
    /// driver free memory is insufficient (reclaiming own idle memory FIRST before surfacing
    /// [`Error::ForeignMemoryPressure`]).
    ///
    /// The live device ceiling is read again (`refresh_device_ceiling`) before anything is
    /// reclaimed, so that memory another process gave back is used first.
    pub(crate) fn reserve_vram_with_reclaim_on_stream(
        &self,
        bytes: usize,
        protect: ReclaimProtect,
        stream: Option<u64>,
    ) -> Result<VramReservation<'_>> {
        self.check_not_poisoned()?;
        if self.is_capturing_for_stream_opt(stream) {
            return Err(Error::CaptureMap {
                requested_bytes: bytes,
            });
        }
        if is_in_reclaim_hook() {
            return Err(Error::Invalid(
                "recursive varena allocation inside ReclaimHook is forbidden",
            ));
        }
        let shortfall_for = |err: &Error| -> usize {
            let delta = match err {
                Error::Exhausted {
                    requested_bytes,
                    available_bytes,
                } => self
                    .cap_shortfall_bytes(bytes)
                    .max(requested_bytes.saturating_sub(*available_bytes)),
                Error::ForeignMemoryPressure {
                    requested_bytes,
                    available_driver_bytes,
                    ..
                } => requested_bytes.saturating_sub(*available_driver_bytes),
                _ => bytes,
            };
            if delta > 0 {
                align_up(delta, self.granularity()).unwrap_or(delta)
            } else {
                bytes
            }
        };
        const MAX_RECLAIM_PASSES: usize = 4;
        let mut last_err = match self.try_reserve_vram_no_reclaim_on_stream(bytes, stream) {
            Ok(res) => return Ok(res),
            Err(err) if err.is_oom() => {
                // Refresh live `unaccounted_external_bytes` strictly outside `reserve_lock`
                // BEFORE evicting anything: recovers VRAM freed by external sidecars/caches
                // without giving back anything of our own.
                self.refresh_device_ceiling();
                match self.try_reserve_vram_no_reclaim_on_stream(bytes, stream) {
                    Ok(res) => return Ok(res),
                    Err(err2) if err2.is_oom() || err2.is_foreign_pressure() => err2,
                    Err(err2) => return Err(err2),
                }
            }
            Err(err) if err.is_foreign_pressure() => err,
            Err(err) => return Err(err),
        };
        let mut resident_before = self.tracked_resident_bytes();
        let mut usable_before = self.usable_capacity_bytes();
        let mut foreign_reclaim_passes = 0usize;
        for _ in 0..MAX_RECLAIM_PASSES {
            if last_err.is_foreign_pressure() {
                if foreign_reclaim_passes >= 1 {
                    return Err(last_err);
                }
                foreign_reclaim_passes += 1;
            }
            let resident_peak = resident_before.max(self.tracked_resident_bytes());
            let usable_floor = usable_before.min(self.usable_capacity_bytes());
            let shortfall = shortfall_for(&last_err);
            let rep = self.reclaim_on_stream_opt(shortfall, protect, stream)?;
            let resident_after = self.tracked_resident_bytes();
            let usable_after = self.usable_capacity_bytes();
            let made_progress = rep.reclaimed_bytes > 0
                || resident_after < resident_peak
                || usable_after > usable_floor;
            if !made_progress {
                return Err(last_err);
            }
            resident_before = resident_after;
            usable_before = usable_after;
            match self.try_reserve_vram_no_reclaim_on_stream(bytes, stream) {
                Ok(res) => return Ok(res),
                Err(err) if err.is_oom() || err.is_foreign_pressure() => last_err = err,
                Err(err) => return Err(err),
            }
        }
        Err(last_err)
    }

    /// Run `f()`; if it fails with an OOM error, run [`Self::reclaim`] for
    /// `requested_bytes` and retry once. Foreign-process pressure (`ForeignMemoryPressure`) is
    /// NOT treated as OOM and propagates immediately as a typed wait signal.
    pub fn acquire_with_reclaim<T>(
        &self,
        requested_bytes: usize,
        f: impl FnMut() -> Result<T>,
    ) -> Result<T> {
        self.acquire_with_reclaim_on_stream_opt(requested_bytes, None, f)
    }

    /// Stream-scoped variant of [`Self::acquire_with_reclaim`]: refuses with [`Error::CaptureMap`]
    /// ONLY if `stream` itself is capturing, allowing a non-capturing lane's retry reclaim to
    /// succeed while a sibling lane is capturing (`var-048`).
    pub fn acquire_with_reclaim_on_stream<T>(
        &self,
        requested_bytes: usize,
        stream: u64,
        f: impl FnMut() -> Result<T>,
    ) -> Result<T> {
        self.acquire_with_reclaim_on_stream_opt(requested_bytes, Some(stream), f)
    }

    fn acquire_with_reclaim_on_stream_opt<T>(
        &self,
        requested_bytes: usize,
        stream: Option<u64>,
        mut f: impl FnMut() -> Result<T>,
    ) -> Result<T> {
        self.check_not_poisoned()?;
        match f() {
            Ok(val) => Ok(val),
            Err(err) if err.is_oom() => {
                let report =
                    self.reclaim_on_stream_opt(requested_bytes, ReclaimProtect::NONE, stream)?;
                if report.reclaimed_bytes == 0 && self.is_capturing_for_stream_opt(stream) {
                    return Err(Error::CaptureMap { requested_bytes });
                }
                f()
            }
            Err(err) => Err(err),
        }
    }

    /// Run **Rung 1 only** (`<1 ms`, zero-sync, zero device stall, zero warm-cache drop):
    /// poll already-completed `PersistentPool` events + unmap empty 2 MiB slabs + invoke
    /// `HookPriority::ZeroCost` hooks off-lock.
    pub fn trim_fast(&self) -> Result<usize> {
        self.trim_fast_on_stream_opt(None)
    }

    /// Stream-scoped variant of [`Self::trim_fast`]: refuses with [`Error::CaptureMap`] ONLY if
    /// `stream` itself is capturing; while a sibling stream captures, skips capturing streams'
    /// pending events and reclaims completed slabs on non-capturing streams (`var-048`).
    pub fn trim_fast_on_stream(&self, stream: u64) -> Result<usize> {
        self.trim_fast_on_stream_opt(Some(stream))
    }

    fn trim_fast_on_stream_opt(&self, stream: Option<u64>) -> Result<usize> {
        self.check_not_poisoned()?;
        if self.is_capturing_for_stream_opt(stream) {
            return Err(Error::CaptureMap { requested_bytes: 0 });
        }
        if is_in_reclaim_hook() {
            return Err(Error::Invalid(
                "recursive varena trim_fast inside ReclaimHook is forbidden",
            ));
        }
        let _vmm_guard = stream
            .map(|s| self.begin_stream_vmm_op(s, 0))
            .transpose()?;
        let excluded = self.capturing_stream_set();
        let freed = self.run_rung1(usize::MAX, ReclaimProtect::NONE, &excluded)?;
        if freed > 0 {
            self.reclaimed_bytes
                .fetch_add(freed as u64, Ordering::Relaxed);
        }
        Ok(freed)
    }

    /// Wait directly on pending stream-fenced `PersistentPool` retirements strictly off-lock and
    /// unmap their completed slabs WITHOUT running Rung 2's warm-cache hooks (preserving sibling
    /// models' LoRA caches, cuDNN workspaces, and VAE caches).
    ///
    /// Never calls `ctx_synchronize()`. Any fence error permanently quarantines the affected slab,
    /// poisons the manager, and propagates `Err(...)` (`var-045`).
    pub fn sync_pending_persistent_fences(&self) -> Result<usize> {
        self.check_not_poisoned()?;
        if self.is_capturing_for_stream_opt(None) {
            return Err(Error::CaptureMap { requested_bytes: 0 });
        }
        if is_in_reclaim_hook() {
            return Err(Error::Invalid(
                "recursive varena sync_pending_persistent_fences inside ReclaimHook is forbidden",
            ));
        }
        let excluded_streams = self.capturing_stream_set();
        let (mut freed, poll_err) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let (pool_freed, err) = self.poll_persistent_locked(&mut st, &excluded_streams);
            if pool_freed > 0 {
                self.account_persistent_sub(pool_freed);
            }
            (pool_freed, err)
        };
        if let Some(err) = poll_err {
            self.mark_poisoned(&err);
            return Err(err);
        }
        let synced = self.sync_pending_persistent_off_lock(usize::MAX, &excluded_streams)?;
        freed = freed.saturating_add(synced);
        if freed > 0 {
            self.reclaimed_bytes
                .fetch_add(freed as u64, Ordering::Relaxed);
        }
        Ok(freed)
    }

    /// **ONE cost-ordered 3-rung `reclaim()` ladder** for `target_bytes`:
    /// - **Rung 1**: non-blocking poll of already-completed `PersistentPool` slabs +
    ///   `HookPriority::ZeroCost` hooks (`cuDeviceGraphMemTrim`). Zero `ctx_synchronize()`, zero
    ///   LoRA/cuDNN drop.
    /// - **Rung 2**: `HookPriority::WarmCache` hooks (LoRA cache / cuDNN / VAE), one owner after
    ///   the other until `target_bytes` are back.
    /// - **Rung 3**: last resort — sync individual pending fences of retired allocations off-lock
    ///   (quarantining on error per `var-045`/`var-046`), then `HookPriority::LastResort` hooks.
    ///   Never calls `ctx_synchronize()`.
    pub fn reclaim(&self, target_bytes: usize) -> Result<ReclaimReport> {
        self.reclaim_with_protect(target_bytes, ReclaimProtect::NONE)
    }

    /// Run the `reclaim()` ladder while explicitly excluding `protect`.
    pub fn reclaim_with_protect(
        &self,
        target_bytes: usize,
        protect: ReclaimProtect,
    ) -> Result<ReclaimReport> {
        self.reclaim_on_stream_opt(target_bytes, protect, None)
    }

    /// Stream-scoped `reclaim()` (`var-048`): refuses with [`Error::CaptureMap`] ONLY if `stream`
    /// itself is capturing. If a sibling stream is capturing, skips its pending events while
    /// reclaiming idle slabs for `stream`.
    pub fn reclaim_on_stream(
        &self,
        target_bytes: usize,
        stream: u64,
        protect: ReclaimProtect,
    ) -> Result<ReclaimReport> {
        self.reclaim_on_stream_opt(target_bytes, protect, Some(stream))
    }

    pub(crate) fn reclaim_on_stream_opt(
        &self,
        target_bytes: usize,
        protect: ReclaimProtect,
        stream: Option<u64>,
    ) -> Result<ReclaimReport> {
        self.check_not_poisoned()?;
        if self.is_capturing_for_stream_opt(stream) {
            return Err(Error::CaptureMap {
                requested_bytes: target_bytes,
            });
        }
        if is_in_reclaim_hook() {
            return Err(Error::Invalid(
                "recursive varena reclaim inside ReclaimHook is forbidden",
            ));
        }
        let mut report = ReclaimReport {
            requested_bytes: target_bytes,
            ..Default::default()
        };
        if target_bytes == 0 {
            return Ok(report);
        }
        let excluded_streams = self.capturing_stream_set();

        // ------------------------------------------------------------------
        // Rung 1 (ZeroCost, zero-sync, zero device stall):
        //   - poll completed PersistentPool events + unmap empty 2 MiB slabs
        //   - HookPriority::ZeroCost hooks strictly OFF-LOCK (e.g. cuDeviceGraphMemTrim)
        // ------------------------------------------------------------------
        report.rung_reached = 1;
        report.rung1_bytes = self.run_rung1(target_bytes, protect, &excluded_streams)?;
        report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(report.rung1_bytes);
        if report.reclaimed_bytes >= target_bytes {
            self.reclaimed_bytes
                .fetch_add(report.reclaimed_bytes as u64, Ordering::Relaxed);
            return Ok(report);
        }

        // ------------------------------------------------------------------
        // Rung 2 (what warm owners keep):
        //   - invoke HookPriority::WarmCache hooks strictly OFF-LOCK (LoRA cache / cuDNN / VAE)
        //   - non-blocking poll of any PersistentPool frees released by WarmCache hooks
        // ------------------------------------------------------------------
        report.rung_reached = 2;
        let rem2 = target_bytes.saturating_sub(report.reclaimed_bytes);
        let mut warm = self.hooks.snapshot(HookPriority::WarmCache);
        warm.retain(|h| !is_hook_owner_protected(h.owner_id(), protect));
        warm.reverse();
        let remaining = if target_bytes == usize::MAX {
            target_bytes
        } else {
            rem2
        };
        report.rung2_bytes =
            self.reclaim_warm_owners(&mut warm, remaining, &excluded_streams, false)?;
        report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(report.rung2_bytes);
        if report.reclaimed_bytes >= target_bytes {
            self.reclaimed_bytes
                .fetch_add(report.reclaimed_bytes as u64, Ordering::Relaxed);
            return Ok(report);
        }

        // ------------------------------------------------------------------
        // Rung 3 (last resort, NEVER `ctx_synchronize()`):
        //   - sync ONLY individual pending fences of reclaimable PersistentPool slabs strictly
        //     OFF-LOCK (propagating fence errors -> quarantine!)
        //   - invoke HookPriority::LastResort hooks strictly OFF-LOCK
        // ------------------------------------------------------------------
        report.rung_reached = 3;
        let rem3 = target_bytes.saturating_sub(report.reclaimed_bytes);
        report.rung3_bytes = self.run_rung3_fence_waits_and_last_resort(
            rem3,
            &mut warm,
            target_bytes == usize::MAX,
            protect,
            &excluded_streams,
        )?;
        report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(report.rung3_bytes);

        if report.reclaimed_bytes > 0 {
            self.reclaimed_bytes
                .fetch_add(report.reclaimed_bytes as u64, Ordering::Relaxed);
        }
        Ok(report)
    }

    fn run_rung1(
        &self,
        target_bytes: usize,
        protect: ReclaimProtect,
        excluded_streams: &HashSet<u64>,
    ) -> Result<usize> {
        let (mut freed, err) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let (pool_freed, pool_err) =
                self.poll_persistent_up_to_locked(&mut st, excluded_streams, target_bytes);
            if pool_freed > 0 {
                self.account_persistent_sub(pool_freed);
            }
            (pool_freed, pool_err)
        };
        if let Some(err) = err {
            self.mark_poisoned(&err);
            return Err(err);
        }

        if freed < target_bytes {
            let rem = target_bytes.saturating_sub(freed);
            let hook_freed = self.run_hooks_off_lock(HookPriority::ZeroCost, rem, protect);
            freed = freed.saturating_add(hook_freed);
            if hook_freed > 0 {
                self.refresh_device_ceiling();
            }
        }
        Ok(freed)
    }

    // A warm owner releases logical buffers. Only the manager can tell whether
    // that actually emptied a slab. Retry while the owner's estimate decreases.
    // Retain the cursor over the transition from polling to off-lock waits.
    fn reclaim_warm_owners(
        &self,
        hooks: &mut Vec<Arc<dyn ReclaimHook>>,
        target: usize,
        excluded: &HashSet<u64>,
        allow_wait: bool,
    ) -> Result<usize> {
        let mut freed = 0usize;
        while freed < target {
            let Some(hook) = hooks.pop() else { break };
            let request = if target == usize::MAX {
                target
            } else {
                target - freed
            };
            let watermark = {
                let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                st.persistent.next_pending_id()
            };
            let before = hook.reclaimable_bytes();
            let direct = {
                let _hook_scope = ReclaimHookScopeGuard::enter();
                hook.reclaim(request)
            };
            if direct > 0 {
                self.refresh_device_ceiling();
                freed = freed.saturating_add(direct);
            }
            let (confirmed, err, waiting) = {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                let poll_target = if target == usize::MAX {
                    usize::MAX
                } else {
                    target.saturating_sub(freed)
                };
                let (n, err) = self.poll_persistent_up_to_locked(&mut st, excluded, poll_target);
                let waiting = st.persistent.has_waitable_pending_since(
                    watermark,
                    excluded,
                    |va, len| self.is_va_range_nccl_pinned(va, len),
                );
                (n, err, waiting)
            };
            if confirmed > 0 {
                self.account_persistent_sub(confirmed);
                freed = freed.saturating_add(confirmed);
            }
            if let Some(err) = err {
                self.mark_poisoned(&err);
                return Err(err);
            }
            if freed >= target {
                break;
            }
            let after = hook.reclaimable_bytes();
            if after > 0 && after < before {
                hooks.push(hook);
            }
            // Never suppress another victim just because some pending buffers
            // have a large logical size. Wait in rung 3, then check real credit.
            if waiting {
                if !allow_wait {
                    break;
                }
                let wait_target = if target == usize::MAX {
                    usize::MAX
                } else {
                    target - freed
                };
                let n = self.sync_pending_persistent_off_lock(wait_target, excluded)?;
                freed = freed.saturating_add(n);
            }
        }
        Ok(freed)
    }

    fn sync_pending_persistent_off_lock(
        &self,
        target_bytes: usize,
        excluded_streams: &HashSet<u64>,
    ) -> Result<usize> {
        let mut total_freed = 0usize;
        let mut attempted_ids: HashSet<u64> = HashSet::new();

        while total_freed < target_bytes {
            let rem = if target_bytes == usize::MAX {
                usize::MAX
            } else {
                target_bytes - total_freed
            };
            let mut first_err: Option<Error> = None;

            // Step A (under lock): select pending PersistentPool retirements up to `rem`
            // (excluding capturing streams, NCCL-pinned VA ranges, and already-attempted IDs)
            // and mark every selected retirement with `waiters_in_flight += 1` BEFORE releasing
            // the lock. `PersistentWaitGuard` guarantees unwind safety: if dropped without
            // reconciling, it marks affected retirements failed, quarantines them permanently,
            // and poisons the manager without leaking `waiters_in_flight`.
            let wait_guard =
                PersistentWaitGuard::begin(self, rem, excluded_streams, &attempted_ids);
            if wait_guard.entries.is_empty() {
                break;
            }
            for entry in &wait_guard.entries {
                attempted_ids.insert(entry.pending_id);
            }

            // Step B (STRICTLY OFF-LOCK): sync each selected retirement's events while holding
            // `Arc<TrackedEvent>` so concurrent polls cannot destroy a handle mid-sync and cannot
            // finalize/unmap while `waiters_in_flight > 0`. Never calls `ctx_synchronize()` and
            // never ignores sync errors (`var-045`).
            let mut synced_ids: HashSet<u64> = HashSet::new();
            let mut failed_ids: HashSet<u64> = HashSet::new();

            for entry in &wait_guard.entries {
                let mut entry_failed = false;
                for ev in &entry.events {
                    if let Err(err) = ev.sync() {
                        entry_failed = true;
                        self.mark_poisoned(&err);
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                        break;
                    }
                }
                if entry_failed {
                    failed_ids.insert(entry.pending_id);
                } else {
                    synced_ids.insert(entry.pending_id);
                }
            }

            let (pool_freed, finish_err) = wait_guard.reconcile(&synced_ids, &failed_ids);
            if pool_freed > 0 {
                self.account_persistent_sub(pool_freed);
                total_freed = total_freed.saturating_add(pool_freed);
            }
            if let Some(err) = finish_err {
                self.mark_poisoned(&err);
                if first_err.is_none() {
                    first_err = Some(err);
                }
            }

            if let Some(err) = first_err {
                return Err(err);
            }
            if target_bytes == usize::MAX {
                break;
            }
        }
        Ok(total_freed)
    }

    fn run_rung3_fence_waits_and_last_resort(
        &self,
        target_bytes: usize,
        warm: &mut Vec<Arc<dyn ReclaimHook>>,
        full: bool,
        protect: ReclaimProtect,
        excluded_streams: &HashSet<u64>,
    ) -> Result<usize> {
        let mut freed = self.sync_pending_persistent_off_lock(target_bytes, excluded_streams)?;
        if freed < target_bytes && !warm.is_empty() {
            let remaining = if full {
                usize::MAX
            } else {
                target_bytes - freed
            };
            let n = self.reclaim_warm_owners(warm, remaining, excluded_streams, true)?;
            freed = freed.saturating_add(n);
        }

        // STRICTLY OFF-LOCK: invoke HookPriority::LastResort hooks if still short.
        if freed < target_bytes {
            let rem = target_bytes.saturating_sub(freed);
            let hook_freed = self.run_hooks_off_lock(HookPriority::LastResort, rem, protect);
            freed = freed.saturating_add(hook_freed);
            if hook_freed > 0 {
                self.refresh_device_ceiling();
            }

            let (pool_freed, pool_err) = {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                self.poll_persistent_up_to_locked(
                    &mut st,
                    excluded_streams,
                    target_bytes.saturating_sub(freed),
                )
            };
            if pool_freed > 0 {
                self.account_persistent_sub(pool_freed);
                freed = freed.saturating_add(pool_freed);
            }
            if let Some(err) = pool_err {
                self.mark_poisoned(&err);
                return Err(err);
            }
        }

        Ok(freed)
    }

    fn run_hooks_off_lock(
        &self,
        priority: HookPriority,
        target_bytes: usize,
        protect: ReclaimProtect,
    ) -> usize {
        if target_bytes == 0 {
            return 0;
        }
        let hooks = self.hooks.snapshot(priority);
        let mut freed = 0usize;
        let _hook_scope = ReclaimHookScopeGuard::enter();
        for hook in hooks {
            if freed >= target_bytes {
                break;
            }
            if is_hook_owner_protected(hook.owner_id(), protect) {
                continue;
            }
            let rem = target_bytes.saturating_sub(freed);
            let n = hook.reclaim(rem);
            freed = freed.saturating_add(n);
        }
        freed
    }

    /// Point-in-time statistics snapshot.
    pub fn stats(&self) -> Stats {
        let (persistent_mapped, vram_cap) = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            (st.persistent.mapped_bytes(), st.vram_cap_bytes)
        };
        let free = self.free_bytes();
        let usable = self.usable_capacity_bytes();
        Stats {
            device: self.backend.device_ordinal(),
            granularity: self.backend.granularity(),
            nvml_free_at_open_bytes: self.backend.nvml_free_at_open(),
            measured_ctx_overhead_bytes: self.backend.measured_ctx_overhead(),
            baseline_overhead_bytes: self.baseline_overhead_bytes(),
            physical_reserve_bytes: self.safety_slack_bytes(),
            external_vram_bytes: self.external_vram_bytes(),
            vram_cap_bytes: vram_cap,
            usable_capacity_bytes: usable,
            persistent_mapped_bytes: persistent_mapped,
            resident_bytes: persistent_mapped,
            free_bytes: free,
            reclaimed_bytes: self.reclaimed_bytes.load(Ordering::Relaxed),
            poisoned: self.poisoned.load(Ordering::Acquire),
        }
    }

    /// Run `op` at the fastest granularity that fits live VRAM, stepping down reactively on local
    /// OOM after reclaiming ONLY the exact shortfall bytes (rounded up to 2 MiB chunk size, NEVER
    /// `usize::MAX`, so other resident models stay intact, `var-048`). Foreign-process pressure
    /// (`Error::ForeignMemoryPressure`) propagates immediately as a typed wait signal without
    /// stepping down or evicting local models.
    pub fn run_adaptive<Op: AdaptiveOp>(
        &self,
        owner: &OwnerHandle,
        stream: u64,
        op: &mut Op,
    ) -> Result<Op::Output> {
        let site_key = op.site_key();
        let epoch = self.room_epoch();
        let headroom = self.free_bytes();
        let mut level = self
            .adaptive_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get::<Op::Level>(&site_key, epoch, headroom)
            .unwrap_or_else(|| op.max_level());

        loop {
            let mut scope = owner.working_scope(stream);
            match op.execute(level, &mut scope) {
                Ok(out) => {
                    if level < op.max_level() {
                        self.adaptive_cache
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .set(&site_key, self.room_epoch(), self.free_bytes(), level);
                    }
                    return Ok(out);
                }
                Err(err) if err.is_oom() => {
                    drop(scope);
                    let Some(next) = op.step_down(level) else {
                        return Err(err);
                    };
                    if next >= level {
                        return Err(Error::Invalid(
                            "AdaptiveOp::step_down must strictly decrease level",
                        ));
                    }
                    let gran = self.granularity();
                    let next_est = op.estimated_bytes(next);
                    let current_free = self.free_bytes();
                    let raw_shortfall = if next_est > 0 {
                        next_est.saturating_sub(current_free)
                    } else {
                        match &err {
                            Error::Exhausted {
                                requested_bytes,
                                available_bytes,
                            } => requested_bytes.saturating_sub(*available_bytes),
                            Error::InsufficientPhysicalVram {
                                required_bytes,
                                available_bytes,
                            } => required_bytes.saturating_sub(*available_bytes),
                            Error::OutOfMemory { requested_bytes } if *requested_bytes > 0 => {
                                requested_bytes.saturating_sub(current_free).max(gran)
                            }
                            _ => gran,
                        }
                    };
                    if raw_shortfall > 0 {
                        let shortfall_bytes =
                            align_up(raw_shortfall, gran).unwrap_or(raw_shortfall);
                        let _ = self.reclaim_on_stream(
                            shortfall_bytes,
                            stream,
                            ReclaimProtect::NONE,
                        );
                    } else {
                        let _ = self.trim_fast_on_stream(stream);
                    }
                    level = next;
                }
                Err(err) => return Err(err),
            }
        }
    }

    /// For tests: verify whether `self.state` Mutex is currently unlocked (non-blocking `try_lock`).
    #[cfg(test)]
    pub(crate) fn state_is_unlocked(&self) -> bool {
        self.state.try_lock().is_ok()
    }

    /// For tests: verify whether `self.reserve_lock` is currently unlocked (non-blocking `try_lock`).
    #[cfg(test)]
    pub(crate) fn reserve_lock_is_unlocked(&self) -> bool {
        self.reserve_lock.try_lock().is_ok()
    }
}

impl Drop for GpuMemoryManager {
    fn drop(&mut self) {
        // Standalone managers can go away before their backend. Release idle mappings
        // and only the retirements already safe to release, without waiting on a stream.
        if !self.is_poisoned() {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let _ = self.poll_persistent_locked(&mut st, &HashSet::new());
        }
    }
}

/// RAII capture guard returned by [`GpuMemoryManager::enter_capture`].
#[must_use = "dropping CaptureGuard immediately exits capture mode on this stream"]
pub struct CaptureGuard {
    manager: Arc<GpuMemoryManager>,
    stream: u64,
}

impl CaptureGuard {
    /// Raw CUDA stream handle guarded by this capture scope.
    #[inline]
    pub fn stream(&self) -> u64 {
        self.stream
    }
}

impl Drop for CaptureGuard {
    fn drop(&mut self) {
        self.manager.exit_capture(self.stream);
    }
}

/// RAII replay guard returned by [`GpuMemoryManager::enter_replay`].
#[must_use = "dropping ReplayGuard immediately exits replay mode on this stream"]
pub struct ReplayGuard {
    manager: Arc<GpuMemoryManager>,
    stream: u64,
}

impl ReplayGuard {
    /// Raw CUDA stream handle guarded by this replay scope.
    #[inline]
    pub fn stream(&self) -> u64 {
        self.stream
    }
}

impl Drop for ReplayGuard {
    fn drop(&mut self) {
        let (lock, cv) = &self.manager.capture_cv;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(cnt) = st.replaying_streams.get_mut(&self.stream) {
            if *cnt <= 1 {
                st.replaying_streams.remove(&self.stream);
            } else {
                *cnt -= 1;
            }
        }
        cv.notify_all();
    }
}

/// Scoped ownership domain on a [`GpuMemoryManager`].
pub struct OwnerHandle {
    manager: Arc<GpuMemoryManager>,
    owner_id: u64,
    label: &'static str,
}

impl OwnerHandle {
    #[inline]
    pub fn id(&self) -> u64 {
        self.owner_id
    }

    #[inline]
    pub fn label(&self) -> &'static str {
        self.label
    }

    #[inline]
    pub fn manager(&self) -> &Arc<GpuMemoryManager> {
        &self.manager
    }

    /// Open a lexical working scope bound to `stream`.
    pub fn working_scope(&self, stream: u64) -> WorkingScope<'_> {
        WorkingScope {
            owner: self,
            stream,
        }
    }

    /// Push a thread-local [`ReclaimProtectGuard`] excluding this owner's `ReclaimHook`s from
    /// any `reclaim()` triggered on the current thread while held.
    pub fn protect_reclaim(&self) -> ReclaimProtectGuard {
        ReclaimProtectGuard::push(ReclaimProtect::NONE.with_hook_owner(self.owner_id))
    }
}

/// Lexical working scope handed to [`AdaptiveOp::execute`].
pub struct WorkingScope<'a> {
    owner: &'a OwnerHandle,
    stream: u64,
}

impl<'a> WorkingScope<'a> {
    #[inline]
    pub fn stream(&self) -> u64 {
        self.stream
    }

    #[inline]
    pub fn manager(&self) -> &Arc<GpuMemoryManager> {
        self.owner.manager()
    }
}

/// Reactive OOM step-down contract (e.g. VAE full-frame -> tiled decode).
pub trait AdaptiveOp {
    type Level: Copy + Eq + Ord + Hash + Debug + Send + Sync + 'static;
    type Output;

    fn site_key(&self) -> String;
    fn max_level(&self) -> Self::Level;
    fn step_down(&self, current: Self::Level) -> Option<Self::Level>;
    /// Optional estimated working-memory footprint (bytes) for `level`, allowing
    /// [`GpuMemoryManager::run_adaptive`] to size shortfall reclaim precisely when an OOM error
    /// carries `requested_bytes == 0`.
    fn estimated_bytes(&self, _level: Self::Level) -> usize {
        0
    }
    fn execute(&mut self, level: Self::Level, scope: &mut WorkingScope<'_>)
    -> Result<Self::Output>;
}

/// Convenience wrapper invoking [`GpuMemoryManager::run_adaptive`].
pub fn run_adaptive<Op: AdaptiveOp>(
    owner: &OwnerHandle,
    stream: u64,
    op: &mut Op,
) -> Result<Op::Output> {
    owner.manager().run_adaptive(owner, stream, op)
}

// ---------------------------------------------------------------------------
// Direct device-ordinal helpers (pure wrappers over `GpuMemoryManager` / NVML)
// ---------------------------------------------------------------------------

/// Query cap-aware free GPU VRAM bytes on `ordinal`:
/// ALWAYS obeys an open [`GpuMemoryManager`]'s `free_bytes()` (`min(driver_free, cap_remaining)`,
/// respecting `--vram-cap` and external VRAM debits, `var-048`), falling back to raw NVML free
/// ONLY before a manager is opened on `ordinal`.
pub fn device_free_bytes(ordinal: i32) -> Option<u64> {
    if let Some(mgr) = GpuMemoryManager::get(ordinal) {
        return Some(mgr.free_bytes() as u64);
    }
    query_nvml_free_bytes(ordinal)
}

/// Query live NVML per-process VRAM usage on `ordinal` for `pid`.
pub fn nvml_process_used_bytes(ordinal: i32, pid: u32) -> Option<u64> {
    query_nvml_process_used_bytes(ordinal, pid)
}

/// Snapshot live [`Stats`] for `ordinal` if a [`GpuMemoryManager`] is already open.
pub fn device_stats(ordinal: i32) -> Option<Stats> {
    GpuMemoryManager::get(ordinal).map(|m| m.stats())
}

/// [`GpuMemoryManager::alloc_persistent`] request counts per `(device, stream)`.
static PERSISTENT_ALLOCS: Mutex<BTreeMap<(i32, u64), u64>> = Mutex::new(BTreeMap::new());

#[cfg(test)]
mod persistent_allocation_count_tests {
    use super::GpuMemoryManager;
    use crate::backend::mock::MockBackend;
    use std::sync::Arc;

    #[test]
    fn counts_every_persistent_allocation_on_its_stream() {
        const MIB: usize = 1024 * 1024;
        // Streams unique to this test: the counts are process-wide per (device, stream).
        let (ours, other) = (0xA110_C001, 0xA110_C002);
        let mgr = GpuMemoryManager::with_backend_and_reserve(
            Arc::new(MockBackend::new(0, 64 * MIB, 0)),
            0,
        );
        assert_eq!(mgr.persistent_allocations_on(ours), 0);
        mgr.alloc_persistent(4096, ours).unwrap();
        mgr.alloc_persistent(3 * MIB, ours).unwrap();
        mgr.alloc_persistent(4096, other).unwrap();
        assert_eq!(mgr.alloc_persistent(0, ours).unwrap(), 0);
        assert_eq!(mgr.persistent_allocations_on(ours), 2);
        assert_eq!(mgr.persistent_allocations_on(other), 1);
    }
}
