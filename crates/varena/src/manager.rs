//! Single-authority per-GPU [`GpuMemoryManager`] with ONE 4-rung `reclaim()` ladder.
//!
//! Replaces all split-brain VRAM authorities (`vram_authority.rs`, `plan_vram_pressure_evictions`,
//! legacy 16 MiB `working.rs`, `cooperative.rs` `/var/tmp` learned files, `cache_owner.rs`,
//! `working/split.rs`, `working/escape.rs`) with ONE deterministic manager per GPU ordinal.
#![forbid(unsafe_code)]

use std::any::{Any, TypeId};
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Debug;
use std::hash::Hash;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};

use crate::backend::{
    CudaBackend, VmmBackend, next_id, query_nvml_free_bytes, query_nvml_process_used_bytes,
};
use crate::chunk_slab::{ChunkSha256, ChunkSlabPool, SlabPoolStats};
use crate::error::{Error, Result};
use crate::hooks::{FnReclaimHook, HookGuard, HookPriority, HookRegistry, ReclaimHook};
use crate::persistent::{PersistentPool, PersistentPoolStats};
use crate::regime::{
    DEFAULT_PHYSICAL_RESERVE_BYTES, RegimeDecision, RegimeInput, measured_usable_vram_bytes,
    select_regime as select_regime_pure,
};
use crate::scratch::{ScratchArena, ScratchArenaCore};
use crate::weights::{ActiveLoopPlan, AheadWorker, LoopPlan, RegionState, Source, WeightRegion};

/// Caller-scoped exclusions passed into `reclaim()` so an allocation or growth operation can
/// NEVER reclaim its own live scratch arena or re-enter its own owner's destructive reclaim hooks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReclaimProtect {
    /// Exclude this `ScratchArena::id()` from Rung 1 idle tail-trimming.
    pub scratch_arena_id: Option<u64>,
    /// Exclude `ReclaimHook`s tagged with this `OwnerHandle::id()`.
    pub hook_owner_id: Option<u64>,
}

impl ReclaimProtect {
    /// No explicit exclusions.
    pub const NONE: Self = Self {
        scratch_arena_id: None,
        hook_owner_id: None,
    };

    /// Exclude one specific `ScratchArena` by id from Rung 1 reclaim.
    #[inline]
    pub const fn scratch_arena(id: u64) -> Self {
        Self {
            scratch_arena_id: Some(id),
            hook_owner_id: None,
        }
    }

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
fn is_scratch_arena_protected(arena_id: u64, explicit: ReclaimProtect) -> bool {
    if explicit.scratch_arena_id == Some(arena_id) {
        return true;
    }
    ACTIVE_RECLAIM_PROTECTS.with(|stack| {
        stack
            .borrow()
            .iter()
            .any(|p| p.scratch_arena_id == Some(arena_id))
    })
}

#[inline]
fn is_hook_owner_protected(owner_id: Option<u64>, explicit: ReclaimProtect) -> bool {
    let Some(oid) = owner_id else {
        return false;
    };
    if explicit.hook_owner_id == Some(oid) {
        return true;
    }
    ACTIVE_RECLAIM_PROTECTS.with(|stack| {
        stack
            .borrow()
            .iter()
            .any(|p| p.hook_owner_id == Some(oid))
    })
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

/// RAII thread-local guard excluding a caller's `ScratchArena` and/or `ReclaimHook` owner from
/// any `reclaim()` triggered on this thread until dropped.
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
}

impl<'a> VramReservation<'a> {
    /// Allocate ONE physical slab of `bytes` under this reservation, running protected reclaim
    /// once if the GPU driver reports physical OOM despite local cap headroom.
    pub(crate) fn allocate_physical_slab(
        &mut self,
        bytes: usize,
        protect: ReclaimProtect,
    ) -> Result<u64> {
        self.manager.check_not_poisoned()?;
        if self.manager.is_capturing() {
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
                let _ = self.manager.reclaim_with_protect(bytes, protect)?;
                self.manager.backend.create_physical(bytes)
            }
            Err(err) => Err(err),
        }
    }

    /// Allocate ONE physical slab of `bytes` under this reservation without invoking `reclaim()`.
    pub(crate) fn allocate_physical_slab_no_reclaim(&mut self, bytes: usize) -> Result<u64> {
        self.manager.check_not_poisoned()?;
        if self.manager.is_capturing() {
            return Err(Error::CaptureMap {
                requested_bytes: bytes,
            });
        }
        self.manager.backend.create_physical(bytes)
    }

    /// Atomically transfer `bytes` from pending reservation into committed `weight_resident_bytes`.
    pub(crate) fn commit_to_weight(&mut self, bytes: usize) {
        debug_assert!(
            self.remaining_bytes >= bytes,
            "VramReservation::commit_to_weight({bytes}) exceeded remaining {}",
            self.remaining_bytes
        );
        let transfer = bytes.min(self.remaining_bytes);
        self.remaining_bytes -= transfer;
        // Increment committed BEFORE decrementing pending so `committed + pending` never dips.
        self.manager.account_weight_add(bytes);
        if transfer > 0 {
            self.manager.account_pending_sub(transfer);
        }
    }

    /// Atomically transfer `bytes` from pending reservation into committed `scratch_mapped_bytes`.
    pub(crate) fn commit_to_scratch(&mut self, bytes: usize) {
        debug_assert!(
            self.remaining_bytes >= bytes,
            "VramReservation::commit_to_scratch({bytes}) exceeded remaining {}",
            self.remaining_bytes
        );
        let transfer = bytes.min(self.remaining_bytes);
        self.remaining_bytes -= transfer;
        self.manager.account_scratch_add(bytes);
        if transfer > 0 {
            self.manager.account_pending_sub(transfer);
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

/// Which rung of [`GpuMemoryManager::reclaim`] satisfied (or terminated) a reclaim pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ReclaimRung {
    None = 0,
    Rung1ZeroSync = 1,
    Rung2EventSyncAndWarmCache = 2,
    Rung3WeightEviction = 3,
    Rung4LastResort = 4,
}

/// Detailed breakdown returned by [`GpuMemoryManager::reclaim`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReclaimReport {
    pub requested_bytes: usize,
    pub reclaimed_bytes: usize,
    pub rung1_bytes: usize,
    pub rung2_bytes: usize,
    pub rung3_bytes: usize,
    pub rung4_bytes: usize,
    pub evicted_regions: usize,
    pub rung_reached: u8,
}

impl ReclaimReport {
    #[inline]
    pub fn max_rung(&self) -> ReclaimRung {
        match self.rung_reached {
            1 => ReclaimRung::Rung1ZeroSync,
            2 => ReclaimRung::Rung2EventSyncAndWarmCache,
            3 => ReclaimRung::Rung3WeightEviction,
            4 => ReclaimRung::Rung4LastResort,
            _ => ReclaimRung::None,
        }
    }
}

/// Live accounting snapshot for one [`GpuMemoryManager`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub device: i32,
    pub granularity: usize,
    pub nvml_free_at_open_bytes: usize,
    pub measured_ctx_overhead_bytes: usize,
    pub physical_reserve_bytes: usize,
    pub vram_cap_bytes: Option<usize>,
    pub usable_capacity_bytes: usize,
    /// Resident physical bytes across all `WeightRegion`s (deduplicated 2 MiB slabs).
    pub weight_resident_bytes: usize,
    /// Mapped physical bytes across all `ScratchArena`s.
    pub scratch_mapped_bytes: usize,
    /// Mapped physical bytes across `PersistentPool` (2 MiB slabs + dedicated 2 MiB ranges).
    pub persistent_mapped_bytes: usize,
    /// Total physical bytes tracked by this `GpuMemoryManager`.
    pub resident_bytes: usize,
    /// Advisory free bytes remaining under `usable_capacity_bytes` and live driver free VRAM.
    pub free_bytes: usize,
    pub reserved_bytes: usize,
    pub pinned_bytes: usize,
    pub regions: usize,
    pub fills: u64,
    pub filled_bytes: u64,
    pub hits: u64,
    pub evictions: u64,
    pub reclaimed_bytes: u64,
    pub poisoned: bool,
}

pub(crate) struct ManagerState {
    pub(crate) persistent: PersistentPool,
    pub(crate) regions: BTreeMap<u64, Weak<WeightRegion>>,
    pub(crate) scratch_arenas: BTreeMap<u64, Weak<ScratchArenaCore>>,
    pub(crate) active_plan: Option<ActiveLoopPlan>,
    pub(crate) vram_cap_bytes: Option<usize>,
    pub(crate) shared_gpu: bool,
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
    physical_reserve_bytes: usize,
    state: Mutex<ManagerState>,
    /// Short-lived lock linearizing atomic VRAM cap checks + `pending_reserved_bytes` updates
    /// (NEVER held across driver calls, event syncs, or reclaim hooks).
    reserve_lock: Mutex<()>,
    hooks: Arc<HookRegistry>,
    /// Keep the built-in `cuDeviceGraphMemTrim` ZeroCost hook alive for the manager's lifetime.
    _builtin_hooks: Mutex<Vec<HookGuard>>,
    chunk_slabs: Arc<ChunkSlabPool<u64>>,
    ahead: AheadWorker,
    capture_depth: AtomicUsize,
    replay_depth: AtomicUsize,
    capture_cv: (Mutex<()>, Condvar),
    lru_seq: AtomicU64,
    room_epoch: AtomicU64,
    weight_resident_bytes: AtomicUsize,
    scratch_mapped_bytes: AtomicUsize,
    persistent_mapped_bytes: AtomicUsize,
    pending_reserved_bytes: AtomicUsize,
    fills: AtomicU64,
    filled_bytes: AtomicU64,
    hits: AtomicU64,
    evictions: AtomicU64,
    reclaimed_bytes: AtomicU64,
    poisoned: AtomicBool,
    poison_reason: Mutex<Option<String>>,
    adaptive_cache: Mutex<AdaptiveCache>,
}

impl GpuMemoryManager {
    /// Open or return the singleton [`GpuMemoryManager`] for CUDA device `ordinal`.
    ///
    /// Measures `nvml_free_at_open` and `measured_ctx_overhead` at `open()`, subtracts
    /// `DEFAULT_PHYSICAL_RESERVE_BYTES` (`384 MiB`), and registers the built-in
    /// `cuDeviceGraphMemTrim` `HookPriority::ZeroCost` reclaim hook.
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
        Self::with_backend_and_reserve(backend, DEFAULT_PHYSICAL_RESERVE_BYTES)
    }

    /// Construct a [`GpuMemoryManager`] with an explicit physical reserve (useful in unit tests).
    pub fn with_backend_and_reserve(
        backend: Arc<dyn VmmBackend>,
        physical_reserve_bytes: usize,
    ) -> Arc<Self> {
        let gran = backend.granularity();
        let hooks = HookRegistry::new();
        let backend_for_trim = Arc::clone(&backend);
        let graph_trim_guard = hooks.register(Arc::new(FnReclaimHook::new(
            format!("gpu{}:cuDeviceGraphMemTrim", backend.device_ordinal()),
            HookPriority::ZeroCost,
            move |_| {
                let _ = backend_for_trim.device_graph_mem_trim();
                0
            },
        )));

        Arc::new(Self {
            backend,
            physical_reserve_bytes,
            state: Mutex::new(ManagerState {
                persistent: PersistentPool::new(gran),
                regions: BTreeMap::new(),
                scratch_arenas: BTreeMap::new(),
                active_plan: None,
                vram_cap_bytes: None,
                shared_gpu: false,
            }),
            reserve_lock: Mutex::new(()),
            hooks,
            _builtin_hooks: Mutex::new(vec![graph_trim_guard]),
            chunk_slabs: Arc::new(ChunkSlabPool::new()),
            ahead: AheadWorker::default(),
            capture_depth: AtomicUsize::new(0),
            replay_depth: AtomicUsize::new(0),
            capture_cv: (Mutex::new(()), Condvar::new()),
            lru_seq: AtomicU64::new(1),
            room_epoch: AtomicU64::new(1),
            weight_resident_bytes: AtomicUsize::new(0),
            scratch_mapped_bytes: AtomicUsize::new(0),
            persistent_mapped_bytes: AtomicUsize::new(0),
            pending_reserved_bytes: AtomicUsize::new(0),
            fills: AtomicU64::new(0),
            filled_bytes: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            reclaimed_bytes: AtomicU64::new(0),
            poisoned: AtomicBool::new(false),
            poison_reason: Mutex::new(None),
            adaptive_cache: Mutex::new(AdaptiveCache::default()),
        })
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
    pub(crate) fn backend(&self) -> Arc<dyn VmmBackend> {
        Arc::clone(&self.backend)
    }

    #[inline]
    pub(crate) fn chunk_slab_pool(&self) -> &Arc<ChunkSlabPool<u64>> {
        &self.chunk_slabs
    }

    #[inline]
    pub fn chunk_slab_stats(&self) -> SlabPoolStats {
        self.chunk_slabs.stats()
    }

    #[inline]
    pub(crate) fn ahead_worker(&self) -> &AheadWorker {
        &self.ahead
    }

    #[inline]
    pub(crate) fn next_lru_seq(&self) -> u64 {
        self.lru_seq.fetch_add(1, Ordering::Relaxed)
    }

    #[inline]
    pub fn room_epoch(&self) -> u64 {
        self.room_epoch.load(Ordering::Acquire)
    }

    #[inline]
    pub fn is_capturing(&self) -> bool {
        self.capture_depth.load(Ordering::Acquire) > 0
    }

    /// Returns `true` if a sticky CUDA fence/device fault or accounting lifecycle fault occurred.
    #[inline]
    pub fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }

    /// Record a sticky device/fence fault so future allocations fail closed without recycling
    /// uncertain slabs.
    pub(crate) fn mark_poisoned(&self, err: &Error) {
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
    pub(crate) fn account_weight_add(&self, bytes: usize) {
        self.weight_resident_bytes
            .fetch_add(bytes, Ordering::AcqRel);
    }

    #[inline]
    pub(crate) fn account_weight_sub(&self, bytes: usize) {
        self.checked_atomic_sub(&self.weight_resident_bytes, bytes, "weight_resident_bytes");
    }

    #[inline]
    pub(crate) fn account_scratch_add(&self, bytes: usize) {
        self.scratch_mapped_bytes.fetch_add(bytes, Ordering::AcqRel);
    }

    #[inline]
    pub(crate) fn account_scratch_sub(&self, bytes: usize) {
        self.checked_atomic_sub(&self.scratch_mapped_bytes, bytes, "scratch_mapped_bytes");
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

    #[inline]
    pub(crate) fn record_weight_hit(&self) {
        self.hits.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn record_weight_fill(&self, bytes: u64) {
        self.fills.fetch_add(1, Ordering::Relaxed);
        self.filled_bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    /// Configure whether this GPU is shared with foreign processes.
    pub fn set_shared(&self, shared: bool) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.shared_gpu = shared;
    }

    /// Set or clear the optional `--vram-cap` ceiling on this GPU.
    pub fn set_vram_cap(&self, cap_bytes: Option<usize>) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let normalized = cap_bytes.filter(|&c| c > 0);
        if st.vram_cap_bytes != normalized {
            st.vram_cap_bytes = normalized;
            self.room_epoch.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Currently configured `--vram-cap` ceiling (bytes), if any.
    pub fn vram_cap_bytes(&self) -> Option<usize> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .vram_cap_bytes
    }

    /// Measured usable VRAM capacity at `open()`:
    /// `NVML_free_at_open - measured_ctx_overhead - physical_reserve`, clamped by `--vram-cap`.
    pub fn usable_capacity_bytes(&self) -> usize {
        let cap = self.vram_cap_bytes();
        measured_usable_vram_bytes(
            self.backend.nvml_free_at_open(),
            self.backend.measured_ctx_overhead(),
            self.physical_reserve_bytes,
            cap,
        )
    }

    /// Total physical bytes currently mapped or reserved in-flight by this manager
    /// (`weights + scratch + persistent + pending_reservations`).
    pub fn tracked_resident_bytes(&self) -> usize {
        self.weight_resident_bytes
            .load(Ordering::Acquire)
            .saturating_add(self.scratch_mapped_bytes.load(Ordering::Acquire))
            .saturating_add(self.persistent_mapped_bytes.load(Ordering::Acquire))
            .saturating_add(self.pending_reserved_bytes.load(Ordering::Acquire))
    }

    /// Cap-aware free VRAM bytes available for new allocations (respecting `--vram-cap`,
    /// measured reserve, and live driver free VRAM).
    pub fn free_bytes(&self) -> usize {
        let cap_free = self
            .usable_capacity_bytes()
            .saturating_sub(self.tracked_resident_bytes());
        let driver_free = self
            .backend
            .mem_info()
            .map(|(free, _)| free.saturating_sub(self.physical_reserve_bytes))
            .unwrap_or(cap_free);
        cap_free.min(driver_free)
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

    /// Register a [`ReclaimHook`] (cuDNN scratch, cuBLAS workspace, `GraphCache`, shared VAE
    /// cache, idle sidecar) and return an RAII [`HookGuard`].
    pub fn register_hook(&self, hook: Arc<dyn ReclaimHook>) -> HookGuard {
        self.hooks.register(hook)
    }

    /// Register a weak [`ReclaimHook`] that self-prunes when its owner drops.
    pub fn register_hook_weak(&self, hook: Weak<dyn ReclaimHook>, priority: HookPriority) -> u64 {
        self.hooks.register_weak(hook, priority)
    }

    /// Advisory reclaimable bytes across registered hooks.
    pub fn hook_reclaimable_bytes(&self) -> usize {
        self.hooks.total_reclaimable_bytes()
    }

    /// Create a scoped [`OwnerHandle`] for creating and demoting one model's `WeightRegion`s.
    pub fn register_owner(self: &Arc<Self>, label: &'static str) -> OwnerHandle {
        OwnerHandle {
            manager: Arc::clone(self),
            owner_id: next_id(),
            label,
            regions: Mutex::new(Vec::new()),
        }
    }

    /// Reserve a stable-VA 2 MiB [`WeightRegion`] with optional SHA-256 physical slab dedup.
    pub fn weight_region(
        self: &Arc<Self>,
        bytes: usize,
        source: Arc<dyn Source>,
        label: Option<&str>,
        content_sha: Option<ChunkSha256>,
    ) -> Result<Arc<WeightRegion>> {
        WeightRegion::new(Arc::clone(self), bytes, source, label, content_sha)
    }

    /// Reserve a fixed-VA 2 MiB [`ScratchArena`] (`0` -> default 64 GiB VA window).
    pub fn scratch_arena(self: &Arc<Self>, reserve_bytes: usize) -> Result<ScratchArena> {
        ScratchArena::reserve(self, reserve_bytes)
    }

    /// Enter CUDA Graph capture mode: stops background lookahead, waits for any in-flight replay
    /// to finish, increments `capture_depth` so any physical map or `reclaim()` fails closed with
    /// [`Error::CaptureMap`].
    pub fn enter_capture(self: &Arc<Self>) -> Result<CaptureGuard> {
        self.ahead.stop_all();
        let (lock, cv) = &self.capture_cv;
        let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
        while self.replay_depth.load(Ordering::Acquire) > 0 {
            g = cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
        self.capture_depth.fetch_add(1, Ordering::AcqRel);
        drop(g);
        Ok(CaptureGuard {
            manager: Arc::clone(self),
        })
    }

    /// Enter CUDA Graph replay mode: waits for any active capture to finish.
    pub fn enter_replay(self: &Arc<Self>) -> Result<ReplayGuard> {
        let (lock, cv) = &self.capture_cv;
        let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
        while self.capture_depth.load(Ordering::Acquire) > 0 {
            g = cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
        self.replay_depth.fetch_add(1, Ordering::AcqRel);
        drop(g);
        Ok(ReplayGuard {
            manager: Arc::clone(self),
        })
    }

    // -----------------------------------------------------------------------
    // 2 MiB PersistentPool API (replaces legacy 16 MiB `working.rs`)
    // -----------------------------------------------------------------------

    /// Allocate `bytes` from the 2 MiB VMM [`PersistentPool`].
    ///
    /// - Small (`<= 1 MiB`): served from existing 2 MiB size-classed slabs (zero driver calls,
    ///   capture-safe if a free slot exists) or a fresh 2 MiB VMM slab.
    /// - Large (`> 1 MiB`): dedicated VMM range backed by exact 2 MiB physical handles.
    pub fn alloc_persistent(&self, bytes: usize, _stream: u64) -> Result<u64> {
        if bytes == 0 {
            return Ok(0);
        }
        self.check_not_poisoned()?;
        // Fast path: reuse a free slot in an existing 2 MiB small slab (zero driver calls).
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(ptr) = st.persistent.try_alloc_small_fast(bytes) {
                return Ok(ptr);
            }
            // Try Rung-1 zero-sync event poll on small slabs if not capturing.
            if !self.is_capturing() {
                let (pool_freed, fence_err) = st.persistent.poll_and_unmap_free(&self.backend);
                if pool_freed > 0 {
                    self.account_persistent_sub(pool_freed);
                }
                if let Some(err) = fence_err {
                    drop(st);
                    self.mark_poisoned(&err);
                    return Err(err);
                }
                if let Some(ptr) = st.persistent.try_alloc_small_fast(bytes) {
                    return Ok(ptr);
                }
            }
        }

        let phys_bytes = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.persistent.physical_bytes_for_new(bytes)?
        };
        if self.is_capturing() {
            return Err(Error::CaptureMap {
                requested_bytes: phys_bytes,
            });
        }
        if is_in_reclaim_hook() {
            return Err(Error::Invalid(
                "recursive varena allocation inside ReclaimHook is forbidden",
            ));
        }

        // Reserve the ENTIRE multi-slab physical delta atomically upfront against `--vram-cap`
        // + committed + pending bytes so multi-page or concurrent allocations can NEVER exceed
        // the software VRAM cap (`var-046`).
        let mut reservation = self.reserve_vram_with_reclaim(phys_bytes, ReclaimProtect::NONE)?;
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
            let count = phys_bytes / gran;
            let mut handles = Vec::with_capacity(count);
            for _ in 0..count {
                match reservation.allocate_physical_slab(gran, ReclaimProtect::NONE) {
                    Ok(h) => handles.push(h),
                    Err(err) => {
                        for h in handles {
                            let _ = self.backend.release_physical(h);
                        }
                        return Err(err);
                    }
                }
            }
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            match st
                .persistent
                .install_large_alloc(&self.backend, bytes, handles.clone())
            {
                Ok(ptr) => {
                    reservation.commit_to_persistent(phys_bytes);
                    Ok(ptr)
                }
                Err(err) => {
                    drop(st);
                    for h in handles {
                        let _ = self.backend.release_physical(h);
                    }
                    Err(err)
                }
            }
        }
    }

    /// Record an additional consumer stream on a live persistent allocation.
    pub fn record_stream_persistent(&self, ptr: u64, stream: u64) -> Result<()> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.persistent.record_stream(ptr, stream)
    }

    /// Stream-fenced free for a persistent allocation (`drop_on_stream`).
    ///
    /// If recording the completion fence fails, the allocation is quarantined (never recycled or
    /// unmapped), this manager is marked poisoned, and the original CUDA error is propagated.
    pub fn free_persistent(&self, ptr: u64, stream: u64) -> Result<()> {
        let res = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.persistent.drop_on_stream(&self.backend, ptr, stream)
        };
        if let Err(ref err) = res
            && !matches!(err, Error::Invalid(_))
        {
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
    // Atomic VRAM reservation transaction + ONE 4-rung `reclaim()` ladder
    // -----------------------------------------------------------------------

    /// Atomically reserve `bytes` of physical VRAM capacity against committed + pending bytes
    /// without invoking `reclaim()`.
    pub(crate) fn try_reserve_vram_no_reclaim(&self, bytes: usize) -> Result<VramReservation<'_>> {
        self.check_not_poisoned()?;
        if self.is_capturing() {
            return Err(Error::CaptureMap {
                requested_bytes: bytes,
            });
        }
        if bytes == 0 {
            return Ok(VramReservation {
                manager: self,
                remaining_bytes: 0,
            });
        }
        let cap = self.vram_cap_bytes();
        let _guard = self.reserve_lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(cap_bytes) = cap {
            let usable = measured_usable_vram_bytes(
                self.backend.nvml_free_at_open(),
                self.backend.measured_ctx_overhead(),
                self.physical_reserve_bytes,
                Some(cap_bytes),
            );
            let used = self.tracked_resident_bytes();
            if used.saturating_add(bytes) > usable {
                return Err(Error::Exhausted {
                    requested_bytes: bytes,
                    available_bytes: usable.saturating_sub(used),
                });
            }
        }
        self.pending_reserved_bytes
            .fetch_add(bytes, Ordering::AcqRel);
        Ok(VramReservation {
            manager: self,
            remaining_bytes: bytes,
        })
    }

    /// Atomically reserve `bytes` of physical VRAM capacity, running the protected 4-rung
    /// `reclaim()` ladder once if local `--vram-cap` headroom is exhausted.
    pub(crate) fn reserve_vram_with_reclaim(
        &self,
        bytes: usize,
        protect: ReclaimProtect,
    ) -> Result<VramReservation<'_>> {
        self.check_not_poisoned()?;
        if self.is_capturing() {
            return Err(Error::CaptureMap {
                requested_bytes: bytes,
            });
        }
        if is_in_reclaim_hook() {
            return Err(Error::Invalid(
                "recursive varena allocation inside ReclaimHook is forbidden",
            ));
        }
        match self.try_reserve_vram_no_reclaim(bytes) {
            Ok(res) => Ok(res),
            Err(err) if err.is_oom() => {
                let _ = self.reclaim_with_protect(bytes, protect)?;
                self.try_reserve_vram_no_reclaim(bytes)
            }
            Err(err) => Err(err),
        }
    }

    /// Run `f()`; if it fails with an OOM error, run the 4-rung [`Self::reclaim`] for
    /// `requested_bytes` and retry once.
    pub fn acquire_with_reclaim<T>(
        &self,
        requested_bytes: usize,
        mut f: impl FnMut() -> Result<T>,
    ) -> Result<T> {
        self.check_not_poisoned()?;
        match f() {
            Ok(val) => Ok(val),
            Err(err) if err.is_oom() => {
                let report = self.reclaim(requested_bytes)?;
                if report.reclaimed_bytes == 0 && self.is_capturing() {
                    return Err(Error::CaptureMap { requested_bytes });
                }
                f()
            }
            Err(err) => Err(err),
        }
    }

    /// Run **Rung 1 only** (`<1 ms`, zero-sync, zero weight eviction):
    /// poll `PersistentPool` events + unmap free 2 MiB slabs + tail-trim idle `ScratchArena`s +
    /// invoke `HookPriority::ZeroCost` hooks off-lock.
    pub fn trim_fast(&self) -> Result<usize> {
        self.check_not_poisoned()?;
        if self.is_capturing() {
            return Err(Error::CaptureMap { requested_bytes: 0 });
        }
        if is_in_reclaim_hook() {
            return Err(Error::Invalid(
                "recursive varena trim_fast inside ReclaimHook is forbidden",
            ));
        }
        let freed = self.run_rung1(usize::MAX, ReclaimProtect::NONE)?;
        if freed > 0 {
            self.reclaimed_bytes
                .fetch_add(freed as u64, Ordering::Relaxed);
        }
        Ok(freed)
    }

    /// **ONE 4-rung `reclaim()` ladder** for `target_bytes` (pass `usize::MAX` for full idle sweep).
    ///
    /// **Lock & Capture Invariants:**
    /// - Fails closed immediately with `Err(Error::CaptureMap)` whenever `capture_depth > 0`.
    /// - Fails closed immediately if invoked recursively from inside a [`ReclaimHook`].
    /// - NEVER holds `self.state` Mutex across `cuEventSynchronize`, `Source::capture_before_evict`
    ///   D2H copies, or `ReclaimHook::reclaim`.
    /// - Stops as soon as `reclaimed_bytes >= target_bytes` so higher-cost rungs are skipped when
    ///   cheaper rungs suffice.
    pub fn reclaim(&self, target_bytes: usize) -> Result<ReclaimReport> {
        self.reclaim_with_protect(target_bytes, ReclaimProtect::NONE)
    }

    /// Run the 4-rung `reclaim()` ladder while explicitly excluding `protect` (e.g. the
    /// requesting `ScratchArena` or active engine's `ReclaimHook` owner).
    pub fn reclaim_with_protect(
        &self,
        target_bytes: usize,
        protect: ReclaimProtect,
    ) -> Result<ReclaimReport> {
        self.check_not_poisoned()?;
        if self.is_capturing() {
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

        // ------------------------------------------------------------------
        // Rung 1 (<1 ms, zero-sync):
        //   - poll PersistentPool events + unmap empty 2 MiB slabs
        //   - poll WeightRegion async fill retirement
        //   - tail-trim idle, unprotected ScratchArenas (rechecking idleness & generation!)
        //   - HookPriority::ZeroCost hooks strictly OFF-LOCK
        // ------------------------------------------------------------------
        report.rung_reached = 1;
        report.rung1_bytes = self.run_rung1(target_bytes, protect)?;
        report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(report.rung1_bytes);
        if report.reclaimed_bytes >= target_bytes {
            self.reclaimed_bytes
                .fetch_add(report.reclaimed_bytes as u64, Ordering::Relaxed);
            return Ok(report);
        }

        // ------------------------------------------------------------------
        // Rung 2 (event sync + warm caches):
        //   - collect pending PersistentPool + WeightRegion events under lock
        //   - call backend.sync_event() strictly OFF-LOCK
        //   - re-lock and unmap verified-completed 2 MiB slabs (quarantining any failed fences!)
        //   - HookPriority::WarmCache hooks strictly OFF-LOCK
        // ------------------------------------------------------------------
        report.rung_reached = 2;
        let rem2 = target_bytes.saturating_sub(report.reclaimed_bytes);
        report.rung2_bytes = self.run_rung2(rem2, protect)?;
        report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(report.rung2_bytes);
        if report.reclaimed_bytes >= target_bytes {
            self.reclaimed_bytes
                .fetch_add(report.reclaimed_bytes as u64, Ordering::Relaxed);
            return Ok(report);
        }

        // ------------------------------------------------------------------
        // Rung 3 (WeightRegion eviction):
        //   - outside LoopPlan first (LRU: oldest last_used_seq first)
        //   - inside LoopPlan next (Belady: furthest cyclic next-use distance)
        //   - off-lock event sync & off-lock capture_before_evict into PinnedHostCache
        // ------------------------------------------------------------------
        report.rung_reached = 3;
        let rem3 = target_bytes.saturating_sub(report.reclaimed_bytes);
        let (r3_bytes, evicted) = self.run_rung3(rem3)?;
        report.rung3_bytes = r3_bytes;
        report.evicted_regions = evicted;
        report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(r3_bytes);
        if report.reclaimed_bytes >= target_bytes {
            self.reclaimed_bytes
                .fetch_add(report.reclaimed_bytes as u64, Ordering::Relaxed);
            return Ok(report);
        }

        // ------------------------------------------------------------------
        // Rung 4 (LastResort hooks strictly OFF-LOCK):
        // ------------------------------------------------------------------
        report.rung_reached = 4;
        let rem4 = target_bytes.saturating_sub(report.reclaimed_bytes);
        report.rung4_bytes = self.run_hooks_off_lock(HookPriority::LastResort, rem4, protect);
        report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(report.rung4_bytes);

        if report.reclaimed_bytes > 0 {
            self.reclaimed_bytes
                .fetch_add(report.reclaimed_bytes as u64, Ordering::Relaxed);
        }
        Ok(report)
    }

    fn run_rung1(&self, target_bytes: usize, protect: ReclaimProtect) -> Result<usize> {
        let (mut freed, mut first_err, idle_arenas, live_regions) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let (pool_freed, pool_err) = st.persistent.poll_and_unmap_free(&self.backend);
            if pool_freed > 0 {
                self.account_persistent_sub(pool_freed);
            }

            let mut arenas = Vec::new();
            st.scratch_arenas.retain(|_, w| match w.upgrade() {
                Some(a) => {
                    if !is_scratch_arena_protected(a.id, protect)
                        && a.is_idle_and_unfrozen()
                        && a.mapped_bytes() > 0
                    {
                        arenas.push((a.generation(), a));
                    }
                    true
                }
                None => false,
            });

            let mut regions = Vec::new();
            st.regions.retain(|_, w| match w.upgrade() {
                Some(r) => {
                    regions.push(r);
                    true
                }
                None => false,
            });
            (pool_freed, pool_err, arenas, regions)
        };
        if let Some(ref err) = first_err {
            self.mark_poisoned(err);
        }

        // Poll async fill retirements strictly off-lock.
        for r in &live_regions {
            if let Err(err) = r.poll_pending_retire()
                && first_err.is_none()
            {
                first_err = Some(err);
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }

        // Tail-trim idle, unprotected ScratchArenas strictly off-lock (each arena rechecks
        // idleness AND generation atomically under its own inner lock before unmapping!).
        for (expected_gen, arena) in idle_arenas {
            if freed >= target_bytes {
                break;
            }
            if is_scratch_arena_protected(arena.id, protect) {
                continue;
            }
            if let Ok(n) = arena.trim_tail_if_idle(0, expected_gen) {
                freed = freed.saturating_add(n);
            }
        }

        if freed < target_bytes {
            let rem = target_bytes.saturating_sub(freed);
            freed =
                freed.saturating_add(self.run_hooks_off_lock(HookPriority::ZeroCost, rem, protect));
        }
        Ok(freed)
    }

    fn run_rung2(&self, target_bytes: usize, protect: ReclaimProtect) -> Result<usize> {
        // Step A (under lock): snapshot pending PersistentPool events and live WeightRegions.
        let (pool_events, live_regions) = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let pe = st.persistent.collect_pending_events();
            let regs: Vec<Arc<WeightRegion>> =
                st.regions.values().filter_map(Weak::upgrade).collect();
            (pe, regs)
        };

        // Step B (STRICTLY OFF-LOCK): sync every pending PersistentPool & WeightRegion CUevent,
        // NEVER treating sync errors as successful completion (`var-045`).
        let mut synced_pool: Vec<(u64, u64)> = Vec::with_capacity(pool_events.len());
        let mut failed_pool: Vec<(u64, u64)> = Vec::new();
        let mut first_err: Option<Error> = None;

        for (pending_id, ev) in pool_events {
            match self.backend.sync_event(ev) {
                Ok(()) => synced_pool.push((pending_id, ev)),
                Err(err) => {
                    failed_pool.push((pending_id, ev));
                    self.mark_poisoned(&err);
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }
        for reg in &live_regions {
            if let Err(err) = reg.sync_pending_fences_off_lock()
                && first_err.is_none()
            {
                first_err = Some(err);
            }
        }

        // Step C (re-lock): finalize verified-completed slabs and quarantine any failed fences.
        let mut freed = if !synced_pool.is_empty() || !failed_pool.is_empty() {
            let (pool_freed, finish_err) = {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                st.persistent
                    .finish_synced_and_unmap(&self.backend, &synced_pool, &failed_pool)
            };
            if pool_freed > 0 {
                self.account_persistent_sub(pool_freed);
            }
            if let Some(err) = finish_err {
                self.mark_poisoned(&err);
                if first_err.is_none() {
                    first_err = Some(err);
                }
            }
            pool_freed
        } else {
            0
        };

        if let Some(err) = first_err {
            return Err(err);
        }

        // Step D (STRICTLY OFF-LOCK): invoke HookPriority::WarmCache hooks.
        if freed < target_bytes {
            let rem = target_bytes.saturating_sub(freed);
            freed = freed.saturating_add(self.run_hooks_off_lock(
                HookPriority::WarmCache,
                rem,
                protect,
            ));
        }
        Ok(freed)
    }

    fn run_rung3(&self, target_bytes: usize) -> Result<(usize, usize)> {
        let mut freed = 0usize;
        let mut evicted = 0usize;
        let mut skipped: BTreeSet<u64> = BTreeSet::new();

        while freed < target_bytes {
            // Pick ONE victim under lock:
            // 1) Outside active LoopPlan -> oldest last_used_seq (LRU)
            // 2) Inside active LoopPlan  -> furthest cyclic Belady next-use distance
            let victim = self.pick_next_weight_victim(&skipped);
            let Some(region) = victim else {
                break;
            };
            skipped.insert(region.id());

            // Off-lock sync of any pending consumer/producer fences on this victim.
            region.sync_pending_fences_off_lock()?;

            // Off-lock D2H capture into PinnedHostCache if evict_capture_needed is set!
            if region.evict_capture_needed() {
                let Some(temp_pin) = region.try_pin_for_evict_capture() else {
                    continue;
                };
                let cap_res = region.source.capture_before_evict(&temp_pin);
                drop(temp_pin);
                match cap_res {
                    Ok(()) => {
                        region.set_evict_capture_needed(false);
                    }
                    Err(_) => {
                        // Preserve evict_capture_needed and keep resident; try next victim.
                        continue;
                    }
                }
            }

            let released = region.unmap_if_unpinned_and_clear();
            if released > 0 {
                freed = freed.saturating_add(released);
                evicted += 1;
                self.evictions.fetch_add(1, Ordering::Relaxed);
            }
        }
        Ok((freed, evicted))
    }

    fn pick_next_weight_victim(&self, skipped: &BTreeSet<u64>) -> Option<Arc<WeightRegion>> {
        let (plan_info, candidates): (
            Option<(Arc<LoopPlan>, usize, usize)>,
            Vec<Arc<WeightRegion>>,
        ) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let plan_info = st
                .active_plan
                .as_ref()
                .and_then(|ap| ap.plan.upgrade().map(|p| (p, ap.phase_idx, ap.cursor)));
            let mut regs = Vec::new();
            st.regions.retain(|&id, w| match w.upgrade() {
                Some(r) => {
                    if !skipped.contains(&id) {
                        regs.push(r);
                    }
                    true
                }
                None => false,
            });
            (plan_info, regs)
        };

        // Score every unpinned Mapped candidate:
        //   outside_plan = true beats outside_plan = false.
        //   Within each group, normal priority beats high_priority (`set_high(true)`).
        //   Outside plan: smallest last_used_seq wins (LRU).
        //   Inside plan:  largest cyclic Belady distance wins, tie-broken by smallest last_used_seq.
        let mut best_outside: Option<(bool, u64, Arc<WeightRegion>)> = None;
        let mut best_inside: Option<(bool, usize, u64, Arc<WeightRegion>)> = None;

        for reg in candidates {
            let (eligible, lru) = {
                let inner = reg.inner.lock().unwrap_or_else(|e| e.into_inner());
                (
                    inner.state == RegionState::Mapped
                        && inner.pin_count == 0
                        && !inner.filling
                        && !inner.quarantined,
                    inner.last_used_seq,
                )
            };
            if !eligible {
                continue;
            }
            let high = reg.is_high();
            if let Some((ref plan, phase_idx, cursor)) = plan_info
                && let Some(dist) = plan.cyclic_distance(phase_idx, cursor, reg.id())
            {
                let better = match &best_inside {
                    None => true,
                    Some((best_high, best_dist, best_lru, _)) => {
                        (!high && *best_high)
                            || (high == *best_high
                                && (dist > *best_dist || (dist == *best_dist && lru < *best_lru)))
                    }
                };
                if better {
                    best_inside = Some((high, dist, lru, reg));
                }
            } else {
                let better = match &best_outside {
                    None => true,
                    Some((best_high, best_lru, _)) => {
                        (!high && *best_high) || (high == *best_high && lru < *best_lru)
                    }
                };
                if better {
                    best_outside = Some((high, lru, reg));
                }
            }
        }

        if let Some((_, _, reg)) = best_outside {
            Some(reg)
        } else {
            best_inside.map(|(_, _, _, reg)| reg)
        }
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

    /// Targeted owner-scoped eviction of ONLY the regions listed in `region_ids`, leaving every
    /// sibling model's resident regions untouched!
    pub fn reclaim_regions(&self, region_ids: &[u64], sync_fences: bool) -> Result<usize> {
        self.check_not_poisoned()?;
        if self.is_capturing() {
            return Err(Error::CaptureMap { requested_bytes: 0 });
        }
        if region_ids.is_empty() {
            return Ok(0);
        }
        let id_set: BTreeSet<u64> = region_ids.iter().copied().collect();
        self.ahead.stop_and_wait_for_ids(&id_set);

        let targets: Vec<Arc<WeightRegion>> = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            id_set
                .iter()
                .filter_map(|id| st.regions.get(id).and_then(Weak::upgrade))
                .collect()
        };

        let mut freed = 0usize;
        for region in targets {
            if sync_fences {
                region.sync_pending_fences_off_lock()?;
            } else {
                region.poll_pending_retire()?;
                if region.has_pending_fences() {
                    continue;
                }
            }
            if region.evict_capture_needed() {
                let Some(temp_pin) = region.try_pin_for_evict_capture() else {
                    continue;
                };
                let cap_res = region.source.capture_before_evict(&temp_pin);
                drop(temp_pin);
                match cap_res {
                    Ok(()) => region.set_evict_capture_needed(false),
                    Err(_) => continue,
                }
            }
            let released = region.unmap_if_unpinned_and_clear();
            if released > 0 {
                freed = freed.saturating_add(released);
                self.evictions.fetch_add(1, Ordering::Relaxed);
            }
        }
        if freed > 0 {
            self.reclaimed_bytes
                .fetch_add(freed as u64, Ordering::Relaxed);
        }
        Ok(freed)
    }

    pub(crate) fn reclaim_single_region(&self, region_id: u64, sync_fences: bool) -> Result<usize> {
        self.reclaim_regions(&[region_id], sync_fences)
    }

    // -----------------------------------------------------------------------
    // Internal registration & LoopPlan coordination
    // -----------------------------------------------------------------------

    pub(crate) fn register_weight_region(&self, region: &Arc<WeightRegion>) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.regions.insert(region.id(), Arc::downgrade(region));
    }

    pub(crate) fn register_scratch_arena(&self, arena: &Arc<ScratchArenaCore>) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.scratch_arenas.insert(arena.id, Arc::downgrade(arena));
    }

    pub(crate) fn activate_loop_plan(&self, plan: &Arc<LoopPlan>, phase_idx: usize) -> Result<()> {
        if self.is_capturing() {
            return Err(Error::CaptureActive);
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(prior) = st.active_plan.as_ref() {
            if prior.id != plan.id() && prior.plan.strong_count() != 0 {
                return Err(Error::Invalid("another LoopPlan is active on this GPU"));
            }
            if prior.id == plan.id() && prior.phase_idx == phase_idx {
                return Ok(());
            }
        }
        st.active_plan = Some(ActiveLoopPlan {
            id: plan.id(),
            plan: Arc::downgrade(plan),
            phase_idx,
            cursor: 0,
        });
        Ok(())
    }

    pub(crate) fn deactivate_loop_plan(&self, plan_id: u64) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.active_plan.as_ref().is_some_and(|ap| ap.id == plan_id) {
            st.active_plan = None;
        }
    }

    pub(crate) fn is_loop_plan_active(&self, plan_id: u64) -> bool {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.active_plan.as_ref().is_some_and(|ap| ap.id == plan_id)
    }

    pub(crate) fn yield_ahead_to(&self, region: &Arc<WeightRegion>) {
        self.ahead.yield_to(region);
    }

    pub(crate) fn notify_region_used(&self, region: &Arc<WeightRegion>) -> Result<()> {
        if self.is_capturing() {
            return Ok(());
        }
        let upcoming = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let Some(ref mut ap) = st.active_plan else {
                return Ok(());
            };
            let Some(plan) = ap.plan.upgrade() else {
                st.active_plan = None;
                return Ok(());
            };
            if let Some(pos) = plan.position_of(ap.phase_idx, region.id()) {
                ap.cursor = pos;
                plan.next_upcoming_after(ap.phase_idx, region.id())
                    .map(|(_, next)| next)
            } else {
                None
            }
        };
        if let Some(next) = upcoming
            && !next.holds_contents()
            && next.source.ahead()
        {
            self.ahead.schedule(self.device_ordinal(), next, false);
        }
        Ok(())
    }

    /// Point-in-time statistics snapshot.
    pub fn stats(&self) -> Stats {
        let (persistent_mapped, vram_cap, live_regions) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let pm = st.persistent.mapped_bytes();
            let cap = st.vram_cap_bytes;
            let mut live = Vec::new();
            st.regions.retain(|_, w| match w.upgrade() {
                Some(r) => {
                    live.push(r);
                    true
                }
                None => false,
            });
            (pm, cap, live)
        };
        let mut reserved_bytes = 0usize;
        let mut pinned_bytes = 0usize;
        for r in &live_regions {
            reserved_bytes = reserved_bytes.saturating_add(r.rounded_bytes());
            if r.state() == RegionState::Pinned {
                pinned_bytes = pinned_bytes.saturating_add(r.rounded_bytes());
            }
        }
        let weight_resident = self.weight_resident_bytes.load(Ordering::Acquire);
        let scratch_mapped = self.scratch_mapped_bytes.load(Ordering::Acquire);
        let resident = weight_resident
            .saturating_add(scratch_mapped)
            .saturating_add(persistent_mapped);
        let usable = measured_usable_vram_bytes(
            self.backend.nvml_free_at_open(),
            self.backend.measured_ctx_overhead(),
            self.physical_reserve_bytes,
            vram_cap,
        );
        let free = self.free_bytes();
        Stats {
            device: self.backend.device_ordinal(),
            granularity: self.backend.granularity(),
            nvml_free_at_open_bytes: self.backend.nvml_free_at_open(),
            measured_ctx_overhead_bytes: self.backend.measured_ctx_overhead(),
            physical_reserve_bytes: self.physical_reserve_bytes,
            vram_cap_bytes: vram_cap,
            usable_capacity_bytes: usable,
            weight_resident_bytes: weight_resident,
            scratch_mapped_bytes: scratch_mapped,
            persistent_mapped_bytes: persistent_mapped,
            resident_bytes: resident,
            free_bytes: free,
            reserved_bytes,
            pinned_bytes,
            regions: live_regions.len(),
            fills: self.fills.load(Ordering::Relaxed),
            filled_bytes: self.filled_bytes.load(Ordering::Relaxed),
            hits: self.hits.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            reclaimed_bytes: self.reclaimed_bytes.load(Ordering::Relaxed),
            poisoned: self.poisoned.load(Ordering::Acquire),
        }
    }

    /// Run `op` at the fastest granularity that fits live VRAM, stepping down reactively on OOM
    /// after running [`Self::reclaim`] (caching the proven level per `(site_key, room_epoch)`).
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
                    let _ = self.reclaim(usize::MAX);
                    let Some(next) = op.step_down(level) else {
                        return Err(err);
                    };
                    if next >= level {
                        return Err(Error::Invalid(
                            "AdaptiveOp::step_down must strictly decrease level",
                        ));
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
}

/// RAII capture guard returned by [`GpuMemoryManager::enter_capture`].
#[must_use = "dropping CaptureGuard immediately exits capture mode"]
pub struct CaptureGuard {
    manager: Arc<GpuMemoryManager>,
}

impl Drop for CaptureGuard {
    fn drop(&mut self) {
        let (lock, cv) = &self.manager.capture_cv;
        let _g = lock.lock().unwrap_or_else(|e| e.into_inner());
        self.manager.capture_depth.fetch_sub(1, Ordering::AcqRel);
        cv.notify_all();
    }
}

/// RAII replay guard returned by [`GpuMemoryManager::enter_replay`].
#[must_use = "dropping ReplayGuard immediately exits replay mode"]
pub struct ReplayGuard {
    manager: Arc<GpuMemoryManager>,
}

impl Drop for ReplayGuard {
    fn drop(&mut self) {
        let (lock, cv) = &self.manager.capture_cv;
        let _g = lock.lock().unwrap_or_else(|e| e.into_inner());
        self.manager.replay_depth.fetch_sub(1, Ordering::AcqRel);
        cv.notify_all();
    }
}

/// Scoped ownership domain on a [`GpuMemoryManager`].
pub struct OwnerHandle {
    manager: Arc<GpuMemoryManager>,
    owner_id: u64,
    label: &'static str,
    regions: Mutex<Vec<Weak<WeightRegion>>>,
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

    /// Reserve a stable-VA 2 MiB [`WeightRegion`] owned by this handle.
    pub fn weight_region(
        &self,
        bytes: usize,
        source: Arc<dyn Source>,
        content_sha: Option<ChunkSha256>,
    ) -> Result<Arc<WeightRegion>> {
        let region = self
            .manager
            .weight_region(bytes, source, Some(self.label), content_sha)?;
        let mut guard = self.regions.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|w| w.strong_count() > 0);
        guard.push(Arc::downgrade(&region));
        Ok(region)
    }

    /// Live region IDs owned strictly by this handle.
    pub fn region_ids(&self) -> Vec<u64> {
        let mut guard = self.regions.lock().unwrap_or_else(|e| e.into_inner());
        let mut ids = Vec::with_capacity(guard.len());
        guard.retain(|w| match w.upgrade() {
            Some(r) => {
                ids.push(r.id());
                true
            }
            None => false,
        });
        ids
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

    /// Demote ONLY this owner's idle `WeightRegion` physical pages, leaving sibling owners untouched.
    pub fn demote_to_host(&self) -> Result<usize> {
        let ids = self.region_ids();
        self.manager.reclaim_regions(&ids, true)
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

/// Query live free GPU VRAM bytes via NVML (or open `GpuMemoryManager` if NVML is absent).
pub fn device_free_bytes(ordinal: i32) -> Option<u64> {
    if let Some(free) = query_nvml_free_bytes(ordinal) {
        return Some(free);
    }
    GpuMemoryManager::get(ordinal)
        .and_then(|m| m.raw_mem_info().ok())
        .map(|(free, _)| free as u64)
}

/// Query live NVML per-process VRAM usage on `ordinal` for `pid`.
pub fn nvml_process_used_bytes(ordinal: i32, pid: u32) -> Option<u64> {
    query_nvml_process_used_bytes(ordinal, pid)
}

/// Snapshot live [`Stats`] for `ordinal` if a [`GpuMemoryManager`] is already open.
pub fn device_stats(ordinal: i32) -> Option<Stats> {
    GpuMemoryManager::get(ordinal).map(|m| m.stats())
}
