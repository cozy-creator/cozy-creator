//! Single-authority per-GPU [`GpuMemoryManager`] with ONE 4-rung `reclaim()` ladder.
//!
//! Replaces all split-brain VRAM authorities (`vram_authority.rs`, `plan_vram_pressure_evictions`,
//! legacy 16 MiB `working.rs`, `cooperative.rs` `/var/tmp` learned files, `cache_owner.rs`,
//! `working/split.rs`, `working/escape.rs`) with ONE deterministic manager per GPU ordinal.
#![forbid(unsafe_code)]

use std::any::{Any, TypeId};
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Debug;
use std::hash::Hash;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};

use crate::backend::{
    CudaBackend, VmmBackend, align_up, next_id, query_nvml_free_bytes,
    query_nvml_process_used_bytes,
};
use crate::chunk_slab::{ChunkSha256, ChunkSlabPool, SlabPoolStats};
use crate::error::{Error, Result};
use crate::hooks::{FnReclaimHook, HookGuard, HookPriority, HookRegistry, ReclaimHook};
use crate::persistent::{
    DirtySlotCheckout, Growth, LargeRange, PendingWaitEntry, PersistentPool, PersistentPoolStats,
};
use crate::regime::{
    DRIVER_ROOM_BYTES, FALLBACK_PHYSICAL_RESERVE_BYTES, MEASURED_BASELINE_SLACK_BYTES, PinClass, PrefixPinSummary,
    RegimeDecision, RegimeInput, select_regime as select_regime_pure,
};
use crate::scratch::{ScratchArena, ScratchArenaCore};
use crate::scrub::{MemoryManagerConfig, ScrubStats};
use crate::weights::{
    ActiveLoopPlan, AheadWorker, LoopOrderTag, LoopPlan, RegionState, Source, WeightRegion,
};

/// Unique identifier for a [`WeightRegion`] on a [`GpuMemoryManager`].
pub type RegionId = u64;

/// Context describing which [`WeightRegion`] triggered a reclaim pass so `varena` can protect
/// same-group [`PinClass::LoopPrefix`] blocks from intra-run `StreamTail` eviction while
/// evicting `StreamTail` blocks in Belady cyclic / MRU ring order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ReclaimRequestor {
    pub(crate) region_id: RegionId,
    pub(crate) pin_class: PinClass,
    pub(crate) loop_group_id: Option<u64>,
    pub(crate) loop_index: Option<usize>,
}

/// Victim selection scope for [`GpuMemoryManager::pick_next_weight_victim`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WeightVictimScope {
    /// Rung 2 Pass 1 (zero GPU sync): all tiers with zero pending fences, excluding same-group
    /// `LoopPrefix`.
    IdleNonSelfPrefix,
    /// Rung 2 Pass 2 (BEFORE Rung 3): active-loop fence pacing (`StreamTail`, then same-group
    /// `LoopPrefix` back-to-front), syncing only the chosen victim's pending fences off-lock.
    /// Leaves pending-fence `PinClass::Evictable` regions for Rung 4 Step C.
    LoopPacingBeforeRung3,
    /// Rung 4 Step C (last resort after Rung 3): all tiers including pending-fence
    /// `PinClass::Evictable` and same-group `LoopPrefix`.
    AllWithFenceWait,
}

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
    /// Thread-local active sets of protected [`RegionId`]s excluded from Rung 2 & Rung 4 weight
    /// eviction (e.g. incoming warm construction regions during pre-invoke `ensure_free_vram`).
    static ACTIVE_PROTECTED_REGIONS: RefCell<Vec<(u64, HashSet<RegionId>)>> =
        const { RefCell::new(Vec::new()) };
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

#[inline]
fn is_region_protected(region_id: RegionId) -> bool {
    ACTIVE_PROTECTED_REGIONS.with(|stack| {
        stack
            .borrow()
            .iter()
            .any(|(_, set)| set.contains(&region_id))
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

/// RAII thread-local guard excluding a set of [`RegionId`]s (e.g. an incoming construction's warm
/// weight regions) from Rung 2 & Rung 4 weight eviction on the current thread until dropped.
#[must_use = "dropping ProtectedRegionsGuard immediately removes weight-region reclaim protection"]
pub struct ProtectedRegionsGuard {
    guard_id: Option<u64>,
}

/// Push a thread-local [`ProtectedRegionsGuard`] excluding every region in `region_ids` from
/// Rung 2 & Rung 4 eviction on the current thread until dropped.
pub fn protect_reclaim_regions(region_ids: &[RegionId]) -> ProtectedRegionsGuard {
    if region_ids.is_empty() {
        return ProtectedRegionsGuard { guard_id: None };
    }
    let guard_id = next_id();
    let set: HashSet<RegionId> = region_ids.iter().copied().collect();
    ACTIVE_PROTECTED_REGIONS.with(|stack| stack.borrow_mut().push((guard_id, set)));
    ProtectedRegionsGuard {
        guard_id: Some(guard_id),
    }
}

impl Drop for ProtectedRegionsGuard {
    fn drop(&mut self) {
        if let Some(id) = self.guard_id.take() {
            ACTIVE_PROTECTED_REGIONS.with(|stack| {
                let mut s = stack.borrow_mut();
                if let Some(pos) = s.iter().rposition(|(gid, _)| *gid == id) {
                    s.remove(pos);
                }
            });
        }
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
        self.allocate_physical_slab_for_region(bytes, protect, None)
    }

    /// Region-aware variant of [`Self::allocate_physical_slab`] propagating [`ReclaimRequestor`]
    /// so driver-OOM reclaim preserves same-group [`PinClass::LoopPrefix`] blocks.
    pub(crate) fn allocate_physical_slab_for_region(
        &mut self,
        bytes: usize,
        protect: ReclaimProtect,
        requestor: Option<ReclaimRequestor>,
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
                // Reclaim own idle weights/ephemera FIRST before surfacing ForeignMemoryPressure
                // on a shared GPU so we never stall while hoarding reclaimable local slabs.
                let _ = self.manager.reclaim_on_stream_opt_with_requestor(
                    bytes,
                    protect,
                    self.stream,
                    requestor,
                )?;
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

    /// Allocate ONE physical slab of `bytes` under this reservation without invoking `reclaim()`.
    pub(crate) fn allocate_physical_slab_no_reclaim(&mut self, bytes: usize) -> Result<u64> {
        self.manager.check_not_poisoned()?;
        if self.manager.is_capturing_for_stream_opt(self.stream) {
            return Err(Error::CaptureMap {
                requested_bytes: bytes,
            });
        }
        match self.manager.backend.create_physical(bytes) {
            Ok(h) => Ok(h),
            Err(err) if err.is_oom() && self.manager.is_shared() => {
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
                Err(err)
            }
            Err(err) => Err(err),
        }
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
///
/// Ordered strictly by real cost (`var-048`):
/// 1. `Rung1ZeroCost`: zero-sync poll of already-completed slabs/retirements + `ZeroCost` hooks
///    (NO `ctx_synchronize()`, NO dropping live/idle scratch, NO clearing LoRA/cuDNN).
/// 2. `Rung2ColdWeights`: evict unpinned already-idle cold `WeightRegion`s ordered furthest-ahead
///    in queue first (`set_upcoming_region_order` / Belady `LoopPlan`, fallback LRU).
/// 3. `Rung3IdleScratchAndEphemera`: trim idle unprotected `ScratchArena`s and release warm
///    ephemera (`HookPriority::WarmCache`: LoRA cache, cuDNN scratch, shared VAE).
/// 4. `Rung4FenceWaitAndRetry`: last-resort individual fence waits on reclaimable candidates
///    (quarantining on error per `var-045`/`var-046`) + `LastResort` hooks. Never `ctx_synchronize()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ReclaimRung {
    None = 0,
    Rung1ZeroCost = 1,
    Rung2ColdWeights = 2,
    Rung3IdleScratchAndEphemera = 3,
    Rung4FenceWaitAndRetry = 4,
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
            1 => ReclaimRung::Rung1ZeroCost,
            2 => ReclaimRung::Rung2ColdWeights,
            3 => ReclaimRung::Rung3IdleScratchAndEphemera,
            4 => ReclaimRung::Rung4FenceWaitAndRetry,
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
    /// Resident physical bytes across all `WeightRegion`s (deduplicated 2 MiB slabs).
    pub weight_resident_bytes: usize,
    /// Mapped physical bytes across all `ScratchArena`s.
    pub scratch_mapped_bytes: usize,
    /// Mapped physical bytes across `PersistentPool` (2 MiB slabs + dedicated 2 MiB ranges).
    pub persistent_mapped_bytes: usize,
    /// Total physical VMM bytes tracked by this `GpuMemoryManager`.
    pub resident_bytes: usize,
    /// Advisory free bytes remaining under `usable_capacity_bytes` and live driver free VRAM.
    pub free_bytes: usize,
    pub reserved_bytes: usize,
    pub pinned_bytes: usize,
    /// Total rounded physical bytes across live [`PinClass::LoopPrefix`] weight regions.
    pub prefix_pinned_bytes: usize,
    /// Total rounded physical bytes across live [`PinClass::StreamTail`] weight regions.
    pub tail_streamed_bytes: usize,
    pub regions: usize,
    pub fills: u64,
    pub filled_bytes: u64,
    pub hits: u64,
    /// Cumulative resident hits reusing an already-used weight region (across steps or warm requests).
    pub warm_reuse_hits: u64,
    pub evictions: u64,
    pub reclaimed_bytes: u64,
    pub poisoned: bool,
}

pub(crate) struct ManagerState {
    pub(crate) persistent: PersistentPool,
    pub(crate) regions: BTreeMap<u64, Weak<WeightRegion>>,
    pub(crate) scratch_arenas: BTreeMap<u64, Weak<ScratchArenaCore>>,
    pub(crate) active_plan: Option<ActiveLoopPlan>,
    /// Queue-level upcoming region priority hint (`region_id -> earliest_position`, where `0` is
    /// needed soonest and larger indices are further ahead and evicted first in Rung 2).
    pub(crate) upcoming_region_positions: HashMap<RegionId, usize>,
    /// Persistent per-loop-group cursor (`group_id -> last_used_index`) updated on every region
    /// use so Belady cyclic distance stays accurate even when no `LoopPlan` is actively armed.
    pub(crate) last_group_cursor: HashMap<u64, usize>,
    pub(crate) vram_cap_bytes: Option<usize>,
}

/// Per-stream CUDA graph capture, replay, and in-flight VMM map coordination state (`var-048`).
#[derive(Default)]
struct CaptureState {
    capturing_streams: HashMap<u64, usize>,
    replaying_streams: HashMap<u64, usize>,
    in_flight_maps: HashMap<u64, usize>,
    capture_pending_streams: HashMap<u64, usize>,
    /// In-flight opt-in zero-on-free / `scrub_free_vram` operations targeting legacy stream `0`.
    /// Always `0` when `zero_vram_on_free == false` outside explicit `scrub_free_vram` (`var-052`).
    in_flight_stream0_zeros: usize,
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

/// RAII guard marking an in-flight opt-in zero-on-free or `scrub_free_vram` `cuMemsetD8Async`
/// operation on `stream` (`var-052`). Never acquired when `zero_vram_on_free == false` during
/// normal execution.
pub(crate) struct StreamZeroOpGuard<'a> {
    manager: &'a GpuMemoryManager,
    stream: u64,
}

impl Drop for StreamZeroOpGuard<'_> {
    fn drop(&mut self) {
        let (lock, cv) = &self.manager.capture_cv;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        if self.stream == 0 {
            st.in_flight_stream0_zeros = st.in_flight_stream0_zeros.saturating_sub(1);
        } else if let Some(cnt) = st.in_flight_maps.get_mut(&self.stream) {
            if *cnt <= 1 {
                st.in_flight_maps.remove(&self.stream);
            } else {
                *cnt -= 1;
            }
        }
        cv.notify_all();
    }
}

/// Unwind-safe RAII guard for off-lock scrubbing of detached dirty idle [`LargeRange`]s (`var-052`).
///
/// Tracks every detached range — remaining, already released, and failed — so even a panic inside
/// a backend `memset_async`/`stream_synchronize`/`unmap`/`release_physical`/`free_va` call commits
/// exact `scrubbing_idle_bytes`, credits completed releases, and quarantines all remaining ranges.
struct ScrubIdleGuard<'a> {
    manager: &'a GpuMemoryManager,
    ranges: Vec<LargeRange>,
    released_bytes: usize,
    released_parts: u64,
    failed_ranges: Vec<LargeRange>,
}

impl Drop for ScrubIdleGuard<'_> {
    fn drop(&mut self) {
        if self.ranges.is_empty() && self.failed_ranges.is_empty() && self.released_bytes == 0 {
            return;
        }
        let mut all_failed = std::mem::take(&mut self.failed_ranges);
        all_failed.append(&mut self.ranges);
        let released_bytes = std::mem::take(&mut self.released_bytes);
        let released_parts = std::mem::take(&mut self.released_parts);
        let err = Error::Poisoned("off-lock dirty idle VRAM scrub aborted before commit".into());
        self.manager.mark_poisoned(&err);
        let mut st = self.manager.state.lock().unwrap_or_else(|e| e.into_inner());
        st.persistent
            .commit_scrubbed_idle(released_bytes, released_parts, all_failed);
        if released_bytes > 0 {
            self.manager.account_persistent_sub(released_bytes);
        }
    }
}

/// Unwind-safe RAII guard for off-lock scrubbing of checked-out dirty free small-slab slots (`var-052`).
struct DirtySlotScrubGuard<'a> {
    manager: &'a GpuMemoryManager,
    slots: Vec<DirtySlotCheckout>,
}

impl Drop for DirtySlotScrubGuard<'_> {
    fn drop(&mut self) {
        if self.slots.is_empty() {
            return;
        }
        let slots = std::mem::take(&mut self.slots);
        let err = Error::Poisoned("off-lock dirty slot VRAM scrub aborted before commit".into());
        self.manager.mark_poisoned(&err);
        let mut st = self.manager.state.lock().unwrap_or_else(|e| e.into_inner());
        st.persistent.finish_dirty_free_slots(slots, false);
    }
}

/// RAII guard for off-lock `PersistentPool` event synchronization in Rung 4.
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
        trim_idle: bool,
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
            let (freed, trim_err) = if trim_idle
                && err.is_none()
                && failed_ids.is_empty()
                && !self.manager.is_poisoned()
            {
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
    zero_vram_on_free: AtomicBool,
    state: Mutex<ManagerState>,
    /// Short-lived lock linearizing atomic VRAM cap checks + `pending_reserved_bytes` updates
    /// (NEVER held across driver calls, event syncs, or reclaim hooks).
    reserve_lock: Mutex<()>,
    /// Device-level external VRAM table (`(ExternalVramKind, tag) -> bytes`, `var-047`/`var-048`).
    external_vram_table: Mutex<BTreeMap<(ExternalVramKind, u64), u64>>,
    own_external_vram_bytes: AtomicUsize,
    /// The part of it that captured graphs and kernels' code take.
    graphs_and_code_bytes: AtomicUsize,
    foreign_external_vram_bytes: AtomicUsize,
    /// Active NCCL-registered VA ranges (`reg_id -> (base_va, bytes)`, `var-047`).
    nccl_pinned_ranges: Mutex<BTreeMap<u64, (u64, usize)>>,
    nccl_pinned_count: AtomicUsize,
    hooks: Arc<HookRegistry>,
    /// Keep the built-in `cuDeviceGraphMemTrim` ZeroCost hook alive for the manager's lifetime.
    _builtin_hooks: Mutex<Vec<HookGuard>>,
    chunk_slabs: Arc<ChunkSlabPool<u64>>,
    ahead: AheadWorker,
    capture_cv: (Mutex<CaptureState>, Condvar),
    has_deferred_persistent_frees: AtomicBool,
    lru_seq: AtomicU64,
    room_epoch: AtomicU64,
    weight_resident_bytes: AtomicUsize,
    scratch_mapped_bytes: AtomicUsize,
    persistent_mapped_bytes: AtomicUsize,
    pending_reserved_bytes: AtomicUsize,
    fills: AtomicU64,
    filled_bytes: AtomicU64,
    hits: AtomicU64,
    warm_reuse_hits: AtomicU64,
    evictions: AtomicU64,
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
        Self::open_with_config(ordinal, MemoryManagerConfig::default())
    }

    /// Open or return the singleton [`GpuMemoryManager`] for CUDA device `ordinal` with explicit
    /// [`MemoryManagerConfig`] (`var-052`).
    ///
    /// If this ordinal was already opened and `config.zero_vram_on_free` is `true`, enables
    /// zero-on-free on the existing manager (never silently disabling it on an already-hardened GPU).
    pub fn open_with_config(ordinal: i32, config: MemoryManagerConfig) -> Result<Arc<Self>> {
        let mut map = global_managers().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = map.get(&ordinal) {
            if config.zero_vram_on_free {
                existing.set_zero_vram_on_free(true);
            }
            return Ok(Arc::clone(existing));
        }
        let backend: Arc<dyn VmmBackend> = Arc::new(CudaBackend::open(ordinal)?);
        let mgr = Self::with_backend_and_config(backend, config);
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
        Self::build_manager(
            backend,
            FALLBACK_PHYSICAL_RESERVE_BYTES,
            false,
            MemoryManagerConfig::default(),
        )
    }

    /// Construct a standalone [`GpuMemoryManager`] with explicit [`MemoryManagerConfig`] (`var-052`).
    pub fn with_backend_and_config(
        backend: Arc<dyn VmmBackend>,
        config: MemoryManagerConfig,
    ) -> Arc<Self> {
        Self::build_manager(backend, FALLBACK_PHYSICAL_RESERVE_BYTES, false, config)
    }

    /// Construct a [`GpuMemoryManager`] with an explicit physical reserve (useful in unit tests).
    pub fn with_backend_and_reserve(
        backend: Arc<dyn VmmBackend>,
        physical_reserve_bytes: usize,
    ) -> Arc<Self> {
        Self::build_manager(
            backend,
            physical_reserve_bytes,
            true,
            MemoryManagerConfig::default(),
        )
    }

    /// Construct a [`GpuMemoryManager`] with an explicit physical reserve and [`MemoryManagerConfig`].
    pub fn with_backend_reserve_and_config(
        backend: Arc<dyn VmmBackend>,
        physical_reserve_bytes: usize,
        config: MemoryManagerConfig,
    ) -> Arc<Self> {
        Self::build_manager(backend, physical_reserve_bytes, true, config)
    }

    fn build_manager(
        backend: Arc<dyn VmmBackend>,
        initial_reserve_bytes: usize,
        custom_reserve: bool,
        config: MemoryManagerConfig,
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
                zero_vram_on_free: AtomicBool::new(config.zero_vram_on_free),
                state: Mutex::new(ManagerState {
                    persistent: PersistentPool::new(gran),
                    regions: BTreeMap::new(),
                    scratch_arenas: BTreeMap::new(),
                    active_plan: None,
                    upcoming_region_positions: HashMap::new(),
                    last_group_cursor: HashMap::new(),
                    vram_cap_bytes: None,
                }),
                reserve_lock: Mutex::new(()),
                external_vram_table: Mutex::new(ext_table),
                own_external_vram_bytes: AtomicUsize::new(initial_ctx),
                graphs_and_code_bytes: AtomicUsize::new(0),
                foreign_external_vram_bytes: AtomicUsize::new(0),
                nccl_pinned_ranges: Mutex::new(BTreeMap::new()),
                nccl_pinned_count: AtomicUsize::new(0),
                hooks,
                _builtin_hooks: Mutex::new(vec![graph_trim_guard]),
                chunk_slabs: Arc::new(ChunkSlabPool::new()),
                ahead: AheadWorker::default(),
                capture_cv: (Mutex::new(CaptureState::default()), Condvar::new()),
                has_deferred_persistent_frees: AtomicBool::new(false),
                lru_seq: AtomicU64::new(1),
                room_epoch: AtomicU64::new(1),
                weight_resident_bytes: AtomicUsize::new(0),
                scratch_mapped_bytes: AtomicUsize::new(0),
                persistent_mapped_bytes: AtomicUsize::new(0),
                pending_reserved_bytes: AtomicUsize::new(0),
                fills: AtomicU64::new(0),
                filled_bytes: AtomicU64::new(0),
                hits: AtomicU64::new(0),
                warm_reuse_hits: AtomicU64::new(0),
                evictions: AtomicU64::new(0),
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

    /// Returns `true` if `stream` is currently undergoing CUDA Graph capture (driver + tracker).
    pub(crate) fn try_begin_stream_zero_op(&self, stream: u64) -> Option<StreamZeroOpGuard<'_>> {
        {
            let mut st = self.capture_cv.0.lock().unwrap_or_else(|e| e.into_inner());
            let blocked = if stream == 0 {
                !st.capturing_streams.is_empty() || !st.capture_pending_streams.is_empty()
            } else {
                st.capturing_streams.get(&stream).copied().unwrap_or(0) > 0
                    || st
                        .capture_pending_streams
                        .get(&stream)
                        .copied()
                        .unwrap_or(0)
                        > 0
                    || st.capturing_streams.get(&0).copied().unwrap_or(0) > 0
                    || st.capture_pending_streams.get(&0).copied().unwrap_or(0) > 0
            };
            if blocked {
                return None;
            }
            if stream == 0 {
                st.in_flight_stream0_zeros += 1;
            } else {
                *st.in_flight_maps.entry(stream).or_insert(0) += 1;
            }
        }
        let guard = StreamZeroOpGuard {
            manager: self,
            stream,
        };
        let driver_capturing = match self.backend.stream_is_capturing(stream) {
            Ok(true) => true,
            Ok(false) => false,
            Err(Error::Cuda { code, .. }) if Error::is_capture_cu_result(code) => true,
            Err(_) => false,
        };
        if driver_capturing {
            return None;
        }
        Some(guard)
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

    /// Push a thread-local [`ProtectedRegionsGuard`] excluding `region_ids` from Rung 2 & Rung 4
    /// weight eviction on the current thread until dropped.
    pub fn protect_regions(&self, region_ids: &[RegionId]) -> ProtectedRegionsGuard {
        protect_reclaim_regions(region_ids)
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
    pub(crate) fn record_weight_hit(&self, is_warm_reuse: bool) {
        self.hits.fetch_add(1, Ordering::Relaxed);
        if is_warm_reuse {
            self.warm_reuse_hits.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[inline]
    pub(crate) fn record_weight_fill(&self, bytes: u64) {
        self.fills.fetch_add(1, Ordering::Relaxed);
        self.filled_bytes.fetch_add(bytes, Ordering::Relaxed);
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

    /// Returns `true` if opt-in async zero-on-free VRAM sanitization is enabled (`var-052`).
    #[inline]
    pub fn is_zero_vram_on_free(&self) -> bool {
        self.zero_vram_on_free.load(Ordering::Acquire)
    }

    /// Enable or disable opt-in async zero-on-free VRAM sanitization (`var-052`).
    #[inline]
    pub fn set_zero_vram_on_free(&self, enabled: bool) {
        self.zero_vram_on_free.store(enabled, Ordering::Release);
    }

    /// Set or clear the optional `--vram-cap` ceiling on this GPU.
    pub fn set_vram_cap(&self, cap_bytes: Option<usize>) {
        let needs_dirty_scrub = {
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
                        return;
                    }
                    self.is_zero_vram_on_free() && st.persistent.has_dirty_idle()
                } else {
                    false
                }
            } else {
                false
            }
        };
        if needs_dirty_scrub {
            let _ = self.scrub_dirty_idle_persistent_off_lock(usize::MAX, false);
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
        let mut graphs_and_code: u64 = 0;
        for (&(kind, _), &bytes) in table {
            if kind == ExternalVramKind::ForeignProcess {
                foreign = foreign.saturating_add(bytes);
            } else {
                own = own.saturating_add(bytes);
            }
            if matches!(kind, ExternalVramKind::GraphExec | ExternalVramKind::ModuleCode) {
                graphs_and_code = graphs_and_code.saturating_add(bytes);
            }
        }
        self.graphs_and_code_bytes
            .store(usize::try_from(graphs_and_code).unwrap_or(usize::MAX), Ordering::Release);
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
                let vmm_mapped = self
                    .weight_resident_bytes
                    .load(Ordering::Acquire)
                    .saturating_add(self.scratch_mapped_bytes.load(Ordering::Acquire))
                    .saturating_add(self.persistent_mapped_bytes.load(Ordering::Acquire));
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

    /// How much of the reserve stands only for libraries that aren't loaded yet. Loading them frees most of it, so a run
    /// that lacks no more than this isn't to be refused before.
    pub fn unmeasured_reserve_bytes(&self) -> usize {
        match self.custom_reserve || self.is_baseline_measured() {
            true => 0,
            false => FALLBACK_PHYSICAL_RESERVE_BYTES - MEASURED_BASELINE_SLACK_BYTES,
        }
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

    /// What Cozy's models and what they keep could have of this GPU at most, whatever holds it now: all of it, or its cap, but for the
    /// CUDA libraries' own and the slack.
    pub fn model_ceiling_bytes(&self) -> usize {
        let capped = self.vram_cap_bytes().map_or(self.total_vram_bytes, |cap| cap.min(self.total_vram_bytes));
        let libraries = self.external_vram_bytes_by_kind(ExternalVramKind::LibraryBaseline) as usize;
        capped.saturating_sub(self.safety_slack_bytes()).saturating_sub(libraries)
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

    /// Protect `[base_va .. base_va + bytes)` from unmapping by `reclaim()`, `trim_fast()`,
    /// `trim_tail()`, `unmap_physical()`, `reclaim_regions()`, Pause, and Tier-2 suspend until
    /// [`Self::unregister_nccl_pinned_range`] is called (`var-047`).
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

    /// Highest byte offset inside `[arena_base_va .. arena_base_va + mapped_bytes)` covered by
    /// any active NCCL-pinned range (`0` if none overlaps).
    pub(crate) fn highest_nccl_pinned_end_offset(
        &self,
        arena_base_va: u64,
        mapped_bytes: usize,
    ) -> usize {
        if mapped_bytes == 0 || self.nccl_pinned_count.load(Ordering::Acquire) == 0 {
            return 0;
        }
        let arena_end = arena_base_va.saturating_add(mapped_bytes as u64);
        let map = self
            .nccl_pinned_ranges
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut max_end_offset = 0usize;
        for &(r_start, r_len) in map.values() {
            let r_end = r_start.saturating_add(r_len as u64);
            if arena_base_va < r_end && r_start < arena_end {
                let clamped_end = r_end.min(arena_end);
                let off = usize::try_from(clamped_end.saturating_sub(arena_base_va))
                    .unwrap_or(mapped_bytes);
                if off > max_end_offset {
                    max_end_offset = off;
                }
            }
        }
        max_end_offset
    }

    /// Declare upcoming queue region order for Rung 2 (`ColdWeights`) Belady eviction (`var-048`):
    /// regions appearing earlier in `order` are needed soonest; regions appearing furthest ahead
    /// in `order` are evicted first (after any completely unscheduled regions). Pass `&[]` to
    /// clear the hint and fall back to active `LoopPlan` / LRU.
    pub fn set_upcoming_region_order(&self, order: &[RegionId]) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.upcoming_region_positions.clear();
        for (pos, &id) in order.iter().enumerate() {
            st.upcoming_region_positions.entry(id).or_insert(pos);
        }
    }

    /// Clear any previously declared upcoming region order hint.
    pub fn clear_upcoming_region_order(&self) {
        self.set_upcoming_region_order(&[]);
    }

    /// Request that an ordered block sequence `regions` keep a [`PinClass::LoopPrefix`] prefix
    /// (`0..K`) resident and stream a [`PinClass::StreamTail`] tail (`K..N`) within
    /// `budget_bytes` (reserving 1 streaming slot when `total > budget_bytes`).
    ///
    /// - If `sum(regions) <= budget_bytes`, ALL regions `0..N` are classified `LoopPrefix`
    ///   (`full_resident = true`, `streamed_count = 0`).
    /// - Otherwise, the largest prefix `0..K` such that `sum(0..K) + max(K..N) <= budget_bytes`.
    /// - A request, not an override: varena stays the authority. A [`LoopPlan`] activation that
    ///   finds the phase over its live budget recomputes the classes, and reclaim may still evict
    ///   the prefix under pressure.
    pub fn pin_loop_prefix(&self, regions: &[RegionId], budget_bytes: usize) -> PrefixPinSummary {
        self.pin_loop_prefix_with_stream_slots(regions, budget_bytes, 1)
    }

    /// Same as [`Self::pin_loop_prefix`], reserving `stream_slots` concurrent streaming window
    /// slots (`>= 1`, e.g. `2` for double-buffered async prefetch) whenever the full sequence
    /// exceeds `budget_bytes`.
    pub fn pin_loop_prefix_with_stream_slots(
        &self,
        regions: &[RegionId],
        budget_bytes: usize,
        stream_slots: usize,
    ) -> PrefixPinSummary {
        let resolved: Vec<Arc<WeightRegion>> = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let mut seen = HashSet::with_capacity(regions.len());
            let mut out = Vec::with_capacity(regions.len());
            for &id in regions {
                if seen.insert(id)
                    && let Some(reg) = st.regions.get(&id).and_then(Weak::upgrade)
                {
                    out.push(reg);
                }
            }
            out
        };
        self.apply_loop_prefix_auto(next_id(), &resolved, budget_bytes, stream_slots)
    }

    /// Compute live weight budget available for automatic `LoopPlan` prefix partitioning:
    /// `usable_capacity_bytes - scratch - persistent - other_resident_high_weights`. Other
    /// constructions' prefixes are idle cache that yields to this phase, so are not subtracted.
    pub(crate) fn auto_prefix_weight_budget_for(&self, phase_regions: &[Arc<WeightRegion>]) -> usize {
        let phase_ids: HashSet<RegionId> = phase_regions.iter().map(|r| r.id()).collect();
        let other_protected_bytes: usize = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.regions
                .values()
                .filter_map(Weak::upgrade)
                .filter(|r| !phase_ids.contains(&r.id()) && r.holds_contents() && r.is_high())
                .map(|r| r.rounded_bytes())
                .fold(0usize, usize::saturating_add)
        };
        let scratch = self.scratch_mapped_bytes.load(Ordering::Acquire);
        let persistent = self.persistent_mapped_bytes.load(Ordering::Acquire);
        self.usable_capacity_bytes()
            .saturating_sub(scratch)
            .saturating_sub(persistent)
            .saturating_sub(other_protected_bytes)
    }

    pub(crate) fn apply_loop_prefix_auto(
        &self,
        group_id: u64,
        regions: &[Arc<WeightRegion>],
        budget_bytes: usize,
        stream_slots: usize,
    ) -> PrefixPinSummary {
        let n = regions.len();
        if n == 0 {
            return PrefixPinSummary::default();
        }
        let sizes: Vec<usize> = regions.iter().map(|r| r.rounded_bytes()).collect();
        let total_bytes = sizes.iter().copied().fold(0usize, usize::saturating_add);

        let (pinned_count, prefix_pinned_bytes, tail_streamed_bytes, reserved_window, full_resident) =
            if total_bytes <= budget_bytes {
                (n, total_bytes, 0usize, 0usize, true)
            } else {
                let slots = stream_slots.max(1);
                // Precompute suffix maximum block size (`suffix_max[k] = max_{j >= k} sizes[j]`).
                let mut suffix_max = vec![0usize; n + 1];
                for i in (0..n).rev() {
                    suffix_max[i] = suffix_max[i + 1].max(sizes[i]);
                }
                // Find maximum prefix `k < n` where `prefix_sum + slots * suffix_max[k] <= budget_bytes`.
                // `suffix_max` shrinks as `k` grows, so a longer prefix can fit after a shorter one
                // does not (a large shared region ahead of small blocks): scan until the prefix
                // alone exceeds the budget.
                let mut prefix_sum = 0usize;
                let mut best_k = 0usize;
                let mut best_prefix_bytes = 0usize;
                let mut best_window = suffix_max[0].saturating_mul(slots);
                for k in 0..n {
                    let window = suffix_max[k].saturating_mul(slots);
                    if prefix_sum.saturating_add(window) <= budget_bytes {
                        best_k = k;
                        best_prefix_bytes = prefix_sum;
                        best_window = window;
                    }
                    prefix_sum = prefix_sum.saturating_add(sizes[k]);
                    if prefix_sum > budget_bytes {
                        break;
                    }
                }
                (
                    best_k,
                    best_prefix_bytes,
                    total_bytes.saturating_sub(best_prefix_bytes),
                    best_window,
                    false,
                )
            };

        for (idx, reg) in regions.iter().enumerate() {
            let class = if idx < pinned_count {
                PinClass::LoopPrefix
            } else {
                PinClass::StreamTail
            };
            reg.set_pin_class_auto(class);
            reg.set_loop_order_if_unset(LoopOrderTag {
                group_id,
                index: idx,
                total: n,
            });
        }

        PrefixPinSummary {
            total_regions: n,
            pinned_count,
            streamed_count: n.saturating_sub(pinned_count),
            prefix_pinned_bytes,
            tail_streamed_bytes,
            reserved_stream_window_bytes: reserved_window,
            full_resident,
        }
    }

    /// Measured usable VRAM capacity available for VMM slabs on this GPU:
    /// `min(vram_cap, nvml_free_at_open) - safety_slack - own_external_vram_bytes`
    /// (covering `LibraryBaseline`, `ModuleCode`, `GraphExec`, `NcclComm`). Graphs and code lie in the slack as far as it holds
    /// them beside [`DRIVER_ROOM_BYTES`], so that a plan which fits goes on fitting once it's captured.
    pub fn usable_capacity_bytes(&self) -> usize {
        let in_slack = self.safety_slack_bytes() - self.slack_left_bytes();
        self.effective_ceiling_bytes()
            .saturating_sub(self.own_external_vram_bytes.load(Ordering::Acquire).saturating_sub(in_slack))
    }

    /// The slack without the graphs and code that lie in it: what has to stay really free beside everything else.
    fn slack_left_bytes(&self) -> usize {
        let slack = self.safety_slack_bytes();
        slack - self.graphs_and_code_bytes.load(Ordering::Acquire).min(slack.saturating_sub(DRIVER_ROOM_BYTES))
    }

    /// What the driver itself can still take here, for graphs, kernels' code and local memory: what is really free, and with a
    /// cap no more than that leaves.
    pub fn driver_room_bytes(&self) -> usize {
        let free = self.backend.mem_info().map_or(usize::MAX, |(free, _)| free);
        self.vram_cap_bytes()
            .map_or(free, |cap| free.min(cap.saturating_sub(self.total_accounted_bytes())))
    }

    /// What more captured graphs may take here: what the slack still holds of them, and of what is free beyond that all but the
    /// driver's room. A plan that fills the card needs the rest again in its next step.
    pub fn room_for_graphs(&self) -> usize {
        let left_there = self.slack_left_bytes().saturating_sub(DRIVER_ROOM_BYTES);
        let unused = self.usable_capacity_bytes().saturating_sub(self.tracked_resident_bytes());
        let beyond = unused.saturating_sub(DRIVER_ROOM_BYTES);
        self.driver_room_bytes().saturating_sub(DRIVER_ROOM_BYTES).min(left_there + beyond)
    }

    /// Total physical VMM bytes currently mapped or reserved in-flight by this manager
    /// (`weights + scratch + persistent + pending_reservations`).
    pub fn tracked_resident_bytes(&self) -> usize {
        self.weight_resident_bytes
            .load(Ordering::Acquire)
            .saturating_add(self.scratch_mapped_bytes.load(Ordering::Acquire))
            .saturating_add(self.persistent_mapped_bytes.load(Ordering::Acquire))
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
        let slack = self.slack_left_bytes();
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
        let slack = self.slack_left_bytes();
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
            .saturating_sub(self.idle_bytes_beside(owner_id))
    }

    /// What the hooks of other owners than `owner_id` would give back.
    pub fn idle_bytes_beside(&self, owner_id: Option<u64>) -> usize {
        self.hooks.reclaimable_bytes_beside(owner_id)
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

    /// Reserve a fixed-VA 2 MiB [`ScratchArena`] bound to `stream` for per-stream capture isolation
    /// (`var-048`).
    pub fn scratch_arena_on_stream(
        self: &Arc<Self>,
        reserve_bytes: usize,
        stream: u64,
    ) -> Result<ScratchArena> {
        ScratchArena::reserve_on_stream(self, reserve_bytes, stream)
    }

    /// Enter per-stream CUDA Graph capture mode on `stream` (`var-048`):
    /// 1. Marks `stream` pending capture so no new VMM maps can begin on `stream` and no new
    ///    lookahead prefetches are queued.
    /// 2. Stops and **joins** any active background lookahead worker (`AheadWorker::stop_and_wait_all`)
    ///    so zero background maps remain in flight when capture starts.
    /// 3. Waits for any in-flight replay or VMM map on `stream` to settle (`in_flight_maps[stream] == 0`),
    ///    closing the TOCTOU gap completely.
    /// 4. Marks ONLY `stream` capturing — sibling streams on the same GPU remain free to run
    ///    `use_on`, scratch growth, and persistent allocations without [`Error::CaptureMap`].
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

        // Join/drain any active background lookahead worker BEFORE capture begins so zero maps
        // remain in flight!
        self.ahead.stop_and_wait_all();

        let (lock, cv) = &self.capture_cv;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        while st.replaying_streams.get(&stream).copied().unwrap_or(0) > 0
            || st.in_flight_maps.get(&stream).copied().unwrap_or(0) > 0
            || st.in_flight_stream0_zeros > 0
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
                let err = mgr_st.persistent.flush_deferred_fences(
                    &self.backend,
                    |s| self.is_stream_capturing_live(s),
                    |s| self.try_begin_stream_zero_op(s),
                );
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
        if self.is_zero_vram_on_free() {
            // When zero-on-free is active, allocations freed under zero-on-free are already zeroed
            // before their fence completes and unmap atomically under this single lock. Any legacy
            // dirty ranges (freed prior to enabling zero-on-free) are left for off-lock scrub.
            st.persistent.trim_idle_clean(&self.backend, target, |va, len| {
                self.is_va_range_nccl_pinned(va, len)
            })
        } else {
            // Exact original single-lock path: zero extra driver calls, zero accounting gap.
            st.persistent.trim_idle(&self.backend, target, |va, len| {
                self.is_va_range_nccl_pinned(va, len)
            })
        }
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
            |s| self.try_begin_stream_zero_op(s),
            |va, len| self.is_va_range_nccl_pinned(va, len),
        );
        self.has_deferred_persistent_frees
            .store(st.persistent.has_deferred_frees(), Ordering::Release);
        res
    }

    /// Off-lock zero + `cuStreamSynchronize(0)` + unmap for any dirty idle persistent ranges/slabs
    /// (`scrub_free_vram` or post-toggle dirty scrub, `var-052`).
    ///
    /// Detached bytes remain counted in `PersistentPool::idle_mapped_bytes` via
    /// `scrubbing_idle_bytes` so `bytes_in_use_for` never inflates for concurrent sessions.
    fn scrub_dirty_idle_persistent_off_lock(
        &self,
        target_bytes: usize,
        holding_stream0_guard: bool,
    ) -> Result<(usize, usize, usize)> {
        if target_bytes == 0 {
            return Ok((0, 0, 0));
        }
        self.check_not_poisoned()?;
        let _zero_guard = if holding_stream0_guard {
            None
        } else {
            let Some(g) = self.try_begin_stream_zero_op(0) else {
                return Ok((0, 0, 0));
            };
            Some(g)
        };
        let mut guard = ScrubIdleGuard {
            manager: self,
            ranges: {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                st.persistent.detach_dirty_idle(target_bytes, |va, len| {
                    self.is_va_range_nccl_pinned(va, len)
                })
            },
            released_bytes: 0,
            released_parts: 0,
            failed_ranges: Vec::new(),
        };
        if guard.ranges.is_empty() {
            return Ok((0, 0, 0));
        }

        let mut zeroed_bytes = 0usize;
        let mut ranges_zeroed = 0usize;
        for range in &guard.ranges {
            let bytes = range.physical_bytes();
            if let Err(err) = self.backend.memset_async(range.va, 0, bytes, 0) {
                let failed = std::mem::take(&mut guard.ranges);
                self.mark_poisoned(&err);
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                st.persistent.commit_scrubbed_idle(0, 0, failed);
                return Err(err);
            }
            zeroed_bytes = zeroed_bytes.saturating_add(bytes);
            ranges_zeroed += 1;
        }
        if let Err(err) = self.backend.stream_synchronize(0) {
            let failed = std::mem::take(&mut guard.ranges);
            self.mark_poisoned(&err);
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.persistent.commit_scrubbed_idle(0, 0, failed);
            return Err(err);
        }

        let mut first_err: Option<Error> = None;
        while let Some(range) = guard.ranges.last() {
            let phys = range.physical_bytes();
            let parts_len = range.parts.len() as u64;
            let release = || {
                let mut at = range.va;
                for &(handle, bytes) in &range.parts {
                    self.backend.unmap(at, bytes)?;
                    self.backend.release_physical(handle)?;
                    at += bytes as u64;
                }
                self.backend.free_va(range.va, range.reserved_bytes)
            };
            let res = release();
            let range = guard.ranges.pop().expect("range peeked via last()");
            match res {
                Ok(()) => {
                    guard.released_bytes = guard.released_bytes.saturating_add(phys);
                    guard.released_parts += parts_len;
                }
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                    guard.failed_ranges.push(range);
                }
            }
        }
        let released_bytes = std::mem::take(&mut guard.released_bytes);
        let released_parts = std::mem::take(&mut guard.released_parts);
        let failed_ranges = std::mem::take(&mut guard.failed_ranges);
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.persistent
                .commit_scrubbed_idle(released_bytes, released_parts, failed_ranges);
            if released_bytes > 0 {
                self.account_persistent_sub(released_bytes);
            }
        }
        if let Some(err) = first_err {
            self.mark_poisoned(&err);
            return Err(err);
        }
        Ok((released_bytes, zeroed_bytes, ranges_zeroed))
    }

    /// Explicitly scrub and release all idle/reclaimable persistent GPU VRAM (`var-052` / `cr-721`).
    ///
    /// Safe to invoke regardless of whether `zero_vram_on_free` was enabled during execution:
    /// 1. Refuses cleanly with [`Error::CaptureMap`] if any stream is undergoing CUDA Graph capture
    ///    (and guards against concurrent `enter_capture` until scrubbing finishes).
    /// 2. Runs `WarmCache` and `LastResort` reclaim hooks so cached workspace/graph buffers return
    ///    to [`PersistentPool`].
    /// 3. Synchronizes all pending persistent stream fences off-lock without unmapping dirty ranges.
    /// 4. Zero-fills every dirty idle slab/range and dirty free small-slab slot on stream `0`,
    ///    synchronizes stream `0`, and unmaps/releases all idle slabs and ranges (preserving live
    ///    allocations and NCCL-pinned ranges).
    /// 5. Runs `ZeroCost` hooks (`cuDeviceGraphMemTrim`) last so retired `CUgraphExec` pools are
    ///    trimmed in the same pass.
    pub fn scrub_free_vram(&self) -> Result<ScrubStats> {
        self.check_not_poisoned()?;
        if is_in_reclaim_hook() {
            return Err(Error::Invalid(
                "recursive varena scrub_free_vram inside ReclaimHook is forbidden",
            ));
        }
        let _scrub_guard = self
            .try_begin_stream_zero_op(0)
            .ok_or(Error::CaptureMap { requested_bytes: 0 })?;

        let mut stats = ScrubStats::default();

        // 1. Drain WarmCache and LastResort reclaim hooks first so cached scratch/workspaces and
        //    CUgraphExec slots are released before syncing fences and unmapping idle slabs.
        for prio in [HookPriority::WarmCache, HookPriority::LastResort] {
            let _ = self.run_hooks_off_lock(prio, usize::MAX, ReclaimProtect::NONE);
        }

        // 2. Flush capture-deferred fences & poll completed fences without non-zeroing unmaps.
        let excluded = self.capturing_stream_set();
        let poll_err = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let res = st.persistent.poll_fences(
                &self.backend,
                &excluded,
                |s| self.is_stream_capturing_live(s),
                // `_scrub_guard` already prevents any stream from entering capture (`in_flight_stream0_zeros >= 1`).
                |s| (!self.is_stream_capturing_live(s)).then_some(()),
                |va, len| self.is_va_range_nccl_pinned(va, len),
            );
            self.has_deferred_persistent_frees
                .store(st.persistent.has_deferred_frees(), Ordering::Release);
            res
        };
        if let Some(err) = poll_err {
            self.mark_poisoned(&err);
            return Err(err);
        }

        // 3. Synchronize all remaining pending persistent fences off-lock WITHOUT unmapping dirty
        //    ranges so Step 4 can zero them before unmapping.
        let _ = self.sync_pending_persistent_off_lock_inner(usize::MAX, &excluded, false)?;

        // 4. Zero + synchronize stream 0 + unmap all dirty idle ranges and empty slabs.
        let (dirty_freed, dirty_zeroed, dirty_ranges) =
            self.scrub_dirty_idle_persistent_off_lock(usize::MAX, true)?;
        stats.bytes_freed = stats.bytes_freed.saturating_add(dirty_freed);
        stats.bytes_zeroed = stats.bytes_zeroed.saturating_add(dirty_zeroed);
        stats.ranges_zeroed = stats.ranges_zeroed.saturating_add(dirty_ranges);

        // 5. Zero any dirty free slots inside partially-live SmallSlabs (preserving live slots).
        let mut slot_guard = DirtySlotScrubGuard {
            manager: self,
            slots: {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                st.persistent
                    .checkout_dirty_free_slots(|va, len| self.is_va_range_nccl_pinned(va, len))
            },
        };
        if !slot_guard.slots.is_empty() {
            let mut slot_zeroed = 0usize;
            let slot_count = slot_guard.slots.len();
            for slot in &slot_guard.slots {
                if let Err(err) = self.backend.memset_async(slot.va, 0, slot.bytes, 0) {
                    let failed = std::mem::take(&mut slot_guard.slots);
                    self.mark_poisoned(&err);
                    let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    st.persistent.finish_dirty_free_slots(failed, false);
                    return Err(err);
                }
                slot_zeroed = slot_zeroed.saturating_add(slot.bytes);
            }
            if let Err(err) = self.backend.stream_synchronize(0) {
                let failed = std::mem::take(&mut slot_guard.slots);
                self.mark_poisoned(&err);
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                st.persistent.finish_dirty_free_slots(failed, false);
                return Err(err);
            }
            let done_slots = std::mem::take(&mut slot_guard.slots);
            {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                st.persistent.finish_dirty_free_slots(done_slots, true);
            }
            stats.bytes_zeroed = stats.bytes_zeroed.saturating_add(slot_zeroed);
            stats.ranges_zeroed = stats.ranges_zeroed.saturating_add(slot_count);
        }

        // 6. Unmap all already-clean idle ranges and empty slabs under one lock.
        let (clean_freed, clean_err) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let (freed, err) = st.persistent.trim_idle_clean(&self.backend, usize::MAX, |va, len| {
                self.is_va_range_nccl_pinned(va, len)
            });
            if freed > 0 {
                self.account_persistent_sub(freed);
            }
            (freed, err)
        };
        if let Some(err) = clean_err {
            self.mark_poisoned(&err);
            return Err(err);
        }
        stats.bytes_freed = stats.bytes_freed.saturating_add(clean_freed);

        // 7. Run ZeroCost hooks (`cuDeviceGraphMemTrim`) LAST so any CUgraphExec pools retired in
        //    Step 1 are trimmed within the same scrub pass.
        let zero_cost_freed =
            self.run_hooks_off_lock(HookPriority::ZeroCost, usize::MAX, ReclaimProtect::NONE);
        stats.bytes_freed = stats.bytes_freed.saturating_add(zero_cost_freed);

        if stats.bytes_freed > 0 {
            self.reclaimed_bytes
                .fetch_add(stats.bytes_freed as u64, Ordering::Relaxed);
            self.refresh_device_ceiling();
        }
        Ok(stats)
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
        let zero_on_free = self.is_zero_vram_on_free();
        let try_reuse = |st: &mut ManagerState, allow_idle| {
            // Already charged to persistent_mapped_bytes. Check for a shrunken ceiling,
            // including reservations and external charges, without recursively locking state.
            if self.total_accounted_bytes() > self.effective_ceiling_for_cap(st.vram_cap_bytes) {
                return None;
            }
            st.persistent.try_alloc_mapped(
                bytes,
                reserve_bytes,
                allow_idle,
                zero_on_free,
                |va, len| self.is_va_range_nccl_pinned(va, len),
            )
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
        let needs_dirty_scrub = {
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
            zero_on_free && st.persistent.has_dirty_idle()
        };
        if needs_dirty_scrub {
            let _ = self.scrub_dirty_idle_persistent_off_lock(usize::MAX, false)?;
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
        let zero_on_free = self.is_zero_vram_on_free();
        let zero_guard = if zero_on_free {
            self.try_begin_stream_zero_op(stream)
        } else {
            None
        };
        let stream_zero_allowed = zero_guard.is_some();
        let res = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let r = st.persistent.drop_on_stream(
                &self.backend,
                ptr,
                stream,
                zero_on_free,
                stream_zero_allowed,
                |s| self.is_stream_capturing_live(s),
                |va, len| self.is_va_range_nccl_pinned(va, len),
            );
            if st.persistent.has_deferred_frees() {
                self.has_deferred_persistent_frees
                    .store(true, Ordering::Release);
            }
            r
        };
        drop(zero_guard);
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
    // Atomic VRAM reservation transaction + ONE cost-ordered 4-rung `reclaim()` ladder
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
    /// 4-rung `reclaim()` ladder for the exact shortfall whenever local cap headroom OR shared-GPU
    /// driver free memory is insufficient (reclaiming own idle weights FIRST before surfacing
    /// [`Error::ForeignMemoryPressure`]).
    pub(crate) fn reserve_vram_with_reclaim_on_stream(
        &self,
        bytes: usize,
        protect: ReclaimProtect,
        stream: Option<u64>,
    ) -> Result<VramReservation<'_>> {
        self.reserve_vram_with_reclaim_on_stream_for_region(bytes, protect, stream, None)
    }

    /// Region-aware variant of [`Self::reserve_vram_with_reclaim_on_stream`]:
    /// 1. Attempts the zero-syscall fast path (`try_reserve_vram_no_reclaim_on_stream`).
    /// 2. If fast-path admission fails with `Error::Exhausted`, FIRST refreshes the live device
    ///    ceiling (`refresh_device_ceiling`) and retries once BEFORE running `reclaim()` so freed
    ///    non-varena allocations (e.g. another process's freed VRAM or cuDNN/DeviceBuf
    ///    ephemera that previously latched `unaccounted_external_bytes`) NEVER trigger unnecessary
    ///    evictions when physical VRAM is free!
    /// 3. Passes `requestor` into the 4-rung `reclaim()` ladder so `StreamTail` refills evict
    ///    sibling `StreamTail` victims in ring order without touching same-group `LoopPrefix`!
    pub(crate) fn reserve_vram_with_reclaim_on_stream_for_region(
        &self,
        bytes: usize,
        protect: ReclaimProtect,
        stream: Option<u64>,
        requestor: Option<ReclaimRequestor>,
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
                // with zero unnecessary weight evictions!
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
            let rep = self.reclaim_on_stream_opt_with_requestor(
                shortfall, protect, stream, requestor,
            )?;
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

    /// Run `f()`; if it fails with an OOM error, run the 4-rung [`Self::reclaim`] for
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

    /// Run **Rung 1 only** (`<1 ms`, zero-sync, zero device stall, zero weight eviction,
    /// zero warm-cache drop):
    /// poll already-completed `PersistentPool` events + unmap empty 2 MiB slabs + poll completed
    /// `WeightRegion` fences + invoke `HookPriority::ZeroCost` hooks off-lock.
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
    /// unmap their completed slabs WITHOUT running Rung 2 weight eviction or Rung 3 scratch /
    /// warm-cache hooks (preserving sibling models' scratch arenas, cuDNN workspaces, and VAE
    /// caches).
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
        let (mut freed, poll_err, needs_dirty_scrub) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let (pool_freed, err) = self.poll_persistent_locked(&mut st, &excluded_streams);
            if pool_freed > 0 {
                self.account_persistent_sub(pool_freed);
            }
            let dirty = err.is_none()
                && self.is_zero_vram_on_free()
                && st.persistent.has_dirty_idle();
            (pool_freed, err, dirty)
        };
        if let Some(err) = poll_err {
            self.mark_poisoned(&err);
            return Err(err);
        }
        if needs_dirty_scrub {
            let (scrub_freed, _, _) =
                self.scrub_dirty_idle_persistent_off_lock(usize::MAX, false)?;
            freed = freed.saturating_add(scrub_freed);
        }
        let synced = self.sync_pending_persistent_off_lock(usize::MAX, &excluded_streams)?;
        freed = freed.saturating_add(synced);
        if freed > 0 {
            self.reclaimed_bytes
                .fetch_add(freed as u64, Ordering::Relaxed);
        }
        Ok(freed)
    }

    /// **ONE cost-ordered 4-rung `reclaim()` ladder** for `target_bytes`:
    /// - **Rung 1 (`Rung1ZeroCost`)**: non-blocking poll of already-completed `PersistentPool`
    ///   slabs & `WeightRegion` fences + `HookPriority::ZeroCost` hooks (`cuDeviceGraphMemTrim`).
    ///   Zero `ctx_synchronize()`, zero scratch trim, zero LoRA/cuDNN drop.
    /// - **Rung 2 (`Rung2ColdWeights`)**: evict unpinned already-idle cold `WeightRegion`s
    ///   ordered furthest-ahead-in-queue first (`set_upcoming_region_order` / `LoopPlan` / LRU),
    ///   skipping NCCL-registered regions (`var-047`). Keeps live scratch, LoRA cache & cuDNN intact.
    /// - **Rung 3 (`Rung3IdleScratchAndEphemera`)**: only if cold weights did not satisfy
    ///   `target_bytes`, tail-trim idle unprotected `ScratchArena`s (never unmapping live or
    ///   NCCL-pinned pages) and run `HookPriority::WarmCache` hooks (LoRA cache / cuDNN / VAE).
    /// - **Rung 4 (`Rung4FenceWaitAndRetry`)**: last resort — sync individual pending fences of
    ///   reclaimable candidate slabs/regions off-lock (quarantining on error per `var-045`/`var-046`),
    ///   then `HookPriority::LastResort` hooks. Never calls `ctx_synchronize()`.
    pub fn reclaim(&self, target_bytes: usize) -> Result<ReclaimReport> {
        self.reclaim_with_protect(target_bytes, ReclaimProtect::NONE)
    }

    /// Run the cost-ordered 4-rung `reclaim()` ladder while explicitly excluding `protect`.
    pub fn reclaim_with_protect(
        &self,
        target_bytes: usize,
        protect: ReclaimProtect,
    ) -> Result<ReclaimReport> {
        self.reclaim_on_stream_opt(target_bytes, protect, None)
    }

    /// Stream-scoped `reclaim()` (`var-048`): refuses with [`Error::CaptureMap`] ONLY if `stream`
    /// itself is capturing. If a sibling stream is capturing, safely skips capturing streams'
    /// scratch arenas and pending events while reclaiming cold weights and idle slabs for `stream`.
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
        self.reclaim_on_stream_opt_with_requestor(target_bytes, protect, stream, None)
    }

    pub(crate) fn reclaim_on_stream_opt_with_requestor(
        &self,
        target_bytes: usize,
        protect: ReclaimProtect,
        stream: Option<u64>,
        requestor: Option<ReclaimRequestor>,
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
        //   - poll completed WeightRegion producer/consumer events (non-blocking)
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
        // Rung 2 (ColdWeights — persistent PinClass + Belady ring eviction):
        //   - Pass 1 (zero sync): evict unpinned idle regions in strict tier order:
        //       Evictable (unscheduled -> upcoming) -> StreamTail (ring/Belady/MRU) ->
        //       active LoopPlan Evictable -> cross-model LoopPrefix (NEVER same-group LoopPrefix!)
        //   - Pass 2 (BEFORE Rung 3): active-loop fence pacing — `StreamTail` (ring/Belady/MRU)
        //       and, last, same-group `LoopPrefix` back-to-front (syncing only the chosen victim's
        //       events off-lock). Leaves pending-fence `PinClass::Evictable` regions for Rung 4
        //       Step C so Rung 3 WarmCache hooks and Rung 4 persistent fence waits run first.
        //       Evicting a loop weight never invalidates a captured graph; Rung 3 can.
        // ------------------------------------------------------------------
        report.rung_reached = 2;
        let rem2 = target_bytes.saturating_sub(report.reclaimed_bytes);
        let (r2_bytes, evicted2) = self.run_rung2_cold_weights(rem2, requestor)?;
        report.rung2_bytes = r2_bytes;
        report.evicted_regions = report.evicted_regions.saturating_add(evicted2);
        report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(r2_bytes);
        if report.reclaimed_bytes >= target_bytes {
            self.reclaimed_bytes
                .fetch_add(report.reclaimed_bytes as u64, Ordering::Relaxed);
            return Ok(report);
        }

        // ------------------------------------------------------------------
        // Rung 3 (IdleScratchAndEphemera):
        //   - only if cold weights did not satisfy target_bytes:
        //   - trim idle unprotected ScratchArenas (live scratch protected by ScratchUseGuard;
        //     NCCL-pinned ranges protected by `var-047`; capturing streams skipped)
        //   - invoke HookPriority::WarmCache hooks strictly OFF-LOCK (LoRA cache / cuDNN / VAE)
        //   - non-blocking poll of any PersistentPool frees released by WarmCache hooks
        // ------------------------------------------------------------------
        report.rung_reached = 3;
        let rem3 = target_bytes.saturating_sub(report.reclaimed_bytes);
        let scratch = self.run_rung3_idle_scratch_and_ephemera(rem3, protect, &excluded_streams)?;
        let mut warm = self.hooks.snapshot(HookPriority::WarmCache);
        warm.retain(|h| !is_hook_owner_protected(h.owner_id(), protect));
        warm.reverse();
        let remaining = if target_bytes == usize::MAX {
            target_bytes
        } else {
            rem3.saturating_sub(scratch)
        };
        let released = self.reclaim_warm_owners(&mut warm, remaining, &excluded_streams, false)?;
        report.rung3_bytes = scratch.saturating_add(released);
        report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(report.rung3_bytes);
        if report.reclaimed_bytes >= target_bytes {
            self.reclaimed_bytes
                .fetch_add(report.reclaimed_bytes as u64, Ordering::Relaxed);
            return Ok(report);
        }

        // ------------------------------------------------------------------
        // Rung 4 (FenceWaitAndRetry — last resort, NEVER `ctx_synchronize()`):
        //   - sync ONLY individual pending fences of reclaimable PersistentPool slabs &
        //     candidate WeightRegions strictly OFF-LOCK (propagating fence errors -> quarantine!)
        //   - retries weight eviction across all tiers (including pending-fence `Evictable` and
        //     same-group `LoopPrefix`) after Rung 3 / Step A released persistent buffers and pins
        //   - invoke HookPriority::LastResort hooks strictly OFF-LOCK
        // ------------------------------------------------------------------
        report.rung_reached = 4;
        let rem4 = target_bytes.saturating_sub(report.reclaimed_bytes);
        let (r4_bytes, evicted4) = self.run_rung4_fence_wait_and_retry(
            rem4,
            &mut warm,
            target_bytes == usize::MAX,
            protect,
            &excluded_streams,
            requestor,
        )?;
        report.rung4_bytes = r4_bytes;
        report.evicted_regions = report.evicted_regions.saturating_add(evicted4);
        report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(r4_bytes);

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
        let (mut freed, mut first_err, live_regions, needs_dirty_scrub) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let (pool_freed, pool_err) =
                self.poll_persistent_up_to_locked(&mut st, excluded_streams, target_bytes);
            if pool_freed > 0 {
                self.account_persistent_sub(pool_freed);
            }

            let mut regions = Vec::new();
            st.regions.retain(|_, w| match w.upgrade() {
                Some(r) => {
                    regions.push(r);
                    true
                }
                None => false,
            });
            let dirty = pool_err.is_none()
                && pool_freed < target_bytes
                && self.is_zero_vram_on_free()
                && st.persistent.has_dirty_idle();
            (pool_freed, pool_err, regions, dirty)
        };
        if let Some(ref err) = first_err {
            self.mark_poisoned(err);
        }
        if needs_dirty_scrub {
            let rem = if target_bytes == usize::MAX {
                usize::MAX
            } else {
                target_bytes.saturating_sub(freed)
            };
            match self.scrub_dirty_idle_persistent_off_lock(rem, false) {
                Ok((scrub_freed, _, _)) => freed = freed.saturating_add(scrub_freed),
                Err(err) if first_err.is_none() => first_err = Some(err),
                Err(_) => {}
            }
        }

        // Non-blocking poll of async fill retirements AND consumer events strictly off-lock
        // so already-completed regions become immediately evictable in Rung 2 with zero sync!
        for r in &live_regions {
            if let Err(err) = r.poll_pending_retire()
                && first_err.is_none()
            {
                first_err = Some(err);
            }
            if let Err(err) = r.poll_consumer_events()
                && first_err.is_none()
            {
                first_err = Some(err);
            }
        }
        if let Some(err) = first_err {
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

    fn evict_weight_victim(&self, region: &Arc<WeightRegion>) -> usize {
        // Off-lock D2H capture into host RAM if `evict_capture_needed` is set.
        if region.evict_capture_needed() {
            let Some(temp_pin) = region.try_pin_for_evict_capture() else {
                return 0;
            };
            let cap_res = region.source.capture_before_evict(&temp_pin);
            drop(temp_pin);
            match cap_res {
                Ok(()) => {
                    region.set_evict_capture_needed(false);
                }
                Err(_) => {
                    // Preserve `evict_capture_needed` and keep resident; try next victim.
                    return 0;
                }
            }
        }
        region.unmap_if_unpinned_and_clear()
    }

    fn run_rung2_cold_weights(
        &self,
        target_bytes: usize,
        requestor: Option<ReclaimRequestor>,
    ) -> Result<(usize, usize)> {
        let mut freed = 0usize;
        let mut evicted = 0usize;
        let mut skipped: BTreeSet<u64> = BTreeSet::new();

        // Pass 1 (zero GPU sync): evict already-idle cold weights in strict 5-tier priority
        // order (Evictable -> StreamTail -> active LoopPlan Evictable -> cross-model LoopPrefix),
        // NEVER evicting same-group `LoopPrefix` blocks!
        while freed < target_bytes {
            let victim = self.pick_next_weight_victim(
                &skipped,
                WeightVictimScope::IdleNonSelfPrefix,
                requestor,
            );
            let Some(region) = victim else {
                break;
            };
            skipped.insert(region.id());

            let released = self.evict_weight_victim(&region);
            if released > 0 {
                freed = freed.saturating_add(released);
                evicted += 1;
                self.evictions.fetch_add(1, Ordering::Relaxed);
            }
        }

        // Pass 2 (BEFORE Rung 3): active-loop fence pacing — when CUDA Graph replay races ahead
        // of the GPU, every `StreamTail` candidate still has a pending consumer event; sync ONLY
        // the chosen victim's events off-lock. Same-group `LoopPrefix` goes last, back-to-front,
        // so lookahead or activation growth shrinks the prefix instead of trimming scratch /
        // firing WarmCache hooks (Rung 3). Pending-fence `PinClass::Evictable` regions stay
        // deferred to Rung 4 Step C so WarmCache persistent frees are waited on first.
        while freed < target_bytes {
            let victim = self.pick_next_weight_victim(
                &skipped,
                WeightVictimScope::LoopPacingBeforeRung3,
                requestor,
            );
            let Some(region) = victim else {
                break;
            };
            skipped.insert(region.id());

            region.sync_pending_fences_off_lock()?;
            let released = self.evict_weight_victim(&region);
            if released > 0 {
                freed = freed.saturating_add(released);
                evicted += 1;
                self.evictions.fetch_add(1, Ordering::Relaxed);
            }
        }

        Ok((freed, evicted))
    }

    fn run_rung3_idle_scratch_and_ephemera(
        &self,
        target_bytes: usize,
        protect: ReclaimProtect,
        excluded_streams: &HashSet<u64>,
    ) -> Result<usize> {
        let mut freed = 0usize;

        // Step A: snapshot idle, unprotected ScratchArenas not bound to a capturing stream.
        let idle_arenas: Vec<(u64, Arc<ScratchArenaCore>)> = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let mut arenas = Vec::new();
            st.scratch_arenas.retain(|_, w| match w.upgrade() {
                Some(a) => {
                    if !is_scratch_arena_protected(a.id, protect)
                        && !excluded_streams.contains(&a.stream())
                        && a.is_idle_and_unfrozen()
                        && a.mapped_bytes() > 0
                    {
                        arenas.push((a.generation(), a));
                    }
                    true
                }
                None => false,
            });
            arenas
        };

        // Tail-trim idle, unprotected ScratchArenas strictly off-lock (each arena rechecks
        // idleness, generation, capture state, and NCCL-pinned VA ranges under its own lock!).
        let gran = self.granularity();
        for (expected_gen, arena) in idle_arenas {
            if freed >= target_bytes {
                break;
            }
            if is_scratch_arena_protected(arena.id, protect) {
                continue;
            }
            let rem = target_bytes.saturating_sub(freed);
            let mapped = arena.mapped_bytes();
            let keep = if rem >= mapped {
                0
            } else {
                let trim_req = align_up(rem, gran).unwrap_or(mapped);
                mapped.saturating_sub(trim_req)
            };
            if let Ok(n) = arena.trim_tail_if_idle(keep, expected_gen) {
                freed = freed.saturating_add(n);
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
            let (confirmed, err, waiting, needs_dirty_scrub) = {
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
                let dirty = err.is_none()
                    && n < poll_target
                    && self.is_zero_vram_on_free()
                    && st.persistent.has_dirty_idle();
                (n, err, waiting, dirty)
            };
            if confirmed > 0 {
                self.account_persistent_sub(confirmed);
                freed = freed.saturating_add(confirmed);
            }
            if let Some(err) = err {
                self.mark_poisoned(&err);
                return Err(err);
            }
            if needs_dirty_scrub && freed < target {
                let rem = if target == usize::MAX {
                    usize::MAX
                } else {
                    target.saturating_sub(freed)
                };
                let (scrub_freed, _, _) =
                    self.scrub_dirty_idle_persistent_off_lock(rem, false)?;
                freed = freed.saturating_add(scrub_freed);
            }
            if freed >= target {
                break;
            }
            let after = hook.reclaimable_bytes();
            if after > 0 && after < before {
                hooks.push(hook);
            }
            // Never suppress another victim just because some pending buffers
            // have a large logical size. Wait in rung 4, then check real credit.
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
        self.sync_pending_persistent_off_lock_inner(target_bytes, excluded_streams, true)
    }

    fn sync_pending_persistent_off_lock_inner(
        &self,
        target_bytes: usize,
        excluded_streams: &HashSet<u64>,
        trim_idle: bool,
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

            let (pool_freed, finish_err) =
                wait_guard.reconcile(&synced_ids, &failed_ids, trim_idle);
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
            if trim_idle && total_freed < target_bytes && self.is_zero_vram_on_free() {
                let has_dirty = self
                    .state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .persistent
                    .has_dirty_idle();
                if has_dirty {
                    let dirty_rem = if target_bytes == usize::MAX {
                        usize::MAX
                    } else {
                        target_bytes - total_freed
                    };
                    let (scrub_freed, _, _) =
                        self.scrub_dirty_idle_persistent_off_lock(dirty_rem, false)?;
                    total_freed = total_freed.saturating_add(scrub_freed);
                }
            }
            if target_bytes == usize::MAX {
                break;
            }
        }
        Ok(total_freed)
    }

    fn run_rung4_fence_wait_and_retry(
        &self,
        target_bytes: usize,
        warm: &mut Vec<Arc<dyn ReclaimHook>>,
        full: bool,
        protect: ReclaimProtect,
        excluded_streams: &HashSet<u64>,
        requestor: Option<ReclaimRequestor>,
    ) -> Result<(usize, usize)> {
        let mut freed = self.sync_pending_persistent_off_lock(target_bytes, excluded_streams)?;
        if freed < target_bytes && !warm.is_empty() {
            let remaining = if full { usize::MAX } else { target_bytes - freed };
            let n = self.reclaim_warm_owners(warm, remaining, excluded_streams, true)?;
            freed = freed.saturating_add(n);
        }
        let mut evicted = 0usize;

        // Step C: if still short, sync ONLY individual pending fences of candidate unpinned
        // WeightRegions across all 5 tiers (including pending-fence `Evictable` and same-group
        // `LoopPrefix` after Rung 3 / Step A released persistent buffers and pins).
        let mut skipped: BTreeSet<u64> = BTreeSet::new();
        while freed < target_bytes {
            let victim = self.pick_next_weight_victim(
                &skipped,
                WeightVictimScope::AllWithFenceWait,
                requestor,
            );
            let Some(region) = victim else {
                break;
            };
            skipped.insert(region.id());

            // Sync ONLY this victim's pending fences strictly off-lock (`var-045`/`var-048`).
            region.sync_pending_fences_off_lock()?;

            let released = self.evict_weight_victim(&region);
            if released > 0 {
                freed = freed.saturating_add(released);
                evicted += 1;
                self.evictions.fetch_add(1, Ordering::Relaxed);
            }
        }

        // Step D (STRICTLY OFF-LOCK): invoke HookPriority::LastResort hooks if still short.
        if freed < target_bytes {
            let rem = target_bytes.saturating_sub(freed);
            let hook_freed = self.run_hooks_off_lock(HookPriority::LastResort, rem, protect);
            freed = freed.saturating_add(hook_freed);
            if hook_freed > 0 {
                self.refresh_device_ceiling();
            }

            let (pool_freed, pool_err, needs_dirty_scrub) = {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                let poll_target = target_bytes.saturating_sub(freed);
                let (n, err) =
                    self.poll_persistent_up_to_locked(&mut st, excluded_streams, poll_target);
                let dirty = err.is_none()
                    && n < poll_target
                    && self.is_zero_vram_on_free()
                    && st.persistent.has_dirty_idle();
                (n, err, dirty)
            };
            if pool_freed > 0 {
                self.account_persistent_sub(pool_freed);
                freed = freed.saturating_add(pool_freed);
            }
            if let Some(err) = pool_err {
                self.mark_poisoned(&err);
                return Err(err);
            }
            if needs_dirty_scrub && freed < target_bytes {
                let (scrub_freed, _, _) = self.scrub_dirty_idle_persistent_off_lock(
                    target_bytes.saturating_sub(freed),
                    false,
                )?;
                freed = freed.saturating_add(scrub_freed);
            }
        }

        Ok((freed, evicted))
    }

    /// Pick the single lowest-value evictable `WeightRegion` candidate using persistent
    /// [`PinClass`] residency tiers so Belady-optimal prefix retention and tail ring eviction
    /// hold even when no [`LoopPlan`] is actively armed:
    /// - Skips `Pinned`, `Unmapped`, `filling`, `evicting`, `quarantined`, NCCL-registered
    ///   regions (`var-047`), thread-local protected regions, and `requestor.region_id`.
    /// - `scope == IdleNonSelfPrefix` (Rung 2 Pass 1): skips regions with pending fences and skips
    ///   same-group `LoopPrefix`.
    /// - `scope == LoopPacingBeforeRung3` (Rung 2 Pass 2): selects `StreamTail` and, last,
    ///   same-group `LoopPrefix` back-to-front (with or without pending fences), leaving
    ///   pending-fence `PinClass::Evictable` regions for Rung 4 Step C.
    /// - `scope == AllWithFenceWait` (Rung 4 Step C): all tiers including pending-fence
    ///   `PinClass::Evictable` and same-group `LoopPrefix`.
    /// - Eviction tier order (evicted FIRST -> LAST):
    ///   0. Unscheduled `PinClass::Evictable` (outside active `LoopPlan` and
    ///      `upcoming_region_positions`) -> normal before `high_priority`, oldest LRU first.
    ///   1. Scheduled `PinClass::Evictable` in `upcoming_region_positions` -> furthest-ahead in
    ///      queue first (largest index), tie-broken by oldest LRU.
    ///   2. `PinClass::StreamTail` -> furthest cyclic Belady distance (from active `LoopPlan`,
    ///      `requestor.loop_index`, or persistent `last_group_cursor`), fallback **MRU** (largest
    ///      `last_used_seq` first — mathematically Belady-optimal on cyclic scans!).
    ///   3. Active `LoopPlan` unclassified `PinClass::Evictable` -> furthest cyclic Belady
    ///      distance first, tie-broken by oldest LRU.
    ///   4. `PinClass::LoopPrefix` -> **IMMUNE** to intra-run eviction from a sibling
    ///      `StreamTail` / same-group requestor in Rung 2 Pass 1; eligible back-to-front in
    ///      Rung 2 Pass 2 (before Rung 3) and Rung 4 Step C. Cross-model switches and explicit
    ///      `reclaim()` evict other groups' `LoopPrefix` back-to-front (highest `loop_index` first
    ///      so `0, 1, 2...` stay resident longest).
    /// - Classes rank only for the live working set: regions in the active plan's phase or in the
    ///   requestor's loop group. Every other region ranks as `Evictable` (idle cache).
    fn pick_next_weight_victim(
        &self,
        skipped: &BTreeSet<u64>,
        scope: WeightVictimScope,
        requestor: Option<ReclaimRequestor>,
    ) -> Option<Arc<WeightRegion>> {
        let allow_pending_fences = !matches!(scope, WeightVictimScope::IdleNonSelfPrefix);
        let allow_same_group_prefix = !matches!(scope, WeightVictimScope::IdleNonSelfPrefix);
        let (plan_info, upcoming_positions, group_cursors, candidates): (
            Option<(Arc<LoopPlan>, usize, usize)>,
            HashMap<RegionId, usize>,
            HashMap<u64, usize>,
            Vec<Arc<WeightRegion>>,
        ) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let plan_info = st
                .active_plan
                .as_ref()
                .and_then(|ap| ap.plan.upgrade().map(|p| (p, ap.phase_idx, ap.cursor)));
            let upcoming = st.upcoming_region_positions.clone();
            let cursors = st.last_group_cursor.clone();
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
            (plan_info, upcoming, cursors, regs)
        };

        let cyclic_dist_from_order = |order: LoopOrderTag| -> Option<usize> {
            if order.total == 0 {
                return None;
            }
            let cur = requestor
                .filter(|req| req.loop_group_id == Some(order.group_id))
                .and_then(|req| req.loop_index)
                .or_else(|| group_cursors.get(&order.group_id).copied())?;
            let dist = if order.index > cur {
                order.index - cur
            } else {
                order.total - cur + order.index
            };
            Some(dist)
        };

        let mut best_unscheduled: Option<(bool, u64, Arc<WeightRegion>)> = None;
        let mut best_upcoming: Option<(bool, usize, u64, Arc<WeightRegion>)> = None;
        // (has_cyclic_dist, dist, lru_mru, reg)
        let mut best_stream_tail: Option<(bool, usize, u64, Arc<WeightRegion>)> = None;
        let mut best_in_plan: Option<(bool, usize, u64, Arc<WeightRegion>)> = None;
        // (same_group, high, loop_index_or_dist, lru, reg)
        let mut best_loop_prefix: Option<(bool, bool, usize, u64, Arc<WeightRegion>)> = None;

        for reg in candidates {
            if requestor.is_some_and(|req| req.region_id == reg.id()) {
                continue;
            }
            if reg.is_nccl_registered() || is_region_protected(reg.id()) {
                continue;
            }
            let pin_class = reg.pin_class();
            let (eligible, lru, loop_order) = {
                let inner = reg.inner.lock().unwrap_or_else(|e| e.into_inner());
                let basic = inner.state == RegionState::Mapped
                    && inner.pin_count == 0
                    && !inner.filling
                    && !inner.evicting
                    && !inner.quarantined;
                (basic, inner.last_used_seq, inner.loop_order)
            };
            if !eligible {
                continue;
            }
            if !allow_pending_fences && reg.has_pending_fences() {
                continue;
            }
            let high = reg.is_high();
            let in_plan = plan_info.as_ref().is_some_and(|(plan, phase_idx, _)| {
                plan.position_of(*phase_idx, reg.id()).is_some()
            });
            let same_group = requestor.is_some_and(|req| {
                let same_explicit_group = req.loop_group_id.is_some()
                    && loop_order.is_some_and(|o| Some(o.group_id) == req.loop_group_id);
                let manual_tail_vs_prefix = req.pin_class == PinClass::StreamTail
                    && req.loop_group_id.is_none()
                    && loop_order.is_none();
                same_explicit_group || manual_tail_vs_prefix
            });
            // Idle or queued constructions keep their blocks resident, but as reclaimable cache:
            // only the live working set (active plan, or the requestor's loop) ranks by class.
            let class = if in_plan || same_group {
                pin_class
            } else {
                PinClass::Evictable
            };
            if matches!(scope, WeightVictimScope::LoopPacingBeforeRung3)
                && class != PinClass::StreamTail
                && !(class == PinClass::LoopPrefix && same_group)
            {
                continue;
            }

            match class {
                PinClass::StreamTail => {
                    let dist_opt = plan_info
                        .as_ref()
                        .and_then(|(plan, phase_idx, cursor)| {
                            plan.cyclic_distance(*phase_idx, *cursor, reg.id())
                        })
                        .or_else(|| loop_order.and_then(&cyclic_dist_from_order));
                    let (has_dist, dist) = match dist_opt {
                        Some(d) => (true, d),
                        None => (false, 0),
                    };
                    // Evict furthest cyclic next-use first; tie-break (or fallback without order)
                    // by MRU (`lru > best_lru`), which is Belady-optimal on cyclic scans!
                    let better = match &best_stream_tail {
                        None => true,
                        Some((best_has, best_dist, best_lru, _)) => {
                            (has_dist && !*best_has)
                                || (has_dist == *best_has
                                    && (dist > *best_dist
                                        || (dist == *best_dist && lru > *best_lru)))
                        }
                    };
                    if better {
                        best_stream_tail = Some((has_dist, dist, lru, reg));
                    }
                }
                PinClass::LoopPrefix => {
                    if same_group && !allow_same_group_prefix {
                        continue;
                    }
                    // Evict other groups first, then normal before `high_priority`, then highest
                    // prefix index (back of prefix first so blocks `0, 1, 2...` survive longest!),
                    // tie-broken by oldest LRU.
                    let pref_idx = loop_order.map_or(0, |o| o.index);
                    let better = match &best_loop_prefix {
                        None => true,
                        Some((best_same, best_high, best_idx, best_lru, _)) => {
                            (!same_group && *best_same)
                                || (same_group == *best_same
                                    && ((!high && *best_high)
                                        || (high == *best_high
                                            && (pref_idx > *best_idx
                                                || (pref_idx == *best_idx && lru < *best_lru)))))
                        }
                    };
                    if better {
                        best_loop_prefix = Some((same_group, high, pref_idx, lru, reg));
                    }
                }
                PinClass::Evictable => {
                    if let Some((ref plan, phase_idx, cursor)) = plan_info
                        && let Some(dist) = plan.cyclic_distance(phase_idx, cursor, reg.id())
                    {
                        let better = match &best_in_plan {
                            None => true,
                            Some((best_high, best_dist, best_lru, _)) => {
                                (!high && *best_high)
                                    || (high == *best_high
                                        && (dist > *best_dist
                                            || (dist == *best_dist && lru < *best_lru)))
                            }
                        };
                        if better {
                            best_in_plan = Some((high, dist, lru, reg));
                        }
                    } else if let Some(&queue_pos) = upcoming_positions.get(&reg.id()) {
                        let better = match &best_upcoming {
                            None => true,
                            Some((best_high, best_pos, best_lru, _)) => {
                                (!high && *best_high)
                                    || (high == *best_high
                                        && (queue_pos > *best_pos
                                            || (queue_pos == *best_pos && lru < *best_lru)))
                            }
                        };
                        if better {
                            best_upcoming = Some((high, queue_pos, lru, reg));
                        }
                    } else {
                        let better = match &best_unscheduled {
                            None => true,
                            Some((best_high, best_lru, _)) => {
                                (!high && *best_high) || (high == *best_high && lru < *best_lru)
                            }
                        };
                        if better {
                            best_unscheduled = Some((high, lru, reg));
                        }
                    }
                }
            }
        }

        if let Some((_, _, reg)) = best_unscheduled {
            Some(reg)
        } else if let Some((_, _, _, reg)) = best_upcoming {
            Some(reg)
        } else if let Some((_, _, _, reg)) = best_stream_tail {
            Some(reg)
        } else if let Some((_, _, _, reg)) = best_in_plan {
            Some(reg)
        } else {
            best_loop_prefix.map(|(_, _, _, _, reg)| reg)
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
    /// sibling model's resident regions and every NCCL-registered region (`var-047`) untouched!
    pub fn reclaim_regions(&self, region_ids: &[u64], sync_fences: bool) -> Result<usize> {
        self.reclaim_regions_on_stream_opt(region_ids, sync_fences, None)
    }

    /// Stream-scoped variant of [`Self::reclaim_regions`]: refuses with [`Error::CaptureMap`]
    /// ONLY if `stream` itself is capturing, allowing a non-capturing lane to demote its own
    /// idle regions while a sibling lane is capturing (`var-048`).
    pub fn reclaim_regions_on_stream(
        &self,
        region_ids: &[u64],
        sync_fences: bool,
        stream: u64,
    ) -> Result<usize> {
        self.reclaim_regions_on_stream_opt(region_ids, sync_fences, Some(stream))
    }

    fn reclaim_regions_on_stream_opt(
        &self,
        region_ids: &[u64],
        sync_fences: bool,
        stream: Option<u64>,
    ) -> Result<usize> {
        self.check_not_poisoned()?;
        if self.is_capturing_for_stream_opt(stream) {
            return Err(Error::CaptureMap { requested_bytes: 0 });
        }
        if region_ids.is_empty() {
            return Ok(0);
        }
        let _vmm_guard = stream
            .map(|s| self.begin_stream_vmm_op(s, 0))
            .transpose()?;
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
            if region.is_nccl_registered() {
                continue;
            }
            if sync_fences {
                region.sync_pending_fences_off_lock()?;
            } else {
                region.poll_pending_retire()?;
                region.poll_consumer_events()?;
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
        if self.is_any_stream_capturing() {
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
        let loop_order = region.loop_order();
        let capturing = self.is_any_stream_capturing_or_pending();
        let upcoming = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(order) = loop_order {
                st.last_group_cursor.insert(order.group_id, order.index);
            }
            if capturing {
                return Ok(());
            }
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
        let mut prefix_pinned_bytes = 0usize;
        let mut tail_streamed_bytes = 0usize;
        for r in &live_regions {
            let rb = r.rounded_bytes();
            reserved_bytes = reserved_bytes.saturating_add(rb);
            if r.state() == RegionState::Pinned || r.is_nccl_registered() {
                pinned_bytes = pinned_bytes.saturating_add(rb);
            }
            match r.pin_class() {
                PinClass::LoopPrefix => {
                    prefix_pinned_bytes = prefix_pinned_bytes.saturating_add(rb);
                }
                PinClass::StreamTail => {
                    tail_streamed_bytes = tail_streamed_bytes.saturating_add(rb);
                }
                PinClass::Evictable => {}
            }
        }
        let weight_resident = self.weight_resident_bytes.load(Ordering::Acquire);
        let scratch_mapped = self.scratch_mapped_bytes.load(Ordering::Acquire);
        let resident = weight_resident
            .saturating_add(scratch_mapped)
            .saturating_add(persistent_mapped);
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
            weight_resident_bytes: weight_resident,
            scratch_mapped_bytes: scratch_mapped,
            persistent_mapped_bytes: persistent_mapped,
            resident_bytes: resident,
            free_bytes: free,
            reserved_bytes,
            pinned_bytes,
            prefix_pinned_bytes,
            tail_streamed_bytes,
            regions: live_regions.len(),
            fills: self.fills.load(Ordering::Relaxed),
            filled_bytes: self.filled_bytes.load(Ordering::Relaxed),
            hits: self.hits.load(Ordering::Relaxed),
            warm_reuse_hits: self.warm_reuse_hits.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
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
            let needs_dirty_scrub = {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                let _ = self.poll_persistent_locked(&mut st, &HashSet::new());
                self.is_zero_vram_on_free() && st.persistent.has_dirty_idle()
            };
            if needs_dirty_scrub {
                let _ = self.scrub_dirty_idle_persistent_off_lock(usize::MAX, false);
            }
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

    /// Stream-scoped variant of [`Self::demote_to_host`]: refuses with [`Error::CaptureMap`]
    /// ONLY if `stream` itself is capturing (`var-048`).
    pub fn demote_to_host_on_stream(&self, stream: u64) -> Result<usize> {
        let ids = self.region_ids();
        self.manager.reclaim_regions_on_stream(&ids, true, stream)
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
