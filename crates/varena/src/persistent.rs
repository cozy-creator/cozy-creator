//! 2 MiB VMM [`PersistentPool`] replacing the legacy 16 MiB `working.rs` chunk allocator.
//!
//! Eliminates 16 MiB chunk stranding completely:
//! - **Small allocations (`<= 1 MiB`)**: size-classed 2 MiB VMM slabs (`4 KiB .. 1 MiB`).
//!   Each slab holds one physical handle and a VA range.
//! - **Large allocations (`> 1 MiB`, i.e. `>= 2 MiB` physical)**: dedicated VMM VA reservation
//!   backed by one physical handle (`align_up(bytes, 2 MiB)`). It may reserve more addresses than
//!   it maps, to grow in place later, by one more handle each time.
//! - A completed retirement may satisfy the next compatible allocation. Empty backing is
//!   charged until trim, pressure, or a miss returns it to CUDA before expanding the pool.
//! - **Stream-fenced `drop_on_stream(ptr, stream)`**: records a `CUevent` on `stream` (plus any
//!   extra streams registered via `record_stream(ptr, stream)`) so Rung 1 polls non-blockingly
//!   and Rung 2 synchronizes pending events strictly **off-lock** before unmapping!
#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use crate::backend::{SLAB_GRANULARITY, VmmBackend, align_up};
use crate::error::{Error, Result};

/// Reference-counted owner of a recorded CUDA event handle (`CUevent`).
///
/// Guarantees:
/// - `backend.destroy_event(handle)` executes **exclusively** in `Drop` once the last holder
///   releases its `Arc<TrackedEvent>` — eliminating use-after-destroy races between off-lock
///   `sync_event` / `query_event` / `stream_wait_event` and concurrent completion polling.
/// - Sticky failure semantics: once any driver operation fails (or an off-lock waiter unwinds
///   before reconciling), `failed` becomes permanently `true` and wins over any prior or
///   concurrent `completed` poll.
pub(crate) struct TrackedEvent {
    backend: Arc<dyn VmmBackend>,
    handle: u64,
    completed: AtomicBool,
    failed: AtomicBool,
    fault: Mutex<Option<Error>>,
}

impl TrackedEvent {
    pub(crate) fn new(backend: Arc<dyn VmmBackend>, handle: u64) -> Arc<Self> {
        Arc::new(Self {
            backend,
            handle,
            completed: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            fault: Mutex::new(None),
        })
    }

    pub(crate) fn record_failure(&self, err: Error) -> Error {
        {
            let mut slot = self.fault.lock().unwrap_or_else(|e| e.into_inner());
            if slot.is_none() {
                *slot = Some(err.clone());
            }
        }
        self.failed.store(true, Ordering::Release);
        err
    }

    pub(crate) fn sticky_error(&self) -> Option<Error> {
        if !self.failed.load(Ordering::Acquire) {
            return None;
        }
        self.fault
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .or_else(|| Some(Error::Poisoned("tracked GPU event failed".into())))
    }

    pub(crate) fn is_failed(&self) -> bool {
        self.failed.load(Ordering::Acquire)
    }

    pub(crate) fn is_completed(&self) -> bool {
        !self.failed.load(Ordering::Acquire)
            && self.completed.load(Ordering::Acquire)
            && !self.failed.load(Ordering::Acquire)
    }

    fn check_ready_or_fault(&self) -> Result<bool> {
        if let Some(err) = self.sticky_error() {
            return Err(err);
        }
        if self.completed.load(Ordering::Acquire) {
            if let Some(err) = self.sticky_error() {
                return Err(err);
            }
            return Ok(true);
        }
        Ok(false)
    }

    pub(crate) fn query(&self) -> Result<bool> {
        if self.check_ready_or_fault()? {
            return Ok(true);
        }
        match self.backend.query_event(self.handle) {
            Ok(done) => {
                if done {
                    self.completed.store(true, Ordering::Release);
                }
                if let Some(err) = self.sticky_error() {
                    return Err(err);
                }
                Ok(done)
            }
            Err(err) => Err(self.record_failure(err)),
        }
    }

    pub(crate) fn sync(&self) -> Result<()> {
        if self.check_ready_or_fault()? {
            return Ok(());
        }
        match self.backend.sync_event(self.handle) {
            Ok(()) => {
                self.completed.store(true, Ordering::Release);
                if let Some(err) = self.sticky_error() {
                    return Err(err);
                }
                Ok(())
            }
            Err(err) => Err(self.record_failure(err)),
        }
    }

    pub(crate) fn stream_wait(&self, stream: u64) -> Result<()> {
        if self.check_ready_or_fault()? {
            return Ok(());
        }
        match self.backend.stream_wait_event(stream, self.handle) {
            Ok(()) => {
                if let Some(err) = self.sticky_error() {
                    return Err(err);
                }
                Ok(())
            }
            Err(err)
                if matches!(&err, Error::Cuda { code, .. } if Error::is_capture_cu_result(*code)) =>
            {
                // Transient CUDA Graph capture status (900..=908): defer cleanly without
                // permanently latching a fault on this event (`var-052`).
                Err(err)
            }
            Err(err) => Err(self.record_failure(err)),
        }
    }
}

impl Drop for TrackedEvent {
    fn drop(&mut self) {
        let _ = self.backend.destroy_event(self.handle);
    }
}

/// Size classes for small allocations (`4 KiB .. 1 MiB`), all carved from 2 MiB VMM slabs.
pub const SIZE_CLASSES: [usize; 9] = [
    4 * 1024,
    8 * 1024,
    16 * 1024,
    32 * 1024,
    64 * 1024,
    128 * 1024,
    256 * 1024,
    512 * 1024,
    1024 * 1024,
];

/// Minimum allocation alignment (`256 B`, matching CUDA TMA/vectorized load alignment).
pub const ALLOC_ALIGN: usize = 256;

#[inline]
fn size_class_index(bytes: usize) -> Option<usize> {
    SIZE_CLASSES.iter().position(|&c| bytes <= c)
}

struct SmallSlab {
    class_idx: usize,
    slot_size: usize,
    slot_count: usize,
    va: u64,
    handle: u64,
    physical_bytes: usize,
    free_slots: Vec<usize>,
    /// Bitset marking free slots that were returned without zeroing (`var-052`).
    dirty_free_slots: Vec<u64>,
    /// Number of slots currently handed out to callers (live + pending stream fence + off-lock scrub).
    outstanding_slots: usize,
}

impl SmallSlab {
    fn is_completely_free(&self) -> bool {
        self.outstanding_slots == 0 && self.free_slots.len() == self.slot_count
    }

    #[inline]
    fn mark_slot_dirty(&mut self, slot_idx: usize) {
        if let Some(word) = self.dirty_free_slots.get_mut(slot_idx / 64) {
            *word |= 1u64 << (slot_idx % 64);
        }
    }

    #[inline]
    fn clear_slot_dirty(&mut self, slot_idx: usize) {
        if let Some(word) = self.dirty_free_slots.get_mut(slot_idx / 64) {
            *word &= !(1u64 << (slot_idx % 64));
        }
    }

    #[inline]
    fn is_slot_dirty(&self, slot_idx: usize) -> bool {
        self.dirty_free_slots
            .get(slot_idx / 64)
            .is_some_and(|word| (*word & (1u64 << (slot_idx % 64))) != 0)
    }

    #[inline]
    fn has_dirty_free_slots(&self) -> bool {
        self.dirty_free_slots.iter().any(|&word| word != 0)
    }
}

struct LiveSmallAlloc {
    slab_id: u64,
    slot_idx: usize,
    requested_bytes: usize,
    extra_streams: Vec<u64>,
}

/// Dedicated addresses, with memory mapped from their start on.
pub(crate) struct LargeRange {
    pub(crate) va: u64,
    pub(crate) reserved_bytes: usize,
    /// The handles mapped one after another, and the bytes of each.
    pub(crate) parts: Vec<(u64, usize)>,
    /// True if freed while `zero_vram_on_free` was disabled and not yet scrubbed (`var-052`).
    pub(crate) dirty: bool,
}

impl LargeRange {
    pub(crate) fn physical_bytes(&self) -> usize {
        self.parts.iter().map(|&(_, bytes)| bytes).sum()
    }
}

/// One checked-out dirty free slot from a partially-live [`SmallSlab`] being zeroed off-lock by
/// `GpuMemoryManager::scrub_free_vram` (`var-052`).
pub(crate) struct DirtySlotCheckout {
    pub(crate) slab_id: u64,
    pub(crate) slot_idx: usize,
    pub(crate) va: u64,
    pub(crate) bytes: usize,
}

struct LiveLargeAlloc {
    range: LargeRange,
    requested_bytes: usize,
    extra_streams: Vec<u64>,
}

/// What a live allocation needs to hold more bytes at its address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Growth {
    /// It has the room, and now counts it.
    Done,
    /// This much more memory, mapped with [`PersistentPool::extend_large`].
    Map(usize),
    /// Another address.
    Move,
}

enum PendingKind {
    Small {
        slab_id: u64,
        slot_idx: usize,
    },
    Large(LargeRange),
}

struct PendingFree {
    id: u64,
    kind: PendingKind,
    events: Vec<Arc<TrackedEvent>>,
    /// Streams that were undergoing CUDA Graph capture at `drop_on_stream` time so recording a
    /// fence event was deferred until capture ends (avoiding `CUDA_ERROR_CAPTURED_EVENT`).
    deferred_streams: Vec<u64>,
    streams: Vec<u64>,
    /// Primary stream supplied to `drop_on_stream` (used when flushing capture-deferred zeroing).
    primary_stream: u64,
    /// True if `zero_vram_on_free` was requested at free time but deferred because a stream was
    /// undergoing CUDA Graph capture (`var-052`).
    needs_zero: bool,
    /// True if an async `cuMemsetD8Async(ptr, 0, len, primary_stream)` has been enqueued BEFORE
    /// the completion event in `events` so the backing is clean once all fences complete.
    already_zeroed: bool,
    /// Number of off-lock `sync_event` waiters currently in flight on this retirement.
    /// While `> 0`, concurrent `poll`/`trim` may record completion on `TrackedEvent`, but MUST
    /// NOT finalize, recycle, or unmap this retirement until all waiters reconcile under lock.
    waiters_in_flight: usize,
    /// Sticky failure latch: once any fence operation fails or a waiter abandons/unwinds,
    /// failure permanently wins over any prior or concurrent completion poll.
    failed: bool,
}

/// Selected retirement entry checked out under the pool lock for off-lock synchronization.
pub(crate) struct PendingWaitEntry {
    pub(crate) pending_id: u64,
    pub(crate) events: Vec<Arc<TrackedEvent>>,
}

/// Allocation whose GPU stream fence failed `record_event`/`query_event`/`sync_event`.
/// Retained permanently without recycling or unmapping so an in-flight GPU kernel can never
/// observe a use-after-free or overwritten slot.
struct QuarantinedAlloc {
    _kind: PendingKind,
    bytes: usize,
}

/// Statistics snapshot for [`PersistentPool`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PersistentPoolStats {
    /// Total physical VRAM bytes currently mapped by the pool (multiple of 2 MiB).
    pub mapped_bytes: usize,
    /// Bytes currently held by live caller allocations.
    pub live_bytes: usize,
    /// Fully idle mapped slabs and dedicated ranges, still included in `mapped_bytes`.
    pub idle_mapped_bytes: usize,
    /// Reuses of an empty slab or dedicated range without a new driver mapping.
    pub mapping_reuses: u64,
    /// Physical handles installed since creation: one for each slab and each dedicated range, and one
    /// more each time a range grew.
    pub maps: u64,
    /// Physical handles unmapped since creation.
    pub unmaps: u64,
    /// Bytes waiting on pending stream fence events before unmapping.
    pub pending_fence_bytes: usize,
    /// Bytes permanently quarantined due to CUDA fence errors (never recycled or unmapped).
    pub quarantined_bytes: usize,
    /// Number of allocations quarantined due to CUDA fence errors.
    pub quarantined_count: usize,
    /// Number of active 2 MiB small slabs.
    pub small_slab_count: usize,
    /// Number of active dedicated large allocations.
    pub large_alloc_count: usize,
}

/// Internal state of the 2 MiB [`PersistentPool`], protected by `GpuMemoryManager`'s state lock.
///
/// NOTE: Never calls `backend.sync_event(...)` while locked! Rung 4 checks out pending
/// retirements via [`Self::begin_pending_waits_excluding`] (incrementing `waiters_in_flight`
/// under lock), synchronizes them strictly off-lock, then reconciles via
/// [`Self::reconcile_pending_waits`] (or [`Self::abort_pending_waits`] on unwind).
pub(crate) struct PersistentPool {
    granularity: usize,
    next_slab_id: u64,
    next_pending_id: u64,
    slabs: HashMap<u64, SmallSlab>,
    /// Per size class, slab IDs that may have free slots.
    slabs_by_class: [Vec<u64>; SIZE_CLASSES.len()],
    live_small: HashMap<u64, LiveSmallAlloc>,
    live_large: HashMap<u64, LiveLargeAlloc>,
    /// Never retain a prior owner's stream set or logical length.
    idle_large: Vec<LargeRange>,
    /// Physical bytes of dirty idle ranges/slabs temporarily detached for off-lock scrub + unmap
    /// (`scrub_free_vram` / post-toggle dirty scrub). Kept inside `idle_mapped_bytes` so
    /// `bytes_in_use_for` never inflates for a concurrent session (`var-052`).
    scrubbing_idle_bytes: usize,
    mapping_reuses: u64,
    maps: u64,
    unmaps: u64,
    pending: Vec<PendingFree>,
    quarantined: Vec<QuarantinedAlloc>,
    mapped_bytes: usize,
    live_bytes: usize,
}

impl PersistentPool {
    pub(crate) fn new(granularity: usize) -> Self {
        Self {
            granularity: granularity.max(SLAB_GRANULARITY),
            next_slab_id: 1,
            next_pending_id: 1,
            slabs: HashMap::new(),
            slabs_by_class: std::array::from_fn(|_| Vec::new()),
            live_small: HashMap::new(),
            live_large: HashMap::new(),
            idle_large: Vec::new(),
            scrubbing_idle_bytes: 0,
            mapping_reuses: 0,
            maps: 0,
            unmaps: 0,
            pending: Vec::new(),
            quarantined: Vec::new(),
            mapped_bytes: 0,
            live_bytes: 0,
        }
    }

    pub(crate) fn stats(&self) -> PersistentPoolStats {
        let pending_fence_bytes = self
            .pending
            .iter()
            .map(|p| match &p.kind {
                PendingKind::Small { slab_id, .. } => {
                    self.slabs.get(slab_id).map_or(0, |s| s.slot_size)
                }
                PendingKind::Large(range) => range.physical_bytes(),
            })
            .fold(0usize, usize::saturating_add);
        let quarantined_bytes = self
            .quarantined
            .iter()
            .map(|q| q.bytes)
            .fold(0usize, usize::saturating_add);
        PersistentPoolStats {
            mapped_bytes: self.mapped_bytes,
            live_bytes: self.live_bytes,
            idle_mapped_bytes: (self
                .slabs
                .values()
                .filter(|s| s.is_completely_free())
                .count()
                * self.granularity)
                + self
                    .idle_large
                    .iter()
                    .map(LargeRange::physical_bytes)
                    .sum::<usize>()
                + self.scrubbing_idle_bytes,
            mapping_reuses: self.mapping_reuses,
            maps: self.maps,
            unmaps: self.unmaps,
            pending_fence_bytes,
            quarantined_bytes,
            quarantined_count: self.quarantined.len(),
            small_slab_count: self.slabs.len(),
            large_alloc_count: self.live_large.len(),
        }
    }

    pub(crate) fn mapped_bytes(&self) -> usize {
        self.mapped_bytes
    }

    /// Hand off only completed backing, under the same lock as allocation and trim. During
    /// capture preserve the original fast path for free slots in a partially live slab.
    ///
    /// When `zero_on_free` is `true`, skips any idle range or free slot marked `dirty` (freed
    /// before zero-on-free was enabled) so unzeroed memory is never handed out.
    pub(crate) fn try_alloc_mapped(
        &mut self,
        bytes: usize,
        reserve_bytes: usize,
        allow_idle: bool,
        zero_on_free: bool,
        is_nccl_pinned: impl Fn(u64, usize) -> bool,
    ) -> Option<u64> {
        let req = bytes.max(ALLOC_ALIGN);
        let Some(class_idx) = size_class_index(req) else {
            if !allow_idle || self.idle_large.is_empty() {
                return None;
            }
            let physical_bytes = align_up(req, self.granularity).ok()?;
            let i = self.idle_large.iter().rposition(|range| {
                (!zero_on_free || !range.dirty)
                    && range.physical_bytes() == physical_bytes
                    && range.reserved_bytes >= reserve_bytes
                    && !is_nccl_pinned(range.va, physical_bytes)
            })?;
            let mut range = self.idle_large.swap_remove(i);
            range.dirty = false;
            let va = range.va;
            self.live_large.insert(
                va,
                LiveLargeAlloc { range, requested_bytes: req, extra_streams: Vec::new() },
            );
            self.live_bytes = self.live_bytes.saturating_add(req);
            self.mapping_reuses += 1;
            return Some(va);
        };
        let mut idle_candidate = None;
        let mut chosen_slab_id = None;
        for &slab_id in &self.slabs_by_class[class_idx] {
            let Some(slab) = self.slabs.get(&slab_id) else {
                continue;
            };
            if slab.free_slots.is_empty() || is_nccl_pinned(slab.va, slab.physical_bytes) {
                continue;
            }
            if zero_on_free
                && !slab
                    .free_slots
                    .iter()
                    .rev()
                    .any(|&idx| !slab.is_slot_dirty(idx))
            {
                continue;
            }
            if !slab.is_completely_free() {
                chosen_slab_id = Some(slab_id);
                break;
            }
            if allow_idle && idle_candidate.is_none() {
                idle_candidate = Some(slab_id);
            }
        }
        let slab_id = chosen_slab_id.or(idle_candidate)?;
        let slab = self.slabs.get_mut(&slab_id)?;
        let slot_idx = if !zero_on_free {
            slab.free_slots.pop()?
        } else {
            let pos = slab
                .free_slots
                .iter()
                .rposition(|&idx| !slab.is_slot_dirty(idx))?;
            slab.free_slots.swap_remove(pos)
        };
        slab.clear_slot_dirty(slot_idx);
        if slab.outstanding_slots == 0 {
            self.mapping_reuses += 1;
        }
        slab.outstanding_slots += 1;
        let ptr = slab.va + (slot_idx * slab.slot_size) as u64;
        self.live_small.insert(
            ptr,
            LiveSmallAlloc {
                slab_id,
                slot_idx,
                requested_bytes: req,
                extra_streams: Vec::new(),
            },
        );
        self.live_bytes = self.live_bytes.saturating_add(req);
        Some(ptr)
    }

    /// Physical bytes needed to back a fresh allocation of `bytes` when fast-path misses.
    pub(crate) fn physical_bytes_for_new(&self, bytes: usize) -> Result<usize> {
        let req = bytes.max(ALLOC_ALIGN);
        if size_class_index(req).is_some() {
            Ok(self.granularity)
        } else {
            align_up(req, self.granularity)
        }
    }

    /// Install a freshly allocated 2 MiB small slab (mapped into a fresh 2 MiB VA) and carve
    /// slot 0 for the caller.
    pub(crate) fn install_small_slab_and_alloc(
        &mut self,
        backend: &Arc<dyn VmmBackend>,
        bytes: usize,
        handle: u64,
    ) -> Result<u64> {
        let req = bytes.max(ALLOC_ALIGN);
        let class_idx = size_class_index(req).ok_or(Error::Invalid("not a small size class"))?;
        let slot_size = SIZE_CLASSES[class_idx];
        let slab_bytes = self.granularity;
        let slot_count = slab_bytes / slot_size;
        let va = backend.reserve_va(slab_bytes)?;
        if let Err(err) = backend.map(va, slab_bytes, handle) {
            let _ = backend.free_va(va, slab_bytes);
            return Err(err);
        }
        let slab_id = self.next_slab_id;
        self.next_slab_id += 1;

        // Pop slot 0 immediately; push remaining slots in reverse so low indices allocate first.
        let mut free_slots = Vec::with_capacity(slot_count.saturating_sub(1));
        for idx in (1..slot_count).rev() {
            free_slots.push(idx);
        }
        let slab = SmallSlab {
            class_idx,
            slot_size,
            slot_count,
            va,
            handle,
            physical_bytes: slab_bytes,
            free_slots,
            dirty_free_slots: vec![0u64; slot_count.div_ceil(64)],
            outstanding_slots: 1,
        };
        self.slabs.insert(slab_id, slab);
        self.slabs_by_class[class_idx].push(slab_id);
        self.mapped_bytes = self.mapped_bytes.saturating_add(slab_bytes);
        self.maps += 1;
        self.live_small.insert(
            va,
            LiveSmallAlloc {
                slab_id,
                slot_idx: 0,
                requested_bytes: req,
                extra_streams: Vec::new(),
            },
        );
        self.live_bytes = self.live_bytes.saturating_add(req);
        Ok(va)
    }

    /// Install a freshly allocated large allocation (`> 1 MiB`) backed by ONE physical handle, mapped
    /// into a dedicated VMM VA reservation of at least `reserve_bytes`. Ranges are only ever reused
    /// and released whole, and each driver call costs about as much for 2 MiB as for 50 (`cr-519`).
    pub(crate) fn install_large_alloc(
        &mut self,
        backend: &Arc<dyn VmmBackend>,
        bytes: usize,
        reserve_bytes: usize,
        physical_bytes: usize,
        handle: u64,
    ) -> Result<u64> {
        let reserved_bytes = align_up(reserve_bytes, self.granularity)?.max(physical_bytes);
        let va = backend.reserve_va(reserved_bytes)?;
        if let Err(err) = backend.map(va, physical_bytes, handle) {
            let _ = backend.free_va(va, reserved_bytes);
            return Err(err);
        }
        self.mapped_bytes = self.mapped_bytes.saturating_add(physical_bytes);
        self.maps += 1;
        self.live_bytes = self.live_bytes.saturating_add(bytes);
        self.live_large.insert(
            va,
            LiveLargeAlloc {
                range: LargeRange {
                    va,
                    reserved_bytes,
                    parts: vec![(handle, physical_bytes)],
                    dirty: false,
                },
                requested_bytes: bytes,
                extra_streams: Vec::new(),
            },
        );
        Ok(va)
    }

    /// Lets the live allocation at `ptr` hold `bytes`, or says what that takes.
    pub(crate) fn grow(&mut self, ptr: u64, bytes: usize) -> Result<Growth> {
        let (room, reserved, requested) = if let Some(a) = self.live_small.get_mut(&ptr) {
            let room = self.slabs.get(&a.slab_id).map_or(0, |s| s.slot_size);
            (room, room, &mut a.requested_bytes)
        } else if let Some(a) = self.live_large.get_mut(&ptr) {
            (a.range.physical_bytes(), a.range.reserved_bytes, &mut a.requested_bytes)
        } else {
            return Err(Error::Invalid("grow on unknown persistent pointer"));
        };
        let physical = align_up(bytes, self.granularity)?;
        if bytes <= room {
            self.live_bytes += bytes.saturating_sub(*requested);
            *requested = bytes.max(*requested);
            Ok(Growth::Done)
        } else if physical <= reserved {
            Ok(Growth::Map(physical - room))
        } else {
            Ok(Growth::Move)
        }
    }

    /// Maps `handle` right after what the allocation at `ptr` has.
    pub(crate) fn extend_large(
        &mut self,
        backend: &Arc<dyn VmmBackend>,
        ptr: u64,
        handle: u64,
        bytes: usize,
    ) -> Result<()> {
        let Some(LiveLargeAlloc { range, .. }) = self.live_large.get_mut(&ptr) else {
            return Err(Error::Invalid("extend on unknown persistent pointer"));
        };
        let mapped = range.physical_bytes();
        if mapped + bytes > range.reserved_bytes {
            return Err(Error::Invalid("extend past the reserved addresses"));
        }
        backend.map(ptr + mapped as u64, bytes, handle)?;
        range.parts.push((handle, bytes));
        self.mapped_bytes = self.mapped_bytes.saturating_add(bytes);
        self.maps += 1;
        Ok(())
    }

    /// Record an additional consumer `stream` on a live allocation so `drop_on_stream` fences
    /// against both its owning stream and every recorded stream.
    pub(crate) fn record_stream(&mut self, ptr: u64, stream: u64) -> Result<()> {
        if let Some(a) = self.live_small.get_mut(&ptr) {
            if !a.extra_streams.contains(&stream) {
                a.extra_streams.push(stream);
            }
            return Ok(());
        }
        if let Some(a) = self.live_large.get_mut(&ptr) {
            if !a.extra_streams.contains(&stream) {
                a.extra_streams.push(stream);
            }
            return Ok(());
        }
        Err(Error::Invalid(
            "record_stream on unknown persistent pointer",
        ))
    }

    fn quarantine(&mut self, kind: PendingKind) {
        let bytes = match &kind {
            PendingKind::Small { slab_id, .. } => {
                self.slabs.get(slab_id).map_or(0, |s| s.slot_size)
            }
            PendingKind::Large(range) => range.physical_bytes(),
        };
        // Note: For `Small`, `slab.outstanding_slots` intentionally stays > 0 and `slot_idx` is
        // never pushed back into `free_slots` so neither the slot nor its backing 2 MiB slab can
        // ever be recycled or unmapped. For `Large`, VA & physical handles stay mapped and counted
        // in `self.mapped_bytes`.
        self.quarantined.push(QuarantinedAlloc { _kind: kind, bytes });
    }

    fn pending_kind_va_and_bytes(&self, kind: &PendingKind) -> Option<(u64, usize)> {
        match kind {
            PendingKind::Small { slab_id, slot_idx } => self
                .slabs
                .get(slab_id)
                .map(|s| (s.va + (*slot_idx * s.slot_size) as u64, s.slot_size)),
            PendingKind::Large(range) => Some((range.va, range.physical_bytes())),
        }
    }

    /// Stream-fenced free: records a `CUevent` on `stream` (and any extra recorded streams)
    /// and queues the allocation for completion polling (Rung 1) or off-lock sync (Rung 4).
    ///
    /// When `zero_on_free` is `false`, executes the exact single-branch fast path with zero extra
    /// driver calls. When `zero_on_free` is `true` and `stream_zero_allowed` is `true`, orders
    /// `stream` behind any extra consumer streams (`cuStreamWaitEvent`), enqueues an async
    /// `cuMemsetD8Async(va, 0, bytes, stream)`, and records the completion fence AFTER the memset
    /// so the backing is clean once the fence completes (deferring cleanly when any stream is
    /// capturing).
    ///
    /// Refuses with [`Error::NcclPinned`] if the allocation overlaps an NCCL-registered range.
    /// If recording the completion fence or zeroing fails on a non-capturing stream, the
    /// allocation is **quarantined** (NEVER recycled or unmapped) and the original CUDA error is
    /// propagated!
    pub(crate) fn drop_on_stream(
        &mut self,
        backend: &Arc<dyn VmmBackend>,
        ptr: u64,
        stream: u64,
        zero_on_free: bool,
        stream_zero_allowed: bool,
        is_stream_capturing: impl Fn(u64) -> bool,
        is_nccl_pinned: impl Fn(u64, usize) -> bool,
    ) -> Result<()> {
        if ptr == 0 {
            return Ok(());
        }
        if let Some(alloc) = self.live_small.get(&ptr) {
            let slot_size = self
                .slabs
                .get(&alloc.slab_id)
                .map_or(alloc.requested_bytes, |s| s.slot_size);
            if is_nccl_pinned(ptr, slot_size) {
                return Err(Error::NcclPinned {
                    va: ptr,
                    bytes: slot_size,
                });
            }
        }
        if let Some(LiveLargeAlloc { range, .. }) = self.live_large.get(&ptr)
            && is_nccl_pinned(range.va, range.physical_bytes())
        {
            return Err(Error::NcclPinned {
                va: range.va,
                bytes: range.physical_bytes(),
            });
        }

        let (kind, extra_streams) = if let Some(alloc) = self.live_small.remove(&ptr) {
            self.live_bytes = self.live_bytes.saturating_sub(alloc.requested_bytes);
            (
                PendingKind::Small {
                    slab_id: alloc.slab_id,
                    slot_idx: alloc.slot_idx,
                },
                alloc.extra_streams,
            )
        } else if let Some(alloc) = self.live_large.remove(&ptr) {
            self.live_bytes = self.live_bytes.saturating_sub(alloc.requested_bytes);
            (PendingKind::Large(alloc.range), alloc.extra_streams)
        } else {
            return Err(Error::Invalid("free on unknown persistent pointer"));
        };

        let mut streams = Vec::with_capacity(1 + extra_streams.len());
        streams.push(stream);
        for &s in &extra_streams {
            if s != stream {
                streams.push(s);
            }
        }

        if !zero_on_free {
            match Self::record_fences_or_defer(backend, &streams, &is_stream_capturing) {
                Ok((events, deferred_streams)) => {
                    let id = self.next_pending_id;
                    self.next_pending_id += 1;
                    self.pending.push(PendingFree {
                        id,
                        kind,
                        events,
                        deferred_streams,
                        streams,
                        primary_stream: stream,
                        needs_zero: false,
                        already_zeroed: false,
                        waiters_in_flight: 0,
                        failed: false,
                    });
                    return Ok(());
                }
                Err(err) => {
                    self.quarantine(kind);
                    return Err(err);
                }
            }
        }

        let Some((va, zero_bytes)) = self.pending_kind_va_and_bytes(&kind) else {
            self.quarantine(kind);
            return Err(Error::Poisoned(
                "missing backing slab for persistent zero-on-free".into(),
            ));
        };
        match Self::zero_and_record_fences_or_defer(
            backend,
            va,
            zero_bytes,
            stream,
            &streams[1..],
            stream_zero_allowed,
            &is_stream_capturing,
        ) {
            Ok((events, deferred_streams, needs_zero, already_zeroed)) => {
                let id = self.next_pending_id;
                self.next_pending_id += 1;
                self.pending.push(PendingFree {
                    id,
                    kind,
                    events,
                    deferred_streams,
                    streams,
                    primary_stream: stream,
                    needs_zero,
                    already_zeroed,
                    waiters_in_flight: 0,
                    failed: false,
                });
                Ok(())
            }
            Err(err) => {
                self.quarantine(kind);
                Err(err)
            }
        }
    }

    pub(crate) fn has_deferred_frees(&self) -> bool {
        self.pending
            .iter()
            .any(|p| !p.deferred_streams.is_empty() || p.needs_zero)
    }

    fn zero_and_record_fences_or_defer(
        backend: &Arc<dyn VmmBackend>,
        va: u64,
        zero_bytes: usize,
        primary_stream: u64,
        extra_streams: &[u64],
        stream_zero_allowed: bool,
        is_stream_capturing: &impl Fn(u64) -> bool,
    ) -> Result<(Vec<Arc<TrackedEvent>>, Vec<u64>, bool, bool)> {
        let mut events = Vec::with_capacity(1 + extra_streams.len());
        let mut deferred = Vec::new();
        for &s in extra_streams {
            if is_stream_capturing(s) {
                deferred.push(s);
                continue;
            }
            match backend.record_event(s) {
                Ok(ev) => events.push(TrackedEvent::new(Arc::clone(backend), ev)),
                Err(Error::Cuda { code, .. }) if Error::is_capture_cu_result(code) => {
                    deferred.push(s);
                }
                Err(err) => return Err(err),
            }
        }
        if !stream_zero_allowed || !deferred.is_empty() || is_stream_capturing(primary_stream) {
            if !deferred.contains(&primary_stream) {
                deferred.push(primary_stream);
            }
            return Ok((events, deferred, true, false));
        }
        // Order `primary_stream` behind every recorded extra consumer stream on the GPU (zero host stall).
        for ev in &events {
            match ev.stream_wait(primary_stream) {
                Ok(()) => {}
                Err(Error::Cuda { code, .. }) if Error::is_capture_cu_result(code) => {
                    deferred.push(primary_stream);
                    return Ok((events, deferred, true, false));
                }
                Err(err) => return Err(err),
            }
        }
        match backend.memset_async(va, 0, zero_bytes, primary_stream) {
            Ok(()) => {}
            Err(Error::Cuda { code, .. }) if Error::is_capture_cu_result(code) => {
                deferred.push(primary_stream);
                return Ok((events, deferred, true, false));
            }
            Err(err) => return Err(err),
        }
        match backend.record_event(primary_stream) {
            Ok(ev) => {
                events.push(TrackedEvent::new(Arc::clone(backend), ev));
                Ok((events, Vec::new(), false, true))
            }
            Err(Error::Cuda { code, .. }) if Error::is_capture_cu_result(code) => {
                deferred.push(primary_stream);
                Ok((events, deferred, false, true))
            }
            Err(err) => Err(err),
        }
    }

    fn record_fences_or_defer(
        backend: &Arc<dyn VmmBackend>,
        streams: &[u64],
        is_stream_capturing: &impl Fn(u64) -> bool,
    ) -> Result<(Vec<Arc<TrackedEvent>>, Vec<u64>)> {
        let mut events = Vec::with_capacity(streams.len());
        let mut deferred = Vec::new();
        for &s in streams {
            if is_stream_capturing(s) {
                deferred.push(s);
                continue;
            }
            match backend.record_event(s) {
                Ok(ev) => events.push(TrackedEvent::new(Arc::clone(backend), ev)),
                Err(Error::Cuda { code, .. }) if Error::is_capture_cu_result(code) => {
                    deferred.push(s);
                }
                Err(err) => return Err(err),
            }
        }
        Ok((events, deferred))
    }

    /// Record post-capture events (and enqueue any capture-deferred zero-on-free `memset_async`)
    /// for any deferred streams that are no longer capturing.
    pub(crate) fn flush_deferred_fences<G>(
        &mut self,
        backend: &Arc<dyn VmmBackend>,
        is_stream_capturing: impl Fn(u64) -> bool,
        try_begin_zero: impl Fn(u64) -> Option<G>,
    ) -> Option<Error> {
        let pending = std::mem::take(&mut self.pending);
        let mut remaining = Vec::with_capacity(pending.len());
        let mut first_err: Option<Error> = None;

        for mut entry in pending {
            if entry.deferred_streams.is_empty() && !entry.needs_zero {
                remaining.push(entry);
                continue;
            }
            if !entry.needs_zero {
                let mut still_deferred = Vec::new();
                let mut failed = false;
                for s in entry.deferred_streams.drain(..) {
                    if failed || is_stream_capturing(s) {
                        still_deferred.push(s);
                        continue;
                    }
                    match backend.record_event(s) {
                        Ok(ev) => entry.events.push(TrackedEvent::new(Arc::clone(backend), ev)),
                        Err(Error::Cuda { code, .. }) if Error::is_capture_cu_result(code) => {
                            still_deferred.push(s);
                        }
                        Err(err) => {
                            if first_err.is_none() {
                                first_err = Some(err);
                            }
                            failed = true;
                        }
                    }
                }
                if failed {
                    self.quarantine(entry.kind);
                } else {
                    entry.deferred_streams = still_deferred;
                    remaining.push(entry);
                }
                continue;
            }

            // Capture-deferred zero-on-free entry: first fence all non-primary deferred streams,
            // then guard `primary_stream` against concurrent capture, wait behind all extra
            // events, enqueue `memset_async`, and record the post-memset completion event.
            let mut still_deferred = Vec::new();
            let mut failed = false;
            for s in entry.deferred_streams.drain(..) {
                if s == entry.primary_stream {
                    continue;
                }
                if failed || is_stream_capturing(s) {
                    still_deferred.push(s);
                    continue;
                }
                match backend.record_event(s) {
                    Ok(ev) => entry.events.push(TrackedEvent::new(Arc::clone(backend), ev)),
                    Err(Error::Cuda { code, .. }) if Error::is_capture_cu_result(code) => {
                        still_deferred.push(s);
                    }
                    Err(err) => {
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                        failed = true;
                    }
                }
            }
            if failed {
                self.quarantine(entry.kind);
                continue;
            }
            if !still_deferred.is_empty() || is_stream_capturing(entry.primary_stream) {
                still_deferred.push(entry.primary_stream);
                entry.deferred_streams = still_deferred;
                remaining.push(entry);
                continue;
            }
            let Some(_zero_guard) = try_begin_zero(entry.primary_stream) else {
                still_deferred.push(entry.primary_stream);
                entry.deferred_streams = still_deferred;
                remaining.push(entry);
                continue;
            };
            let Some((va, zero_bytes)) = self.pending_kind_va_and_bytes(&entry.kind) else {
                let err = Error::Poisoned("missing backing slab for deferred zero-on-free".into());
                if first_err.is_none() {
                    first_err = Some(err);
                }
                self.quarantine(entry.kind);
                continue;
            };
            let mut capture_deferred = false;
            for ev in &entry.events {
                match ev.stream_wait(entry.primary_stream) {
                    Ok(()) => {}
                    Err(Error::Cuda { code, .. }) if Error::is_capture_cu_result(code) => {
                        capture_deferred = true;
                        break;
                    }
                    Err(err) => {
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                        failed = true;
                        break;
                    }
                }
            }
            if failed {
                self.quarantine(entry.kind);
                continue;
            }
            if capture_deferred {
                still_deferred.push(entry.primary_stream);
                entry.deferred_streams = still_deferred;
                remaining.push(entry);
                continue;
            }
            match backend.memset_async(va, 0, zero_bytes, entry.primary_stream) {
                Ok(()) => {}
                Err(Error::Cuda { code, .. }) if Error::is_capture_cu_result(code) => {
                    still_deferred.push(entry.primary_stream);
                    entry.deferred_streams = still_deferred;
                    remaining.push(entry);
                    continue;
                }
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                    self.quarantine(entry.kind);
                    continue;
                }
            }
            match backend.record_event(entry.primary_stream) {
                Ok(ev) => {
                    entry.events.push(TrackedEvent::new(Arc::clone(backend), ev));
                    entry.needs_zero = false;
                    entry.already_zeroed = true;
                    remaining.push(entry);
                }
                Err(Error::Cuda { code, .. }) if Error::is_capture_cu_result(code) => {
                    entry.needs_zero = false;
                    entry.already_zeroed = true;
                    entry.deferred_streams.push(entry.primary_stream);
                    remaining.push(entry);
                }
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                    self.quarantine(entry.kind);
                }
            }
        }
        self.pending = remaining;
        first_err
    }

    fn is_kind_nccl_pinned(
        slabs: &HashMap<u64, SmallSlab>,
        kind: &PendingKind,
        is_nccl_pinned: &impl Fn(u64, usize) -> bool,
    ) -> bool {
        match kind {
            PendingKind::Small { slab_id, slot_idx } => slabs.get(slab_id).is_some_and(|s| {
                let ptr = s.va + (*slot_idx * s.slot_size) as u64;
                is_nccl_pinned(ptr, s.slot_size)
            }),
            PendingKind::Large(range) => is_nccl_pinned(range.va, range.physical_bytes()),
        }
    }

    /// Poll fences without changing physical accounting. Only an allocation may reuse the
    /// resulting empty mappings. A pressure poll follows this immediately with `trim_idle`.
    pub(crate) fn poll_fences<G>(
        &mut self,
        backend: &Arc<dyn VmmBackend>,
        excluded_streams: &HashSet<u64>,
        is_stream_capturing: impl Fn(u64) -> bool,
        try_begin_zero: impl Fn(u64) -> Option<G>,
        is_nccl_pinned: impl Fn(u64, usize) -> bool,
    ) -> Option<Error> {
        let err0 = self.flush_deferred_fences(backend, &is_stream_capturing, try_begin_zero);
        let empty = HashSet::new();
        let (err1, _dropped) =
            self.reconcile_pending_waits(&empty, &empty, &empty, excluded_streams, is_nccl_pinned);
        err0.or(err1)
    }

    fn is_entry_waitable(
        slabs: &HashMap<u64, SmallSlab>,
        entry: &PendingFree,
        excluded_streams: &HashSet<u64>,
        is_nccl_pinned: &impl Fn(u64, usize) -> bool,
    ) -> bool {
        if entry.failed
            || entry.needs_zero
            || !entry.deferred_streams.is_empty()
            || entry.events.is_empty()
        {
            return false;
        }
        if !excluded_streams.is_empty()
            && entry.streams.iter().any(|s| excluded_streams.contains(s))
        {
            return false;
        }
        !Self::is_kind_nccl_pinned(slabs, &entry.kind, is_nccl_pinned)
    }

    pub(crate) fn next_pending_id(&self) -> u64 {
        self.next_pending_id
    }

    pub(crate) fn has_waitable_pending_since(
        &self,
        min_pending_id: u64,
        excluded_streams: &HashSet<u64>,
        is_nccl_pinned: impl Fn(u64, usize) -> bool,
    ) -> bool {
        self.pending.iter().any(|entry| {
            entry.id >= min_pending_id
                && Self::is_entry_waitable(&self.slabs, entry, excluded_streams, &is_nccl_pinned)
        })
    }

    /// **Rung 4 (step A, under lock)**: select pending retirements covering up to `target_bytes`
    /// of guaranteed-releasable physical backing (excluding capturing/deferred streams, failed
    /// entries, NCCL-pinned ranges, and `skip_ids`) and mark every selected retirement with
    /// `waiters_in_flight += 1` BEFORE releasing the pool lock.
    ///
    /// Callers MUST reconcile every returned entry via [`Self::reconcile_pending_waits`] or
    /// fail/quarantine them via [`Self::abort_pending_waits`] on unwind so `waiters_in_flight`
    /// can never leak.
    pub(crate) fn begin_pending_waits_excluding(
        &mut self,
        target_bytes: usize,
        excluded_streams: &HashSet<u64>,
        skip_ids: &HashSet<u64>,
        is_nccl_pinned: impl Fn(u64, usize) -> bool,
    ) -> Vec<PendingWaitEntry> {
        if target_bytes == 0 {
            return Vec::new();
        }
        // Only count guaranteed-releasable physical bytes (`Large` ranges and small slabs whose
        // *all* outstanding slots are waitable pending) toward `approx_selected_bytes` so a
        // pending slot on a partially-live small slab never starves large pending buffers behind it.
        let mut eligible_slots_per_slab: HashMap<u64, usize> = HashMap::new();
        for entry in &self.pending {
            if skip_ids.contains(&entry.id)
                || !Self::is_entry_waitable(&self.slabs, entry, excluded_streams, &is_nccl_pinned)
            {
                continue;
            }
            if let PendingKind::Small { slab_id, .. } = &entry.kind {
                *eligible_slots_per_slab.entry(*slab_id).or_insert(0) += 1;
            }
        }

        let mut selected = Vec::new();
        let mut selected_slots_per_slab: HashMap<u64, usize> = HashMap::new();
        let mut approx_selected_bytes = 0usize;

        for entry in &mut self.pending {
            if target_bytes != usize::MAX && approx_selected_bytes >= target_bytes {
                break;
            }
            if skip_ids.contains(&entry.id)
                || !Self::is_entry_waitable(&self.slabs, entry, excluded_streams, &is_nccl_pinned)
            {
                continue;
            }
            let guaranteed_bytes = match &entry.kind {
                PendingKind::Small { slab_id, .. } => {
                    if let Some(slab) = self.slabs.get(slab_id)
                        && slab.outstanding_slots > 0
                        && eligible_slots_per_slab.get(slab_id).copied().unwrap_or(0)
                            >= slab.outstanding_slots
                    {
                        let count = selected_slots_per_slab.entry(*slab_id).or_insert(0);
                        *count += 1;
                        if *count == slab.outstanding_slots {
                            slab.physical_bytes
                        } else {
                            0
                        }
                    } else {
                        0
                    }
                }
                PendingKind::Large(range) => range.physical_bytes(),
            };
            entry.waiters_in_flight = entry.waiters_in_flight.saturating_add(1);
            selected.push(PendingWaitEntry {
                pending_id: entry.id,
                events: entry.events.clone(),
            });
            approx_selected_bytes = approx_selected_bytes.saturating_add(guaranteed_bytes);
        }
        selected
    }

    /// **Unwind / abort safety (under lock)**: called from the off-lock waiter's `Drop` guard if
    /// the waiter exits without reconciling. Decrements `waiters_in_flight`, latches `failed =
    /// true`, permanently quarantines every affected retirement, and returns drained events so
    /// their `destroy_event` calls execute strictly off-lock.
    pub(crate) fn abort_pending_waits(
        &mut self,
        failed_ids: &HashSet<u64>,
    ) -> Vec<Arc<TrackedEvent>> {
        let pending = std::mem::take(&mut self.pending);
        let mut remaining = Vec::with_capacity(pending.len());
        let mut dropped_events = Vec::new();
        for mut entry in pending {
            if failed_ids.contains(&entry.id) {
                entry.waiters_in_flight = entry.waiters_in_flight.saturating_sub(1);
                entry.failed = true;
                dropped_events.append(&mut entry.events);
                self.quarantine(entry.kind);
            } else {
                remaining.push(entry);
            }
        }
        self.pending = remaining;
        dropped_events
    }

    /// **Rung 4 (step C, re-locked after off-lock sync)** & **Rung 1 poll**:
    /// - Decrements `waiters_in_flight` for every entry in `waited_ids`.
    /// - Latches `failed = true` and permanently quarantines any entry whose wait failed, whose
    ///   `TrackedEvent` carries a sticky failure, or whose `query()` fails. Failure permanently
    ///   wins over any prior or concurrent `completed` poll.
    /// - Never finalizes, recycles, or unmaps any retirement while `waiters_in_flight > 0` or
    ///   once `failed == true`.
    /// - Returns `(first_err, dropped_events)` so callers can drop drained
    ///   `TrackedEvent`s off-lock.
    pub(crate) fn reconcile_pending_waits(
        &mut self,
        waited_ids: &HashSet<u64>,
        synced_ids: &HashSet<u64>,
        failed_ids: &HashSet<u64>,
        excluded_streams: &HashSet<u64>,
        is_nccl_pinned: impl Fn(u64, usize) -> bool,
    ) -> (Option<Error>, Vec<Arc<TrackedEvent>>) {
        let pending = std::mem::take(&mut self.pending);
        let mut remaining = Vec::with_capacity(pending.len());
        let mut dropped_events = Vec::new();
        let mut first_err: Option<Error> = None;

        for mut entry in pending {
            if waited_ids.contains(&entry.id) {
                entry.waiters_in_flight = entry.waiters_in_flight.saturating_sub(1);
                if failed_ids.contains(&entry.id) {
                    entry.failed = true;
                }
            }

            if !entry.failed {
                for ev in &entry.events {
                    if let Some(err) = ev.sticky_error() {
                        entry.failed = true;
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                        break;
                    }
                }
            }

            if entry.failed {
                dropped_events.append(&mut entry.events);
                self.quarantine(entry.kind);
                continue;
            }

            if entry.needs_zero
                || !entry.deferred_streams.is_empty()
                || (!excluded_streams.is_empty()
                    && entry.streams.iter().any(|s| excluded_streams.contains(s)))
            {
                remaining.push(entry);
                continue;
            }

            let mut all_completed = true;
            let entry_synced = synced_ids.contains(&entry.id);
            for ev in &entry.events {
                if let Some(err) = ev.sticky_error() {
                    entry.failed = true;
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                    break;
                }
                if entry_synced && ev.is_completed() {
                    continue;
                }
                match ev.query() {
                    Ok(true) => {}
                    Ok(false) => {
                        all_completed = false;
                    }
                    Err(err) => {
                        entry.failed = true;
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                        break;
                    }
                }
            }

            if entry.failed {
                dropped_events.append(&mut entry.events);
                self.quarantine(entry.kind);
            } else if all_completed && entry.waiters_in_flight == 0 {
                dropped_events.append(&mut entry.events);
                if Self::is_kind_nccl_pinned(&self.slabs, &entry.kind, &is_nccl_pinned) {
                    remaining.push(entry);
                } else {
                    self.finalize_pending_kind(entry.kind, entry.already_zeroed);
                }
            } else {
                if entry.waiters_in_flight == 0 {
                    let mut still_pending = Vec::new();
                    for ev in entry.events.drain(..) {
                        if ev.is_completed() {
                            dropped_events.push(ev);
                        } else {
                            still_pending.push(ev);
                        }
                    }
                    entry.events = still_pending;
                }
                remaining.push(entry);
            }
        }
        self.pending = remaining;
        (first_err, dropped_events)
    }

    fn finalize_pending_kind(&mut self, kind: PendingKind, already_zeroed: bool) {
        match kind {
            PendingKind::Small { slab_id, slot_idx } => {
                if let Some(slab) = self.slabs.get_mut(&slab_id) {
                    slab.outstanding_slots = slab.outstanding_slots.saturating_sub(1);
                    if !already_zeroed {
                        slab.mark_slot_dirty(slot_idx);
                    }
                    slab.free_slots.push(slot_idx);
                }
            }
            PendingKind::Large(mut range) => {
                range.dirty = !already_zeroed;
                self.idle_large.push(range);
            }
        }
    }

    /// Never return partially released backing to the pool or grant fictitious capacity.
    fn release_idle_range(
        &mut self,
        backend: &Arc<dyn VmmBackend>,
        range: LargeRange,
    ) -> Result<()> {
        let release = || {
            let mut at = range.va;
            for &(handle, bytes) in &range.parts {
                backend.unmap(at, bytes)?;
                backend.release_physical(handle)?;
                at += bytes as u64;
            }
            backend.free_va(range.va, range.reserved_bytes)
        };
        if let Err(err) = release() {
            self.quarantine(PendingKind::Large(range));
            return Err(err);
        }
        self.mapped_bytes -= range.physical_bytes();
        self.unmaps += range.parts.len() as u64;
        Ok(())
    }

    pub(crate) fn trim_idle(
        &mut self,
        backend: &Arc<dyn VmmBackend>,
        target_bytes: usize,
        is_nccl_pinned: impl Fn(u64, usize) -> bool,
    ) -> (usize, Option<Error>) {
        self.trim_idle_inner(backend, target_bytes, false, is_nccl_pinned)
    }

    /// Single-lock release of already-clean idle slabs and ranges (used when `zero_vram_on_free`
    /// is enabled so allocations already zeroed on `drop_on_stream` unmap under one lock with zero
    /// extra `memset_async` or `stream_synchronize`, `var-052`).
    pub(crate) fn trim_idle_clean(
        &mut self,
        backend: &Arc<dyn VmmBackend>,
        target_bytes: usize,
        is_nccl_pinned: impl Fn(u64, usize) -> bool,
    ) -> (usize, Option<Error>) {
        self.trim_idle_inner(backend, target_bytes, true, is_nccl_pinned)
    }

    fn trim_idle_inner(
        &mut self,
        backend: &Arc<dyn VmmBackend>,
        target_bytes: usize,
        clean_only: bool,
        is_nccl_pinned: impl Fn(u64, usize) -> bool,
    ) -> (usize, Option<Error>) {
        let before = self.mapped_bytes;
        let mut first_err = None;
        let empty_ids: Vec<(u64, usize)> = self
            .slabs
            .iter()
            .filter(|(_, s)| {
                s.is_completely_free()
                    && (!clean_only || !s.has_dirty_free_slots())
                    && !is_nccl_pinned(s.va, s.physical_bytes)
            })
            .map(|(&id, s)| (id, s.class_idx))
            .collect();
        for (id, class_idx) in empty_ids {
            if before - self.mapped_bytes >= target_bytes {
                break;
            }
            if let Some(slab) = self.slabs.remove(&id) {
                self.slabs_by_class[class_idx].retain(|&sid| sid != id);
                let range = LargeRange {
                    va: slab.va,
                    reserved_bytes: slab.physical_bytes,
                    parts: vec![(slab.handle, slab.physical_bytes)],
                    dirty: false,
                };
                if let Err(err) = self.release_idle_range(backend, range) {
                    first_err.get_or_insert(err);
                }
            }
        }
        // Prefer smaller ranges for a limited request. Full drains never need sorting.
        if target_bytes < before && before - self.mapped_bytes < target_bytes {
            self.idle_large
                .sort_unstable_by_key(|range| std::cmp::Reverse(range.physical_bytes()));
        }
        for i in (0..self.idle_large.len()).rev() {
            if before - self.mapped_bytes >= target_bytes {
                break;
            }
            let range = &self.idle_large[i];
            if (clean_only && range.dirty) || is_nccl_pinned(range.va, range.physical_bytes()) {
                continue;
            }
            let range = self.idle_large.swap_remove(i);
            if let Err(err) = self.release_idle_range(backend, range) {
                first_err.get_or_insert(err);
            }
        }
        (before - self.mapped_bytes, first_err)
    }

    pub(crate) fn has_dirty_idle(&self) -> bool {
        self.idle_large.iter().any(|r| r.dirty)
            || self
                .slabs
                .values()
                .any(|s| s.is_completely_free() && s.has_dirty_free_slots())
    }

    /// Detach dirty idle slabs and dedicated ranges up to `target_bytes` for off-lock zero +
    /// stream sync + unmap (`scrub_free_vram` or post-toggle dirty scrub, `var-052`).
    ///
    /// Adds detached physical bytes to `self.scrubbing_idle_bytes` so `idle_mapped_bytes` (and
    /// thus `bytes_in_use_for`) remains completely invariant for concurrent sessions while
    /// scrubbing runs off-lock. Callers MUST commit via [`Self::commit_scrubbed_idle`].
    pub(crate) fn detach_dirty_idle(
        &mut self,
        target_bytes: usize,
        is_nccl_pinned: impl Fn(u64, usize) -> bool,
    ) -> Vec<LargeRange> {
        let mut detached = Vec::new();
        let mut detached_bytes = 0usize;

        let empty_dirty_ids: Vec<(u64, usize)> = self
            .slabs
            .iter()
            .filter(|(_, s)| {
                s.is_completely_free()
                    && s.has_dirty_free_slots()
                    && !is_nccl_pinned(s.va, s.physical_bytes)
            })
            .map(|(&id, s)| (id, s.class_idx))
            .collect();
        for (id, class_idx) in empty_dirty_ids {
            if detached_bytes >= target_bytes {
                break;
            }
            if let Some(slab) = self.slabs.remove(&id) {
                self.slabs_by_class[class_idx].retain(|&sid| sid != id);
                let phys = slab.physical_bytes;
                detached_bytes = detached_bytes.saturating_add(phys);
                detached.push(LargeRange {
                    va: slab.va,
                    reserved_bytes: phys,
                    parts: vec![(slab.handle, phys)],
                    dirty: true,
                });
            }
        }
        if target_bytes < self.mapped_bytes && detached_bytes < target_bytes {
            self.idle_large
                .sort_unstable_by_key(|range| std::cmp::Reverse(range.physical_bytes()));
        }
        for i in (0..self.idle_large.len()).rev() {
            if detached_bytes >= target_bytes {
                break;
            }
            let range = &self.idle_large[i];
            if !range.dirty || is_nccl_pinned(range.va, range.physical_bytes()) {
                continue;
            }
            let range = self.idle_large.swap_remove(i);
            detached_bytes = detached_bytes.saturating_add(range.physical_bytes());
            detached.push(range);
        }
        self.scrubbing_idle_bytes = self.scrubbing_idle_bytes.saturating_add(detached_bytes);
        detached
    }

    /// Reconcile an off-lock dirty-idle scrub started by [`Self::detach_dirty_idle`].
    pub(crate) fn commit_scrubbed_idle(
        &mut self,
        released_bytes: usize,
        released_parts: u64,
        failed_ranges: Vec<LargeRange>,
    ) {
        let failed_bytes: usize = failed_ranges
            .iter()
            .map(LargeRange::physical_bytes)
            .fold(0usize, usize::saturating_add);
        let total = released_bytes.saturating_add(failed_bytes);
        self.scrubbing_idle_bytes = self.scrubbing_idle_bytes.saturating_sub(total);
        self.mapped_bytes = self.mapped_bytes.saturating_sub(released_bytes);
        self.unmaps += released_parts;
        for range in failed_ranges {
            self.quarantine(PendingKind::Large(range));
        }
    }

    /// Check out dirty free slots of partially-live [`SmallSlab`]s for off-lock zeroing by
    /// `scrub_free_vram` (`var-052`). Increments `outstanding_slots` so neither concurrent
    /// allocation nor trim can touch the slots or unmap their slabs while zeroing runs.
    pub(crate) fn checkout_dirty_free_slots(
        &mut self,
        is_nccl_pinned: impl Fn(u64, usize) -> bool,
    ) -> Vec<DirtySlotCheckout> {
        let mut out = Vec::new();
        for (&slab_id, slab) in &mut self.slabs {
            if slab.is_completely_free() || !slab.has_dirty_free_slots() {
                continue;
            }
            let free_slots = std::mem::take(&mut slab.free_slots);
            let mut kept = Vec::with_capacity(free_slots.len());
            for slot_idx in free_slots {
                let va = slab.va + (slot_idx * slab.slot_size) as u64;
                if slab.is_slot_dirty(slot_idx) && !is_nccl_pinned(va, slab.slot_size) {
                    slab.outstanding_slots += 1;
                    out.push(DirtySlotCheckout {
                        slab_id,
                        slot_idx,
                        va,
                        bytes: slab.slot_size,
                    });
                } else {
                    kept.push(slot_idx);
                }
            }
            slab.free_slots = kept;
        }
        out
    }

    /// Reconcile dirty free slots checked out by [`Self::checkout_dirty_free_slots`].
    /// On success, clears dirty bits and returns slots to `free_slots`; on failure/unwind,
    /// permanently quarantines them without recycling or unmapping their backing slab.
    pub(crate) fn finish_dirty_free_slots(
        &mut self,
        slots: Vec<DirtySlotCheckout>,
        succeeded: bool,
    ) {
        if succeeded {
            for slot in slots {
                if let Some(slab) = self.slabs.get_mut(&slot.slab_id) {
                    slab.clear_slot_dirty(slot.slot_idx);
                    slab.outstanding_slots = slab.outstanding_slots.saturating_sub(1);
                    slab.free_slots.push(slot.slot_idx);
                }
            }
        } else {
            for slot in slots {
                self.quarantine(PendingKind::Small {
                    slab_id: slot.slab_id,
                    slot_idx: slot.slot_idx,
                });
            }
        }
    }
}
