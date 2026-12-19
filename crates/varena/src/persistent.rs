//! 2 MiB VMM [`PersistentPool`] replacing the legacy 16 MiB `working.rs` chunk allocator.
//!
//! Eliminates 16 MiB chunk stranding completely:
//! - **Small allocations (`<= 1 MiB`)**: size-classed 2 MiB VMM slabs (`4 KiB .. 1 MiB`).
//!   Each slab holds ONE 2 MiB VMM physical handle + VA range; as soon as all slots in a slab
//!   are free and their stream fences have completed, that exact 2 MiB physical handle is unmapped
//!   and released back to CUDA.
//! - **Large allocations (`> 1 MiB`, i.e. `>= 2 MiB` physical)**: dedicated VMM VA reservation
//!   backed by exact 2 MiB physical handles (`align_up(bytes, 2 MiB)`). Freeing a large
//!   allocation unmaps and releases every single 2 MiB physical handle as soon as its stream
//!   fence completes.
//! - **Stream-fenced `drop_on_stream(ptr, stream)`**: records a `CUevent` on `stream` (plus any
//!   extra streams registered via `record_stream(ptr, stream)`) so Rung 1 polls non-blockingly
//!   and Rung 2 synchronizes pending events strictly **off-lock** before unmapping!
#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::backend::{SLAB_GRANULARITY, VmmBackend, align_up};
use crate::error::{Error, Result};

/// Reference-counted owner of a recorded CUDA event handle (`CUevent`).
///
/// Guarantees `backend.destroy_event(handle)` executes **exclusively** in `Drop` once the last
/// holder releases its `Arc<TrackedEvent>` — eliminating use-after-destroy races between off-lock
/// `sync_event` / `query_event` / `stream_wait_event` and concurrent completion polling.
pub(crate) struct TrackedEvent {
    backend: Arc<dyn VmmBackend>,
    handle: u64,
    completed: AtomicBool,
}

impl TrackedEvent {
    pub(crate) fn new(backend: Arc<dyn VmmBackend>, handle: u64) -> Arc<Self> {
        Arc::new(Self {
            backend,
            handle,
            completed: AtomicBool::new(false),
        })
    }

    pub(crate) fn query(&self) -> Result<bool> {
        if self.completed.load(Ordering::Acquire) {
            return Ok(true);
        }
        let done = self.backend.query_event(self.handle)?;
        if done {
            self.completed.store(true, Ordering::Release);
        }
        Ok(done)
    }

    pub(crate) fn sync(&self) -> Result<()> {
        if self.completed.load(Ordering::Acquire) {
            return Ok(());
        }
        self.backend.sync_event(self.handle)?;
        self.completed.store(true, Ordering::Release);
        Ok(())
    }

    pub(crate) fn stream_wait(&self, stream: u64) -> Result<()> {
        if self.completed.load(Ordering::Acquire) {
            return Ok(());
        }
        self.backend.stream_wait_event(stream, self.handle)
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
    /// Number of slots currently handed out to callers (live + pending stream fence).
    outstanding_slots: usize,
}

impl SmallSlab {
    fn is_completely_free(&self) -> bool {
        self.outstanding_slots == 0 && self.free_slots.len() == self.slot_count
    }
}

struct LiveSmallAlloc {
    slab_id: u64,
    slot_idx: usize,
    requested_bytes: usize,
    extra_streams: Vec<u64>,
}

struct LiveLargeAlloc {
    va: u64,
    physical_bytes: usize,
    requested_bytes: usize,
    handles: Vec<u64>,
    extra_streams: Vec<u64>,
}

enum PendingKind {
    Small {
        slab_id: u64,
        slot_idx: usize,
    },
    Large {
        va: u64,
        physical_bytes: usize,
        handles: Vec<u64>,
    },
}

struct PendingFree {
    id: u64,
    kind: PendingKind,
    events: Vec<Arc<TrackedEvent>>,
    /// Streams that were undergoing CUDA Graph capture at `drop_on_stream` time so recording a
    /// fence event was deferred until capture ends (avoiding `CUDA_ERROR_CAPTURED_EVENT`).
    deferred_streams: Vec<u64>,
    streams: Vec<u64>,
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
/// NOTE: Never calls `backend.sync_event(...)` while locked! Rung 2 extracts pending event
/// handles via [`Self::collect_pending_events`], synchronizes them strictly off-lock, then calls
/// [`Self::finish_synced_and_unmap`].
pub(crate) struct PersistentPool {
    granularity: usize,
    next_slab_id: u64,
    next_pending_id: u64,
    slabs: HashMap<u64, SmallSlab>,
    /// Per size class, slab IDs that may have free slots.
    slabs_by_class: [Vec<u64>; SIZE_CLASSES.len()],
    live_small: HashMap<u64, LiveSmallAlloc>,
    live_large: HashMap<u64, LiveLargeAlloc>,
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
                PendingKind::Large { physical_bytes, .. } => *physical_bytes,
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

    /// Try to satisfy a small allocation (`<= 1 MiB`) from an existing 2 MiB slab with a free slot
    /// (zero driver calls — safe even during CUDA graph capture!).
    pub(crate) fn try_alloc_small_fast(&mut self, bytes: usize) -> Option<u64> {
        let req = bytes.max(ALLOC_ALIGN);
        let class_idx = size_class_index(req)?;
        let slab_ids = &self.slabs_by_class[class_idx];
        for &slab_id in slab_ids {
            if let Some(slab) = self.slabs.get_mut(&slab_id)
                && let Some(slot_idx) = slab.free_slots.pop()
            {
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
                return Some(ptr);
            }
        }
        None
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
            outstanding_slots: 1,
        };
        self.slabs.insert(slab_id, slab);
        self.slabs_by_class[class_idx].push(slab_id);
        self.mapped_bytes = self.mapped_bytes.saturating_add(slab_bytes);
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

    /// Install a freshly allocated large allocation (`> 1 MiB`) backed by exact 2 MiB physical
    /// handles mapped contiguously into a dedicated VMM VA reservation.
    pub(crate) fn install_large_alloc(
        &mut self,
        backend: &Arc<dyn VmmBackend>,
        bytes: usize,
        handles: Vec<u64>,
    ) -> Result<u64> {
        let gran = self.granularity;
        let physical_bytes = handles.len() * gran;
        let va = backend.reserve_va(physical_bytes)?;
        for (idx, &h) in handles.iter().enumerate() {
            let chunk_va = va + (idx * gran) as u64;
            if let Err(err) = backend.map(chunk_va, gran, h) {
                for prev in 0..idx {
                    let _ = backend.unmap(va + (prev * gran) as u64, gran);
                }
                let _ = backend.free_va(va, physical_bytes);
                return Err(err);
            }
        }
        self.mapped_bytes = self.mapped_bytes.saturating_add(physical_bytes);
        self.live_bytes = self.live_bytes.saturating_add(bytes);
        self.live_large.insert(
            va,
            LiveLargeAlloc {
                va,
                physical_bytes,
                requested_bytes: bytes,
                handles,
                extra_streams: Vec::new(),
            },
        );
        Ok(va)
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
            PendingKind::Large { physical_bytes, .. } => *physical_bytes,
        };
        // Note: For `Small`, `slab.outstanding_slots` intentionally stays > 0 and `slot_idx` is
        // never pushed back into `free_slots` so neither the slot nor its backing 2 MiB slab can
        // ever be recycled or unmapped. For `Large`, VA & physical handles stay mapped and counted
        // in `self.mapped_bytes`.
        self.quarantined.push(QuarantinedAlloc { _kind: kind, bytes });
    }

    /// Stream-fenced free: records a `CUevent` on `stream` (and any extra recorded streams)
    /// and queues the allocation for completion polling (Rung 1) or off-lock sync (Rung 4).
    ///
    /// Any stream currently undergoing CUDA Graph capture is recorded in `deferred_streams`
    /// without calling `record_event` (avoiding `CUDA_ERROR_CAPTURED_EVENT` / poisoning) and
    /// fenced automatically once capture ends.
    ///
    /// Refuses with [`Error::NcclPinned`] if the allocation overlaps an NCCL-registered range.
    /// If `record_event` fails on a non-capturing stream, the allocation is **quarantined**
    /// (NEVER recycled or unmapped) and the original CUDA error is propagated!
    pub(crate) fn drop_on_stream(
        &mut self,
        backend: &Arc<dyn VmmBackend>,
        ptr: u64,
        stream: u64,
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
        if let Some(alloc) = self.live_large.get(&ptr)
            && is_nccl_pinned(alloc.va, alloc.physical_bytes)
        {
            return Err(Error::NcclPinned {
                va: alloc.va,
                bytes: alloc.physical_bytes,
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
            (
                PendingKind::Large {
                    va: alloc.va,
                    physical_bytes: alloc.physical_bytes,
                    handles: alloc.handles,
                },
                alloc.extra_streams,
            )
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
        self.pending.iter().any(|p| !p.deferred_streams.is_empty())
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

    /// Record post-capture events for any deferred streams that are no longer capturing.
    pub(crate) fn flush_deferred_fences(
        &mut self,
        backend: &Arc<dyn VmmBackend>,
        is_stream_capturing: impl Fn(u64) -> bool,
    ) -> Option<Error> {
        let pending = std::mem::take(&mut self.pending);
        let mut remaining = Vec::with_capacity(pending.len());
        let mut first_err: Option<Error> = None;

        for mut entry in pending {
            if entry.deferred_streams.is_empty() {
                remaining.push(entry);
                continue;
            }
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
        }
        self.pending = remaining;
        first_err
    }

    fn is_pending_nccl_pinned(
        &self,
        kind: &PendingKind,
        is_nccl_pinned: &impl Fn(u64, usize) -> bool,
    ) -> bool {
        match kind {
            PendingKind::Small { slab_id, slot_idx } => self.slabs.get(slab_id).is_some_and(|s| {
                let ptr = s.va + (*slot_idx * s.slot_size) as u64;
                is_nccl_pinned(ptr, s.slot_size)
            }),
            PendingKind::Large {
                va, physical_bytes, ..
            } => is_nccl_pinned(*va, *physical_bytes),
        }
    }

    /// **Rung 1 (zero-sync)**: flush any post-capture deferred frees, poll every pending event
    /// non-blockingly, recycle completed slots, and unmap empty 2 MiB slabs / completed large
    /// ranges (skipping NCCL-pinned VA ranges or capturing streams).
    pub(crate) fn poll_and_unmap_free(
        &mut self,
        backend: &Arc<dyn VmmBackend>,
        excluded_streams: &HashSet<u64>,
        is_stream_capturing: impl Fn(u64) -> bool,
        is_nccl_pinned: impl Fn(u64, usize) -> bool,
    ) -> (usize, Option<Error>) {
        let err0 = self.flush_deferred_fences(backend, &is_stream_capturing);
        let (freed, err1) =
            self.finish_synced_and_unmap(backend, &[], &[], excluded_streams, is_nccl_pinned);
        (freed, err0.or(err1))
    }

    /// **Rung 4 (step A, under lock)**: collect pending `(pending_id, tracked_event, approx_bytes)`
    /// tuples excluding capturing/deferred streams and NCCL-pinned ranges so the caller can call
    /// `ev.sync()` strictly **outside** the `state` Mutex with guaranteed handle liveness!
    pub(crate) fn collect_pending_events_excluding(
        &self,
        excluded_streams: &HashSet<u64>,
        is_nccl_pinned: impl Fn(u64, usize) -> bool,
    ) -> Vec<(u64, Arc<TrackedEvent>, usize)> {
        let mut out = Vec::new();
        for entry in &self.pending {
            if !entry.deferred_streams.is_empty() {
                continue;
            }
            if !excluded_streams.is_empty()
                && entry.streams.iter().any(|s| excluded_streams.contains(s))
            {
                continue;
            }
            if self.is_pending_nccl_pinned(&entry.kind, &is_nccl_pinned) {
                continue;
            }
            let approx_bytes = match &entry.kind {
                PendingKind::Small { slab_id, .. } => self
                    .slabs
                    .get(slab_id)
                    .map_or(self.granularity, |s| s.physical_bytes),
                PendingKind::Large { physical_bytes, .. } => *physical_bytes,
            };
            for ev in &entry.events {
                out.push((entry.id, Arc::clone(ev), approx_bytes));
            }
        }
        out
    }

    /// **Rung 4 (step C, re-locked after off-lock sync)**: mark synced `(pending_id, event)` pairs
    /// complete, release their references, quarantine any entry whose fence failed `sync_event` or
    /// `query_event`, and unmap every verified-completed 2 MiB slab / large allocation (skipping
    /// any NCCL-registered VA ranges or capturing streams).
    pub(crate) fn finish_synced_and_unmap(
        &mut self,
        backend: &Arc<dyn VmmBackend>,
        synced_events: &[(u64, Arc<TrackedEvent>)],
        failed_events: &[(u64, Arc<TrackedEvent>)],
        excluded_streams: &HashSet<u64>,
        is_nccl_pinned: impl Fn(u64, usize) -> bool,
    ) -> (usize, Option<Error>) {
        let pending = std::mem::take(&mut self.pending);
        let mut remaining = Vec::with_capacity(pending.len());
        let mut freed = 0usize;
        let mut first_err: Option<Error> = None;

        for mut entry in pending {
            if !entry.deferred_streams.is_empty()
                || (!excluded_streams.is_empty()
                    && entry.streams.iter().any(|s| excluded_streams.contains(s)))
            {
                remaining.push(entry);
                continue;
            }
            let entry_id = entry.id;
            let mut still_pending = Vec::new();
            let mut fence_failed = false;
            for ev in entry.events.drain(..) {
                if fence_failed {
                    continue;
                }
                if failed_events
                    .iter()
                    .any(|(id, f)| *id == entry_id && Arc::ptr_eq(f, &ev))
                {
                    still_pending.clear();
                    fence_failed = true;
                } else if synced_events
                    .iter()
                    .any(|(id, s)| *id == entry_id && Arc::ptr_eq(s, &ev))
                {
                    // Drop `ev` from this entry; underlying handle destroys only when all holders drop.
                } else {
                    match ev.query() {
                        Ok(true) => {}
                        Ok(false) => still_pending.push(ev),
                        Err(err) => {
                            still_pending.clear();
                            if first_err.is_none() {
                                first_err = Some(err);
                            }
                            fence_failed = true;
                        }
                    }
                }
            }
            if fence_failed {
                self.quarantine(entry.kind);
            } else if still_pending.is_empty() {
                if self.is_pending_nccl_pinned(&entry.kind, &is_nccl_pinned) {
                    entry.events = Vec::new();
                    remaining.push(entry);
                } else {
                    freed = freed.saturating_add(self.finalize_pending_kind(backend, entry.kind));
                }
            } else {
                entry.events = still_pending;
                remaining.push(entry);
            }
        }
        self.pending = remaining;
        freed = freed.saturating_add(self.unmap_empty_small_slabs(backend, &is_nccl_pinned));
        (freed, first_err)
    }

    fn finalize_pending_kind(&mut self, backend: &Arc<dyn VmmBackend>, kind: PendingKind) -> usize {
        match kind {
            PendingKind::Small { slab_id, slot_idx } => {
                if let Some(slab) = self.slabs.get_mut(&slab_id) {
                    slab.outstanding_slots = slab.outstanding_slots.saturating_sub(1);
                    slab.free_slots.push(slot_idx);
                }
                0
            }
            PendingKind::Large {
                va,
                physical_bytes,
                handles,
            } => {
                let gran = self.granularity;
                for (idx, h) in handles.into_iter().enumerate() {
                    let _ = backend.unmap(va + (idx * gran) as u64, gran);
                    let _ = backend.release_physical(h);
                }
                let _ = backend.free_va(va, physical_bytes);
                self.mapped_bytes = self.mapped_bytes.saturating_sub(physical_bytes);
                physical_bytes
            }
        }
    }

    fn unmap_empty_small_slabs(
        &mut self,
        backend: &Arc<dyn VmmBackend>,
        is_nccl_pinned: &impl Fn(u64, usize) -> bool,
    ) -> usize {
        let empty_ids: Vec<(u64, usize)> = self
            .slabs
            .iter()
            .filter(|(_, s)| {
                s.is_completely_free() && !is_nccl_pinned(s.va, s.physical_bytes)
            })
            .map(|(&id, s)| (id, s.class_idx))
            .collect();
        let mut freed = 0usize;
        for (id, class_idx) in empty_ids {
            if let Some(slab) = self.slabs.remove(&id) {
                self.slabs_by_class[class_idx].retain(|&sid| sid != id);
                let _ = backend.unmap(slab.va, slab.physical_bytes);
                let _ = backend.release_physical(slab.handle);
                let _ = backend.free_va(slab.va, slab.physical_bytes);
                self.mapped_bytes = self.mapped_bytes.saturating_sub(slab.physical_bytes);
                freed = freed.saturating_add(slab.physical_bytes);
            }
        }
        freed
    }
}
