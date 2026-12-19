//! 2 MiB VMM [`WeightRegion`], 3-state machine (`Unmapped | Mapped | Pinned`), [`Source`],
//! [`Pin`], [`Fill`], async [`FillSession`], and Belady [`LoopPlan`] with background lookahead.
#![allow(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread::ThreadId;

use crate::backend::{VmmBackend, align_up, next_id};
use crate::chunk_slab::{ChunkSha256, PhysicalVmmSlab, SlabFillClaim};
use crate::error::{Error, Result};
use crate::manager::GpuMemoryManager;

/// 3-state residency machine for every [`WeightRegion`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionState {
    /// Stable VA reserved (`cuMemAddressReserve`), 0 B physical VRAM mapped.
    Unmapped,
    /// Physical 2 MiB VMM slabs mapped and populated, `pin_count == 0` (evictable in Rung 3).
    Mapped,
    /// Physical 2 MiB VMM slabs mapped and actively pinned (`pin_count > 0`, never evicted).
    Pinned,
}

/// Physical 2 MiB slab backing one slice of a [`WeightRegion`].
pub(crate) enum PhysicalSlab {
    Shared(Arc<PhysicalVmmSlab<u64>>),
    Owned { handle: u64, bytes: usize },
}

impl PhysicalSlab {
    #[inline]
    pub(crate) fn bytes(&self) -> usize {
        match self {
            Self::Shared(s) => s.bytes(),
            Self::Owned { bytes, .. } => *bytes,
        }
    }
}

/// Derive a deterministic per-2MiB-slab content key for multi-slab SHA-256 deduplication.
fn derive_slab_sha(base: ChunkSha256, slab_idx: usize, total_slabs: usize) -> ChunkSha256 {
    if total_slabs <= 1 && slab_idx == 0 {
        return base;
    }
    // Mix slab index + total slabs into the 32-byte digest deterministically (FNV-1a / XOR fold).
    let mut out = base;
    let idx_bytes = (slab_idx as u64).to_le_bytes();
    let tot_bytes = (total_slabs as u64).to_le_bytes();
    for i in 0..8 {
        out[i] ^= idx_bytes[i].wrapping_mul(0x9e).wrapping_add(i as u8);
        out[8 + i] ^= tot_bytes[i].wrapping_mul(0x37).wrapping_add(0x5a);
        out[16 + i] = out[16 + i].wrapping_add(idx_bytes[i] ^ 0xa5);
        out[24 + i] = out[24 + i].wrapping_add(tot_bytes[i] ^ 0x3c);
    }
    out
}

/// Data source supplying bytes for a [`WeightRegion`] and optional D2H capture before eviction.
pub trait Source: Send + Sync + 'static {
    /// Populate `fill` and publish it. When `consumer` is `Some(stream)`, order `stream` behind
    /// the fill and return `Ok(Some(pin))`. When `consumer` is `None` (background lookahead
    /// worker), publish without returning a pin (`Ok(None)`), or return `Err(Error::Busy)` to
    /// decline. Never called while `GpuMemoryManager::state` Mutex is held or during capture.
    fn fill(&self, fill: Fill, consumer: Option<u64>) -> Result<Option<Pin>>;

    /// Whether the background lookahead worker may fill this region ahead of demand.
    fn ahead(&self) -> bool {
        false
    }

    /// Whether demand fills read from disk/host so lookahead should yield first.
    fn reads(&self) -> bool {
        true
    }

    /// Signal an in-flight lookahead fill to abort promptly (non-blocking).
    fn stop(&self) {}

    /// Persist live GPU contents to host RAM (`PinnedHostCache`) before Rung 3 unmaps physical
    /// pages. Invoked strictly **outside** `GpuMemoryManager::state` Mutex while `pin` keeps
    /// the region pinned and mapped.
    ///
    /// Returning `Ok(())` certifies all D2H copies have completed on the host so `varena` may
    /// clear `evict_capture_needed` and unmap. Returning `Err(_)` keeps the region resident.
    fn capture_before_evict(&self, _pin: &Pin) -> Result<()> {
        Ok(())
    }
}

/// Outcome of checked native fill-resource retirement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FillRetirement {
    Complete,
    Pending,
}

/// Native host/stream resource retained until async DMA fill events complete.
///
/// # Safety
/// `retire` runs only after every producer event in [`FillOwners`] has completed.
pub unsafe trait FillResource: Send + 'static {
    fn retire(&mut self) -> Result<FillRetirement>;
}

/// Streams and host resources retained until an async DMA fill finishes.
pub struct FillOwners {
    pub(crate) streams: Vec<u64>,
    pub(crate) resources: Vec<Box<dyn FillResource>>,
}

impl FillOwners {
    /// # Safety
    /// Every stream in `streams` is live on the target device's primary context, and `resources`
    /// retains all host staging buffers and stream handles until checked retirement.
    pub unsafe fn new(streams: Vec<u64>, resources: Vec<Box<dyn FillResource>>) -> Self {
        Self { streams, resources }
    }
}

/// Destination device buffer exposed by [`FillSession::begin`].
#[derive(Clone, Copy, Debug)]
pub struct FillDestination {
    pub device: i32,
    pub ptr: u64,
    pub bytes: usize,
}

/// Lightweight metadata ticket returned by [`FillSession::publish`] / [`FillSession::abort`].
#[derive(Clone, Copy, Debug)]
pub struct FillTicket {
    pub published: bool,
}

pub(crate) struct PendingFillRetire {
    pub(crate) events: Vec<u64>,
    pub(crate) resources: Vec<Box<dyn FillResource>>,
}

pub(crate) struct RegionInner {
    pub(crate) state: RegionState,
    pub(crate) pin_count: usize,
    pub(crate) filling: bool,
    pub(crate) slabs: Vec<PhysicalSlab>,
    /// Last-consumer GPU event handles recorded by `Pin::into_fenced_region`.
    pub(crate) consumer_events: Vec<u64>,
    /// Producer DMA events + retained resources from async fills.
    pub(crate) producer_events: Vec<u64>,
    pub(crate) pending_retire: Vec<PendingFillRetire>,
    /// Monotonic LRU access sequence (updated on every `use_on` / `use_ahead` hit).
    pub(crate) last_used_seq: u64,
    /// True if filled ahead of demand and not yet consumed.
    pub(crate) prefetched_unused: bool,
}

/// Stable-VA weight region backed by 2 MiB VMM physical slabs managed by [`GpuMemoryManager`].
pub struct WeightRegion {
    pub(crate) id: u64,
    pub(crate) manager: Arc<GpuMemoryManager>,
    pub(crate) backend: Arc<dyn VmmBackend>,
    pub(crate) source: Arc<dyn Source>,
    pub(crate) label: Option<String>,
    pub(crate) content_sha: Option<ChunkSha256>,
    pub(crate) base_va: u64,
    pub(crate) len: usize,
    pub(crate) rounded_bytes: usize,
    pub(crate) granularity: usize,
    pub(crate) evict_capture_needed: AtomicBool,
    pub(crate) high_priority: AtomicBool,
    pub(crate) inner: Mutex<RegionInner>,
    pub(crate) fill_done: Condvar,
}

/// Alias matching the common terminology across `strassen`.
pub type Region = WeightRegion;

impl WeightRegion {
    pub(crate) fn new(
        manager: Arc<GpuMemoryManager>,
        bytes: usize,
        source: Arc<dyn Source>,
        label: Option<&str>,
        content_sha: Option<ChunkSha256>,
    ) -> Result<Arc<Self>> {
        if bytes == 0 {
            return Err(Error::Invalid("weight region size must be non-zero"));
        }
        let backend = manager.backend();
        let gran = backend.granularity();
        let rounded_bytes = align_up(bytes, gran)?;
        let base_va = backend.reserve_va(rounded_bytes)?;
        let id = next_id();
        let region = Arc::new(Self {
            id,
            manager: Arc::clone(&manager),
            backend,
            source,
            label: label.map(str::to_owned),
            content_sha,
            base_va,
            len: bytes,
            rounded_bytes,
            granularity: gran,
            evict_capture_needed: AtomicBool::new(false),
            high_priority: AtomicBool::new(false),
            inner: Mutex::new(RegionInner {
                state: RegionState::Unmapped,
                pin_count: 0,
                filling: false,
                slabs: Vec::new(),
                consumer_events: Vec::new(),
                producer_events: Vec::new(),
                pending_retire: Vec::new(),
                last_used_seq: 0,
                prefetched_unused: false,
            }),
            fill_done: Condvar::new(),
        });
        manager.register_weight_region(&region);
        Ok(region)
    }

    #[inline]
    pub fn id(&self) -> u64 {
        self.id
    }

    #[inline]
    pub fn device(&self) -> i32 {
        self.backend.device_ordinal()
    }

    #[inline]
    pub fn ptr(&self) -> u64 {
        self.base_va
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn rounded_bytes(&self) -> usize {
        self.rounded_bytes
    }

    #[inline]
    pub fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    /// Current 3-state machine residency (`Unmapped | Mapped | Pinned`).
    pub fn state(&self) -> RegionState {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).state
    }

    /// Returns `true` when physical 2 MiB slabs are mapped (`Mapped` or `Pinned`).
    pub fn holds_contents(&self) -> bool {
        let st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        !st.filling && matches!(st.state, RegionState::Mapped | RegionState::Pinned)
    }

    /// Physical VRAM bytes currently mapped for this region (`0` if `Unmapped`).
    pub fn resident_bytes(&self) -> usize {
        let st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(st.state, RegionState::Mapped | RegionState::Pinned) {
            self.rounded_bytes
        } else {
            0
        }
    }

    /// Mark whether live GPU contents must be persisted via `Source::capture_before_evict`
    /// before Rung 3 unmaps physical pages (e.g. copy-on-write GPU-baked LoRA overlays).
    pub fn set_evict_capture_needed(&self, needed: bool) {
        self.evict_capture_needed.store(needed, Ordering::Release);
    }

    #[inline]
    pub fn evict_capture_needed(&self) -> bool {
        self.evict_capture_needed.load(Ordering::Acquire)
    }

    /// Mark this region as high priority (kept resident ahead of streamed blocks during Rung 3).
    #[inline]
    pub fn set_high(&self, high: bool) {
        self.high_priority.store(high, Ordering::Release);
    }

    #[inline]
    pub fn is_high(&self) -> bool {
        self.high_priority.load(Ordering::Acquire)
    }

    /// Demand-use this region on `consumer_stream`:
    /// - If already `Mapped` or `Pinned`, bumps LRU, orders `consumer_stream` behind any pending
    ///   async producer event, transitions to `Pinned`, triggers lookahead prefetch, and returns
    ///   `Ok(Pin)` (safe during capture when already resident!).
    /// - If `Unmapped`, fails closed with `Error::CaptureMap` if capture is active; otherwise
    ///   maps 2 MiB physical slabs (with SHA-256 dedup and 4-rung `reclaim()`), invokes
    ///   `self.source.fill(fill, Some(consumer_stream))` off-lock, and returns `Ok(Pin)`.
    ///
    /// # Safety
    /// `consumer_stream` must be a live CUDA stream on this device's primary context (or `0`).
    pub unsafe fn use_on(self: &Arc<Self>, consumer_stream: u64) -> Result<Pin> {
        // Fast path: check if already mapped/pinned or wait on in-flight fill.
        loop {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if inner.filling {
                // If another thread (e.g. background prefetch) is filling, wait cleanly.
                inner = self
                    .fill_done
                    .wait(inner)
                    .unwrap_or_else(|e| e.into_inner());
                continue;
            }
            if matches!(inner.state, RegionState::Mapped | RegionState::Pinned) {
                // Order consumer_stream behind any still-pending async fill events.
                for &ev in &inner.producer_events {
                    let _ = self.backend.stream_wait_event(consumer_stream, ev);
                }
                inner.pin_count += 1;
                inner.state = RegionState::Pinned;
                inner.prefetched_unused = false;
                inner.last_used_seq = self.manager.next_lru_seq();
                self.manager.record_weight_hit();
                drop(inner);
                let _ = self.manager.notify_region_used(self);
                return Ok(Pin {
                    region: Some(Arc::clone(self)),
                });
            }

            // Unmapped: must NOT map during CUDA graph capture!
            if self.manager.is_capturing() {
                return Err(Error::CaptureMap {
                    requested_bytes: self.rounded_bytes,
                });
            }

            // Claim exclusive fill ownership.
            inner.filling = true;
            break;
        }

        // Stop competing background lookahead before demand read.
        if self.source.reads() {
            self.manager.yield_ahead_to(self);
        }

        match self.map_and_fill(Some(consumer_stream), false, 0) {
            Ok(Some(pin)) => {
                let _ = self.manager.notify_region_used(self);
                Ok(pin)
            }
            Ok(None) => {
                self.abort_fill_state();
                Err(Error::Invalid("demand source.fill returned Ok(None)"))
            }
            Err(err) => {
                self.abort_fill_state();
                Err(err)
            }
        }
    }

    /// Opportunistically prefetch/pin this region ahead of demand on `consumer_stream` outside
    /// CUDA graph capture. Returns `Ok(Some(Pin))` if already resident or admitted & filled,
    /// or `Ok(None)` if capture is active or headroom declined.
    ///
    /// # Safety
    /// `consumer_stream` must be a live CUDA stream on this device's primary context (or `0`).
    pub unsafe fn use_ahead(self: &Arc<Self>, consumer_stream: u64) -> Result<Option<Pin>> {
        if self.manager.is_capturing() {
            return Ok(None);
        }
        {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if inner.filling {
                return Ok(None);
            }
            if matches!(inner.state, RegionState::Mapped | RegionState::Pinned) {
                for &ev in &inner.producer_events {
                    let _ = self.backend.stream_wait_event(consumer_stream, ev);
                }
                inner.pin_count += 1;
                inner.state = RegionState::Pinned;
                inner.prefetched_unused = false;
                inner.last_used_seq = self.manager.next_lru_seq();
                self.manager.record_weight_hit();
                return Ok(Some(Pin {
                    region: Some(Arc::clone(self)),
                }));
            }
            inner.filling = true;
        }
        match self.map_and_fill(Some(consumer_stream), true, 0) {
            Ok(Some(pin)) => Ok(Some(pin)),
            Ok(None) => {
                self.abort_fill_state();
                Ok(None)
            }
            Err(Error::Busy | Error::CaptureMap { .. } | Error::CaptureActive) => {
                self.abort_fill_state();
                Ok(None)
            }
            Err(err) if err.is_oom() => {
                self.abort_fill_state();
                Ok(None)
            }
            Err(err) => {
                self.abort_fill_state();
                Err(err)
            }
        }
    }

    /// Background non-evicting pre-upload: maps and fills ONLY if free VRAM exceeds
    /// `self.rounded_bytes + margin_bytes` and capture is inactive.
    pub fn preupload_if_free(self: &Arc<Self>, margin_bytes: usize) -> Result<bool> {
        if self.manager.is_capturing() {
            return Ok(false);
        }
        {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if matches!(inner.state, RegionState::Mapped | RegionState::Pinned) {
                return Ok(true);
            }
            if inner.filling {
                return Ok(false);
            }
            if self.manager.free_bytes() < self.rounded_bytes.saturating_add(margin_bytes) {
                return Ok(false);
            }
            inner.filling = true;
        }
        match self.map_and_fill(None, true, margin_bytes) {
            Ok(_) => Ok(true),
            Err(Error::Busy | Error::CaptureMap { .. } | Error::CaptureActive) => {
                self.abort_fill_state();
                Ok(false)
            }
            Err(err) if err.is_oom() => {
                self.abort_fill_state();
                Ok(false)
            }
            Err(err) => {
                self.abort_fill_state();
                Err(err)
            }
        }
    }

    /// Fill ahead from the background worker thread (`consumer == None`).
    pub(crate) fn fill_from_ahead_worker(self: &Arc<Self>, free_only: bool) -> Result<bool> {
        if self.manager.is_capturing() {
            return Ok(false);
        }
        {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if inner.filling || matches!(inner.state, RegionState::Mapped | RegionState::Pinned) {
                return Ok(false);
            }
            inner.filling = true;
        }
        match self.map_and_fill(None, free_only, 0) {
            Ok(_) => {
                let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                inner.prefetched_unused = true;
                Ok(true)
            }
            Err(_) => {
                self.abort_fill_state();
                Ok(false)
            }
        }
    }

    /// Pin this region ONLY if it is already mapped (`Mapped` or `Pinned`), without triggering
    /// any fill or VRAM allocation. Returns `Ok(None)` if `Unmapped` or currently filling.
    pub fn try_pin(self: &Arc<Self>) -> Result<Option<Pin>> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if !inner.filling && matches!(inner.state, RegionState::Mapped | RegionState::Pinned) {
            inner.pin_count += 1;
            inner.state = RegionState::Pinned;
            inner.last_used_seq = self.manager.next_lru_seq();
            Ok(Some(Pin {
                region: Some(Arc::clone(self)),
            }))
        } else {
            Ok(None)
        }
    }

    /// Evict this single region's physical 2 MiB slabs if it is currently unpinned `Mapped`.
    /// Returns physical bytes released (`0` if already `Unmapped` or currently `Pinned`).
    pub fn evict_idle(&self, sync_fences: bool) -> Result<usize> {
        self.manager.reclaim_single_region(self.id, sync_fences)
    }

    /// Map 2 MiB physical slabs (using `ChunkSlabPool` SHA-256 dedup when `content_sha` is set)
    /// and invoke `source.fill(...)` if any slab still needs population.
    fn map_and_fill(
        self: &Arc<Self>,
        consumer_stream: Option<u64>,
        free_only: bool,
        margin_bytes: usize,
    ) -> Result<Option<Pin>> {
        let gran = self.granularity;
        let num_slabs = self.rounded_bytes / gran;
        let mut slabs: Vec<PhysicalSlab> = Vec::with_capacity(num_slabs);
        let mut claimed_shared: Vec<Arc<PhysicalVmmSlab<u64>>> = Vec::new();
        let mut all_ready_from_dedup = self.content_sha.is_some();
        let mut newly_allocated_bytes = 0usize;

        for idx in 0..num_slabs {
            let va = self.base_va + (idx * gran) as u64;
            if let Some(base_sha) = self.content_sha {
                let slab_sha = derive_slab_sha(base_sha, idx, num_slabs);
                let backend_for_release = Arc::clone(&self.backend);
                let manager_for_release = Arc::clone(&self.manager);
                let acq = self.manager.chunk_slab_pool().get_or_try_create(
                    slab_sha,
                    gran,
                    || {
                        if free_only {
                            let need = gran.saturating_add(margin_bytes);
                            if self.manager.free_bytes() < need {
                                return Err(Error::OutOfMemory {
                                    requested_bytes: gran,
                                });
                            }
                            self.manager.allocate_physical_slab_no_reclaim(gran)
                        } else {
                            self.manager.allocate_physical_slab_with_reclaim(gran)
                        }
                    },
                    move |handle, bytes| {
                        let _ = backend_for_release.release_physical(handle);
                        manager_for_release.account_weight_sub(bytes);
                    },
                );
                let acq = match acq {
                    Ok(a) => a,
                    Err(err) => {
                        self.rollback_partial_map(&slabs, &claimed_shared);
                        return Err(err);
                    }
                };
                if !acq.deduplicated {
                    newly_allocated_bytes += gran;
                    self.manager.account_weight_add(gran);
                }
                match acq.slab.try_begin_fill() {
                    SlabFillClaim::AlreadyReady => {}
                    SlabFillClaim::Claimed => {
                        all_ready_from_dedup = false;
                        claimed_shared.push(Arc::clone(&acq.slab));
                    }
                    SlabFillClaim::Busy => {
                        // Wait for concurrent writer on aliased SHA slab.
                        acq.slab.wait_while_filling();
                        if !acq.slab.is_ready() {
                            self.rollback_partial_map(&slabs, &claimed_shared);
                            return Err(Error::Busy);
                        }
                    }
                }
                if let Err(err) = self.backend.map(va, gran, acq.slab.handle()) {
                    self.rollback_partial_map(&slabs, &claimed_shared);
                    return Err(err);
                }
                slabs.push(PhysicalSlab::Shared(acq.slab));
            } else {
                let handle = if free_only {
                    if self.manager.free_bytes() < gran.saturating_add(margin_bytes) {
                        self.rollback_partial_map(&slabs, &claimed_shared);
                        return Err(Error::OutOfMemory {
                            requested_bytes: gran,
                        });
                    }
                    match self.manager.allocate_physical_slab_no_reclaim(gran) {
                        Ok(h) => h,
                        Err(err) => {
                            self.rollback_partial_map(&slabs, &claimed_shared);
                            return Err(err);
                        }
                    }
                } else {
                    match self.manager.allocate_physical_slab_with_reclaim(gran) {
                        Ok(h) => h,
                        Err(err) => {
                            self.rollback_partial_map(&slabs, &claimed_shared);
                            return Err(err);
                        }
                    }
                };
                if let Err(err) = self.backend.map(va, gran, handle) {
                    let _ = self.backend.release_physical(handle);
                    self.rollback_partial_map(&slabs, &claimed_shared);
                    return Err(err);
                }
                newly_allocated_bytes += gran;
                self.manager.account_weight_add(gran);
                slabs.push(PhysicalSlab::Owned {
                    handle,
                    bytes: gran,
                });
            }
        }
        let _ = newly_allocated_bytes;

        // If EVERY 2 MiB slab hit ChunkSlabPool as already Ready -> ZERO PCIe H2D copy!
        if all_ready_from_dedup {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.slabs = slabs;
            inner.filling = false;
            inner.last_used_seq = self.manager.next_lru_seq();
            if consumer_stream.is_some() {
                inner.pin_count += 1;
                inner.state = RegionState::Pinned;
                inner.prefetched_unused = false;
                self.fill_done.notify_all();
                return Ok(Some(Pin {
                    region: Some(Arc::clone(self)),
                }));
            } else {
                inner.state = RegionState::Mapped;
                self.fill_done.notify_all();
                return Ok(None);
            }
        }

        // Install slabs before running Source::fill off-lock.
        {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.slabs = slabs;
        }

        let fill = Fill {
            region: Arc::clone(self),
            claimed_shared,
            committed: false,
        };
        let res = self.source.fill(fill, consumer_stream);
        if res.is_ok() {
            self.manager.record_weight_fill(self.len as u64);
        }
        res
    }

    fn rollback_partial_map(
        &self,
        mapped: &[PhysicalSlab],
        claimed_shared: &[Arc<PhysicalVmmSlab<u64>>],
    ) {
        for s in claimed_shared {
            s.abort_fill();
        }
        for (idx, slab) in mapped.iter().enumerate() {
            let va = self.base_va + (idx * self.granularity) as u64;
            let _ = self.backend.unmap(va, slab.bytes());
            if let PhysicalSlab::Owned { handle, bytes } = slab {
                let _ = self.backend.release_physical(*handle);
                self.manager.account_weight_sub(*bytes);
            }
        }
    }

    pub(crate) fn abort_fill_state(&self) {
        let old_slabs: Vec<PhysicalSlab> = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.filling = false;
            if inner.state == RegionState::Unmapped {
                std::mem::take(&mut inner.slabs)
            } else {
                self.fill_done.notify_all();
                return;
            }
        };
        for (idx, slab) in old_slabs.into_iter().enumerate() {
            let va = self.base_va + (idx * self.granularity) as u64;
            let _ = self.backend.unmap(va, slab.bytes());
            if let PhysicalSlab::Owned { handle, bytes } = slab {
                let _ = self.backend.release_physical(handle);
                self.manager.account_weight_sub(bytes);
            }
        }
        self.fill_done.notify_all();
    }

    /// Poll and retire any completed async producer fill resources (non-blocking, Rung 1 safe).
    pub(crate) fn poll_pending_retire(&self) {
        let completed_resources: Vec<PendingFillRetire> = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let mut keep_prod = Vec::new();
            for ev in inner.producer_events.drain(..) {
                match self.backend.query_event(ev) {
                    Ok(true) | Err(_) => {
                        let _ = self.backend.destroy_event(ev);
                    }
                    Ok(false) => keep_prod.push(ev),
                }
            }
            inner.producer_events = keep_prod;

            let mut keep_retire = Vec::new();
            let mut ready = Vec::new();
            for mut item in inner.pending_retire.drain(..) {
                let mut still = Vec::new();
                for ev in item.events.drain(..) {
                    match self.backend.query_event(ev) {
                        Ok(true) | Err(_) => {
                            let _ = self.backend.destroy_event(ev);
                        }
                        Ok(false) => still.push(ev),
                    }
                }
                if still.is_empty() {
                    ready.push(item);
                } else {
                    item.events = still;
                    keep_retire.push(item);
                }
            }
            inner.pending_retire = keep_retire;
            ready
        };
        // Retire host resources strictly off-lock!
        for mut item in completed_resources {
            for res in &mut item.resources {
                let _ = res.retire();
            }
        }
    }

    /// Collect all pending consumer + producer event handles for off-lock Rung 2 sync.
    pub(crate) fn collect_pending_events(&self) -> Vec<u64> {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        out.extend_from_slice(&inner.consumer_events);
        out.extend_from_slice(&inner.producer_events);
        for item in &inner.pending_retire {
            out.extend_from_slice(&item.events);
        }
        out
    }

    /// Clear events that were synced off-lock and retire ready async fill resources.
    pub(crate) fn clear_synced_events(&self, synced: &[u64]) {
        let ready = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let mut keep_cons = Vec::new();
            for ev in inner.consumer_events.drain(..) {
                if synced.contains(&ev) || matches!(self.backend.query_event(ev), Ok(true)) {
                    let _ = self.backend.destroy_event(ev);
                } else {
                    keep_cons.push(ev);
                }
            }
            inner.consumer_events = keep_cons;

            let mut keep_prod = Vec::new();
            for ev in inner.producer_events.drain(..) {
                if synced.contains(&ev) || matches!(self.backend.query_event(ev), Ok(true)) {
                    let _ = self.backend.destroy_event(ev);
                } else {
                    keep_prod.push(ev);
                }
            }
            inner.producer_events = keep_prod;

            let mut keep_retire = Vec::new();
            let mut ready = Vec::new();
            for mut item in inner.pending_retire.drain(..) {
                let mut still = Vec::new();
                for ev in item.events.drain(..) {
                    if synced.contains(&ev) || matches!(self.backend.query_event(ev), Ok(true)) {
                        let _ = self.backend.destroy_event(ev);
                    } else {
                        still.push(ev);
                    }
                }
                if still.is_empty() {
                    ready.push(item);
                } else {
                    item.events = still;
                    keep_retire.push(item);
                }
            }
            inner.pending_retire = keep_retire;
            ready
        };
        for mut item in ready {
            for res in &mut item.resources {
                let _ = res.retire();
            }
        }
    }

    /// Acquire a temporary pin for off-lock `Source::capture_before_evict` ONLY if currently
    /// unpinned `Mapped`.
    pub(crate) fn try_pin_for_evict_capture(self: &Arc<Self>) -> Option<Pin> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.state == RegionState::Mapped && inner.pin_count == 0 && !inner.filling {
            inner.pin_count = 1;
            inner.state = RegionState::Pinned;
            Some(Pin {
                region: Some(Arc::clone(self)),
            })
        } else {
            None
        }
    }

    /// Unmap physical 2 MiB slabs if currently unpinned `Mapped` with zero pending events.
    /// Returns physical VRAM bytes freed.
    pub(crate) fn unmap_if_unpinned_and_clear(&self) -> usize {
        let slabs: Vec<PhysicalSlab> = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if inner.state != RegionState::Mapped
                || inner.pin_count > 0
                || inner.filling
                || !inner.consumer_events.is_empty()
                || !inner.producer_events.is_empty()
            {
                return 0;
            }
            inner.state = RegionState::Unmapped;
            inner.prefetched_unused = false;
            std::mem::take(&mut inner.slabs)
        };
        let mut freed = 0usize;
        for (idx, slab) in slabs.into_iter().enumerate() {
            let va = self.base_va + (idx * self.granularity) as u64;
            let bytes = slab.bytes();
            let _ = self.backend.unmap(va, bytes);
            match slab {
                PhysicalSlab::Owned { handle, bytes } => {
                    let _ = self.backend.release_physical(handle);
                    self.manager.account_weight_sub(bytes);
                    freed = freed.saturating_add(bytes);
                }
                PhysicalSlab::Shared(arc) => {
                    // Only credit freed physical bytes if this was the last alias!
                    if Arc::strong_count(&arc) == 1 {
                        freed = freed.saturating_add(bytes);
                    }
                    drop(arc);
                }
            }
        }
        freed
    }
}

impl Drop for WeightRegion {
    fn drop(&mut self) {
        let inner = self.inner.get_mut().unwrap_or_else(|e| e.into_inner());
        // Synchronize and destroy any remaining events before unmapping.
        for ev in inner
            .consumer_events
            .drain(..)
            .chain(inner.producer_events.drain(..))
        {
            let _ = self.backend.sync_event(ev);
            let _ = self.backend.destroy_event(ev);
        }
        for mut item in inner.pending_retire.drain(..) {
            for ev in item.events.drain(..) {
                let _ = self.backend.sync_event(ev);
                let _ = self.backend.destroy_event(ev);
            }
            for res in &mut item.resources {
                let _ = res.retire();
            }
        }
        for (idx, slab) in inner.slabs.drain(..).enumerate() {
            let va = self.base_va + (idx * self.granularity) as u64;
            let _ = self.backend.unmap(va, slab.bytes());
            if let PhysicalSlab::Owned { handle, bytes } = slab {
                let _ = self.backend.release_physical(handle);
                self.manager.account_weight_sub(bytes);
            }
        }
        inner.state = RegionState::Unmapped;
        let _ = self.backend.free_va(self.base_va, self.rounded_bytes);
    }
}

/// Active residency pin guaranteeing a [`WeightRegion`]'s physical 2 MiB slabs stay mapped and
/// untouched until dropped or released via [`Pin::into_fenced_region`].
#[must_use = "dropping Pin immediately makes the WeightRegion eligible for eviction"]
pub struct Pin {
    region: Option<Arc<WeightRegion>>,
}

impl Pin {
    #[inline]
    pub fn ptr(&self) -> u64 {
        self.region().base_va
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.region().len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn device(&self) -> i32 {
        self.region().device()
    }

    #[inline]
    pub fn region(&self) -> &Arc<WeightRegion> {
        self.region
            .as_ref()
            .expect("Pin always holds a region until drop")
    }

    /// Synchronously copy this pinned region's bytes from GPU VRAM to `dst` on `stream`.
    pub fn copy_to_host_on_stream(&self, dst: &mut [u8], stream: u64) -> Result<()> {
        let r = self.region();
        if dst.len() > r.len {
            return Err(Error::Invalid(
                "copy_to_host_on_stream exceeds region length",
            ));
        }
        r.backend.copy_dtoh_sync(dst, r.base_va, stream)
    }

    /// Release this pin while recording GPU completion events on `streams` so Rung 1/Rung 2
    /// never unmap the region before kernels on `streams` finish (zero `cuCtxSynchronize` stall).
    ///
    /// # Safety
    /// Every GPU kernel referencing this pin must have been submitted to one of `streams`.
    pub unsafe fn into_fenced_region(mut self, streams: &[u64]) -> Arc<WeightRegion> {
        let region = self.region.take().expect("pin region");
        let mut events = Vec::with_capacity(streams.len());
        for &s in streams {
            if let Ok(ev) = region.backend.record_event(s) {
                events.push(ev);
            }
        }
        let mut inner = region.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.consumer_events.extend(events);
        inner.pin_count = inner.pin_count.saturating_sub(1);
        if inner.pin_count == 0 && inner.state == RegionState::Pinned {
            inner.state = RegionState::Mapped;
        }
        drop(inner);
        region
    }
}

impl Drop for Pin {
    fn drop(&mut self) {
        if let Some(region) = self.region.take() {
            let mut inner = region.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.pin_count = inner.pin_count.saturating_sub(1);
            if inner.pin_count == 0 && inner.state == RegionState::Pinned {
                inner.state = RegionState::Mapped;
            }
        }
    }
}

/// Exclusive fill handle handed to [`Source::fill`].
pub struct Fill {
    region: Arc<WeightRegion>,
    claimed_shared: Vec<Arc<PhysicalVmmSlab<u64>>>,
    committed: bool,
}

impl Fill {
    #[inline]
    pub fn ptr(&self) -> u64 {
        self.region.base_va
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.region.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.region.len == 0
    }

    #[inline]
    pub fn device(&self) -> i32 {
        self.region.device()
    }

    /// Commit a synchronous fill whose H2D copies have already completed on the GPU.
    ///
    /// # Safety
    /// Every byte of `[0..self.len())` must be initialized and visible on the GPU.
    pub unsafe fn commit_completed(mut self) -> Result<Pin> {
        for s in &self.claimed_shared {
            s.mark_ready();
        }
        self.committed = true;
        let mut inner = self.region.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.filling = false;
        inner.pin_count += 1;
        inner.state = RegionState::Pinned;
        inner.last_used_seq = self.region.manager.next_lru_seq();
        self.region.fill_done.notify_all();
        drop(inner);
        Ok(Pin {
            region: Some(Arc::clone(&self.region)),
        })
    }

    /// Transfer custody to an event-ordered asynchronous [`FillSession`].
    ///
    /// # Safety
    /// All future writes use only the streams declared in `owners` before `publish`/`abort`.
    pub unsafe fn into_async(mut self, owners: FillOwners) -> FillSession {
        self.committed = true;
        let region = Arc::clone(&self.region);
        let claimed_shared = std::mem::take(&mut self.claimed_shared);
        FillSession {
            region,
            claimed_shared,
            owners: Some(owners),
            finished: false,
        }
    }
}

impl Drop for Fill {
    fn drop(&mut self) {
        if !self.committed {
            for s in &self.claimed_shared {
                s.abort_fill();
            }
            self.region.abort_fill_state();
        }
    }
}

/// Asynchronous event-ordered DMA fill session.
pub struct FillSession {
    region: Arc<WeightRegion>,
    claimed_shared: Vec<Arc<PhysicalVmmSlab<u64>>>,
    owners: Option<FillOwners>,
    finished: bool,
}

impl FillSession {
    /// Expose the mapped destination VA for async H2D enqueue.
    pub fn begin(&mut self) -> Result<FillDestination> {
        if self.finished {
            return Err(Error::Invalid("FillSession already finished"));
        }
        Ok(FillDestination {
            device: self.region.device(),
            ptr: self.region.base_va,
            bytes: self.region.len,
        })
    }

    /// Publish this async fill to `consumer_stream` via hardware `cuStreamWaitEvent` (zero host stall).
    ///
    /// # Safety
    /// All bytes have been enqueued on the streams in `FillOwners` with no further host writes.
    pub unsafe fn publish_to(&mut self, consumer_stream: u64) -> Result<Pin> {
        self.finished = true;
        let owners = self
            .owners
            .take()
            .ok_or(Error::Invalid("FillSession owners missing"))?;
        let mut prod_events = Vec::with_capacity(owners.streams.len());
        let mut retire_events = Vec::with_capacity(owners.streams.len());
        for &s in &owners.streams {
            if let Ok(ev) = self.region.backend.record_event(s) {
                let _ = self.region.backend.stream_wait_event(consumer_stream, ev);
                prod_events.push(ev);
            }
            if let Ok(ev) = self.region.backend.record_event(s) {
                retire_events.push(ev);
            }
        }
        for s in &self.claimed_shared {
            s.mark_ready();
        }
        {
            let mut inner = self.region.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.producer_events.extend(prod_events);
            inner.pending_retire.push(PendingFillRetire {
                events: retire_events,
                resources: owners.resources,
            });
            inner.filling = false;
            inner.pin_count += 1;
            inner.state = RegionState::Pinned;
            inner.last_used_seq = self.region.manager.next_lru_seq();
            self.region.fill_done.notify_all();
        }
        Ok(Pin {
            region: Some(Arc::clone(&self.region)),
        })
    }

    /// Publish this async fill for the background lookahead worker (`pin_count == 0`, `Mapped`).
    ///
    /// # Safety
    /// All bytes have been enqueued on the streams in `FillOwners`.
    pub unsafe fn publish(&mut self) -> Result<FillTicket> {
        self.finished = true;
        let owners = self
            .owners
            .take()
            .ok_or(Error::Invalid("FillSession owners missing"))?;
        let mut prod_events = Vec::with_capacity(owners.streams.len());
        let mut retire_events = Vec::with_capacity(owners.streams.len());
        for &s in &owners.streams {
            if let Ok(ev) = self.region.backend.record_event(s) {
                prod_events.push(ev);
            }
            if let Ok(ev) = self.region.backend.record_event(s) {
                retire_events.push(ev);
            }
        }
        for s in &self.claimed_shared {
            s.mark_ready();
        }
        {
            let mut inner = self.region.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.producer_events.extend(prod_events);
            inner.pending_retire.push(PendingFillRetire {
                events: retire_events,
                resources: owners.resources,
            });
            inner.filling = false;
            inner.state = RegionState::Mapped;
            inner.last_used_seq = self.region.manager.next_lru_seq();
            self.region.fill_done.notify_all();
        }
        Ok(FillTicket { published: true })
    }

    /// Abort a failed async fill, syncing any partial writes before unmapping and retiring owners.
    ///
    /// # Safety
    /// No further writes will be enqueued on the streams in `FillOwners`.
    pub unsafe fn abort(&mut self, _err: Error) -> Result<FillTicket> {
        self.finished = true;
        if let Some(mut owners) = self.owners.take() {
            for &s in &owners.streams {
                if let Ok(ev) = self.region.backend.record_event(s) {
                    let _ = self.region.backend.sync_event(ev);
                    let _ = self.region.backend.destroy_event(ev);
                }
            }
            for res in &mut owners.resources {
                let _ = res.retire();
            }
        }
        for s in &self.claimed_shared {
            s.abort_fill();
        }
        self.region.abort_fill_state();
        Ok(FillTicket { published: false })
    }
}

impl Drop for FillSession {
    fn drop(&mut self) {
        if !self.finished {
            let _ =
                unsafe { self.abort(Error::Invalid("FillSession dropped without publish/abort")) };
        }
    }
}

// ---------------------------------------------------------------------------
// Belady LoopPlan & Background Lookahead Worker
// ---------------------------------------------------------------------------

struct LoopPhase {
    name: String,
    regions: Vec<Arc<WeightRegion>>,
    id_positions: BTreeMap<u64, usize>,
}

/// Ordered cyclic execution plan driving Belady furthest-next-use eviction in Rung 3 and
/// background lookahead prefetching (`varena-ahead`).
pub struct LoopPlan {
    id: u64,
    manager: Arc<GpuMemoryManager>,
    phases: Vec<LoopPhase>,
}

impl LoopPlan {
    /// Construct a new [`LoopPlan`] for `ordinal` from `(phase_name, ordered_regions)` pairs.
    pub fn new(
        ordinal: i32,
        definitions: Vec<(String, Vec<Arc<WeightRegion>>)>,
    ) -> Result<Arc<Self>> {
        let manager = GpuMemoryManager::open(ordinal)?;
        Self::new_on_manager(manager, definitions)
    }

    /// Construct a [`LoopPlan`] directly on an existing [`GpuMemoryManager`] (used by tests too).
    pub fn new_on_manager(
        manager: Arc<GpuMemoryManager>,
        definitions: Vec<(String, Vec<Arc<WeightRegion>>)>,
    ) -> Result<Arc<Self>> {
        if definitions.is_empty() {
            return Err(Error::Invalid("LoopPlan must have at least one phase"));
        }
        let mut names = BTreeSet::new();
        let mut phases = Vec::with_capacity(definitions.len());
        for (name, regions) in definitions {
            if name.is_empty() || !names.insert(name.clone()) {
                return Err(Error::Invalid(
                    "LoopPlan phase names must be nonempty and unique",
                ));
            }
            let mut deduped = Vec::new();
            let mut id_positions = BTreeMap::new();
            for r in regions {
                if r.device() != manager.device_ordinal() {
                    return Err(Error::Invalid(
                        "LoopPlan region belongs to a different device",
                    ));
                }
                if let std::collections::btree_map::Entry::Vacant(e) = id_positions.entry(r.id()) {
                    e.insert(deduped.len());
                    deduped.push(r);
                }
            }
            phases.push(LoopPhase {
                name,
                regions: deduped,
                id_positions,
            });
        }
        Ok(Arc::new(Self {
            id: next_id(),
            manager,
            phases,
        }))
    }

    #[inline]
    pub fn id(&self) -> u64 {
        self.id
    }

    #[inline]
    pub fn device(&self) -> i32 {
        self.manager.device_ordinal()
    }

    /// Activate phase `name` on this plan's [`GpuMemoryManager`].
    pub fn activate(self: &Arc<Self>, name: &str) -> Result<()> {
        let phase_idx = self
            .phases
            .iter()
            .position(|p| p.name == name)
            .ok_or(Error::Invalid("unknown phase in LoopPlan"))?;
        self.manager.activate_loop_plan(self, phase_idx)
    }

    /// Deactivate this plan if it is currently active.
    pub fn deactivate(&self) -> Result<()> {
        self.manager.deactivate_loop_plan(self.id);
        Ok(())
    }

    /// Whether this plan is currently active on its device.
    pub fn is_active(&self) -> bool {
        self.manager.is_loop_plan_active(self.id)
    }

    /// Cyclic Belady distance from `cursor` within `phase_idx` to the next use of `region_id`:
    /// - Returns `Some(distance)` (`0 < distance <= phase_len`) if `region_id` is in the active phase.
    /// - Returns `None` if `region_id` is outside the active phase (evict outside-plan regions first!).
    pub(crate) fn cyclic_distance(
        &self,
        phase_idx: usize,
        cursor: usize,
        region_id: u64,
    ) -> Option<usize> {
        let phase = self.phases.get(phase_idx)?;
        let &pos = phase.id_positions.get(&region_id)?;
        let len = phase.regions.len();
        if len == 0 {
            return None;
        }
        let dist = if pos > cursor {
            pos - cursor
        } else {
            len - cursor + pos
        };
        Some(dist)
    }

    /// Return the next unmapped region up to 4 positions ahead of `region_id` in `phase_idx`.
    pub(crate) fn next_upcoming_after(
        &self,
        phase_idx: usize,
        region_id: u64,
    ) -> Option<(usize, Arc<WeightRegion>)> {
        let phase = self.phases.get(phase_idx)?;
        let &pos = phase.id_positions.get(&region_id)?;
        let len = phase.regions.len();
        if len <= 1 {
            return None;
        }
        let horizon = 4.min(len - 1);
        for step in 1..=horizon {
            let idx = (pos + step) % len;
            let cand = &phase.regions[idx];
            if !cand.holds_contents() && cand.source.ahead() {
                return Some((pos, Arc::clone(cand)));
            }
        }
        Some((pos, Arc::clone(&phase.regions[(pos + 1) % len])))
    }

    pub(crate) fn position_of(&self, phase_idx: usize, region_id: u64) -> Option<usize> {
        self.phases
            .get(phase_idx)
            .and_then(|p| p.id_positions.get(&region_id).copied())
    }
}

impl Drop for LoopPlan {
    fn drop(&mut self) {
        self.manager.deactivate_loop_plan(self.id);
    }
}

pub(crate) struct ActiveLoopPlan {
    pub(crate) id: u64,
    pub(crate) plan: Weak<LoopPlan>,
    pub(crate) phase_idx: usize,
    pub(crate) cursor: usize,
}

#[derive(Default)]
struct AheadSlot {
    wanted: Option<(Arc<WeightRegion>, bool)>,
    running: Option<Arc<WeightRegion>>,
    worker: Option<ThreadId>,
}

/// One background lookahead prefetch worker per GPU.
#[derive(Default)]
pub(crate) struct AheadWorker {
    slot: Mutex<AheadSlot>,
    wake: Condvar,
    settled: Condvar,
}

impl AheadWorker {
    pub(crate) fn schedule(&self, device_ordinal: i32, region: Arc<WeightRegion>, free_only: bool) {
        if !region.source.ahead() {
            return;
        }
        let mut slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        if slot
            .running
            .as_ref()
            .is_some_and(|r| Arc::ptr_eq(r, &region))
        {
            return;
        }
        if slot.worker.is_none() {
            let worker_slot = Arc::clone(&region.manager);
            if let Ok(handle) = std::thread::Builder::new()
                .name(format!("varena-ahead-{device_ordinal}"))
                .spawn(move || ahead_loop(worker_slot))
            {
                slot.worker = Some(handle.thread().id());
            } else {
                return;
            }
        }
        let replaced = slot.wanted.replace((region, free_only));
        self.wake.notify_all();
        drop(slot);
        drop(replaced);
    }

    pub(crate) fn yield_to(&self, region: &Arc<WeightRegion>) {
        let mut slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        let wanted = slot.wanted.take();
        let running = slot
            .running
            .as_ref()
            .filter(|r| !Arc::ptr_eq(r, region))
            .cloned();
        drop(slot);
        if let Some(r) = running {
            r.source.stop();
        }
        drop(wanted);
    }

    pub(crate) fn stop_all(&self) {
        let mut slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        let wanted = slot.wanted.take();
        let running = slot.running.clone();
        drop(slot);
        if let Some(r) = running {
            r.source.stop();
        }
        drop(wanted);
    }

    pub(crate) fn stop_and_wait_for_ids(&self, ids: &BTreeSet<u64>) {
        let mut slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        let wanted = if slot
            .wanted
            .as_ref()
            .is_some_and(|(r, _)| ids.contains(&r.id))
        {
            slot.wanted.take()
        } else {
            None
        };
        let on_worker = slot.worker == Some(std::thread::current().id());
        let running = slot
            .running
            .as_ref()
            .filter(|r| !on_worker && ids.contains(&r.id))
            .cloned();
        drop(slot);
        drop(wanted);
        if let Some(r) = running {
            r.source.stop();
            let mut slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
            while slot
                .running
                .as_ref()
                .is_some_and(|cur| Arc::ptr_eq(cur, &r))
            {
                slot = self.settled.wait(slot).unwrap_or_else(|e| e.into_inner());
            }
        }
    }
}

fn ahead_loop(manager: Arc<GpuMemoryManager>) {
    loop {
        let (region, free_only) = {
            let mut slot = manager
                .ahead_worker()
                .slot
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(w) = slot.wanted.take() {
                    slot.running = Some(Arc::clone(&w.0));
                    break w;
                }
                slot = manager
                    .ahead_worker()
                    .wake
                    .wait(slot)
                    .unwrap_or_else(|e| e.into_inner());
            }
        };
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = region.fill_from_ahead_worker(free_only);
        }));
        {
            let mut slot = manager
                .ahead_worker()
                .slot
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            slot.running = None;
            manager.ahead_worker().settled.notify_all();
        }
    }
}
