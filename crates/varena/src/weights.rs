//! 2 MiB VMM [`WeightRegion`], 3-state machine (`Unmapped | Mapped | Pinned`), [`Source`],
//! [`Pin`], [`Fill`], async [`FillSession`], and Belady [`LoopPlan`] with background lookahead.
#![allow(unsafe_code)]

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread::ThreadId;

use crate::backend::{VmmBackend, align_up, next_id};
use crate::chunk_slab::{ChunkSha256, PhysicalVmmSlab, SlabFillClaim};
use crate::error::{Error, Result};
use crate::manager::{GpuMemoryManager, ReclaimProtect};
use crate::persistent::TrackedEvent;

/// Eviction-protection classification for a [`WeightRegion`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum RegionClass {
    /// Standard evictable/reclaimable weight region.
    #[default]
    Standard = 0,
    /// Region whose physical pages are registered with NCCL (`ncclCommRegister` or captured
    /// collective): NEVER unmapped by `reclaim()`, `trim_fast()`, `reclaim_regions()`, Pause,
    /// or Tier-2 suspend until returned to [`Self::Standard`] / deregistered (`var-047`).
    NcclRegistered = 1,
}

/// 3-state residency machine for every [`WeightRegion`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionState {
    /// Stable VA reserved (`cuMemAddressReserve`), 0 B physical VRAM mapped.
    Unmapped,
    /// Physical 2 MiB VMM slabs mapped and populated, `pin_count == 0` (evictable in Rung 2).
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

fn drain_completed_events(
    events: &mut Vec<Arc<TrackedEvent>>,
    done: &[Arc<TrackedEvent>],
) -> Vec<Arc<TrackedEvent>> {
    let mut removed = Vec::new();
    events.retain(|ev| {
        if !ev.is_failed() && (ev.is_completed() || done.iter().any(|d| Arc::ptr_eq(d, ev))) {
            removed.push(Arc::clone(ev));
            false
        } else {
            true
        }
    });
    removed
}

struct SlabFenceInner {
    events: Vec<Arc<TrackedEvent>>,
    resources: Vec<Box<dyn FillResource>>,
    faulted: Option<Error>,
    waiters_in_flight: usize,
}

/// Shared, reference-counted asynchronous DMA completion fence owned by a deduplicated
/// [`PhysicalVmmSlab`] and shared by every [`WeightRegion`] aliasing that slab (`var-045`).
pub(crate) struct SlabAsyncFence {
    inner: Mutex<SlabFenceInner>,
}

struct SlabFenceWaitGuard<'a> {
    fence: &'a SlabAsyncFence,
    events: Vec<Arc<TrackedEvent>>,
    active: bool,
}

impl<'a> SlabFenceWaitGuard<'a> {
    fn reconcile(
        mut self,
        synced: &[Arc<TrackedEvent>],
        failed_err: Option<Error>,
    ) -> Result<bool> {
        let dec_waiter = self.active;
        self.active = false;
        let res = self
            .fence
            .finish_events_internal(synced, dec_waiter, failed_err);
        self.events.clear();
        res
    }
}

impl Drop for SlabFenceWaitGuard<'_> {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let err = Error::Poisoned(
            "off-lock slab async fence wait aborted before reconciliation".into(),
        );
        for ev in &self.events {
            let _ = ev.record_failure(err.clone());
        }
        {
            let mut inner = self.fence.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.waiters_in_flight = inner.waiters_in_flight.saturating_sub(1);
            if inner.faulted.is_none() {
                inner.faulted = Some(err);
            }
        }
        self.events.clear();
        self.active = false;
    }
}

impl SlabAsyncFence {
    fn new(events: Vec<Arc<TrackedEvent>>, resources: Vec<Box<dyn FillResource>>) -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(SlabFenceInner {
                events,
                resources,
                faulted: None,
                waiters_in_flight: 0,
            }),
        })
    }

    fn snapshot_events(&self) -> Result<Vec<Arc<TrackedEvent>>> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref err) = inner.faulted {
            return Err(err.clone());
        }
        for ev in &inner.events {
            if let Some(err) = ev.sticky_error() {
                inner.faulted = Some(err.clone());
                return Err(err);
            }
        }
        Ok(inner.events.clone())
    }

    fn begin_sync_wait(&self) -> Result<SlabFenceWaitGuard<'_>> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref err) = inner.faulted {
            return Err(err.clone());
        }
        for ev in &inner.events {
            if let Some(err) = ev.sticky_error() {
                inner.faulted = Some(err.clone());
                return Err(err);
            }
        }
        if inner.events.is_empty() {
            return Ok(SlabFenceWaitGuard {
                fence: self,
                events: Vec::new(),
                active: false,
            });
        }
        inner.waiters_in_flight = inner.waiters_in_flight.saturating_add(1);
        Ok(SlabFenceWaitGuard {
            fence: self,
            events: inner.events.clone(),
            active: true,
        })
    }

    fn record_fault(&self, err: Error) -> Error {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.faulted.is_none() {
            inner.faulted = Some(err.clone());
        }
        err
    }

    fn finish_events_internal(
        &self,
        done: &[Arc<TrackedEvent>],
        dec_waiter: bool,
        failed_err: Option<Error>,
    ) -> Result<bool> {
        let (is_empty, to_retire, removed) = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if dec_waiter {
                inner.waiters_in_flight = inner.waiters_in_flight.saturating_sub(1);
            }
            if let Some(err) = failed_err {
                if inner.faulted.is_none() {
                    inner.faulted = Some(err.clone());
                }
                return Err(err);
            }
            if let Some(ref err) = inner.faulted {
                return Err(err.clone());
            }
            for ev in &inner.events {
                if let Some(err) = ev.sticky_error() {
                    inner.faulted = Some(err.clone());
                    return Err(err);
                }
            }
            if inner.waiters_in_flight > 0 {
                return Ok(false);
            }
            let removed = drain_completed_events(&mut inner.events, done);
            let is_empty = inner.events.is_empty();
            let to_retire = (is_empty && !inner.resources.is_empty())
                .then(|| std::mem::take(&mut inner.resources));
            (is_empty, to_retire, removed)
        };
        drop(removed);
        if let Some(mut resources) = to_retire {
            for res in &mut resources {
                let _ = res.retire();
            }
        }
        Ok(is_empty)
    }

    /// Order `consumer_stream` behind every still-pending producer event on the GPU.
    fn order_stream_behind(&self, consumer_stream: u64) -> Result<()> {
        for ev in self.snapshot_events()? {
            if let Err(err) = ev.stream_wait(consumer_stream) {
                return Err(self.record_fault(err));
            }
        }
        Ok(())
    }

    /// Non-blocking poll (Rung 1 safe): returns `Ok(true)` once every producer event is verified
    /// complete AND zero off-lock waiters remain in flight (retiring host resources strictly
    /// off-lock), `Ok(false)` if still in-flight, or `Err(err)` on any CUDA query error
    /// (quarantining resources!).
    fn poll_complete(&self) -> Result<bool> {
        let events = self.snapshot_events()?;
        let mut completed = Vec::new();
        for ev in &events {
            match ev.query() {
                Ok(true) => completed.push(Arc::clone(ev)),
                Ok(false) => {}
                Err(err) => return Err(self.record_fault(err)),
            }
        }
        self.finish_events_internal(&completed, false, None)
    }

    /// Blocking off-lock synchronization (Rung 2 / Rung 3 / Rung 4): marks `waiters_in_flight`
    /// under lock before releasing it so concurrent polls cannot retire host resources or
    /// discard a pending quarantine while `sync_event` is blocked. Retires host resources only
    /// when `waiters_in_flight == 0 && faulted.is_none()` and every event completed.
    fn sync_off_lock(&self) -> Result<bool> {
        let guard = self.begin_sync_wait()?;
        let mut synced = Vec::with_capacity(guard.events.len());
        for ev in &guard.events {
            if let Err(err) = ev.sync() {
                return guard.reconcile(&synced, Some(err));
            }
            synced.push(Arc::clone(ev));
        }
        guard.reconcile(&synced, None)
    }

    /// Check whether all producer events have already completed without issuing driver calls.
    fn is_complete_fast(&self) -> Result<bool> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref err) = inner.faulted {
            return Err(err.clone());
        }
        for ev in &inner.events {
            if let Some(err) = ev.sticky_error() {
                inner.faulted = Some(err.clone());
                return Err(err);
            }
        }
        Ok(inner.waiters_in_flight == 0 && inner.events.is_empty())
    }
}

impl Drop for SlabAsyncFence {
    fn drop(&mut self) {
        let inner = self.inner.get_mut().unwrap_or_else(|e| e.into_inner());
        if inner.faulted.is_some() || inner.events.iter().any(|e| e.is_failed()) {
            // Quarantine: do NOT retire host buffers prematurely while DMA status is unknown!
            // Leak the boxed resources rather than freeing memory under a potentially live DMA.
            let leaked = std::mem::take(&mut inner.resources);
            std::mem::forget(leaked);
            inner.events.clear();
            return;
        }
        let mut all_synced = true;
        for ev in inner.events.drain(..) {
            if ev.sync().is_err() {
                all_synced = false;
            }
        }
        if all_synced {
            for res in &mut inner.resources {
                let _ = res.retire();
            }
        } else {
            let leaked = std::mem::take(&mut inner.resources);
            std::mem::forget(leaked);
        }
    }
}

pub(crate) struct RegionInner {
    pub(crate) state: RegionState,
    pub(crate) pin_count: usize,
    pub(crate) filling: bool,
    /// True while `unmap_if_unpinned_and_clear` is unmapping slabs off-lock so no concurrent
    /// `use_on` / `use_ahead` can map onto the still-mapped VA before `unmap` completes.
    pub(crate) evicting: bool,
    pub(crate) quarantined: bool,
    pub(crate) slabs: Vec<PhysicalSlab>,
    /// Last-consumer GPU event handles recorded by `Pin::into_fenced_region`.
    pub(crate) consumer_events: Vec<Arc<TrackedEvent>>,
    /// Number of off-lock `sync_pending_fences_off_lock` waiters currently in flight.
    /// Prevents concurrent `poll_consumer_events` / `unmap_if_unpinned_and_clear` from draining
    /// or unmapping slabs before every in-flight waiter reconciles.
    pub(crate) consumer_waiters_in_flight: usize,
    /// Consumer streams that were capturing at `try_into_fenced_region` time (event deferred).
    pub(crate) deferred_consumer_streams: Vec<u64>,
    /// Shared producer DMA fences (owned jointly with any deduplicated `PhysicalVmmSlab`s).
    pub(crate) producer_fences: Vec<Arc<SlabAsyncFence>>,
    /// Host staging resources quarantined when recording a producer event itself failed.
    pub(crate) quarantined_resources: Vec<Box<dyn FillResource>>,
    /// Monotonic LRU access sequence (updated on every `use_on` / `use_ahead` hit).
    pub(crate) last_used_seq: u64,
    /// True if filled ahead of demand and not yet consumed.
    pub(crate) prefetched_unused: bool,
}

struct RegionSyncWaitGuard<'a> {
    region: &'a WeightRegion,
    consumer_events: Vec<Arc<TrackedEvent>>,
    producer_fences: Vec<Arc<SlabAsyncFence>>,
    active: bool,
}

impl<'a> RegionSyncWaitGuard<'a> {
    fn begin(region: &'a WeightRegion) -> Self {
        let mut inner = region.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.quarantined
            || (inner.consumer_events.is_empty() && inner.producer_fences.is_empty())
        {
            return Self {
                region,
                consumer_events: Vec::new(),
                producer_fences: Vec::new(),
                active: false,
            };
        }
        inner.consumer_waiters_in_flight = inner.consumer_waiters_in_flight.saturating_add(1);
        Self {
            region,
            consumer_events: inner.consumer_events.clone(),
            producer_fences: inner.producer_fences.clone(),
            active: true,
        }
    }

    fn reconcile(
        mut self,
        synced_cons: &[Arc<TrackedEvent>],
        had_error: bool,
    ) -> Option<Error> {
        let was_active = self.active;
        self.active = false;
        let (removed, sticky_err) = {
            let mut inner = self.region.inner.lock().unwrap_or_else(|e| e.into_inner());
            if was_active {
                inner.consumer_waiters_in_flight =
                    inner.consumer_waiters_in_flight.saturating_sub(1);
            }
            let mut sticky_err: Option<Error> = None;
            for ev in &inner.consumer_events {
                if let Some(err) = ev.sticky_error() {
                    inner.quarantined = true;
                    if sticky_err.is_none() {
                        sticky_err = Some(err);
                    }
                    break;
                }
            }
            if sticky_err.is_none() {
                for f in &inner.producer_fences {
                    if let Err(err) = f.is_complete_fast() {
                        inner.quarantined = true;
                        sticky_err = Some(err);
                        break;
                    }
                }
            }
            if had_error {
                inner.quarantined = true;
            }
            let removed = if !inner.quarantined && inner.consumer_waiters_in_flight == 0 {
                let removed = drain_completed_events(&mut inner.consumer_events, synced_cons);
                inner
                    .producer_fences
                    .retain(|f| !matches!(f.is_complete_fast(), Ok(true)));
                removed
            } else {
                Vec::new()
            };
            (removed, sticky_err)
        };
        drop(removed);
        self.consumer_events.clear();
        self.producer_fences.clear();
        if let Some(ref err) = sticky_err {
            self.region.mark_region_quarantined(err);
        }
        sticky_err
    }
}

impl Drop for RegionSyncWaitGuard<'_> {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let err = Error::Poisoned(
            "off-lock weight region fence wait aborted before reconciliation".into(),
        );
        for ev in &self.consumer_events {
            let _ = ev.record_failure(err.clone());
        }
        self.region.manager.mark_poisoned(&err);
        {
            let mut inner = self.region.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.consumer_waiters_in_flight = inner.consumer_waiters_in_flight.saturating_sub(1);
            inner.quarantined = true;
            inner.filling = false;
            self.region.fill_done.notify_all();
        }
        self.consumer_events.clear();
        self.producer_fences.clear();
        self.active = false;
    }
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
    pub(crate) region_class: AtomicU8,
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
            region_class: AtomicU8::new(RegionClass::Standard as u8),
            inner: Mutex::new(RegionInner {
                state: RegionState::Unmapped,
                pin_count: 0,
                filling: false,
                evicting: false,
                quarantined: false,
                slabs: Vec::new(),
                consumer_events: Vec::new(),
                consumer_waiters_in_flight: 0,
                deferred_consumer_streams: Vec::new(),
                producer_fences: Vec::new(),
                quarantined_resources: Vec::new(),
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
        !st.filling && !st.evicting && matches!(st.state, RegionState::Mapped | RegionState::Pinned)
    }

    /// Physical VRAM bytes currently mapped for this region (`0` if `Unmapped`).
    pub fn resident_bytes(&self) -> usize {
        let st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if !st.evicting && matches!(st.state, RegionState::Mapped | RegionState::Pinned) {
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

    /// Current eviction-protection [`RegionClass`] of this region.
    #[inline]
    pub fn region_class(&self) -> RegionClass {
        match self.region_class.load(Ordering::Acquire) {
            1 => RegionClass::NcclRegistered,
            _ => RegionClass::Standard,
        }
    }

    /// Set the eviction-protection [`RegionClass`] of this region (`var-047`).
    #[inline]
    pub fn set_region_class(&self, class: RegionClass) {
        self.region_class.store(class as u8, Ordering::Release);
    }

    /// Returns `true` if this region is protected from eviction/unmapping because it is marked
    /// [`RegionClass::NcclRegistered`] or overlaps an active NCCL-pinned VA range (`var-047`).
    #[inline]
    pub fn is_nccl_registered(&self) -> bool {
        self.region_class() == RegionClass::NcclRegistered
            || self
                .manager
                .is_va_range_nccl_pinned(self.base_va, self.rounded_bytes)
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
        self.manager.check_not_poisoned()?;
        // Fast path: check if already mapped/pinned or wait on in-flight fill.
        loop {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if inner.quarantined {
                return Err(Error::Poisoned(
                    "weight region quarantined after CUDA fence error".into(),
                ));
            }
            if inner.filling || inner.evicting {
                // If another thread is filling or unmapping slabs off-lock, wait cleanly.
                inner = self
                    .fill_done
                    .wait(inner)
                    .unwrap_or_else(|e| e.into_inner());
                continue;
            }
            if matches!(inner.state, RegionState::Mapped | RegionState::Pinned) {
                let fences = inner.producer_fences.clone();
                drop(inner);
                // Order consumer_stream behind any still-pending async producer fences off-lock.
                for fence in &fences {
                    if let Err(err) = fence.order_stream_behind(consumer_stream) {
                        self.mark_region_quarantined(&err);
                        return Err(err);
                    }
                }
                let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                if inner.quarantined {
                    return Err(Error::Poisoned(
                        "weight region quarantined after CUDA fence error".into(),
                    ));
                }
                if inner.filling
                    || inner.evicting
                    || !matches!(inner.state, RegionState::Mapped | RegionState::Pinned)
                {
                    continue;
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

            // Unmapped: must NOT map while THIS consumer stream is capturing!
            // Sibling streams on the same GPU remain free to map without CaptureMap (`var-048`).
            if self.manager.is_stream_capturing(consumer_stream) {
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
        self.manager.check_not_poisoned()?;
        if self.manager.is_stream_capturing(consumer_stream) {
            return Ok(None);
        }
        let fast_fences: Option<Vec<Arc<SlabAsyncFence>>> = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if inner.quarantined {
                return Err(Error::Poisoned(
                    "weight region quarantined after CUDA fence error".into(),
                ));
            }
            if inner.filling || inner.evicting {
                return Ok(None);
            }
            if matches!(inner.state, RegionState::Mapped | RegionState::Pinned) {
                inner.pin_count += 1;
                inner.state = RegionState::Pinned;
                inner.prefetched_unused = false;
                inner.last_used_seq = self.manager.next_lru_seq();
                self.manager.record_weight_hit();
                Some(inner.producer_fences.clone())
            } else {
                inner.filling = true;
                None
            }
        };
        if let Some(fences) = fast_fences {
            let pin = Pin {
                region: Some(Arc::clone(self)),
            };
            for fence in &fences {
                if let Err(err) = fence.order_stream_behind(consumer_stream) {
                    self.mark_region_quarantined(&err);
                    drop(pin);
                    return Err(err);
                }
            }
            return Ok(Some(pin));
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
        if self.manager.is_any_stream_capturing_or_pending() {
            return Ok(false);
        }
        {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if inner.filling || inner.evicting {
                return Ok(false);
            }
            if matches!(inner.state, RegionState::Mapped | RegionState::Pinned) {
                return Ok(true);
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
        if self.manager.is_any_stream_capturing_or_pending() {
            return Ok(false);
        }
        {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if inner.filling
                || inner.evicting
                || matches!(inner.state, RegionState::Mapped | RegionState::Pinned)
            {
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

    /// Pin this region ONLY if it is already mapped (`Mapped` or `Pinned`) with all async
    /// producer transfers completed, without triggering any fill or VRAM allocation.
    /// Returns `Ok(None)` if `Unmapped`, currently filling, or still waiting on async DMA.
    pub fn try_pin(self: &Arc<Self>) -> Result<Option<Pin>> {
        let fences = {
            let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if inner.quarantined {
                return Err(Error::Poisoned(
                    "weight region quarantined after CUDA fence error".into(),
                ));
            }
            if inner.filling
                || inner.evicting
                || !matches!(inner.state, RegionState::Mapped | RegionState::Pinned)
            {
                return Ok(None);
            }
            inner.producer_fences.clone()
        };
        for fence in &fences {
            match fence.poll_complete() {
                Ok(true) => {}
                Ok(false) => return Ok(None),
                Err(err) => {
                    self.mark_region_quarantined(&err);
                    return Err(err);
                }
            }
        }
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.quarantined {
            return Err(Error::Poisoned(
                "weight region quarantined after CUDA fence error".into(),
            ));
        }
        if !inner.filling
            && !inner.evicting
            && matches!(inner.state, RegionState::Mapped | RegionState::Pinned)
        {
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
    ///
    /// Guarantees (`var-045` & `var-046`):
    /// - Every fresh physical slab reserves and commits its accounting token 1-to-1 inside `create`
    ///   so concurrent dedup losers undo their OWN charge with zero underflow.
    /// - Non-deduplicated multi-slab regions reserve the ENTIRE `self.rounded_bytes` atomically
    ///   before allocating any physical page.
    /// - Deduplicated slabs with an in-flight [`SlabAsyncFence`] ALWAYS propagate that fence onto
    ///   this region and order `consumer_stream` behind the producer event before returning a `Pin`.
    /// - Mixed hit/miss multi-slab fills NEVER overwrite an already-shared `AlreadyReady` slab
    ///   (replacing any pre-existing shared slab with a private owned slab before invoking `source.fill`).
    fn map_and_fill(
        self: &Arc<Self>,
        consumer_stream: Option<u64>,
        free_only: bool,
        margin_bytes: usize,
    ) -> Result<Option<Pin>> {
        // Close the TOCTOU window between `is_stream_capturing(stream)` and `create_physical` +
        // `map` (`var-048`): while `_vmm_guard` is held, `enter_capture(stream)` waits until all
        // physical slabs for this region finish mapping before starting capture.
        let _vmm_guard = match consumer_stream {
            Some(stream) => Some(
                self.manager
                    .begin_stream_vmm_op(stream, self.rounded_bytes)?,
            ),
            None => None,
        };
        let gran = self.granularity;
        let num_slabs = self.rounded_bytes / gran;
        let mut slabs: Vec<PhysicalSlab> = Vec::with_capacity(num_slabs);
        let mut claimed_shared: Vec<Arc<PhysicalVmmSlab<u64>>> = Vec::new();
        let mut claimed_indices: Vec<bool> = vec![false; num_slabs];
        let mut inherited_fences: Vec<(usize, Arc<SlabAsyncFence>)> = Vec::new();
        let mut all_ready_from_dedup = self.content_sha.is_some();

        if let Some(base_sha) = self.content_sha {
            for idx in 0..num_slabs {
                let va = self.base_va + (idx * gran) as u64;
                let slab_sha = derive_slab_sha(base_sha, idx, num_slabs);
                let backend_for_release = Arc::clone(&self.backend);
                let manager_for_release = Arc::clone(&self.manager);
                let acq = self.manager.chunk_slab_pool().get_or_try_create(
                    slab_sha,
                    gran,
                    || {
                        let mut reservation = if free_only {
                            let need = gran.saturating_add(margin_bytes);
                            if self.manager.free_bytes() < need {
                                return Err(Error::OutOfMemory {
                                    requested_bytes: gran,
                                });
                            }
                            self.manager
                                .try_reserve_vram_no_reclaim_on_stream(gran, consumer_stream)?
                        } else {
                            self.manager.reserve_vram_with_reclaim_on_stream(
                                gran,
                                ReclaimProtect::NONE,
                                consumer_stream,
                            )?
                        };
                        let handle = if free_only {
                            reservation.allocate_physical_slab_no_reclaim(gran)?
                        } else {
                            reservation.allocate_physical_slab(gran, ReclaimProtect::NONE)?
                        };
                        // Commit accounting 1-to-1 with `handle` creation so both the winner's
                        // final drop AND any concurrent dedup loser's immediate `fallback_release`
                        // pair cleanly with zero underflow (`var-046`).
                        reservation.commit_to_weight(gran);
                        Ok(handle)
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
                match acq.slab.try_begin_fill() {
                    SlabFillClaim::AlreadyReady => {
                        if let Err(err) =
                            self.inspect_shared_slab_fence(idx, &acq.slab, &mut inherited_fences)
                        {
                            self.rollback_partial_map(&slabs, &claimed_shared);
                            return Err(err);
                        }
                    }
                    SlabFillClaim::Claimed => {
                        all_ready_from_dedup = false;
                        claimed_indices[idx] = true;
                        claimed_shared.push(Arc::clone(&acq.slab));
                    }
                    SlabFillClaim::Busy => {
                        // Wait for concurrent writer on aliased SHA slab.
                        acq.slab.wait_while_filling();
                        if !acq.slab.is_ready() {
                            self.rollback_partial_map(&slabs, &claimed_shared);
                            return Err(Error::Busy);
                        }
                        if let Err(err) =
                            self.inspect_shared_slab_fence(idx, &acq.slab, &mut inherited_fences)
                        {
                            self.rollback_partial_map(&slabs, &claimed_shared);
                            return Err(err);
                        }
                    }
                }
                if let Err(err) = self.backend.map(va, gran, acq.slab.handle()) {
                    self.rollback_partial_map(&slabs, &claimed_shared);
                    return Err(err);
                }
                slabs.push(PhysicalSlab::Shared(acq.slab));
            }
        } else {
            // Non-deduplicated region: reserve the ENTIRE physical span upfront (`var-046`).
            let mut reservation = if free_only {
                if self.manager.free_bytes() < self.rounded_bytes.saturating_add(margin_bytes) {
                    return Err(Error::OutOfMemory {
                        requested_bytes: self.rounded_bytes,
                    });
                }
                self.manager
                    .try_reserve_vram_no_reclaim_on_stream(self.rounded_bytes, consumer_stream)?
            } else {
                self.manager.reserve_vram_with_reclaim_on_stream(
                    self.rounded_bytes,
                    ReclaimProtect::NONE,
                    consumer_stream,
                )?
            };
            for idx in 0..num_slabs {
                let va = self.base_va + (idx * gran) as u64;
                let handle = if free_only {
                    match reservation.allocate_physical_slab_no_reclaim(gran) {
                        Ok(h) => h,
                        Err(err) => {
                            self.rollback_partial_map(&slabs, &claimed_shared);
                            return Err(err);
                        }
                    }
                } else {
                    match reservation.allocate_physical_slab(gran, ReclaimProtect::NONE) {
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
                reservation.commit_to_weight(gran);
                slabs.push(PhysicalSlab::Owned {
                    handle,
                    bytes: gran,
                });
            }
        }

        // If EVERY 2 MiB slab hit ChunkSlabPool as already Ready -> ZERO PCIe H2D copy!
        // Still MUST order `consumer_stream` behind every inherited async producer fence (`var-045`).
        if all_ready_from_dedup {
            let fences: Vec<Arc<SlabAsyncFence>> =
                inherited_fences.into_iter().map(|(_, f)| f).collect();
            if let Some(c_stream) = consumer_stream {
                for fence in &fences {
                    if let Err(err) = fence.order_stream_behind(c_stream) {
                        self.manager.mark_poisoned(&err);
                        self.rollback_partial_map(&slabs, &claimed_shared);
                        return Err(err);
                    }
                }
            }
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.slabs = slabs;
            inner.producer_fences.extend(fences);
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

        // Mixed hit/miss multi-slab region: `source.fill(...)` writes the entire contiguous
        // `[base_va .. base_va + len)`, so NEVER overwrite an already-shared `AlreadyReady` slab
        // that another live region may be reading (`var-045`)! Replace any non-claimed shared
        // slabs with private owned slabs before handing `Fill` to `source.fill`.
        for idx in 0..slabs.len() {
            let is_already_shared =
                matches!(slabs[idx], PhysicalSlab::Shared(_)) && !claimed_indices[idx];
            if !is_already_shared {
                continue;
            }
            let va = self.base_va + (idx * gran) as u64;
            let mut reservation = if free_only {
                if self.manager.free_bytes() < gran.saturating_add(margin_bytes) {
                    self.rollback_partial_map(&slabs, &claimed_shared);
                    return Err(Error::OutOfMemory {
                        requested_bytes: gran,
                    });
                }
                match self
                    .manager
                    .try_reserve_vram_no_reclaim_on_stream(gran, consumer_stream)
                {
                    Ok(r) => r,
                    Err(err) => {
                        self.rollback_partial_map(&slabs, &claimed_shared);
                        return Err(err);
                    }
                }
            } else {
                match self.manager.reserve_vram_with_reclaim_on_stream(
                    gran,
                    ReclaimProtect::NONE,
                    consumer_stream,
                ) {
                    Ok(r) => r,
                    Err(err) => {
                        self.rollback_partial_map(&slabs, &claimed_shared);
                        return Err(err);
                    }
                }
            };
            let handle = if free_only {
                match reservation.allocate_physical_slab_no_reclaim(gran) {
                    Ok(h) => h,
                    Err(err) => {
                        self.rollback_partial_map(&slabs, &claimed_shared);
                        return Err(err);
                    }
                }
            } else {
                match reservation.allocate_physical_slab(gran, ReclaimProtect::NONE) {
                    Ok(h) => h,
                    Err(err) => {
                        self.rollback_partial_map(&slabs, &claimed_shared);
                        return Err(err);
                    }
                }
            };
            if let Err(err) = self.backend.unmap(va, gran) {
                let _ = self.backend.release_physical(handle);
                self.manager.mark_poisoned(&err);
                self.rollback_partial_map(&slabs, &claimed_shared);
                return Err(err);
            }
            if let Err(err) = self.backend.map(va, gran, handle) {
                let _ = self.backend.release_physical(handle);
                // Re-map failure leaves VA unmapped; remove the replaced slot cleanly on rollback.
                slabs.remove(idx);
                self.rollback_partial_map(&slabs, &claimed_shared);
                return Err(err);
            }
            reservation.commit_to_weight(gran);
            slabs[idx] = PhysicalSlab::Owned {
                handle,
                bytes: gran,
            };
        }

        // Install slabs before running Source::fill off-lock, and release `_vmm_guard` once
        // physical slab mapping is complete (any driver VMM `cuMemCreate`/`cuMemMap` is done).
        {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.slabs = slabs;
        }
        drop(_vmm_guard);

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

    fn inspect_shared_slab_fence(
        &self,
        idx: usize,
        slab: &Arc<PhysicalVmmSlab<u64>>,
        inherited_fences: &mut Vec<(usize, Arc<SlabAsyncFence>)>,
    ) -> Result<()> {
        let Some(any_fence) = slab.fill_fence() else {
            return Ok(());
        };
        let Ok(fence) = Arc::downcast::<SlabAsyncFence>(Arc::clone(&any_fence)) else {
            return Ok(());
        };
        match fence.poll_complete() {
            Ok(true) => {
                // Producer DMA is verified complete; clear fence from the shared slab so future
                // deduplicating regions take the zero-overhead fast path!
                slab.clear_fill_fence_if_same(&any_fence);
                Ok(())
            }
            Ok(false) => {
                inherited_fences.push((idx, fence));
                Ok(())
            }
            Err(err) => {
                self.manager.mark_poisoned(&err);
                Err(err)
            }
        }
    }

    fn mark_region_quarantined(&self, err: &Error) {
        self.manager.mark_poisoned(err);
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.quarantined = true;
        inner.filling = false;
        self.fill_done.notify_all();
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
            if let Err(err) = self.backend.unmap(va, slab.bytes()) {
                self.manager.mark_poisoned(&err);
                continue;
            }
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
            if inner.quarantined {
                // Quarantined region keeps its slabs mapped so unknown in-flight DMA never faults.
                self.fill_done.notify_all();
                return;
            }
            if inner.state == RegionState::Unmapped {
                std::mem::take(&mut inner.slabs)
            } else {
                self.fill_done.notify_all();
                return;
            }
        };
        for (idx, slab) in old_slabs.into_iter().enumerate() {
            let va = self.base_va + (idx * self.granularity) as u64;
            if let Err(err) = self.backend.unmap(va, slab.bytes()) {
                self.manager.mark_poisoned(&err);
                continue;
            }
            if let PhysicalSlab::Owned { handle, bytes } = slab {
                let _ = self.backend.release_physical(handle);
                self.manager.account_weight_sub(bytes);
            }
        }
        self.fill_done.notify_all();
    }

    /// Poll and retire any completed async producer fill fences (non-blocking, Rung 1 safe).
    ///
    /// On any `query_event` error, quarantines this region (preserving host resources!) and
    /// propagates the original CUDA error (`var-045`).
    pub(crate) fn poll_pending_retire(&self) -> Result<()> {
        let fences: Vec<Arc<SlabAsyncFence>> = {
            let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if inner.quarantined {
                return Ok(());
            }
            inner.producer_fences.clone()
        };
        let mut completed: Vec<Arc<SlabAsyncFence>> = Vec::new();
        for fence in fences {
            match fence.poll_complete() {
                Ok(true) => completed.push(fence),
                Ok(false) => {}
                Err(err) => {
                    self.mark_region_quarantined(&err);
                    return Err(err);
                }
            }
        }
        if !completed.is_empty() {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner
                .producer_fences
                .retain(|f| !completed.iter().any(|c| Arc::ptr_eq(f, c)));
        }
        Ok(())
    }

    fn flush_deferred_consumer_streams(&self) -> Result<()> {
        let ready_streams: Vec<u64> = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if inner.quarantined || inner.deferred_consumer_streams.is_empty() {
                return Ok(());
            }
            let mut still = Vec::new();
            let mut ready = Vec::new();
            for s in inner.deferred_consumer_streams.drain(..) {
                if self.manager.is_stream_capturing_live(s) {
                    still.push(s);
                } else {
                    ready.push(s);
                }
            }
            inner.deferred_consumer_streams = still;
            ready
        };
        if ready_streams.is_empty() {
            return Ok(());
        }
        let mut events = Vec::with_capacity(ready_streams.len());
        let mut re_deferred = Vec::new();
        for s in ready_streams {
            match self.backend.record_event(s) {
                Ok(ev) => events.push(TrackedEvent::new(Arc::clone(&self.backend), ev)),
                Err(Error::Cuda { code, .. }) if Error::is_capture_cu_result(code) => {
                    re_deferred.push(s);
                }
                Err(err) => {
                    self.mark_region_quarantined(&err);
                    return Err(err);
                }
            }
        }
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.consumer_events.extend(events);
        inner.deferred_consumer_streams.extend(re_deferred);
        Ok(())
    }

    /// Non-blocking poll of pending consumer events (Rung 1 safe): clears already-completed
    /// consumer events without calling `cuEventSynchronize` so Rung 2 `ColdWeights` can evict
    /// already-idle regions with zero stall (`var-048`). On any `query_event` error, quarantines
    /// this region and propagates the CUDA error (`var-045`).
    pub(crate) fn poll_consumer_events(&self) -> Result<()> {
        self.flush_deferred_consumer_streams()?;
        let events: Vec<Arc<TrackedEvent>> = {
            let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if inner.quarantined || inner.consumer_events.is_empty() {
                return Ok(());
            }
            inner.consumer_events.clone()
        };
        let mut completed = Vec::new();
        for ev in &events {
            match ev.query() {
                Ok(true) => completed.push(Arc::clone(ev)),
                Ok(false) => {}
                Err(err) => {
                    self.mark_region_quarantined(&err);
                    return Err(err);
                }
            }
        }
        let (removed, sticky_err) = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let mut sticky_err: Option<Error> = None;
            for ev in &inner.consumer_events {
                if let Some(err) = ev.sticky_error() {
                    inner.quarantined = true;
                    sticky_err = Some(err);
                    break;
                }
            }
            let removed = if !inner.quarantined
                && inner.consumer_waiters_in_flight == 0
                && !completed.is_empty()
            {
                drain_completed_events(&mut inner.consumer_events, &completed)
            } else {
                Vec::new()
            };
            (removed, sticky_err)
        };
        drop(removed);
        if let Some(err) = sticky_err {
            self.mark_region_quarantined(&err);
            return Err(err);
        }
        Ok(())
    }

    /// Returns `true` if this region still has pending consumer events or incomplete producer fences.
    pub(crate) fn has_pending_fences(&self) -> bool {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.quarantined
            || inner.consumer_waiters_in_flight > 0
            || !inner.consumer_events.is_empty()
            || !inner.deferred_consumer_streams.is_empty()
        {
            return true;
        }
        inner
            .producer_fences
            .iter()
            .any(|f| !matches!(f.is_complete_fast(), Ok(true)))
    }

    /// Synchronize all pending consumer events and shared producer fences strictly OFF-LOCK
    /// (Rung 2 / Rung 3 / `reclaim_regions`).
    ///
    /// Marks `consumer_waiters_in_flight` under lock before releasing it so concurrent polls
    /// cannot drain events or unmap slabs before every waiter reconciles. Never treats a failed
    /// `sync_event` as completion: quarantines the region, poisons the manager on sticky faults,
    /// and propagates the original error (`var-045`).
    pub(crate) fn sync_pending_fences_off_lock(&self) -> Result<()> {
        self.flush_deferred_consumer_streams()?;
        let wait_guard = RegionSyncWaitGuard::begin(self);
        if !wait_guard.active {
            return Ok(());
        }

        let mut synced_cons = Vec::with_capacity(wait_guard.consumer_events.len());
        let mut first_err: Option<Error> = None;

        for ev in &wait_guard.consumer_events {
            match ev.sync() {
                Ok(()) => synced_cons.push(Arc::clone(ev)),
                Err(err) => {
                    self.mark_region_quarantined(&err);
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                    break;
                }
            }
        }

        if first_err.is_none() {
            for fence in &wait_guard.producer_fences {
                if let Err(err) = fence.sync_off_lock() {
                    self.mark_region_quarantined(&err);
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                    break;
                }
            }
        }

        let reconcile_err = wait_guard.reconcile(&synced_cons, first_err.is_some());
        if first_err.is_none() {
            first_err = reconcile_err;
        }

        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(())
    }

    /// Acquire a temporary pin for off-lock `Source::capture_before_evict` ONLY if currently
    /// unpinned `Mapped` and not quarantined or evicting.
    pub(crate) fn try_pin_for_evict_capture(self: &Arc<Self>) -> Option<Pin> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.state == RegionState::Mapped
            && inner.pin_count == 0
            && !inner.filling
            && !inner.evicting
            && !inner.quarantined
        {
            inner.pin_count = 1;
            inner.state = RegionState::Pinned;
            Some(Pin {
                region: Some(Arc::clone(self)),
            })
        } else {
            None
        }
    }

    /// Unmap physical 2 MiB slabs if currently unpinned `Mapped` with zero pending events,
    /// not quarantined, and not NCCL-registered (`var-047`). Returns physical VRAM bytes freed.
    ///
    /// Transitions through `evicting = true` before releasing `inner` lock and sets
    /// `RegionState::Unmapped` ONLY AFTER off-lock `backend.unmap` completes, preventing any
    /// concurrent `use_on` from mapping onto a still-mapped virtual address.
    pub(crate) fn unmap_if_unpinned_and_clear(&self) -> usize {
        if self.is_nccl_registered() {
            return 0;
        }
        let slabs: Vec<PhysicalSlab> = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let prod_pending = inner
                .producer_fences
                .iter()
                .any(|f| !matches!(f.is_complete_fast(), Ok(true)));
            if inner.state != RegionState::Mapped
                || inner.pin_count > 0
                || inner.filling
                || inner.evicting
                || inner.quarantined
                || inner.consumer_waiters_in_flight > 0
                || !inner.consumer_events.is_empty()
                || !inner.deferred_consumer_streams.is_empty()
                || prod_pending
            {
                return 0;
            }
            inner.producer_fences.clear();
            inner.evicting = true;
            inner.prefetched_unused = false;
            std::mem::take(&mut inner.slabs)
        };
        let mut freed = 0usize;
        let mut unmap_failed = false;
        for (idx, slab) in slabs.into_iter().enumerate() {
            let va = self.base_va + (idx * self.granularity) as u64;
            let bytes = slab.bytes();
            if let Err(err) = self.backend.unmap(va, bytes) {
                self.manager.mark_poisoned(&err);
                // Keep still-mapped slab handle alive so physical backing is never freed while mapped.
                std::mem::forget(slab);
                unmap_failed = true;
                continue;
            }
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
        {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.evicting = false;
            if unmap_failed {
                inner.quarantined = true;
            } else {
                inner.state = RegionState::Unmapped;
            }
            self.fill_done.notify_all();
        }
        freed
    }
}

impl Drop for WeightRegion {
    fn drop(&mut self) {
        let inner = self.inner.get_mut().unwrap_or_else(|e| e.into_inner());
        if inner.quarantined {
            // Quarantined region: leak host staging resources & physical slabs rather than
            // freeing memory under an unknown/faulted GPU transfer.
            let leaked_res = std::mem::take(&mut inner.quarantined_resources);
            std::mem::forget(leaked_res);
            let leaked_slabs = std::mem::take(&mut inner.slabs);
            std::mem::forget(leaked_slabs);
            inner.consumer_events.clear();
            inner.deferred_consumer_streams.clear();
            inner.producer_fences.clear();
            return;
        }
        // Synchronize and destroy any remaining consumer events before unmapping.
        let mut sync_failed = false;
        for ev in inner.consumer_events.drain(..) {
            if ev.sync().is_err() {
                sync_failed = true;
            }
        }
        for fence in inner.producer_fences.drain(..) {
            if fence.sync_off_lock().is_err() {
                sync_failed = true;
            }
        }
        if sync_failed {
            let leaked_slabs = std::mem::take(&mut inner.slabs);
            std::mem::forget(leaked_slabs);
            return;
        }
        for (idx, slab) in inner.slabs.drain(..).enumerate() {
            let va = self.base_va + (idx * self.granularity) as u64;
            if self.backend.unmap(va, slab.bytes()).is_err() {
                std::mem::forget(slab);
                continue;
            }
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
        let fences = {
            let inner = r.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.producer_fences.clone()
        };
        for fence in &fences {
            fence.order_stream_behind(stream)?;
        }
        r.backend.copy_dtoh_sync(dst, r.base_va, stream)
    }

    /// Checked variant of [`Self::into_fenced_region`]: records GPU completion events on `streams`
    /// and propagates any CUDA `record_event` error while quarantining the region (never making an
    /// unfenced region evictable!) and poisoning the manager (`var-045`).
    ///
    /// # Safety
    /// Every GPU kernel referencing this pin must have been submitted to one of `streams`.
    pub unsafe fn try_into_fenced_region(mut self, streams: &[u64]) -> Result<Arc<WeightRegion>> {
        let region = self.region.take().expect("pin region");
        let mut events = Vec::with_capacity(streams.len());
        let mut deferred = Vec::new();
        for &s in streams {
            if region.manager.is_stream_capturing_live(s) {
                deferred.push(s);
                continue;
            }
            match region.backend.record_event(s) {
                Ok(ev) => events.push(TrackedEvent::new(Arc::clone(&region.backend), ev)),
                Err(Error::Cuda { code, .. }) if Error::is_capture_cu_result(code) => {
                    deferred.push(s);
                }
                Err(err) => {
                    region.manager.mark_poisoned(&err);
                    let mut inner = region.inner.lock().unwrap_or_else(|e| e.into_inner());
                    inner.quarantined = true;
                    inner.pin_count = inner.pin_count.saturating_sub(1);
                    if inner.pin_count == 0 && inner.state == RegionState::Pinned {
                        inner.state = RegionState::Mapped;
                    }
                    drop(inner);
                    return Err(err);
                }
            }
        }
        let mut inner = region.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.consumer_events.extend(events);
        inner.deferred_consumer_streams.extend(deferred);
        inner.pin_count = inner.pin_count.saturating_sub(1);
        if inner.pin_count == 0 && inner.state == RegionState::Pinned {
            inner.state = RegionState::Mapped;
        }
        drop(inner);
        Ok(region)
    }

    /// Release this pin while recording GPU completion events on `streams` so Rung 1/Rung 2
    /// never unmap the region before kernels on `streams` finish (zero `cuCtxSynchronize` stall).
    ///
    /// If recording any stream event fails, the region is quarantined (never evicted) and the
    /// manager is marked poisoned.
    ///
    /// # Safety
    /// Every GPU kernel referencing this pin must have been submitted to one of `streams`.
    pub unsafe fn into_fenced_region(self, streams: &[u64]) -> Arc<WeightRegion> {
        let region = Arc::clone(self.region());
        match unsafe { self.try_into_fenced_region(streams) } {
            Ok(r) => r,
            Err(_) => region,
        }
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

    fn publish_inner(&mut self, consumer_stream: Option<u64>) -> Result<Option<Pin>> {
        self.finished = true;
        let owners = self
            .owners
            .take()
            .ok_or(Error::Invalid("FillSession owners missing"))?;
        let mut prod_events = Vec::with_capacity(owners.streams.len());
        let mut fence_err: Option<Error> = None;

        for &s in &owners.streams {
            match self.region.backend.record_event(s) {
                Ok(ev) => {
                    let tracked = TrackedEvent::new(Arc::clone(&self.region.backend), ev);
                    if let Some(c_stream) = consumer_stream
                        && let Err(err) = tracked.stream_wait(c_stream)
                    {
                        fence_err = Some(err);
                        break;
                    }
                    prod_events.push(tracked);
                }
                Err(err) => {
                    fence_err = Some(err);
                    break;
                }
            }
        }

        if let Some(err) = fence_err {
            // NEVER mark shared slabs ready or retire host buffers when producer fence recording
            // or consumer wait fails (`var-045`)! Quarantine region & poison manager on sticky faults.
            drop(prod_events);
            for s in &self.claimed_shared {
                s.abort_fill();
            }
            self.region.manager.mark_poisoned(&err);
            {
                let mut inner = self.region.inner.lock().unwrap_or_else(|e| e.into_inner());
                inner.quarantined = true;
                inner.quarantined_resources.extend(owners.resources);
                inner.filling = false;
                self.region.fill_done.notify_all();
            }
            return Err(err);
        }

        // Attach the shared producer fence to every claimed `PhysicalVmmSlab` strictly BEFORE
        // transitioning them to `Ready` so any peer region deduplicating against these slabs
        // MUST order its consumer stream behind the exact producer events (`var-045`)!
        let shared_fence = SlabAsyncFence::new(prod_events, owners.resources);
        let any_fence: Arc<dyn Any + Send + Sync> = shared_fence.clone();
        for s in &self.claimed_shared {
            s.mark_ready_with_fence(Some(Arc::clone(&any_fence)));
        }

        {
            let mut inner = self.region.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.producer_fences.push(shared_fence);
            inner.filling = false;
            inner.last_used_seq = self.region.manager.next_lru_seq();
            if consumer_stream.is_some() {
                inner.pin_count += 1;
                inner.state = RegionState::Pinned;
                self.region.fill_done.notify_all();
                return Ok(Some(Pin {
                    region: Some(Arc::clone(&self.region)),
                }));
            } else {
                inner.state = RegionState::Mapped;
                self.region.fill_done.notify_all();
                return Ok(None);
            }
        }
    }

    /// Publish this async fill to `consumer_stream` via hardware `cuStreamWaitEvent` (zero host stall).
    ///
    /// # Safety
    /// All bytes have been enqueued on the streams in `FillOwners` with no further host writes.
    pub unsafe fn publish_to(&mut self, consumer_stream: u64) -> Result<Pin> {
        self.publish_inner(Some(consumer_stream))?
            .ok_or(Error::Invalid("publish_to missing Pin"))
    }

    /// Publish this async fill for the background lookahead worker (`pin_count == 0`, `Mapped`).
    ///
    /// # Safety
    /// All bytes have been enqueued on the streams in `FillOwners`.
    pub unsafe fn publish(&mut self) -> Result<FillTicket> {
        let _ = self.publish_inner(None)?;
        Ok(FillTicket { published: true })
    }

    /// Abort a failed async fill, syncing any partial writes before unmapping and retiring owners.
    ///
    /// If recording or syncing any abort fence fails, quarantines the region and retains host
    /// staging resources rather than unmapping/freeing under an unknown DMA transfer (`var-045`).
    ///
    /// # Safety
    /// No further writes will be enqueued on the streams in `FillOwners`.
    pub unsafe fn abort(&mut self, _err: Error) -> Result<FillTicket> {
        self.finished = true;
        let mut fence_err: Option<Error> = None;
        if let Some(mut owners) = self.owners.take() {
            for &s in &owners.streams {
                match self.region.backend.record_event(s) {
                    Ok(ev) => {
                        if let Err(e) = self.region.backend.sync_event(ev)
                            && fence_err.is_none()
                        {
                            fence_err = Some(e);
                        }
                        let _ = self.region.backend.destroy_event(ev);
                    }
                    Err(e) => {
                        if fence_err.is_none() {
                            fence_err = Some(e);
                        }
                    }
                }
            }
            if let Some(ref e) = fence_err {
                for s in &self.claimed_shared {
                    s.abort_fill();
                }
                self.region.manager.mark_poisoned(e);
                let mut inner = self.region.inner.lock().unwrap_or_else(|e| e.into_inner());
                inner.quarantined = true;
                inner.quarantined_resources.extend(owners.resources);
                inner.filling = false;
                self.region.fill_done.notify_all();
                return Err(e.clone());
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
        if !region.source.ahead() || region.manager.is_any_stream_capturing_or_pending() {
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

    /// Stop any queued or active lookahead fill and WAIT until the background worker settles
    /// (`slot.running.is_none()`) so zero VMM maps remain in flight before CUDA graph capture
    /// begins (`var-048`).
    pub(crate) fn stop_and_wait_all(&self) {
        loop {
            let (wanted, running, on_worker) = {
                let mut slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
                let wanted = slot.wanted.take();
                let on_worker = slot.worker == Some(std::thread::current().id());
                let running = slot.running.clone();
                (wanted, running, on_worker)
            };
            drop(wanted);
            let Some(r) = running else {
                return;
            };
            r.source.stop();
            if on_worker {
                return;
            }
            let mut slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
            while slot.running.is_some() {
                slot = self.settled.wait(slot).unwrap_or_else(|e| e.into_inner());
            }
            if slot.wanted.is_none() && slot.running.is_none() {
                return;
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn has_running_or_wanted(&self) -> bool {
        let slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        slot.running.is_some() || slot.wanted.is_some()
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
        if !manager.is_any_stream_capturing_or_pending() {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = region.fill_from_ahead_worker(free_only);
            }));
        }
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
