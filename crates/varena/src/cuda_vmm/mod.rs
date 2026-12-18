//! CUDA virtual-memory residency core (`varena::cuda_vmm`), re-exported at the crate root
//! when `--features cuda` is enabled.

use crate::chunk_slab;

pub(crate) mod cuda;
pub(crate) mod fence;
pub(crate) mod reclaim;
pub use reclaim::set_host_lock_probe;
pub(crate) mod async_fill;
pub use async_fill::{FillDestination, FillFacts, FillOwners, FillResource, FillRetirement, FillSession, FillState, FillTicket};
pub mod source;
pub use source::Source;
pub mod plan;
pub(crate) mod retirement;
pub use retirement::Stats as RetirementStats;
/// Snapshot of deferred native retirement queue counters.
pub fn retirement_stats() -> Result<RetirementStats> {
    retirement::stats()
}
pub mod working;
pub(crate) mod tensor_consumers;
pub(crate) mod consumer_streams;
pub use consumer_streams::StreamUses;
pub use tensor_consumers::Consumers as TensorConsumers;
/// Preserve an unproven private storage Pin in the existing device retirement queue.
/// This performs no driver call, wait, retry, or reclamation credit.
#[doc(hidden)]
pub fn retain_unproven_pin(pin: Pin, failure: Error) {
    if pin.region().pid != std::process::id() {
        std::mem::forget(pin);
        return;
    }
    retirement::quarantine(retirement::Job::Pin { _pin: pin, failure: failure.clone() }, &failure);
}
pub mod cache_owner;
pub use cache_owner::CacheOwner;
pub use working::{Cache, CacheStats};
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(crate) mod cooperative;
#[cfg(all(target_os = "linux", feature = "kernel-fork-guard", not(feature = "strict-pid-guard")))]
pub mod fork_guard;
mod declarative;
pub use declarative::{
    AdaptiveOp, BlockPin, OwnerHandle, PhaseGuard, PhaseKind, PhaseSpec, PhysicalFloor,
    PipelinePlan, RequestGuard, StableScratch, WorkingBuf, WorkingScope,
    check_physical_fit_against, run_adaptive,
};

use fence::{Fences, Waits};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, Weak};
use working::State;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone, thiserror::Error)]
pub enum Error {
    #[error("CUDA capacity exhausted allocating {requested_bytes} bytes")]
    OutOfMemory { requested_bytes: usize },
    /// A capture's allocation outside its pool found no free block, and a capture never maps.
    #[error("a CUDA capture cannot map {requested_bytes} bytes: no free block outside its pool")]
    CaptureMap { requested_bytes: usize },
    #[error("CUDA split capacity exhausted: required {requested_bytes} bytes, available {available_bytes} bytes")]
    Exhausted { requested_bytes: usize, available_bytes: usize },
    #[error("insufficient physical VRAM: minimum atomic requirement {required_bytes} bytes exceeds {available_bytes} bytes available")]
    InsufficientPhysicalVram { required_bytes: usize, available_bytes: usize },
    #[error("CUDA device fault in {operation}: CUresult {code}")]
    DeviceFault { operation: &'static str, code: i32 },
    #[error("CUDA driver failure in {operation}: CUresult {code}")]
    Cuda { operation: &'static str, code: i32 },
    #[error("device poisoned; reservations retained: {0}")]
    Poisoned(String),
    #[error("region is already being filled")]
    Busy,
    #[error("residency changes are forbidden during CUDA graph capture")]
    CaptureActive,
    #[error("execution phases cannot overlap on one device")]
    PhaseOverlap,
    #[error("invalid residency operation: {0}")]
    Invalid(&'static str),
    #[error("CUDA virtual memory unavailable: {0}")]
    Unsupported(String),
    #[error("cache owner callback failed: {0}")]
    Callback(String),
    /// A Source's own failure: its ABI status, its words and, for capacity, the bytes it asked.
    #[error("{detail}")]
    Source { status: i32, detail: String, bytes: u64 },
}

/// Private admission cause: another process cannot repair a local cap or VA refusal.
pub(crate) enum AllocationFailure {
    DriverOutOfMemory(usize),
    /// The pages fit, not beside the driver's room: `reclaim::acquire` keeps it from what is idle
    /// and finished, an idle peer's before our weights, and short of that the demand takes it.
    RoomShort(usize),
    Other(Error),
}

pub(crate) type AllocationResult<T> = std::result::Result<T, AllocationFailure>;

impl AllocationFailure {
    fn physical_bytes(&self) -> Option<usize> {
        match self {
            Self::DriverOutOfMemory(bytes) | Self::RoomShort(bytes) => Some(*bytes),
            Self::Other(_) => None,
        }
    }

    fn is_oom(&self) -> bool {
        matches!(self, Self::DriverOutOfMemory(_) | Self::RoomShort(_)
            | Self::Other(Error::OutOfMemory { .. } | Error::Exhausted { .. }))
    }
}

impl From<Error> for AllocationFailure {
    fn from(error: Error) -> Self { Self::Other(error) }
}

impl From<AllocationFailure> for Error {
    fn from(failure: AllocationFailure) -> Self {
        match failure {
            AllocationFailure::DriverOutOfMemory(requested_bytes) | AllocationFailure::RoomShort(requested_bytes) => {
                Self::OutOfMemory { requested_bytes }
            }
            AllocationFailure::Other(error) => error,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub reserved_bytes: usize,
    pub resident_bytes: usize,
    pub ready_bytes: usize,
    pub pinned_bytes: usize,
    pub regions: usize,
    pub fills: u64,
    /// Bytes every completed fill wrote: host-to-device traffic.
    pub filled_bytes: u64,
    pub hits: u64,
    pub evictions: u64,
    pub reclaimed_bytes: u64,
    /// Prefetched regions evicted before any use: read for nothing.
    pub prefetch_unused_bytes: u64,
    pub reclaimed_by_reason: ReclaimedBytes,
    /// This device's cuCtxSynchronize calls.
    pub context_joins: u64,
    /// This device's cuMemCreate refusals, excluding local room and VA limits.
    pub driver_physical_ooms: u64,
    /// This device's cuEventSynchronize calls.
    pub event_waits: u64,
    /// This process's bytes on the card outside its books (its context, kernel modules, local
    /// memory, libraries' handles), as last measured; 0 where it can't be.
    pub out_of_books_bytes: usize,
    /// What every map leaves free for the driver's own allocations still expected here.
    pub driver_room_bytes: usize,
    /// That room as the last request began, before what the driver took during it.
    pub driver_room_begin_bytes: usize,
    /// What this process held outside its books as the last request began (estimated where unmeasured).
    pub out_of_books_begin_bytes: usize,
    /// This process's context's measured cost (free before less after), what a process of a model set
    /// the card never ran is expected to hold outside its books; 0 where NVML could not read the card.
    pub context_bytes: usize,
    /// The most a process running this model set on this card held outside its books, as learned
    /// when the room was last measured; 0 for a set the card never ran.
    pub out_of_books_learned_bytes: usize,
    pub poisoned: bool,
}

/// Cumulative successfully released bytes, classified by the entry point that reclaimed them.
/// Allocator recovery includes local allocation ceilings as well as driver capacity failures;
/// these counters describe the trigger, not physical transfer traffic or time spent waiting.
#[derive(Clone, Copy, Debug, Default)]
pub struct ReclaimedBytes {
    pub allocator: u64,
    pub room: u64,
}

#[derive(Clone, Copy)]
pub(crate) enum ReclaimReason {
    Allocator,
    Room,
}

impl ReclaimedBytes {
    fn add(&mut self, reason: ReclaimReason, bytes: usize) {
        let counter = match reason {
            ReclaimReason::Allocator => &mut self.allocator,
            ReclaimReason::Room => &mut self.room,
        };
        *counter = counter.saturating_add(bytes as u64);
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ReclaimReport {
    pub requested_bytes: usize,
    pub reclaimed_bytes: usize,
    pub evicted_regions: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Contents {
    Cold,
    Loading,
    Ready,
    Retired,
    Published,
}

struct Uses {
    pins: AtomicUsize,
    contents: AtomicU8,
    // Monotonic transition sequence + condvar waking any thread waiting for an in-flight
    // `Contents::Loading` fill (from `varena-ahead`, `preupload_if_free`, or a peer thread).
    fill_seq: Mutex<u64>,
    fill_done: Condvar,
    // Set when this region or its owning device is poisoned so waiters never deadlock on a
    // quarantined fill left in `Contents::Loading`.
    poisoned: AtomicBool,
    // Ordinary foreign storage may disappear before its submitted CUDA work completes.
    // A context join that starts at or after this device join number covers the release.
    // Zero: only a native caller with a checked last-consumer fence releases without it.
    unjoined: AtomicU64,
    // Last-consumer stamps, written before the pin decrement.
    waits: Mutex<Waits>,
    generation: AtomicU64,
    submission: Mutex<Option<Arc<async_fill::Control>>>,
    // Filled ahead, evicted unused: no second guess until a use asks for it.
    unused: AtomicBool,
    // Live GPU contents require `Source::capture_before_evict` before physical eviction.
    evict_capture: AtomicBool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Completion {
    Done,
    Pending,
    Unjoined,
}

impl Uses {
    fn new() -> Self {
        Self {
            pins: AtomicUsize::new(0),
            contents: AtomicU8::new(Contents::Cold as u8),
            fill_seq: Mutex::new(0),
            fill_done: Condvar::new(),
            poisoned: AtomicBool::new(false),
            unjoined: AtomicU64::new(0),
            waits: Mutex::new(Vec::new()),
            generation: AtomicU64::new(0),
            submission: Mutex::new(None),
            unused: AtomicBool::new(false),
            evict_capture: AtomicBool::new(false),
        }
    }
    fn waits(&self) -> MutexGuard<'_, Waits> {
        self.waits.lock().unwrap_or_else(|e| e.into_inner())
    }
    fn state(&self) -> Contents {
        match self.contents.load(Ordering::Acquire) {
            0 => Contents::Cold,
            1 => Contents::Loading,
            2 => Contents::Ready,
            3 => Contents::Retired,
            4 => Contents::Published,
            _ => unreachable!("native contents state"),
        }
    }
    fn set(&self, state: Contents) {
        let mut seq = self.fill_seq.lock().unwrap_or_else(|e| e.into_inner());
        let prev = self.contents.swap(state as u8, Ordering::AcqRel);
        if prev != state as u8 {
            *seq = seq.wrapping_add(1);
            if prev == Contents::Loading as u8 {
                self.fill_done.notify_all();
            }
        }
    }
    pub(crate) fn notify_poisoned(&self) {
        let mut seq = self.fill_seq.lock().unwrap_or_else(|e| e.into_inner());
        self.poisoned.store(true, Ordering::Release);
        *seq = seq.wrapping_add(1);
        self.fill_done.notify_all();
    }
    fn fill_seq(&self) -> u64 {
        *self.fill_seq.lock().unwrap_or_else(|e| e.into_inner())
    }
    /// Wait until any in-flight `Contents::Loading` fill transitions to `Published`, `Ready`,
    /// `Cold`, or `Retired` — or until this region/device is poisoned.
    ///
    /// Returns `true` when `Region::use_on` should retry `prepare_on` (we waited for a live
    /// fill to settle, or a transition/poison occurred after `seq_before` closing any TOCTOU
    /// window, or the contents are now `Ready`/`Published`). On poison, retrying `prepare_on`
    /// immediately surfaces `Err(Error::Poisoned)`. Returns `false` for non-loading `Busy` states
    /// (e.g. escaped foreign storage holding pins on a `Cold` region) so callers never spin.
    fn wait_for_fill_settlement(&self, seq_before: u64) -> bool {
        let mut seq = self.fill_seq.lock().unwrap_or_else(|e| e.into_inner());
        let mut waited = false;
        while self.state() == Contents::Loading && !self.poisoned.load(Ordering::Acquire) {
            waited = true;
            seq = self.fill_done.wait(seq).unwrap_or_else(|e| e.into_inner());
        }
        if self.poisoned.load(Ordering::Acquire) {
            return true;
        }
        waited || *seq != seq_before || matches!(self.state(), Contents::Ready | Contents::Published)
    }
    fn invalidate(&self) {
        // Final Region retirement may happen without the arena lock. Never replace that
        // terminal state when reclaim invalidates formerly ready physical contents.
        let _ = self.contents.compare_exchange(
            Contents::Ready as u8,
            Contents::Cold as u8,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }
    fn pins(&self) -> usize {
        self.pins.load(Ordering::Acquire)
    }
    pub(crate) fn needs_evict_capture(&self) -> bool {
        self.evict_capture.load(Ordering::Acquire)
    }
    pub(crate) fn set_evict_capture(&self, needed: bool) {
        self.evict_capture.store(needed, Ordering::Release);
    }
}

impl Region {
    /// One pin fewer; the last one leaves the held bytes.
    fn unpinned(&self) {
        let prior = self.uses.pins.try_update(Ordering::AcqRel, Ordering::Acquire, |value| value.checked_sub(1));
        assert!(prior.is_ok(), "native owner count underflow");
        if prior == Ok(1) {
            self.gpu.held.fetch_sub(self.rounded, Ordering::AcqRel);
        }
    }
}

/// The count left.
fn decrement(counter: &AtomicUsize) -> usize {
    counter
        .try_update(Ordering::AcqRel, Ordering::Acquire, |value| value.checked_sub(1))
        .expect("native owner count underflow")
        - 1
}

/// A region rounding wastes more than 1/`PACK_WASTE` of, under `PACK_BELOW`, is packed (cr-317).
const PACK_WASTE: usize = 16;
const PACK_BELOW: usize = 32 << 20;
/// Each pack's address range, and the alignment of its regions in it.
const PACK_SPAN: usize = 8 << 30;
const PACK_ALIGN: usize = 256;
/// A packed region's `handle` once its pages are counted: its bytes are its pack's.
const PACKED: u64 = u64::MAX;

/// One set's small regions, back to back in one reserved range, backed page by page.
struct Pack {
    ptr: u64,
    used: usize,
    /// Each page's handle and the resident regions on it.
    pages: Vec<(Option<u64>, u32)>,
    /// Regions placed here not yet retired: the range goes with the last.
    live: usize,
}

/// Every pack of a device, and the one each set fills now.
#[derive(Default)]
pub(crate) struct Packs {
    packs: std::collections::BTreeMap<u64, Pack>,
    open: std::collections::HashMap<String, u64>,
    granularity: usize,
    /// Unmapped page handles a reclaim for a packed fill freed: that fill maps them, with no create
    /// and no release, as an unpacked region's refill takes its evicted neighbour's handle (`into`).
    spare: Vec<u64>,
}

impl Packs {
    /// Room for `bytes` in `set`'s open pack, else a new one: (pack, offset).
    fn place(&mut self, driver: &cuda::Driver, set: &str, bytes: usize, granularity: usize) -> Result<(u64, usize)> {
        if granularity == 0 || !PACK_SPAN.is_multiple_of(granularity) {
            return Err(Error::Unsupported(format!(
                "allocation granularity {granularity} does not divide pack span {PACK_SPAN}"
            )));
        }
        self.granularity = granularity;
        if let Some(&id) = self.open.get(set) {
            let pack = self.packs.get_mut(&id).expect("open pack");
            if pack.used + bytes <= PACK_SPAN {
                let offset = pack.used;
                pack.used += bytes;
                pack.live += 1;
                return Ok((id, offset));
            }
        }
        let ptr = driver.reserve(PACK_SPAN)?;
        let id = next_identity()?;
        self.packs.insert(id, Pack { ptr, used: bytes, pages: vec![(None, 0); PACK_SPAN / granularity], live: 1 });
        self.open.insert(set.to_owned(), id);
        Ok((id, 0))
    }

    fn base(&self, pack: u64) -> u64 {
        self.packs[&pack].ptr
    }

    fn span(&self, (pack, offset): (u64, usize), bytes: usize) -> std::ops::Range<usize> {
        let _ = pack;
        offset / self.granularity..(offset + bytes).div_ceil(self.granularity)
    }

    /// Bytes of pages a fill of this region must still create.
    pub(crate) fn missing(&self, at: (u64, usize), bytes: usize) -> usize {
        let pages = &self.packs[&at.0].pages;
        self.span(at, bytes).filter(|&page| pages[page].0.is_none()).count() * self.granularity
    }

    pub(crate) fn spare_len(&self) -> usize {
        self.spare.len()
    }

    /// Back the region: create and map its absent pages, then count it on each. On a failure the
    /// pages this call created go again, so nothing is left unowned; any rollback driver error is
    /// propagated so the caller poisons the device rather than masking the fault as OOM.
    fn back(&mut self, gpu: &Device, at: (u64, usize), bytes: usize) -> AllocationResult<()> {
        let driver = gpu.driver();
        self.back_with(
            at,
            bytes,
            &gpu.pages,
            &gpu.released,
            |granularity| gpu.create(granularity),
            |addr, granularity, handle| driver.map(addr, granularity, handle),
            |addr, granularity| driver.unmap(addr, granularity),
            |handle| driver.release(handle),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn back_with(
        &mut self,
        at: (u64, usize),
        bytes: usize,
        pages_counter: &AtomicUsize,
        released_counter: &AtomicU64,
        mut create: impl FnMut(usize) -> AllocationResult<u64>,
        mut map: impl FnMut(u64, usize, u64) -> Result<()>,
        mut unmap: impl FnMut(u64, usize) -> Result<()>,
        mut release: impl FnMut(u64) -> Result<()>,
    ) -> AllocationResult<()> {
        let (granularity, span) = (self.granularity, self.span(at, bytes));
        let pack = self.packs.get_mut(&at.0).expect("live pack");
        let mut made = Vec::new();
        for page in span.clone() {
            if pack.pages[page].0.is_some() {
                continue;
            }
            if let Some(handle) = self.spare.pop() {
                pack.pages[page].0 = Some(handle);
                map(pack.ptr + (page * granularity) as u64, granularity, handle)?;
                made.push(page);
                continue;
            }
            match create(granularity) {
                Ok(handle) => {
                    // Custody before map, as a region's fill records it: a failed map poisons.
                    pack.pages[page].0 = Some(handle);
                    map(pack.ptr + (page * granularity) as u64, granularity, handle)?;
                    made.push(page);
                }
                Err(failure) => {
                    for page in made {
                        let handle = pack.pages[page].0.expect("made page");
                        // Propagate unmap/release errors (converting to non-OOM `AllocationFailure::Other`)
                        // while retaining handle custody so the caller poisons the device.
                        unmap(pack.ptr + (page * granularity) as u64, granularity)?;
                        release(handle)?;
                        pack.pages[page].0 = None;
                        pages_counter.fetch_sub(granularity, Ordering::AcqRel);
                        released_counter.fetch_add(granularity as u64, Ordering::AcqRel);
                    }
                    self.release_spare_to_with(0, pages_counter, released_counter, &mut release)?;
                    return Err(failure);
                }
            }
        }
        for page in span {
            pack.pages[page].1 += 1;
        }
        self.release_spare_to_with(0, pages_counter, released_counter, &mut release)?;
        Ok(())
    }

    /// Release spare handles above `keep` back to the driver. Returns bytes released.
    pub(crate) fn release_spare_to(&mut self, gpu: &Device, keep: usize) -> Result<usize> {
        let driver = gpu.driver();
        self.release_spare_to_with(keep, &gpu.pages, &gpu.released, &mut |handle| driver.release(handle))
    }

    fn release_spare_to_with(
        &mut self,
        keep: usize,
        pages_counter: &AtomicUsize,
        released_counter: &AtomicU64,
        release: &mut impl FnMut(u64) -> Result<()>,
    ) -> Result<usize> {
        let mut released = 0;
        while self.spare.len() > keep {
            let handle = self.spare.pop().expect("spare handle");
            release(handle)?;
            pages_counter.fetch_sub(self.granularity, Ordering::AcqRel);
            released_counter.fetch_add(self.granularity as u64, Ordering::AcqRel);
            released += self.granularity;
        }
        Ok(released)
    }

    /// Spare handles no fill took go back to the driver.
    fn release_spare(&mut self, gpu: &Device) -> Result<()> {
        self.release_spare_to(gpu, 0)?;
        Ok(())
    }

    /// The region leaves its pages: each no resident region is left on is unmapped and released.
    /// The bytes released.
    /// `keep`: up to that many freed handles stay as spares for the packed fill this reclaim serves.
    fn drop_backing(&mut self, gpu: &Device, at: (u64, usize), bytes: usize, keep: usize) -> Result<usize> {
        let (granularity, span) = (self.granularity, self.span(at, bytes));
        let pack = self.packs.get_mut(&at.0).expect("live pack");
        let mut released = 0;
        for page in span {
            let slot = &mut pack.pages[page];
            slot.1 = slot.1.checked_sub(1).expect("packed page count underflow");
            if slot.1 == 0 && let Some(handle) = slot.0.take() {
                gpu.driver().unmap(pack.ptr + (page * granularity) as u64, granularity)?;
                if self.spare.len() < keep {
                    self.spare.push(handle);
                } else {
                    gpu.driver().release(handle)?;
                    gpu.pages.fetch_sub(granularity, Ordering::AcqRel);
                    gpu.released.fetch_add(granularity as u64, Ordering::AcqRel);
                }
                released += granularity;
            }
        }
        Ok(released)
    }

    /// A retired region leaves its pack; the pack's range goes with its last region.
    fn retire(&mut self, driver: &cuda::Driver, pack: u64) -> Result<()> {
        let entry = self.packs.get_mut(&pack).expect("live pack");
        entry.live -= 1;
        if entry.live != 0 {
            return Ok(());
        }
        let entry = self.packs.remove(&pack).expect("live pack");
        self.open.retain(|_, open| *open != pack);
        driver.free_address(entry.ptr, PACK_SPAN)
    }
}

pub(crate) struct Entry {
    ptr: u64,
    bytes: usize,
    /// Its physical backing: its own handle, or `PACKED` when its bytes are its pack's pages.
    handle: Option<u64>,
    /// Optional immutable TensorFS chunk/block SHA-256 for physical VMM slab deduplication.
    content_sha: Option<chunk_slab::ChunkSha256>,
    /// Shared ref-counted physical VMM slab (`CUmemGenericAllocationHandle`) when `content_sha`
    /// is set. Multiple distinct VAs may alias the same slab via `cuMemMap` with 0 extra VRAM.
    shared_slab: Option<Arc<chunk_slab::PhysicalVmmSlab<u64>>>,
    /// Its pack and offset there, for a small region packed with its set's others (cr-317).
    packed: Option<(u64, usize)>,
    uses: Arc<Uses>,
    region: Weak<Region>,
    // The Region used right after this one, last time.
    next: Option<u64>,
    // Clock ticks between its last two uses.
    period: u64,
    // Filled ahead of demand and not yet used: the first to go.
    prefetched: bool,
    last_use: u64,
    // The clock when its contents were filled: one filled this pass is what the loop streams.
    filled: u64,
    // Its owner ranks it above rebuilding a cache: `reclaim::HIGH`.
    high: bool,
    // State a loop keeps across steps, refilled from its pinned host copy.
    retained: bool,
}

impl Entry {
    fn idle(&self) -> bool {
        self.uses.pins() == 0
            && self.handle.is_some()
            && !matches!(self.uses.state(), Contents::Loading | Contents::Published)
    }

    pub(crate) fn needs_evict_capture_ready(&self) -> bool {
        self.uses.state() == Contents::Ready && self.uses.needs_evict_capture()
    }
}

impl State {
    /// A use of this region (a clone of a live pin is not one). The core finds loops by itself,
    /// phase declared or not. A region back
    /// again with no boundary yet began a loop at its last use: from there eviction goes most
    /// recent first, keeping what the loop reaches next. One that recurs at a steady period
    /// narrows that to one pass, so what ran before the loop goes first; a small loop inside a
    /// larger one, which would leave most of the pass's bytes outside, does not.
    fn used(&mut self, id: u64, now: u64) {
        if let Some(last) = self.last_used.replace(id).filter(|last| *last != id)
            && let Some(entry) = self.entries.get_mut(&last)
        {
            entry.next = Some(id);
        }
        let entry = self.entries.get_mut(&id).expect("live region");
        entry.uses.unused.store(false, Ordering::Relaxed);
        let (previous, period) = (entry.last_use, entry.period);
        entry.last_use = now;
        if previous == 0 {
            return;
        }
        let interval = now - previous;
        entry.period = interval;
        if let Some(phase) = &mut self.plan_phase && previous > phase.entered {
            phase.recurred = true;
        }
        let start = previous - 1;
        let Some(boundary) = self.phase_boundary else {
            self.phase_boundary = Some(start);
            return;
        };
        if start > boundary && interval.abs_diff(period) * 4 <= interval {
            let recent = |since: u64| -> usize {
                self.entries.values().filter(|entry| entry.last_use > since).map(|entry| entry.bytes).sum()
            };
            if recent(start) * 2 >= recent(boundary) {
                self.phase_boundary = Some(start);
            }
        }
    }

    /// Where a planned loop's kept prefix ends: the latest plan position of a region that stayed
    /// through the pass with more bytes kept than streamed up to it. None in a loop's first pass,
    /// or with no plan. A region kept far past the streamed ones does not stretch it.
    pub(crate) fn prefix(&self, order: &plan::Order) -> Option<u64> {
        let boundary = self.phase_boundary?;
        if !self.plan_phase.as_ref().is_none_or(PlanPhase::loops) {
            return None;
        }
        let mut regions: Vec<(u64, usize, bool)> = self.entries.iter()
            .filter(|(_, entry)| entry.last_use > boundary && !entry.retained && !entry.high && !entry.prefetched
                && !matches!(entry.uses.state(), Contents::Cold | Contents::Retired))
            .filter_map(|(id, entry)| match order.next_use(*id) {
                Some((0, position)) => Some((position, entry.bytes, entry.filled <= boundary)),
                _ => None,
            })
            .collect();
        regions.sort_unstable();
        let (mut kept, mut streamed, mut end) = (0usize, 0usize, None);
        for (position, bytes, stayed) in regions {
            if stayed {
                kept += bytes;
                if kept > streamed {
                    end = Some(position);
                }
            } else {
                streamed += bytes;
            }
        }
        end
    }

    /// Eviction order for idle regions, lowest first. With a plan, the furthest next use goes
    /// first; in a phase's loop that is most recently used first, as the loop reaches its
    /// oldest use next, and of those what this pass filled before what stayed through it: the
    /// loop streams the same regions each pass, so the bytes it reads back fit the page cache.
    /// Taking whatever finished last let the resident set wander, and on a 26 GB cgroup Flux-2
    /// read all 57 blocks back from disk in turn (24 GB a step against v1's 13).
    ///
    /// A planned loop keeps a prefix of its plan, as v1 did: what it refilled inside the prefix
    /// (`prefix`) is the prefix's again, and the prefix gives way from its end, the region the next
    /// pass needs last. By fill alone, a region another phase had evicted was streamed every pass
    /// after: Klein's upsampler refilled its 1.9 GB embedding each token, 6.2 GB a pass to v1's
    /// 4.7 (pasan, run 42322).
    fn rank(&self, id: u64, entry: &Entry, order: &plan::Order, prefix: Option<u64>) -> (u8, u64) {
        if matches!(entry.uses.state(), Contents::Cold | Contents::Retired) {
            return (reclaim::CONTENTLESS, entry.last_use);
        }
        if entry.high {
            return (reclaim::HIGH, entry.last_use);
        }
        // An unused fill the plan doesn't name is a guess, and goes first. One it names ranks by that use, as
        // any region the plan needs: ahead of another model's idle weights (`UNPLANNED`), or a full card's
        // demand evicted this pass's read-ahead and read it again (s14: SDXL beside an idle Klein, 0.9 GB).
        if entry.prefetched && order.next_use(id).is_none() {
            return (reclaim::PREFETCHED, entry.last_use);
        }
        let touched = self.phase_boundary.is_some_and(|boundary| entry.last_use > boundary);
        let looping = self.plan_phase.as_ref().is_none_or(PlanPhase::loops);
        let used = match self.phase_boundary.is_some_and(|boundary| entry.filled > boundary) {
            true => reclaim::PHASE_FRESH,
            false => reclaim::PHASE_USED,
        };
        // A loop's retained state is its own, read again next step like its weights: most recent
        // first, with what this pass streamed, as its refill is one DMA from pinned host RAM.
        if entry.retained && touched {
            return (reclaim::PHASE_FRESH, u64::MAX - entry.last_use);
        }
        match order.next_use(id) {
            None if order.planned() || !touched => (reclaim::UNPLANNED, entry.last_use),
            None => (used, u64::MAX - entry.last_use),
            Some((0, position)) if touched && looping => match prefix {
                Some(end) if used == reclaim::PHASE_USED || position < end => (reclaim::PHASE_USED, u64::MAX - position),
                _ => (used, u64::MAX - entry.last_use),
            },
            Some((0, position)) if !touched => (reclaim::PHASE_NEXT, u64::MAX - position),
            // A single pass uses what it used next in a later phase, else next cycle, as late as what no
            // plan names; most recent first, so the next pass finds its start. Ranked as a loop's, Qwen
            // Turbo's text encoder evicted 4 GB of transformer a call, read back in step 1.
            Some((0, _)) => order.later_use(id)
                .map_or((reclaim::UNPLANNED, u64::MAX - entry.last_use), |later| self.later(order, later)),
            Some(next) => self.later(order, next),
        }
    }

    /// Another phase's region, furthest first, and a loop's after every single pass's: a single pass
    /// reads what doesn't fit once a cycle whatever goes, while a loop that stays never reads again.
    fn later(&self, order: &plan::Order, (phases, position): (u64, u64)) -> (u8, u64) {
        let single = order.name(phases).is_some_and(|name| self.passes.get(name) == Some(&false));
        (reclaim::LATER_PHASE, u64::from(!single) << 63 | ((u64::MAX >> 1) - (phases << 32 | position)))
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
pub use cooperative::{ExternalVramDonor, ExternalVramDonorGuard};

#[cfg(any(target_os = "linux", target_os = "windows"))]
/// Register an external GPU memory donor (e.g. a child `cozy-llama` sidecar) on `device` so
/// `varena`'s cooperative ledger accounts for its VRAM and reclaims it when peer processes need
/// GPU memory.
pub fn register_external_vram_donor(
    device: i32,
    donor: Arc<dyn ExternalVramDonor>,
) -> ExternalVramDonorGuard {
    cooperative::register_external_vram_donor(device, donor)
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
/// Query GPU memory currently used by OS process `pid` on `device` via NVML.
pub fn nvml_process_used_bytes(device: i32, pid: u32) -> Option<u64> {
    cooperative::nvml_process_used_bytes(device, pid)
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
/// Query total free GPU VRAM on `device` via NVML (GPU-wide, safe across Docker PID namespaces
/// where `nvml_process_used_bytes` returns `None`).
pub fn device_free_bytes(device: i32) -> Option<u64> {
    cooperative::card_free(device).map(|n| n as u64)
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
/// Ask idle peer processes on `device` (or local external VRAM donors on Windows) to release VRAM
/// until at least `needed_bytes` are free (or no idle donors have reclaimable memory left). Used
/// before spawning external CUDA children such as `cozy-llama` that allocate outside `varena`.
pub fn ensure_free_from_idle_peers(device: i32, needed_bytes: u64) -> bool {
    cooperative::ensure_free_from_idle_peers(device, needed_bytes)
}

/// Make this GPU usable by this process: its context, and its row in the GPU's ledger.
/// Idempotent; the first caller's `shared` holds (true: yield idle memory to foreign programs).
pub fn activate(device: i32, shared: bool) -> Result<()> {
    check_process()?;
    if device < 0 {
        return Err(Error::Invalid("device must be nonnegative"));
    }
    #[cfg(target_os = "linux")]
    cooperative::join(device, shared)?;
    #[cfg(target_os = "windows")]
    {
        let _ = shared;
        working::initialize(device)?;
        // Snapshot what other GPU programs hold as this process begins so `others_came` tracks
        // only foreign VRAM growth since startup.
        let _ = cooperative::others_came(device);
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    { let _ = shared; working::initialize(device)?; }
    working::mark_cooperation_bound(device)
}

/// A request started or ended on `device`, which orders who donates first. The
/// first one running here is also a phase boundary, for eager callers too: the last call's regions
/// are no longer in this one's loop, so they go first, by last use (hidream-o1's generate kept its
/// turbo streaming in the same process, run 39070).
/// `work` names the call's code path, its function and the inputs it gave (None for construction);
/// an ending request says whether it `completed` (`cooperative::request_boundary`).
pub fn request_boundary(device: i32, begin: bool, work: Option<&str>, completed: bool) {
    if let Ok(gpu) = gpu(device) {
        if !begin {
            // The last request out returns the host memory its last resort pinned (`working::host`).
            if gpu.requests.try_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1)) == Ok(1) {
                let _ = working::release_host(device);
            }
        } else {
            gpu.held_peak.store(0, Ordering::Release);
            if gpu.requests.fetch_add(1, Ordering::AcqRel) == 0 && let Ok(mut state) = gpu.lock() {
                state.phase_boundary = Some(gpu.clock.load(Ordering::Relaxed));
            }
        }
    }
    #[cfg(target_os = "linux")]
    cooperative::request_boundary(device, begin, work, completed);
    #[cfg(not(target_os = "linux"))]
    let _ = (device, begin, work, completed);
}

const FALLBACK_DRIVER_ROOM: usize = 256 << 20;

fn driver_room_target(gpu: &Device) -> usize {
    let want = gpu.driver_room().max(gpu.context_cost.load(Ordering::Acquire));
    if want == 0 { FALLBACK_DRIVER_ROOM } else { want }
}

/// A library's or the driver's own allocation was refused (its code says out of memory; varena refused
/// nothing): the card is given the driver's room, at least the context's measured cost (what is kept
/// for growth nothing measured; falling back to 256 MiB when NVML/Windows reports 0), from what is
/// idle and finished, with no wait. Whether anything came free; if so, the caller runs that op once
/// more (var-040).
pub fn make_driver_room(device: i32) -> Result<bool> {
    let gpu = gpu(device)?;
    reclaim::evict_for_driver(device, driver_room_target(gpu))
}

/// Reclaim every idle, unpinned VMM byte held on `device` (completed working slabs, retired /
/// contentless regions, idle graph pools, idle weights, and idle unpinned high-priority weights),
/// returning physical bytes released.
///
/// When `wait_retired` is `true`, stops background lookahead prefetch and waits (outside locks)
/// for pending GPU fences on idle/retired regions and pending working blocks before unmapping them,
/// ensuring stage transitions (e.g. UNet -> VAE or warm-runner eviction) return all idle VRAM
/// regardless of OS or NVML availability.
pub fn reclaim_idle(device: i32, wait_retired: bool) -> Result<usize> {
    reclaim::reclaim_idle(device, wait_retired)
}

/// Reclaim ONLY the idle, unpinned VMM physical pages belonging to `region_ids` on `device`
/// (including both normal-priority and `high`-priority regions owned by the demoted model),
/// returning physical bytes released while leaving all sibling models' resident VMM pages
/// completely mapped and untouched.
///
/// Virtual address reservations (`cuMemAddressReserve`) and host-RAM `Source`s remain intact so
/// re-promoting the model reloads into the exact same VAs over PCIe with zero graph recapture.
pub fn reclaim_regions(device: i32, region_ids: &[u64], wait_retired: bool) -> Result<usize> {
    reclaim::reclaim_regions(device, region_ids, wait_retired)
}

/// Trim ONLY completed/idle working slabs, retired/contentless regions, and idle graph pools on
/// `device` — NEVER evicting resident model weight regions (`Step::Weights` / `Step::HighWeights`).
///
/// Safe at stage transitions (e.g. DiT -> VAE decode) without wiping warm DiT weights.
pub fn trim_working(device: i32) -> Result<usize> {
    reclaim::trim_working(device)
}

/// Execute a GPU allocation closure (`cuMemAlloc_v2`, `cuMemCreate`, etc.) through `varena`'s
/// unified demand-reclaim sequence so transient VRAM pressure is reclaimed incrementally
/// (working slabs first, then idle pools, idle peers, and Belady-ranked weights) before an
/// `OutOfMemory` error is ever surfaced.
pub fn acquire_with_reclaim<T>(
    device: i32,
    bytes: usize,
    on_reclaim: impl FnMut(bool),
    try_alloc: impl FnMut() -> Result<T>,
) -> Result<T> {
    reclaim::acquire_external(device, bytes, on_reclaim, try_alloc)
}

/// The active plan phase. One that ran through last time with no region coming back is a single
/// pass: its used weights are wanted again only in a later phase, a loop's in its next step.
pub(crate) struct PlanPhase {
    name: String,
    entered: u64,
    // A region came back since entry.
    recurred: bool,
    // Whether it looped last time.
    looped: Option<bool>,
}

impl PlanPhase {
    /// For eviction: unless it is known to be a single pass.
    fn loops(&self) -> bool {
        self.recurred || self.looped != Some(false)
    }

    /// For keeping working pages: once seen looping.
    pub(crate) fn keeps(&self) -> bool {
        self.recurred || self.looped == Some(true)
    }
}

thread_local! {
    /// This thread's demand is short only of the driver's room, with nothing idle and finished left
    /// to keep it from (`reclaim::acquire`): it takes the room.
    static TAKES_ROOM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `f` with the driver's room open to this thread's maps.
pub(crate) fn taking_room<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) { TAKES_ROOM.set(self.0); }
    }
    let previous = TAKES_ROOM.replace(true);
    let _restore = Restore(previous);
    f()
}

// One process/core-wide namespace for reservation and Plan lifetimes. Never use
// addresses or these identities in compute fingerprints or reusable measurements.
static NEXT_IDENTITY: AtomicU64 = AtomicU64::new(1);

pub(crate) fn next_identity() -> Result<u64> {
    check_process()?;
    NEXT_IDENTITY.try_update(Ordering::Relaxed, Ordering::Relaxed, |value| value.checked_add(1))
        .map_err(|_| Error::Invalid("native object identity exhausted"))
}

/// One GPU's memory authority, for the process lifetime: every byte this process holds on the
/// card is in its one table, and only `reclaim`'s one sequence gives bytes up. Different GPUs
/// share none of it.
pub struct Device {
    ordinal: i32,
    gate: Mutex<()>,
    state: Mutex<State>,
    fences: Mutex<Fences>,
    driver: OnceLock<Arc<cuda::Driver>>,
    // Nonzero once this device's working address space is reserved.
    page: AtomicUsize,
    activity_epoch: AtomicU64,
    external_callbacks: AtomicUsize,
    captures: AtomicUsize,
    replays: AtomicUsize,
    producers: AtomicUsize,
    retirements: AtomicUsize,
    /// Thread IDs currently holding producer, replay, or retirement guards on this device so
    /// [`enter_capture`] detects a same-thread self-deadlock immediately (`cr-364`, Rule 2).
    holder_threads: Mutex<Vec<std::thread::ThreadId>>,
    /// Captures waiting to enter, and what wakes them: the last producer, replay or retirement ending.
    entering: AtomicUsize,
    drains: Mutex<u64>,
    drained: Condvar,
    /// `set_limit`: the card as a smaller card would be, the driver's own charge included.
    ceiling: AtomicUsize,
    /// The card itself, once sampled: its driver's refusal is never how we learn it is full.
    total: AtomicUsize,
    /// A real card of `ceiling`'s size would keep its driver's reservation out of it too.
    reservation: OnceLock<usize>,
    /// That charge at the last sample: what the card uses beyond our own bytes.
    outside: AtomicUsize,
    /// The least of it any sample read: this process's own context and what was there before it.
    /// What `outside` holds past it came since, and can go again (a game's, a peer's).
    outside_floor: AtomicUsize,
    pages: AtomicUsize,
    working: AtomicUsize,
    /// The card's free bytes every map of ours leaves to the driver, which allocates on its own (a
    /// kernel's code at its first launch, local memory, a library's handle): its refusal fails that
    /// launch, not an allocation of ours, so no reclaim answers it (cr-293: a cold H3 on a full 5090
    /// failed its first `index_select`). What it is still expected to take for this process, measured
    /// (`cooperative::expect`), a function's first run here included; 0 where nothing is known.
    /// The room is soft: kept only by evicting what is idle and finished, with no wait, it never fails a demand.
    /// A request's begin makes it at once (`reclaim::free_for_driver`).
    /// As measured; what the driver takes after that comes out of it (`driver_room`).
    driver_room: AtomicUsize,
    /// `outside` when the room was measured.
    driver_room_outside: AtomicUsize,
    /// This process's bytes outside its books, as last measured (`cooperative::expect`).
    out_of_books: AtomicUsize,
    /// For the record (`DeviceStats`): the room and what this process held outside its books as the last
    /// request began, the context's measured cost, and the learned figure the room was measured from.
    driver_room_begin: AtomicUsize,
    out_of_books_begin: AtomicUsize,
    context_cost: AtomicUsize,
    out_of_books_learned: AtomicUsize,
    // The most weight bytes held for use at once in this plan phase (`enter_plan_phase` resets it).
    held_peak: AtomicUsize,
    // Requests running here: the first to begin is a phase boundary.
    requests: AtomicUsize,
    // Weight bytes held for use now: regions with a pin.
    held: AtomicUsize,
    // Moves when the room this process can have shrinks for a reason outside its program: a cap,
    // foreign use, a refused allocation or a peer's ask. A split's chosen level holds until it does.
    room: AtomicU64,
    // Of those moves, the ones growing outside use made at a sample.
    room_outside: AtomicU64,
    // A region here was ever marked high. Until then the reclaim sequence has no such step.
    any_high: AtomicBool,
    // Actual successful physical releases only. An observation permits a real retry, never a grant.
    released: AtomicU64,
    clock: AtomicU64,
    joins_started: AtomicU64,
    joins_finished: AtomicU64,
    plan: Mutex<Option<plan::Active>>,
    plan_generation: AtomicU64,
    cooperation_bound: AtomicBool,
    ahead: source::Ahead,
    /// Content-addressed physical VMM slab pool deduplicating `CUmemGenericAllocationHandle`s by
    /// immutable chunk SHA-256 across distinct per-model stable VA ranges.
    chunk_slabs: Arc<chunk_slab::ChunkSlabPool<u64>>,
    /// Proven per-site `AdaptiveOp` granularity cache invalidated on `room_epoch()` advances.
    adaptive_cache: Mutex<declarative::AdaptiveCache>,
}

impl Device {
    fn new(ordinal: i32) -> Self {
        Self {
            ordinal,
            gate: Mutex::default(),
            state: Mutex::default(),
            fences: Mutex::default(),
            driver: OnceLock::new(),
            page: AtomicUsize::new(0),
            activity_epoch: AtomicU64::new(0),
            external_callbacks: AtomicUsize::new(0),
            captures: AtomicUsize::new(0),
            replays: AtomicUsize::new(0),
            producers: AtomicUsize::new(0),
            retirements: AtomicUsize::new(0),
            holder_threads: Mutex::new(Vec::new()),
            entering: AtomicUsize::new(0),
            drains: Mutex::new(0),
            drained: Condvar::new(),
            ceiling: AtomicUsize::new(usize::MAX),
            total: AtomicUsize::new(usize::MAX),
            reservation: OnceLock::new(),
            outside: AtomicUsize::new(0),
            outside_floor: AtomicUsize::new(usize::MAX),
            pages: AtomicUsize::new(0),
            working: AtomicUsize::new(0),
            driver_room: AtomicUsize::new(0),
            driver_room_outside: AtomicUsize::new(0),
            out_of_books: AtomicUsize::new(0),
            driver_room_begin: AtomicUsize::new(0),
            out_of_books_begin: AtomicUsize::new(0),
            context_cost: AtomicUsize::new(0),
            out_of_books_learned: AtomicUsize::new(0),
            held_peak: AtomicUsize::new(0),
            requests: AtomicUsize::new(0),
            held: AtomicUsize::new(0),
            room: AtomicU64::new(0),
            room_outside: AtomicU64::new(0),
            any_high: AtomicBool::new(false),
            released: AtomicU64::new(0),
            clock: AtomicU64::new(0),
            joins_started: AtomicU64::new(0),
            joins_finished: AtomicU64::new(0),
            plan: Mutex::new(None),
            plan_generation: AtomicU64::new(0),
            cooperation_bound: AtomicBool::new(false),
            ahead: source::Ahead::default(),
            chunk_slabs: Arc::new(chunk_slab::ChunkSlabPool::new()),
            adaptive_cache: Mutex::new(declarative::AdaptiveCache::default()),
        }
    }

    /// This GPU, activated: its driver open and its working address space reserved.
    pub fn open(ordinal: i32) -> Result<&'static Self> {
        retirement::prepare()?;
        working::open(ordinal)
    }

    pub fn ordinal(&self) -> i32 {
        self.ordinal
    }

    fn driver(&self) -> &Arc<cuda::Driver> {
        self.driver.get().expect("an opened device")
    }

    pub fn granularity(&self) -> usize {
        self.driver().granularity
    }

    fn epoch(&self) -> u64 {
        self.activity_epoch.load(Ordering::Acquire)
    }

    fn graph_active(&self) -> bool {
        self.captures.load(Ordering::Acquire) != 0 || self.replays.load(Ordering::Acquire) != 0
    }

    pub(crate) fn fences(&self) -> MutexGuard<'_, Fences> {
        self.fences.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Verify that `stream` belongs to this device's primary CUDA context (`cuStreamGetCtx`),
    /// caching proven non-default handles in [`Fences`] until [`Fences::retire`] removes them.
    ///
    /// Rejects cross-device streams up front with [`Error::Invalid`] instead of allowing a
    /// foreign `CUstream` to enter `Fences` and later fault `cuEventRecord` (`cr-394`).
    pub(crate) fn validate_stream(&self, stream: u64) -> Result<()> {
        if stream == 2 {
            return Err(Error::Invalid(
                "per-thread default CUDA streams are unsupported",
            ));
        }
        if stream <= 1 {
            return Ok(());
        }
        let stream_usize = usize::try_from(stream)
            .map_err(|_| Error::Invalid("CUDA stream handle overflow"))?;
        if self.fences().is_validated(stream) {
            return Ok(());
        }
        let _context = self.driver().enter()?;
        self.driver().validate_stream(stream_usize)?;
        self.fences().mark_validated(stream);
        Ok(())
    }

    fn lock(&self) -> Result<MutexGuard<'_, State>> {
        let state = self
            .state
            .lock()
            .map_err(|_| Error::Poisoned("device table mutex".into()))?;
        if let Some(reason) = &state.poison {
            return Err(Error::Poisoned(reason.clone()));
        }
        Ok(state)
    }

    fn next_use(&self) -> u64 {
        self.clock.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// A release with unknown consumers: only a join started after this call covers it.
    fn unjoined_mark(&self) -> u64 {
        self.joins_started.load(Ordering::Acquire) + 1
    }

    fn joined(&self, mark: u64) -> bool {
        mark <= self.joins_finished.load(Ordering::Acquire)
    }

    fn guard(&'static self, count: &'static AtomicUsize) -> Result<GlobalCaptureGuard> {
        count.try_update(Ordering::AcqRel, Ordering::Acquire, |value| value.checked_add(1))
            .map_err(|_| Error::Invalid("device activity count overflow"))?;
        let tracked_holder = !std::ptr::eq(count, &self.captures)
            && !std::ptr::eq(count, &self.external_callbacks);
        let thread = std::thread::current().id();
        if tracked_holder {
            self.holder_threads
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(thread);
        }
        Ok(GlobalCaptureGuard {
            count,
            device: self,
            pid: std::process::id(),
            tracked_thread: tracked_holder.then_some(thread),
        })
    }

    /// The last holder of `count` let go: a capture's end is what deferred cache work waits for,
    /// the others' what a capture entering waits for.
    fn let_go(&self, count: &AtomicUsize) {
        if std::ptr::eq(count, &self.captures) {
            cache_owner::stir(self.ordinal);
        } else if !std::ptr::eq(count, &self.external_callbacks) {
            // Paired with `enter_capture`'s: either it sees this count, or this sees it entering.
            std::sync::atomic::fence(Ordering::SeqCst);
            if self.entering.load(Ordering::Relaxed) != 0 {
                *self.drains.lock().unwrap_or_else(|error| error.into_inner()) += 1;
                self.drained.notify_all();
            }
        }
    }

    fn drains(&self) -> u64 {
        *self.drains.lock().unwrap_or_else(|error| error.into_inner())
    }

    fn owned(&self) -> usize {
        self.pages.load(Ordering::Acquire).saturating_add(self.working.load(Ordering::Acquire))
    }

    /// The most our own bytes may reach right now. A cap is a smaller card: what the driver charges
    /// beyond our books is in it, and so is the room a card leaves the driver for what it still takes
    /// on its own (`driver_room`). Each map samples the charge. 128 MiB was left for its growth
    /// between samples before, sized by one run (cr-253).
    fn capacity(&self) -> usize {
        let reserved = self.reservation.get().copied().unwrap_or(0);
        let ceiling = self.ceiling.load(Ordering::Acquire);
        let ceiling = if ceiling == usize::MAX { ceiling } else { ceiling.saturating_sub(reserved) };
        let ceiling = ceiling.min(self.total.load(Ordering::Acquire));
        if ceiling == usize::MAX {
            return usize::MAX;
        }
        ceiling.saturating_sub(self.outside.load(Ordering::Acquire).saturating_add(self.room_kept()))
    }

    fn headroom(&self) -> usize {
        self.capacity().saturating_sub(self.owned())
    }

    /// Bytes `more` would put over the limit.
    fn over(&self, more: usize) -> usize {
        self.owned().saturating_add(more).saturating_sub(self.capacity())
    }

    /// What this process has no say over moves as contexts and kernels load and peers come and
    /// go. A slow path calls this before it reads the room; outside capture, in the context.
    /// Returns the driver's free bytes.
    fn sample(&self) -> Result<usize> {
        let (free, total) = self.driver().memory_info()?;
        self.total.store(total, Ordering::Release);
        if self.ceiling.load(Ordering::Acquire) != usize::MAX {
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            self.reservation.get_or_init(|| cooperative::driver_reservation(self.ordinal, total));
        }
        let outside = total.saturating_sub(free).saturating_sub(self.owned());
        self.outside_floor.fetch_min(outside, Ordering::AcqRel);
        let prev_outside = self.outside.swap(outside, Ordering::AcqRel);
        if outside > prev_outside {
            self.room_outside.fetch_add(1, Ordering::Relaxed);
            self.room_shrank();
        } else if prev_outside.saturating_sub(outside) >= 64 << 20 {
            // Significant external VRAM release (e.g. a sidecar process exited): advance
            // `room_epoch` so stepped-down `AdaptiveOp` / split plans reclaim spare VRAM (TV-7).
            self.room_grew();
        }
        Ok(free)
    }

    /// Of the driver's `free` bytes, what a map of ours may take: all but the driver's room.
    fn spare(&self, free: usize) -> usize {
        free.saturating_sub(self.room_kept())
    }

    /// The driver's room, unless this thread's demand takes it (`taking_room`).
    fn room_kept(&self) -> usize {
        if TAKES_ROOM.get() { 0 } else { self.driver_room() }
    }

    /// What every map leaves free for the driver's own allocations: the room as measured, less what the
    /// driver took beyond our books since, read at each sample. Measured only at a request's boundaries,
    /// growth inside a request was counted twice, in `outside` and in the room it had been kept for.
    pub(crate) fn driver_room(&self) -> usize {
        let grown = self.outside.load(Ordering::Acquire).saturating_sub(self.driver_room_outside.load(Ordering::Acquire));
        self.driver_room.load(Ordering::Acquire).saturating_sub(grown)
    }

    /// The driver is now expected to take `room` more bytes for this process, which holds
    /// `out_of_books` outside its books (`cooperative::expect`).
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub(crate) fn expect_driver(&self, room: usize, out_of_books: usize, context: usize, learned: usize) {
        self.driver_room_outside.store(self.outside.load(Ordering::Acquire), Ordering::Release);
        self.driver_room.store(room, Ordering::Release);
        self.out_of_books.store(out_of_books, Ordering::Release);
        self.context_cost.store(context, Ordering::Release);
        self.out_of_books_learned.store(learned, Ordering::Release);
    }

    /// A request began with `room` kept for the driver, this process holding `own` outside its books.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub(crate) fn driver_room_began(&self, room: usize, own: usize) {
        self.driver_room_begin.store(room, Ordering::Release);
        self.out_of_books_begin.store(own, Ordering::Release);
    }

    /// Room for `bytes` of new pages: within our limit, and beside the driver's room of what the card
    /// (or its cap) has free now. More than the card has free is the driver's to refuse; less, but
    /// not beside the room, is `RoomShort`.
    fn admit(&self, bytes: usize) -> AllocationResult<()> {
        let free = self.sample()?;
        self.admit_free(bytes, free)
    }

    fn admit_free(&self, bytes: usize, free: usize) -> AllocationResult<()> {
        let over = self.over(bytes);
        // Short only of the driver's room is `RoomShort`, capped or uncapped.
        if over > self.room_kept() {
            return Err(Error::OutOfMemory { requested_bytes: bytes }.into());
        }
        if over != 0 || (bytes <= free && bytes > self.spare(free)) {
            return Err(AllocationFailure::RoomShort(bytes));
        }
        Ok(())
    }

    /// The room this process can have shrank for a reason outside its program.
    fn room_shrank(&self) {
        self.room.fetch_add(1, Ordering::AcqRel);
    }

    /// The room this process can have grew meaningfully (e.g. a peer/sidecar released VRAM).
    pub(crate) fn room_grew(&self) {
        self.room.fetch_add(1, Ordering::AcqRel);
    }

    /// Current estimated free VRAM headroom in bytes, sampling the driver first when initialized
    /// and outside CUDA graph capture so `AdaptiveOp` observes newly freed headroom (`tfs-313` /
    /// TV-7).
    pub(crate) fn adaptive_headroom_bytes(&self) -> usize {
        if let Some(driver) = self.driver.get() {
            if gate(self.ordinal).is_ok_and(|g| g.not_capturing().is_ok()) {
                if let Ok(_ctx) = driver.enter() {
                    let _ = self.sample();
                }
            }
        }
        self.headroom()
    }

    /// Which room a decision was made against: advances when room shrinks or grows meaningfully.
    fn room_epoch(&self) -> u64 {
        self.room.load(Ordering::Acquire) + self.driver.get().map_or(0, |driver| driver.physical_ooms())
    }

    /// Other processes' bytes stand between us and `more`, so asking them can help.
    fn peers_can_lift(&self, more: usize) -> bool {
        let wanted = self.owned().saturating_add(more);
        wanted <= self.capacity().saturating_add(self.outside.load(Ordering::Acquire))
    }

    /// A request runs here (`request_boundary`): what is not one, idle work, waits for nothing.
    fn in_request(&self) -> bool {
        self.requests.load(Ordering::Acquire) != 0
    }

    /// A limit someone set on the machine.
    fn capped(&self) -> bool {
        self.ceiling.load(Ordering::Acquire) != usize::MAX
    }

    /// Physical pages for one region, inside this process's room: over the room reads as the
    /// driver's out of memory, so each admission treats a smaller room as a smaller card.
    fn create(&self, bytes: usize) -> AllocationResult<u64> {
        self.admit(bytes)?;
        let handle = self.driver().create(bytes)?;
        self.pages.fetch_add(bytes, Ordering::AcqRel);
        Ok(handle)
    }

    /// Snapshot of content-addressed physical VMM slab deduplication counters on this device.
    pub fn chunk_slab_stats(&self) -> chunk_slab::SlabPoolStats {
        self.chunk_slabs.stats()
    }

    /// A Region of `bytes` from `source`: address space only, no physical memory. One eviction
    /// group. `use_on` fills it.
    pub fn region(&'static self, bytes: usize, source: Arc<dyn Source>) -> Result<Arc<Region>> {
        self.region_in(bytes, source, None)
    }

    /// `region`, one of `set`'s: a small one (rounding to the card's pages would waste over
    /// 1/`PACK_WASTE` of it) sits back to back with the set's others in one address range, and its
    /// pages are shared, refcounted by the resident regions on them (cr-317). Qwen3.6-35B-A3B's
    /// 10,496 int8 experts are 3.01 MiB each and took 4 MiB alone: 45.2 GiB for 35.0 GiB.
    pub fn region_in(&'static self, bytes: usize, source: Arc<dyn Source>, set: Option<&str>) -> Result<Arc<Region>> {
        self.region_with_content_sha(bytes, source, set, None)
    }

    /// Like [`Self::region_in`], with an optional immutable TensorFS chunk/block SHA-256 key.
    ///
    /// When `content_sha` is `Some(sha)`, this region reserves its own stable virtual address range
    /// (`cuMemAddressReserve`) and backs it with a ref-counted [`chunk_slab::PhysicalVmmSlab`]
    /// from this device's [`chunk_slab::ChunkSlabPool`]. Two models referencing the same `sha`
    /// map the exact same physical `CUmemGenericAllocationHandle` onto their distinct VAs via
    /// `cuMemMap` with **0 extra bytes of physical VRAM** (and 0 extra H2D traffic once populated).
    pub fn region_with_content_sha(
        &'static self,
        bytes: usize,
        source: Arc<dyn Source>,
        set: Option<&str>,
        content_sha: Option<chunk_slab::ChunkSha256>,
    ) -> Result<Arc<Region>> {
        if bytes == 0 {
            return Err(Error::Invalid("zero-length region"));
        }
        let granularity = self.granularity();
        let paged = bytes
            .checked_add(granularity - 1)
            .ok_or(Error::Invalid("region size overflow"))?
            / granularity
            * granularity;
        let small = content_sha.is_none() && bytes < PACK_BELOW && (paged - bytes) * PACK_WASTE > bytes;
        let gate = gate(self.ordinal)?;
        gate.not_capturing()?;
        let mut state = self.lock()?;
        let id = next_identity()?;
        let _context = self.driver().enter()?;
        let (ptr, rounded, packed) = match set.filter(|_| small) {
            Some(set) => {
                let rounded = bytes.div_ceil(PACK_ALIGN) * PACK_ALIGN;
                let (pack, offset) = state.packs.place(self.driver(), set, rounded, granularity)?;
                (state.packs.base(pack) + offset as u64, rounded, Some((pack, offset)))
            }
            None => (self.driver().reserve(paged)?, paged, None),
        };
        let uses = Arc::new(Uses::new());
        Ok(Arc::new_cyclic(|region| {
            state.entries.insert(
                id,
                Entry {
                    ptr,
                    bytes: rounded,
                    handle: None,
                    content_sha,
                    shared_slab: None,
                    packed,
                    uses: Arc::clone(&uses),
                    region: region.clone(),
                    next: None,
                    period: 0,
                    prefetched: false,
                    last_use: 0,
                    filled: 0,
                    high: false,
                    retained: false,
                },
            );
            Region {
                gpu: self,
                pid: std::process::id(),
                id,
                ptr,
                bytes,
                rounded,
                uses,
                source,
            }
        }))
    }

    /// Refuses `regions`, with `more` bytes held beside them not in a Region yet, before any of them
    /// maps, when no reclaim could ever give them room at once: more than the card or its cap less
    /// this process's live working memory and what other uses pin. Other programs' and idle peers'
    /// memory may still come back, and a fill ahead gives way to demand, so neither counts against
    /// them. Filled partway, a binding no card can hold only evicts everything else first and then
    /// waits on room that never comes (cr-286: an 11.1 GiB decode set at an 8 GiB cap, run 47309).
    pub fn fits(&self, regions: &[Arc<Region>], more: usize) -> Result<()> {
        let gate = gate(self.ordinal)?;
        gate.not_capturing()?;
        let state = self.lock()?;
        let _context = self.driver().enter()?;
        self.sample()?;
        let mut ids = std::collections::BTreeSet::new();
        let mut wanted = more;
        for region in regions {
            if !std::ptr::eq(region.gpu, self) {
                return Err(Error::Invalid("a region of another device"));
            }
            if ids.insert(region.id) {
                wanted = wanted.saturating_add(region.rounded);
            }
        }
        let pinned: usize = state.entries.iter()
            .filter(|(id, entry)| entry.uses.pins() != 0 && !entry.prefetched && !ids.contains(id))
            .map(|(_, entry)| entry.bytes)
            .sum();
        let total = self.total.load(Ordering::Acquire);
        let ceiling = self.ceiling.load(Ordering::Acquire);
        let card = match ceiling {
            usize::MAX => total,
            ceiling => ceiling.saturating_sub(self.reservation.get().copied().unwrap_or(0)).min(total),
        };
        let room = card.saturating_sub(state.working_live()).saturating_sub(pinned);
        if wanted > room {
            return Err(Error::Exhausted { requested_bytes: wanted, available_bytes: room });
        }
        Ok(())
    }

    /// A new phase begins: what was used before it is no longer in its loop. Metadata only.
    pub fn enter_phase(&self) -> Result<()> {
        gate(self.ordinal)?.not_capturing()?;
        self.lock()?.phase_boundary = Some(self.clock.load(Ordering::Relaxed));
        Ok(())
    }

    /// The plan's phase `name` begins, a boundary, or with None the plan ends. Metadata only.
    fn enter_plan_phase(&self, name: Option<&str>) -> Result<()> {
        let mut state = self.lock()?;
        let now = self.clock.load(Ordering::Relaxed);
        // What an earlier phase held is not this one's to budget for (var-037: PAN2's prompt rewriter held
        // 3.9 GiB of its streamed decode, and at 6 GiB its DiT then ran every site at the finest level).
        self.held_peak.store(self.held.load(Ordering::Acquire), Ordering::Release);
        if let Some(ended) = state.plan_phase.take() {
            state.passes.insert(ended.name, ended.recurred);
        }
        if let Some(name) = name {
            state.phase_boundary = Some(now);
            state.plan_epoch += 1;
            let looped = state.passes.get(name).copied();
            state.plan_phase = Some(PlanPhase { name: name.to_owned(), entered: now, recurred: false, looped });
        }
        Ok(())
    }

    /// Set an explicit [`PhaseKind`] hint on the currently active plan phase so `SinglePass` vs
    /// `Looping` ranking applies immediately from the very first pass.
    pub(crate) fn set_active_phase_kind(&self, kind: declarative::PhaseKind) -> Result<()> {
        let mut state = self.lock()?;
        let loops = matches!(kind, declarative::PhaseKind::Looping);
        let name = if let Some(phase) = &mut state.plan_phase {
            phase.looped = Some(loops);
            Some(phase.name.clone())
        } else {
            None
        };
        if let Some(name) = name {
            state.passes.insert(name, loops);
        }
        Ok(())
    }

    /// As known at the last fence poll. No driver call.
    fn completion(&self, state: &State, id: u64) -> Completion {
        let uses = &state.entries[&id].uses;
        if !self.joined(uses.unjoined.load(Ordering::Acquire)) {
            return Completion::Unjoined;
        }
        if self.fences().complete(&uses.waits()) {
            Completion::Done
        } else {
            Completion::Pending
        }
    }

    /// Caller holds the gate with no capture active. A failed fence record or query poisons.
    fn poll_fences(&self, state: &mut State) -> Result<()> {
        let _context = self.driver().enter()?;
        let result = self.fences().poll(self.driver());
        result.map_err(|error| poison(state, error))?;
        self.reap_retired_unmapped(state)
    }

    /// Reap unmapped entries whose `Region::drop` ran while a CUDA graph capture was active.
    /// Caller holds the gate with no capture active and an entered CUDA context.
    pub(crate) fn reap_retired_unmapped(&self, state: &mut State) -> Result<()> {
        for (id, ptr, bytes, packed) in collect_retired_unmapped(state) {
            let freed = match packed {
                Some((pack, _)) => state.packs.retire(self.driver(), pack),
                None => self.driver().free_address(ptr, bytes),
            };
            if let Err(error) = freed {
                return Err(poison(state, error));
            }
            state.entries.remove(&id);
        }
        Ok(())
    }

    fn drain_spare_locked(&self, gate: &Gate, state: &mut State) {
        if state.poison.is_some() || state.packs.spare.is_empty() || gate.not_capturing().is_err() {
            return;
        }
        if let Ok(_context) = self.driver().enter()
            && let Err(error) = state.packs.release_spare(self)
        {
            poison(state, error);
        }
    }

    pub(crate) fn drain_spare(&self) {
        if let Ok(gate) = gate(self.ordinal)
            && let Ok(mut state) = self.lock()
        {
            self.drain_spare_locked(&gate, &mut state);
        }
    }

    /// Pin a completed, idle region requiring `Source::capture_before_evict` while holding `state`.
    ///
    /// Pushes the upgraded `Arc<Region>` onto `drop_outside` (declared strictly before the `state`
    /// guard) so `Region::drop` can never run while `state` is locked.
    pub(crate) fn pin_for_evict_capture(
        &self,
        state: &mut State,
        id: u64,
        drop_outside: &mut Vec<Arc<Region>>,
    ) -> Result<Option<Pin>> {
        let Some(region) = state.entries.get(&id).and_then(|e| e.region.upgrade()) else {
            return Ok(None);
        };
        let pin = region.pin_locked(state)?;
        drop_outside.push(region);
        Ok(Some(pin))
    }

    /// Evict every idle, completed region in `targets` using `evict_fn`, leaving all non-target
    /// regions completely untouched. Returns `(released_bytes, pending_ids, has_unjoined)`.
    pub(crate) fn reclaim_target_regions_with<F>(
        &self,
        state: &mut State,
        targets: &std::collections::BTreeSet<u64>,
        mut evict_fn: F,
    ) -> Result<(usize, Vec<u64>, bool)>
    where
        F: FnMut(&Self, &mut State, u64, &mut usize) -> Result<()>,
    {
        let mut released = 0usize;
        let mut pending = Vec::new();
        let mut unjoined = false;
        for &id in targets {
            let Some(entry) = state.entries.get(&id) else {
                continue;
            };
            if !entry.idle() {
                continue;
            }
            match self.completion(state, id) {
                Completion::Done => {
                    evict_fn(self, state, id, &mut released)?;
                }
                Completion::Pending => pending.push(id),
                Completion::Unjoined => unjoined = true,
            }
        }
        Ok((released, pending, unjoined))
    }

    /// Unmap one completed, unpinned region, and release its pages, or move them to `into` when
    /// that is an absent region of its size. `completed` records the physical effect before any
    /// later fallible address retirement.
    fn evict(&self, state: &mut State, id: u64, reason: ReclaimReason, completed: &mut usize, into: Option<u64>) -> Result<()> {
        let prefetched = state.entries[&id].prefetched;
        let bytes = state.entries[&id].bytes;
        // A packed fill takes freed pages as spares: its pages missing are what it may keep.
        let keep = into.and_then(|to| state.entries.get(&to)).filter(|to| to.handle.is_none())
            .and_then(|to| to.packed.map(|at| state.packs.missing(at, to.bytes) / self.granularity()))
            .unwrap_or(0);
        let into = into.filter(|to| state.entries[&id].packed.is_none()
            && state.entries[&id].shared_slab.is_none()
            && state.entries.get(to).is_some_and(|to| {
                to.handle.is_none() && to.packed.is_none() && to.content_sha.is_none() && to.bytes == bytes
            }));
        let size = self.release_backing_counted(state, id, completed, into, keep)?;
        if prefetched {
            state.prefetch_unused_bytes = state.prefetch_unused_bytes.saturating_add(size as u64);
            if let Some(entry) = state.entries.get(&id) {
                entry.uses.unused.store(true, Ordering::Relaxed);
            }
        }
        state.evictions = state.evictions.saturating_add(1);
        state.reclaimed_bytes = state.reclaimed_bytes.saturating_add(size as u64);
        state.reclaimed_by_reason.add(reason, size);
        Ok(())
    }

    /// Unmap a completed, unpinned region's pages and release them, or map them at `into`, an
    /// absent region of its size: a refill then costs a remap, never a release and a create. A
    /// retired region's address goes too.
    fn release_backing_counted(&self, state: &mut State, id: u64, completed: &mut usize, into: Option<u64>, keep: usize) -> Result<usize> {
        let entry = state.entries.get(&id).expect("candidate in the table");
        let (ptr, size, handle) = (entry.ptr, entry.bytes, entry.handle.expect("mapped candidate"));
        if let Some(at) = entry.packed {
            // Its pages go only once no resident region is left on them: what it frees may be less
            // than its size, and reclaim counts what it freed.
            let freed = match state.packs.drop_backing(self, at, size, keep) {
                Ok(freed) => freed,
                Err(error) => return Err(poison(state, error)),
            };
            *completed += freed;
            let entry = state.entries.get_mut(&id).expect("candidate in the table");
            entry.uses.waits().clear();
            entry.prefetched = false;
            entry.handle = None;
            entry.uses.invalidate();
            if entry.uses.state() == Contents::Retired {
                state.entries.remove(&id);
                if let Err(error) = state.packs.retire(self.driver(), at.0) {
                    return Err(poison(state, error));
                }
            }
            return Ok(freed);
        }
        if let Err(error) = self.driver().unmap(ptr, size) {
            return Err(poison(state, error));
        }
        let shared_slab = state.entries.get_mut(&id).expect("candidate in the table").shared_slab.take();
        let freed_bytes = if let Some(slab) = shared_slab {
            // Unmap completed above. Only call `cuMemRelease` if we were the final VA alias of
            // this content-addressed physical slab; otherwise another model keeps using it!
            let released_res = self.chunk_slabs.release_checked(slab, |h, sz| {
                self.driver().release(h)?;
                self.pages.fetch_sub(sz, Ordering::AcqRel);
                self.released.fetch_add(sz as u64, Ordering::AcqRel);
                Ok(())
            });
            match released_res {
                Ok(freed) => freed,
                Err(error) => return Err(poison(state, error)),
            }
        } else if let Some(to) = into {
            // Custody before map, as a fill records it: an ambiguous map failure keeps both.
            let to = state.entries.get_mut(&to).expect("live region");
            to.handle = Some(handle);
            let target = to.ptr;
            if let Err(error) = self.driver().map(target, size, handle) {
                return Err(poison(state, error));
            }
            size
        // If release fails, do not retry or reuse either handle or reservation.
        } else if let Err(error) = self.driver().release(handle) {
            return Err(poison(state, error));
        } else {
            self.pages.fetch_sub(size, Ordering::AcqRel);
            self.released.fetch_add(size as u64, Ordering::AcqRel);
            size
        };
        *completed += freed_bytes;
        let entry = state.entries.get_mut(&id).expect("candidate in the table");
        entry.uses.waits().clear();
        entry.prefetched = false;
        entry.handle = None;
        entry.uses.invalidate();
        if entry.uses.state() == Contents::Retired {
            if let Err(error) = self.driver().free_address(ptr, size) {
                return Err(poison(state, error));
            }
            state.entries.remove(&id);
        }
        Ok(freed_bytes)
    }

    pub fn stats(&self) -> Result<Stats> {
        let state = self.state.lock().map_err(|_| Error::Poisoned("device table mutex".into()))?;
        let (driver_physical_ooms, context_joins, event_waits) = self.driver.get()
            .map_or((0, 0, 0), |driver| (driver.physical_ooms(), driver.context_joins(), driver.calls().3));
        let mut stats = Stats {
            regions: state.entries.len(),
            fills: state.fills,
            filled_bytes: state.filled_bytes,
            hits: state.hits,
            evictions: state.evictions,
            reclaimed_bytes: state.reclaimed_bytes,
            prefetch_unused_bytes: state.prefetch_unused_bytes,
            reclaimed_by_reason: state.reclaimed_by_reason,
            context_joins,
            driver_physical_ooms,
            event_waits,
            out_of_books_bytes: self.out_of_books.load(Ordering::Acquire),
            driver_room_bytes: self.driver_room(),
            driver_room_begin_bytes: self.driver_room_begin.load(Ordering::Acquire),
            out_of_books_begin_bytes: self.out_of_books_begin.load(Ordering::Acquire),
            context_bytes: self.context_cost.load(Ordering::Acquire),
            out_of_books_learned_bytes: self.out_of_books_learned.load(Ordering::Acquire),
            poisoned: state.poison.is_some(),
            ..Stats::default()
        };
        for entry in state.entries.values() {
            stats.reserved_bytes += entry.bytes;
            if entry.handle.is_some() {
                stats.resident_bytes += entry.bytes;
                if entry.uses.state() == Contents::Ready {
                    stats.ready_bytes += entry.bytes;
                }
                if entry.uses.pins() != 0 {
                    stats.pinned_bytes += entry.bytes;
                }
            }
        }
        Ok(stats)
    }
}

pub(crate) const MAX_DEVICES: usize = 64;
pub(crate) static DEVICES: [OnceLock<Device>; MAX_DEVICES] = [const { OnceLock::new() }; MAX_DEVICES];
pub(crate) static PROCESS: AtomicU32 = AtomicU32::new(0);

pub(crate) fn gpu(ordinal: i32) -> Result<&'static Device> {
    check_process()?;
    let slot = usize::try_from(ordinal).ok().and_then(|index| DEVICES.get(index))
        .ok_or(Error::Invalid("CUDA device ordinal out of range"))?;
    Ok(slot.get_or_init(|| Device::new(ordinal)))
}

/// Observed process-check backend. Reading this never initializes CUDA or arms a guard.
#[derive(Debug)]
pub struct ProcessGuardStatus {
    pub backend: &'static str,
    pub marker: u32,
    pub thread_authenticated: bool,
    pub page_address: usize,
    pub page_bytes: usize,
    pub failure_stage: u32,
    pub failure_errno: i32,
}

pub fn process_guard_status() -> ProcessGuardStatus {
    #[cfg(all(target_os = "linux", feature = "kernel-fork-guard", not(feature = "strict-pid-guard")))]
    {
        fork_guard::status()
    }
    #[cfg(not(all(target_os = "linux", feature = "kernel-fork-guard", not(feature = "strict-pid-guard"))))]
    {
        ProcessGuardStatus {
            backend: "actual_pid",
            marker: 0,
            thread_authenticated: false,
            page_address: 0,
            page_bytes: 0,
            failure_stage: 0,
            failure_errno: 0,
        }
    }
}

pub(crate) fn check_process() -> Result<()> {
    #[cfg(all(target_os = "linux", feature = "kernel-fork-guard", not(feature = "strict-pid-guard")))]
    if let Some(result) = fork_guard::check() {
        return result;
    }
    check_process_pid()
}

pub(crate) fn check_process_pid() -> Result<()> {
    let pid = std::process::id();
    let owner = match PROCESS.load(Ordering::Relaxed) {
        0 => PROCESS
            .compare_exchange(0, pid, Ordering::Relaxed, Ordering::Relaxed)
            .unwrap_or_else(|owner| owner),
        owner => owner,
    };
    if owner != 0 && owner != pid {
        return Err(Error::Invalid("CUDA residency cannot be used after fork"));
    }
    Ok(())
}

/// Excludes capture entry on this device. Lock order: gate, device table, fences,
/// region waits. Hold it across short driver calls, never across a GPU wait or a callback.
pub(crate) struct Gate {
    device: &'static Device,
    _held: MutexGuard<'static, ()>,
}

impl Gate {
    pub(crate) fn not_capturing(&self) -> Result<()> {
        if self.device.captures.load(Ordering::Acquire) != 0 {
            return Err(Error::CaptureActive);
        }
        Ok(())
    }

    pub(crate) fn epoch(&self) -> u64 {
        self.device.epoch()
    }


    /// Keeps capture out while this thread waits on the GPU with the gate released.
    pub(crate) fn hold(&self) -> Result<ProducerGuard> {
        self.not_capturing()?;
        self.device.guard(&self.device.producers)
    }
}

pub(crate) fn gate(ordinal: i32) -> Result<Gate> {
    let device = gpu(ordinal)?;
    let held = device.gate.lock().map_err(|_| Error::Poisoned("device gate mutex".into()))?;
    Ok(Gate { device, _held: held })
}

/// Exclude driver work on this device while a capture runs, even before it is open.
///
/// Rule 2 (`design/liveness.md` §2, `cr-364`): if this very thread already holds a producer,
/// replay, or retirement guard, fail immediately with a deadlock error instead of waiting.
/// Otherwise wait for other threads' active guards to finish (no magic 2 s timeout that fails
/// the run mid-fill or mid-synchronize; callers propagate capture refusal as an error).
pub fn enter_capture(device: i32) -> Result<GlobalCaptureGuard> {
    let gpu = gpu(device)?;
    let me = std::thread::current().id();
    gpu.entering.fetch_add(1, Ordering::Relaxed);
    std::sync::atomic::fence(Ordering::SeqCst);
    let entered = (|| loop {
        source::stop(device)?;
        // Read before the counts: a holder letting go after them moves it.
        let seen = gpu.drains();
        {
            let gate = gate(device)?;
            let state = gate.device;
            let producers = state.producers.load(Ordering::Acquire);
            let replays = state.replays.load(Ordering::Acquire);
            let retirements = state.retirements.load(Ordering::Acquire);
            if producers == 0 && replays == 0 && retirements == 0 {
                state.activity_epoch.fetch_add(1, Ordering::AcqRel);
                return state.guard(&state.captures);
            }
            // Rule 2: self-held guard is an immediate deadlock.
            if state
                .holder_threads
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .contains(&me)
            {
                return Err(if producers != 0 {
                    Error::Invalid("deadlock: current thread holds a native producer guard during CUDA graph capture")
                } else {
                    Error::CaptureActive
                });
            }
        }
        let drains = gpu.drains.lock().unwrap_or_else(|error| error.into_inner());
        drop(gpu.drained.wait_while(drains, |drains| *drains == seen));
    })();
    gpu.entering.fetch_sub(1, Ordering::Relaxed);
    entered
}

/// Bound a user callback's host interval. Only actual working alloc/free invalidates a
/// measurement; CPU-only callbacks add no failure and this guard performs no CUDA work.
pub fn enter_external_callback(device: i32) -> Result<GlobalCaptureGuard> {
    let state = gpu(device)?;
    state.guard(&state.external_callbacks)
}

/// A resident graph launch. Its retained Pins and pool references, not this host guard,
/// own its device dependencies, so reclaim continues beside it. Only capture entry waits.
pub fn enter_replay(device: i32) -> Result<GlobalCaptureGuard> {
    let gate = gate(device)?;
    gate.not_capturing()?;
    gate.device.activity_epoch.fetch_add(1, Ordering::AcqRel);
    gate.device.guard(&gate.device.replays)
}

pub fn is_capturing(device: i32) -> Result<bool> {
    Ok(gpu(device)?.captures.load(Ordering::Acquire) != 0)
}

/// Capture entry waits for a final owner's destruction, without this thread holding the
/// gate that destruction may need. Replay and recovery continue beside it.
pub(crate) fn enter_retirement(device: i32) -> Result<GlobalCaptureGuard> {
    let gate = gate(device)?;
    gate.not_capturing()?;
    gate.device.guard(&gate.device.retirements)
}

pub struct GlobalCaptureGuard {
    count: &'static AtomicUsize,
    device: &'static Device,
    pid: u32,
    tracked_thread: Option<std::thread::ThreadId>,
}

impl GlobalCaptureGuard {
    /// Detach the submitting thread's ID from `holder_threads` when transferring ownership of a
    /// live `ProducerGuard` to a background completion/retirement worker (`FillSession::seal`).
    ///
    /// Keeps `self.count` (`producers`) incremented until the worker retires the guard, while
    /// ensuring the original submitting thread can wait cleanly in [`enter_capture`] instead of
    /// triggering a false Rule-2 self-deadlock error (`cr-373`).
    pub(crate) fn detach_holder_thread(&mut self) {
        if self.pid == std::process::id() {
            if let Some(tid) = self.tracked_thread.take() {
                let mut threads = self
                    .device
                    .holder_threads
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if let Some(pos) = threads.iter().position(|id| *id == tid) {
                    threads.swap_remove(pos);
                }
            }
        }
    }
}

impl Drop for GlobalCaptureGuard {
    fn drop(&mut self) {
        if self.pid == std::process::id() {
            if let Some(tid) = self.tracked_thread {
                let mut threads = self
                    .device
                    .holder_threads
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if let Some(pos) = threads.iter().position(|id| *id == tid) {
                    threads.swap_remove(pos);
                }
            }
            if decrement(self.count) == 0 {
                self.device.let_go(self.count);
            }
        }
    }
}

/// Own the right to submit native producer work outside actual CUDA capture.
/// The caller retains this lease until every producer has checked completion; uncertain
/// completion retains the lease along with the actual Fill/source owners. Graph replay
/// is unaffected because its dependencies have separate physical pins.
pub fn enter_producer(device: i32) -> Result<ProducerGuard> {
    gate(device)?.hold()
}

pub type ProducerGuard = GlobalCaptureGuard;

pub(crate) fn poison(state: &mut State, error: Error) -> Error {
    state.poison = Some(error.to_string());
    for entry in state.entries.values() {
        entry.uses.notify_poisoned();
    }
    error
}

type RetiredUnmapped = (u64, u64, usize, Option<(u64, usize)>);

fn collect_retired_unmapped(state: &State) -> Vec<RetiredUnmapped> {
    state
        .entries
        .iter()
        .filter(|(_, entry)| {
            entry.handle.is_none()
                && entry.uses.pins() == 0
                && entry.uses.state() == Contents::Retired
        })
        .map(|(id, entry)| (*id, entry.ptr, entry.bytes, entry.packed))
        .collect()
}

/// A stable reservation. Dropping Runtime's views leaves this region's physical cache intact.
pub struct Region {
    gpu: &'static Device,
    pid: u32,
    id: u64,
    ptr: u64,
    bytes: usize,
    rounded: usize,
    uses: Arc<Uses>,
    source: Arc<dyn Source>,
}

/// Final reservation ownership with no remaining public views or handles.
pub struct RetiredRegion {
    _region: Region,
}

impl Region {
    /// Never-reused process/core-wide reservation identity; independent of its VA.
    pub fn id(&self) -> u64 { self.id }

    // Caller holds the gate.
    fn retire_intent(&self) {
        self.uses.set(Contents::Retired);
    }

    pub fn retire(self) -> RetiredRegion {
        if self.pid == std::process::id() {
            // Frontends may call this while holding their GIL/owner lock, before
            // handing RetiredRegion to deferred cleanup. Never wait for the gate here;
            // the eventual Drop linearizes retirement.
            if let Ok(_gate) = self.gpu.gate.try_lock() {
                self.retire_intent();
            }
        }
        RetiredRegion { _region: self }
    }
    /// Refuse further use when a native integration cannot prove completion of its writers.
    /// The integration must also retain its actual Fill/source owners; this is not cleanup.
    pub fn poison(&self, detail: impl Into<String>) {
        if self.pid != std::process::id() {
            return;
        }
        {
            let mut state = self.gpu.state.lock().unwrap_or_else(|e| e.into_inner());
            state.poison.get_or_insert_with(|| detail.into());
            for entry in state.entries.values() {
                entry.uses.notify_poisoned();
            }
        }
        self.uses.notify_poisoned();
    }

    /// Stamp this region's last consumers. No driver call, gate or wait.
    /// Whatever the contents: an abandoned fill's copy runs on its declared stream all the same.
    fn stamp_consumers(&self, streams: &[u64]) -> Result<()> {
        if streams.is_empty() {
            return Err(Error::Invalid("release has no recordable consumer event"));
        }
        let mut fences = self.gpu.fences();
        let mut waits = self.uses.waits();
        for &stream in streams {
            fences.stamp(stream, &mut waits);
        }
        Ok(())
    }

    fn mark_unjoined(&self) {
        self.uses.unjoined.store(self.gpu.unjoined_mark(), Ordering::Release);
    }

    pub fn ptr(&self) -> u64 {
        self.ptr
    }
    pub fn len(&self) -> usize {
        self.bytes
    }
    pub fn is_empty(&self) -> bool {
        false
    }
    pub fn allocated_bytes(&self) -> usize {
        self.rounded
    }
    pub fn device(&self) -> i32 {
        self.gpu.ordinal
    }

    pub fn is_resident(&self) -> Result<bool> {
        Ok(self.gpu.lock()?
            .entries
            .get(&self.id)
            .expect("live region")
            .uses
            .state()
            == Contents::Ready)
    }

    /// Evict this region's physical VRAM pages if it is currently idle and unpinned, preserving
    /// its stable virtual address reservation and host-RAM `Source` while leaving all other
    /// regions on the device untouched. Returns physical bytes released.
    pub fn evict_idle(&self, wait_retired: bool) -> Result<usize> {
        reclaim::reclaim_regions(self.gpu.ordinal, &[self.id], wait_retired)
    }

    /// Release this region's pages now if nothing needs them: no pin, no contents, and every
    /// user known complete (a fill aborted after its writers were checked). `CaptureActive`
    /// during a capture; while an earlier release is unfenced they stay (false) for
    /// reclamation, which takes them before any Ready page.
    pub fn release_unready(&self) -> Result<bool> {
        let gate = gate(self.gpu.ordinal)?;
        gate.not_capturing()?;
        let mut state = self.gpu.lock()?;
        self.gpu.poll_fences(&mut state)?;
        let Some(entry) = state.entries.get(&self.id) else {
            return Ok(false);
        };
        if entry.handle.is_none()
            || entry.uses.pins() != 0
            || !matches!(entry.uses.state(), Contents::Cold | Contents::Retired)
            || self.gpu.completion(&state, self.id) != Completion::Done
        {
            return Ok(false);
        }
        let _context = self.gpu.driver().enter()?;
        self.gpu.release_backing_counted(&mut state, self.id, &mut 0, None, 0)?;
        Ok(true)
    }

    /// Whether its bytes are on the card, as far as an atomic read can tell.
    pub fn holds_contents(&self) -> bool {
        matches!(self.uses.state(), Contents::Ready | Contents::Published | Contents::Loading)
    }

    /// Lock-free check whether this region currently holds an active pin AND ready GPU contents
    /// (`pins > 0 && contents == Contents::Ready`), guaranteeing its physical VRAM pages cannot
    /// be evicted while pinned.
    pub fn is_pinned_ready(&self) -> bool {
        self.uses.pins.load(Ordering::Acquire) > 0 && self.uses.state() == Contents::Ready
    }

    /// Mark whether this region's live GPU contents require [`Source::capture_before_evict`]
    /// before `varena` unmaps its physical pages (used by copy-on-write GPU-baked overlays).
    pub fn set_evict_capture_needed(&self, needed: bool) {
        self.uses.set_evict_capture(needed);
    }

    /// Lock-free check whether this region currently requires pre-eviction host capture.
    pub fn needs_evict_capture(&self) -> bool {
        self.uses.needs_evict_capture()
    }

    /// High: idle, it goes only once owner caches and peers were asked. Metadata only.
    pub fn set_high(&self, high: bool) -> Result<()> {
        self.gpu.lock()?.entries.get_mut(&self.id).expect("live region").high = high;
        self.gpu.any_high.fetch_or(high, Ordering::AcqRel);
        Ok(())
    }

    /// State a loop keeps across steps: once used in the loop it ranks as the loop's own.
    /// Metadata only.
    pub fn set_retained(&self) -> Result<()> {
        self.gpu.lock()?.entries.get_mut(&self.id).expect("live region").retained = true;
        Ok(())
    }

    /// This fill is not the region's first: it has been evicted and read back.
    pub fn refilled(&self) -> bool {
        self.uses.generation.load(Ordering::Acquire) > 1
    }

    /// Demand: anything idle may go to make room, in the one reclaim order.
    fn prepare(self: &Arc<Self>) -> Result<Preparation> {
        let protected = std::collections::BTreeSet::from([self.id]);
        let protect = reclaim::Protect {
            regions: Some(&protected), keep_phase: true, into: Some(self.id), outside: true, ..Default::default()
        };
        // A packed region needs only its pages not yet mapped by a resident neighbour.
        let need = {
            let state = self.gpu.lock()?;
            let entry = state.entries.get(&self.id).expect("live region");
            match (entry.handle, entry.packed, entry.content_sha) {
                (None, _, Some(sha)) if self.gpu.chunk_slabs.contains(&sha, self.rounded) => 0,
                (None, Some(at), _) => state.packs.missing(at, self.rounded),
                _ => self.rounded,
            }
        };
        let result = (|| loop {
            let prepared = reclaim::acquire(self.gpu.ordinal, need, reclaim::Wait::Yes, protect, || {
                let gate = gate(self.gpu.ordinal)?;
                let mut state = self.gpu.lock()?;
                self.prepare_locked(&gate, &mut state, false)
            })?;
            match prepared {
                Some(prepared) => return Ok(prepared),
                None => reclaim::settle(self)?,
            }
        })();
        // `Busy` is a fill already running, which `use_on` waits for: nothing was refused.
        if result.as_ref().is_err_and(|error| !matches!(error, Error::Busy)) {
            let _ = working::invalidate_current_phase(self.gpu.ordinal, "weight_admission_error");
        }
        result
    }

    /// If this region aliases a content-addressed [`chunk_slab::PhysicalVmmSlab`] that a peer
    /// region is currently filling (`SlabFillState::Filling`), drop `self.gpu` and wait until
    /// that fill commits (`Ready`) or aborts (`Empty`).
    ///
    /// Returns `true` when `use_on` should retry `prepare_on` (we waited for a `Filling`
    /// transition, or the slab transitioned to `Ready` right before we checked), and `false` if
    /// `Error::Busy` came from an unrelated cause (e.g. an active pin or an `Empty` slab).
    fn wait_shared_slab_fill(&self) -> bool {
        let slab = {
            let Ok(state) = self.gpu.lock() else {
                return false;
            };
            let Some(entry) = state.entries.get(&self.id) else {
                return false;
            };
            if entry.uses.state() != Contents::Cold || entry.uses.pins() != 0 {
                return false;
            }
            entry.shared_slab.clone().or_else(|| {
                entry
                    .content_sha
                    .and_then(|sha| self.gpu.chunk_slabs.peek(&sha, self.rounded))
            })
        };
        let Some(slab) = slab else {
            return false;
        };
        slab.wait_while_filling() || slab.is_ready()
    }

    /// Pin this Region for `consumer`, which orders its next work behind the bytes, calling its
    /// Source if they are absent. The one way a use gets them.
    ///
    /// # Safety
    /// `consumer` is live in this primary context and reads nothing before this returns.
    #[allow(unsafe_code)]
    pub unsafe fn use_on(self: &Arc<Self>, consumer: u64) -> Result<Pin> {
        self.gpu.validate_stream(consumer)?;
        let pin = loop {
            let seq_before = self.uses.fill_seq();
            // SAFETY: this method's own contract.
            match unsafe { self.prepare_on(consumer) } {
                Ok(async_fill::StreamPreparation::Ready(pin) | async_fill::StreamPreparation::Ordered(pin)) => break pin,
                Ok(async_fill::StreamPreparation::Fill(fill)) => {
                    if self.source.reads() {
                        source::yield_to(self);
                    }
                    // The worker takes up what comes next while this thread reads: asked only after the
                    // read, it lost the race to this thread's next use every time.
                    let _ = source::after_use(self);
                    break self.source.fill(fill, Some(consumer))?
                        .ok_or(Error::Invalid("a Source returned no pin to its consumer"))?;
                }
                Err(Error::Busy)
                    if self.uses.wait_for_fill_settlement(seq_before)
                        || source::wait_for(self)
                        || self.wait_shared_slab_fill() => {}
                Err(error) => return Err(error),
            }
        };
        let _ = source::after_use(self); // Only ever a guess: its failure is not this use's.
        Ok(pin)
    }

    /// Pin this region for a declarative [`PhaseGuard`] on `stream`.
    #[allow(unsafe_code)]
    pub(crate) fn pin_for_phase(self: &Arc<Self>, stream: u64) -> Result<Pin> {
        // SAFETY: `PhaseGuard` scopes region pinning to the active device's primary CUDA context
        // and returns the `BlockPin` strictly before any consumer reads may be enqueued.
        unsafe { self.use_on(stream) }
    }

    /// A fill ahead of demand on the caller's thread, pinned for `consumer`, if the rule the fill
    /// worker follows allows it (`prepare_ahead`, `reclaim::prefetch_room`): for a Source that
    /// needs its caller (a derive), which the worker never runs. None declines without IO: no
    /// room by the rule, a fill already present or running, or a capture in progress (cr-330).
    ///
    /// # Safety
    /// `consumer` is live in this primary context and reads nothing before this returns.
    #[allow(unsafe_code)]
    pub unsafe fn use_ahead(self: &Arc<Self>, consumer: u64) -> Result<Option<Pin>> {
        self.gpu.validate_stream(consumer)?;
        let hold = match enter_producer(self.device()) {
            Ok(hold) => hold,
            Err(Error::CaptureActive) => return Ok(None),
            Err(error) => return Err(error),
        };
        let Some(fill) = self.prepare_ahead(false)? else { return Ok(None) };
        let pin = self.source.fill(fill, Some(consumer));
        drop(hold);
        pin
    }

    /// Opportunistically pre-upload this region into already-free VRAM on a background copy stream
    /// without evicting any active pages and without blocking if a CUDA graph capture is active.
    ///
    /// Returns `Ok(true)` if the region is now resident (already resident, deduplicated via
    /// [`chunk_slab::ChunkSlabPool`], or freshly pre-uploaded into free room while maintaining at
    /// least `min_free_margin_bytes` of free VRAM headroom), or `Ok(false)` if declined due to
    /// tight VRAM, active capture, or concurrent fill.
    #[allow(unsafe_code)]
    pub fn preupload_if_free(self: &Arc<Self>, min_free_margin_bytes: usize) -> Result<bool> {
        if self.holds_contents() {
            return Ok(true);
        }
        let hold = match enter_producer(self.device()) {
            Ok(hold) => hold,
            Err(Error::CaptureActive) => return Ok(false),
            Err(error) => return Err(error),
        };
        // Check VRAM headroom before mapping unless this region can zero-copy alias an already-live
        // content-addressed physical slab (which consumes 0 extra bytes of VRAM!).
        let dedup_hit = {
            let state = self.gpu.lock()?;
            let entry = state.entries.get(&self.id).expect("live region");
            entry
                .content_sha
                .is_some_and(|sha| self.gpu.chunk_slabs.contains(&sha, self.rounded))
        };
        if !dedup_hit {
            let _ctx = self.gpu.driver().enter()?;
            let free = self.gpu.sample()?;
            let cap_headroom = self.gpu.headroom();
            let effective_free = free.min(cap_headroom);
            let required = self.rounded.saturating_add(min_free_margin_bytes);
            if effective_free < required {
                return Ok(false);
            }
        }
        let Some(fill) = self.prepare_ahead(true)? else {
            return Ok(self.holds_contents());
        };
        let filled = self.source.fill(fill, None);
        drop(hold);
        match filled {
            Ok(maybe_pin) => {
                if let Some(pin) = maybe_pin {
                    // SAFETY: `source.fill(fill, None)` returned a freshly committed pin whose
                    // contents were never handed to a GPU consumer (matching `prepare_ahead`).
                    // Releasing via `into_completed_region` avoids `Pin::drop -> mark_unjoined`
                    // and prevents a spurious `cuCtxSynchronize()` on later eviction.
                    drop(unsafe { pin.into_completed_region() });
                }
                Ok(true)
            }
            Err(Error::Poisoned(reason)) => Err(Error::Poisoned(reason)),
            Err(_) => Ok(false),
        }
    }

    /// A fill ahead of demand, if the rule allows (`reclaim::prefetch_room`). A wrong guess costs
    /// a read, never a refusal: None declines without IO or waiting.
    #[allow(unsafe_code)]
    fn prepare_ahead(self: &Arc<Self>, free_only: bool) -> Result<Option<Fill>> {
        let (device, arena) = (self.device(), self.gpu);
        let missing = {
            let gate = gate(device)?;
            if gate.not_capturing().is_err() {
                return Ok(None);
            }
            let mut state = arena.lock()?;
            arena.poll_fences(&mut state)?;
            let entry = state.entries.get(&self.id).expect("live region");
            if entry.uses.state() != Contents::Cold || entry.uses.pins() != 0
                || (entry.handle.is_some() && arena.completion(&state, self.id) != Completion::Done)
            {
                return Ok(None);
            }
            match (entry.handle, entry.packed, entry.content_sha) {
                (None, _, Some(sha)) if arena.chunk_slabs.contains(&sha, self.rounded) => 0,
                (None, Some(at), _) => state.packs.missing(at, self.rounded),
                (None, None, _) => self.rounded,
                (Some(_), _, _) => 0,
            }
        };
        if !reclaim::prefetch_room(device, missing, &std::collections::BTreeSet::from([self.id]), free_only)? {
            arena.drain_spare();
            working::prefetch_declined(device)?;
            return Ok(None);
        }
        let gate = gate(device)?;
        let mut state = arena.lock()?;
        let fill = match self.prepare_locked(&gate, &mut state, true) {
            Ok(Some(Preparation::Fill(fill))) => fill,
            Ok(Some(Preparation::Resident(pin))) => {
                arena.drain_spare_locked(&gate, &mut state);
                drop(state);
                drop(gate);
                // SAFETY: this temporary pin was never handed to a consumer.
                drop(unsafe { pin.into_completed_region() });
                return Ok(None);
            }
            Ok(None) => {
                arena.drain_spare_locked(&gate, &mut state);
                return Ok(None);
            }
            Err(failure) if failure.is_oom() => {
                arena.drain_spare_locked(&gate, &mut state);
                return Ok(None);
            }
            Err(failure) => {
                arena.drain_spare_locked(&gate, &mut state);
                return match Error::from(failure) {
                    Error::Busy | Error::CaptureActive => Ok(None),
                    // Ambiguous device faults retain tracked mappings in the poisoned arena.
                    error => Err(error),
                };
            }
        };
        arena.drain_spare_locked(&gate, &mut state);
        drop(state);
        drop(gate);
        working::prefetch_admitted(device)?;
        Ok(Some(fill))
    }

    /// One attempt, with no reclaim. None: this region's own earlier users have not completed.
    fn prepare_locked(
        self: &Arc<Self>,
        gate: &Gate,
        state: &mut State,
        prefetched: bool,
    ) -> AllocationResult<Option<Preparation>> {
        let entry = state.entries.get(&self.id).expect("live region");
        if matches!(entry.uses.state(), Contents::Loading | Contents::Published) {
            return Err(Error::Busy.into());
        }
        if entry.uses.state() == Contents::Ready {
            state.hits = state.hits.saturating_add(1);
            state.used(self.id, self.gpu.next_use());
            return Ok(Some(Preparation::Resident(self.pin_locked(state)?)));
        }
        // A failed fill can leave escaped foreign storage. It owns these bytes until destruction.
        if entry.uses.pins() != 0 {
            return Err(Error::Busy.into());
        }
        gate.not_capturing()?;
        let _context = self.gpu.driver().enter()?;
        let mut claimed_slab: Option<Arc<chunk_slab::PhysicalVmmSlab<u64>>> = None;
        if entry.handle.is_none() && let Some(at) = entry.packed {
            match state.packs.back(self.gpu, at, self.rounded) {
                Ok(()) => state.entries.get_mut(&self.id).expect("live region").handle = Some(PACKED),
                Err(failure) if failure.is_oom() => return Err(failure),
                Err(failure) => return Err(poison(state, failure.into()).into()),
            }
        } else if entry.handle.is_none() && let Some(sha) = entry.content_sha {
            let gpu_ref = self.gpu;
            let acq = match self.gpu.chunk_slabs.get_or_try_create(
                sha,
                self.rounded,
                || self.gpu.create(self.rounded),
                move |handle, sz| {
                    if let Ok(_ctx) = gpu_ref.driver().enter()
                        && gpu_ref.driver().release(handle).is_ok()
                    {
                        gpu_ref.pages.fetch_sub(sz, Ordering::AcqRel);
                        gpu_ref.released.fetch_add(sz as u64, Ordering::AcqRel);
                    }
                },
            ) {
                Ok(acq) => acq,
                Err(failure) if failure.is_oom() => return Err(failure),
                Err(failure) => return Err(poison(state, failure.into()).into()),
            };
            let handle = acq.slab.handle();
            let slab_arc = Arc::clone(&acq.slab);
            {
                let entry = state.entries.get_mut(&self.id).expect("live region");
                entry.handle = Some(handle);
                entry.shared_slab = Some(acq.slab);
            }
            if let Err(error) = self.gpu.driver().map(self.ptr, self.rounded, handle) {
                return Err(poison(state, error).into());
            }
            match slab_arc.try_begin_fill() {
                chunk_slab::SlabFillClaim::AlreadyReady => {
                    let filled = self.gpu.clock.load(Ordering::Relaxed);
                    let entry = state.entries.get_mut(&self.id).expect("live region");
                    entry.prefetched = prefetched;
                    entry.filled = filled;
                    self.uses.set(Contents::Ready);
                    state.hits = state.hits.saturating_add(1);
                    if !prefetched {
                        state.used(self.id, self.gpu.next_use());
                    }
                    return Ok(Some(Preparation::Resident(self.pin_locked(state)?)));
                }
                chunk_slab::SlabFillClaim::Busy => {
                    // Another region currently holds exclusive write ownership of this physical
                    // slab. Never issue a concurrent H2D fill onto the same VRAM pages.
                    return Err(Error::Busy.into());
                }
                chunk_slab::SlabFillClaim::Claimed => {
                    claimed_slab = Some(slab_arc);
                }
            }
        } else if entry.handle.is_none() {
            let handle = match self.gpu.create(self.rounded) {
                Ok(handle) => handle,
                Err(failure) if failure.is_oom() => return Err(failure),
                Err(failure) => return Err(poison(state, failure.into()).into()),
            };
            // Record custody before map. Even an ambiguous map failure keeps both handle and VA.
            state.entries.get_mut(&self.id).expect("live region").handle = Some(handle);
            if let Err(error) = self.gpu.driver().map(self.ptr, self.rounded, handle) {
                return Err(poison(state, error).into());
            }
        } else {
            // An abandoned external fill may still have queued writes.
            self.gpu.poll_fences(state)?;
            if self.gpu.completion(state, self.id) != Completion::Done {
                return Ok(None);
            }
            if let Some(slab_arc) = state.entries.get(&self.id).and_then(|e| e.shared_slab.clone()) {
                match slab_arc.try_begin_fill() {
                    chunk_slab::SlabFillClaim::AlreadyReady => {
                        let filled = self.gpu.clock.load(Ordering::Relaxed);
                        let entry = state.entries.get_mut(&self.id).expect("live region");
                        entry.prefetched = prefetched;
                        entry.filled = filled;
                        self.uses.set(Contents::Ready);
                        state.hits = state.hits.saturating_add(1);
                        if !prefetched {
                            state.used(self.id, self.gpu.next_use());
                        }
                        return Ok(Some(Preparation::Resident(self.pin_locked(state)?)));
                    }
                    chunk_slab::SlabFillClaim::Busy => {
                        return Err(Error::Busy.into());
                    }
                    chunk_slab::SlabFillClaim::Claimed => {
                        claimed_slab = Some(slab_arc);
                    }
                }
            }
        }
        let gen_res = self.uses.generation.try_update(Ordering::AcqRel, Ordering::Acquire,
            |generation| generation.checked_add(1));
        if gen_res.is_err() {
            if let Some(slab) = claimed_slab {
                slab.abort_fill();
            }
            return Err(Error::Invalid("fill generation overflow").into());
        }
        let sub_lock = self.uses.submission.lock();
        let Ok(mut sub) = sub_lock else {
            if let Some(slab) = claimed_slab {
                slab.abort_fill();
            }
            return Err(Error::Poisoned("fill submission mutex".into()).into());
        };
        *sub = None;
        drop(sub);
        if !prefetched {
            state.used(self.id, self.gpu.next_use());
        }
        let pin = match self.pin_locked(state) {
            Ok(pin) => pin,
            Err(err) => {
                if let Some(slab) = claimed_slab {
                    slab.abort_fill();
                }
                return Err(err.into());
            }
        };
        let filled = self.gpu.clock.load(Ordering::Relaxed);
        let entry = state.entries.get_mut(&self.id).expect("live region");
        entry.prefetched = prefetched;
        entry.filled = filled;
        self.uses.set(Contents::Loading);
        Ok(Some(Preparation::Fill(Fill { pin: Some(pin), slab_fill: claimed_slab })))
    }

    /// Borrow ready contents without creating a fill or doing device work.
    pub fn pin(self: &Arc<Self>) -> Result<Pin> {
        self.try_pin()?.ok_or(Error::Invalid("region is not ready"))
    }

    /// Atomically borrow ready contents, or report a miss without mapping or filling.
    /// Fork, poison and ownership errors remain failures, never residency misses.
    pub fn try_pin(self: &Arc<Self>) -> Result<Option<Pin>> {
        let mut state = self.gpu.lock()?;
        let entry = state.entries.get(&self.id).expect("live region");
        if entry.uses.state() != Contents::Ready {
            return Ok(None);
        }
        state.used(self.id, self.gpu.next_use());
        self.pin_locked(&mut state).map(Some)
    }

    /// `try_pin` that is no use: its place in the reclaim order stays where its last use left it.
    /// Another Region copying its bytes (TensorFS's content-addressed fill) is not a use of it.
    pub fn try_pin_unused(self: &Arc<Self>) -> Result<Option<Pin>> {
        let mut state = self.gpu.lock()?;
        let entry = state.entries.get(&self.id).expect("live region");
        if entry.uses.state() != Contents::Ready {
            return Ok(None);
        }
        let prefetched = entry.prefetched;
        let pin = self.pin_locked(&mut state)?;
        state.entries.get_mut(&self.id).expect("live region").prefetched = prefetched;
        Ok(Some(pin))
    }

    fn pin_locked(self: &Arc<Self>, state: &mut State) -> Result<Pin> {
        let entry = state.entries.get_mut(&self.id).expect("live region");
        entry
            .uses
            .pins
            .try_update(Ordering::AcqRel, Ordering::Acquire, |value| {
                value.checked_add(1)
            })
            .map_err(|_| Error::Invalid("pin count overflow"))
            .map(|prior| if prior == 0 { self.gpu.held.fetch_add(self.rounded, Ordering::AcqRel); })?;
        entry.prefetched = false;
        Ok(Pin {
            region: Some(Arc::clone(self)),
            submission: None,
        })
    }
}

pub(crate) enum Preparation {
    Resident(Pin),
    Fill(Fill),
}

/// Exclusive initialization of a mapped region. Uncommitted contents are never published.
pub struct Fill {
    pin: Option<Pin>,
    /// Exclusive write-ownership lease on a shared content-addressed slab (`Empty -> Filling`),
    /// released to `Ready` on commit or back to `Empty` on abort/drop.
    slab_fill: Option<Arc<chunk_slab::PhysicalVmmSlab<u64>>>,
}

impl Fill {
    fn region(&self) -> &Region {
        self.pin.as_ref().expect("uncommitted fill").region()
    }
    pub fn ptr(&self) -> u64 {
        self.region().ptr
    }
    pub fn len(&self) -> usize {
        self.region().bytes
    }
    pub fn is_empty(&self) -> bool {
        false
    }
    pub fn device(&self) -> i32 {
        self.region().device()
    }
    /// The Region this fills.
    pub fn target(&self) -> &Arc<Region> {
        self.pin.as_ref().expect("uncommitted fill").region()
    }

    /// Retain the in-flight mapping for a foreign fill tensor, including escaped failed-fill views.
    pub fn pin(&self) -> Result<Pin> {
        self.pin.as_ref().expect("uncommitted fill").try_clone()
    }

    /// Publish a fill performed through the raw pointer by a native integration.
    ///
    /// # Safety
    /// Every logical byte must have been initialized in this arena's primary CUDA context, and
    /// no writer may continue submitting work after this call. No pointer/view may escape the fill
    /// without retaining the returned Pin. Completion is joined here before publishing.
    #[allow(unsafe_code)]
    pub unsafe fn commit_external(self) -> Result<Pin> {
        self.finish(true)
    }

    /// Publish a native producer whose checked completion already joined every writer.
    ///
    /// # Safety
    /// Every logical byte must be initialized, including padding. Completion of every
    /// producer stream must be proven, and no writer may submit more work. Retain all
    /// source/staging/destination owners until that proof. Unlike `commit_external`, this
    /// does not join unrelated work in the context. It does not change consumer lifetime
    /// or the conservative reclamation fence for foreign storage aliases.
    #[allow(unsafe_code)]
    pub unsafe fn commit_completed(self) -> Result<Pin> {
        self.finish(false)
    }

    fn finish(mut self, join: bool) -> Result<Pin> {
        let region = self.region();
        if join {
            reclaim::join(region.gpu)?;
        }
        let gate = gate(region.gpu.ordinal)?;
        gate.not_capturing()?;
        let mut state = region.gpu.lock()?;
        let entry = state.entries.get_mut(&region.id).expect("fill owns region");
        if let Some(slab) = self.slab_fill.take() {
            slab.mark_ready();
        } else if let Some(slab) = &entry.shared_slab {
            slab.mark_ready();
        }
        entry.uses.set(Contents::Ready);
        let bytes = entry.bytes as u64;
        state.fills = state.fills.saturating_add(1);
        state.filled_bytes = state.filled_bytes.saturating_add(bytes);
        drop(state);
        drop(gate);
        Ok(self.pin.take().expect("committed fill"))
    }
}

impl Fill {
    /// Abort a fill whose writers are all checked complete: the pages hold no contents, and
    /// `Region::release_unready` may release them at once instead of after a context join.
    ///
    /// # Safety
    /// Every write through this fill's mapping completed in this device's primary context and
    /// nothing submits through it again. An escaped view keeps its own Pin.
    #[allow(unsafe_code)]
    pub unsafe fn abort_completed(mut self) -> Arc<Region> {
        if let Some(slab) = self.slab_fill.take() {
            slab.abort_fill();
        }
        let pin = self.pin.take().expect("uncommitted fill");
        // Release the fill's own pin while `Contents::Loading` still excludes reclaim, then
        // atomically publish `Cold` and wake any threads waiting on `fill_done` so waiters
        // observe `pins == 0` immediately upon waking.
        // SAFETY: the caller proved every writer complete; unpublished contents have no reader.
        let region = unsafe { pin.into_completed_region() };
        if region.pid == std::process::id() {
            region.uses.set(Contents::Cold);
        }
        region
    }

    /// Abort, handing back the fill's own pin to release with what its owner knows of its writers.
    pub fn abandon(mut self) -> Pin {
        if let Some(slab) = self.slab_fill.take() {
            slab.abort_fill();
        }
        let pin = self.pin.take().expect("uncommitted fill");
        if pin.region().pid == std::process::id() {
            pin.region().uses.set(Contents::Cold);
        }
        pin
    }

    /// Abort without waiting, returning reservation ownership for deferred final teardown.
    pub fn into_unpinned_region(mut self) -> Arc<Region> {
        if let Some(slab) = self.slab_fill.take() {
            slab.abort_fill();
        }
        let pin = self.pin.take().expect("uncommitted fill");
        // Unpin while `Contents::Loading` still excludes reclaim, then publish `Cold` and wake waiters.
        let region = pin.into_unpinned_region();
        if region.pid == std::process::id() {
            region.uses.set(Contents::Cold);
        }
        region
    }
}

impl Drop for Fill {
    fn drop(&mut self) {
        if let Some(slab) = self.slab_fill.take() {
            slab.abort_fill();
        }
        if let Some(pin) = self.pin.take() {
            let region = Arc::clone(pin.region());
            // Release the fill's own pin while `Contents::Loading` still shields the mapping from
            // eviction, then publish `Cold` and wake waiters so they observe `pins == 0`.
            drop(pin);
            if region.pid == std::process::id() {
                region.uses.set(Contents::Cold);
            }
        }
    }
}

/// Physical pin + reservation ownership. The deleter of foreign storage must own this value.
pub struct Pin {
    region: Option<Arc<Region>>,
    submission: Option<Arc<async_fill::Control>>,
}

impl Pin {
    pub fn ptr(&self) -> u64 {
        self.region().ptr
    }
    pub fn len(&self) -> usize {
        self.region().bytes
    }
    pub fn is_empty(&self) -> bool {
        false
    }
    pub fn device(&self) -> i32 {
        self.region().device()
    }
    pub fn region(&self) -> &Arc<Region> {
        self.region.as_ref().expect("live pin")
    }

    /// Release this pin via fenced stream tracking (or unjoined fallback when `stream == 0`).
    #[allow(unsafe_code)]
    pub(crate) fn release_fenced(self, stream: u64) -> Arc<Region> {
        if stream == 0 {
            self.into_unpinned_region()
        } else {
            // SAFETY: `BlockPin` is `!Send` and lexically scoped; dropping it closes submission on
            // `stream` for this use, so stamping `stream` fences reclamation safely.
            unsafe { self.into_fenced_region(&[stream]) }
        }
    }

    /// Synchronously copy `dst.len()` bytes from this pinned region's GPU memory into `dst`
    /// on `stream` (waiting only on `stream`, never joining the entire CUDA context).
    ///
    /// Safe because `&self` guarantees physical GPU pages remain mapped and resident across the
    /// entire D2H transfer and stream synchronization.
    #[allow(unsafe_code)]
    pub fn copy_to_host_on_stream(&self, dst: &mut [u8], stream: u64) -> Result<()> {
        if dst.len() > self.len() {
            return Err(Error::Invalid(
                "copy_to_host_on_stream destination exceeds region length",
            ));
        }
        if dst.is_empty() {
            return Ok(());
        }
        // SAFETY: `self` pins `[self.ptr() .. self.ptr() + self.len())` resident and `dst.len() <= self.len()`.
        unsafe {
            self.region()
                .gpu
                .driver()
                .copy_to_host_on_stream(dst, self.ptr(), stream)
        }
    }

    pub(crate) fn region_id(&self) -> u64 {
        self.region().id
    }

    /// Run `Source::capture_before_evict` while holding this pin (`tfs-313` / TV-5).
    ///
    /// On `Ok(())`, clears the pending capture flag and releases the pin as completed under the
    /// trait's documented synchronization contract. On `Err`, preserves `evict_capture_needed` so
    /// the region stays resident (leaving reclaim to pick another victim) and drops the pin safely
    /// via `Pin::drop` (marking unjoined).
    #[allow(unsafe_code)]
    pub(crate) fn run_evict_capture(self) -> Result<()> {
        match self.region().source.capture_before_evict(&self) {
            Ok(()) => {
                self.region().uses.set_evict_capture(false);
                // SAFETY: `Source::capture_before_evict`'s documented contract requires all GPU
                // D2H reads of `self` to have completed on the host before returning `Ok(())`.
                drop(unsafe { self.into_completed_region() });
                Ok(())
            }
            Err(err) => {
                // Keep `evict_capture_needed == true` so the region stays resident; `self` drops
                // via `Pin::drop`, marking unjoined and unpinning safely.
                Err(err)
            }
        }
    }

    /// Release an unused temporary pin (never submitted to GPU) without marking `unjoined`.
    #[allow(unsafe_code)]
    pub(crate) fn release_unused(self) {
        // SAFETY: caller never handed this pin's address to any GPU stream or kernel.
        drop(unsafe { self.into_completed_region() });
    }

    pub fn try_clone(&self) -> Result<Self> {
        let mut state = self.region().gpu.lock()?;
        let mut pin = self.region().pin_locked(&mut state)?;
        pin.submission = self.submission.clone();
        Ok(pin)
    }

    /// End physical ownership immediately, retaining the actual VA owner for deferred drop.
    /// Reclamation still joins queued GPU readers before unmapping the now-unpinned pages.
    pub fn into_unpinned_region(mut self) -> Arc<Region> {
        let region = self.region.take().expect("live pin");
        if region.pid == std::process::id() {
            region.mark_unjoined();
            region.unpinned();
        }
        region
    }

    /// End this physical use after native checked completion, retaining the reservation.
    ///
    /// # Safety
    /// Every producer and consumer using this pin must have completed in this device's
    /// primary context. The caller must own and successfully join the last-consumer event
    /// (including side streams) before calling, and prevent further submissions through
    /// this pin. Every escaped pointer/view must retain a separate live Pin; no alias may
    /// rely on the consumed Pin. A failed or uncertain event wait cannot use this method.
    /// Other ordinary pin releases still force a context fence before reuse or unmapping.
    #[allow(unsafe_code)]
    pub unsafe fn into_completed_region(mut self) -> Arc<Region> {
        let region = self.region.take().expect("live pin");
        if region.pid == std::process::id() {
            region.unpinned();
        }
        region
    }

    /// End this use after stamping each last-consumer stream. Reclaim then waits on those
    /// streams' fences, never the context. With no stream, this is `into_unpinned_region`.
    /// No driver call or wait, so storage deleters may call it.
    ///
    /// # Safety
    /// Every consumer of this pin, including escaped aliases sharing it, submitted all of its
    /// work to these streams (or joined it into one of them) and submits nothing after this
    /// call. Each stream is live and belongs to this device's primary context.
    #[allow(unsafe_code)]
    pub unsafe fn into_fenced_region(mut self, streams: &[u64]) -> Arc<Region> {
        let region = self.region.take().expect("live pin");
        if region.pid == std::process::id() {
            if region.stamp_consumers(streams).is_err() {
                region.mark_unjoined();
            }
            region.unpinned();
        }
        region
    }

    /// Record final consumers, retaining the exact physical Pin on any refusal.
    /// Unlike `into_fenced_region`, failure never selects a context-join fallback.
    /// A storage owner that cannot retry must transfer the returned Pin and its
    /// Source/service custody to explicit quarantine; it must not simply drop it.
    ///
    /// # Safety
    /// The caller has closed submission by every alias of this physical use.
    /// Every consumer is represented by a live stream in this device's primary
    /// context. No consumer may submit after this call, including after failure.
    #[allow(unsafe_code)]
    pub unsafe fn try_into_fenced_region(
        mut self,
        streams: &[u64],
    ) -> std::result::Result<Arc<Region>, (Self, Error)> {
        if self.region().pid != std::process::id() {
            return Err((self, Error::Invalid("physical Pin inherited after fork")));
        }
        let recorded = self.region().stamp_consumers(streams);
        if let Err(error) = recorded {
            return Err((self, error));
        }
        let region = self.region.take().expect("live pin");
        region.unpinned();
        Ok(region)
    }
}

impl Drop for Pin {
    fn drop(&mut self) {
        if let Some(region) = &self.region
            && region.pid == std::process::id()
        {
            region.mark_unjoined();
            region.unpinned();
        }
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        if self.pid != std::process::id() {
            return;
        }
        let Ok(gate) = gate(self.gpu.ordinal) else {
            return;
        };
        self.retire_intent();
        let Ok(mut state) = self.gpu.lock() else {
            return;
        };
        // Reclamation may already have retired this unowned VA while teardown was deferred.
        let Some(mapped) = state.entries.get(&self.id).map(|entry| entry.handle.is_some()) else {
            return;
        };
        // Destructors cannot block capture: under one, teardown is reclamation's.
        if gate.not_capturing().is_err() {
            return;
        }
        let Ok(_context) = self.gpu.driver().enter() else {
            return;
        };
        if mapped {
            // Its pages go now once its uses are done (that removes it too); still read, reclamation
            // takes them first. Left mapped, an edit chain's dropped retained state held 1-6 GiB
            // nothing owned until a demand ran short (var-035).
            if self.gpu.poll_fences(&mut state).is_ok() && self.gpu.completion(&state, self.id) == Completion::Done {
                let mut released = 0;
                let _ = self.gpu.release_backing_counted(&mut state, self.id, &mut released, None, 0);
            }
            return;
        }
        let Some(entry) = state.entries.get(&self.id) else {
            return;
        };
        let packed = entry.packed;
        let freed = match packed {
            Some((pack, _)) => state.packs.retire(self.gpu.driver(), pack),
            None => self.gpu.driver().free_address(self.ptr, self.rounded),
        };
        if let Err(error) = freed {
            poison(&mut state, error);
            return;
        }
        state.entries.remove(&self.id);
    }
}

/// Host-only cumulative physical-release observation. Wrap is handled conservatively by
/// request-local checked subtraction; queued owner actions never change this counter.
pub fn released_bytes(device: i32) -> Result<u64> {
    Ok(gpu(device)?.released.load(Ordering::Acquire))
}

pub(crate) fn reclaim_completed(device: i32, wanted: usize) -> Result<usize> {
    let mut completed = 0;
    reclaim::release(device, wanted, usize::MAX, reclaim::Wait::No, reclaim::Protect::default(),
        ReclaimReason::Allocator, &mut completed)?;
    Ok(completed)
}

/// What the machine's host memory had for an allocation it refused: `wanted` more bytes, `free`
/// under its `limit`, every executor's holdings counted and idle ones asked to give pages back.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostShort {
    pub wanted: u64,
    pub free: u64,
    pub limit: u64,
}

impl std::fmt::Display for HostShort {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let gib = |bytes: u64| bytes as f64 / f64::from(1u32 << 30);
        write!(
            f,
            "host memory has {:.1} GiB free under its {:.1} GiB limit for {:.1} GiB more, every executor's holdings \
             counted and idle ones asked to give pages back",
            gib(self.free), gib(self.limit), gib(self.wanted)
        )
    }
}

/// The machine's one host admission (`set_host_admit`): room for `bytes` more host memory this process
/// will pin, or what it lacked.
pub type HostAdmit = fn(u64) -> std::result::Result<(), HostShort>;

static HOST_ADMIT: OnceLock<HostAdmit> = OnceLock::new();

/// Set once by the frontend that keeps the machine's host ledger (tensorfs-py), before pinned host
/// memory is asked for. Without it, only the pin itself can refuse.
pub fn set_host_admit(admit: HostAdmit) {
    let _ = HOST_ADMIT.set(admit);
}

pub(crate) fn host_admit(bytes: u64) -> std::result::Result<(), HostShort> {
    HOST_ADMIT.get().map_or(Ok(()), |admit| admit(bytes))
}

/// Development only, for the fault suite: from the `n`th next cuMemCreate on `device`, `times`
/// of them fail as a physical out of memory would. `times` 0 clears it.
pub fn fail_create_after(device: i32, n: u64, times: u64) -> Result<()> {
    gpu(device)?.driver.get().ok_or(Error::Invalid("device not opened"))?.fail_create_after(n, times);
    Ok(())
}

/// Development only: use at most this much of the card, as a smaller card would. The core
/// keeps it true against the driver's own charge, which it samples at every slow path.
pub fn set_limit(device: i32, limit: Option<usize>) -> Result<ReclaimReport> {
    let state = gpu(device)?;
    state.ceiling.store(limit.unwrap_or(usize::MAX), Ordering::Release);
    state.room_shrank();
    if let Some(driver) = state.driver.get() {
        let gate = gate(device)?;
        if gate.not_capturing().is_ok() {
            let _context = driver.enter()?;
            state.sample()?;
        }
    }
    reclaim_room(device, state)
}

fn reclaim_room(device: i32, state: &Device) -> Result<ReclaimReport> {
    let over = state.over(0);
    let mut report = ReclaimReport {
        requested_bytes: over,
        ..ReclaimReport::default()
    };
    if over == 0 || is_capturing(device)? {
        return Ok(report);
    }
    // What is free to take now: a control thread never waits on GPU work, and the limit holds.
    report.evicted_regions = reclaim::release(device, over, usize::MAX, reclaim::Wait::No,
        reclaim::Protect::default(), ReclaimReason::Room, &mut report.reclaimed_bytes)?;
    Ok(report)
}

/// What a development cap sets aside for the driver's own reservation; 0 until one is sampled.
pub fn driver_reservation(device: i32) -> Result<usize> {
    Ok(gpu(device)?.reservation.get().copied().unwrap_or(0))
}

/// Bytes every completed fill has written on this device: host-to-device traffic.
pub fn filled_bytes(device: i32) -> Result<u64> {
    Ok(gpu(device)?.lock()?.filled_bytes)
}

/// Physical bytes of resident regions on this device.
pub fn resident_bytes(device: i32) -> Result<usize> {
    Ok(gpu(device)?.pages.load(Ordering::Acquire))
}

/// Snapshot cumulative VMM residency/fill/eviction stats for an already-opened device without
/// initializing CUDA on untouched ordinals.
pub fn device_stats(device: i32) -> Result<Option<Stats>> {
    let Some(dev) = usize::try_from(device)
        .ok()
        .and_then(|i| DEVICES.get(i))
        .and_then(OnceLock::get)
    else {
        return Ok(None);
    };
    dev.stats().map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: usize = 1 << 20;
    const GIB: usize = 1 << 30;

    fn test_device(total: usize, ceiling: Option<usize>, owned: usize, outside: usize, room: usize) -> Device {
        let dev = Device::new(0);
        dev.total.store(total, Ordering::Release);
        dev.ceiling.store(ceiling.unwrap_or(usize::MAX), Ordering::Release);
        dev.pages.store(owned, Ordering::Release);
        dev.outside.store(outside, Ordering::Release);
        dev.expect_driver(room, 0, 0, 0);
        dev
    }

    #[test]
    fn admit_uncapped_returns_room_short_when_short_only_of_driver_room() {
        // 24 GiB uncapped card, 10 GiB owned, 13 GiB outside => 1 GiB free, 512 MiB driver room.
        let dev = test_device(24 * GIB, None, 10 * GIB, 13 * GIB, 512 * MIB);
        let free = GIB;
        assert!(!dev.capped());

        // Fits beside driver room (256 MiB <= 512 MiB): Ok.
        assert!(dev.admit_free(256 * MIB, free).is_ok());

        // Fits on card (768 MiB <= 1 GiB) but intrudes into driver room (over = 256 MiB <= 512 MiB): RoomShort!
        assert!(matches!(
            dev.admit_free(768 * MIB, free),
            Err(AllocationFailure::RoomShort(bytes)) if bytes == 768 * MIB
        ));

        // Exactly consumes driver room (1 GiB <= 1 GiB, over = 512 MiB == room_kept): RoomShort!
        assert!(matches!(
            dev.admit_free(GIB, free),
            Err(AllocationFailure::RoomShort(bytes)) if bytes == GIB
        ));

        // Exceeds free even without driver room (1536 MiB > 1 GiB, over = 1 GiB > 512 MiB): OutOfMemory!
        assert!(matches!(
            dev.admit_free(1536 * MIB, free),
            Err(AllocationFailure::Other(Error::OutOfMemory { requested_bytes })) if requested_bytes == 1536 * MIB
        ));

        // Inside `taking_room`, room_kept() is 0 so 768 MiB succeeds while 1536 MiB still OOMs.
        taking_room(|| {
            assert!(dev.admit_free(768 * MIB, free).is_ok());
            assert!(matches!(
                dev.admit_free(1536 * MIB, free),
                Err(AllocationFailure::Other(Error::OutOfMemory { requested_bytes })) if requested_bytes == 1536 * MIB
            ));
        });
    }

    #[test]
    fn admit_capped_returns_room_short_and_oom() {
        // 24 GiB card capped to 12 GiB, 10 GiB owned, 1 GiB outside => 1 GiB cap free, 512 MiB driver room.
        let dev = test_device(24 * GIB, Some(12 * GIB), 10 * GIB, GIB, 512 * MIB);
        let free = 13 * GIB;
        assert!(dev.capped());

        assert!(dev.admit_free(256 * MIB, free).is_ok());
        assert!(matches!(
            dev.admit_free(768 * MIB, free),
            Err(AllocationFailure::RoomShort(bytes)) if bytes == 768 * MIB
        ));
        assert!(matches!(
            dev.admit_free(1536 * MIB, free),
            Err(AllocationFailure::Other(Error::OutOfMemory { requested_bytes })) if requested_bytes == 1536 * MIB
        ));
    }

    fn make_entry(ptr: u64, bytes: usize, handle: Option<u64>, packed: Option<(u64, usize)>, contents: Contents, pins: usize) -> Entry {
        let uses = Arc::new(Uses::new());
        uses.set(contents);
        uses.pins.store(pins, Ordering::Release);
        Entry {
            ptr,
            bytes,
            handle,
            content_sha: None,
            shared_slab: None,
            packed,
            uses,
            region: Weak::new(),
            next: None,
            period: 0,
            prefetched: false,
            last_use: 0,
            filled: 0,
            high: false,
            retained: false,
        }
    }

    #[test]
    fn collect_retired_unmapped_selects_only_unmapped_unpinned_retired_entries() {
        let mut state = State::default();
        // 1: unmapped + retired + unpinned (unpacked) -> MUST be reaped
        state.entries.insert(1, make_entry(0x1000, 2 * MIB, None, None, Contents::Retired, 0));
        // 2: unmapped + retired + unpinned (packed) -> MUST be reaped
        state.entries.insert(2, make_entry(0x2000, 4096, None, Some((99, 0)), Contents::Retired, 0));
        // 3: mapped + retired + unpinned -> handled by normal eviction, not unmapped reaper
        state.entries.insert(3, make_entry(0x3000, 2 * MIB, Some(77), None, Contents::Retired, 0));
        // 4: unmapped + cold -> live region, must NOT be reaped
        state.entries.insert(4, make_entry(0x4000, 2 * MIB, None, None, Contents::Cold, 0));
        // 5: unmapped + retired + pinned (defensive) -> must NOT be reaped
        state.entries.insert(5, make_entry(0x5000, 2 * MIB, None, None, Contents::Retired, 1));

        let mut reaped = collect_retired_unmapped(&state);
        reaped.sort_by_key(|(id, ..)| *id);
        assert_eq!(reaped, vec![
            (1, 0x1000, 2 * MIB, None),
            (2, 0x2000, 4096, Some((99, 0))),
        ]);
    }

    #[test]
    fn packs_missing_and_spare_len_bookkeeping() {
        let gran = 2 * MIB;
        let mut packs = Packs {
            packs: std::collections::BTreeMap::new(),
            open: std::collections::HashMap::new(),
            granularity: gran,
            spare: vec![101, 102, 103],
        };
        packs.packs.insert(
            7,
            Pack {
                ptr: 0x1000_0000,
                used: 3 * MIB,
                pages: vec![(Some(10), 1), (None, 0), (None, 0)],
                live: 2,
            },
        );
        // Region spanning bytes [1 MiB .. 4.5 MiB) touches pages 0, 1, 2; page 0 is backed, pages 1 & 2 missing.
        assert_eq!(packs.missing((7, MIB), 3 * MIB + 512 * 1024), 2 * gran);
        assert_eq!(packs.spare_len(), 3);
    }

    #[test]
    fn packs_back_oom_rollback_updates_released_and_pages_accounting() {
        let gran = 2 * MIB;
        let mut packs = Packs {
            packs: std::collections::BTreeMap::new(),
            open: std::collections::HashMap::new(),
            granularity: gran,
            spare: vec![50],
        };
        packs.packs.insert(
            1,
            Pack {
                ptr: 0x1000_0000,
                used: 6 * MIB,
                pages: vec![(None, 0); 3],
                live: 1,
            },
        );
        // Simulate 1 spare page already accounted in `pages_counter`.
        let pages = AtomicUsize::new(gran);
        let released = AtomicU64::new(0);
        let mut creates = 0usize;
        let mut unmapped = Vec::new();
        let mut freed = Vec::new();

        // Page 0 takes spare (handle 50), page 1 creates handle 51, page 2 fails with OOM.
        let err = packs
            .back_with(
                (1, 0),
                6 * MIB,
                &pages,
                &released,
                |g| {
                    creates += 1;
                    if creates == 1 {
                        pages.fetch_add(g, Ordering::AcqRel);
                        Ok(51)
                    } else {
                        Err(AllocationFailure::Other(Error::OutOfMemory { requested_bytes: g }))
                    }
                },
                |_, _, _| Ok(()),
                |addr, g| {
                    unmapped.push((addr, g));
                    Ok(())
                },
                |handle| {
                    freed.push(handle);
                    Ok(())
                },
            )
            .unwrap_err();

        assert!(err.is_oom());
        assert_eq!(unmapped, vec![(0x1000_0000, gran), (0x1000_0000 + gran as u64, gran)]);
        assert_eq!(freed, vec![50, 51]);
        assert_eq!(pages.load(Ordering::Acquire), 0);
        assert_eq!(released.load(Ordering::Acquire), (2 * gran) as u64);
        assert!(packs.packs[&1].pages.iter().all(|(h, count)| h.is_none() && *count == 0));
    }

    #[test]
    fn packs_back_rollback_propagates_unmap_and_release_faults_preserving_custody() {
        let gran = 2 * MIB;

        // Case 1: unmap fails during rollback -> returns non-OOM driver error, preserves custody & counters.
        {
            let mut packs = Packs {
                packs: std::collections::BTreeMap::new(),
                open: std::collections::HashMap::new(),
                granularity: gran,
                spare: Vec::new(),
            };
            packs.packs.insert(
                1,
                Pack { ptr: 0x2000_0000, used: 4 * MIB, pages: vec![(None, 0); 2], live: 1 },
            );
            let pages = AtomicUsize::new(0);
            let released = AtomicU64::new(0);
            let mut creates = 0usize;
            let mut release_called = false;

            let err = packs
                .back_with(
                    (1, 0),
                    4 * MIB,
                    &pages,
                    &released,
                    |g| {
                        creates += 1;
                        if creates == 1 {
                            pages.fetch_add(g, Ordering::AcqRel);
                            Ok(77)
                        } else {
                            Err(AllocationFailure::Other(Error::OutOfMemory { requested_bytes: g }))
                        }
                    },
                    |_, _, _| Ok(()),
                    |_, _| Err(Error::DeviceFault { operation: "cuMemUnmap", code: 700 }),
                    |_| {
                        release_called = true;
                        Ok(())
                    },
                )
                .unwrap_err();

            assert!(!err.is_oom(), "rollback unmap fault must NOT be masked as OOM");
            assert!(matches!(err, AllocationFailure::Other(Error::DeviceFault { operation: "cuMemUnmap", code: 700 })));
            assert!(!release_called);
            assert_eq!(packs.packs[&1].pages[0].0, Some(77), "handle custody must stay intact on unmap fault");
            assert_eq!(pages.load(Ordering::Acquire), gran);
            assert_eq!(released.load(Ordering::Acquire), 0);
        }

        // Case 2: release fails during rollback -> returns non-OOM driver error, preserves custody & counters.
        {
            let mut packs = Packs {
                packs: std::collections::BTreeMap::new(),
                open: std::collections::HashMap::new(),
                granularity: gran,
                spare: Vec::new(),
            };
            packs.packs.insert(
                1,
                Pack { ptr: 0x3000_0000, used: 4 * MIB, pages: vec![(None, 0); 2], live: 1 },
            );
            let pages = AtomicUsize::new(0);
            let released = AtomicU64::new(0);
            let mut creates = 0usize;

            let err = packs
                .back_with(
                    (1, 0),
                    4 * MIB,
                    &pages,
                    &released,
                    |g| {
                        creates += 1;
                        if creates == 1 {
                            pages.fetch_add(g, Ordering::AcqRel);
                            Ok(88)
                        } else {
                            Err(AllocationFailure::Other(Error::OutOfMemory { requested_bytes: g }))
                        }
                    },
                    |_, _, _| Ok(()),
                    |_, _| Ok(()),
                    |_| Err(Error::Cuda { operation: "cuMemRelease", code: 1 }),
                )
                .unwrap_err();

            assert!(!err.is_oom(), "rollback release fault must NOT be masked as OOM");
            assert!(matches!(err, AllocationFailure::Other(Error::Cuda { operation: "cuMemRelease", code: 1 })));
            assert_eq!(packs.packs[&1].pages[0].0, Some(88), "handle custody must stay intact on release fault");
            assert_eq!(pages.load(Ordering::Acquire), gran);
            assert_eq!(released.load(Ordering::Acquire), 0);
        }
    }

    #[test]
    fn taking_room_restores_nested_flag() {
        assert!(!TAKES_ROOM.get());
        taking_room(|| {
            assert!(TAKES_ROOM.get());
            taking_room(|| {
                assert!(TAKES_ROOM.get());
            });
            assert!(TAKES_ROOM.get(), "inner taking_room must restore outer true state");
        });
        assert!(!TAKES_ROOM.get());
    }

    #[test]
    fn driver_room_target_falls_back_when_unmeasured_and_reclaim_idle_unopened_returns_zero() {
        let dev = test_device(24 * GIB, None, 0, 0, 0);
        assert_eq!(driver_room_target(&dev), FALLBACK_DRIVER_ROOM);

        dev.expect_driver(512 * MIB, 0, 400 * MIB, 0);
        assert_eq!(driver_room_target(&dev), 512 * MIB);

        // Unopened in-range device (ordinal 0) returns 0 without touching CUDA; out-of-range rejects cleanly.
        assert_eq!(reclaim_idle(0, true).unwrap(), 0);
        assert_eq!(reclaim_idle(0, false).unwrap(), 0);
        assert!(matches!(reclaim_idle(99, true), Err(Error::Invalid(_))));
        assert_eq!(reclaim_regions(0, &[1, 2], true).unwrap(), 0);
        assert_eq!(reclaim_regions(0, &[], true).unwrap(), 0);
        assert!(matches!(reclaim_regions(99, &[1], true), Err(Error::Invalid(_))));
    }

    #[test]
    fn targeted_reclaim_regions_evicts_model_a_without_touching_model_b() {
        let dev = test_device(24 * GIB, None, 0, 0, 0);
        let mut state = State::default();

        let make_entry = |ptr: u64, bytes: usize, handle: u64, high: bool, pins: usize| -> Entry {
            let uses = Arc::new(Uses::new());
            uses.set(Contents::Ready);
            uses.pins.store(pins, Ordering::Release);
            Entry {
                ptr,
                bytes,
                handle: Some(handle),
                content_sha: None,
                shared_slab: None,
                packed: None,
                uses,
                region: Weak::new(),
                next: None,
                period: 0,
                prefetched: false,
                last_use: 1,
                filled: 1,
                high,
                retained: false,
            }
        };

        // Model A: 1 normal block (16 MiB), 1 high-priority pinned-set block (8 MiB),
        // and 1 actively pinned block (4 MiB, pins = 1) that must NOT be evicted.
        state.entries.insert(101, make_entry(0x1000_0000, 16 * MIB, 1001, false, 0));
        state.entries.insert(102, make_entry(0x1100_0000, 8 * MIB, 1002, true, 0));
        state.entries.insert(103, make_entry(0x1200_0000, 4 * MIB, 1003, false, 1));

        // Model B (sibling staying resident on GPU): 1 normal block (32 MiB) + 1 high block (12 MiB).
        state.entries.insert(201, make_entry(0x2000_0000, 32 * MIB, 2001, false, 0));
        state.entries.insert(202, make_entry(0x2200_0000, 12 * MIB, 2002, true, 0));

        let model_a_targets = std::collections::BTreeSet::from([101, 102, 103, 999]);
        let mut evicted_ids = Vec::new();
        let (freed, pending, unjoined) = dev
            .reclaim_target_regions_with(&mut state, &model_a_targets, |_dev, state, id, count| {
                let entry = state.entries.get_mut(&id).expect("target entry");
                let bytes = entry.bytes;
                entry.handle = None;
                entry.uses.invalidate();
                *count += bytes;
                evicted_ids.push(id);
                Ok(())
            })
            .expect("targeted reclaim succeeds");

        assert!(!unjoined);
        assert!(pending.is_empty());
        assert_eq!(evicted_ids, vec![101, 102]);
        assert_eq!(freed, 24 * MIB, "Model A normal + high idle regions freed");

        // Model A idle regions are now unmapped & Cold, while its pinned region stays Ready.
        assert!(state.entries[&101].handle.is_none());
        assert!(state.entries[&101].uses.state() == Contents::Cold);
        assert!(state.entries[&102].handle.is_none());
        assert!(state.entries[&102].uses.state() == Contents::Cold);
        assert_eq!(state.entries[&103].handle, Some(1003));
        assert!(state.entries[&103].uses.state() == Contents::Ready);

        // Model B's regions remain 100% mapped, Ready, and untouched!
        assert_eq!(state.entries[&201].handle, Some(2001));
        assert!(state.entries[&201].uses.state() == Contents::Ready);
        assert_eq!(state.entries[&202].handle, Some(2002));
        assert!(state.entries[&202].uses.state() == Contents::Ready);
    }

    #[test]
    fn evict_capture_flag_gates_only_ready_entries() {
        let uses = Arc::new(Uses::new());
        let entry = Entry {
            ptr: 0x4000_0000,
            bytes: 16 * MIB,
            handle: Some(4001),
            content_sha: None,
            shared_slab: None,
            packed: None,
            uses: Arc::clone(&uses),
            region: Weak::new(),
            next: None,
            period: 0,
            prefetched: false,
            last_use: 1,
            filled: 1,
            high: false,
            retained: false,
        };

        assert!(!entry.needs_evict_capture_ready());
        uses.set_evict_capture(true);
        // Cold region with flag set still must not trigger pre-eviction capture.
        assert!(!entry.needs_evict_capture_ready());

        uses.set(Contents::Ready);
        assert!(entry.needs_evict_capture_ready());

        // Clearing after capture immediately allows normal eviction.
        uses.set_evict_capture(false);
        assert!(!entry.needs_evict_capture_ready());
    }
}
