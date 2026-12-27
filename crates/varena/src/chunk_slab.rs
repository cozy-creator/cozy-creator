//! Content-addressed physical VRAM & host-RAM slab deduplication keyed by immutable TensorFS
//! chunk SHA-256 (`#4301`, Part 2 of `#4300`).
//!
//! When two models/checkpoints map the same immutable chunk SHA-256 onto their own distinct
//! stable virtual address ranges (`cuMemAddressReserve`), both call `cuMemMap(va, ..., slab.handle)`
//! pointing at the **exact same physical `CUmemGenericAllocationHandle`** with **0 extra bytes of
//! physical VRAM** (and when the slab is already populated, **0 extra PCIe H2D traffic**).
//!
//! Likewise, [`HostChunkPool`] deduplicates ref-counted host-RAM slabs (`Arc<PinnedHostBuf>` /
//! `Arc<[u8]>`) by chunk SHA-256 so models sharing weights consume **0 extra host RAM**.
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`): CUDA driver FFI (`cuMemCreate`, `cuMemMap`,
//! `cuMemUnmap`, `cuMemRelease`) stays strictly inside `varena::cuda` and `varena::lib`.
#![forbid(unsafe_code)]

use std::any::Any;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};

/// Immutable 32-byte SHA-256 digest identifying a TensorFS chunk or canonical packed block slab.
pub type ChunkSha256 = [u8; 32];

/// Parse a `"sha256:<64 hex>"` or `"<64 hex>"` digest into a [`ChunkSha256`].
pub fn parse_chunk_sha256(digest: &str) -> Option<ChunkSha256> {
    let hex = digest.strip_prefix("sha256:").unwrap_or(digest);
    if hex.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    let bytes = hex.as_bytes();
    for (idx, slot) in out.iter_mut().enumerate() {
        let hi = hex_nibble(bytes[idx * 2])?;
        let lo = hex_nibble(bytes[idx * 2 + 1])?;
        *slot = (hi << 4) | lo;
    }
    Some(out)
}

/// Format a [`ChunkSha256`] as lowercase 64-character hex.
pub fn format_chunk_sha256(sha: &ChunkSha256) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in sha {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[inline]
fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Snapshot of physical deduplication accounting for [`ChunkSlabPool`] or [`HostChunkPool`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SlabPoolStats {
    /// Total unique physical backing bytes currently live (shared slabs counted ONCE).
    pub physical_bytes: usize,
    /// Number of unique live physical slabs currently in the cache.
    pub unique_slabs: usize,
    /// Cumulative number of cache hits that aliased an existing physical slab (0 extra bytes).
    pub dedup_hits: u64,
    /// Cumulative number of fresh physical slab allocations created.
    pub allocations: u64,
    /// Cumulative number of physical slab releases performed when refcount reached 0.
    pub releases: u64,
}

type FallbackReleaser<H> = Arc<dyn Fn(H, usize) + Send + Sync>;

struct ChunkSlabPoolInner<H: Copy + Eq + Send + Sync + 'static> {
    slabs: Mutex<HashMap<ChunkSha256, Weak<PhysicalVmmSlab<H>>>>,
    physical_bytes: AtomicUsize,
    unique_slabs: AtomicUsize,
    dedup_hits: AtomicU64,
    allocations: AtomicU64,
    releases: AtomicU64,
}

impl<H: Copy + Eq + Send + Sync + 'static> Default for ChunkSlabPoolInner<H> {
    fn default() -> Self {
        Self {
            slabs: Mutex::new(HashMap::new()),
            physical_bytes: AtomicUsize::new(0),
            unique_slabs: AtomicUsize::new(0),
            dedup_hits: AtomicU64::new(0),
            allocations: AtomicU64::new(0),
            releases: AtomicU64::new(0),
        }
    }
}

/// Fill lifecycle of a content-addressed [`PhysicalVmmSlab`], enforcing single-writer /
/// publish-after-ready semantics so two distinct regions aliasing the same physical VRAM slab can
/// NEVER execute concurrent H2D fills or read half-written bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SlabFillState {
    /// Physical backing is allocated but not yet populated (or a prior writer aborted).
    Empty = 0,
    /// Exactly one writer holds exclusive H2D write ownership of this physical slab.
    Filling = 1,
    /// Physical bytes are completely populated and immutable; any VA alias may read immediately.
    Ready = 2,
}

/// Outcome of [`PhysicalVmmSlab::try_begin_fill`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlabFillClaim {
    /// Caller acquired exclusive write ownership (`Empty -> Filling`) and must call either
    /// [`PhysicalVmmSlab::mark_ready`] on commit or [`PhysicalVmmSlab::abort_fill`] on abort.
    Claimed,
    /// Physical slab is already completely populated (`Ready`); caller skips H2D completely.
    AlreadyReady,
    /// Another writer currently holds `Filling`; caller must NOT write concurrently (return `Busy`).
    Busy,
}

/// Ref-counted physical VMM slab wrapping an opaque allocation handle `H` (on CUDA VMM builds,
/// `CUmemGenericAllocationHandle` = `u64`).
///
/// Multiple distinct `Region`s with distinct stable VAs (`cuMemAddressReserve`) may each hold an
/// `Arc<PhysicalVmmSlab<H>>` and map the same physical handle via `cuMemMap(va, bytes, 0, handle, 0)`.
/// The physical handle is released ONLY when the last `Arc` drops (after every VA has been
/// unmapped via `cuMemUnmap`).
pub struct PhysicalVmmSlab<H: Copy + Eq + Send + Sync + 'static> {
    sha256: ChunkSha256,
    handle: H,
    bytes: usize,
    fill_state: AtomicU8,
    /// Optional shared async-DMA readiness fence attached when populated asynchronously.
    /// Peer regions deduplicating against this slab MUST order their consumer stream behind
    /// this fence (or wait until it completes) before reading the physical slab.
    fill_fence: Mutex<Option<Arc<dyn Any + Send + Sync>>>,
    fill_wait: (Mutex<()>, Condvar),
    /// Number of aliases currently unmapping this slab without zeroing (updated strictly under
    /// `pool.slabs` lock so `Arc::strong_count(slab) - unmap_claimed` equals active non-evicting
    /// holders).
    unmap_claimed: AtomicUsize,
    /// Latched `true` under `pool.slabs` lock if any evicting alias requested zero-before-unmap
    /// (e.g. via `scrub_free_vram` or `zero_vram_on_free`), ensuring the final evicting alias
    /// zeroes physical memory even if its own call had `want_zero == false`.
    scrub_requested: AtomicBool,
    released: AtomicBool,
    fallback_release: FallbackReleaser<H>,
    pool: Weak<ChunkSlabPoolInner<H>>,
}

impl<H: Copy + Eq + Send + Sync + 'static> PhysicalVmmSlab<H> {
    /// Immutable chunk SHA-256 key identifying this physical slab's content.
    #[inline]
    pub fn sha256(&self) -> ChunkSha256 {
        self.sha256
    }

    /// Underlying physical allocation handle (`CUmemGenericAllocationHandle` on CUDA VMM).
    #[inline]
    pub fn handle(&self) -> H {
        self.handle
    }

    /// Returns `true` if any evicting alias has latched a zero-before-unmap scrub request on this
    /// shared physical slab (`var-052`).
    #[inline]
    pub fn is_scrub_requested(&self) -> bool {
        self.scrub_requested.load(Ordering::Acquire)
    }

    /// Physical byte size of this slab (rounded to VMM allocation granularity on CUDA).
    #[inline]
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Current fill lifecycle state (`Empty`, `Filling`, or `Ready`).
    #[inline]
    pub fn fill_state(&self) -> SlabFillState {
        match self.fill_state.load(Ordering::Acquire) {
            1 => SlabFillState::Filling,
            2 => SlabFillState::Ready,
            _ => SlabFillState::Empty,
        }
    }

    /// Returns `true` once the physical slab's immutable bytes have been completely written and
    /// committed, allowing subsequent VA aliases to skip H2D copy completely.
    #[inline]
    pub fn is_ready(&self) -> bool {
        self.fill_state() == SlabFillState::Ready
    }

    /// Atomically claim exclusive write ownership of this physical slab (`Empty -> Filling`),
    /// observe it is already populated (`AlreadyReady`), or report that another writer is
    /// currently populating it (`Busy`).
    pub fn try_begin_fill(&self) -> SlabFillClaim {
        loop {
            match self.fill_state.load(Ordering::Acquire) {
                2 => return SlabFillClaim::AlreadyReady,
                1 => return SlabFillClaim::Busy,
                _ => {
                    if self
                        .fill_state
                        .compare_exchange(
                            SlabFillState::Empty as u8,
                            SlabFillState::Filling as u8,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        return SlabFillClaim::Claimed;
                    }
                }
            }
        }
    }

    /// Mark this immutable physical slab as populated and ready for zero-copy VA aliasing,
    /// waking any peer region waiting in [`Self::wait_while_filling`].
    #[inline]
    pub fn mark_ready(&self) {
        self.mark_ready_with_fence(None);
    }

    /// Mark this immutable physical slab as populated with an optional async producer fence
    /// (`fence`), publishing the fence strictly BEFORE transitioning `fill_state` to `Ready`
    /// so every deduplicating peer observes the fence atomically.
    pub fn mark_ready_with_fence(&self, fence: Option<Arc<dyn Any + Send + Sync>>) {
        let _guard = self.fill_wait.0.lock().unwrap_or_else(|e| e.into_inner());
        *self.fill_fence.lock().unwrap_or_else(|e| e.into_inner()) = fence;
        self.fill_state
            .store(SlabFillState::Ready as u8, Ordering::Release);
        self.fill_wait.1.notify_all();
    }

    /// Return the currently attached async producer fence (if any).
    pub fn fill_fence(&self) -> Option<Arc<dyn Any + Send + Sync>> {
        self.fill_fence
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Clear the stored async producer fence once its GPU events have been verified complete.
    pub fn clear_fill_fence_if_same(&self, expected: &Arc<dyn Any + Send + Sync>) {
        let mut slot = self.fill_fence.lock().unwrap_or_else(|e| e.into_inner());
        if slot
            .as_ref()
            .is_some_and(|existing| Arc::ptr_eq(existing, expected))
        {
            *slot = None;
        }
    }

    /// Release exclusive write ownership on an aborted/dropped/quarantined fill
    /// (`Filling -> Empty`) and wake any waiting peer region so it can retry cleanly. Never
    /// downgrades a `Ready` slab.
    #[inline]
    pub fn abort_fill(&self) {
        let _guard = self.fill_wait.0.lock().unwrap_or_else(|e| e.into_inner());
        if self
            .fill_state
            .compare_exchange(
                SlabFillState::Filling as u8,
                SlabFillState::Empty as u8,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            *self.fill_fence.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
        self.fill_wait.1.notify_all();
    }

    /// Block until an in-flight peer fill (`SlabFillState::Filling`) either commits (`Ready`) or
    /// aborts (`Empty`).
    ///
    /// Returns `true` if this thread waited on a `Filling` transition, or `false` if the slab was
    /// already `Empty` or `Ready` when checked under `fill_wait`.
    pub fn wait_while_filling(&self) -> bool {
        let mut guard = self.fill_wait.0.lock().unwrap_or_else(|e| e.into_inner());
        if self.fill_state() != SlabFillState::Filling {
            return false;
        }
        while self.fill_state() == SlabFillState::Filling {
            guard = self
                .fill_wait
                .1
                .wait(guard)
                .unwrap_or_else(|e| e.into_inner());
        }
        true
    }

    fn finish_release_bookkeeping(&self) {
        if let Some(pool) = self.pool.upgrade() {
            let mut map = pool.slabs.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = map.get(&self.sha256)
                && existing.strong_count() == 0
            {
                map.remove(&self.sha256);
            }
            drop(map);
            pool.physical_bytes.fetch_sub(self.bytes, Ordering::AcqRel);
            pool.unique_slabs.fetch_sub(1, Ordering::AcqRel);
            pool.releases.fetch_add(1, Ordering::AcqRel);
        }
    }
}

impl<H: Copy + Eq + Send + Sync + 'static> Drop for PhysicalVmmSlab<H> {
    fn drop(&mut self) {
        if !self.released.swap(true, Ordering::AcqRel) {
            (self.fallback_release)(self.handle, self.bytes);
            self.finish_release_bookkeeping();
        }
    }
}

/// Outcome of [`ChunkSlabPool::get_or_try_create`].
pub struct AcquiredSlab<H: Copy + Eq + Send + Sync + 'static> {
    /// Ref-counted handle to the physical VMM slab.
    pub slab: Arc<PhysicalVmmSlab<H>>,
    /// `true` if this call aliased an existing live physical slab (`0` extra physical bytes);
    /// `false` if a brand-new physical slab was allocated.
    pub deduplicated: bool,
}

/// Thread-safe, ref-counted physical VMM slab pool keyed by immutable TensorFS [`ChunkSha256`].
///
/// Uses `Weak<PhysicalVmmSlab<H>>` entries so slabs are automatically freed the instant the last
/// referencing region unmaps and drops its `Arc`, with zero memory leaks and race-free upgrades
/// synchronized under the pool lock.
pub struct ChunkSlabPool<H: Copy + Eq + Send + Sync + 'static> {
    inner: Arc<ChunkSlabPoolInner<H>>,
}

impl<H: Copy + Eq + Send + Sync + 'static> Default for ChunkSlabPool<H> {
    fn default() -> Self {
        Self::new()
    }
}

impl<H: Copy + Eq + Send + Sync + 'static> Clone for ChunkSlabPool<H> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<H: Copy + Eq + Send + Sync + 'static> ChunkSlabPool<H> {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(ChunkSlabPoolInner::default()),
        }
    }

    /// Return current physical byte and deduplication statistics.
    pub fn stats(&self) -> SlabPoolStats {
        SlabPoolStats {
            physical_bytes: self.inner.physical_bytes.load(Ordering::Acquire),
            unique_slabs: self.inner.unique_slabs.load(Ordering::Acquire),
            dedup_hits: self.inner.dedup_hits.load(Ordering::Acquire),
            allocations: self.inner.allocations.load(Ordering::Acquire),
            releases: self.inner.releases.load(Ordering::Acquire),
        }
    }

    /// Check whether a live physical slab exists for `(sha256, bytes)` without incrementing
    /// `dedup_hits`.
    pub fn contains(&self, sha256: &ChunkSha256, bytes: usize) -> bool {
        let map = self.inner.slabs.lock().unwrap_or_else(|e| e.into_inner());
        map.get(sha256)
            .and_then(Weak::upgrade)
            .is_some_and(|slab| slab.bytes == bytes)
    }

    /// Lookup an already-live physical slab by `sha256` without allocating or incrementing
    /// `dedup_hits` (used to wait on an in-flight peer fill).
    pub fn peek(&self, sha256: &ChunkSha256, bytes: usize) -> Option<Arc<PhysicalVmmSlab<H>>> {
        let map = self.inner.slabs.lock().unwrap_or_else(|e| e.into_inner());
        let slab = map.get(sha256).and_then(Weak::upgrade)?;
        (slab.bytes == bytes).then_some(slab)
    }

    /// Lookup an already-live physical slab by `sha256` (without allocating).
    /// Returns `Some(Arc)` only if a live slab exists with matching `bytes`.
    pub fn get(&self, sha256: &ChunkSha256, bytes: usize) -> Option<Arc<PhysicalVmmSlab<H>>> {
        let map = self.inner.slabs.lock().unwrap_or_else(|e| e.into_inner());
        let slab = map.get(sha256).and_then(Weak::upgrade)?;
        if slab.bytes != bytes {
            return None;
        }
        self.inner.dedup_hits.fetch_add(1, Ordering::AcqRel);
        Some(slab)
    }

    /// Acquire a ref-counted physical slab for `(sha256, bytes)`.
    ///
    /// - If a live slab with the same `sha256` and `bytes` already exists, increments its
    ///   refcount and returns `AcquiredSlab { slab, deduplicated: true }` without invoking
    ///   `create` (**0 extra physical VRAM bytes**).
    /// - Otherwise invokes `create()` to allocate the physical backing handle, registers a `Weak`
    ///   reference in the pool, updates physical byte accounting once, and returns
    ///   `AcquiredSlab { slab, deduplicated: false }`.
    /// - `fallback_release` is invoked from `PhysicalVmmSlab::drop` if the last `Arc` is dropped
    ///   without going through [`Self::release_checked`].
    pub fn get_or_try_create<E>(
        &self,
        sha256: ChunkSha256,
        bytes: usize,
        create: impl FnOnce() -> Result<H, E>,
        fallback_release: impl Fn(H, usize) + Send + Sync + 'static,
    ) -> Result<AcquiredSlab<H>, E> {
        // Fast path: check existing live slab under lock.
        {
            let mut map = self.inner.slabs.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = map.get(&sha256) {
                if let Some(slab) = existing.upgrade() {
                    if slab.bytes == bytes {
                        self.inner.dedup_hits.fetch_add(1, Ordering::AcqRel);
                        return Ok(AcquiredSlab {
                            slab,
                            deduplicated: true,
                        });
                    }
                } else {
                    map.remove(&sha256);
                }
            }
        }

        // Slow path: allocate physical backing outside the pool lock so driver calls never stall
        // lookups for unrelated chunks.
        let handle = create()?;
        let fallback_release: FallbackReleaser<H> = Arc::new(fallback_release);

        // Re-check under lock in case another thread raced and populated the exact same SHA.
        let mut map = self.inner.slabs.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = map.get(&sha256)
            && let Some(winner) = existing.upgrade()
            && winner.bytes == bytes
        {
            drop(map);
            // Release our redundant freshly allocated handle immediately.
            fallback_release(handle, bytes);
            self.inner.dedup_hits.fetch_add(1, Ordering::AcqRel);
            return Ok(AcquiredSlab {
                slab: winner,
                deduplicated: true,
            });
        }

        let slab = Arc::new(PhysicalVmmSlab {
            sha256,
            handle,
            bytes,
            fill_state: AtomicU8::new(SlabFillState::Empty as u8),
            fill_fence: Mutex::new(None),
            fill_wait: (Mutex::new(()), Condvar::new()),
            unmap_claimed: AtomicUsize::new(0),
            scrub_requested: AtomicBool::new(false),
            released: AtomicBool::new(false),
            fallback_release,
            pool: Arc::downgrade(&self.inner),
        });
        map.insert(sha256, Arc::downgrade(&slab));
        drop(map);

        self.inner.physical_bytes.fetch_add(bytes, Ordering::AcqRel);
        self.inner.unique_slabs.fetch_add(1, Ordering::AcqRel);
        self.inner.allocations.fetch_add(1, Ordering::AcqRel);

        Ok(AcquiredSlab {
            slab,
            deduplicated: false,
        })
    }

    /// Release one region's reference to `slab` with checked error propagation (used on the CUDA
    /// driver eviction path after `cuMemUnmap` has completed for this region's VA).
    ///
    /// Synchronizes on the pool map lock before checking `Arc::strong_count(&slab) == 1` so no
    /// concurrent `get_or_try_create` can upgrade the `Weak` entry while the last reference is
    /// being torn down.
    ///
    /// - If another region still aliases `slab`, drops this `Arc` and returns `Ok(0)` (the
    ///   physical handle remains alive and mapped for all remaining regions).
    /// - If this was the final reference, removes the cache entry, calls `release_fn(handle, bytes)`
    ///   (e.g. `cuMemRelease`), updates physical byte counters, and returns `Ok(bytes)`.
    /// - If `release_fn` returns `Err(e)`, marks the slab as released so `Drop` will not retry a
    ///   faulted driver handle and propagates `Err(e)`.
    pub fn release_checked<E>(
        &self,
        slab: Arc<PhysicalVmmSlab<H>>,
        release_fn: impl FnOnce(H, usize) -> Result<(), E>,
    ) -> Result<usize, E> {
        let mut map = self.inner.slabs.lock().unwrap_or_else(|e| e.into_inner());
        if Arc::strong_count(&slab) > 1 {
            // Drop `slab` BEFORE releasing `map` so a concurrent final releaser acquiring `map`
            // is guaranteed to observe `strong_count == 1` with zero TOCTOU race.
            drop(slab);
            drop(map);
            return Ok(0);
        }
        // We hold the unique strong reference AND the pool lock, so no concurrent caller can
        // upgrade this Weak entry. Guard removal with `Weak::ptr_eq` so we never evict a newer
        // slab registered under the same SHA.
        let this_weak = Arc::downgrade(&slab);
        if let Some(existing) = map.get(&slab.sha256)
            && Weak::ptr_eq(existing, &this_weak)
        {
            map.remove(&slab.sha256);
        }
        drop(map);

        if slab.released.swap(true, Ordering::AcqRel) {
            return Ok(0);
        }
        let handle = slab.handle;
        let bytes = slab.bytes;
        let res = release_fn(handle, bytes);
        if res.is_ok() {
            self.inner.physical_bytes.fetch_sub(bytes, Ordering::AcqRel);
            self.inner.unique_slabs.fetch_sub(1, Ordering::AcqRel);
            self.inner.releases.fetch_add(1, Ordering::AcqRel);
        }
        res?;
        Ok(bytes)
    }

    /// Begin evicting one mapping of a shared [`PhysicalVmmSlab`] with caller zeroing intent
    /// `want_zero` (coordinating concurrent `scrub_free_vram(force_zero=true)` and non-zeroing
    /// `reclaim(should_zero=false)` evictors under `pool.slabs` lock, `var-052`).
    ///
    /// Returns `(must_zero, claimed_evict)`:
    /// - When `claimed_evict == false`: this caller is the unique final non-evicting holder and
    ///   the `Weak` cache entry has been removed so no concurrent caller can alias the slab again.
    ///   If `must_zero == true` (either `want_zero` or a peer evictor latched `scrub_requested`),
    ///   the caller MUST zero physical memory via its still-mapped VA and synchronize before
    ///   unmapping, then drop `slab` normally.
    /// - When `claimed_evict == true`: another non-evicting holder or concurrent evictor remains
    ///   (`unmap_claimed` was incremented and `scrub_requested` latched if `want_zero`). The
    ///   caller MUST NOT zero the slab and MUST pass `slab` to [`Self::finish_shared_evict`]
    ///   after unmapping its VA.
    pub fn begin_shared_evict(
        &self,
        slab: &Arc<PhysicalVmmSlab<H>>,
        want_zero: bool,
    ) -> (bool, bool) {
        let mut map = self.inner.slabs.lock().unwrap_or_else(|e| e.into_inner());
        if want_zero {
            slab.scrub_requested.store(true, Ordering::Release);
        }
        let claimed = slab.unmap_claimed.load(Ordering::Acquire);
        let remaining = Arc::strong_count(slab).saturating_sub(claimed);
        if remaining > 1 {
            slab.unmap_claimed.store(claimed + 1, Ordering::Release);
            return (false, true);
        }
        let this_weak = Arc::downgrade(slab);
        if let Some(existing) = map.get(&slab.sha256)
            && Weak::ptr_eq(existing, &this_weak)
        {
            map.remove(&slab.sha256);
        }
        let must_zero = want_zero || slab.scrub_requested.load(Ordering::Acquire);
        (must_zero, false)
    }

    /// Complete eviction of a non-zeroing alias whose [`Self::begin_shared_evict`] returned
    /// `claimed_evict == true`. Atomically decrements `unmap_claimed` and unwraps `slab` via
    /// `Arc::into_inner` under `pool.slabs` lock, then drops any final `PhysicalVmmSlab` strictly
    /// OUTSIDE the pool lock so `PhysicalVmmSlab::drop` can never self-deadlock on `pool.slabs`.
    /// Returns `true` if this call released the final physical handle.
    pub fn finish_shared_evict(&self, slab: Arc<PhysicalVmmSlab<H>>) -> bool {
        let sha = slab.sha256;
        let this_weak = Arc::downgrade(&slab);
        let unwrapped = {
            let mut map = self.inner.slabs.lock().unwrap_or_else(|e| e.into_inner());
            let prev = slab.unmap_claimed.load(Ordering::Acquire);
            slab.unmap_claimed
                .store(prev.saturating_sub(1), Ordering::Release);
            let unwrapped = Arc::into_inner(slab);
            if unwrapped.is_some()
                && let Some(existing) = map.get(&sha)
                && Weak::ptr_eq(existing, &this_weak)
            {
                map.remove(&sha);
            }
            unwrapped
        };
        let released = unwrapped.is_some();
        drop(unwrapped);
        released
    }
}

// --------------------------------------------------------------------------- Host-RAM slab dedup

struct HostChunkPoolInner<T: Send + Sync + 'static> {
    slabs: Mutex<HashMap<ChunkSha256, Weak<HostSlab<T>>>>,
    physical_bytes: AtomicUsize,
    unique_slabs: AtomicUsize,
    dedup_hits: AtomicU64,
    allocations: AtomicU64,
    releases: AtomicU64,
}

impl<T: Send + Sync + 'static> Default for HostChunkPoolInner<T> {
    fn default() -> Self {
        Self {
            slabs: Mutex::new(HashMap::new()),
            physical_bytes: AtomicUsize::new(0),
            unique_slabs: AtomicUsize::new(0),
            dedup_hits: AtomicU64::new(0),
            allocations: AtomicU64::new(0),
            releases: AtomicU64::new(0),
        }
    }
}

/// Ref-counted host-RAM slab deduplicated by immutable TensorFS [`ChunkSha256`].
///
/// Wraps `T` (e.g. `Arc<[u8]>`). Dropping the last `Arc<HostSlab<T>>` frees the underlying host allocation
/// and updates the pool's physical host-RAM accounting automatically.
pub struct HostSlab<T: Send + Sync + 'static> {
    sha256: ChunkSha256,
    bytes: usize,
    data: T,
    pool: Weak<HostChunkPoolInner<T>>,
}

impl<T: Send + Sync + 'static> HostSlab<T> {
    #[inline]
    pub fn sha256(&self) -> ChunkSha256 {
        self.sha256
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    #[inline]
    pub fn data(&self) -> &T {
        &self.data
    }
}

impl<T: Send + Sync + 'static> Drop for HostSlab<T> {
    fn drop(&mut self) {
        if let Some(pool) = self.pool.upgrade() {
            let mut map = pool.slabs.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = map.get(&self.sha256)
                && existing.strong_count() == 0
            {
                map.remove(&self.sha256);
            }
            drop(map);
            pool.physical_bytes.fetch_sub(self.bytes, Ordering::AcqRel);
            pool.unique_slabs.fetch_sub(1, Ordering::AcqRel);
            pool.releases.fetch_add(1, Ordering::AcqRel);
        }
    }
}

/// Outcome of [`HostChunkPool::get_or_try_insert`].
pub struct AcquiredHostSlab<T: Send + Sync + 'static> {
    pub slab: Arc<HostSlab<T>>,
    /// `true` when an existing live host-RAM slab was shared (`0` extra host RAM allocated).
    pub deduplicated: bool,
}

/// Thread-safe, ref-counted host-RAM chunk deduplication cache keyed by [`ChunkSha256`].
pub struct HostChunkPool<T: Send + Sync + 'static> {
    inner: Arc<HostChunkPoolInner<T>>,
}

impl<T: Send + Sync + 'static> Default for HostChunkPool<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Send + Sync + 'static> Clone for HostChunkPool<T> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<T: Send + Sync + 'static> HostChunkPool<T> {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(HostChunkPoolInner::default()),
        }
    }

    pub fn stats(&self) -> SlabPoolStats {
        SlabPoolStats {
            physical_bytes: self.inner.physical_bytes.load(Ordering::Acquire),
            unique_slabs: self.inner.unique_slabs.load(Ordering::Acquire),
            dedup_hits: self.inner.dedup_hits.load(Ordering::Acquire),
            allocations: self.inner.allocations.load(Ordering::Acquire),
            releases: self.inner.releases.load(Ordering::Acquire),
        }
    }

    /// Lookup a live host-RAM slab by `sha256` and expected `bytes` without allocating.
    pub fn get(&self, sha256: &ChunkSha256, bytes: usize) -> Option<Arc<HostSlab<T>>> {
        let map = self.inner.slabs.lock().unwrap_or_else(|e| e.into_inner());
        let slab = map.get(sha256).and_then(Weak::upgrade)?;
        if slab.bytes != bytes {
            return None;
        }
        self.inner.dedup_hits.fetch_add(1, Ordering::AcqRel);
        Some(slab)
    }

    /// Acquire a ref-counted host-RAM slab for `(sha256, bytes)`, sharing any existing live slab
    /// with **0 extra host RAM** or constructing one via `build()` outside the pool lock.
    pub fn get_or_try_insert<E>(
        &self,
        sha256: ChunkSha256,
        bytes: usize,
        build: impl FnOnce() -> Result<T, E>,
    ) -> Result<AcquiredHostSlab<T>, E> {
        {
            let mut map = self.inner.slabs.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = map.get(&sha256) {
                if let Some(slab) = existing.upgrade() {
                    if slab.bytes == bytes {
                        self.inner.dedup_hits.fetch_add(1, Ordering::AcqRel);
                        return Ok(AcquiredHostSlab {
                            slab,
                            deduplicated: true,
                        });
                    }
                } else {
                    map.remove(&sha256);
                }
            }
        }

        let data = build()?;

        let mut map = self.inner.slabs.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = map.get(&sha256)
            && let Some(winner) = existing.upgrade()
            && winner.bytes == bytes
        {
            drop(map);
            drop(data);
            self.inner.dedup_hits.fetch_add(1, Ordering::AcqRel);
            return Ok(AcquiredHostSlab {
                slab: winner,
                deduplicated: true,
            });
        }

        let slab = Arc::new(HostSlab {
            sha256,
            bytes,
            data,
            pool: Arc::downgrade(&self.inner),
        });
        map.insert(sha256, Arc::downgrade(&slab));
        drop(map);

        self.inner.physical_bytes.fetch_add(bytes, Ordering::AcqRel);
        self.inner.unique_slabs.fetch_add(1, Ordering::AcqRel);
        self.inner.allocations.fetch_add(1, Ordering::AcqRel);

        Ok(AcquiredHostSlab {
            slab,
            deduplicated: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    fn sha(byte: u8) -> ChunkSha256 {
        [byte; 32]
    }

    #[test]
    fn parse_and_format_chunk_sha256_roundtrip() {
        let raw = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let parsed = parse_chunk_sha256(&format!("sha256:{raw}")).expect("prefixed sha256");
        assert_eq!(format_chunk_sha256(&parsed), raw);
        assert_eq!(parse_chunk_sha256(raw), Some(parsed));
        assert_eq!(parse_chunk_sha256("sha256:short"), None);
        assert_eq!(parse_chunk_sha256("zzzz"), None);
    }

    #[test]
    fn physical_vmm_slab_deduplicates_two_models_counts_memory_once_and_frees_on_last_drop() {
        const SLAB_BYTES: usize = 64 * 1024 * 1024;
        let pool: ChunkSlabPool<u64> = ChunkSlabPool::new();
        let next_handle = AtomicU64::new(100);
        let freed_handles: Arc<Mutex<Vec<(u64, usize)>>> = Arc::new(Mutex::new(Vec::new()));

        let make_releaser = || {
            let freed = Arc::clone(&freed_handles);
            move |h: u64, sz: usize| {
                freed.lock().unwrap().push((h, sz));
            }
        };

        // Model A maps chunk SHA 0xAA onto its stable VA range A.
        let model_a = pool
            .get_or_try_create(
                sha(0xAA),
                SLAB_BYTES,
                || Ok::<u64, ()>(next_handle.fetch_add(1, Ordering::Relaxed)),
                make_releaser(),
            )
            .expect("model A slab");
        assert!(!model_a.deduplicated);
        assert_eq!(model_a.slab.handle(), 100);
        assert_eq!(Arc::strong_count(&model_a.slab), 1);
        assert!(!model_a.slab.is_ready());
        model_a.slab.mark_ready();

        // Model B references the EXACT same chunk SHA 0xAA onto its own distinct stable VA range B.
        let mut create_called_for_b = false;
        let model_b = pool
            .get_or_try_create(
                sha(0xAA),
                SLAB_BYTES,
                || {
                    create_called_for_b = true;
                    Ok::<u64, ()>(next_handle.fetch_add(1, Ordering::Relaxed))
                },
                make_releaser(),
            )
            .expect("model B slab");
        assert!(!create_called_for_b, "shared chunk must NOT allocate a second physical handle");
        assert!(model_b.deduplicated);
        assert_eq!(model_b.slab.handle(), model_a.slab.handle());
        assert!(Arc::ptr_eq(&model_a.slab, &model_b.slab));
        assert!(model_b.slab.is_ready(), "second alias must observe already-populated physical slab");
        assert_eq!(Arc::strong_count(&model_a.slab), 2);

        // Physical VRAM accounting counts the 64 MiB physical slab ONCE.
        assert_eq!(
            pool.stats(),
            SlabPoolStats {
                physical_bytes: SLAB_BYTES,
                unique_slabs: 1,
                dedup_hits: 1,
                allocations: 1,
                releases: 0,
            }
        );

        // Model A is evicted / unmapped: dropping model A's reference keeps model B valid!
        let freed_on_a = pool
            .release_checked(model_a.slab, |h, sz| {
                freed_handles.lock().unwrap().push((h, sz));
                Ok::<(), ()>(())
            })
            .expect("release A");
        assert_eq!(freed_on_a, 0, "physical handle must stay live while model B aliases it");
        assert!(freed_handles.lock().unwrap().is_empty());
        assert_eq!(Arc::strong_count(&model_b.slab), 1);
        assert_eq!(model_b.slab.handle(), 100);
        assert_eq!(pool.stats().physical_bytes, SLAB_BYTES);
        assert_eq!(pool.stats().unique_slabs, 1);

        // Model B is subsequently evicted / unmapped: dropping the final reference frees VRAM!
        let freed_on_b = pool
            .release_checked(model_b.slab, |h, sz| {
                freed_handles.lock().unwrap().push((h, sz));
                Ok::<(), ()>(())
            })
            .expect("release B");
        assert_eq!(freed_on_b, SLAB_BYTES);
        assert_eq!(*freed_handles.lock().unwrap(), vec![(100, SLAB_BYTES)]);
        assert_eq!(
            pool.stats(),
            SlabPoolStats {
                physical_bytes: 0,
                unique_slabs: 0,
                dedup_hits: 1,
                allocations: 1,
                releases: 1,
            }
        );

        // A later reload of chunk SHA 0xAA allocates a fresh physical handle cleanly.
        let model_c = pool
            .get_or_try_create(
                sha(0xAA),
                SLAB_BYTES,
                || Ok::<u64, ()>(next_handle.fetch_add(1, Ordering::Relaxed)),
                make_releaser(),
            )
            .expect("model C reload");
        assert!(!model_c.deduplicated);
        assert_eq!(model_c.slab.handle(), 101);
        drop(model_c); // exercises fallback Drop releaser
        assert_eq!(
            *freed_handles.lock().unwrap(),
            vec![(100, SLAB_BYTES), (101, SLAB_BYTES)]
        );
        assert_eq!(pool.stats().physical_bytes, 0);
        assert_eq!(pool.stats().releases, 2);
    }

    #[test]
    fn host_chunk_pool_deduplicates_shared_host_ram_and_frees_on_last_drop() {
        const CHUNK_BYTES: usize = 4 * 1024 * 1024;
        let pool: HostChunkPool<Arc<[u8]>> = HostChunkPool::new();
        let build_count = AtomicUsize::new(0);

        let a = pool
            .get_or_try_insert(sha(0x11), CHUNK_BYTES, || {
                build_count.fetch_add(1, Ordering::SeqCst);
                Ok::<Arc<[u8]>, ()>(Arc::from(vec![0x5Au8; CHUNK_BYTES]))
            })
            .expect("insert A");
        let b = pool
            .get_or_try_insert(sha(0x11), CHUNK_BYTES, || {
                build_count.fetch_add(1, Ordering::SeqCst);
                Ok::<Arc<[u8]>, ()>(Arc::from(vec![0x5Au8; CHUNK_BYTES]))
            })
            .expect("insert B");

        assert!(!a.deduplicated);
        assert!(b.deduplicated);
        assert_eq!(build_count.load(Ordering::SeqCst), 1);
        assert!(Arc::ptr_eq(&a.slab, &b.slab));
        assert!(Arc::ptr_eq(a.slab.data(), b.slab.data()));
        assert_eq!(Arc::strong_count(&a.slab), 2);
        assert_eq!(pool.stats().physical_bytes, CHUNK_BYTES);
        assert_eq!(pool.stats().unique_slabs, 1);
        assert_eq!(pool.stats().dedup_hits, 1);

        // Distinct chunk SHA gets its own allocation and adds to physical bytes.
        let c = pool
            .get_or_try_insert(sha(0x22), CHUNK_BYTES, || {
                build_count.fetch_add(1, Ordering::SeqCst);
                Ok::<Arc<[u8]>, ()>(Arc::from(vec![0xA5u8; CHUNK_BYTES]))
            })
            .expect("insert C");
        assert!(!c.deduplicated);
        assert_eq!(pool.stats().physical_bytes, 2 * CHUNK_BYTES);
        assert_eq!(pool.stats().unique_slabs, 2);

        drop(a);
        assert_eq!(Arc::strong_count(&b.slab), 1);
        assert_eq!(pool.stats().physical_bytes, 2 * CHUNK_BYTES);
        assert_eq!(b.slab.data()[0], 0x5A);

        drop(b);
        assert_eq!(pool.stats().physical_bytes, CHUNK_BYTES);
        assert_eq!(pool.stats().unique_slabs, 1);
        assert_eq!(pool.stats().releases, 1);

        drop(c);
        assert_eq!(pool.stats().physical_bytes, 0);
        assert_eq!(pool.stats().unique_slabs, 0);
        assert_eq!(pool.stats().releases, 2);
    }

    #[test]
    fn concurrent_chunk_slab_pool_access_coalesces_to_single_live_slab() {
        let pool: ChunkSlabPool<u64> = ChunkSlabPool::new();
        let next_handle = Arc::new(AtomicU64::new(1));
        let live_handles = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(std::sync::Barrier::new(8));

        let mut threads = Vec::new();
        for _ in 0..8 {
            let p = pool.clone();
            let nh = Arc::clone(&next_handle);
            let lh = Arc::clone(&live_handles);
            let bar = Arc::clone(&barrier);
            threads.push(std::thread::spawn(move || {
                bar.wait();
                let acq = p
                    .get_or_try_create(
                        sha(0x7F),
                        2 * 1024 * 1024,
                        || {
                            lh.fetch_add(1, Ordering::SeqCst);
                            Ok::<u64, ()>(nh.fetch_add(1, Ordering::SeqCst))
                        },
                        {
                            let lh = Arc::clone(&lh);
                            move |_, _| {
                                lh.fetch_sub(1, Ordering::SeqCst);
                            }
                        },
                    )
                    .expect("acquire");
                acq.slab
            }));
        }

        let slabs: Vec<_> = threads.into_iter().map(|t| t.join().unwrap()).collect();
        let first_handle = slabs[0].handle();
        for s in &slabs {
            assert_eq!(s.handle(), first_handle, "all threads must converge onto 1 physical handle");
            assert!(Arc::ptr_eq(&slabs[0], s));
        }
        assert_eq!(Arc::strong_count(&slabs[0]), 8);
        assert_eq!(live_handles.load(Ordering::SeqCst), 1);
        assert_eq!(pool.stats().unique_slabs, 1);
        assert_eq!(pool.stats().physical_bytes, 2 * 1024 * 1024);

        drop(slabs);
        assert_eq!(live_handles.load(Ordering::SeqCst), 0);
        assert_eq!(pool.stats().physical_bytes, 0);
        assert_eq!(pool.stats().unique_slabs, 0);
    }

    #[test]
    fn shared_slab_enforces_single_writer_and_blocks_concurrent_fill_until_ready_or_abort() {
        let pool: ChunkSlabPool<u64> = ChunkSlabPool::new();
        let a = pool
            .get_or_try_create(sha(0xCC), 4096, || Ok::<u64, ()>(42), |_, _| {})
            .unwrap();
        let b = pool
            .get_or_try_create(sha(0xCC), 4096, || Ok::<u64, ()>(99), |_, _| {})
            .unwrap();
        assert!(b.deduplicated);
        assert!(Arc::ptr_eq(&a.slab, &b.slab));

        // Region A claims exclusive Fill ownership -> Region B sees Busy (NEVER concurrent Fill!).
        assert_eq!(a.slab.try_begin_fill(), SlabFillClaim::Claimed);
        assert_eq!(a.slab.fill_state(), SlabFillState::Filling);
        assert_eq!(b.slab.try_begin_fill(), SlabFillClaim::Busy);

        // If Region A aborts its fill, state resets Filling -> Empty so Region B can claim cleanly.
        a.slab.abort_fill();
        assert_eq!(a.slab.fill_state(), SlabFillState::Empty);
        assert_eq!(b.slab.try_begin_fill(), SlabFillClaim::Claimed);
        assert_eq!(a.slab.try_begin_fill(), SlabFillClaim::Busy);

        // Once Region B commits (mark_ready), both regions observe AlreadyReady (0 extra H2D!).
        b.slab.mark_ready();
        assert!(b.slab.is_ready());
        assert_eq!(a.slab.try_begin_fill(), SlabFillClaim::AlreadyReady);
        assert_eq!(b.slab.try_begin_fill(), SlabFillClaim::AlreadyReady);

        // Subsequent abort_fill must never downgrade a Ready slab.
        b.slab.abort_fill();
        assert!(b.slab.is_ready());
    }

    #[test]
    fn release_checked_concurrent_final_two_drops_always_frees_physical_handle_exactly_once() {
        for iter in 0..64u64 {
            let pool: ChunkSlabPool<u64> = ChunkSlabPool::new();
            let a = pool
                .get_or_try_create(sha(0xDD), 4096, || Ok::<u64, ()>(iter + 1), |_, _| {})
                .unwrap()
                .slab;
            let b = pool
                .get_or_try_create(sha(0xDD), 4096, || Ok::<u64, ()>(999), |_, _| {})
                .unwrap()
                .slab;
            let barrier = Arc::new(std::sync::Barrier::new(2));
            let freed_total = Arc::new(AtomicUsize::new(0));
            let release_calls = Arc::new(AtomicUsize::new(0));

            let run = |slab: Arc<PhysicalVmmSlab<u64>>| {
                let p = pool.clone();
                let bar = Arc::clone(&barrier);
                let ft = Arc::clone(&freed_total);
                let rc = Arc::clone(&release_calls);
                std::thread::spawn(move || {
                    bar.wait();
                    let freed = p
                        .release_checked(slab, |_, sz| {
                            rc.fetch_add(1, Ordering::SeqCst);
                            ft.fetch_add(sz, Ordering::SeqCst);
                            Ok::<(), ()>(())
                        })
                        .unwrap();
                    freed
                })
            };

            let t1 = run(a);
            let t2 = run(b);
            let sum = t1.join().unwrap() + t2.join().unwrap();
            assert_eq!(sum, 4096, "exactly one releaser must free the physical slab on iter {iter}");
            assert_eq!(release_calls.load(Ordering::SeqCst), 1);
            assert_eq!(freed_total.load(Ordering::SeqCst), 4096);
            assert_eq!(pool.stats().physical_bytes, 0);
            assert_eq!(pool.stats().unique_slabs, 0);
        }
    }

    #[test]
    fn wait_while_filling_wakes_on_both_mark_ready_and_abort_fill() {
        let pool: ChunkSlabPool<u64> = ChunkSlabPool::new();
        let a = pool
            .get_or_try_create(sha(0xEE), 8192, || Ok::<u64, ()>(701), |_, _| {})
            .unwrap();
        let b = pool
            .get_or_try_create(sha(0xEE), 8192, || Ok::<u64, ()>(702), |_, _| {})
            .unwrap();
        assert!(b.deduplicated);

        // Empty slab: wait_while_filling returns false immediately without blocking.
        assert!(!b.slab.wait_while_filling());

        // Case 1: Region A starts filling; Region B hits Busy, waits in `wait_while_filling()`,
        // and wakes up when Region A calls `abort_fill()`, allowing Region B to claim & fill.
        assert_eq!(a.slab.try_begin_fill(), SlabFillClaim::Claimed);
        assert_eq!(b.slab.try_begin_fill(), SlabFillClaim::Busy);

        let b_slab = Arc::clone(&b.slab);
        let entered = Arc::new(AtomicBool::new(false));
        let entered_w = Arc::clone(&entered);
        let waiter_abort = std::thread::spawn(move || {
            entered_w.store(true, Ordering::Release);
            let waited = b_slab.wait_while_filling();
            let claim = b_slab.try_begin_fill();
            (waited, claim)
        });
        while !entered.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        std::thread::sleep(std::time::Duration::from_millis(15));
        a.slab.abort_fill();
        let (waited_abort, claim_after_abort) = waiter_abort.join().unwrap();
        assert!(waited_abort, "waiter must block while Filling and return true on wake");
        assert_eq!(
            claim_after_abort,
            SlabFillClaim::Claimed,
            "after abort_fill, waiting peer must be able to claim the slab"
        );

        // Case 2: Now Region B holds `Filling`; Region A hits Busy, waits in `wait_while_filling()`,
        // and wakes up when Region B calls `mark_ready()`, immediately hitting `AlreadyReady`!
        assert_eq!(a.slab.try_begin_fill(), SlabFillClaim::Busy);
        let a_slab = Arc::clone(&a.slab);
        let entered2 = Arc::new(AtomicBool::new(false));
        let entered2_w = Arc::clone(&entered2);
        let waiter_ready = std::thread::spawn(move || {
            entered2_w.store(true, Ordering::Release);
            let waited = a_slab.wait_while_filling();
            let claim = a_slab.try_begin_fill();
            (waited, claim)
        });
        while !entered2.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        std::thread::sleep(std::time::Duration::from_millis(15));
        b.slab.mark_ready();
        let (waited_ready, claim_after_ready) = waiter_ready.join().unwrap();
        assert!(waited_ready);
        assert_eq!(
            claim_after_ready,
            SlabFillClaim::AlreadyReady,
            "after mark_ready, waiting peer must immediately hit AlreadyReady with 0 extra H2D"
        );
        // Once Ready, wait_while_filling returns false immediately while is_ready() is true.
        assert!(!a.slab.wait_while_filling());
        assert!(a.slab.is_ready());
    }
}
