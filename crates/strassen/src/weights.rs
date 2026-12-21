//! Direct in-process `tensorfs` `cozytensors` weight resolver and `varena` `Region` binder.
//!
//! Supports Cozy's production weight lanes (`bf16`, `fp16`, `fp8.rowwise`, `fp8.tensorwise`,
//! `int8.convrot`, `nvfp4`, `svdq.nvfp4`, `w4a8.convrot`), validates every logical shape,
//! dtype, and encoded part role against a [`DitArchitecture`], and packs each block's tensors
//! into 256-byte-aligned `varena` `Region` layouts for zero-copy streaming into stable VAs.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock, Weak};

use cozytensors::format::{Body, Dtype, Header, Location, Tensor};
use cozytensors::ExecLayout;
use serde::{Deserialize, Serialize};
use tensorfs::store::Checkpoint;
use varena::chunk_slab::{ChunkSha256, HostChunkPool, HostSlab, SlabPoolStats, parse_chunk_sha256};

use crate::models::{BlockGroupKind, DitArchitecture, ExpectedTensor};
use crate::{Error, Result};

pub use crate::kernels::QuantLane;

/// Alignment of tensor parts inside a packed `varena` `Region` (matches
/// `varena` pack alignment and CUDA TMA/vectorized load alignment).
pub const VARENA_PART_ALIGN: u64 = 256;

/// Default fraction of total host RAM eligible for DMA-pinned weight slabs (`70%`).
pub const DEFAULT_PINNED_HOST_BUDGET_PCT: u64 = 70;

/// Host-RAM OS headroom floor (`8 GiB`) reserved on hosts with `>= 32 GiB` total RAM.
pub const PINNED_HOST_OS_FLOOR_STANDARD_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// Host-RAM OS headroom floor (`4 GiB`) reserved on low-RAM hosts (`< 32 GiB` total RAM).
pub const PINNED_HOST_OS_FLOOR_SMALL_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Host-RAM threshold (`32 GiB`) separating the 4 GiB and 8 GiB OS headroom floors.
pub const PINNED_HOST_OS_FLOOR_THRESHOLD_BYTES: u64 = 32 * 1024 * 1024 * 1024;

/// Legacy upper-tier constant preserved for API compatibility (`96 GiB`).
pub const MAX_DEFAULT_PINNED_HOST_BUDGET_LARGE_BYTES: usize = 96 * 1024 * 1024 * 1024;

/// Legacy small-tier constant preserved for API compatibility (`20 GiB`).
pub const MAX_DEFAULT_PINNED_HOST_BUDGET_SMALL_BYTES: usize = 20 * 1024 * 1024 * 1024;

/// Legacy host-RAM tier threshold preserved for API compatibility (`64 GiB`).
pub const LARGE_HOST_RAM_THRESHOLD_BYTES: u64 = 64 * 1024 * 1024 * 1024;

/// Upper ceiling for the process-wide default pinned host-RAM budget (`96 GiB`).
pub const MAX_DEFAULT_PINNED_HOST_BUDGET_BYTES: usize =
    MAX_DEFAULT_PINNED_HOST_BUDGET_LARGE_BYTES;

/// Additional admission floor (`0 B`) applied on top of `varena::ledger::host::admission`.
///
/// `varena::ledger::host::admission` already subtracts the live OS/cgroup safety reserve before
/// returning `admission_bytes`, matching `crates/llm/src/allocator.rs` (`LLM_PINNED_HOST_SAFETY_FLOOR_BYTES = 0`)
/// without stacking a redundant hardcoded 6 GiB double-floor.
pub const PINNED_HOST_SAFETY_FLOOR_BYTES: u64 = 0;

/// Conservative fallback cap when total host RAM cannot be queried from the OS.
const FALLBACK_DEFAULT_PINNED_HOST_BUDGET_BYTES: usize = 12 * 1024 * 1024 * 1024;

/// Environment variable overriding the process-wide pinned host-RAM cap in MiB (e.g. `4096` or `0`).
pub const PINNED_HOST_BUDGET_ENV: &str = "COZY_PINNED_HOST_BUDGET_MIB";

/// Process-wide atomic cap on page-locked (`cuMemHostAlloc`) host memory backed by
/// [`varena::PinnedHostBudget`].
pub use varena::host_cache::{
    PinnedHostBudget as GlobalPinnedHostBudget, PinnedHostReservation,
    compute_host_cache_limit_bytes as compute_default_pinned_host_budget_bytes,
    global_pinned_host_budget, host_admission_allows as host_admission_allows_pin,
    live_host_admission_allows as live_host_admission_allows_pin,
};

#[cfg(test)]
fn parse_proc_meminfo_total_bytes(meminfo: &str) -> Option<u64> {
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kib = rest.split_whitespace().next()?.parse::<u64>().ok()?;
            return Some(kib.saturating_mul(1024));
        }
    }
    None
}

/// Promotion policy for `DirectChunkSource`:
/// - Cold load (`prev_fills == 0`) on `FullResident` (`streaming_hint == false`): returns `false`
///   so fully resident models on large GPUs pin **0 bytes**.
/// - Refill (`prev_fills >= 1`) after VMM eviction/demotion OR active streaming
///   (`streaming_hint == true`): returns `true` so subsequent refills run at full pinned PCIe DMA
///   speed (`Fill::into_async`, zero `pread`, zero `stream_synchronize`).
#[inline]
pub fn should_promote_direct_fill(prev_fills: u64, streaming_hint: bool) -> bool {
    prev_fills >= 1 || streaming_hint
}

/// Class-aware promotion policy for `DirectChunkSource::fill` (Owner decision 2026-12-21):
/// - Cold first load (`prev_fills == 0`): ALWAYS returns `false` so Step-1 loads stream directly
///   through the pre-allocated ping-pong staging ring (overlapping parallel pageable-bounce
///   `pread` with async H2D DMA) with **ZERO synchronous per-block `cuMemHostAlloc` stalls** and
///   **ZERO pinned host RAM wasted on `FullResident` / `LoopPrefix` blocks**.
/// - Actual refill (`prev_fills >= 1`, i.e. a `StreamTail` or evicted block returning to VRAM):
///   returns `true` so it promotes ONCE from warm OS page cache into `SharedPinnedHostWeightCache`
///   and every subsequent refill runs at full PCIe Gen4/5 DMA speed with ZERO disk I/O!
#[inline]
pub fn should_promote_direct_fill_on_pass(
    prev_fills: u64,
    _streaming_hint: bool,
    _pin_class: varena::PinClass,
) -> bool {
    prev_fills >= 1
}

/// Chunk size (`4 MiB`) for each reusable pageable bounce buffer used to stage OS `pread()`
/// calls before copying into `cuMemHostAlloc` DMA-pinned pages (eliminates the ~200x Linux VFIO
/// throughput collapse observed when `pread()` targets NVIDIA DMA-pinned memory directly).
pub const PAGEABLE_BOUNCE_CHUNK_BYTES: usize = 4 * 1024 * 1024;

const MAX_POOLED_BOUNCE_BUFS: usize = 8;
const MIN_POOLED_BOUNCE_BYTES: usize = 64 * 1024;

/// Bounded process-wide pool of pre-faulted ordinary pageable `Vec<u8>` bounce buffers.
///
/// Guarantees:
/// 1. OS `pread()` NEVER writes directly into `cuMemHostAlloc` DMA-pinned pages (preserving
///    3–7 GB/s NVMe throughput on cloud VFIO GPUs instead of 16 MB/s).
/// 2. Workers reuse already-faulted pageable buffers across windows/blocks without `mmap`/`munmap`
///    minor page-fault storms (bounded strictly to `MAX_POOLED_BOUNCE_BUFS * 4 MiB = 32 MiB`).
pub struct PageableBouncePool {
    buffers: Mutex<Vec<Vec<u8>>>,
}

impl Default for PageableBouncePool {
    fn default() -> Self {
        Self::new()
    }
}

impl PageableBouncePool {
    pub fn new() -> Self {
        Self {
            buffers: Mutex::new(Vec::with_capacity(MAX_POOLED_BOUNCE_BUFS)),
        }
    }

    /// Check out a reusable pageable bounce buffer of at least `desired_len.min(PAGEABLE_BOUNCE_CHUNK_BYTES)` bytes.
    pub fn checkout(&self, desired_len: usize) -> BounceBufGuard<'_> {
        let target = desired_len.clamp(MIN_POOLED_BOUNCE_BYTES, PAGEABLE_BOUNCE_CHUNK_BYTES);
        let mut buf = self
            .buffers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop()
            .unwrap_or_else(|| vec![0u8; target]);
        if buf.len() < target {
            buf.resize(target, 0);
        }
        BounceBufGuard {
            pool: self,
            buf: Some(buf),
        }
    }

    /// Number of idle reusable bounce buffers currently parked in this pool.
    pub fn pooled_count(&self) -> usize {
        self.buffers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }
}

/// RAII checkout guard returning a pageable bounce buffer to [`PageableBouncePool`] on drop.
pub struct BounceBufGuard<'a> {
    pool: &'a PageableBouncePool,
    buf: Option<Vec<u8>>,
}

impl BounceBufGuard<'_> {
    #[inline]
    pub fn as_mut_vec(&mut self) -> &mut Vec<u8> {
        self.buf.as_mut().expect("BounceBufGuard buffer live")
    }
}

impl Drop for BounceBufGuard<'_> {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take()
            && buf.capacity() <= PAGEABLE_BOUNCE_CHUNK_BYTES + (64 * 1024)
        {
            let mut pool = self.pool.buffers.lock().unwrap_or_else(|e| e.into_inner());
            if pool.len() < MAX_POOLED_BOUNCE_BUFS {
                pool.push(buf);
            }
        }
    }
}

static GLOBAL_PAGEABLE_BOUNCE_POOL: OnceLock<PageableBouncePool> = OnceLock::new();

/// Process-wide reusable pageable bounce buffer pool (`<= 32 MiB` bounded RAM).
pub fn global_pageable_bounce_pool() -> &'static PageableBouncePool {
    GLOBAL_PAGEABLE_BOUNCE_POOL.get_or_init(PageableBouncePool::new)
}

static PINNED_SLAB_LRU_CLOCK: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_pinned_lru_gen() -> u64 {
    PINNED_SLAB_LRU_CLOCK.fetch_add(1, Ordering::Relaxed)
}

/// Type-erased evictable pinned host-RAM slot tracked by [`PinnedSlabRegistry`].
///
/// Evicting a slot drops its pinned payload (crediting [`GlobalPinnedHostBudget`] back) while
/// preserving the owning `DirectChunkSource` so subsequent fills degrade cleanly to chunk reads
/// with zero run failure.
pub trait EvictablePinnedEntry: Send + Sync {
    /// Pinned bytes currently held by this slot (`0` when unpopulated or evicted).
    fn pinned_bytes(&self) -> usize;
    /// Monotonic LRU touch generation (smaller = older = evicted first).
    fn last_used_gen(&self) -> u64;
    /// Owner/set identifier (e.g. model set name) used to prevent self-eviction thrashing and
    /// honor `exclude_owner` during host-RAM trimming.
    fn owner_tag(&self) -> &str;
    /// Whether this slot should be protected when `exclude` is passed to an eviction call.
    fn matches_exclude(&self, exclude: &str) -> bool {
        owner_matches_exclude(self.owner_tag(), exclude)
    }
    /// Drop any pinned payload held by this slot and return exact bytes released.
    fn evict_pinned(&self) -> usize;
}

/// Evictable pinned host-RAM backing slot with atomic LRU generation tracking.
///
/// Generic over payload type `T` so CUDA `PinnedHostBuf` slabs and CPU unit tests exercise the
/// exact same lock-free read / LRU touch / safe-eviction state machine.
pub struct EvictablePinnedSlot<T> {
    owner: String,
    byte_len: usize,
    last_used: AtomicU64,
    payload: RwLock<Option<T>>,
}

/// Build the per-checkpoint, per-component owner tag attached to a `DirectChunkSource`'s
/// evictable pinned host-RAM slot (`"{checkpoint_sha256}:{component}:{set_name}"`).
///
/// Distinct from `varena`'s region `set_name` (`"denoise"` / `"pinned"`) so sibling models using
/// the same `set_name` can evict each other's stale pinned slabs while still preventing Belady
/// self-eviction within a single model's block sweep and matching checkpoint-SHA exclusions in
/// `cozy-runtime::enforce_host_ram_budget_excluding`.
pub fn direct_pinned_owner_tag(checkpoint_sha256: &str, component: &str, set_name: &str) -> String {
    format!("{checkpoint_sha256}:{component}:{set_name}")
}

/// Payload stored inside an [`EvictablePinnedSlot`] that reports the exact byte count actually
/// released when its handle is dropped (returning `0` when another `Arc` clone — such as a
/// deduplicated `HostSlab` or an in-flight `RetainedAsyncFill` — still keeps the underlying
/// pinned memory alive).
pub trait PinnedBackingPayload: Clone + Send + Sync {
    /// Whether this handle currently holds the sole strong reference to its underlying pinned
    /// host allocation, so dropping it will immediately free the physical pinned bytes (`RS-11`).
    fn is_sole_owner(&self) -> bool {
        true
    }

    /// Drop `self` and return exact bytes actually freed (never phantom bytes for shared slabs).
    fn drop_and_measure_freed(self, expected_bytes: usize) -> usize;
}

impl PinnedBackingPayload for Arc<PinnedHostReservation> {
    fn is_sole_owner(&self) -> bool {
        Arc::strong_count(self) == 1
    }

    fn drop_and_measure_freed(self, _expected_bytes: usize) -> usize {
        match Arc::try_unwrap(self) {
            Ok(res) => {
                let bytes = res.bytes();
                drop(res);
                bytes
            }
            Err(shared) => {
                drop(shared);
                0
            }
        }
    }
}

impl<T: PinnedBackingPayload> EvictablePinnedSlot<T> {
    pub fn new(owner: String, byte_len: usize) -> Self {
        Self {
            owner,
            byte_len,
            last_used: AtomicU64::new(0),
            payload: RwLock::new(None),
        }
    }

    #[inline]
    pub fn owner(&self) -> &str {
        &self.owner
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Check whether a pinned payload is currently cached.
    pub fn is_present(&self) -> bool {
        self.payload
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    /// Return a cloned handle to the cached pinned payload and bump its LRU touch generation.
    pub fn get_and_touch(&self) -> Option<T> {
        let guard = self.payload.read().unwrap_or_else(|e| e.into_inner());
        let val = guard.as_ref().cloned()?;
        self.last_used.store(next_pinned_lru_gen(), Ordering::Release);
        Some(val)
    }

    /// Store `value` in this slot and bump its LRU touch generation, dropping any replaced
    /// payload strictly outside the `RwLock` so `cuMemFreeHost` never runs under the lock.
    pub fn set(&self, value: T) {
        let old = {
            let mut guard = self.payload.write().unwrap_or_else(|e| e.into_inner());
            let prev = guard.replace(value);
            self.last_used.store(next_pinned_lru_gen(), Ordering::Release);
            prev
        };
        drop(old);
    }
}

impl<T: PinnedBackingPayload> EvictablePinnedEntry for EvictablePinnedSlot<T> {
    fn pinned_bytes(&self) -> usize {
        if self.is_present() {
            self.byte_len
        } else {
            0
        }
    }

    fn last_used_gen(&self) -> u64 {
        self.last_used.load(Ordering::Acquire)
    }

    fn owner_tag(&self) -> &str {
        &self.owner
    }

    fn evict_pinned(&self) -> usize {
        let prev = {
            let mut guard = self.payload.write().unwrap_or_else(|e| e.into_inner());
            guard.take()
        };
        if let Some(payload) = prev {
            self.last_used.store(0, Ordering::Release);
            payload.drop_and_measure_freed(self.byte_len)
        } else {
            0
        }
    }
}

/// Global LRU registry of evictable pinned host-RAM weight slabs attached to `DirectChunkSource`s.
#[derive(Default)]
pub struct PinnedSlabRegistry {
    entries: Mutex<Vec<Weak<dyn EvictablePinnedEntry>>>,
}

impl PinnedSlabRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a weak reference to an evictable pinned slot (pruning dead weak references).
    pub fn register(&self, entry: Weak<dyn EvictablePinnedEntry>) {
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if entries.len() >= 64 {
            entries.retain(|w| w.strong_count() > 0);
        }
        entries.push(entry);
    }

    fn live_entries(&self) -> Vec<Arc<dyn EvictablePinnedEntry>> {
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let mut live = Vec::with_capacity(entries.len());
        entries.retain(|w| {
            if let Some(strong) = w.upgrade() {
                live.push(strong);
                true
            } else {
                false
            }
        });
        live
    }

    /// Total bytes currently pinned across all live registered evictable slots.
    pub fn total_pinned_bytes(&self) -> usize {
        self.live_entries()
            .into_iter()
            .map(|e| e.pinned_bytes())
            .fold(0usize, usize::saturating_add)
    }

    /// Evict least-recently-used pinned slabs until at least `target_free_bytes` are actually freed
    /// (or no eligible pinned slabs remain), skipping any slot whose owner matches any entry in
    /// `exclude_owners`.
    pub fn evict_to_fit_excluding_any(
        &self,
        target_free_bytes: usize,
        exclude_owners: &[&str],
    ) -> usize {
        if target_free_bytes == 0 {
            return 0;
        }
        let mut candidates: Vec<(u64, Arc<dyn EvictablePinnedEntry>)> = self
            .live_entries()
            .into_iter()
            .filter(|e| {
                e.pinned_bytes() > 0
                    && !exclude_owners
                        .iter()
                        .any(|ex| e.matches_exclude(ex))
            })
            .map(|e| (e.last_used_gen(), e))
            .collect();
        candidates.sort_by_key(|(gen_num, _)| *gen_num);

        let mut freed = 0usize;
        for (_, entry) in candidates {
            if freed >= target_free_bytes {
                break;
            }
            freed = freed.saturating_add(entry.evict_pinned());
        }
        freed
    }

    /// Evict least-recently-used pinned slabs until at least `target_free_bytes` are actually freed
    /// (or no eligible pinned slabs remain), skipping any slot whose owner matches `exclude_owner`.
    pub fn evict_to_fit(&self, target_free_bytes: usize, exclude_owner: Option<&str>) -> usize {
        match exclude_owner {
            Some(ex) => self.evict_to_fit_excluding_any(target_free_bytes, &[ex]),
            None => self.evict_to_fit_excluding_any(target_free_bytes, &[]),
        }
    }

    /// Evict ALL eligible pinned slabs (skipping `exclude_owner` when provided).
    pub fn evict_all(&self, exclude_owner: Option<&str>) -> usize {
        self.evict_to_fit(usize::MAX, exclude_owner)
    }

    /// Evict pinned slabs matching any owner in `owners` while sparing any in `exclude_owners`.
    pub fn evict_matching_owners_excluding(&self, owners: &[&str], exclude_owners: &[&str]) -> usize {
        if owners.is_empty() { return 0; }
        self.live_entries().into_iter().filter(|e| {
            e.pinned_bytes() > 0
                && owners.iter().any(|o| e.matches_exclude(o))
                && !exclude_owners.iter().any(|ex| e.matches_exclude(ex))
        }).fold(0usize, |freed, e| freed.saturating_add(e.evict_pinned()))
    }
}

#[inline]
fn owner_matches_exclude(owner_tag: &str, exclude: &str) -> bool {
    if exclude.is_empty() {
        return false;
    }
    if owner_tag == exclude {
        return true;
    }
    if let Some(rest) = owner_tag.strip_prefix(exclude) {
        return matches!(rest.as_bytes().first(), Some(b':' | b'/' | b'.'));
    }
    false
}

static GLOBAL_PINNED_SLAB_REGISTRY: OnceLock<PinnedSlabRegistry> = OnceLock::new();

/// Process-wide singleton registry of evictable pinned host-RAM slabs attached to
/// `DirectChunkSource`s.
pub fn global_pinned_slab_registry() -> &'static PinnedSlabRegistry {
    GLOBAL_PINNED_SLAB_REGISTRY.get_or_init(PinnedSlabRegistry::new)
}

/// Evict least-recently-used demoted/streamed pinned host-RAM slabs until at least
/// `target_free_bytes` have been released back to the OS and [`GlobalPinnedHostBudget`].
pub fn evict_pinned_host_slabs_to_fit(target_free_bytes: usize) -> usize {
    global_pinned_slab_registry().evict_to_fit(target_free_bytes, None)
}

/// Same as [`evict_pinned_host_slabs_to_fit`], while protecting slabs belonging to `exclude_owner`.
pub fn evict_pinned_host_slabs_to_fit_excluding(
    target_free_bytes: usize,
    exclude_owner: Option<&str>,
) -> usize {
    global_pinned_slab_registry().evict_to_fit(target_free_bytes, exclude_owner)
}

/// Same as [`evict_pinned_host_slabs_to_fit`], while protecting slabs matching any owner prefix
/// in `exclude_owners` (e.g. all checkpoint SHAs belonging to an incoming construction).
pub fn evict_pinned_host_slabs_to_fit_excluding_any(
    target_free_bytes: usize,
    exclude_owners: &[&str],
) -> usize {
    global_pinned_slab_registry().evict_to_fit_excluding_any(target_free_bytes, exclude_owners)
}

/// Evict pinned host-RAM slabs matching any prefix in `owners` while sparing `exclude_owners`.
pub fn evict_pinned_host_slabs_for_owners_excluding(owners: &[&str], exclude_owners: &[&str]) -> usize {
    let freed = global_pinned_slab_registry().evict_matching_owners_excluding(owners, exclude_owners);
    #[cfg(feature = "cuda")]
    if freed > 0 { varena_bind::prune_shared_pinned_host_weight_cache_if_init(); }
    freed
}

/// Evict ALL demoted/streamed pinned host-RAM slabs globally, degrading cleanly to
/// `DirectChunkSource` chunk streaming.
pub fn evict_all_demoted_pinned_slabs() -> usize {
    global_pinned_slab_registry().evict_all(None)
}

/// Current total bytes held in evictable demoted/streamed pinned host-RAM slabs.
pub fn demoted_pinned_host_slab_bytes() -> usize {
    global_pinned_slab_registry().total_pinned_bytes()
}

/// Trim least-recently-used demoted/streamed pinned host-RAM slabs whenever live
/// `varena::ledger::host::admission` falls below [`PINNED_HOST_SAFETY_FLOOR_BYTES`] (`0 B`, on top
/// of `admission`'s OS/cgroup reserve), protecting slabs owned by `exclude_owner`. Returns exact
/// bytes released.
pub fn trim_pinned_host_slabs_to_safety_floor_excluding(exclude_owner: Option<&str>) -> usize {
    match exclude_owner {
        Some(ex) => trim_pinned_host_slabs_to_safety_floor_excluding_any(&[ex]),
        None => trim_pinned_host_slabs_to_safety_floor_excluding_any(&[]),
    }
}

/// Same as [`trim_pinned_host_slabs_to_safety_floor_excluding`], while protecting slabs matching
/// any owner prefix in `exclude_owners`.
pub fn trim_pinned_host_slabs_to_safety_floor_excluding_any(exclude_owners: &[&str]) -> usize {
    let now = varena::ledger::host::budget();
    let avail = varena::ledger::host::admission(&now);
    if avail == i64::MAX {
        return 0;
    }
    let floor = PINNED_HOST_SAFETY_FLOOR_BYTES as i64;
    if avail >= floor {
        return 0;
    }
    let shortfall = usize::try_from(floor.saturating_sub(avail)).unwrap_or(usize::MAX);
    global_pinned_slab_registry().evict_to_fit_excluding_any(shortfall, exclude_owners)
}

/// Process-wide composite key identifying one packed weight region inside
/// [`SharedPinnedHostWeightCache`] (`xs-262`).
///
/// Keyed by `(checkpoint_digest, component_name, block_region_key, byte_len)` so every GPU
/// (`Engine`) in a multi-GPU `cozy-runtime` process reuses the exact same portable
/// (`CU_MEMHOSTALLOC_PORTABLE`) pinned host-RAM copy across GPU switches and VRAM evictions
/// instead of re-reading tens of GiB from disk.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SharedPinnedRegionKey {
    pub checkpoint_digest: String,
    pub component_name: String,
    pub block_region_key: String,
    pub byte_len: usize,
}

impl SharedPinnedRegionKey {
    pub fn new(
        checkpoint_digest: impl Into<String>,
        component_name: impl Into<String>,
        block_region_key: impl Into<String>,
        byte_len: usize,
    ) -> Self {
        Self {
            checkpoint_digest: checkpoint_digest.into(),
            component_name: component_name.into(),
            block_region_key: block_region_key.into(),
            byte_len,
        }
    }
}

/// Snapshot of process-wide [`SharedPinnedHostWeightCache`] residency and cross-GPU reuse metrics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SharedPinnedHostCacheStats {
    /// Total key mappings currently tracked in the cache (including registered unpopulated slots).
    pub tracked_keys: usize,
    /// Number of unique slots currently holding a populated pinned host-RAM payload.
    pub populated_slabs: usize,
    /// Total bytes currently held by populated slots (unique slabs counted once).
    pub cached_bytes: usize,
    /// Cumulative cache hits serving an already-pinned portable host copy across GPUs or reloads.
    pub hits: u64,
    /// Cumulative lookups where no pinned host copy was present.
    pub misses: u64,
    /// Subset of hits deduplicated across distinct checkpoints via identical `content_sha`.
    pub content_dedup_hits: u64,
    /// Cumulative insertions/promotions of pinned host slabs into the cache.
    pub inserts: u64,
    /// Cumulative LRU evictions triggered under host-RAM or pinned-budget pressure.
    pub evictions: u64,
    /// Cumulative bytes actually freed by LRU evictions.
    pub evicted_bytes: u64,
}

#[derive(Default)]
struct SharedPinnedCacheMetrics {
    populated_slabs: AtomicUsize,
    cached_bytes: AtomicUsize,
    hits: AtomicU64,
    misses: AtomicU64,
    content_dedup_hits: AtomicU64,
    inserts: AtomicU64,
    evictions: AtomicU64,
    evicted_bytes: AtomicU64,
}

/// One content-addressed, LRU-evictable slot inside [`SharedPinnedHostWeightCache`].
///
/// Multiple GPUs (`Engine`s) and multiple checkpoints sharing the same `(content_sha, byte_len)`
/// hold `Arc<SharedPinnedSlot<T>>` references to the **exact same** slot, so physical pinned host
/// RAM is allocated ONCE, counted ONCE in [`PinnedSlabRegistry`], and stays cached across
/// per-GPU `BoundBlockRegion` drops until evicted under host-RAM or budget pressure.
pub struct SharedPinnedSlot<T> {
    key: SharedPinnedRegionKey,
    content_sha: Option<ChunkSha256>,
    owner_tag: String,
    extra_owners: RwLock<Vec<String>>,
    last_used: AtomicU64,
    payload: RwLock<Option<T>>,
    metrics: Arc<SharedPinnedCacheMetrics>,
}

impl<T: PinnedBackingPayload> SharedPinnedSlot<T> {
    #[inline]
    pub fn key(&self) -> &SharedPinnedRegionKey {
        &self.key
    }

    #[inline]
    pub fn content_sha(&self) -> Option<ChunkSha256> {
        self.content_sha
    }

    #[inline]
    pub fn owner_tag(&self) -> &str {
        &self.owner_tag
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.key.byte_len
    }

    /// Record an additional checkpoint/model owner tag referencing this deduplicated slot so
    /// excluding that checkpoint during LRU trim protects the shared slab as well.
    pub fn add_owner_alias(&self, owner: &str) {
        if owner.is_empty() || owner == self.owner_tag {
            return;
        }
        {
            let guard = self.extra_owners.read().unwrap_or_else(|e| e.into_inner());
            if guard.iter().any(|existing| existing == owner) {
                return;
            }
        }
        let mut guard = self.extra_owners.write().unwrap_or_else(|e| e.into_inner());
        if !guard.iter().any(|existing| existing == owner) {
            guard.push(owner.to_owned());
        }
    }

    /// Check whether a pinned payload is currently resident in this shared slot.
    pub fn is_present(&self) -> bool {
        self.payload
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    /// Return a cloned handle to the cached pinned payload, bump its LRU touch generation, and
    /// record a cache hit.
    pub fn get_and_touch(&self) -> Option<T> {
        let guard = self.payload.read().unwrap_or_else(|e| e.into_inner());
        let val = guard.as_ref().cloned()?;
        self.last_used
            .store(next_pinned_lru_gen(), Ordering::Release);
        self.metrics.hits.fetch_add(1, Ordering::Relaxed);
        Some(val)
    }

    /// Store `value` in this shared slot, bump its LRU touch generation, and update cache
    /// accounting — dropping any replaced payload strictly outside the `RwLock`.
    pub fn set(&self, value: T) {
        let old = {
            let mut guard = self.payload.write().unwrap_or_else(|e| e.into_inner());
            let prev = guard.replace(value);
            self.last_used
                .store(next_pinned_lru_gen(), Ordering::Release);
            if prev.is_none() {
                self.metrics
                    .populated_slabs
                    .fetch_add(1, Ordering::AcqRel);
                self.metrics
                    .cached_bytes
                    .fetch_add(self.key.byte_len, Ordering::AcqRel);
            }
            self.metrics.inserts.fetch_add(1, Ordering::Relaxed);
            prev
        };
        drop(old);
    }
}

impl<T: PinnedBackingPayload> EvictablePinnedEntry for SharedPinnedSlot<T> {
    fn pinned_bytes(&self) -> usize {
        if self.is_present() {
            self.key.byte_len
        } else {
            0
        }
    }

    fn last_used_gen(&self) -> u64 {
        self.last_used.load(Ordering::Acquire)
    }

    fn owner_tag(&self) -> &str {
        &self.owner_tag
    }

    fn matches_exclude(&self, exclude: &str) -> bool {
        if owner_matches_exclude(&self.owner_tag, exclude) {
            return true;
        }
        let guard = self.extra_owners.read().unwrap_or_else(|e| e.into_inner());
        guard
            .iter()
            .any(|extra| owner_matches_exclude(extra, exclude))
    }

    fn evict_pinned(&self) -> usize {
        let prev = {
            let mut guard = self.payload.write().unwrap_or_else(|e| e.into_inner());
            let Some(ref current) = *guard else {
                return 0;
            };
            // RS-11: Skip entries still held by live `Packed` regions or in-flight async DMA
            // transfers so live entries are never evicted from the cache index while freeing 0 B.
            if !current.is_sole_owner() {
                return 0;
            }
            let taken = guard.take();
            if taken.is_some() {
                self.last_used.store(0, Ordering::Release);
                self.metrics
                    .populated_slabs
                    .fetch_sub(1, Ordering::AcqRel);
                self.metrics
                    .cached_bytes
                    .fetch_sub(self.key.byte_len, Ordering::AcqRel);
            }
            taken
        };
        if let Some(payload) = prev {
            let freed = payload.drop_and_measure_freed(self.key.byte_len);
            self.metrics.evictions.fetch_add(1, Ordering::Relaxed);
            self.metrics
                .evicted_bytes
                .fetch_add(freed as u64, Ordering::Relaxed);
            freed
        } else {
            0
        }
    }
}

impl<T> Drop for SharedPinnedSlot<T> {
    fn drop(&mut self) {
        if self
            .payload
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
        {
            self.metrics
                .populated_slabs
                .fetch_sub(1, Ordering::AcqRel);
            self.metrics
                .cached_bytes
                .fetch_sub(self.key.byte_len, Ordering::AcqRel);
        }
    }
}

enum SharedRegistryTarget {
    Global,
    Local(Arc<PinnedSlabRegistry>),
}

struct SharedPinnedCacheMaps<T> {
    by_key: HashMap<SharedPinnedRegionKey, Arc<SharedPinnedSlot<T>>>,
    by_content_sha: HashMap<(ChunkSha256, usize), Weak<SharedPinnedSlot<T>>>,
    /// Number of newly inserted keys since the last empty-slot prune pass (keeps lookups O(1)
    /// and amortizes pruning to O(1) per insert even with >=128 live entries; Codex §10).
    inserts_since_prune: usize,
}

fn prune_empty_unreferenced_locked<T: PinnedBackingPayload>(
    maps: &mut SharedPinnedCacheMaps<T>,
) -> usize {
    maps.inserts_since_prune = 0;
    let mut empty_internal_counts: HashMap<usize, usize> = HashMap::new();
    for slot in maps.by_key.values() {
        if !slot.is_present() {
            let ptr = Arc::as_ptr(slot) as usize;
            *empty_internal_counts.entry(ptr).or_insert(0) += 1;
        }
    }
    if empty_internal_counts.is_empty() {
        maps.by_content_sha.retain(|_, w| w.strong_count() > 0);
        return 0;
    }
    let before = maps.by_key.len();
    maps.by_key.retain(|_, slot| {
        let ptr = Arc::as_ptr(slot) as usize;
        let Some(&internal_refs) = empty_internal_counts.get(&ptr) else {
            return true;
        };
        slot.is_present() || Arc::strong_count(slot) > internal_refs
    });
    let removed = before.saturating_sub(maps.by_key.len());
    maps.by_content_sha.retain(|_, w| w.strong_count() > 0);
    removed
}

/// Per-process / per-machine content-addressed shared pinned host-RAM weight pool (`xs-262`).
///
/// Retains strong references to portable (`CU_MEMHOSTALLOC_PORTABLE`) pinned host-RAM weight slabs
/// keyed by `(checkpoint_digest, component_name, block_region_key, byte_len)` (plus secondary
/// deduplication by immutable TensorFS `(content_sha, byte_len)`). Every GPU in a multi-GPU
/// process shares ONE pinned host copy per checkpoint and reloads over PCIe (~15–25 GB/s) across
/// GPU switches or VRAM evictions instead of re-reading from disk (~0.7 GB/s), while evicting
/// least-recently-used slabs cleanly under [`varena::ledger::host::admission`] and
/// [`GlobalPinnedHostBudget`] pressure.
pub struct SharedPinnedHostWeightCache<T> {
    maps: Mutex<SharedPinnedCacheMaps<T>>,
    metrics: Arc<SharedPinnedCacheMetrics>,
    registry: SharedRegistryTarget,
}

impl<T: PinnedBackingPayload + 'static> Default for SharedPinnedHostWeightCache<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: PinnedBackingPayload + 'static> SharedPinnedHostWeightCache<T> {
    /// Create an isolated cache backed by its own local [`PinnedSlabRegistry`] (ideal for tests).
    pub fn new() -> Self {
        Self::with_registry(Arc::new(PinnedSlabRegistry::new()))
    }

    /// Create a cache registering all slots in the caller-supplied [`PinnedSlabRegistry`].
    pub fn with_registry(registry: Arc<PinnedSlabRegistry>) -> Self {
        Self {
            maps: Mutex::new(SharedPinnedCacheMaps {
                by_key: HashMap::new(),
                by_content_sha: HashMap::new(),
                inserts_since_prune: 0,
            }),
            metrics: Arc::new(SharedPinnedCacheMetrics::default()),
            registry: SharedRegistryTarget::Local(registry),
        }
    }

    /// Create a cache registering all slots in the process-wide [`global_pinned_slab_registry`],
    /// so all host-RAM pressure trimmers (`evict_pinned_host_slabs_to_fit*`,
    /// `trim_pinned_host_slabs_to_safety_floor*`) automatically evict stale entries in global LRU
    /// order.
    pub fn with_global_registry() -> Self {
        Self {
            maps: Mutex::new(SharedPinnedCacheMaps {
                by_key: HashMap::new(),
                by_content_sha: HashMap::new(),
                inserts_since_prune: 0,
            }),
            metrics: Arc::new(SharedPinnedCacheMetrics::default()),
            registry: SharedRegistryTarget::Global,
        }
    }

    #[inline]
    fn registry(&self) -> &PinnedSlabRegistry {
        match &self.registry {
            SharedRegistryTarget::Global => global_pinned_slab_registry(),
            SharedRegistryTarget::Local(reg) => reg,
        }
    }

    /// Snapshot current residency, hit/miss, deduplication, and eviction statistics.
    pub fn stats(&self) -> SharedPinnedHostCacheStats {
        let tracked_keys = self
            .maps
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .by_key
            .len();
        SharedPinnedHostCacheStats {
            tracked_keys,
            populated_slabs: self.metrics.populated_slabs.load(Ordering::Acquire),
            cached_bytes: self.metrics.cached_bytes.load(Ordering::Acquire),
            hits: self.metrics.hits.load(Ordering::Acquire),
            misses: self.metrics.misses.load(Ordering::Acquire),
            content_dedup_hits: self.metrics.content_dedup_hits.load(Ordering::Acquire),
            inserts: self.metrics.inserts.load(Ordering::Acquire),
            evictions: self.metrics.evictions.load(Ordering::Acquire),
            evicted_bytes: self.metrics.evicted_bytes.load(Ordering::Acquire),
        }
    }

    /// Look up or create the shared [`SharedPinnedSlot`] for `(key, content_sha)`.
    ///
    /// If another GPU or a prior load already created (and/or populated) a slot for `key` — or for
    /// the exact same immutable `(content_sha, key.byte_len)` — returns that shared `Arc` with
    /// zero duplicate allocation and registers `owner_tag` as a protected alias.
    pub fn get_or_create_slot(
        &self,
        key: SharedPinnedRegionKey,
        content_sha: Option<ChunkSha256>,
        owner_tag: String,
    ) -> Arc<SharedPinnedSlot<T>> {
        let created = {
            let mut maps = self.maps.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(slot) = maps.by_key.get(&key).cloned() {
                slot.add_owner_alias(&owner_tag);
                if let Some(sha) = content_sha {
                    maps.by_content_sha
                        .entry((sha, key.byte_len))
                        .or_insert_with(|| Arc::downgrade(&slot));
                }
                return slot;
            }
            if let Some(sha) = content_sha
                && let Some(existing) = maps
                    .by_content_sha
                    .get(&(sha, key.byte_len))
                    .and_then(Weak::upgrade)
            {
                existing.add_owner_alias(&owner_tag);
                maps.by_key.insert(key, Arc::clone(&existing));
                maps.inserts_since_prune += 1;
                return existing;
            }
            // Amortized O(1) periodic prune ONLY on new slot insertion (never on hot lookups).
            let prune_interval = (maps.by_key.len() / 2).max(64);
            if maps.by_key.len() >= 128 && maps.inserts_since_prune >= prune_interval {
                let _ = prune_empty_unreferenced_locked(&mut maps);
            }
            let slot = Arc::new(SharedPinnedSlot {
                key: key.clone(),
                content_sha,
                owner_tag,
                extra_owners: RwLock::new(Vec::new()),
                last_used: AtomicU64::new(0),
                payload: RwLock::new(None),
                metrics: Arc::clone(&self.metrics),
            });
            if let Some(sha) = content_sha {
                maps.by_content_sha
                    .insert((sha, key.byte_len), Arc::downgrade(&slot));
            }
            maps.by_key.insert(key, Arc::clone(&slot));
            maps.inserts_since_prune += 1;
            slot
        };

        // Register strictly outside `self.maps` lock so lock ordering is always trivial.
        self.registry()
            .register(Arc::downgrade(&created) as Weak<dyn EvictablePinnedEntry>);
        created
    }

    /// Look up an already-populated pinned payload by `(key, content_sha)`, bumping its LRU
    /// generation on hit. Returns `None` on miss without allocating or mutating the map.
    pub fn get(&self, key: &SharedPinnedRegionKey, content_sha: Option<ChunkSha256>) -> Option<T> {
        let (slot_opt, from_sha) = {
            let maps = self.maps.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(slot) = maps.by_key.get(key) {
                (Some(Arc::clone(slot)), false)
            } else if let Some(sha) = content_sha {
                (
                    maps.by_content_sha
                        .get(&(sha, key.byte_len))
                        .and_then(Weak::upgrade),
                    true,
                )
            } else {
                (None, false)
            }
        };
        if let Some(slot) = slot_opt
            && let Some(val) = slot.get_and_touch()
        {
            if from_sha {
                self.metrics
                    .content_dedup_hits
                    .fetch_add(1, Ordering::Relaxed);
            }
            return Some(val);
        }
        self.metrics.misses.fetch_add(1, Ordering::Relaxed);
        None
    }

    /// Insert or update a populated pinned payload in the shared cache under `(key, content_sha)`.
    pub fn insert(
        &self,
        key: SharedPinnedRegionKey,
        content_sha: Option<ChunkSha256>,
        owner_tag: String,
        value: T,
    ) -> Arc<SharedPinnedSlot<T>> {
        let slot = self.get_or_create_slot(key, content_sha, owner_tag);
        slot.set(value);
        slot
    }

    /// Evict least-recently-used pinned slabs until at least `target_free_bytes` have been
    /// released (protecting any slot matching `exclude_owners`), then prune unreferenced empty
    /// map entries. Returns exact bytes freed.
    pub fn evict_lru_to_fit(&self, target_free_bytes: usize, exclude_owners: &[&str]) -> usize {
        let freed = self
            .registry()
            .evict_to_fit_excluding_any(target_free_bytes, exclude_owners);
        let _ = self.prune_empty_unreferenced();
        freed
    }

    /// Check whether `admission_bytes` (from `varena::ledger::host::admission`) allows pinning
    /// `bytes`, evicting least-recently-used cached slabs (excluding `exclude_owners`) when
    /// headroom is tight. Returns `true` if `bytes` fits directly or enough cached bytes were
    /// evicted to cover the shortfall.
    pub fn try_admit_or_evict(
        &self,
        bytes: usize,
        admission_bytes: i64,
        exclude_owners: &[&str],
    ) -> bool {
        if host_admission_allows_pin(admission_bytes, bytes) {
            return true;
        }
        let needed = (bytes as u64).saturating_add(PINNED_HOST_SAFETY_FLOOR_BYTES);
        let shortfall_u64 = if admission_bytes < 0 {
            needed.saturating_add(admission_bytes.unsigned_abs())
        } else {
            needed.saturating_sub(admission_bytes as u64)
        };
        let shortfall = usize::try_from(shortfall_u64).unwrap_or(usize::MAX);
        let freed = self.evict_lru_to_fit(shortfall, exclude_owners);
        (freed as u64) >= shortfall_u64
    }

    /// Live `varena::ledger::host::admission` variant of [`Self::try_admit_or_evict`]: queries
    /// live host RAM headroom, evicts stale LRU slabs if needed, and re-verifies live admission.
    pub fn try_admit_live_or_evict(&self, bytes: usize, exclude_owners: &[&str]) -> bool {
        let now = varena::ledger::host::budget();
        let admission = varena::ledger::host::admission(&now);
        if host_admission_allows_pin(admission, bytes) {
            return true;
        }
        let needed = (bytes as u64).saturating_add(PINNED_HOST_SAFETY_FLOOR_BYTES);
        let shortfall_u64 = if admission < 0 {
            needed.saturating_add(admission.unsigned_abs())
        } else {
            needed.saturating_sub(admission as u64)
        };
        let shortfall = usize::try_from(shortfall_u64).unwrap_or(usize::MAX);
        if self.evict_lru_to_fit(shortfall, exclude_owners) == 0 {
            return false;
        }
        live_host_admission_allows_pin(bytes)
    }

    /// Prune empty map entries whose underlying slot has no external holders (`BoundBlockRegion`s),
    /// returning the number of key mappings removed.
    pub fn prune_empty_unreferenced(&self) -> usize {
        let mut maps = self.maps.lock().unwrap_or_else(|e| e.into_inner());
        prune_empty_unreferenced_locked(&mut maps)
    }

    /// Evict every populated slot tracked by this cache and prune unreferenced map entries,
    /// returning exact bytes released.
    pub fn clear(&self) -> usize {
        let unique_slots: Vec<Arc<SharedPinnedSlot<T>>> = {
            let maps = self.maps.lock().unwrap_or_else(|e| e.into_inner());
            let mut seen = HashMap::with_capacity(maps.by_key.len());
            for slot in maps.by_key.values() {
                seen.entry(Arc::as_ptr(slot) as usize)
                    .or_insert_with(|| Arc::clone(slot));
            }
            seen.into_values().collect()
        };
        let mut freed = 0usize;
        for slot in unique_slots {
            freed = freed.saturating_add(slot.evict_pinned());
        }
        let _ = self.prune_empty_unreferenced();
        freed
    }
}

/// Detect and strictly validate the canonical quantization lane from a `cozytensors::format::Tensor`.
///
/// Enforces [`cozytensors::ExecLayout::validate_canonical`] so non-canonical wire encodings (such as
/// ComfyUI NVFP4 with `nibble_order="high_first"` or `scale_layout="cublas_128x4"`, or
/// compressed-tensors `global_scale="divide"`) fail loudly instead of silently corrupting inference.
pub fn quant_lane_from_tensor(tensor: &Tensor) -> Result<QuantLane> {
    if let Body::Encoded { encoding, parts } = &tensor.body
        && encoding.scheme == "fp8.tensorwise"
    {
        if !encoding.params.is_empty() {
            return Err(Error::Weights(format!(
                "tensor {:?}: fp8.tensorwise forbids params, found {:?}",
                tensor.key, encoding.params
            )));
        }
        for req_role in ["weight", "scale"] {
            if !parts.iter().any(|p| p.role == req_role) {
                return Err(Error::Weights(format!(
                    "tensor {:?}: encoding fp8.tensorwise missing required part role {req_role:?}",
                    tensor.key
                )));
            }
        }
        return Ok(QuantLane::Fp8Tensorwise);
    }

    match ExecLayout::validate_canonical(tensor).map_err(|e| Error::Weights(e.to_string()))? {
        ExecLayout::Plain(Dtype::BF16) => Ok(QuantLane::Bf16),
        ExecLayout::Plain(Dtype::F16) => Ok(QuantLane::Fp16),
        // small f32 buffers (e.g. norms/bn) ride in unquantized lane
        ExecLayout::Plain(Dtype::F32) => Ok(QuantLane::Bf16),
        // integer index/counter buffers (e.g. relative_position_index, bn.num_batches_tracked) ride verbatim in unquantized lane
        ExecLayout::Plain(Dtype::I64 | Dtype::I32) => Ok(QuantLane::Bf16),
        ExecLayout::Plain(Dtype::F8_E4M3 | Dtype::F8_E5M2) => Ok(QuantLane::Fp8Tensorwise),
        ExecLayout::Plain(other) => Err(Error::Weights(format!(
            "tensor {:?}: unsupported plain dtype {other}",
            tensor.key
        ))),
        ExecLayout::Int8ConvRot => Ok(QuantLane::Int8ConvRot),
        ExecLayout::Fp8Rowwise => Ok(QuantLane::Fp8Rowwise),
        ExecLayout::Nvfp4 => Ok(QuantLane::Nvfp4),
        ExecLayout::SvdqNvfp4 => Ok(QuantLane::SvdqNvfp4),
        ExecLayout::W4a8ConvRot => Ok(QuantLane::W4A8ConvRot),
        ExecLayout::Ggml(quant) => Err(Error::Weights(format!(
            "tensor {:?}: {} is a cozy-llama GGML lane, not a Strassen DiT lane",
            tensor.key,
            quant.scheme_name()
        ))),
    }
}

/// One stored byte range belonging to a resolved tensor (plain data or one encoded part).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundPart {
    /// Empty `""` for plain `Body::Data`, or the encoded part's role (`"weight"`, `"scale"`, etc.).
    pub role: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    /// Offset in bytes inside the owning `varena` `Region` (256-byte aligned).
    pub region_offset: u64,
    pub length: u64,
    /// Source location inside the `cozytensors` chunk table.
    pub chunk: u64,
    pub chunk_offset: u64,
}

/// One validated tensor bound into a `varena` `Region`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundTensor {
    pub key: String,
    pub logical_dtype: String,
    pub logical_shape: Vec<u64>,
    pub lane: QuantLane,
    pub stored_bytes: u64,
    pub logical_bytes: u64,
    pub parts: Vec<BoundPart>,
}

/// Packed layout of one `varena` `Region` (either the pinned shared group or one DiT block).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockRegionLayout {
    pub name: String,
    pub kind: BlockGroupKind,
    /// Packed aligned total size in bytes to reserve/map in `varena`.
    pub aligned_bytes: u64,
    pub raw_stored_bytes: u64,
    pub logical_bytes: u64,
    pub dominant_lane: QuantLane,
    pub tensors: Vec<BoundTensor>,
}

/// Complete resolved weight plan for a flagship DiT checkpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedModelWeights {
    pub component: String,
    pub dominant_lane: QuantLane,
    pub total_tensors: usize,
    pub total_stored_bytes: u64,
    pub total_logical_bytes: u64,
    pub pinned: BlockRegionLayout,
    pub blocks: Vec<BlockRegionLayout>,
}

impl ResolvedModelWeights {
    /// Repack all pinned and block regions using each tensor's logical BF16 byte size
    /// (preserving `chunk`/`chunk_offset` when already plain BF16, and resizing encoded tensors
    /// so TensorFS decoded BF16 bytes fit without overflow).
    pub fn repack_logical_bf16(&self) -> Self {
        self.repack_for_execution(false)
    }

    /// Repack all pinned and block regions for GPU execution: keeps plain BF16/FP16 tensors
    /// verbatim, keeps native `ExecLayout::Ggml` (`blocks`) tensors verbatim (`tfs-315` Q4),
    /// keeps native `int8.convrot` (`weight` I8 + `scale` F32) tensors verbatim when
    /// `allow_int8_convrot` is true, and repacks any other encoded tensors as decoded logical BF16.
    pub fn repack_for_execution(&self, allow_int8_convrot: bool) -> Self {
        let repack_layout = |layout: &BlockRegionLayout| -> BlockRegionLayout {
            let tensors = layout
                .tensors
                .iter()
                .map(|t| {
                    let is_plain = t.parts.len() == 1 && t.parts[0].role.is_empty();
                    let is_ggml_blocks = t.parts.len() == 1
                        && t.parts[0].role == "blocks"
                        && t.parts[0].dtype.eq_ignore_ascii_case("u8");
                    if is_plain
                        || is_ggml_blocks
                        || (allow_int8_convrot && t.lane == QuantLane::Int8ConvRot)
                    {
                        t.clone()
                    } else {
                        BoundTensor {
                            key: t.key.clone(),
                            logical_dtype: "bf16".into(),
                            logical_shape: t.logical_shape.clone(),
                            lane: QuantLane::Bf16,
                            stored_bytes: t.logical_bytes,
                            logical_bytes: t.logical_bytes,
                            parts: vec![BoundPart {
                                role: "decoded_bf16".into(),
                                dtype: "bf16".into(),
                                shape: t.logical_shape.clone(),
                                region_offset: 0,
                                length: t.logical_bytes,
                                chunk: 0,
                                chunk_offset: 0,
                            }],
                        }
                    }
                })
                .collect();
            pack_region(&layout.name, layout.kind, tensors)
        };
        let pinned = repack_layout(&self.pinned);
        let blocks: Vec<BlockRegionLayout> = self.blocks.iter().map(repack_layout).collect();
        let total_stored_bytes =
            pinned.raw_stored_bytes + blocks.iter().map(|b| b.raw_stored_bytes).sum::<u64>();
        let dominant_lane = blocks
            .first()
            .map_or(QuantLane::Bf16, |b| b.dominant_lane);
        Self {
            component: self.component.clone(),
            dominant_lane,
            total_tensors: self.total_tensors,
            total_stored_bytes,
            total_logical_bytes: self.total_logical_bytes,
            pinned,
            blocks,
        }
    }
}

/// Round `offset` up to the next multiple of `VARENA_PART_ALIGN` (256 bytes).
#[inline]
pub fn align_up_256(offset: u64) -> u64 {
    let mask = VARENA_PART_ALIGN - 1;
    (offset + mask) & !mask
}

/// Resolves and validates a `tensorfs::format::Header` against a [`DitArchitecture`].
pub struct CheckpointResolver;

impl CheckpointResolver {
    /// Build a synthetic BF16 `ResolvedModelWeights` layout directly from a [`DitArchitecture`]
    /// without needing a `.cozytensors` file on disk (used for `--bench-flux2 --synthetic` and
    /// unit tests).
    pub fn synthetic_bf16(arch: &dyn DitArchitecture) -> Result<ResolvedModelWeights> {
        let expected = arch.expected_tensors();
        let expected_by_key: BTreeMap<&str, &ExpectedTensor> =
            expected.iter().map(|e| (e.key.as_str(), e)).collect();

        let mut pinned_tensors = Vec::new();
        let mut blocks = Vec::new();
        let mut stage_only_tensors = 0usize;
        let mut stage_only_stored_bytes = 0u64;
        let mut stage_only_logical_bytes = 0u64;

        for group in arch.block_groups() {
            let mut group_tensors = Vec::new();
            for key in &group.tensor_keys {
                let Some(exp) = expected_by_key.get(key.as_str()).copied() else {
                    return Err(Error::Weights(format!(
                        "internal architecture mismatch: group {:?} references unknown key {:?}",
                        group.name, key
                    )));
                };
                let elem_count: u64 = exp.shape.iter().copied().product();
                let byte_len = elem_count.checked_mul(2).ok_or_else(|| {
                    Error::Weights(format!("synthetic tensor {:?} size overflow", exp.key))
                })?;
                group_tensors.push(BoundTensor {
                    key: exp.key.clone(),
                    logical_dtype: "bf16".into(),
                    logical_shape: exp.shape.clone(),
                    lane: QuantLane::Bf16,
                    stored_bytes: byte_len,
                    logical_bytes: byte_len,
                    parts: vec![BoundPart {
                        role: String::new(),
                        dtype: "bf16".into(),
                        shape: exp.shape.clone(),
                        region_offset: 0,
                        length: byte_len,
                        chunk: 0,
                        chunk_offset: 0,
                    }],
                });
            }
            let layout = pack_region(&group.name, group.kind, group_tensors);
            if group.kind == BlockGroupKind::StreamedBlock {
                blocks.push(layout);
            } else if group.stage_only {
                stage_only_tensors += layout.tensors.len();
                stage_only_stored_bytes += layout.raw_stored_bytes;
                stage_only_logical_bytes += layout.logical_bytes;
            } else {
                pinned_tensors.extend(layout.tensors);
            }
        }

        let pinned = pack_region("pinned_shared", BlockGroupKind::PinnedShared, pinned_tensors);
        let total_tensors = pinned.tensors.len()
            + blocks.iter().map(|b| b.tensors.len()).sum::<usize>()
            + stage_only_tensors;
        let total_stored_bytes = pinned.raw_stored_bytes
            + blocks.iter().map(|b| b.raw_stored_bytes).sum::<u64>()
            + stage_only_stored_bytes;
        let total_logical_bytes = pinned.logical_bytes
            + blocks.iter().map(|b| b.logical_bytes).sum::<u64>()
            + stage_only_logical_bytes;

        Ok(ResolvedModelWeights {
            component: arch.component_name().to_owned(),
            dominant_lane: QuantLane::Bf16,
            total_tensors,
            total_stored_bytes,
            total_logical_bytes,
            pinned,
            blocks,
        })
    }

    /// Build a synthetic `int8.convrot` `ResolvedModelWeights` layout directly from a
    /// [`DitArchitecture`]: quantizable 2D block linears use `(weight: i8 [N, K], scale: f32 [N])`,
    /// while pinned shared tensors and 1D norms stay BF16.
    pub fn synthetic_int8_convrot(arch: &dyn DitArchitecture) -> Result<ResolvedModelWeights> {
        let expected = arch.expected_tensors();
        let expected_by_key: BTreeMap<&str, &ExpectedTensor> =
            expected.iter().map(|e| (e.key.as_str(), e)).collect();

        let mut pinned_tensors = Vec::new();
        let mut blocks = Vec::new();
        let mut stage_only_tensors = 0usize;
        let mut stage_only_stored_bytes = 0u64;
        let mut stage_only_logical_bytes = 0u64;

        for group in arch.block_groups() {
            let mut group_tensors = Vec::new();
            for key in &group.tensor_keys {
                let Some(exp) = expected_by_key.get(key.as_str()).copied() else {
                    return Err(Error::Weights(format!(
                        "internal architecture mismatch: group {:?} references unknown key {:?}",
                        group.name, key
                    )));
                };
                let elem_count: u64 = exp.shape.iter().copied().product();
                let logical_bytes = elem_count.checked_mul(2).ok_or_else(|| {
                    Error::Weights(format!("synthetic tensor {:?} size overflow", exp.key))
                })?;
                if group.kind == BlockGroupKind::StreamedBlock
                    && exp.quantizable
                    && exp.shape.len() == 2
                {
                    let rows = exp.shape[0];
                    let w_bytes = elem_count;
                    let s_bytes = rows.checked_mul(4).ok_or_else(|| {
                        Error::Weights(format!("synthetic scale {:?} size overflow", exp.key))
                    })?;
                    group_tensors.push(BoundTensor {
                        key: exp.key.clone(),
                        logical_dtype: "bf16".into(),
                        logical_shape: exp.shape.clone(),
                        lane: QuantLane::Int8ConvRot,
                        stored_bytes: w_bytes + s_bytes,
                        logical_bytes,
                        parts: vec![
                            BoundPart {
                                role: "weight".into(),
                                dtype: "i8".into(),
                                shape: exp.shape.clone(),
                                region_offset: 0,
                                length: w_bytes,
                                chunk: 0,
                                chunk_offset: 0,
                            },
                            BoundPart {
                                role: "scale".into(),
                                dtype: "f32".into(),
                                shape: vec![rows],
                                region_offset: 0,
                                length: s_bytes,
                                chunk: 0,
                                chunk_offset: 0,
                            },
                        ],
                    });
                } else {
                    group_tensors.push(BoundTensor {
                        key: exp.key.clone(),
                        logical_dtype: "bf16".into(),
                        logical_shape: exp.shape.clone(),
                        lane: QuantLane::Bf16,
                        stored_bytes: logical_bytes,
                        logical_bytes,
                        parts: vec![BoundPart {
                            role: String::new(),
                            dtype: "bf16".into(),
                            shape: exp.shape.clone(),
                            region_offset: 0,
                            length: logical_bytes,
                            chunk: 0,
                            chunk_offset: 0,
                        }],
                    });
                }
            }
            let layout = pack_region(&group.name, group.kind, group_tensors);
            if group.kind == BlockGroupKind::StreamedBlock {
                blocks.push(layout);
            } else if group.stage_only {
                stage_only_tensors += layout.tensors.len();
                stage_only_stored_bytes += layout.raw_stored_bytes;
                stage_only_logical_bytes += layout.logical_bytes;
            } else {
                pinned_tensors.extend(layout.tensors);
            }
        }

        let pinned = pack_region("pinned_shared", BlockGroupKind::PinnedShared, pinned_tensors);
        let total_tensors = pinned.tensors.len()
            + blocks.iter().map(|b| b.tensors.len()).sum::<usize>()
            + stage_only_tensors;
        let total_stored_bytes = pinned.raw_stored_bytes
            + blocks.iter().map(|b| b.raw_stored_bytes).sum::<u64>()
            + stage_only_stored_bytes;
        let total_logical_bytes = pinned.logical_bytes
            + blocks.iter().map(|b| b.logical_bytes).sum::<u64>()
            + stage_only_logical_bytes;

        Ok(ResolvedModelWeights {
            component: arch.component_name().to_owned(),
            dominant_lane: QuantLane::Int8ConvRot,
            total_tensors,
            total_stored_bytes,
            total_logical_bytes,
            pinned,
            blocks,
        })
    }

    /// Validate every required tensor key, logical shape, dtype, and encoded part role in
    /// `header`, then pack pinned shared weights and per-block weights into 256-byte-aligned
    /// `varena` `Region` layouts.
    pub fn resolve(
        header: &Header,
        arch: &dyn DitArchitecture,
    ) -> Result<ResolvedModelWeights> {
        let component_name = arch.component_name();
        header.component(component_name).ok_or_else(|| {
            let available: Vec<&str> = header.components().iter().map(|c| c.name.as_str()).collect();
            Error::Weights(format!(
                "checkpoint missing component {component_name:?} required by {} (available components: {available:?})",
                arch.variant_name()
            ))
        })?;

        let expected = arch.expected_tensors();
        let expected_by_key: BTreeMap<&str, &ExpectedTensor> =
            expected.iter().map(|e| (e.key.as_str(), e)).collect();

        // Validate every expected tensor exists and matches shape + lane constraints.
        let mut validated: BTreeMap<String, BoundTensor> = BTreeMap::new();
        for exp in &expected {
            let Some(tensor) = resolve_header_tensor(header, component_name, &exp.key) else {
                if exp.optional {
                    continue;
                }
                return Err(Error::Weights(format!(
                    "{component_name}: missing required tensor {:?}",
                    exp.key
                )));
            };
            let bound = validate_tensor(component_name, tensor, exp)?;
            validated.insert(exp.key.clone(), bound);
        }

        // Pack into `BlockRegionLayout`s according to the architecture's block groups.
        let mut pinned_tensors = Vec::new();
        let mut blocks = Vec::new();
        let mut stage_only_tensors = 0usize;
        let mut stage_only_stored_bytes = 0u64;
        let mut stage_only_logical_bytes = 0u64;
        let mut lane_counts: BTreeMap<QuantLane, usize> = BTreeMap::new();

        for group in arch.block_groups() {
            let mut group_tensors = Vec::new();
            for key in &group.tensor_keys {
                if let Some(t) = validated.get(key) {
                    group_tensors.push(t.clone());
                } else if expected_by_key
                    .get(key.as_str())
                    .is_some_and(|e| e.optional)
                {
                    continue;
                } else {
                    return Err(Error::Weights(format!(
                        "internal architecture mismatch: group {:?} references unresolved key {:?}",
                        group.name, key
                    )));
                }
            }
            let layout = pack_region(&group.name, group.kind, group_tensors);
            if group.kind == BlockGroupKind::StreamedBlock {
                for t in &layout.tensors {
                    if t.logical_shape.len() == 2 {
                        *lane_counts.entry(t.lane).or_insert(0) += 1;
                    }
                }
                blocks.push(layout);
            } else if group.stage_only {
                stage_only_tensors += layout.tensors.len();
                stage_only_stored_bytes += layout.raw_stored_bytes;
                stage_only_logical_bytes += layout.logical_bytes;
            } else {
                pinned_tensors.extend(layout.tensors);
            }
        }

        let pinned = pack_region("pinned_shared", BlockGroupKind::PinnedShared, pinned_tensors);
        let dominant_lane = lane_counts
            .into_iter()
            .max_by_key(|(_, count)| *count)
            .map(|(lane, _)| lane)
            .unwrap_or(QuantLane::Bf16);

        let total_tensors = pinned.tensors.len()
            + blocks.iter().map(|b| b.tensors.len()).sum::<usize>()
            + stage_only_tensors;
        let total_stored_bytes = pinned.raw_stored_bytes
            + blocks.iter().map(|b| b.raw_stored_bytes).sum::<u64>()
            + stage_only_stored_bytes;
        let total_logical_bytes = pinned.logical_bytes
            + blocks.iter().map(|b| b.logical_bytes).sum::<u64>()
            + stage_only_logical_bytes;

        Ok(ResolvedModelWeights {
            component: component_name.to_owned(),
            dominant_lane,
            total_tensors,
            total_stored_bytes,
            total_logical_bytes,
            pinned,
            blocks,
        })
    }
}

fn validate_tensor(
    component: &str,
    tensor: &Tensor,
    expected: &ExpectedTensor,
) -> Result<BoundTensor> {
    if tensor.shape != expected.shape {
        return Err(Error::Weights(format!(
            "{component}/{}: shape mismatch: found {:?}, expected {:?}",
            tensor.key, tensor.shape, expected.shape
        )));
    }
    let lane = quant_lane_from_tensor(tensor)?;
    if !expected.quantizable && lane != QuantLane::Bf16 && lane != QuantLane::Fp16 {
        return Err(Error::Weights(format!(
            "{component}/{}: non-quantizable tensor must stay unquantized (found {lane:?})",
            tensor.key
        )));
    }
    let logical_bytes = tensor.dtype.byte_len(&tensor.shape).ok_or_else(|| {
        Error::Weights(format!(
            "{component}/{}: invalid logical size for {} {:?}",
            tensor.key, tensor.dtype, tensor.shape
        ))
    })?;

    let mut parts = Vec::new();
    let mut stored_bytes = 0u64;
    match &tensor.body {
        Body::Data(loc) => {
            stored_bytes = loc.length;
            parts.push(part_from_loc("", &tensor.dtype, &tensor.shape, *loc));
        }
        Body::Encoded { encoding, parts: stored_parts } => {
            for req_role in lane.required_part_roles() {
                if !stored_parts.iter().any(|p| p.role == *req_role) {
                    return Err(Error::Weights(format!(
                        "{component}/{}: encoding {} missing required part role {req_role:?}",
                        tensor.key, encoding.scheme
                    )));
                }
            }
            for p in stored_parts {
                stored_bytes = stored_bytes.saturating_add(p.length);
                parts.push(part_from_loc(&p.role, &p.dtype, &p.shape, p.at()));
            }
        }
    }

    Ok(BoundTensor {
        key: expected.key.clone(),
        logical_dtype: tensor.dtype.name().to_owned(),
        logical_shape: tensor.shape.clone(),
        lane,
        stored_bytes,
        logical_bytes,
        parts,
    })
}

fn part_from_loc(role: &str, dtype: &Dtype, shape: &[u64], loc: Location) -> BoundPart {
    BoundPart {
        role: role.to_owned(),
        dtype: dtype.name().to_owned(),
        shape: shape.to_vec(),
        region_offset: 0,
        length: loc.length,
        chunk: loc.chunk,
        chunk_offset: loc.offset,
    }
}

fn pack_region(
    name: &str,
    kind: BlockGroupKind,
    mut tensors: Vec<BoundTensor>,
) -> BlockRegionLayout {
    let mut cursor = 0u64;
    let mut raw_stored_bytes = 0u64;
    let mut logical_bytes = 0u64;
    let mut lane_counts: BTreeMap<QuantLane, usize> = BTreeMap::new();

    for t in &mut tensors {
        raw_stored_bytes = raw_stored_bytes.saturating_add(t.stored_bytes);
        logical_bytes = logical_bytes.saturating_add(t.logical_bytes);
        if t.logical_shape.len() == 2 {
            *lane_counts.entry(t.lane).or_insert(0) += 1;
        }
        for part in &mut t.parts {
            cursor = align_up_256(cursor);
            part.region_offset = cursor;
            cursor = cursor.saturating_add(part.length);
            // Reserve the zeroed 512-element row tail (`GGML_MATRIX_ROW_PADDING`) past GGML
            // `blocks` tensors so ggml-cuda MMQ/MMVQ never read past the allocation or into a
            // neighboring tensor (`tfs-315` Q4).
            if part.role == "blocks" && part.dtype.eq_ignore_ascii_case("u8") {
                if let Some(tail) = ggml_part_row_tail_bytes(&t.logical_shape, &part.shape) {
                    cursor = cursor.saturating_add(tail);
                }
            }
        }
    }

    let aligned_bytes = align_up_256(cursor);
    let dominant_lane = lane_counts
        .into_iter()
        .max_by_key(|(_, c)| *c)
        .map(|(l, _)| l)
        .unwrap_or(QuantLane::Bf16);

    BlockRegionLayout {
        name: name.to_owned(),
        kind,
        aligned_bytes,
        raw_stored_bytes,
        logical_bytes,
        dominant_lane,
        tensors,
    }
}

/// Derive the required zeroed 512-element row tail (`GGML_MATRIX_ROW_PADDING`) for a GGML
/// `blocks` part whose shape is `[lead..., ne0 / block_size, struct_bytes]`.
pub(crate) fn ggml_part_row_tail_bytes(logical_shape: &[u64], part_shape: &[u64]) -> Option<u64> {
    let &ne0 = logical_shape.last()?;
    if ne0 == 0 || part_shape.len() < 2 {
        return None;
    }
    let blocks_per_row = part_shape[part_shape.len() - 2];
    let struct_bytes = part_shape[part_shape.len() - 1];
    if blocks_per_row == 0 || ne0 % blocks_per_row != 0 {
        return None;
    }
    let block_size = ne0 / blocks_per_row;
    let rem = ne0 % cozytensors::GGML_MATRIX_ROW_PADDING;
    if rem == 0 {
        return Some(0);
    }
    let pad_elems = cozytensors::GGML_MATRIX_ROW_PADDING - rem;
    if pad_elems % block_size != 0 {
        return None;
    }
    (pad_elems / block_size).checked_mul(struct_bytes)
}

/// One contiguous byte span streamed directly from a TensorFS chunk file into a target
/// `varena::Region` offset (zero structural transform, zero duplicate full-model host copy).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirectChunkSpan {
    /// Index into `checkpoint.header().chunks`.
    pub chunk_index: usize,
    /// Byte offset inside that chunk file.
    pub file_offset: u64,
    /// Byte offset inside the owning `varena::Region`.
    pub region_offset: usize,
    /// Byte length to transfer.
    pub length: usize,
}

/// Maximum total converted output bytes materialized inline as [`DirectInlinePatch`] overlays
/// inside a single [`DirectChunkPlan`] region before falling back to [`PackedHostRegion`].
///
/// Small 1D norms/biases/scales (e.g. ~22 KiB of `F32 -> BF16` RMSNorm weights in a 380 MiB
/// quantized DiT block, or ~16 KiB of `BF16 -> F32` LayerScale vectors in a ViT VAE decoder
/// block) are patched inline so 99.99% of the block streams directly from TensorFS chunk files
/// with zero synchronous `cuMemHostAlloc` at load time, while bulk converted/dequantized regions
/// (> 8 MiB converted) still fall back to parallel `PackedHostRegion` conversion.
pub const MAX_DIRECT_PATCH_BYTES_PER_REGION: usize = 8 * 1024 * 1024;

/// One pre-converted inline tensor overlay inside a [`DirectChunkPlan`], disjoint from all
/// [`DirectChunkSpan`] ranges and overlaid onto matching destination windows during `fill_window`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirectInlinePatch {
    /// Byte offset inside the owning `varena::Region`.
    pub region_offset: usize,
    /// Pre-converted payload bytes (`len == planned part length`).
    pub bytes: Vec<u8>,
}

/// Pre-validated direct-streaming plan for a transform-free (or mostly transform-free with small
/// inline converted patches) [`BlockRegionLayout`].
///
/// Spans are non-overlapping, sorted by `region_offset`, and coalesced whenever adjacent spans
/// are contiguous in both the source chunk file and destination `varena::Region`. Any
/// [`DirectInlinePatch`] entries are sorted by `region_offset` and proven disjoint from every
/// span and from each other.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirectChunkPlan {
    pub region_len: usize,
    pub total_data_bytes: u64,
    pub spans: Vec<DirectChunkSpan>,
    /// Small pre-converted tensors overlaid on top of zeroed inter-span gaps during `fill_window`.
    pub patches: Vec<DirectInlinePatch>,
    /// First `(tensor_key, part_role)` owning each referenced chunk index, for actionable errors.
    chunk_owners: BTreeMap<usize, (String, String)>,
}

impl DirectChunkPlan {
    /// Fast, zero-I/O check mirroring [`Self::try_from_checkpoint_layout`] eligibility: returns
    /// `true` when `layout` will bind via [`DirectChunkPlan`] (streaming directly from TensorFS
    /// chunk files and NEVER reading `global_host_bytes_pool`), or `false` when it requires
    /// [`PackedHostRegion`] conversion (`RS-1`).
    pub fn is_direct_eligible(layout: &BlockRegionLayout) -> bool {
        if layout.tensors.is_empty() {
            return true;
        }
        let mut total_direct_bytes = 0u64;
        let mut total_patch_bytes = 0usize;
        let mut has_patches = false;
        for tensor in &layout.tensors {
            let single_role = if tensor.parts.len() == 1 {
                tensor.parts[0].role.as_str()
            } else {
                ""
            };
            if matches!(single_role, "decoded_bf16" | "convert_bf16" | "convert_f32") {
                let Ok(len) = usize::try_from(tensor.parts[0].length) else {
                    return false;
                };
                match total_patch_bytes.checked_add(len) {
                    Some(v) if v <= MAX_DIRECT_PATCH_BYTES_PER_REGION => total_patch_bytes = v,
                    _ => return false,
                }
                if tensor.parts[0].length > 0 {
                    has_patches = true;
                }
            } else {
                for part in &tensor.parts {
                    total_direct_bytes = total_direct_bytes.saturating_add(part.length);
                }
            }
        }
        !(has_patches && total_direct_bytes == 0)
    }

    /// Build a direct chunk-file streaming plan for `layout` if every tensor in `layout` copies
    /// raw bytes verbatim from TensorFS chunks (zero dequantization, dtype cast, or transpose).
    ///
    /// Returns `Ok(None)` when any tensor requires structural conversion (`decoded_bf16`,
    /// `convert_bf16`, `convert_f32`), signaling the caller to fall back to `PackedHostRegion`.
    pub fn try_from_layout(
        header: &Header,
        layout: &BlockRegionLayout,
        alloc_len: usize,
    ) -> Result<Option<Self>> {
        let mut raw_spans: Vec<DirectChunkSpan> = Vec::new();
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        let mut chunk_owners: BTreeMap<usize, (String, String)> = BTreeMap::new();
        let mut total_data_bytes = 0u64;

        for tensor in &layout.tensors {
            let single_role = if tensor.parts.len() == 1 {
                tensor.parts[0].role.as_str()
            } else {
                ""
            };
            if matches!(single_role, "decoded_bf16" | "convert_bf16" | "convert_f32") {
                return Ok(None);
            }
            for part in &tensor.parts {
                let off = usize::try_from(part.region_offset).map_err(|_| {
                    Error::Weights(format!("tensor {:?} part offset overflow", tensor.key))
                })?;
                let len = usize::try_from(part.length).map_err(|_| {
                    Error::Weights(format!("tensor {:?} part length overflow", tensor.key))
                })?;
                let end = off.checked_add(len).ok_or_else(|| {
                    Error::Weights(format!("tensor {:?} part range overflow", tensor.key))
                })?;
                if end > alloc_len {
                    return Err(Error::Weights(format!(
                        "tensor {:?} part {:?} [{off}..{end}] exceeds region {alloc_len}",
                        tensor.key, part.role
                    )));
                }
                ranges.push((off, end));
                if part.length == 0 {
                    continue;
                }
                let loc = Location {
                    chunk: part.chunk,
                    offset: part.chunk_offset,
                    length: part.length,
                };
                if !validate_location_bounds(header, &loc) {
                    return Err(Error::Weights(format!(
                        "tensor {:?} part {:?} location (chunk={}, offset={}, len={}) exceeds header chunks ({})",
                        tensor.key,
                        part.role,
                        loc.chunk,
                        loc.offset,
                        loc.length,
                        header.chunks.len()
                    )));
                }
                let mut dst_cursor = off;
                for span in header.spans(&loc) {
                    let span_len = usize::try_from(span.length).map_err(|_| {
                        Error::Weights(format!("tensor {:?} span length overflow", tensor.key))
                    })?;
                    chunk_owners
                        .entry(span.chunk)
                        .or_insert_with(|| (tensor.key.clone(), part.role.clone()));
                    raw_spans.push(DirectChunkSpan {
                        chunk_index: span.chunk,
                        file_offset: span.start,
                        region_offset: dst_cursor,
                        length: span_len,
                    });
                    dst_cursor += span_len;
                }
                total_data_bytes = total_data_bytes.saturating_add(part.length);
            }
        }

        // Validate mutual non-overlap across all parts in the region.
        if ranges.len() > 1 {
            ranges.sort_unstable_by_key(|&(off, end)| (off, end));
            let mut prev_end = 0usize;
            for &(off, end) in &ranges {
                if off < prev_end {
                    return Err(Error::Weights(format!(
                        "region {:?} has overlapping part ranges: previous end {prev_end} > next offset {off} ([{off}..{end}])",
                        layout.name
                    )));
                }
                prev_end = end;
            }
        }

        // Sort by destination region offset and coalesce spans contiguous in both file and region.
        raw_spans.sort_unstable_by_key(|s| s.region_offset);
        let mut coalesced: Vec<DirectChunkSpan> = Vec::with_capacity(raw_spans.len());
        for span in raw_spans {
            if let Some(prev) = coalesced.last_mut()
                && prev.chunk_index == span.chunk_index
                && prev.file_offset + prev.length as u64 == span.file_offset
                && prev.region_offset + prev.length == span.region_offset
            {
                prev.length += span.length;
                continue;
            }
            coalesced.push(span);
        }

        Ok(Some(Self {
            region_len: alloc_len,
            total_data_bytes,
            spans: coalesced,
            patches: Vec::new(),
            chunk_owners,
        }))
    }

    /// Build a direct chunk-file streaming plan for `layout` against `checkpoint`, allowing small
    /// converted tensors (`decoded_bf16`, `convert_bf16`, `convert_f32` totaling at most
    /// [`MAX_DIRECT_PATCH_BYTES_PER_REGION`] alongside at least one direct-copy span) to be
    /// pre-converted inline into [`DirectInlinePatch`] overlays while all bulk raw tensors stream
    /// directly from TensorFS chunk files with zero host slab pinning.
    ///
    /// Returns `Ok(Some((plan, patch_disk_bytes_read)))`, or `Ok(None)` when converted payloads
    /// exceed [`MAX_DIRECT_PATCH_BYTES_PER_REGION`] or the region has no direct-copy spans
    /// (falling back cleanly to `PackedHostRegion`).
    pub fn try_from_checkpoint_layout(
        checkpoint: &tensorfs::store::Checkpoint,
        component: &str,
        layout: &BlockRegionLayout,
        alloc_len: usize,
    ) -> Result<Option<(Self, u64)>> {
        struct PendingPatch<'a> {
            off: usize,
            expected_len: u64,
            key: &'a str,
            role: &'a str,
            src_dtype: &'a str,
            src_shape: &'a [u64],
            dst_shape: &'a [u64],
        }

        let header = checkpoint.header();
        let mut raw_spans: Vec<DirectChunkSpan> = Vec::new();
        let mut pending_patches: Vec<PendingPatch<'_>> = Vec::new();
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        let mut chunk_owners: BTreeMap<usize, (String, String)> = BTreeMap::new();
        let mut total_direct_bytes = 0u64;
        let mut total_patch_bytes = 0usize;

        for tensor in &layout.tensors {
            let single_role = if tensor.parts.len() == 1 {
                tensor.parts[0].role.as_str()
            } else {
                ""
            };
            if matches!(single_role, "decoded_bf16" | "convert_bf16" | "convert_f32") {
                let part = &tensor.parts[0];
                let off = usize::try_from(part.region_offset).map_err(|_| {
                    Error::Weights(format!("tensor {:?} decoded offset overflow", tensor.key))
                })?;
                let len = usize::try_from(part.length).map_err(|_| {
                    Error::Weights(format!("tensor {:?} decoded length overflow", tensor.key))
                })?;
                let end = off.checked_add(len).ok_or_else(|| {
                    Error::Weights(format!("tensor {:?} decoded range overflow", tensor.key))
                })?;
                if end > alloc_len {
                    return Err(Error::Weights(format!(
                        "tensor {:?} decoded bytes [{off}..{end}] exceed region {alloc_len}",
                        tensor.key
                    )));
                }
                total_patch_bytes = match total_patch_bytes.checked_add(len) {
                    Some(v) if v <= MAX_DIRECT_PATCH_BYTES_PER_REGION => v,
                    _ => return Ok(None),
                };
                ranges.push((off, end));
                if part.length == 0 {
                    continue;
                }
                let hdr_tensor = resolve_header_tensor(header, component, &tensor.key);
                let physical_key = hdr_tensor
                    .map(|t| t.key.as_str())
                    .unwrap_or(tensor.key.as_str());
                let src_dtype = hdr_tensor.map(|t| t.dtype.name()).unwrap_or("BF16");
                let src_shape: &[u64] = hdr_tensor
                    .map(|t| t.shape.as_slice())
                    .unwrap_or(tensor.logical_shape.as_slice());
                pending_patches.push(PendingPatch {
                    off,
                    expected_len: part.length,
                    key: physical_key,
                    role: single_role,
                    src_dtype,
                    src_shape,
                    dst_shape: tensor.logical_shape.as_slice(),
                });
                continue;
            }

            for part in &tensor.parts {
                let off = usize::try_from(part.region_offset).map_err(|_| {
                    Error::Weights(format!("tensor {:?} part offset overflow", tensor.key))
                })?;
                let len = usize::try_from(part.length).map_err(|_| {
                    Error::Weights(format!("tensor {:?} part length overflow", tensor.key))
                })?;
                let end = off.checked_add(len).ok_or_else(|| {
                    Error::Weights(format!("tensor {:?} part range overflow", tensor.key))
                })?;
                if end > alloc_len {
                    return Err(Error::Weights(format!(
                        "tensor {:?} part {:?} [{off}..{end}] exceeds region {alloc_len}",
                        tensor.key, part.role
                    )));
                }
                ranges.push((off, end));
                if part.length == 0 {
                    continue;
                }
                let loc = Location {
                    chunk: part.chunk,
                    offset: part.chunk_offset,
                    length: part.length,
                };
                if !validate_location_bounds(header, &loc) {
                    return Err(Error::Weights(format!(
                        "tensor {:?} part {:?} location (chunk={}, offset={}, len={}) exceeds header chunks ({})",
                        tensor.key,
                        part.role,
                        loc.chunk,
                        loc.offset,
                        loc.length,
                        header.chunks.len()
                    )));
                }
                let mut dst_cursor = off;
                for span in header.spans(&loc) {
                    let span_len = usize::try_from(span.length).map_err(|_| {
                        Error::Weights(format!("tensor {:?} span length overflow", tensor.key))
                    })?;
                    chunk_owners
                        .entry(span.chunk)
                        .or_insert_with(|| (tensor.key.clone(), part.role.clone()));
                    raw_spans.push(DirectChunkSpan {
                        chunk_index: span.chunk,
                        file_offset: span.start,
                        region_offset: dst_cursor,
                        length: span_len,
                    });
                    dst_cursor += span_len;
                }
                total_direct_bytes = total_direct_bytes.saturating_add(part.length);
            }
        }

        // If the region has converted tensors and ZERO direct-copy spans, fall back cleanly to
        // `PackedHostRegion` so purely-converted small regions don't pay windowed-reader overhead.
        if !pending_patches.is_empty() && total_direct_bytes == 0 {
            return Ok(None);
        }

        // Validate mutual non-overlap across BOTH direct spans and converted patches before any I/O.
        if ranges.len() > 1 {
            ranges.sort_unstable_by_key(|&(off, end)| (off, end));
            let mut prev_end = 0usize;
            for &(off, end) in &ranges {
                if off < prev_end {
                    return Err(Error::Weights(format!(
                        "region {:?} has overlapping part ranges: previous end {prev_end} > next offset {off} ([{off}..{end}])",
                        layout.name
                    )));
                }
                prev_end = end;
            }
        }

        // Materialize small converted tensors inline into sorted `DirectInlinePatch` overlays,
        // parallelizing across worker threads when multiple patches exceed 256 KiB total.
        let mut patches: Vec<DirectInlinePatch> = Vec::with_capacity(pending_patches.len());
        let mut patch_disk_bytes_read = 0u64;
        let patch_workers = if pending_patches.len() > 1 && total_patch_bytes >= 256 * 1024 {
            pack_conversion_worker_count(pending_patches.len()).min(8)
        } else {
            1
        };
        if patch_workers <= 1 {
            for job in pending_patches {
                let raw = checkpoint.read(component, job.key).map_err(|e| {
                    describe_checkpoint_read_error(
                        checkpoint,
                        component,
                        Some(&layout.name),
                        Some(job.key),
                        None,
                        e,
                    )
                })?;
                patch_disk_bytes_read = patch_disk_bytes_read.saturating_add(raw.len() as u64);
                let bytes = convert_packed_tensor_bytes(
                    job.role,
                    job.src_dtype,
                    raw,
                    job.expected_len,
                    job.key,
                )?;
                let elem_bytes = if job.role == "convert_f32" { 4 } else { 2 };
                let bytes = permute_channels_last_conv_weight_bytes(
                    bytes,
                    job.src_shape,
                    job.dst_shape,
                    elem_bytes,
                );
                patches.push(DirectInlinePatch {
                    region_offset: job.off,
                    bytes,
                });
            }
        } else {
            let mut buckets: Vec<Vec<PendingPatch<'_>>> =
                (0..patch_workers).map(|_| Vec::new()).collect();
            for (idx, job) in pending_patches.into_iter().enumerate() {
                buckets[idx % patch_workers].push(job);
            }
            let results: Result<(Vec<DirectInlinePatch>, u64)> = std::thread::scope(|s| {
                let handles: Vec<_> = buckets
                    .into_iter()
                    .filter(|b| !b.is_empty())
                    .map(|bucket| {
                        s.spawn(move || -> Result<(Vec<DirectInlinePatch>, u64)> {
                            let mut local_patches = Vec::with_capacity(bucket.len());
                            let mut local_read = 0u64;
                            for job in bucket {
                                let raw = checkpoint.read(component, job.key).map_err(|e| {
                                    describe_checkpoint_read_error(
                                        checkpoint,
                                        component,
                                        Some(&layout.name),
                                        Some(job.key),
                                        None,
                                        e,
                                    )
                                })?;
                                local_read = local_read.saturating_add(raw.len() as u64);
                                let bytes = convert_packed_tensor_bytes(
                                    job.role,
                                    job.src_dtype,
                                    raw,
                                    job.expected_len,
                                    job.key,
                                )?;
                                let elem_bytes = if job.role == "convert_f32" { 4 } else { 2 };
                                let bytes = permute_channels_last_conv_weight_bytes(
                                    bytes,
                                    job.src_shape,
                                    job.dst_shape,
                                    elem_bytes,
                                );
                                local_patches.push(DirectInlinePatch {
                                    region_offset: job.off,
                                    bytes,
                                });
                            }
                            Ok((local_patches, local_read))
                        })
                    })
                    .collect();
                let mut all = Vec::new();
                let mut total_read = 0u64;
                for h in handles {
                    let (mut lp, lr) = h.join().map_err(|_| {
                        Error::Weights(format!(
                            "worker panicked while converting inline patches for region {:?}",
                            layout.name
                        ))
                    })??;
                    all.append(&mut lp);
                    total_read = total_read.saturating_add(lr);
                }
                Ok((all, total_read))
            });
            let (built, read_b) = results?;
            patches = built;
            patch_disk_bytes_read = read_b;
        }
        patches.sort_unstable_by_key(|p| p.region_offset);

        // Sort by destination region offset and coalesce spans contiguous in both file and region.
        raw_spans.sort_unstable_by_key(|s| s.region_offset);
        let mut coalesced: Vec<DirectChunkSpan> = Vec::with_capacity(raw_spans.len());
        for span in raw_spans {
            if let Some(prev) = coalesced.last_mut()
                && prev.chunk_index == span.chunk_index
                && prev.file_offset + prev.length as u64 == span.file_offset
                && prev.region_offset + prev.length == span.region_offset
            {
                prev.length += span.length;
                continue;
            }
            coalesced.push(span);
        }

        let total_data_bytes = total_direct_bytes.saturating_add(total_patch_bytes as u64);
        Ok(Some((
            Self {
                region_len: alloc_len,
                total_data_bytes,
                spans: coalesced,
                patches,
                chunk_owners,
            },
            patch_disk_bytes_read,
        )))
    }

    /// Number of distinct TensorFS chunks referenced by this direct-streaming plan.
    pub fn unique_chunk_count(&self) -> usize {
        self.chunk_owners.len()
    }

    /// Fail fast at region-bind time if any referenced TensorFS chunk is absent locally.
    pub fn validate_chunks_present(
        &self,
        checkpoint: &tensorfs::store::Checkpoint,
        component: &str,
        region_name: &str,
    ) -> Result<()> {
        let header = checkpoint.header();
        for (&chunk_idx, (tensor_key, part_role)) in &self.chunk_owners {
            let chunk_ref = &header.chunks[chunk_idx];
            let held = checkpoint.holds(chunk_ref).map_err(|err| {
                describe_checkpoint_read_error(
                    checkpoint,
                    component,
                    Some(region_name),
                    Some(tensor_key.as_str()),
                    (!part_role.is_empty()).then_some(part_role.as_str()),
                    err,
                )
            })?;
            if !held {
                return Err(describe_checkpoint_read_error(
                    checkpoint,
                    component,
                    Some(region_name),
                    Some(tensor_key.as_str()),
                    (!part_role.is_empty()).then_some(part_role.as_str()),
                    tensorfs::store::Error::Absent(chunk_ref.sha256.clone()),
                ));
            }
        }
        Ok(())
    }

    /// Fill `dst` representing `[window_start .. window_start + dst.len())` of this region by
    /// reading directly from TensorFS chunk files via parallel pageable-bounce `pread` (never
    /// targeting `cuMemHostAlloc` pages directly!), zeroing inter-span alignment padding gaps,
    /// and overlaying any pre-converted [`DirectInlinePatch`] entries overlapping this window.
    pub fn fill_window(
        &self,
        checkpoint: &tensorfs::store::Checkpoint,
        component: &str,
        region_name: &str,
        open_files: &mut BTreeMap<usize, std::fs::File>,
        window_start: usize,
        dst: &mut [u8],
    ) -> Result<()> {
        self.fill_spans_window(
            checkpoint,
            component,
            region_name,
            open_files,
            window_start,
            dst,
        )?;
        self.apply_patches_to_window(window_start, dst);
        Ok(())
    }

    /// Cached-FD variant of [`Self::fill_window`] sharing persistent `Arc<std::fs::File>` chunk
    /// descriptors across windows and refills (eliminates per-block `openat`/`close` syscalls).
    pub fn fill_window_with_shared_files(
        &self,
        checkpoint: &tensorfs::store::Checkpoint,
        component: &str,
        region_name: &str,
        shared_files: &Mutex<BTreeMap<usize, Arc<std::fs::File>>>,
        window_start: usize,
        dst: &mut [u8],
    ) -> Result<()> {
        self.fill_spans_window_with_shared_files(
            checkpoint,
            component,
            region_name,
            shared_files,
            window_start,
            dst,
        )?;
        self.apply_patches_to_window(window_start, dst);
        Ok(())
    }

    /// Populate every byte of `dst` for `[window_start .. window_start + dst.len())` without
    /// pre-zeroing the whole buffer (`RS-9`): reads chunk spans in parallel through reusable
    /// **pageable** bounce buffers (`global_pageable_bounce_pool`) before copying into `dst`
    /// (avoiding direct `pread()` into `cuMemHostAlloc` VFIO pages), zeroes ONLY inter-span
    /// padding gaps and trailing bytes, and returns an [`InitProof`] certifying full init.
    #[cfg(feature = "cuda")]
    pub(crate) fn fill_spans_window_uninit(
        &self,
        checkpoint: &tensorfs::store::Checkpoint,
        component: &str,
        region_name: &str,
        open_files: &mut BTreeMap<usize, std::fs::File>,
        window_start: usize,
        dst: crate::cuda_ffi::UninitByteSlice<'_>,
    ) -> Result<crate::cuda_ffi::InitProof> {
        let cache = Mutex::new(BTreeMap::new());
        let proof = self.fill_spans_window_uninit_with_shared_files(
            checkpoint,
            component,
            region_name,
            &cache,
            window_start,
            dst,
        )?;
        let _ = open_files;
        Ok(proof)
    }

    /// Shared-FD variant of [`Self::fill_spans_window_uninit`] reusing cached `Arc<File>` handles
    /// and staging every `pread()` through [`global_pageable_bounce_pool`].
    #[cfg(feature = "cuda")]
    pub(crate) fn fill_spans_window_uninit_with_shared_files(
        &self,
        checkpoint: &tensorfs::store::Checkpoint,
        component: &str,
        region_name: &str,
        shared_files: &Mutex<BTreeMap<usize, Arc<std::fs::File>>>,
        window_start: usize,
        dst: crate::cuda_ffi::UninitByteSlice<'_>,
    ) -> Result<crate::cuda_ffi::InitProof> {
        use crate::cuda_ffi::{InitProof, UninitByteSlice};

        const PARALLEL_READ_MIN_BYTES: usize = 4 * 1024 * 1024;
        const PARALLEL_MAX_WORKERS: usize = 8;
        const PARALLEL_MIN_SLICE_BYTES: usize = 2 * 1024 * 1024;
        const PARALLEL_MAX_SLICE_BYTES: usize = 4 * 1024 * 1024;

        let window_end = window_start.checked_add(dst.len()).ok_or_else(|| {
            Error::Weights(format!("region {region_name:?}: window offset overflow"))
        })?;
        let first_idx = self
            .spans
            .partition_point(|s| s.region_offset + s.length <= window_start);

        struct WindowSeg {
            chunk_index: usize,
            src_offset: u64,
            rel_start: usize,
            rel_end: usize,
        }
        let mut segs: Vec<WindowSeg> = Vec::new();
        let mut needed_chunks: Vec<usize> = Vec::new();
        let mut total_read_bytes = 0usize;
        for span in &self.spans[first_idx..] {
            if span.region_offset >= window_end {
                break;
            }
            let span_end = span.region_offset + span.length;
            let ov_start = span.region_offset.max(window_start);
            let ov_end = span_end.min(window_end);
            if ov_start >= ov_end {
                continue;
            }
            if !needed_chunks.contains(&span.chunk_index) {
                needed_chunks.push(span.chunk_index);
            }
            let rel_start = ov_start - window_start;
            let rel_end = ov_end - window_start;
            total_read_bytes += rel_end - rel_start;
            segs.push(WindowSeg {
                chunk_index: span.chunk_index,
                src_offset: span.file_offset + (ov_start - span.region_offset) as u64,
                rel_start,
                rel_end,
            });
        }

        if segs.is_empty() {
            return Ok(dst.zero());
        }

        let files_map = self.resolve_shared_chunk_files(
            checkpoint,
            component,
            region_name,
            shared_files,
            &needed_chunks,
        )?;

        #[cfg(any(unix, windows))]
        let max_workers = if total_read_bytes >= PARALLEL_READ_MIN_BYTES {
            std::thread::available_parallelism()
                .map_or(1, |n| n.get())
                .min(PARALLEL_MAX_WORKERS)
        } else {
            1
        };
        #[cfg(not(any(unix, windows)))]
        let max_workers = 1usize;

        let mut proof = InitProof::empty();
        let slice_bytes = if max_workers > 1 {
            (total_read_bytes / max_workers)
                .clamp(PARALLEL_MIN_SLICE_BYTES, PARALLEL_MAX_SLICE_BYTES)
        } else {
            usize::MAX
        };
        let mut jobs: Vec<(usize, u64, UninitByteSlice<'_>)> = Vec::new();
        let mut rest = dst;
        let mut cursor = 0usize;
        for seg in &segs {
            if seg.rel_start > cursor {
                let (gap, tail) = rest.split_at(seg.rel_start - cursor);
                proof = proof.combine(gap.zero());
                rest = tail;
            }
            let seg_len = seg.rel_end - seg.rel_start;
            let (mut seg_dst, tail) = rest.split_at(seg_len);
            rest = tail;
            cursor = seg.rel_end;
            let mut src_off = seg.src_offset;
            while !seg_dst.is_empty() {
                let take = seg_dst.len().min(slice_bytes);
                let (piece, rem) = seg_dst.split_at(take);
                jobs.push((seg.chunk_index, src_off, piece));
                src_off += take as u64;
                seg_dst = rem;
            }
        }
        if !rest.is_empty() {
            proof = proof.combine(rest.zero());
        }

        #[cfg(any(unix, windows))]
        {
            let workers = jobs.len().min(max_workers);
            if workers > 1 {
                let files_ref: &BTreeMap<usize, Arc<std::fs::File>> = &files_map;
                let batch_size = jobs.len().div_ceil(workers);
                let mut batches: Vec<Vec<(usize, u64, UninitByteSlice<'_>)>> =
                    Vec::with_capacity(workers);
                let mut remaining = jobs;
                while !remaining.is_empty() {
                    let split_at = remaining.len().saturating_sub(batch_size);
                    let batch = remaining.split_off(split_at);
                    batches.push(batch);
                }

                let run_batch = |batch: Vec<(usize, u64, UninitByteSlice<'_>)>|
                 -> std::result::Result<InitProof, (usize, std::io::Error)> {
                    let max_len = batch.iter().map(|(_, _, s)| s.len()).max().unwrap_or(0);
                    let mut bounce_guard = global_pageable_bounce_pool().checkout(max_len);
                    let bounce = bounce_guard.as_mut_vec();
                    let mut local = InitProof::empty();
                    for (chunk_idx, src_off, slice) in batch {
                        let file = &files_ref[&chunk_idx];
                        let p = read_exact_at_uninit_via_pageable_bounce(
                            file, src_off, slice, bounce,
                        )
                        .map_err(|io_err| (chunk_idx, io_err))?;
                        local = local.combine(p);
                    }
                    Ok(local)
                };

                let batch_res: std::result::Result<InitProof, (usize, std::io::Error)> =
                    std::thread::scope(|s| {
                        let mut handles = Vec::with_capacity(batches.len().saturating_sub(1));
                        let mut iter = batches.into_iter();
                        let local = iter.next();
                        for batch in iter {
                            handles.push(s.spawn(move || run_batch(batch)));
                        }
                        let mut combined = InitProof::empty();
                        let mut first_err: Option<(usize, std::io::Error)> = None;
                        if let Some(b) = local {
                            match run_batch(b) {
                                Ok(p) => combined = combined.combine(p),
                                Err(e) => first_err = Some(e),
                            }
                        }
                        for h in handles {
                            match h.join() {
                                Ok(Ok(p)) => combined = combined.combine(p),
                                Ok(Err(e)) => {
                                    if first_err.is_none() {
                                        first_err = Some(e);
                                    }
                                }
                                Err(_) => {
                                    if first_err.is_none() {
                                        first_err = Some((
                                            0,
                                            std::io::Error::other(
                                                "parallel pread worker panicked",
                                            ),
                                        ));
                                    }
                                }
                            }
                        }
                        match first_err {
                            Some(err) => Err(err),
                            None => Ok(combined),
                        }
                    });
                let read_proof = batch_res.map_err(|(chunk_index, io_err)| {
                    let (tk, pr) = self.owner_for_chunk(chunk_index);
                    describe_checkpoint_read_error(
                        checkpoint,
                        component,
                        Some(region_name),
                        tk,
                        pr,
                        tensorfs::store::Error::Io {
                            op: "read",
                            path: checkpoint.chunk_path(chunk_index),
                            source: io_err,
                        },
                    )
                })?;
                return Ok(proof.combine(read_proof));
            }
        }

        let max_len = jobs.iter().map(|(_, _, s)| s.len()).max().unwrap_or(0);
        let mut bounce_guard = global_pageable_bounce_pool().checkout(max_len);
        let bounce = bounce_guard.as_mut_vec();
        for (chunk_index, src_off, slice) in jobs {
            let file = &files_map[&chunk_index];
            let p = read_exact_at_uninit_via_pageable_bounce(file, src_off, slice, bounce)
                .map_err(|io_err| {
                    let (tk, pr) = self.owner_for_chunk(chunk_index);
                    describe_checkpoint_read_error(
                        checkpoint,
                        component,
                        Some(region_name),
                        tk,
                        pr,
                        tensorfs::store::Error::Io {
                            op: "read",
                            path: checkpoint.chunk_path(chunk_index),
                            source: io_err,
                        },
                    )
                })?;
            proof = proof.combine(p);
        }
        Ok(proof)
    }

    fn resolve_shared_chunk_files(
        &self,
        checkpoint: &tensorfs::store::Checkpoint,
        component: &str,
        region_name: &str,
        shared_files: &Mutex<BTreeMap<usize, Arc<std::fs::File>>>,
        needed_chunks: &[usize],
    ) -> Result<BTreeMap<usize, Arc<std::fs::File>>> {
        let mut out = BTreeMap::new();
        let mut missing = Vec::new();
        {
            let guard = shared_files.lock().unwrap_or_else(|e| e.into_inner());
            for &idx in needed_chunks {
                if let Some(f) = guard.get(&idx) {
                    out.insert(idx, Arc::clone(f));
                } else {
                    missing.push(idx);
                }
            }
        }
        if !missing.is_empty() {
            let mut opened = Vec::with_capacity(missing.len());
            for idx in missing {
                let file = checkpoint.chunk(idx).map_err(|err| {
                    let (tk, pr) = self.owner_for_chunk(idx);
                    describe_checkpoint_read_error(
                        checkpoint,
                        component,
                        Some(region_name),
                        tk,
                        pr,
                        err,
                    )
                })?;
                opened.push((idx, Arc::new(file)));
            }
            let mut guard = shared_files.lock().unwrap_or_else(|e| e.into_inner());
            for (idx, arc_f) in opened {
                let entry = guard.entry(idx).or_insert(arc_f);
                out.insert(idx, Arc::clone(entry));
            }
        }
        Ok(out)
    }

    fn apply_patches_to_window(&self, window_start: usize, dst: &mut [u8]) {
        if self.patches.is_empty() || dst.is_empty() {
            return;
        }
        let window_end = window_start.saturating_add(dst.len());
        let first_patch = self
            .patches
            .partition_point(|p| p.region_offset + p.bytes.len() <= window_start);
        for patch in &self.patches[first_patch..] {
            if patch.region_offset >= window_end {
                break;
            }
            let patch_end = patch.region_offset + patch.bytes.len();
            let ov_start = patch.region_offset.max(window_start);
            let ov_end = patch_end.min(window_end);
            if ov_start >= ov_end {
                continue;
            }
            let src_off = ov_start - patch.region_offset;
            let dst_off = ov_start - window_start;
            let len = ov_end - ov_start;
            dst[dst_off..dst_off + len].copy_from_slice(&patch.bytes[src_off..src_off + len]);
        }
    }

    fn fill_spans_window(
        &self,
        checkpoint: &tensorfs::store::Checkpoint,
        component: &str,
        region_name: &str,
        open_files: &mut BTreeMap<usize, std::fs::File>,
        window_start: usize,
        dst: &mut [u8],
    ) -> Result<()> {
        const PARALLEL_READ_MIN_BYTES: usize = 4 * 1024 * 1024;
        const PARALLEL_MAX_WORKERS: usize = 8;
        const PARALLEL_MIN_SLICE_BYTES: usize = 2 * 1024 * 1024;
        const PARALLEL_MAX_SLICE_BYTES: usize = 4 * 1024 * 1024;

        let window_end = window_start.checked_add(dst.len()).ok_or_else(|| {
            Error::Weights(format!("region {region_name:?}: window offset overflow"))
        })?;
        let first_idx = self
            .spans
            .partition_point(|s| s.region_offset + s.length <= window_start);

        // 1. Collect overlapping spans in this window and open any unseen chunk files up front.
        struct WindowSeg {
            chunk_index: usize,
            src_offset: u64,
            rel_start: usize,
            rel_end: usize,
        }
        let mut segs: Vec<WindowSeg> = Vec::new();
        let mut total_read_bytes = 0usize;
        for span in &self.spans[first_idx..] {
            if span.region_offset >= window_end {
                break;
            }
            let span_end = span.region_offset + span.length;
            let ov_start = span.region_offset.max(window_start);
            let ov_end = span_end.min(window_end);
            if ov_start >= ov_end {
                continue;
            }
            if let std::collections::btree_map::Entry::Vacant(e) = open_files.entry(span.chunk_index)
            {
                let opened = checkpoint.chunk(span.chunk_index).map_err(|err| {
                    let (tk, pr) = self.owner_for_chunk(span.chunk_index);
                    describe_checkpoint_read_error(
                        checkpoint,
                        component,
                        Some(region_name),
                        tk,
                        pr,
                        err,
                    )
                })?;
                e.insert(opened);
            }
            let rel_start = ov_start - window_start;
            let rel_end = ov_end - window_start;
            total_read_bytes += rel_end - rel_start;
            segs.push(WindowSeg {
                chunk_index: span.chunk_index,
                src_offset: span.file_offset + (ov_start - span.region_offset) as u64,
                rel_start,
                rel_end,
            });
        }

        if segs.is_empty() {
            dst.fill(0);
            return Ok(());
        }

        #[cfg(any(unix, windows))]
        let max_workers = if total_read_bytes >= PARALLEL_READ_MIN_BYTES {
            std::thread::available_parallelism()
                .map_or(1, |n| n.get())
                .min(PARALLEL_MAX_WORKERS)
        } else {
            1
        };

        #[cfg(any(unix, windows))]
        if max_workers > 1 {
            let slice_bytes = (total_read_bytes / max_workers)
                .clamp(PARALLEL_MIN_SLICE_BYTES, PARALLEL_MAX_SLICE_BYTES);
            let mut jobs: Vec<(usize, u64, &mut [u8])> = Vec::new();
            let mut rest = dst;
            let mut cursor = 0usize;
            for seg in &segs {
                if seg.rel_start > cursor {
                    let (gap, tail) = rest.split_at_mut(seg.rel_start - cursor);
                    gap.fill(0);
                    rest = tail;
                }
                let seg_len = seg.rel_end - seg.rel_start;
                let (mut seg_dst, tail) = rest.split_at_mut(seg_len);
                rest = tail;
                cursor = seg.rel_end;
                let mut src_off = seg.src_offset;
                while !seg_dst.is_empty() {
                    let take = seg_dst.len().min(slice_bytes);
                    let (piece, rem) = seg_dst.split_at_mut(take);
                    jobs.push((seg.chunk_index, src_off, piece));
                    src_off += take as u64;
                    seg_dst = rem;
                }
            }
            if !rest.is_empty() {
                rest.fill(0);
            }

            let workers = jobs.len().min(max_workers);
            if workers > 1 {
                let open_files_ref: &BTreeMap<usize, std::fs::File> = &*open_files;
                let batch_size = jobs.len().div_ceil(workers);
                let mut batches: Vec<Vec<(usize, u64, &mut [u8])>> = Vec::with_capacity(workers);
                let mut remaining = jobs;
                while !remaining.is_empty() {
                    let split_at = remaining.len().saturating_sub(batch_size);
                    let batch = remaining.split_off(split_at);
                    batches.push(batch);
                }

                let run_batch = |batch: Vec<(usize, u64, &mut [u8])>| -> std::result::Result<(), (usize, std::io::Error)> {
                    let max_len = batch.iter().map(|(_, _, s)| s.len()).max().unwrap_or(0);
                    let mut bounce_guard = global_pageable_bounce_pool().checkout(max_len);
                    let bounce = bounce_guard.as_mut_vec();
                    for (chunk_idx, src_off, slice) in batch {
                        let file = &open_files_ref[&chunk_idx];
                        read_exact_at_via_pageable_bounce(file, src_off, slice, bounce)
                            .map_err(|io_err| (chunk_idx, io_err))?;
                    }
                    Ok(())
                };

                let first_err: Option<(usize, std::io::Error)> = std::thread::scope(|s| {
                    let mut iter = batches.into_iter();
                    let first_batch = iter.next();
                    let handles: Vec<_> = iter
                        .map(|batch| s.spawn(move || run_batch(batch)))
                        .collect();
                    let mut err = first_batch.and_then(|b| run_batch(b).err());
                    for handle in handles {
                        match handle.join() {
                            Ok(Ok(())) => {}
                            Ok(Err(e)) => {
                                if err.is_none() {
                                    err = Some(e);
                                }
                            }
                            Err(payload) => std::panic::resume_unwind(payload),
                        }
                    }
                    err
                });
                if let Some((chunk_index, io_err)) = first_err {
                    let (tk, pr) = self.owner_for_chunk(chunk_index);
                    return Err(describe_checkpoint_read_error(
                        checkpoint,
                        component,
                        Some(region_name),
                        tk,
                        pr,
                        tensorfs::store::Error::Io {
                            op: "read",
                            path: checkpoint.chunk_path(chunk_index),
                            source: io_err,
                        },
                    ));
                }
                return Ok(());
            }

            // Degenerate single-job case after splitting: stage through pageable bounce on caller.
            let max_len = jobs.iter().map(|(_, _, s)| s.len()).max().unwrap_or(0);
            let mut bounce_guard = global_pageable_bounce_pool().checkout(max_len);
            let bounce = bounce_guard.as_mut_vec();
            for (chunk_index, src_off, slice) in jobs {
                let file = &open_files[&chunk_index];
                read_exact_at_via_pageable_bounce(file, src_off, slice, bounce).map_err(|io_err| {
                    let (tk, pr) = self.owner_for_chunk(chunk_index);
                    describe_checkpoint_read_error(
                        checkpoint,
                        component,
                        Some(region_name),
                        tk,
                        pr,
                        tensorfs::store::Error::Io {
                            op: "read",
                            path: checkpoint.chunk_path(chunk_index),
                            source: io_err,
                        },
                    )
                })?;
            }
            return Ok(());
        }

        let max_seg_len = segs.iter().map(|s| s.rel_end - s.rel_start).max().unwrap_or(0);
        let mut bounce_guard = global_pageable_bounce_pool().checkout(max_seg_len);
        let bounce = bounce_guard.as_mut_vec();
        let mut written_cursor = 0usize;
        for seg in &segs {
            if seg.rel_start > written_cursor {
                dst[written_cursor..seg.rel_start].fill(0);
            }
            let file = open_files
                .get_mut(&seg.chunk_index)
                .expect("chunk file opened above");
            read_exact_at_via_pageable_bounce_mut(
                file,
                seg.src_offset,
                &mut dst[seg.rel_start..seg.rel_end],
                bounce,
            )
            .map_err(|io_err| {
                let (tk, pr) = self.owner_for_chunk(seg.chunk_index);
                describe_checkpoint_read_error(
                    checkpoint,
                    component,
                    Some(region_name),
                    tk,
                    pr,
                    tensorfs::store::Error::Io {
                        op: "read",
                        path: checkpoint.chunk_path(seg.chunk_index),
                        source: io_err,
                    },
                )
            })?;
            written_cursor = seg.rel_end;
        }
        if written_cursor < dst.len() {
            dst[written_cursor..].fill(0);
        }
        Ok(())
    }

    fn fill_spans_window_with_shared_files(
        &self,
        checkpoint: &tensorfs::store::Checkpoint,
        component: &str,
        region_name: &str,
        shared_files: &Mutex<BTreeMap<usize, Arc<std::fs::File>>>,
        window_start: usize,
        dst: &mut [u8],
    ) -> Result<()> {
        const PARALLEL_READ_MIN_BYTES: usize = 4 * 1024 * 1024;
        const PARALLEL_MAX_WORKERS: usize = 8;
        const PARALLEL_MIN_SLICE_BYTES: usize = 2 * 1024 * 1024;
        const PARALLEL_MAX_SLICE_BYTES: usize = 4 * 1024 * 1024;

        let window_end = window_start.checked_add(dst.len()).ok_or_else(|| {
            Error::Weights(format!("region {region_name:?}: window offset overflow"))
        })?;
        let first_idx = self
            .spans
            .partition_point(|s| s.region_offset + s.length <= window_start);

        struct WindowSeg {
            chunk_index: usize,
            src_offset: u64,
            rel_start: usize,
            rel_end: usize,
        }
        let mut segs: Vec<WindowSeg> = Vec::new();
        let mut needed_chunks: Vec<usize> = Vec::new();
        let mut total_read_bytes = 0usize;
        for span in &self.spans[first_idx..] {
            if span.region_offset >= window_end {
                break;
            }
            let span_end = span.region_offset + span.length;
            let ov_start = span.region_offset.max(window_start);
            let ov_end = span_end.min(window_end);
            if ov_start >= ov_end {
                continue;
            }
            if !needed_chunks.contains(&span.chunk_index) {
                needed_chunks.push(span.chunk_index);
            }
            let rel_start = ov_start - window_start;
            let rel_end = ov_end - window_start;
            total_read_bytes += rel_end - rel_start;
            segs.push(WindowSeg {
                chunk_index: span.chunk_index,
                src_offset: span.file_offset + (ov_start - span.region_offset) as u64,
                rel_start,
                rel_end,
            });
        }

        if segs.is_empty() {
            dst.fill(0);
            return Ok(());
        }

        #[cfg(not(any(unix, windows)))]
        {
            let _ = shared_files;
            let mut open_files = BTreeMap::new();
            return self.fill_spans_window(
                checkpoint,
                component,
                region_name,
                &mut open_files,
                window_start,
                dst,
            );
        }

        #[cfg(any(unix, windows))]
        {
            let files_map = self.resolve_shared_chunk_files(
                checkpoint,
                component,
                region_name,
                shared_files,
                &needed_chunks,
            )?;

            let max_workers = if total_read_bytes >= PARALLEL_READ_MIN_BYTES {
                std::thread::available_parallelism()
                    .map_or(1, |n| n.get())
                    .min(PARALLEL_MAX_WORKERS)
            } else {
                1
            };

            let slice_bytes = if max_workers > 1 {
                (total_read_bytes / max_workers)
                    .clamp(PARALLEL_MIN_SLICE_BYTES, PARALLEL_MAX_SLICE_BYTES)
            } else {
                usize::MAX
            };
            let mut jobs: Vec<(usize, u64, &mut [u8])> = Vec::new();
            let mut rest = dst;
            let mut cursor = 0usize;
            for seg in &segs {
                if seg.rel_start > cursor {
                    let (gap, tail) = rest.split_at_mut(seg.rel_start - cursor);
                    gap.fill(0);
                    rest = tail;
                }
                let seg_len = seg.rel_end - seg.rel_start;
                let (mut seg_dst, tail) = rest.split_at_mut(seg_len);
                rest = tail;
                cursor = seg.rel_end;
                let mut src_off = seg.src_offset;
                while !seg_dst.is_empty() {
                    let take = seg_dst.len().min(slice_bytes);
                    let (piece, rem) = seg_dst.split_at_mut(take);
                    jobs.push((seg.chunk_index, src_off, piece));
                    src_off += take as u64;
                    seg_dst = rem;
                }
            }
            if !rest.is_empty() {
                rest.fill(0);
            }

            let workers = jobs.len().min(max_workers);
            if workers > 1 {
                let files_ref: &BTreeMap<usize, Arc<std::fs::File>> = &files_map;
                let batch_size = jobs.len().div_ceil(workers);
                let mut batches: Vec<Vec<(usize, u64, &mut [u8])>> = Vec::with_capacity(workers);
                let mut remaining = jobs;
                while !remaining.is_empty() {
                    let split_at = remaining.len().saturating_sub(batch_size);
                    let batch = remaining.split_off(split_at);
                    batches.push(batch);
                }

                let run_batch = |batch: Vec<(usize, u64, &mut [u8])>| -> std::result::Result<(), (usize, std::io::Error)> {
                    let max_len = batch.iter().map(|(_, _, s)| s.len()).max().unwrap_or(0);
                    let mut bounce_guard = global_pageable_bounce_pool().checkout(max_len);
                    let bounce = bounce_guard.as_mut_vec();
                    for (chunk_idx, src_off, slice) in batch {
                        let file = &files_ref[&chunk_idx];
                        read_exact_at_via_pageable_bounce(file, src_off, slice, bounce)
                            .map_err(|io_err| (chunk_idx, io_err))?;
                    }
                    Ok(())
                };

                let first_err: Option<(usize, std::io::Error)> = std::thread::scope(|s| {
                    let mut iter = batches.into_iter();
                    let first_batch = iter.next();
                    let handles: Vec<_> = iter
                        .map(|batch| s.spawn(move || run_batch(batch)))
                        .collect();
                    let mut err = first_batch.and_then(|b| run_batch(b).err());
                    for handle in handles {
                        match handle.join() {
                            Ok(Ok(())) => {}
                            Ok(Err(e)) => {
                                if err.is_none() {
                                    err = Some(e);
                                }
                            }
                            Err(payload) => std::panic::resume_unwind(payload),
                        }
                    }
                    err
                });
                if let Some((chunk_index, io_err)) = first_err {
                    let (tk, pr) = self.owner_for_chunk(chunk_index);
                    return Err(describe_checkpoint_read_error(
                        checkpoint,
                        component,
                        Some(region_name),
                        tk,
                        pr,
                        tensorfs::store::Error::Io {
                            op: "read",
                            path: checkpoint.chunk_path(chunk_index),
                            source: io_err,
                        },
                    ));
                }
                return Ok(());
            }

            let max_len = jobs.iter().map(|(_, _, s)| s.len()).max().unwrap_or(0);
            let mut bounce_guard = global_pageable_bounce_pool().checkout(max_len);
            let bounce = bounce_guard.as_mut_vec();
            for (chunk_index, src_off, slice) in jobs {
                let file = &files_map[&chunk_index];
                read_exact_at_via_pageable_bounce(file, src_off, slice, bounce).map_err(|io_err| {
                    let (tk, pr) = self.owner_for_chunk(chunk_index);
                    describe_checkpoint_read_error(
                        checkpoint,
                        component,
                        Some(region_name),
                        tk,
                        pr,
                        tensorfs::store::Error::Io {
                            op: "read",
                            path: checkpoint.chunk_path(chunk_index),
                            source: io_err,
                        },
                    )
                })?;
            }
            Ok(())
        }
    }

    fn owner_for_chunk(&self, chunk_index: usize) -> (Option<&str>, Option<&str>) {
        self.chunk_owners
            .get(&chunk_index)
            .map(|(k, r)| (Some(k.as_str()), (!r.is_empty()).then_some(r.as_str())))
            .unwrap_or((None, None))
    }
}

fn validate_location_bounds(header: &Header, loc: &Location) -> bool {
    if loc.length == 0 {
        return true;
    }
    let Ok(mut chunk) = usize::try_from(loc.chunk) else {
        return false;
    };
    let mut start = loc.offset;
    let mut left = loc.length;
    while left > 0 {
        let Some(c) = header.chunks.get(chunk) else {
            return false;
        };
        if start >= c.length {
            return false;
        }
        let take = left.min(c.length - start);
        left -= take;
        chunk += 1;
        start = 0;
    }
    true
}

#[cfg(unix)]
fn read_exact_at_file_ref(file: &std::fs::File, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, offset)
}

#[cfg(any(windows, test))]
fn read_exact_at_loop(
    mut offset: u64,
    mut buf: &mut [u8],
    mut read_at: impl FnMut(&mut [u8], u64) -> std::io::Result<usize>,
) -> std::io::Result<()> {
    while !buf.is_empty() {
        match read_at(buf, offset) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "failed to fill whole buffer",
                ));
            }
            Ok(n) => {
                buf = &mut buf[n..];
                offset = offset.checked_add(n as u64).ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        "file read offset overflow",
                    )
                })?;
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(windows)]
fn read_exact_at_file_ref(file: &std::fs::File, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    read_exact_at_loop(offset, buf, |chunk, off| file.seek_read(chunk, off))
}

#[cfg(any(unix, windows))]
fn read_exact_at_file(file: &mut std::fs::File, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
    read_exact_at_file_ref(file, offset, buf)
}

#[cfg(not(any(unix, windows)))]
fn read_exact_at_file(file: &mut std::fs::File, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
    use std::io::{Read, Seek, SeekFrom};
    file.seek(SeekFrom::Start(offset))?;
    file.read_exact(buf)
}

/// Stage OS `pread()` through an ordinary pageable `bounce` buffer before copying into `dst`
/// (which may be a `cuMemHostAlloc` DMA-pinned buffer where direct kernel `pread()` collapses to
/// ~16 MB/s on cloud VFIO GPUs).
#[cfg(any(unix, windows))]
fn read_exact_at_via_pageable_bounce(
    file: &std::fs::File,
    mut offset: u64,
    mut dst: &mut [u8],
    bounce: &mut Vec<u8>,
) -> std::io::Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    let want_cap = dst.len().min(PAGEABLE_BOUNCE_CHUNK_BYTES);
    if bounce.len() < want_cap {
        bounce.resize(want_cap, 0);
    }
    while !dst.is_empty() {
        let take = dst.len().min(bounce.len());
        read_exact_at_file_ref(file, offset, &mut bounce[..take])?;
        dst[..take].copy_from_slice(&bounce[..take]);
        offset = offset.checked_add(take as u64).ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "file read offset overflow")
        })?;
        dst = &mut dst[take..];
    }
    Ok(())
}

fn read_exact_at_via_pageable_bounce_mut(
    file: &mut std::fs::File,
    mut offset: u64,
    mut dst: &mut [u8],
    bounce: &mut Vec<u8>,
) -> std::io::Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    let want_cap = dst.len().min(PAGEABLE_BOUNCE_CHUNK_BYTES);
    if bounce.len() < want_cap {
        bounce.resize(want_cap, 0);
    }
    while !dst.is_empty() {
        let take = dst.len().min(bounce.len());
        read_exact_at_file(file, offset, &mut bounce[..take])?;
        dst[..take].copy_from_slice(&bounce[..take]);
        offset = offset.checked_add(take as u64).ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "file read offset overflow")
        })?;
        dst = &mut dst[take..];
    }
    Ok(())
}

#[cfg(all(feature = "cuda", any(unix, windows)))]
fn read_exact_at_uninit_via_pageable_bounce(
    file: &std::fs::File,
    mut offset: u64,
    mut dst: crate::cuda_ffi::UninitByteSlice<'_>,
    bounce: &mut Vec<u8>,
) -> std::io::Result<crate::cuda_ffi::InitProof> {
    let mut proof = crate::cuda_ffi::InitProof::empty();
    if dst.is_empty() {
        return Ok(proof);
    }
    let want_cap = dst.len().min(PAGEABLE_BOUNCE_CHUNK_BYTES);
    if bounce.len() < want_cap {
        bounce.resize(want_cap, 0);
    }
    while !dst.is_empty() {
        let take = dst.len().min(bounce.len());
        let (head, tail) = dst.split_at(take);
        read_exact_at_file_ref(file, offset, &mut bounce[..take])?;
        proof = proof.combine(head.copy_from(&bounce[..take]));
        offset = offset.checked_add(take as u64).ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "file read offset overflow")
        })?;
        dst = tail;
    }
    Ok(proof)
}

#[cfg(all(feature = "cuda", not(any(unix, windows))))]
fn read_exact_at_uninit_via_pageable_bounce(
    file: &std::fs::File,
    offset: u64,
    dst: crate::cuda_ffi::UninitByteSlice<'_>,
    _bounce: &mut Vec<u8>,
) -> std::io::Result<crate::cuda_ffi::InitProof> {
    dst.read_exact_at(file, offset)
}

#[inline]
fn is_transformed_role(role: &str) -> bool {
    matches!(role, "decoded_bf16" | "convert_bf16" | "convert_f32")
}

/// Asset filename placed by Cozy's composed adapter view (`engine::adapter::compose`) on adapted
/// checkpoint components where base `<path>.weight`/`.bias` tensors were renamed to
/// `<path>.base_layer.weight`/`.bias`.
pub const COMPOSED_ADAPTER_GRAPH_ASSET: &str = "model_adapters.json";

/// Map a canonical base tensor key (`"<path>.weight"` / `"<path>.bias"`) to its composed PEFT
/// adapter-view physical key (`"<path>.base_layer.weight"` / `"<path>.base_layer.bias"`).
pub fn base_layer_alias_key(key: &str) -> Option<String> {
    if let Some(stem) = key.strip_suffix(".weight") {
        if !stem.ends_with(".base_layer") {
            return Some(format!("{stem}.base_layer.weight"));
        }
    } else if let Some(stem) = key.strip_suffix(".bias")
        && !stem.ends_with(".base_layer")
    {
        return Some(format!("{stem}.base_layer.bias"));
    }
    None
}

/// Strip the composed PEFT `.base_layer` infix (`"<path>.base_layer.weight"` -> `"<path>.weight"`,
/// `"<path>.base_layer.bias"` -> `"<path>.bias"`).
pub fn strip_base_layer_alias_key(key: &str) -> Option<String> {
    if let Some(stem) = key.strip_suffix(".base_layer.weight") {
        return Some(format!("{stem}.weight"));
    }
    if let Some(stem) = key.strip_suffix(".base_layer.bias") {
        return Some(format!("{stem}.bias"));
    }
    None
}

/// Always take an exact physical key, including when its encoding is unsupported.
/// Only an absent key can fall back to a composed view's base-layer alias.
fn resolve_with_alias<'a>(
    key: &str,
    lookup: impl Fn(&str) -> Option<&'a Tensor>,
    composed: impl FnOnce() -> bool,
) -> Option<&'a Tensor> {
    lookup(key).or_else(|| {
        if !composed() {
            return None;
        }
        lookup(&base_layer_alias_key(key)?)
    })
}

/// Use the header's existing component and tensor index for checkpoint-backed lookups.
pub(crate) fn resolve_header_tensor<'a>(
    header: &'a Header,
    component: &str,
    key: &str,
) -> Option<&'a Tensor> {
    resolve_with_alias(
        key,
        |k| header.tensor(component, k),
        || header.component(component).is_some_and(|c| c.assets.contains_key(COMPOSED_ADAPTER_GRAPH_ASSET)),
    )
}

/// Component-only lookup for callers without a header, with the same composed-view rules.
pub fn resolve_component_tensor<'a>(
    comp: &'a tensorfs::format::Component,
    key: &str,
) -> Option<&'a tensorfs::format::Tensor> {
    resolve_with_alias(
        key,
        |k| comp.tensors.iter().find(|t| t.key == k),
        || comp.assets.contains_key(COMPOSED_ADAPTER_GRAPH_ASSET),
    )
}

/// Return the canonical base tensor key for `key` inside `comp`, stripping the composed PEFT
/// `.base_layer` infix when `comp` is a Cozy composed adapter view (`model_adapters.json`).
#[inline]
pub fn canonical_component_tensor_key<'a>(
    comp: &tensorfs::format::Component,
    key: &'a str,
) -> std::borrow::Cow<'a, str> {
    if comp.assets.contains_key(COMPOSED_ADAPTER_GRAPH_ASSET)
        && let Some(canonical) = strip_base_layer_alias_key(key)
    {
        return std::borrow::Cow::Owned(canonical);
    }
    std::borrow::Cow::Borrowed(key)
}

/// Compute a canonical immutable [`ChunkSha256`] identifying the exact packed byte image of
/// `layout` drawn from `checkpoint`'s content-addressed TensorFS chunks (`#4301`).
///
/// - **1-to-1 single-chunk fast path:** If the region holds a single untransformed tensor part
///   covering an entire TensorFS chunk (`!is_transformed_role(role) && chunk_offset == 0 &&
///   length == chunk.length == alloc_len`), returns that TensorFS chunk's raw SHA-256 verbatim.
/// - **Multi-tensor / packed block path:** Hashes `alloc_len` plus every tensor's target dtype/shape
///   and every `(region_offset, length, role, dtype, shape, chunk_sha256, chunk_offset)` in
///   deterministic layout order with SHA-256. For any converted/decoded tensor (`decoded_bf16`,
///   `convert_bf16`, `convert_f32`), also hashes `hdr_tensor`'s source dtype, source shape,
///   encoding scheme/params, and every chunk SHA referenced by `hdr_tensor.body` (including
///   quantization scales/metadata), returning `None` if header lookup fails so distinct decoded
///   weights can NEVER alias.
pub fn compute_region_content_sha256(
    checkpoint: &Checkpoint,
    component: &str,
    layout: &BlockRegionLayout,
    alloc_len: usize,
) -> Option<ChunkSha256> {
    if layout.tensors.is_empty() || alloc_len == 0 {
        return None;
    }
    let objects = &checkpoint.header().chunks;

    // 1-to-1 direct chunk match: only for raw untransformed bytes!
    if layout.tensors.len() == 1 && layout.tensors[0].parts.len() == 1 {
        let part = &layout.tensors[0].parts[0];
        if !is_transformed_role(&part.role)
            && part.region_offset == 0
            && part.chunk_offset == 0
            && part.length == alloc_len as u64
            && let Some(obj) = objects.get(part.chunk as usize)
            && obj.length == part.length
            && let Some(raw_sha) = parse_chunk_sha256(&obj.sha256)
        {
            return Some(raw_sha);
        }
    }

    let mut hasher = tensorfs::sha256::Sha256::new();
    hasher.update(b"cozy.strassen.region.v1\0");
    hasher.update(&(alloc_len as u64).to_le_bytes());
    for tensor in &layout.tensors {
        hasher.update(&(tensor.logical_dtype.len() as u32).to_le_bytes());
        hasher.update(tensor.logical_dtype.as_bytes());
        hasher.update(&(tensor.logical_shape.len() as u32).to_le_bytes());
        for &dim in &tensor.logical_shape {
            hasher.update(&dim.to_le_bytes());
        }

        let has_transformed = tensor.parts.iter().any(|p| is_transformed_role(&p.role));
        if has_transformed {
            let hdr_tensor = resolve_header_tensor(checkpoint.header(), component, &tensor.key)?;
            hasher.update(b"transformed\0");
            let src_dtype = hdr_tensor.dtype.name();
            hasher.update(&(src_dtype.len() as u32).to_le_bytes());
            hasher.update(src_dtype.as_bytes());
            hasher.update(&(hdr_tensor.shape.len() as u32).to_le_bytes());
            for &dim in &hdr_tensor.shape {
                hasher.update(&dim.to_le_bytes());
            }
            match &hdr_tensor.body {
                Body::Data(loc) => {
                    hasher.update(b"data\0");
                    let obj = objects.get(loc.chunk as usize)?;
                    let chunk_sha = parse_chunk_sha256(&obj.sha256)?;
                    hasher.update(&chunk_sha);
                    hasher.update(&loc.offset.to_le_bytes());
                    hasher.update(&loc.length.to_le_bytes());
                }
                Body::Encoded { encoding, parts } => {
                    hasher.update(b"encoded\0");
                    hasher.update(&(encoding.scheme.len() as u32).to_le_bytes());
                    hasher.update(encoding.scheme.as_bytes());
                    let params_json = serde_json::to_vec(&encoding.params).ok()?;
                    hasher.update(&(params_json.len() as u32).to_le_bytes());
                    hasher.update(&params_json);
                    hasher.update(&(parts.len() as u32).to_le_bytes());
                    for sp in parts {
                        let obj = objects.get(sp.chunk as usize)?;
                        let chunk_sha = parse_chunk_sha256(&obj.sha256)?;
                        hasher.update(&(sp.role.len() as u32).to_le_bytes());
                        hasher.update(sp.role.as_bytes());
                        let sp_dtype = sp.dtype.name();
                        hasher.update(&(sp_dtype.len() as u32).to_le_bytes());
                        hasher.update(sp_dtype.as_bytes());
                        hasher.update(&(sp.shape.len() as u32).to_le_bytes());
                        for &dim in &sp.shape {
                            hasher.update(&dim.to_le_bytes());
                        }
                        hasher.update(&chunk_sha);
                        hasher.update(&sp.offset.to_le_bytes());
                        hasher.update(&sp.length.to_le_bytes());
                    }
                }
            }
        }

        for part in &tensor.parts {
            let obj = objects.get(part.chunk as usize)?;
            let chunk_sha = parse_chunk_sha256(&obj.sha256)?;
            hasher.update(&part.region_offset.to_le_bytes());
            hasher.update(&part.length.to_le_bytes());
            hasher.update(&part.chunk_offset.to_le_bytes());
            hasher.update(&(part.role.len() as u32).to_le_bytes());
            hasher.update(part.role.as_bytes());
            hasher.update(&(part.dtype.len() as u32).to_le_bytes());
            hasher.update(part.dtype.as_bytes());
            hasher.update(&(part.shape.len() as u32).to_le_bytes());
            for &dim in &part.shape {
                hasher.update(&dim.to_le_bytes());
            }
            hasher.update(&chunk_sha);
        }
    }
    Some(hasher.finish())
}

/// Checkpoint-scoped fallback key used only when [`compute_region_content_sha256`] returns `None`,
/// mixing `checkpoint.id().sha256` so two distinct checkpoints can NEVER collide in host RAM.
fn fallback_region_host_key(
    checkpoint: &Checkpoint,
    component: &str,
    layout: &BlockRegionLayout,
    alloc_len: usize,
) -> ChunkSha256 {
    let mut h = tensorfs::sha256::Sha256::new();
    h.update(b"cozy.strassen.region.fallback.v1\0");
    h.update(checkpoint.id().sha256.as_bytes());
    h.update(b"\0");
    h.update(component.as_bytes());
    h.update(b"\0");
    h.update(layout.name.as_bytes());
    h.update(&(alloc_len as u64).to_le_bytes());
    h.finish()
}

static GLOBAL_HOST_BYTES_POOL: OnceLock<HostChunkPool<Arc<[u8]>>> = OnceLock::new();

fn global_host_bytes_pool() -> &'static HostChunkPool<Arc<[u8]>> {
    GLOBAL_HOST_BYTES_POOL.get_or_init(HostChunkPool::new)
}

/// Snapshot of process-wide host-RAM packed-bytes chunk deduplication counters.
pub fn host_bytes_pool_stats() -> SlabPoolStats {
    global_host_bytes_pool().stats()
}

/// Pre-pack one checkpoint region into the process-wide content-addressed host-RAM pool
/// (`HostChunkPool<Arc<[u8]>>`). Returns `(slab, disk_bytes_read, deduplicated)`.
///
/// If another model/checkpoint (or an earlier background prewarm) already packed this exact
/// content SHA-256, returns the shared `Arc<HostSlab<Arc<[u8]>>>` with **0 disk I/O and 0 extra
/// host RAM**.
pub fn prepack_checkpoint_region_host_bytes(
    checkpoint: &Checkpoint,
    component: &str,
    layout: &BlockRegionLayout,
) -> Result<(Arc<HostSlab<Arc<[u8]>>>, u64, bool)> {
    let aligned_len = usize::try_from(layout.aligned_bytes).map_err(|_| {
        Error::Weights(format!(
            "region {:?} size {} exceeds usize",
            layout.name, layout.aligned_bytes
        ))
    })?;
    let alloc_len = aligned_len.max(256);
    let sha = compute_region_content_sha256(checkpoint, component, layout, alloc_len)
        .unwrap_or_else(|| fallback_region_host_key(checkpoint, component, layout, alloc_len));
    let mut disk_bytes_read = 0u64;
    let acq = global_host_bytes_pool().get_or_try_insert(sha, alloc_len, || {
        // RS-1: Enforce live host-RAM admission before allocating anonymous pageable host RAM so
        // background pre-packing can never OOM-kill the daemon.
        if !live_host_admission_allows_pin(alloc_len) {
            return Err(Error::Weights(format!(
                "host RAM admission insufficient to prepack region {:?} ({alloc_len} B)",
                layout.name
            )));
        }
        let mut buf = vec![0u8; alloc_len];
        disk_bytes_read = pack_checkpoint_region_bytes(checkpoint, component, layout, &mut buf)?;
        Ok::<Arc<[u8]>, Error>(Arc::from(buf))
    })?;
    Ok((acq.slab, disk_bytes_read, acq.deduplicated))
}

/// Retained pre-packed host-RAM slabs produced by background pre-warming (`#4301`).
///
/// Holding this guard keeps the ref-counted `HostSlab`s alive in the process-wide
/// `HostChunkPool` so when Model B starts `on_invoke`, its weight loader gets instant 0-I/O
/// cache hits. Dropping this guard releases any unshared slabs immediately.
pub struct PrepackedHostWeights {
    pub slabs: Vec<Arc<HostSlab<Arc<[u8]>>>>,
    pub total_bytes: u64,
    pub disk_bytes_read: u64,
    pub deduplicated_regions: usize,
    pub completed: bool,
}

/// Pre-pack every non-Direct (`Packed`) region (`pinned` + `blocks`) of `resolved` from
/// `checkpoint` into the process-wide content-addressed host-RAM pool, polling `cancel` and live
/// `varena::ledger::host::admission` before every region (`RS-1`).
///
/// Direct-eligible regions bind directly from TensorFS chunk files and NEVER read
/// `global_host_bytes_pool`, so they are skipped completely here (Engine's `stage` already warms
/// the OS page cache).
pub fn prepack_checkpoint_regions_into_host_pool(
    checkpoint: &Checkpoint,
    resolved: &ResolvedModelWeights,
    cancel: &AtomicBool,
) -> Result<PrepackedHostWeights> {
    let mut slabs = Vec::with_capacity(1 + resolved.blocks.len());
    let mut total_bytes = 0u64;
    let mut disk_bytes_read = 0u64;
    let mut deduplicated_regions = 0usize;

    let regions = std::iter::once(&resolved.pinned).chain(resolved.blocks.iter());
    for layout in regions {
        if cancel.load(Ordering::Acquire) {
            return Ok(PrepackedHostWeights {
                slabs,
                total_bytes,
                disk_bytes_read,
                deduplicated_regions,
                completed: false,
            });
        }
        if layout.tensors.is_empty() || DirectChunkPlan::is_direct_eligible(layout) {
            continue;
        }
        let aligned_len = usize::try_from(layout.aligned_bytes).map_err(|_| {
            Error::Weights(format!(
                "region {:?} size {} exceeds usize",
                layout.name, layout.aligned_bytes
            ))
        })?;
        let alloc_len = aligned_len.max(256);
        let sha = compute_region_content_sha256(checkpoint, &resolved.component, layout, alloc_len)
            .unwrap_or_else(|| {
                fallback_region_host_key(checkpoint, &resolved.component, layout, alloc_len)
            });
        if global_host_bytes_pool().get(&sha, alloc_len).is_none()
            && !live_host_admission_allows_pin(alloc_len)
        {
            tracing::debug!(
                region = %layout.name,
                alloc_len,
                "stopping background host pre-pack: host RAM admission exhausted"
            );
            return Ok(PrepackedHostWeights {
                slabs,
                total_bytes,
                disk_bytes_read,
                deduplicated_regions,
                completed: false,
            });
        }
        let (slab, read_bytes, dedup) =
            prepack_checkpoint_region_host_bytes(checkpoint, &resolved.component, layout)?;
        total_bytes = total_bytes.saturating_add(slab.bytes() as u64);
        disk_bytes_read = disk_bytes_read.saturating_add(read_bytes);
        if dedup {
            deduplicated_regions += 1;
        }
        slabs.push(slab);
    }

    Ok(PrepackedHostWeights {
        slabs,
        total_bytes,
        disk_bytes_read,
        deduplicated_regions,
        completed: true,
    })
}

/// Configuration for [`PrefetchPipeline`] (and CUDA `varena_bind::AsyncWeightLoader`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefetchPipelineConfig {
    /// Maximum concurrent I/O worker threads reading checkpoint chunks via [`PageableBouncePool`].
    pub io_workers: usize,
    /// Number of reusable host staging buffers in the bounded ring (`>= io_workers`).
    pub ring_slots: usize,
    /// VRAM headroom margin preserved by non-evicting background GPU pre-uploads.
    pub vram_margin_bytes: usize,
}

impl Default for PrefetchPipelineConfig {
    fn default() -> Self {
        let io_workers = std::thread::available_parallelism()
            .map_or(2, |n| n.get())
            .clamp(2, 8);
        Self {
            io_workers,
            ring_slots: io_workers.max(4),
            vram_margin_bytes: 512 * 1024 * 1024,
        }
    }
}

/// Telemetry returned by [`PrefetchPipeline`] and `AsyncWeightLoader::prefetch_regions`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefetchPipelineStats {
    pub regions_submitted: u64,
    pub regions_completed: u64,
    pub regions_deduplicated: u64,
    pub regions_skipped_headroom: u64,
    pub bytes_read_from_disk: u64,
    pub bytes_reused_from_pinned_cache: u64,
    pub bytes_uploaded: u64,
}

/// One direct-streamable checkpoint region queued for [`PrefetchPipeline`].
#[derive(Debug, Clone)]
pub struct PrefetchItem {
    pub name: String,
    pub plan: DirectChunkPlan,
    pub pin_class: varena::PinClass,
    pub shared_key: SharedPinnedRegionKey,
    pub content_sha: Option<ChunkSha256>,
    pub owner_tag: String,
}

/// Bounded multi-stage prefetch pipeline overlapping parallel pageable-bounce NVMe `pread`
/// (with `SharedPinnedHostWeightCache` instant hits and cached chunk file descriptors) against
/// an ordered consumer/upload stage using a bounded ring of reusable staging buffers (zero
/// per-block buffer churn once warm).
pub struct PrefetchPipeline;

impl PrefetchPipeline {
    /// Run the bounded prefetch pipeline over `items`, prioritizing [`varena::PinClass::LoopPrefix`]
    /// items first and delivering each region's contiguous bytes in order to `on_region_ready`.
    ///
    /// - When `cache` already holds a populated slab for `(item.shared_key, item.content_sha)`,
    ///   delivers it with **0 disk I/O** (`bytes_reused_from_pinned_cache += len`).
    /// - Otherwise reads via [`DirectChunkPlan::fill_window_with_shared_files`] (parallel
    ///   [`PageableBouncePool`] `pread` + inline patches) into a recycled ring buffer.
    /// - Returning `Ok(false)` from `on_region_ready` stops scheduling further regions cleanly
    ///   (e.g. tight VRAM headroom or active CUDA graph capture) without treating it as an error.
    #[allow(clippy::too_many_arguments)]
    pub fn run_with_cache<T, B, F>(
        config: PrefetchPipelineConfig,
        checkpoint: &Checkpoint,
        component: &str,
        items: &[PrefetchItem],
        cache: Option<&SharedPinnedHostWeightCache<T>>,
        as_bytes: B,
        cancel: &AtomicBool,
        mut on_region_ready: F,
    ) -> Result<PrefetchPipelineStats>
    where
        T: PinnedBackingPayload + 'static,
        B: Fn(&T) -> &[u8] + Send + Sync,
        F: FnMut(&PrefetchItem, &[u8]) -> Result<bool>,
    {
        let mut stats = PrefetchPipelineStats {
            regions_submitted: items.len() as u64,
            ..Default::default()
        };
        if items.is_empty() || cancel.load(Ordering::Acquire) {
            return Ok(stats);
        }

        // Order `LoopPrefix` items ahead of `StreamTail` / `Evictable` while preserving relative
        // block order within each priority class.
        let mut order: Vec<usize> = (0..items.len()).collect();
        order.sort_by(|&a, &b| items[b].pin_class.cmp(&items[a].pin_class));

        let io_workers = config.io_workers.max(1).min(order.len());
        // Guarantee `ring_slots >= io_workers` so the worker owning `next_expected` can NEVER
        // deadlock waiting on out-of-order workers for a free staging slot.
        let ring_slots = config.ring_slots.max(io_workers).max(1);

        enum ReadyPayload<T> {
            Cached(T),
            Staged { buf: Vec<u8>, len: usize, disk_bytes: u64 },
        }

        struct RingState<T> {
            free_bufs: Vec<Vec<u8>>,
            allocated_bufs: usize,
            ready: VecDeque<(usize, usize, Result<ReadyPayload<T>>)>,
            active_producers: usize,
            stop: bool,
        }

        let ring_mu = Mutex::new(RingState::<T> {
            free_bufs: Vec::with_capacity(ring_slots),
            allocated_bufs: 0,
            ready: VecDeque::with_capacity(ring_slots),
            active_producers: io_workers,
            stop: false,
        });
        let ring_free_cv = Condvar::new();
        let ring_ready_cv = Condvar::new();
        let next_work = AtomicUsize::new(0);
        let shared_files: Mutex<BTreeMap<usize, Arc<std::fs::File>>> = Mutex::new(BTreeMap::new());

        let stop_flag = || {
            cancel.load(Ordering::Acquire)
                || ring_mu.lock().unwrap_or_else(|e| e.into_inner()).stop
        };

        let consumer_result: Result<()> = std::thread::scope(|s| {
            let mut producer_handles = Vec::with_capacity(io_workers);
            for _ in 0..io_workers {
                let order_ref = &order;
                let ring_mu_ref = &ring_mu;
                let ring_free_ref = &ring_free_cv;
                let ring_ready_ref = &ring_ready_cv;
                let next_work_ref = &next_work;
                let shared_files_ref = &shared_files;
                producer_handles.push(s.spawn(move || {
                    loop {
                        if cancel.load(Ordering::Acquire) {
                            break;
                        }
                        let seq = next_work_ref.fetch_add(1, Ordering::AcqRel);
                        if seq >= order_ref.len() {
                            break;
                        }
                        if ring_mu_ref.lock().unwrap_or_else(|e| e.into_inner()).stop {
                            break;
                        }
                        let item_idx = order_ref[seq];
                        let item = &items[item_idx];

                        // Fast path: reuse already-cached pinned host slab with 0 disk I/O!
                        if let Some(c) = cache
                            && let Some(hit) = c.get(&item.shared_key, item.content_sha)
                        {
                            let mut st = ring_mu_ref.lock().unwrap_or_else(|e| e.into_inner());
                            if st.stop {
                                break;
                            }
                            st.ready.push_back((seq, item_idx, Ok(ReadyPayload::Cached(hit))));
                            ring_ready_ref.notify_one();
                            continue;
                        }

                        // Checkout or lazily allocate one bounded reusable staging buffer.
                        let mut buf = {
                            let mut st = ring_mu_ref.lock().unwrap_or_else(|e| e.into_inner());
                            loop {
                                if st.stop || cancel.load(Ordering::Acquire) {
                                    break None;
                                }
                                if let Some(b) = st.free_bufs.pop() {
                                    break Some(b);
                                }
                                if st.allocated_bufs < ring_slots {
                                    st.allocated_bufs += 1;
                                    break Some(Vec::new());
                                }
                                st = ring_free_ref.wait(st).unwrap_or_else(|e| e.into_inner());
                            }
                        };
                        let Some(mut staging) = buf.take() else {
                            break;
                        };
                        let len = item.plan.region_len;
                        if staging.len() < len {
                            staging.resize(len, 0);
                        }
                        let res = item
                            .plan
                            .fill_window_with_shared_files(
                                checkpoint,
                                component,
                                &item.name,
                                shared_files_ref,
                                0,
                                &mut staging[..len],
                            )
                            .map(|()| ReadyPayload::Staged {
                                buf: staging,
                                len,
                                disk_bytes: item.plan.total_data_bytes,
                            });
                        let mut st = ring_mu_ref.lock().unwrap_or_else(|e| e.into_inner());
                        st.ready.push_back((seq, item_idx, res));
                        ring_ready_ref.notify_one();
                    }

                    let mut st = ring_mu_ref.lock().unwrap_or_else(|e| e.into_inner());
                    st.active_producers = st.active_producers.saturating_sub(1);
                    ring_ready_ref.notify_all();
                }));
            }

            // Consumer stage: drain in exact deterministic `seq` order and recycle staging buffers.
            let mut next_expected = 0usize;
            let mut buffered: BTreeMap<usize, (usize, Result<ReadyPayload<T>>)> = BTreeMap::new();
            let mut first_err: Option<Error> = None;

            while next_expected < order.len() && first_err.is_none() && !stop_flag() {
                while !buffered.contains_key(&next_expected) {
                    let popped = {
                        let mut st = ring_mu.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if let Some(entry) = st.ready.pop_front() {
                                break Some(entry);
                            }
                            if st.active_producers == 0 || st.stop || cancel.load(Ordering::Acquire) {
                                break None;
                            }
                            st = ring_ready_cv.wait(st).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    let Some((seq, item_idx, payload_res)) = popped else {
                        break;
                    };
                    buffered.insert(seq, (item_idx, payload_res));
                }

                let Some((item_idx, payload_res)) = buffered.remove(&next_expected) else {
                    break;
                };
                next_expected += 1;
                let item = &items[item_idx];
                match payload_res {
                    Ok(ReadyPayload::Cached(val)) => {
                        let slice = as_bytes(&val);
                        stats.bytes_reused_from_pinned_cache = stats
                            .bytes_reused_from_pinned_cache
                            .saturating_add(slice.len() as u64);
                        match on_region_ready(item, slice) {
                            Ok(true) => {
                                stats.regions_completed += 1;
                                stats.bytes_uploaded =
                                    stats.bytes_uploaded.saturating_add(slice.len() as u64);
                            }
                            Ok(false) => {
                                stats.regions_skipped_headroom += 1;
                                let mut st = ring_mu.lock().unwrap_or_else(|e| e.into_inner());
                                st.stop = true;
                                ring_free_cv.notify_all();
                                break;
                            }
                            Err(err) => {
                                first_err = Some(err);
                                let mut st = ring_mu.lock().unwrap_or_else(|e| e.into_inner());
                                st.stop = true;
                                ring_free_cv.notify_all();
                                break;
                            }
                        }
                    }
                    Ok(ReadyPayload::Staged {
                        buf,
                        len,
                        disk_bytes,
                    }) => {
                        stats.bytes_read_from_disk =
                            stats.bytes_read_from_disk.saturating_add(disk_bytes);
                        let res = on_region_ready(item, &buf[..len]);
                        // Recycle staging buffer back to the bounded ring immediately!
                        {
                            let mut st = ring_mu.lock().unwrap_or_else(|e| e.into_inner());
                            st.free_bufs.push(buf);
                            ring_free_cv.notify_one();
                        }
                        match res {
                            Ok(true) => {
                                stats.regions_completed += 1;
                                stats.bytes_uploaded =
                                    stats.bytes_uploaded.saturating_add(len as u64);
                            }
                            Ok(false) => {
                                stats.regions_skipped_headroom += 1;
                                let mut st = ring_mu.lock().unwrap_or_else(|e| e.into_inner());
                                st.stop = true;
                                ring_free_cv.notify_all();
                                break;
                            }
                            Err(err) => {
                                first_err = Some(err);
                                let mut st = ring_mu.lock().unwrap_or_else(|e| e.into_inner());
                                st.stop = true;
                                ring_free_cv.notify_all();
                                break;
                            }
                        }
                    }
                    Err(err) => {
                        first_err = Some(err);
                        let mut st = ring_mu.lock().unwrap_or_else(|e| e.into_inner());
                        st.stop = true;
                        ring_free_cv.notify_all();
                        break;
                    }
                }
            }

            // Signal stop & recycle any remaining buffered staging slots so all producers exit.
            {
                let mut st = ring_mu.lock().unwrap_or_else(|e| e.into_inner());
                st.stop = true;
                for (_, (_, payload)) in buffered {
                    if let Ok(ReadyPayload::Staged { buf, .. }) = payload {
                        st.free_bufs.push(buf);
                    }
                }
                ring_free_cv.notify_all();
            }
            for handle in producer_handles {
                let _ = handle.join();
            }
            match first_err {
                Some(err) => Err(err),
                None => Ok(()),
            }
        });
        consumer_result?;
        Ok(stats)
    }
}

#[cfg(feature = "cuda")]
pub mod varena_bind {
    //! Live `varena::Region` weight binding for `--features cuda`.

    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex, OnceLock};

    use tensorfs::store::Checkpoint;
    use varena::chunk_slab::{ChunkSha256, HostChunkPool, HostSlab, SlabPoolStats};

    use super::{
        BlockRegionLayout, BoundTensor, DirectChunkPlan, PinnedBackingPayload,
        PrefetchPipelineConfig, PrefetchPipelineStats, QuantLane, ResolvedModelWeights,
        SharedPinnedHostCacheStats, SharedPinnedHostWeightCache, SharedPinnedRegionKey,
        SharedPinnedSlot, compute_region_content_sha256, direct_pinned_owner_tag,
        global_host_bytes_pool,
    };
    use crate::cuda_ffi::varena_bridge::{
        VarenaUploadContext, map_varena_err, prefetch_region_on, release_pin_fenced, use_region_on,
    };
    use crate::cuda_ffi::{
        CuDevicePtr, CudaBlockGraphRuntime, PinnedHostBuf, StreamHandle,
    };
    use crate::diffusion::f32_to_bf16_bits;
    use crate::{Error, Result};

    /// Default process-wide upper ceiling for pinned host-RAM weight caches (`16 GiB`).
    /// Actual runtime limit is governed by [`super::global_pinned_host_budget`]:
    /// `min(20% of host RAM, 16 GiB)`, overridable via `COZY_PINNED_HOST_BUDGET_MIB`.
    pub const DEFAULT_PINNED_HOST_BUDGET_BYTES: usize =
        super::MAX_DEFAULT_PINNED_HOST_BUDGET_BYTES;

    /// Underlying GPU storage backing one packed weight region (pinned shared or one DiT block).
    pub enum RegionBacking {
        /// `varena` VMM stable virtual-address region backed by a [`varena::Source`].
        Varena(Arc<varena::Region>),
    }

    /// Pre-packed host memory backing one checkpoint weight region for fast PCIe refills.
    #[derive(Clone)]
    enum PackedHostRegion {
        Pinned(Arc<PinnedHostBuf>),
        Pageable(Arc<Vec<u8>>),
        SharedBytes(Arc<HostSlab<Arc<[u8]>>>),
    }

    static GLOBAL_CUDA_HOST_CHUNK_POOL: OnceLock<HostChunkPool<PackedHostRegion>> = OnceLock::new();

    fn global_cuda_host_chunk_pool() -> &'static HostChunkPool<PackedHostRegion> {
        GLOBAL_CUDA_HOST_CHUNK_POOL.get_or_init(HostChunkPool::new)
    }

    /// Snapshot of CUDA pinned/pageable host-RAM chunk deduplication stats.
    pub fn cuda_host_chunk_pool_stats() -> SlabPoolStats {
        global_cuda_host_chunk_pool().stats()
    }

    /// Guard retaining background pre-uploaded `varena::Region`s (whose content-addressed
    /// physical VRAM slabs stay resident and `ready = true` in `varena::ChunkSlabPool` for
    /// zero-copy `cuMemMap` aliasing when Model B starts `on_invoke`).
    pub struct PreuploadedGpuWeights {
        pub regions: Vec<Arc<varena::Region>>,
        pub uploaded_regions: usize,
        pub deduplicated_regions: usize,
        pub completed: bool,
    }

    /// RAII handle for a background [`AsyncWeightLoader::prefetch_regions`] task.
    ///
    /// Cancels and joins the background loader thread cleanly on drop if not explicitly waited.
    pub struct AsyncPrefetchHandle {
        cancel: Arc<AtomicBool>,
        done: Arc<AtomicBool>,
        join: Option<std::thread::JoinHandle<PrefetchPipelineStats>>,
    }

    impl AsyncPrefetchHandle {
        /// Request prompt cooperative cancellation of the background pre-upload task.
        pub fn cancel(&self) {
            self.cancel.store(true, Ordering::Release);
        }

        /// Returns `true` once the background pre-upload thread has finished.
        pub fn is_done(&self) -> bool {
            self.done.load(Ordering::Acquire)
        }

        /// Wait for the background pre-upload thread to finish and return its telemetry snapshot.
        pub fn wait(mut self) -> PrefetchPipelineStats {
            self.join
                .take()
                .and_then(|h| h.join().ok())
                .unwrap_or_default()
        }
    }

    impl Drop for AsyncPrefetchHandle {
        fn drop(&mut self) {
            self.cancel.store(true, Ordering::Release);
            if let Some(handle) = self.join.take() {
                let _ = handle.join();
            }
        }
    }

    /// Background cold-boot async weight pre-uploader (`Owner decision 2026-12-21`):
    /// pipelines parallel pageable-bounce NVMe `pread` through a pre-allocated reusable pinned
    /// staging ring (`VarenaUploadContext`, zero per-block `cuMemHostAlloc` stalls) onto an
    /// asynchronous CUDA H2D copy stream so `LoopPrefix` / `FullResident` blocks pre-upload
    /// concurrently during model load and text-encoder execution!
    pub struct AsyncWeightLoader {
        device: Arc<varena::GpuMemoryManager>,
        upload: Arc<VarenaUploadContext>,
        config: PrefetchPipelineConfig,
    }

    impl AsyncWeightLoader {
        /// Create a loader backed by a dedicated CUDA upload context (`low_priority = true` for
        /// non-interfering background pre-uploads alongside an active model).
        pub fn new(
            runtime: &CudaBlockGraphRuntime,
            device: Arc<varena::GpuMemoryManager>,
            low_priority: bool,
        ) -> Result<Self> {
            let upload = if low_priority {
                Arc::new(VarenaUploadContext::from_runtime_low_priority(runtime)?)
            } else {
                let ctx = VarenaUploadContext::from_runtime(runtime)?;
                ctx.set_async_enabled(true);
                Arc::new(ctx)
            };
            Ok(Self {
                device,
                upload,
                config: PrefetchPipelineConfig::default(),
            })
        }

        /// Wrap an existing [`VarenaUploadContext`] and [`PrefetchPipelineConfig`].
        pub fn with_upload(
            device: Arc<varena::GpuMemoryManager>,
            upload: Arc<VarenaUploadContext>,
            config: PrefetchPipelineConfig,
        ) -> Self {
            Self {
                device,
                upload,
                config,
            }
        }

        /// Return the underlying [`VarenaUploadContext`] owning the reusable pinned staging ring.
        pub fn upload_context(&self) -> Arc<VarenaUploadContext> {
            Arc::clone(&self.upload)
        }

        /// Start asynchronous background pre-upload of `regions` (prioritizing
        /// [`varena::PinClass::LoopPrefix`] blocks first, stopping cleanly on `cancel`, active
        /// capture, or VRAM headroom dropping below `vram_margin_bytes`).
        pub fn prefetch_regions(
            &self,
            mut regions: Vec<Arc<varena::Region>>,
            vram_margin_bytes: usize,
            cancel: Arc<AtomicBool>,
        ) -> AsyncPrefetchHandle {
            regions.sort_by_key(|r| std::cmp::Reverse(r.pin_class()));
            let device = Arc::clone(&self.device);
            let done = Arc::new(AtomicBool::new(false));
            let done_bg = Arc::clone(&done);
            let cancel_bg = Arc::clone(&cancel);
            let margin = if vram_margin_bytes == 0 {
                self.config.vram_margin_bytes
            } else {
                vram_margin_bytes
            };

            let join = std::thread::Builder::new()
                .name(format!("strassen-async-loader-{}", device.device_ordinal()))
                .spawn(move || {
                    let mut stats = PrefetchPipelineStats {
                        regions_submitted: regions.len() as u64,
                        ..Default::default()
                    };
                    for region in regions {
                        if cancel_bg.load(Ordering::Acquire)
                            || device.is_any_stream_capturing_or_pending()
                        {
                            break;
                        }
                        if region.holds_contents() {
                            stats.regions_deduplicated += 1;
                            stats.regions_completed += 1;
                            continue;
                        }
                        let before_hits = device.chunk_slab_stats().dedup_hits;
                        match region.preupload_if_free(margin) {
                            Ok(true) => {
                                stats.regions_completed += 1;
                                if device.chunk_slab_stats().dedup_hits > before_hits {
                                    stats.regions_deduplicated += 1;
                                } else {
                                    stats.bytes_uploaded = stats
                                        .bytes_uploaded
                                        .saturating_add(region.len() as u64);
                                }
                            }
                            Ok(false) => {
                                stats.regions_skipped_headroom += 1;
                                break;
                            }
                            Err(_) => break,
                        }
                    }
                    done_bg.store(true, Ordering::Release);
                    stats
                })
                .ok();

            if join.is_none() {
                done.store(true, Ordering::Release);
            }
            AsyncPrefetchHandle { cancel, done, join }
        }
    }

    /// Background secondary-stream async H2D pre-upload for a queued model (`#4301`, upgraded for
    /// Owner decision 2026-12-21):
    /// 1. Binds content-addressed `varena::Region`s using fast metadata SHA-256 keying (zero
    ///    bulk payload disk read during binding for `DirectChunkPlan` regions!).
    /// 2. Partitions the bound sequence via `device.pin_loop_prefix` against
    ///    `free_bytes - vram_margin_bytes` so ONLY `LoopPrefix` / `FullResident` blocks that fit
    ///    in VRAM are uploaded (never thrashing `StreamTail`!).
    /// 3. Streams every region through `VarenaUploadContext`'s pre-allocated ping-pong pinned
    ///    staging ring + [`super::PageableBouncePool`] parallel `pread` onto a dedicated
    ///    low-priority `CU_STREAM_NON_BLOCKING` copy stream without blocking Model A's GPU stream.
    ///
    /// Immediately stops if `cancel` is set, VRAM headroom drops below `vram_margin_bytes`, or
    /// Model A enters CUDA graph capture.
    pub fn preupload_checkpoint_regions_async(
        runtime: &CudaBlockGraphRuntime,
        device: &Arc<varena::GpuMemoryManager>,
        checkpoint: &Checkpoint,
        resolved: &ResolvedModelWeights,
        set_name: &str,
        vram_margin_bytes: usize,
        cancel: &AtomicBool,
    ) -> Result<PreuploadedGpuWeights> {
        let loader = AsyncWeightLoader::new(runtime, Arc::clone(device), true)?;
        let upload = loader.upload_context();

        // Phase 1: fast metadata bind (0 bulk payload disk read for DirectChunkPlan regions).
        let mut bound_regions: Vec<Arc<varena::Region>> =
            Vec::with_capacity(1 + resolved.blocks.len());
        let layouts = std::iter::once(&resolved.pinned).chain(resolved.blocks.iter());
        for layout in layouts {
            if cancel.load(Ordering::Acquire) {
                return Ok(PreuploadedGpuWeights {
                    regions: Vec::new(),
                    uploaded_regions: 0,
                    deduplicated_regions: 0,
                    completed: false,
                });
            }
            if layout.tensors.is_empty() {
                continue;
            }
            let (bound, _disk_read) = BoundBlockRegion::from_checkpoint_varena(
                runtime,
                device,
                Arc::clone(&upload),
                checkpoint,
                &resolved.component,
                layout.clone(),
                set_name,
            )?;
            if let Some(region) = bound.varena_region() {
                bound_regions.push(region);
            }
        }

        // Phase 2: pin the maximum prefix that fits in `free_bytes - vram_margin_bytes` so
        // background pre-upload only fills blocks that will stay resident (`LoopPrefix`).
        let ids: Vec<varena::RegionId> = bound_regions.iter().map(|r| r.id()).collect();
        let prefix_budget = device.free_bytes().saturating_sub(vram_margin_bytes);
        let pin_summary = device.pin_loop_prefix(&ids, prefix_budget);
        let upload_count = if pin_summary.full_resident {
            bound_regions.len()
        } else {
            pin_summary.pinned_count
        };

        let mut regions = Vec::with_capacity(upload_count);
        let mut uploaded_regions = 0usize;
        let mut deduplicated_regions = 0usize;
        let mut completed = pin_summary.full_resident;

        for region in bound_regions.into_iter().take(upload_count) {
            if cancel.load(Ordering::Acquire) || device.is_any_stream_capturing_or_pending() {
                completed = false;
                break;
            }
            let before_hits = device.chunk_slab_stats().dedup_hits;
            match region.preupload_if_free(vram_margin_bytes) {
                Ok(true) => {
                    if device.chunk_slab_stats().dedup_hits > before_hits {
                        deduplicated_regions += 1;
                    } else {
                        uploaded_regions += 1;
                    }
                    regions.push(region);
                }
                Ok(false) => {
                    completed = false;
                    break;
                }
                Err(_) => {
                    completed = false;
                    break;
                }
            }
        }

        Ok(PreuploadedGpuWeights {
            regions,
            uploaded_regions,
            deduplicated_regions,
            completed,
        })
    }

    /// Cached page-locked host backing attached dynamically to a [`DirectChunkSource`] on
    /// refill, streaming, or pre-reclaim D2H capture.
    #[derive(Clone)]
    enum CachedPinnedBacking {
        Shared(Arc<HostSlab<PackedHostRegion>>),
        Owned(Arc<PinnedHostBuf>),
    }

    impl CachedPinnedBacking {
        fn pinned_buf(&self) -> Arc<PinnedHostBuf> {
            match self {
                Self::Shared(slab) => match slab.data() {
                    PackedHostRegion::Pinned(buf) => Arc::clone(buf),
                    _ => unreachable!("CachedPinnedBacking::Shared only stores Pinned slabs"),
                },
                Self::Owned(buf) => Arc::clone(buf),
            }
        }
    }

    impl PinnedBackingPayload for CachedPinnedBacking {
        fn is_sole_owner(&self) -> bool {
            match self {
                Self::Owned(buf) => Arc::strong_count(buf) == 1,
                Self::Shared(slab) => {
                    Arc::strong_count(slab) == 1
                        && matches!(
                            slab.data(),
                            PackedHostRegion::Pinned(buf) if Arc::strong_count(buf) == 1
                        )
                }
            }
        }

        fn drop_and_measure_freed(self, expected_bytes: usize) -> usize {
            match self {
                Self::Owned(buf) => match Arc::try_unwrap(buf) {
                    Ok(owned) => {
                        let len = owned.len();
                        drop(owned);
                        len
                    }
                    Err(shared) => {
                        // In-flight `RetainedAsyncFill` still holds a clone; 0 bytes freed right now.
                        drop(shared);
                        0
                    }
                },
                Self::Shared(slab) => match Arc::try_unwrap(slab) {
                    Ok(owned_slab) => {
                        // Only count bytes freed if the inner `Arc<PinnedHostBuf>` has no other
                        // strong refs (e.g. an in-flight `RetainedAsyncFill`).
                        let sole_pinned_owner = matches!(
                            owned_slab.data(),
                            PackedHostRegion::Pinned(buf) if Arc::strong_count(buf) == 1
                        );
                        drop(owned_slab);
                        if sole_pinned_owner { expected_bytes } else { 0 }
                    }
                    Err(shared_slab) => {
                        // Another `DirectChunkSource` still shares this deduplicated `HostSlab`.
                        drop(shared_slab);
                        0
                    }
                },
            }
        }
    }

    fn wrap_pinned_in_pool(
        sha: Option<ChunkSha256>,
        buf: PinnedHostBuf,
    ) -> CachedPinnedBacking {
        let alloc_len = buf.len();
        if let Some(sha) = sha {
            if let Some(existing) = global_cuda_host_chunk_pool().get(&sha, alloc_len)
                && matches!(existing.data(), PackedHostRegion::Pinned(_))
            {
                return CachedPinnedBacking::Shared(existing);
            }
            let buf_arc = Arc::new(buf);
            let candidate = Arc::clone(&buf_arc);
            if let Ok(acq) = global_cuda_host_chunk_pool().get_or_try_insert(sha, alloc_len, || {
                Ok::<PackedHostRegion, ()>(PackedHostRegion::Pinned(candidate))
            }) && matches!(acq.slab.data(), PackedHostRegion::Pinned(_))
            {
                return CachedPinnedBacking::Shared(acq.slab);
            }
            return CachedPinnedBacking::Owned(buf_arc);
        }
        CachedPinnedBacking::Owned(Arc::new(buf))
    }

    static GLOBAL_SHARED_PINNED_HOST_WEIGHT_CACHE: OnceLock<
        Arc<SharedPinnedHostWeightCache<CachedPinnedBacking>>,
    > = OnceLock::new();

    fn global_shared_pinned_host_weight_cache(
    ) -> &'static Arc<SharedPinnedHostWeightCache<CachedPinnedBacking>> {
        GLOBAL_SHARED_PINNED_HOST_WEIGHT_CACHE
            .get_or_init(|| Arc::new(SharedPinnedHostWeightCache::with_global_registry()))
    }

    /// Snapshot of the process-wide portable (`CU_MEMHOSTALLOC_PORTABLE`) pinned host-RAM weight
    /// pool shared across every GPU (`Engine`) in this `cozy-runtime` process (`xs-262`).
    pub fn shared_pinned_host_weight_cache_stats() -> SharedPinnedHostCacheStats {
        global_shared_pinned_host_weight_cache().stats()
    }

    /// Evict every cached portable pinned host-RAM slab held by the process-wide shared pool,
    /// returning exact bytes released back to the OS and [`super::GlobalPinnedHostBudget`].
    pub fn clear_shared_pinned_host_weight_cache() -> usize {
        global_shared_pinned_host_weight_cache().clear()
    }

    pub(super) fn prune_shared_pinned_host_weight_cache_if_init() {
        if let Some(cache) = GLOBAL_SHARED_PINNED_HOST_WEIGHT_CACHE.get() {
            let _ = cache.prune_empty_unreferenced();
        }
    }

    /// Shared handle between [`BoundBlockRegion`] and [`DirectChunkSource`] allowing both
    /// Trigger 1 (refill/streaming promotion) and Trigger 2 (`reclaim_own_vmm_weights` batched
    /// D2H capture) to attach, reuse across GPUs via the process-wide
    /// [`SharedPinnedHostWeightCache`], and LRU-evict pinned host-RAM backing safely.
    struct DirectPinnedCaptureHandle {
        owner_tag: String,
        content_sha: Option<ChunkSha256>,
        alloc_len: usize,
        suppress_fill: AtomicBool,
        pinned_cache: Arc<SharedPinnedSlot<CachedPinnedBacking>>,
    }

    impl DirectPinnedCaptureHandle {
        fn new(
            region_key: SharedPinnedRegionKey,
            owner_tag: String,
            content_sha: Option<ChunkSha256>,
            alloc_len: usize,
        ) -> Arc<Self> {
            let pinned_cache = global_shared_pinned_host_weight_cache().get_or_create_slot(
                region_key,
                content_sha,
                owner_tag.clone(),
            );
            Arc::new(Self {
                owner_tag,
                content_sha,
                alloc_len,
                suppress_fill: AtomicBool::new(false),
                pinned_cache,
            })
        }

        fn has_pinned(&self) -> bool {
            self.pinned_cache.is_present()
        }

        fn try_attach_existing_pool_pinned(&self) -> Option<CachedPinnedBacking> {
            if let Some(cached) = self.pinned_cache.get_and_touch() {
                return Some(cached);
            }
            let sha = self.content_sha?;
            let existing = global_cuda_host_chunk_pool().get(&sha, self.alloc_len)?;
            if matches!(existing.data(), PackedHostRegion::Pinned(_)) {
                let cached = CachedPinnedBacking::Shared(existing);
                self.pinned_cache.set(cached.clone());
                return Some(cached);
            }
            None
        }

        fn attach_pinned_buf(&self, buf: PinnedHostBuf) -> CachedPinnedBacking {
            let cached = wrap_pinned_in_pool(self.content_sha, buf);
            self.pinned_cache.set(cached.clone());
            cached
        }
    }

    struct SuppressFillGuard<'a> {
        flag: &'a AtomicBool,
    }

    impl Drop for SuppressFillGuard<'_> {
        fn drop(&mut self) {
            self.flag.store(false, Ordering::Release);
        }
    }

    /// Zero-duplicate-copy direct chunk-file streaming backing for transform-free blocks.
    ///
    /// Retains the `Checkpoint` (holding its TensorFS retention lease so GC never reclaims the
    /// chunks) and streams directly from the OS page cache / on-disk chunk files through
    /// `VarenaUploadContext`'s bounded pinned staging buffer on cold `FullResident` load, while
    /// dynamically promoting to an evictable budgeted `PinnedHostBuf` on refill, active streaming,
    /// or pre-reclaim D2H capture for ~45–55 GB/s `Fill::into_async` refills. Evicting the pinned
    /// slot under host-RAM pressure degrades cleanly back to `DirectChunkSource` with zero failure.
    struct DirectChunkSource {
        checkpoint: Checkpoint,
        component: String,
        region_name: String,
        plan: DirectChunkPlan,
        /// Cached open TensorFS chunk file handles reused across windows and refills (zero
        /// per-block `openat`/`close` syscall churn).
        open_files: Mutex<BTreeMap<usize, Arc<std::fs::File>>>,
        fill_count: AtomicU64,
        capture: Arc<DirectPinnedCaptureHandle>,
    }

    /// Backing storage for [`CheckpointRegionSource`]: direct zero-copy chunk streaming when
    /// no structural transform is needed, or a pre-packed host buffer fallback for transformed,
    /// transposed, concatenated, decoded, or LoRA-baked regions.
    enum RegionHostBacking {
        Packed(DedupHostRegion),
        Direct(DirectChunkSource),
    }

    /// Active residency guard for one weight region during kernel execution or graph capture.
    pub struct ActiveRegionPin {
        pin: Option<varena::Pin>,
        stream: StreamHandle,
    }

    impl Drop for ActiveRegionPin {
        fn drop(&mut self) {
            if let Some(pin) = self.pin.take() {
                release_pin_fenced(pin, self.stream);
            }
        }
    }

    /// Stable virtual-address reservation descriptor for one packed weight region (pinned or block).
    pub struct BoundBlockRegion {
        pub layout: BlockRegionLayout,
        pub stable_va: CuDevicePtr,
        tensor_offsets: BTreeMap<String, u64>,
        tensor_part_offsets: BTreeMap<(String, String), u64>,
        tensor_lanes: BTreeMap<String, QuantLane>,
        backing: RegionBacking,
        direct_pinned_capture: Option<Arc<DirectPinnedCaptureHandle>>,
    }

    impl BoundBlockRegion {
        /// Build a `varena`-backed region that pre-packs real checkpoint tensors ONCE from disk
        /// into pinned (or pageable-staged) host RAM for full-speed overlapped async PCIe refills.
        ///
        /// Returns `(region, disk_bytes_read)`.
        #[allow(clippy::too_many_arguments)]
        pub fn from_checkpoint_varena(
            runtime: &CudaBlockGraphRuntime,
            device: &Arc<varena::GpuMemoryManager>,
            upload: Arc<VarenaUploadContext>,
            checkpoint: &Checkpoint,
            component: &str,
            layout: BlockRegionLayout,
            set_name: &str,
        ) -> Result<(Self, u64)> {
            let (tensor_offsets, tensor_part_offsets, tensor_lanes) =
                build_tensor_maps(&layout);
            let aligned_len = usize::try_from(layout.aligned_bytes).map_err(|_| {
                Error::Weights(format!(
                    "region {:?} size {} exceeds usize",
                    layout.name, layout.aligned_bytes
                ))
            })?;
            let alloc_len = aligned_len.max(256);

            let content_sha = compute_region_content_sha256(checkpoint, component, &layout, alloc_len);
            let region_key = SharedPinnedRegionKey::new(
                &checkpoint.id().sha256,
                component,
                &layout.name,
                alloc_len,
            );
            let owner_tag = direct_pinned_owner_tag(&checkpoint.id().sha256, component, set_name);

            // Fast path: when this region requires zero structural transform (or only small inline
            // converted tensors such as 1D norms/biases/scales <= MAX_DIRECT_PATCH_BYTES_PER_REGION),
            // stream bulk raw weights directly from TensorFS's on-disk chunk files via
            // `VarenaUploadContext`'s bounded pinned staging buffer on cold FullResident load —
            // pinning 0 new bytes while immediately reusing any portable pinned host slab already
            // cached in `SharedPinnedHostWeightCache` by another GPU or prior load!
            let (host_backing, disk_bytes_read, direct_pinned_capture) =
                if let Some((plan, patch_bytes_read)) =
                    DirectChunkPlan::try_from_checkpoint_layout(
                        checkpoint, component, &layout, alloc_len,
                    )?
                {
                    plan.validate_chunks_present(checkpoint, component, &layout.name)?;
                    let capture = DirectPinnedCaptureHandle::new(
                        region_key,
                        owner_tag,
                        content_sha,
                        alloc_len,
                    );
                    (
                        RegionHostBacking::Direct(DirectChunkSource {
                            checkpoint: checkpoint.clone(),
                            component: component.to_owned(),
                            region_name: layout.name.clone(),
                            plan,
                            open_files: Mutex::new(BTreeMap::new()),
                            fill_count: AtomicU64::new(0),
                            capture: Arc::clone(&capture),
                        }),
                        patch_bytes_read,
                        Some(capture),
                    )
                } else {
                    // Fallback: pre-read & transform the region ONCE into contiguous host memory,
                    // deduplicated across GPUs and checkpoints via `SharedPinnedHostWeightCache`
                    // + immutable region SHA-256.
                    let (host_region, bytes_read) = pack_checkpoint_region_host(
                        runtime,
                        checkpoint,
                        component,
                        &layout,
                        alloc_len,
                        content_sha,
                        &region_key,
                        &owner_tag,
                        true,
                    )?;
                    (RegionHostBacking::Packed(host_region), bytes_read, None)
                };

            let source = Arc::new(CheckpointRegionSource {
                upload,
                host: host_backing,
                stop_ahead: AtomicBool::new(false),
            });
            let region = device
                .weight_region(alloc_len, source, Some(set_name), content_sha)
                .map_err(map_varena_err)?;
            let stable_va = region.ptr();
            Ok((
                Self {
                    layout,
                    stable_va,
                    tensor_offsets,
                    tensor_part_offsets,
                    tensor_lanes,
                    backing: RegionBacking::Varena(region),
                    direct_pinned_capture,
                },
                disk_bytes_read,
            ))
        }

        /// Build a `varena`-backed region backed by pre-generated pinned deterministic synthetic
        /// weights (matching `from_synthetic_standalone` bit-for-bit, with zero CPU work on refills).
        pub fn from_synthetic_varena(
            runtime: &CudaBlockGraphRuntime,
            device: &Arc<varena::GpuMemoryManager>,
            upload: Arc<VarenaUploadContext>,
            layout: BlockRegionLayout,
            seed: u64,
            set_name: &str,
        ) -> Result<Self> {
            let (tensor_offsets, tensor_part_offsets, tensor_lanes) =
                build_tensor_maps(&layout);
            let aligned_len = usize::try_from(layout.aligned_bytes).map_err(|_| {
                Error::Weights(format!(
                    "region {:?} size {} exceeds usize",
                    layout.name, layout.aligned_bytes
                ))
            })?;
            let alloc_len = aligned_len.max(256);
            let (tile, overrides) = build_synthetic_pinned_plan(runtime, &layout, alloc_len, seed)?;

            let source = Arc::new(SyntheticRegionSource {
                upload,
                tile,
                overrides,
            });
            let region = device
                .weight_region(alloc_len, source, Some(set_name), None)
                .map_err(map_varena_err)?;
            let stable_va = region.ptr();
            Ok(Self {
                layout,
                stable_va,
                tensor_offsets,
                tensor_part_offsets,
                tensor_lanes,
                backing: RegionBacking::Varena(region),
                direct_pinned_capture: None,
            })
        }

        /// Build a `varena`-backed GPU weight region from in-memory host weight tensors (e.g.
        /// load-time weight-norm folded FP32 `Conv1d`/`ConvTranspose1d` tensors for `H3AudioVae`).
        #[allow(clippy::too_many_arguments)]
        pub fn from_host_bytes_varena(
            runtime: &CudaBlockGraphRuntime,
            device: &Arc<varena::GpuMemoryManager>,
            upload: Arc<VarenaUploadContext>,
            layout: BlockRegionLayout,
            host_tensors: &BTreeMap<String, Arc<Vec<u8>>>,
            fallback_seed: Option<u64>,
            set_name: &str,
        ) -> Result<Self> {
            let (tensor_offsets, tensor_part_offsets, tensor_lanes) =
                build_tensor_maps(&layout);
            let aligned_len = usize::try_from(layout.aligned_bytes).map_err(|_| {
                Error::Weights(format!(
                    "region {:?} size {} exceeds usize",
                    layout.name, layout.aligned_bytes
                ))
            })?;
            let alloc_len = aligned_len.max(256);
            let host_region = pack_host_map_region_host(
                runtime,
                &layout,
                alloc_len,
                host_tensors,
                fallback_seed,
                true,
            )?;
            let source = Arc::new(CheckpointRegionSource {
                upload,
                host: RegionHostBacking::Packed(DedupHostRegion::Owned(host_region)),
                stop_ahead: AtomicBool::new(false),
            });
            let region = device
                .weight_region(alloc_len, source, Some(set_name), None)
                .map_err(map_varena_err)?;
            let stable_va = region.ptr();
            Ok(Self {
                layout,
                stable_va,
                tensor_offsets,
                tensor_part_offsets,
                tensor_lanes,
                backing: RegionBacking::Varena(region),
                direct_pinned_capture: None,
            })
        }

        /// Return the stable GPU virtual address for tensor `key`'s primary payload (`""` or `"weight"`).
        pub fn tensor_va(&self, key: &str) -> Result<CuDevicePtr> {
            let off = self.tensor_offsets.get(key).copied().ok_or_else(|| {
                Error::Weights(format!(
                    "tensor {key:?} not bound in region {:?}",
                    self.layout.name
                ))
            })?;
            Ok(self.stable_va + off)
        }

        /// Return the stable GPU virtual address for a named encoded part (`role`, e.g. `"scale"`).
        pub fn tensor_part_va(&self, key: &str, role: &str) -> Result<CuDevicePtr> {
            let off = self
                .tensor_part_offsets
                .get(&(key.to_owned(), role.to_owned()))
                .copied()
                .ok_or_else(|| {
                    Error::Weights(format!(
                        "tensor {key:?} part {role:?} not bound in region {:?}",
                        self.layout.name
                    ))
                })?;
            Ok(self.stable_va + off)
        }

        /// Return the quantization lane of tensor `key` inside this region.
        pub fn tensor_lane(&self, key: &str) -> Option<QuantLane> {
            self.tensor_lanes.get(key).copied()
        }

        /// Return the physical byte length of tensor `key`'s primary payload (`""` or `"weight"`).
        pub fn tensor_primary_bytes(&self, key: &str) -> Option<u64> {
            let t = self.layout.tensors.iter().find(|t| t.key == key)?;
            t.parts
                .iter()
                .find(|p| p.role.is_empty() || p.role == "weight")
                .or_else(|| t.parts.first())
                .map(|p| p.length)
        }

        /// Ensure this region's physical pages are resident and pinned for `stream`.
        pub fn acquire_pin(&self, stream: StreamHandle) -> Result<ActiveRegionPin> {
            let RegionBacking::Varena(region) = &self.backing;
            let pin = use_region_on(region, stream)?;
            Ok(ActiveRegionPin {
                pin: Some(pin),
                stream,
            })
        }

        /// Opportunistically prefetch this region asynchronously for `stream` outside CUDA graph
        /// capture (`varena::Region::use_ahead`), returning `Ok(Some(ActiveRegionPin))` when
        /// admitted and ordered on `stream`, or `Ok(None)` when already resident or declined
        /// (`cr-373`).
        pub fn try_prefetch_pin(&self, stream: StreamHandle) -> Result<Option<ActiveRegionPin>> {
            let RegionBacking::Varena(region) = &self.backing;
            let Some(pin) = prefetch_region_on(region, stream)? else {
                return Ok(None);
            };
            Ok(Some(ActiveRegionPin {
                pin: Some(pin),
                stream,
            }))
        }

        /// Lock-free check whether this region already holds or has prefetched GPU contents.
        pub fn holds_contents(&self) -> bool {
            let RegionBacking::Varena(region) = &self.backing;
            region.holds_contents()
        }

        /// Lock-free check whether this region is currently pinned and holds ready GPU contents
        /// (`pins > 0 && contents == Contents::Ready`).
        pub fn is_pinned_ready(&self) -> bool {
            let RegionBacking::Varena(region) = &self.backing;
            region.state() == varena::RegionState::Pinned
        }

        /// Mark this region as high priority (kept resident ahead of streamed blocks).
        pub fn set_high(&self, high: bool) -> Result<()> {
            let RegionBacking::Varena(region) = &self.backing;
            region.set_high(high);
            Ok(())
        }

        /// Clone the underlying `Arc<varena::Region>` when backed by `varena` VMM.
        pub fn varena_region(&self) -> Option<Arc<varena::Region>> {
            let RegionBacking::Varena(region) = &self.backing;
            Some(Arc::clone(region))
        }

        /// Whether this region is backed by `varena` VMM.
        pub fn is_varena(&self) -> bool {
            true
        }

        /// Return `Some(alloc_len)` if this region is currently resident in VRAM (`holds_contents()`)
        /// AND backed by a `DirectChunkSource` that does not yet hold a cached pinned host slab
        /// (eligible for Trigger 2 batched D2H capture in `Engine::reclaim_own_vmm_weights`).
        pub fn needs_pinned_host_capture(&self) -> Option<usize> {
            let handle = self.direct_pinned_capture.as_ref()?;
            if handle.has_pinned() {
                return None;
            }
            if !self.holds_contents() {
                return None;
            }
            Some(handle.alloc_len)
        }

        /// Owner tag (`"{checkpoint_sha256}:{component}:{set_name}"`) used to protect this
        /// model's own pinned slabs during cross-model LRU trim while allowing sibling models
        /// with the same `varena` `set_name` (`"denoise"`) to evict each other's stale slabs.
        pub fn pinned_owner_tag(&self) -> Option<&str> {
            self.direct_pinned_capture
                .as_ref()
                .map(|h| h.owner_tag.as_str())
        }

        /// Zero-copy attach an already-pinned slab with the same `content_sha` from the global
        /// CUDA host chunk pool, returning `true` on dedup hit (avoiding D2H + allocation).
        pub fn try_attach_existing_pool_pinned(&self) -> bool {
            self.direct_pinned_capture
                .as_ref()
                .and_then(|h| h.try_attach_existing_pool_pinned())
                .is_some()
        }

        /// Pin this region for D2H capture on `copy_stream` ONLY if it is currently resident in
        /// VRAM (`is_resident() == Ok(true)`), suppressing any raced disk-read fill.
        pub fn begin_d2h_capture_pin(&self, copy_stream: StreamHandle) -> Option<ActiveRegionPin> {
            let handle = self.direct_pinned_capture.as_ref()?;
            let region = self.varena_region()?;
            if !region.holds_contents() {
                return None;
            }
            handle.suppress_fill.store(true, Ordering::Release);
            let _guard = SuppressFillGuard {
                flag: &handle.suppress_fill,
            };
            self.acquire_pin(copy_stream).ok()
        }

        /// Attach a freshly D2H-captured [`PinnedHostBuf`] to this region's `DirectChunkSource`
        /// (deduplicated through `global_cuda_host_chunk_pool` when `content_sha` is available).
        pub fn attach_captured_pinned_buf(&self, buf: PinnedHostBuf) {
            if let Some(ref handle) = self.direct_pinned_capture {
                let _ = handle.attach_pinned_buf(buf);
            }
        }
    }

    type TensorMaps = (
        BTreeMap<String, u64>,
        BTreeMap<(String, String), u64>,
        BTreeMap<String, QuantLane>,
    );

    fn build_tensor_maps(layout: &BlockRegionLayout) -> TensorMaps {
        let mut primary = BTreeMap::new();
        let mut parts = BTreeMap::new();
        let mut lanes = BTreeMap::new();
        for t in &layout.tensors {
            lanes.insert(t.key.clone(), t.lane);
            for p in &t.parts {
                parts.insert((t.key.clone(), p.role.clone()), p.region_offset);
            }
            if let Some(p) = t
                .parts
                .iter()
                .find(|p| p.role.is_empty() || p.role == "weight")
            {
                primary.insert(t.key.clone(), p.region_offset);
            } else if let Some(p) = t.parts.first() {
                primary.insert(t.key.clone(), p.region_offset);
            }
        }
        (primary, parts, lanes)
    }

    fn primary_part_offset(tensor: &BoundTensor) -> Result<usize> {
        super::primary_part_offset(tensor)
    }

    /// Either a content-addressed deduplicated host-RAM slab or a unique per-region host buffer.
    enum DedupHostRegion {
        Shared(Arc<HostSlab<PackedHostRegion>>),
        Owned(PackedHostRegion),
    }

    impl DedupHostRegion {
        fn as_packed(&self) -> &PackedHostRegion {
            match self {
                Self::Shared(slab) => slab.data(),
                Self::Owned(region) => region,
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn pack_checkpoint_region_host(
        runtime: &CudaBlockGraphRuntime,
        checkpoint: &Checkpoint,
        component: &str,
        layout: &BlockRegionLayout,
        alloc_len: usize,
        content_sha: Option<ChunkSha256>,
        region_key: &SharedPinnedRegionKey,
        owner_tag: &str,
        allow_pinned: bool,
    ) -> Result<(DedupHostRegion, u64)> {
        // Per-machine shared portable pinned host-RAM cache fast path (`xs-262`): reuse an
        // already-pinned copy across GPU 0 <-> GPU 1 switches or post-eviction reloads with
        // 0 disk I/O and 0 extra host RAM.
        if allow_pinned
            && let Some(cached) =
                global_shared_pinned_host_weight_cache().get(region_key, content_sha)
        {
            let dedup = match cached {
                CachedPinnedBacking::Shared(slab) => DedupHostRegion::Shared(slab),
                CachedPinnedBacking::Owned(buf) => {
                    DedupHostRegion::Owned(PackedHostRegion::Pinned(buf))
                }
            };
            return Ok((dedup, 0));
        }

        if let Some(sha) = content_sha {
            let mut disk_bytes_read = 0u64;
            let acq = global_cuda_host_chunk_pool().get_or_try_insert(sha, alloc_len, || {
                // Fast path: if background CPU pre-pack already materialized these exact bytes
                // in the CPU host pool, reuse them directly (0 disk read!) — copying into pinned
                // RAM only when the process-wide pinned host budget allows for maximum PCIe DMA.
                if let Some(prepacked) = global_host_bytes_pool().get(&sha, alloc_len) {
                    if allow_pinned {
                        let mut pinned_opt = runtime
                            .try_alloc_pinned_host_uninit_budgeted(alloc_len)
                            .ok()
                            .flatten();
                        if pinned_opt.is_none()
                            && super::evict_pinned_host_slabs_to_fit_excluding(
                                alloc_len,
                                Some(owner_tag),
                            ) > 0
                        {
                            pinned_opt = runtime
                                .try_alloc_pinned_host_uninit_budgeted(alloc_len)
                                .ok()
                                .flatten();
                        }
                        if let Some(uninit_pinned) = pinned_opt {
                            let pinned =
                                uninit_pinned.copy_from_slice_and_init(prepacked.data())?;
                            return Ok::<PackedHostRegion, Error>(PackedHostRegion::Pinned(
                                Arc::new(pinned),
                            ));
                        }
                    }
                    return Ok::<PackedHostRegion, Error>(PackedHostRegion::SharedBytes(prepacked));
                }
                let (packed, read_bytes) = pack_checkpoint_region_host_uncached(
                    runtime,
                    checkpoint,
                    component,
                    layout,
                    alloc_len,
                    owner_tag,
                    allow_pinned,
                )?;
                disk_bytes_read = read_bytes;
                Ok(packed)
            })?;
            if allow_pinned && matches!(acq.slab.data(), PackedHostRegion::Pinned(_)) {
                global_shared_pinned_host_weight_cache().insert(
                    region_key.clone(),
                    content_sha,
                    owner_tag.to_owned(),
                    CachedPinnedBacking::Shared(Arc::clone(&acq.slab)),
                );
            }
            return Ok((DedupHostRegion::Shared(acq.slab), disk_bytes_read));
        }

        let (packed, disk_bytes_read) = pack_checkpoint_region_host_uncached(
            runtime,
            checkpoint,
            component,
            layout,
            alloc_len,
            owner_tag,
            allow_pinned,
        )?;
        if allow_pinned && let PackedHostRegion::Pinned(ref buf) = packed {
            global_shared_pinned_host_weight_cache().insert(
                region_key.clone(),
                None,
                owner_tag.to_owned(),
                CachedPinnedBacking::Owned(Arc::clone(buf)),
            );
        }
        Ok((DedupHostRegion::Owned(packed), disk_bytes_read))
    }

    fn pack_checkpoint_region_host_uncached(
        runtime: &CudaBlockGraphRuntime,
        checkpoint: &Checkpoint,
        component: &str,
        layout: &BlockRegionLayout,
        alloc_len: usize,
        owner_tag: &str,
        allow_pinned: bool,
    ) -> Result<(PackedHostRegion, u64)> {
        let mut pinned_opt = if allow_pinned {
            let mut p = runtime
                .try_alloc_pinned_host_uninit_budgeted(alloc_len)
                .ok()
                .flatten();
            if p.is_none()
                && super::evict_pinned_host_slabs_to_fit_excluding(alloc_len, Some(owner_tag)) > 0
            {
                p = runtime
                    .try_alloc_pinned_host_uninit_budgeted(alloc_len)
                    .ok()
                    .flatten();
            }
            p
        } else {
            None
        };
        if let Some(uninit_pinned) = pinned_opt.take() {
            let (pinned, disk_bytes_read) = uninit_pinned.try_init_proven(|dst| {
                super::pack_checkpoint_region_bytes_uninit(checkpoint, component, layout, dst)
            })?;
            return Ok((PackedHostRegion::Pinned(Arc::new(pinned)), disk_bytes_read));
        }

        let mut vec = vec![0u8; alloc_len];
        let disk_bytes_read =
            super::pack_checkpoint_region_bytes(checkpoint, component, layout, &mut vec)?;
        Ok((PackedHostRegion::Pageable(Arc::new(vec)), disk_bytes_read))
    }

    fn pack_host_map_region_host(
        runtime: &CudaBlockGraphRuntime,
        layout: &BlockRegionLayout,
        alloc_len: usize,
        host_tensors: &BTreeMap<String, Arc<Vec<u8>>>,
        fallback_seed: Option<u64>,
        allow_pinned: bool,
    ) -> Result<PackedHostRegion> {
        let pinned_opt = if allow_pinned {
            runtime
                .try_alloc_pinned_host_uninit_budgeted(alloc_len)
                .ok()
                .flatten()
        } else {
            None
        };
        if let Some(uninit_pinned) = pinned_opt {
            let (pinned, ()) = uninit_pinned.try_init_proven(|dst| {
                fill_host_map_region_bytes_uninit(layout, dst, host_tensors, fallback_seed)
            })?;
            return Ok(PackedHostRegion::Pinned(Arc::new(pinned)));
        }

        let mut vec = vec![0u8; alloc_len];
        fill_host_map_region_bytes(layout, &mut vec, host_tensors, fallback_seed)?;
        Ok(PackedHostRegion::Pageable(Arc::new(vec)))
    }

    fn fill_host_map_region_bytes_uninit(
        layout: &BlockRegionLayout,
        dst: crate::cuda_ffi::UninitByteSlice<'_>,
        host_tensors: &BTreeMap<String, Arc<Vec<u8>>>,
        fallback_seed: Option<u64>,
    ) -> Result<((), crate::cuda_ffi::InitProof)> {
        use crate::cuda_ffi::InitProof;

        let total_len = dst.len();
        let mut ordered: Vec<(usize, usize, usize)> = Vec::with_capacity(layout.tensors.len());
        for (idx, tensor) in layout.tensors.iter().enumerate() {
            let off = primary_part_offset(tensor)?;
            let expected_len = usize::try_from(tensor.logical_bytes).map_err(|_| {
                Error::Weights(format!(
                    "tensor {:?} logical_bytes {} exceeds usize",
                    tensor.key, tensor.logical_bytes
                ))
            })?;
            let end = off.checked_add(expected_len).ok_or_else(|| {
                Error::Weights(format!("tensor {:?} host-map offset overflow", tensor.key))
            })?;
            if end > total_len {
                return Err(Error::Weights(format!(
                    "tensor {:?} range [{off}..{end}) exceeds region {total_len} B",
                    tensor.key
                )));
            }
            ordered.push((off, end, idx));
        }
        ordered.sort_unstable_by_key(|&(off, end, _)| (off, end));

        let mut proof = InitProof::empty();
        let mut rest = dst;
        let mut cursor = 0usize;
        for (off, end, idx) in ordered {
            if off < cursor {
                return Err(Error::Weights(format!(
                    "region {:?} has overlapping host-map ranges: previous end {cursor} > next offset {off}",
                    layout.name
                )));
            }
            if off > cursor {
                let (gap, tail) = rest.split_at(off - cursor);
                proof = proof.combine(gap.zero());
                rest = tail;
            }
            let expected_len = end - off;
            let (slot, tail) = rest.split_at(expected_len);
            rest = tail;
            cursor = end;

            let tensor = &layout.tensors[idx];
            if let Some(bytes) = host_tensors.get(&tensor.key) {
                if bytes.len() != expected_len {
                    return Err(Error::Weights(format!(
                        "host weight {:?} byte length {} != expected {} B (dtype={}, shape={:?})",
                        tensor.key,
                        bytes.len(),
                        expected_len,
                        tensor.logical_dtype,
                        tensor.logical_shape
                    )));
                }
                proof = proof.combine(slot.copy_from(bytes));
            } else if let Some(seed) = fallback_seed {
                let is_one_byte_dtype = tensor.logical_dtype.eq_ignore_ascii_case("i8")
                    || tensor.logical_dtype.eq_ignore_ascii_case("u8")
                    || tensor.logical_dtype.eq_ignore_ascii_case("fp8_e4m3")
                    || tensor.logical_dtype.eq_ignore_ascii_case("fp8_e5m2");
                if tensor.logical_shape.len() == 1 && !is_one_byte_dtype {
                    let elems = tensor.logical_shape[0] as usize;
                    let fill = if tensor.logical_dtype.eq_ignore_ascii_case("f32") {
                        f32_constant_bytes(1.0, elems)
                    } else {
                        bf16_constant_bytes(1.0, elems)
                    };
                    if fill.len() == expected_len {
                        proof = proof.combine(slot.copy_from(&fill));
                        continue;
                    }
                }
                if is_one_byte_dtype || !expected_len.is_multiple_of(2) {
                    let tile = build_synthetic_i8_tile(seed, expected_len);
                    proof = proof.combine(slot.copy_from(&tile[..expected_len]));
                } else {
                    let tile = build_synthetic_bf16_tile(seed, expected_len);
                    proof = proof.combine(slot.copy_from(&tile[..expected_len]));
                }
            } else {
                return Err(Error::Weights(format!(
                    "host weight map is missing required tensor {:?}",
                    tensor.key
                )));
            }
        }
        if !rest.is_empty() {
            proof = proof.combine(rest.zero());
        }
        Ok(((), proof))
    }

    pub(super) fn fill_host_map_region_bytes(
        layout: &BlockRegionLayout,
        dst: &mut [u8],
        host_tensors: &BTreeMap<String, Arc<Vec<u8>>>,
        fallback_seed: Option<u64>,
    ) -> Result<()> {
        for tensor in &layout.tensors {
            let off = primary_part_offset(tensor)?;
            let expected_len = usize::try_from(tensor.logical_bytes).map_err(|_| {
                Error::Weights(format!(
                    "tensor {:?} logical_bytes {} exceeds usize",
                    tensor.key, tensor.logical_bytes
                ))
            })?;
            let end = off.checked_add(expected_len).ok_or_else(|| {
                Error::Weights(format!("tensor {:?} host-map offset overflow", tensor.key))
            })?;
            if end > dst.len() {
                return Err(Error::Weights(format!(
                    "tensor {:?} range [{off}..{end}) exceeds region {} B",
                    tensor.key,
                    dst.len()
                )));
            }
            if let Some(bytes) = host_tensors.get(&tensor.key) {
                if bytes.len() != expected_len {
                    return Err(Error::Weights(format!(
                        "host weight {:?} byte length {} != expected {} B (dtype={}, shape={:?})",
                        tensor.key,
                        bytes.len(),
                        expected_len,
                        tensor.logical_dtype,
                        tensor.logical_shape
                    )));
                }
                dst[off..end].copy_from_slice(bytes);
            } else if let Some(seed) = fallback_seed {
                let is_one_byte_dtype = tensor.logical_dtype.eq_ignore_ascii_case("i8")
                    || tensor.logical_dtype.eq_ignore_ascii_case("u8")
                    || tensor.logical_dtype.eq_ignore_ascii_case("fp8_e4m3")
                    || tensor.logical_dtype.eq_ignore_ascii_case("fp8_e5m2");
                if tensor.logical_shape.len() == 1 && !is_one_byte_dtype {
                    let elems = tensor.logical_shape[0] as usize;
                    let fill = if tensor.logical_dtype.eq_ignore_ascii_case("f32") {
                        f32_constant_bytes(1.0, elems)
                    } else {
                        bf16_constant_bytes(1.0, elems)
                    };
                    if fill.len() == expected_len {
                        dst[off..end].copy_from_slice(&fill);
                        continue;
                    }
                }
                if is_one_byte_dtype || !expected_len.is_multiple_of(2) {
                    let tile = build_synthetic_i8_tile(seed, expected_len);
                    dst[off..end].copy_from_slice(&tile[..expected_len]);
                } else {
                    let tile = build_synthetic_bf16_tile(seed, expected_len);
                    dst[off..end].copy_from_slice(&tile[..expected_len]);
                }
            } else {
                return Err(Error::Weights(format!(
                    "host weight map is missing required tensor {:?}",
                    tensor.key
                )));
            }
        }
        Ok(())
    }

    type SyntheticPinnedPlan = (Arc<PinnedHostBuf>, Vec<(usize, Arc<PinnedHostBuf>)>);

    fn build_synthetic_pinned_plan(
        runtime: &CudaBlockGraphRuntime,
        layout: &BlockRegionLayout,
        alloc_len: usize,
        seed: u64,
    ) -> Result<SyntheticPinnedPlan> {
        let tile_size = alloc_len.min(4 * 1024 * 1024);
        let tile_bytes = if layout.dominant_lane == QuantLane::Int8ConvRot {
            build_synthetic_i8_tile(seed, tile_size)
        } else {
            build_synthetic_bf16_tile(seed, tile_size)
        };
        let mut pinned_tile = runtime.alloc_pinned_host(tile_bytes.len())?;
        pinned_tile.as_mut_slice().copy_from_slice(&tile_bytes);
        let tile = Arc::new(pinned_tile);

        let mut overrides: Vec<(usize, Arc<PinnedHostBuf>)> = Vec::new();
        for tensor in &layout.tensors {
            if tensor.logical_shape.len() == 1 {
                let elems = tensor.logical_shape[0] as usize;
                let ones_opt = if tensor.logical_dtype.eq_ignore_ascii_case("bf16") {
                    Some(bf16_constant_bytes(1.0, elems))
                } else if tensor.logical_dtype.eq_ignore_ascii_case("f32") {
                    Some(f32_constant_bytes(1.0, elems))
                } else {
                    None
                };
                if let Some(ones) = ones_opt {
                    let off = primary_part_offset(tensor)?;
                    let mut p = runtime.alloc_pinned_host(ones.len())?;
                    p.as_mut_slice().copy_from_slice(&ones);
                    overrides.push((off, Arc::new(p)));
                }
            } else if matches!(tensor.lane, QuantLane::Int8ConvRot | QuantLane::W4A8ConvRot)
                && let Some(scale_part) = tensor.parts.iter().find(|p| p.role == "scale")
            {
                let elems = scale_part.shape.first().copied().unwrap_or(0) as usize;
                let scales = f32_constant_bytes(0.00025, elems);
                let off = usize::try_from(scale_part.region_offset).map_err(|_| {
                    Error::Weights(format!("scale offset overflow for {:?}", tensor.key))
                })?;
                let mut p = runtime.alloc_pinned_host(scales.len())?;
                p.as_mut_slice().copy_from_slice(&scales);
                overrides.push((off, Arc::new(p)));
            } else if tensor.lane == QuantLane::Nvfp4
                && let Some(scale2_part) = tensor.parts.iter().find(|p| p.role == "scale_2")
            {
                let scales = f32_constant_bytes(0.00025, 1);
                let off = usize::try_from(scale2_part.region_offset).map_err(|_| {
                    Error::Weights(format!("scale_2 offset overflow for {:?}", tensor.key))
                })?;
                let mut p = runtime.alloc_pinned_host(scales.len())?;
                p.as_mut_slice().copy_from_slice(&scales);
                overrides.push((off, Arc::new(p)));
            }
        }
        Ok((tile, overrides))
    }

    fn bf16_constant_bytes(value: f32, elems: usize) -> Vec<u8> {
        let bits = f32_to_bf16_bits(value).to_le_bytes();
        let mut out = Vec::with_capacity(elems * 2);
        for _ in 0..elems {
            out.extend_from_slice(&bits);
        }
        out
    }

    fn f32_constant_bytes(value: f32, elems: usize) -> Vec<u8> {
        let bits = value.to_le_bytes();
        let mut out = Vec::with_capacity(elems * 4);
        for _ in 0..elems {
            out.extend_from_slice(&bits);
        }
        out
    }

    fn build_synthetic_bf16_tile(seed: u64, byte_len: usize) -> Vec<u8> {
        let elems = byte_len / 2;
        let mut out = Vec::with_capacity(elems * 2);
        let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        for _ in 0..elems {
            // Deterministic xorshift64* small zero-mean BF16 values in [-0.008, +0.008]
            // so 56-layer synthetic matmuls remain finite and non-trivial.
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let sample = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
            let unit = ((sample >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0;
            let bits = f32_to_bf16_bits(unit * 0.008).to_le_bytes();
            out.extend_from_slice(&bits);
        }
        out
    }

    fn build_synthetic_i8_tile(seed: u64, byte_len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(byte_len);
        let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        for _ in 0..byte_len {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let sample = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
            // Small zero-mean signed int8 values in [-32, +31].
            let val = (((sample >> 58) as i32) - 32) as i8;
            out.push(val as u8);
        }
        out
    }

    struct ClearStopOnDrop<'a>(&'a AtomicBool);
    impl Drop for ClearStopOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(false, Ordering::Release);
        }
    }

    struct CheckpointRegionSource {
        upload: Arc<VarenaUploadContext>,
        host: RegionHostBacking,
        /// Set by `Source::stop` when demand yields speculative read-ahead; polled between
        /// streaming windows and cleared on exit from `fill(..., None)` (`RS-4`).
        stop_ahead: AtomicBool,
    }

    impl varena::Source for CheckpointRegionSource {
        fn fill(
            &self,
            fill: varena::Fill,
            consumer: Option<u64>,
        ) -> varena::Result<Option<varena::Pin>> {
            let is_ahead = consumer.is_none();
            let _clear_stop = is_ahead.then_some(ClearStopOnDrop(&self.stop_ahead));
            let cancel = is_ahead.then_some(&self.stop_ahead);

            match &self.host {
                RegionHostBacking::Packed(dedup) => match dedup.as_packed() {
                    PackedHostRegion::Pinned(buf) => {
                        self.upload.fill_from_pinned(fill, Arc::clone(buf), consumer)
                    }
                    PackedHostRegion::Pageable(bytes) => {
                        self.upload
                            .fill_from_pageable_cancellable(fill, bytes, cancel)
                    }
                    PackedHostRegion::SharedBytes(slab) => self
                        .upload
                        .fill_from_pageable_cancellable(fill, slab.data().as_ref(), cancel),
                },
                RegionHostBacking::Direct(direct) => {
                    if direct.capture.suppress_fill.load(Ordering::Acquire) {
                        return Err(varena::Error::Invalid(
                            "skipping fill during D2H pinned capture",
                        ));
                    }
                    // Fast path: already promoted, D2H-captured, or cached in the process-wide
                    // portable pinned host-RAM pool by another GPU / prior load (`xs-262`) — serve
                    // directly via full-speed `Fill::into_async` DMA (zero pread, zero sync!).
                    if let Some(cached) = direct.capture.pinned_cache.get_and_touch() {
                        return self
                            .upload
                            .fill_from_pinned(fill, cached.pinned_buf(), consumer);
                    }
                    // Zero-allocation cross-pool lookup even on cold load (`prev_fills == 0`):
                    // reuse an already-pinned slab with the same `content_sha` without pinning any
                    // new host RAM or touching disk!
                    if let Some(cached) = direct.capture.try_attach_existing_pool_pinned() {
                        return self
                            .upload
                            .fill_from_pinned(fill, cached.pinned_buf(), consumer);
                    }

                    if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                        return Err(varena::Error::Busy);
                    }

                    let prev_fills = direct.fill_count.fetch_add(1, Ordering::AcqRel);
                    let alloc_len = direct.plan.region_len;

                    // Trigger 1 (Refill Promotion — Owner decision 2026-12-21):
                    // - On cold first load (`prev_fills == 0`): NEVER run synchronous per-block
                    //   `cuMemHostAlloc(200–400 MiB)` + blocking full-block read on Step 1! Stream
                    //   immediately through `VarenaUploadContext`'s pre-allocated ping-pong pinned
                    //   staging ring overlapping parallel pageable-bounce `pread` with async H2D!
                    // - On actual refill (`prev_fills >= 1`, e.g. evicted `StreamTail` or returned
                    //   model): promote ONCE from warm OS page cache into `SharedPinnedHostWeightCache`
                    //   (staged via `PageableBouncePool`, NEVER direct `pread` into `cuMemHostAlloc`)
                    //   so all subsequent refills run at full PCIe Gen4/5 DMA bandwidth with 0 disk I/O!
                    if super::should_promote_direct_fill_on_pass(
                        prev_fills,
                        self.upload.is_streaming_hint(),
                        fill.pin_class(),
                    ) {
                        if let Some(cached) = direct.capture.try_attach_existing_pool_pinned() {
                            return self
                                .upload
                                .fill_from_pinned(fill, cached.pinned_buf(), consumer);
                        }
                        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                            return Err(varena::Error::Busy);
                        }
                        let mut pinned_opt = self
                            .upload
                            .try_alloc_pinned_host_uninit_budgeted(alloc_len);
                        if pinned_opt.is_none()
                            && super::evict_pinned_host_slabs_to_fit_excluding(
                                alloc_len,
                                Some(direct.capture.owner_tag.as_str()),
                            ) > 0
                        {
                            pinned_opt = self
                                .upload
                                .try_alloc_pinned_host_uninit_budgeted(alloc_len);
                        }
                        if let Some(uninit_pinned) = pinned_opt {
                            let (mut pinned, ()) = uninit_pinned
                                .try_init_proven(|dst| {
                                    let proof = direct
                                        .plan
                                        .fill_spans_window_uninit_with_shared_files(
                                            &direct.checkpoint,
                                            &direct.component,
                                            &direct.region_name,
                                            &direct.open_files,
                                            0,
                                            dst,
                                        )
                                        .map_err(|err| varena::Error::Source {
                                            status: -1,
                                            detail: err.to_string(),
                                            bytes: alloc_len as u64,
                                        })?;
                                    Ok::<_, varena::Error>(((), proof))
                                })?;
                            direct.plan.apply_patches_to_window(0, pinned.as_mut_slice());
                            let cached = direct.capture.attach_pinned_buf(pinned);
                            return self
                                .upload
                                .fill_from_pinned(fill, cached.pinned_buf(), consumer);
                        }
                    }

                    self.upload.fill_from_windowed_reader_cancellable(
                        fill,
                        alloc_len,
                        cancel,
                        |window_start, dst| {
                            direct
                                .plan
                                .fill_window_with_shared_files(
                                    &direct.checkpoint,
                                    &direct.component,
                                    &direct.region_name,
                                    &direct.open_files,
                                    window_start,
                                    dst,
                                )
                                .map_err(|e| e.to_string())
                        },
                    )
                }
            }
        }

        fn ahead(&self) -> bool {
            self.upload.is_ahead_enabled()
        }

        fn reads(&self) -> bool {
            match &self.host {
                RegionHostBacking::Packed(dedup) => {
                    !matches!(dedup.as_packed(), PackedHostRegion::Pinned(_))
                }
                RegionHostBacking::Direct(direct) => !direct.capture.pinned_cache.is_present(),
            }
        }

        fn stop(&self) {
            self.stop_ahead.store(true, Ordering::Release);
        }
    }

    struct SyntheticRegionSource {
        upload: Arc<VarenaUploadContext>,
        tile: Arc<PinnedHostBuf>,
        overrides: Vec<(usize, Arc<PinnedHostBuf>)>,
    }

    impl varena::Source for SyntheticRegionSource {
        fn fill(
            &self,
            fill: varena::Fill,
            consumer: Option<u64>,
        ) -> varena::Result<Option<varena::Pin>> {
            self.upload.fill_from_tiled_pinned(
                fill,
                Arc::clone(&self.tile),
                &self.overrides,
                consumer,
            )
        }

        fn ahead(&self) -> bool {
            self.upload.is_ahead_enabled()
        }

        fn reads(&self) -> bool {
            false
        }
    }
}

#[allow(dead_code)]
pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1);
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x3ff);
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            let mut e = -14i32;
            let mut f = frac;
            while (f & 0x400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x3ff;
            (sign << 31) | (((e + 127) as u32) << 23) | (f << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        (sign << 31) | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

const PARALLEL_CONVERT_MIN_OUT_BYTES: usize = 4 * 1024 * 1024;

#[allow(dead_code)]
pub(crate) fn convert_raw_to_bf16(src_dtype: &str, raw: Vec<u8>) -> Result<Vec<u8>> {
    match src_dtype.to_ascii_uppercase().as_str() {
        "BF16" => {
            if !raw.len().is_multiple_of(2) {
                return Err(Error::Weights(format!(
                    "BF16 checkpoint tensor byte length {} is not a multiple of 2",
                    raw.len()
                )));
            }
            Ok(raw)
        }
        "F16" | "FP16" => {
            if !raw.len().is_multiple_of(2) {
                return Err(Error::Weights(format!(
                    "F16 checkpoint tensor byte length {} is not a multiple of 2",
                    raw.len()
                )));
            }
            let out_len = raw.len();
            let workers = if out_len >= PARALLEL_CONVERT_MIN_OUT_BYTES {
                pack_conversion_worker_count(8).min(8)
            } else {
                1
            };
            if workers <= 1 {
                let mut out = Vec::with_capacity(out_len);
                for &c in raw.as_chunks::<2>().0 {
                    let v = f16_to_f32(u16::from_le_bytes(c));
                    out.extend_from_slice(&crate::diffusion::f32_to_bf16_bits(v).to_le_bytes());
                }
                return Ok(out);
            }
            let mut out = vec![0u8; out_len];
            let elems = out_len / 2;
            let chunk_elems = elems.div_ceil(workers);
            std::thread::scope(|s| {
                let mut in_rem = raw.as_slice();
                let mut out_rem = out.as_mut_slice();
                let mut handles = Vec::with_capacity(workers);
                while !in_rem.is_empty() {
                    let take_bytes = (chunk_elems * 2).min(in_rem.len());
                    let (src_part, src_tail) = in_rem.split_at(take_bytes);
                    let (dst_part, dst_tail) = out_rem.split_at_mut(take_bytes);
                    in_rem = src_tail;
                    out_rem = dst_tail;
                    handles.push(s.spawn(move || {
                        for (&c, dst_c) in src_part
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .zip(dst_part.as_chunks_mut::<2>().0.iter_mut())
                        {
                            let v = f16_to_f32(u16::from_le_bytes(c));
                            *dst_c = crate::diffusion::f32_to_bf16_bits(v).to_le_bytes();
                        }
                    }));
                }
                for h in handles {
                    let _ = h.join();
                }
            });
            Ok(out)
        }
        "F32" | "FP32" => {
            if !raw.len().is_multiple_of(4) {
                return Err(Error::Weights(format!(
                    "F32 checkpoint tensor byte length {} is not a multiple of 4",
                    raw.len()
                )));
            }
            let out_len = raw.len() / 2;
            let workers = if out_len >= PARALLEL_CONVERT_MIN_OUT_BYTES {
                pack_conversion_worker_count(8).min(8)
            } else {
                1
            };
            if workers <= 1 {
                let mut out = Vec::with_capacity(out_len);
                for &c in raw.as_chunks::<4>().0 {
                    let v = f32::from_le_bytes(c);
                    out.extend_from_slice(&crate::diffusion::f32_to_bf16_bits(v).to_le_bytes());
                }
                return Ok(out);
            }
            let mut out = vec![0u8; out_len];
            let elems = out_len / 2;
            let chunk_elems = elems.div_ceil(workers);
            std::thread::scope(|s| {
                let mut in_rem = raw.as_slice();
                let mut out_rem = out.as_mut_slice();
                let mut handles = Vec::with_capacity(workers);
                while !in_rem.is_empty() {
                    let take_elems = chunk_elems.min(in_rem.len() / 4);
                    let (src_part, src_tail) = in_rem.split_at(take_elems * 4);
                    let (dst_part, dst_tail) = out_rem.split_at_mut(take_elems * 2);
                    in_rem = src_tail;
                    out_rem = dst_tail;
                    handles.push(s.spawn(move || {
                        for (&c, dst_c) in src_part
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .zip(dst_part.as_chunks_mut::<2>().0.iter_mut())
                        {
                            let v = f32::from_le_bytes(c);
                            *dst_c = crate::diffusion::f32_to_bf16_bits(v).to_le_bytes();
                        }
                    }));
                }
                for h in handles {
                    let _ = h.join();
                }
            });
            Ok(out)
        }
        other => Err(Error::Weights(format!(
            "unsupported checkpoint weight dtype {other:?} for BF16 conversion"
        ))),
    }
}

#[allow(dead_code)]
pub(crate) fn convert_raw_to_f32(src_dtype: &str, raw: Vec<u8>) -> Result<Vec<u8>> {
    match src_dtype.to_ascii_uppercase().as_str() {
        "F32" | "FP32" => {
            if !raw.len().is_multiple_of(4) {
                return Err(Error::Weights(format!(
                    "F32 checkpoint tensor byte length {} is not a multiple of 4",
                    raw.len()
                )));
            }
            Ok(raw)
        }
        "BF16" => {
            if !raw.len().is_multiple_of(2) {
                return Err(Error::Weights(format!(
                    "BF16 checkpoint tensor byte length {} is not a multiple of 2",
                    raw.len()
                )));
            }
            let out_len = raw.len() * 2;
            let workers = if out_len >= PARALLEL_CONVERT_MIN_OUT_BYTES {
                pack_conversion_worker_count(8).min(8)
            } else {
                1
            };
            if workers <= 1 {
                let mut out = Vec::with_capacity(out_len);
                for &c in raw.as_chunks::<2>().0 {
                    let v = crate::diffusion::bf16_bits_to_f32(u16::from_le_bytes(c));
                    out.extend_from_slice(&v.to_le_bytes());
                }
                return Ok(out);
            }
            let mut out = vec![0u8; out_len];
            let elems = raw.len() / 2;
            let chunk_elems = elems.div_ceil(workers);
            std::thread::scope(|s| {
                let mut in_rem = raw.as_slice();
                let mut out_rem = out.as_mut_slice();
                let mut handles = Vec::with_capacity(workers);
                while !in_rem.is_empty() {
                    let take_elems = chunk_elems.min(in_rem.len() / 2);
                    let (src_part, src_tail) = in_rem.split_at(take_elems * 2);
                    let (dst_part, dst_tail) = out_rem.split_at_mut(take_elems * 4);
                    in_rem = src_tail;
                    out_rem = dst_tail;
                    handles.push(s.spawn(move || {
                        for (&c, dst_c) in src_part
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .zip(dst_part.as_chunks_mut::<4>().0.iter_mut())
                        {
                            let v = crate::diffusion::bf16_bits_to_f32(u16::from_le_bytes(c));
                            *dst_c = v.to_le_bytes();
                        }
                    }));
                }
                for h in handles {
                    let _ = h.join();
                }
            });
            Ok(out)
        }
        "F16" | "FP16" => {
            if !raw.len().is_multiple_of(2) {
                return Err(Error::Weights(format!(
                    "F16 checkpoint tensor byte length {} is not a multiple of 2",
                    raw.len()
                )));
            }
            let out_len = raw.len() * 2;
            let workers = if out_len >= PARALLEL_CONVERT_MIN_OUT_BYTES {
                pack_conversion_worker_count(8).min(8)
            } else {
                1
            };
            if workers <= 1 {
                let mut out = Vec::with_capacity(out_len);
                for &c in raw.as_chunks::<2>().0 {
                    let v = f16_to_f32(u16::from_le_bytes(c));
                    out.extend_from_slice(&v.to_le_bytes());
                }
                return Ok(out);
            }
            let mut out = vec![0u8; out_len];
            let elems = raw.len() / 2;
            let chunk_elems = elems.div_ceil(workers);
            std::thread::scope(|s| {
                let mut in_rem = raw.as_slice();
                let mut out_rem = out.as_mut_slice();
                let mut handles = Vec::with_capacity(workers);
                while !in_rem.is_empty() {
                    let take_elems = chunk_elems.min(in_rem.len() / 2);
                    let (src_part, src_tail) = in_rem.split_at(take_elems * 2);
                    let (dst_part, dst_tail) = out_rem.split_at_mut(take_elems * 4);
                    in_rem = src_tail;
                    out_rem = dst_tail;
                    handles.push(s.spawn(move || {
                        for (&c, dst_c) in src_part
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .zip(dst_part.as_chunks_mut::<4>().0.iter_mut())
                        {
                            let v = f16_to_f32(u16::from_le_bytes(c));
                            *dst_c = v.to_le_bytes();
                        }
                    }));
                }
                for h in handles {
                    let _ = h.join();
                }
            });
            Ok(out)
        }
        other => Err(Error::Weights(format!(
            "unsupported checkpoint weight dtype {other:?} for F32 conversion"
        ))),
    }
}

#[allow(dead_code)]
pub(crate) fn primary_part_offset(tensor: &BoundTensor) -> Result<usize> {
    let part = tensor
        .parts
        .iter()
        .find(|p| p.role.is_empty() || p.role == "weight")
        .or_else(|| tensor.parts.first())
        .ok_or_else(|| Error::Weights(format!("tensor {:?} has no stored parts", tensor.key)))?;
    usize::try_from(part.region_offset)
        .map_err(|_| Error::Weights(format!("tensor {:?} offset overflow", tensor.key)))
}

fn pack_conversion_worker_count(job_count: usize) -> usize {
    if job_count <= 1 {
        return 1;
    }
    let avail = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(16);
    let env_cap = std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0);
    env_cap.map_or(avail, |n| avail.min(n)).min(job_count).max(1)
}

#[allow(dead_code)]
pub(crate) fn pack_checkpoint_region_bytes(
    checkpoint: &tensorfs::store::Checkpoint,
    component: &str,
    layout: &BlockRegionLayout,
    dst: &mut [u8],
) -> Result<u64> {
    let max_workers = pack_conversion_worker_count(layout.tensors.len());
    pack_checkpoint_region_bytes_with_workers(checkpoint, component, layout, dst, max_workers)
}

/// Same as [`pack_checkpoint_region_bytes`], writing directly into a linear
/// [`crate::cuda_ffi::UninitByteSlice`] (e.g. [`crate::cuda_ffi::RawUninitPinnedHostBuf`]) while
/// zeroing ONLY inter-tensor alignment gaps and trailing padding (`RS-9`). Returns
/// `(disk_bytes_read, InitProof)` certifying every byte of `dst` was initialized with zero `unsafe`.
#[cfg(feature = "cuda")]
pub(crate) fn pack_checkpoint_region_bytes_uninit(
    checkpoint: &tensorfs::store::Checkpoint,
    component: &str,
    layout: &BlockRegionLayout,
    dst: crate::cuda_ffi::UninitByteSlice<'_>,
) -> Result<(u64, crate::cuda_ffi::InitProof)> {
    use crate::cuda_ffi::{InitProof, UninitByteSlice};

    struct ConvertedJob<'a> {
        expected_len: u64,
        key: &'a str,
        role: &'a str,
        src_dtype: &'a str,
        src_shape: &'a [u64],
        dst_shape: &'a [u64],
    }
    struct DirectCopy<'a> {
        loc: Location,
        key: &'a str,
        role: &'a str,
    }
    enum RegionWriteJob<'a> {
        Converted(ConvertedJob<'a>),
        Direct(DirectCopy<'a>),
    }

    let total_len = dst.len();
    let max_workers = pack_conversion_worker_count(layout.tensors.len());
    let mut disk_bytes_read = 0u64;
    let mut jobs: Vec<(usize, usize, RegionWriteJob<'_>)> = Vec::new();

    for tensor in &layout.tensors {
        let single_role = if tensor.parts.len() == 1 {
            tensor.parts[0].role.as_str()
        } else {
            ""
        };
        if matches!(single_role, "decoded_bf16" | "convert_bf16" | "convert_f32") {
            let off = primary_part_offset(tensor)?;
            let expected_len = tensor.parts[0].length;
            let len = usize::try_from(expected_len).map_err(|_| {
                Error::Weights(format!("tensor {:?} decoded length overflow", tensor.key))
            })?;
            let end = off.checked_add(len).ok_or_else(|| {
                Error::Weights(format!("tensor {:?} decoded offset overflow", tensor.key))
            })?;
            if end > total_len {
                return Err(Error::Weights(format!(
                    "tensor {:?} decoded bytes [{off}..{end}] exceed region {total_len}",
                    tensor.key
                )));
            }
            let hdr_tensor = resolve_header_tensor(checkpoint.header(), component, &tensor.key);
            let physical_key = hdr_tensor
                .map(|t| t.key.as_str())
                .unwrap_or(tensor.key.as_str());
            let src_dtype = hdr_tensor.map(|t| t.dtype.name()).unwrap_or("BF16");
            let src_shape: &[u64] = hdr_tensor
                .map(|t| t.shape.as_slice())
                .unwrap_or(tensor.logical_shape.as_slice());
            jobs.push((
                off,
                end,
                RegionWriteJob::Converted(ConvertedJob {
                    expected_len,
                    key: physical_key,
                    role: single_role,
                    src_dtype,
                    src_shape,
                    dst_shape: tensor.logical_shape.as_slice(),
                }),
            ));
        } else {
            for part in &tensor.parts {
                let off = usize::try_from(part.region_offset).map_err(|_| {
                    Error::Weights(format!("tensor {:?} part offset overflow", tensor.key))
                })?;
                let len = usize::try_from(part.length).map_err(|_| {
                    Error::Weights(format!("tensor {:?} part length overflow", tensor.key))
                })?;
                let end = off.checked_add(len).ok_or_else(|| {
                    Error::Weights(format!("tensor {:?} part range overflow", tensor.key))
                })?;
                if end > total_len {
                    return Err(Error::Weights(format!(
                        "tensor {:?} part {:?} [{off}..{end}] exceeds region {total_len}",
                        tensor.key, part.role
                    )));
                }
                let loc = Location {
                    chunk: part.chunk,
                    offset: part.chunk_offset,
                    length: part.length,
                };
                jobs.push((
                    off,
                    end,
                    RegionWriteJob::Direct(DirectCopy {
                        loc,
                        key: tensor.key.as_str(),
                        role: part.role.as_str(),
                    }),
                ));
                disk_bytes_read = disk_bytes_read.saturating_add(part.length);
            }
        }
    }

    jobs.sort_unstable_by_key(|&(off, end, _)| (off, end));
    let mut proof = InitProof::empty();
    let mut rest = dst;
    let mut cursor = 0usize;
    let mut converted_assigned: Vec<(ConvertedJob<'_>, UninitByteSlice<'_>)> = Vec::new();
    let mut direct_assigned: Vec<(DirectCopy<'_>, UninitByteSlice<'_>)> = Vec::new();

    for (off, end, job) in jobs {
        if off < cursor {
            return Err(Error::Weights(format!(
                "region {:?} has overlapping part ranges: previous end {cursor} > next offset {off} ([{off}..{end}])",
                layout.name
            )));
        }
        if off > cursor {
            let (gap, tail) = rest.split_at(off - cursor);
            proof = proof.combine(gap.zero());
            rest = tail;
        }
        let (slot, tail) = rest.split_at(end - off);
        rest = tail;
        cursor = end;
        match job {
            RegionWriteJob::Converted(c) => converted_assigned.push((c, slot)),
            RegionWriteJob::Direct(d) => direct_assigned.push((d, slot)),
        }
    }
    if !rest.is_empty() {
        proof = proof.combine(rest.zero());
    }

    if !converted_assigned.is_empty() {
        let workers = max_workers.min(converted_assigned.len()).max(1);
        if workers <= 1 {
            for (job, slot) in converted_assigned {
                let raw = checkpoint.read(component, job.key).map_err(|e| {
                    describe_checkpoint_read_error(
                        checkpoint,
                        component,
                        Some(&layout.name),
                        Some(job.key),
                        None,
                        e,
                    )
                })?;
                disk_bytes_read = disk_bytes_read.saturating_add(raw.len() as u64);
                let bytes = convert_packed_tensor_bytes(
                    job.role,
                    job.src_dtype,
                    raw,
                    job.expected_len,
                    job.key,
                )?;
                let elem_bytes = if job.role == "convert_f32" { 4 } else { 2 };
                let bytes = permute_channels_last_conv_weight_bytes(
                    bytes,
                    job.src_shape,
                    job.dst_shape,
                    elem_bytes,
                );
                proof = proof.combine(slot.copy_from(&bytes));
            }
        } else {
            let mut buckets: Vec<Vec<(ConvertedJob<'_>, UninitByteSlice<'_>)>> =
                (0..workers).map(|_| Vec::new()).collect();
            for (idx, item) in converted_assigned.into_iter().enumerate() {
                buckets[idx % workers].push(item);
            }
            let (conv_bytes, conv_proof): (u64, InitProof) = std::thread::scope(|s| {
                let handles: Vec<_> = buckets
                    .into_iter()
                    .filter(|b| !b.is_empty())
                    .map(|bucket| {
                        s.spawn(move || -> Result<(u64, InitProof)> {
                            let mut local_bytes = 0u64;
                            let mut local_proof = InitProof::empty();
                            for (job, slot) in bucket {
                                let raw = checkpoint.read(component, job.key).map_err(|e| {
                                    describe_checkpoint_read_error(
                                        checkpoint,
                                        component,
                                        Some(&layout.name),
                                        Some(job.key),
                                        None,
                                        e,
                                    )
                                })?;
                                local_bytes = local_bytes.saturating_add(raw.len() as u64);
                                let bytes = convert_packed_tensor_bytes(
                                    job.role,
                                    job.src_dtype,
                                    raw,
                                    job.expected_len,
                                    job.key,
                                )?;
                                let elem_bytes = if job.role == "convert_f32" { 4 } else { 2 };
                                let bytes = permute_channels_last_conv_weight_bytes(
                                    bytes,
                                    job.src_shape,
                                    job.dst_shape,
                                    elem_bytes,
                                );
                                local_proof = local_proof.combine(slot.copy_from(&bytes));
                            }
                            Ok((local_bytes, local_proof))
                        })
                    })
                    .collect();
                let mut total_bytes = 0u64;
                let mut total_proof = InitProof::empty();
                for h in handles {
                    let (b, p) = h.join().map_err(|_| {
                        Error::Weights(format!(
                            "worker panicked while converting region {:?} tensors",
                            layout.name
                        ))
                    })??;
                    total_bytes = total_bytes.saturating_add(b);
                    total_proof = total_proof.combine(p);
                }
                Ok::<(u64, InitProof), Error>((total_bytes, total_proof))
            })?;
            disk_bytes_read = disk_bytes_read.saturating_add(conv_bytes);
            proof = proof.combine(conv_proof);
        }
    }

    if !direct_assigned.is_empty() {
        const DIRECT_PARALLEL_MIN_BYTES: usize = 4 * 1024 * 1024;
        const DIRECT_MAX_WORKERS: usize = 8;
        const DIRECT_SLICE_BYTES: usize = 4 * 1024 * 1024;

        let header = checkpoint.header();
        let mut open_files: BTreeMap<usize, std::fs::File> = BTreeMap::new();
        struct DirectReadJob<'a> {
            chunk: usize,
            src_off: u64,
            key: &'a str,
            role: &'a str,
            slot: UninitByteSlice<'a>,
        }
        let mut read_jobs: Vec<DirectReadJob<'_>> = Vec::new();
        let mut total_direct_bytes = 0usize;

        for (copy, mut slot) in direct_assigned {
            if copy.loc.length == 0 {
                proof = proof.combine(slot.zero());
                continue;
            }
            if !validate_location_bounds(header, &copy.loc) {
                return Err(Error::Weights(format!(
                    "tensor {:?} part {:?} location (chunk={}, offset={}, len={}) exceeds header chunks ({})",
                    copy.key,
                    copy.role,
                    copy.loc.chunk,
                    copy.loc.offset,
                    copy.loc.length,
                    header.chunks.len()
                )));
            }
            for span in header.spans(&copy.loc) {
                let span_len = usize::try_from(span.length).map_err(|_| {
                    Error::Weights(format!("tensor {:?} span length overflow", copy.key))
                })?;
                if let std::collections::btree_map::Entry::Vacant(e) = open_files.entry(span.chunk)
                {
                    let opened = checkpoint.chunk(span.chunk).map_err(|err| {
                        describe_checkpoint_read_error(
                            checkpoint,
                            component,
                            Some(&layout.name),
                            Some(copy.key),
                            (!copy.role.is_empty()).then_some(copy.role),
                            err,
                        )
                    })?;
                    e.insert(opened);
                }
                let (mut span_slot, rem) = slot.split_at(span_len);
                slot = rem;
                total_direct_bytes = total_direct_bytes.saturating_add(span_len);
                let mut src_off = span.start;
                while !span_slot.is_empty() {
                    let take = span_slot.len().min(DIRECT_SLICE_BYTES);
                    let (piece, tail) = span_slot.split_at(take);
                    read_jobs.push(DirectReadJob {
                        chunk: span.chunk,
                        src_off,
                        key: copy.key,
                        role: copy.role,
                        slot: piece,
                    });
                    src_off = src_off.saturating_add(take as u64);
                    span_slot = tail;
                }
            }
            if !slot.is_empty() {
                proof = proof.combine(slot.zero());
            }
        }

        let workers = if total_direct_bytes >= DIRECT_PARALLEL_MIN_BYTES && read_jobs.len() > 1 {
            std::thread::available_parallelism()
                .map_or(1, |n| n.get())
                .min(DIRECT_MAX_WORKERS)
                .min(read_jobs.len())
        } else {
            1
        };

        if workers <= 1 {
            let max_len = read_jobs.iter().map(|j| j.slot.len()).max().unwrap_or(0);
            let mut bounce_guard = global_pageable_bounce_pool().checkout(max_len);
            let bounce = bounce_guard.as_mut_vec();
            for job in read_jobs {
                let file = &open_files[&job.chunk];
                let p = read_exact_at_uninit_via_pageable_bounce(file, job.src_off, job.slot, bounce)
                    .map_err(|io_err| {
                        describe_checkpoint_read_error(
                            checkpoint,
                            component,
                            Some(&layout.name),
                            Some(job.key),
                            (!job.role.is_empty()).then_some(job.role),
                            tensorfs::store::Error::Io {
                                op: "read",
                                path: checkpoint.chunk_path(job.chunk),
                                source: io_err,
                            },
                        )
                    })?;
                proof = proof.combine(p);
            }
        } else {
            let open_files_ref: &BTreeMap<usize, std::fs::File> = &open_files;
            let mut buckets: Vec<Vec<DirectReadJob<'_>>> =
                (0..workers).map(|_| Vec::new()).collect();
            for (idx, job) in read_jobs.into_iter().enumerate() {
                buckets[idx % workers].push(job);
            }
            let direct_proof: Result<InitProof> = std::thread::scope(|s| {
                let handles: Vec<_> = buckets
                    .into_iter()
                    .filter(|b| !b.is_empty())
                    .map(|bucket| {
                        s.spawn(move || -> Result<InitProof> {
                            let max_len = bucket.iter().map(|j| j.slot.len()).max().unwrap_or(0);
                            let mut bounce_guard = global_pageable_bounce_pool().checkout(max_len);
                            let bounce = bounce_guard.as_mut_vec();
                            let mut local_proof = InitProof::empty();
                            for job in bucket {
                                let file = &open_files_ref[&job.chunk];
                                let p = read_exact_at_uninit_via_pageable_bounce(
                                    file,
                                    job.src_off,
                                    job.slot,
                                    bounce,
                                )
                                .map_err(|io_err| {
                                    describe_checkpoint_read_error(
                                        checkpoint,
                                        component,
                                        Some(&layout.name),
                                        Some(job.key),
                                        (!job.role.is_empty()).then_some(job.role),
                                        tensorfs::store::Error::Io {
                                            op: "read",
                                            path: checkpoint.chunk_path(job.chunk),
                                            source: io_err,
                                        },
                                    )
                                })?;
                                local_proof = local_proof.combine(p);
                            }
                            Ok(local_proof)
                        })
                    })
                    .collect();
                let mut combined = InitProof::empty();
                for h in handles {
                    let p = h.join().map_err(|_| {
                        Error::Weights(format!(
                            "worker panicked while streaming direct region {:?} tensors",
                            layout.name
                        ))
                    })??;
                    combined = combined.combine(p);
                }
                Ok(combined)
            });
            proof = proof.combine(direct_proof?);
        }
    }

    Ok((disk_bytes_read, proof))
}

/// Format a `tensorfs::store::Error` encountered while reading tensor weight bytes from a
/// checkpoint, attaching the component, tensor key, optional part role / region name, and
/// checkpoint digest while preserving the exact TensorFS object hash for log correlation.
pub fn describe_checkpoint_read_error(
    checkpoint: &tensorfs::store::Checkpoint,
    component: &str,
    region: Option<&str>,
    tensor_key: Option<&str>,
    part_role: Option<&str>,
    err: tensorfs::store::Error,
) -> Error {
    let ck_id = &checkpoint.id().sha256;
    let ck_short = &ck_id[..ck_id.len().min(12)];
    let role_suffix = part_role
        .filter(|r| !r.is_empty())
        .map(|r| format!(" (part {r:?})"))
        .unwrap_or_default();
    let region_suffix = region
        .filter(|r| !r.is_empty())
        .map(|r| format!(" in region {r:?}"))
        .unwrap_or_default();
    let target = match tensor_key {
        Some(key) => format!("component {component:?}, tensor {key:?}{role_suffix}{region_suffix}"),
        None => format!("component {component:?}{region_suffix}"),
    };
    match err {
        tensorfs::store::Error::Absent(sha) => Error::Weights(format!(
            "missing weight chunk for {target} in checkpoint {ck_short} \
             (TensorFS object {sha} is not downloaded locally — check that this model slot/component was fetched)"
        )),
        other => Error::Weights(format!(
            "failed to read weight data for {target} in checkpoint {ck_short}: {other}"
        )),
    }
}

/// Format a `tensorfs::store::Error` encountered while reading a companion asset (such as
/// `tokenizer.json`, `config.json`, or `preprocessor_config.json`) from a checkpoint.
pub fn describe_checkpoint_asset_error(
    checkpoint: &tensorfs::store::Checkpoint,
    component: &str,
    asset_name: &str,
    err: tensorfs::store::Error,
) -> Error {
    let ck_id = &checkpoint.id().sha256;
    let ck_short = &ck_id[..ck_id.len().min(12)];
    match err {
        tensorfs::store::Error::Absent(sha) => Error::Weights(format!(
            "missing companion asset {asset_name:?} in component {component:?} of checkpoint {ck_short} \
             (TensorFS object {sha} is not downloaded locally — check that this model slot/component was fetched)"
        )),
        other => Error::Weights(format!(
            "failed to read companion asset {asset_name:?} in component {component:?} of checkpoint {ck_short}: {other}"
        )),
    }
}

#[allow(dead_code)]
fn pack_checkpoint_region_bytes_with_workers(
    checkpoint: &tensorfs::store::Checkpoint,
    component: &str,
    layout: &BlockRegionLayout,
    dst: &mut [u8],
    max_workers: usize,
) -> Result<u64> {
    struct ConvertedJob<'a> {
        off: usize,
        end: usize,
        expected_len: u64,
        key: &'a str,
        role: &'a str,
        src_dtype: &'a str,
        src_shape: &'a [u64],
        dst_shape: &'a [u64],
    }
    struct DirectCopy<'a> {
        off: usize,
        end: usize,
        loc: Location,
        key: &'a str,
        role: &'a str,
    }

    let mut disk_bytes_read = 0u64;
    let mut converted_jobs: Vec<ConvertedJob<'_>> = Vec::new();
    let mut direct_copies: Vec<DirectCopy<'_>> = Vec::new();
    let mut all_ranges: Vec<(usize, usize)> = Vec::new();

    for tensor in &layout.tensors {
        let single_role = if tensor.parts.len() == 1 {
            tensor.parts[0].role.as_str()
        } else {
            ""
        };
        if matches!(single_role, "decoded_bf16" | "convert_bf16" | "convert_f32") {
            let off = primary_part_offset(tensor)?;
            let expected_len = tensor.parts[0].length;
            let len = usize::try_from(expected_len).map_err(|_| {
                Error::Weights(format!("tensor {:?} decoded length overflow", tensor.key))
            })?;
            let end = off.checked_add(len).ok_or_else(|| {
                Error::Weights(format!("tensor {:?} decoded offset overflow", tensor.key))
            })?;
            if end > dst.len() {
                return Err(Error::Weights(format!(
                    "tensor {:?} decoded bytes [{off}..{end}] exceed region {}",
                    tensor.key,
                    dst.len()
                )));
            }
            let hdr_tensor = resolve_header_tensor(checkpoint.header(), component, &tensor.key);
            let physical_key = hdr_tensor
                .map(|t| t.key.as_str())
                .unwrap_or(tensor.key.as_str());
            let src_dtype = hdr_tensor.map(|t| t.dtype.name()).unwrap_or("BF16");
            let src_shape: &[u64] = hdr_tensor
                .map(|t| t.shape.as_slice())
                .unwrap_or(tensor.logical_shape.as_slice());
            converted_jobs.push(ConvertedJob {
                off,
                end,
                expected_len,
                key: physical_key,
                role: single_role,
                src_dtype,
                src_shape,
                dst_shape: tensor.logical_shape.as_slice(),
            });
            all_ranges.push((off, end));
        } else {
            for part in &tensor.parts {
                let off = usize::try_from(part.region_offset).map_err(|_| {
                    Error::Weights(format!("tensor {:?} part offset overflow", tensor.key))
                })?;
                let len = usize::try_from(part.length).map_err(|_| {
                    Error::Weights(format!("tensor {:?} part length overflow", tensor.key))
                })?;
                let end = off.checked_add(len).ok_or_else(|| {
                    Error::Weights(format!("tensor {:?} part range overflow", tensor.key))
                })?;
                if end > dst.len() {
                    return Err(Error::Weights(format!(
                        "tensor {:?} part {:?} [{off}..{end}] exceeds region {}",
                        tensor.key,
                        part.role,
                        dst.len()
                    )));
                }
                let loc = Location {
                    chunk: part.chunk,
                    offset: part.chunk_offset,
                    length: part.length,
                };
                direct_copies.push(DirectCopy {
                    off,
                    end,
                    loc,
                    key: tensor.key.as_str(),
                    role: part.role.as_str(),
                });
                all_ranges.push((off, end));
                disk_bytes_read = disk_bytes_read.saturating_add(part.length);
            }
        }
    }

    // Validate mutual non-overlap across BOTH converted-tensor ranges and direct-copy ranges.
    if all_ranges.len() > 1 {
        all_ranges.sort_unstable_by_key(|&(off, end)| (off, end));
        let mut prev_end = 0usize;
        for &(off, end) in &all_ranges {
            if off < prev_end {
                return Err(Error::Weights(format!(
                    "region {:?} has overlapping part ranges: previous end {prev_end} > next offset {off} ([{off}..{end}])",
                    layout.name
                )));
            }
            prev_end = end;
        }
    }

    if !converted_jobs.is_empty() {
        let workers = max_workers.min(converted_jobs.len()).max(1);
        if workers <= 1 {
            for job in &converted_jobs {
                let raw = checkpoint.read(component, job.key).map_err(|e| {
                    describe_checkpoint_read_error(
                        checkpoint,
                        component,
                        Some(&layout.name),
                        Some(job.key),
                        None,
                        e,
                    )
                })?;
                disk_bytes_read = disk_bytes_read.saturating_add(raw.len() as u64);
                let bytes = convert_packed_tensor_bytes(
                    job.role,
                    job.src_dtype,
                    raw,
                    job.expected_len,
                    job.key,
                )?;
                let elem_bytes = if job.role == "convert_f32" { 4 } else { 2 };
                let bytes = permute_channels_last_conv_weight_bytes(
                    bytes,
                    job.src_shape,
                    job.dst_shape,
                    elem_bytes,
                );
                dst[job.off..job.end].copy_from_slice(&bytes);
            }
        } else {
            converted_jobs.sort_unstable_by_key(|j| (j.off, j.end));
            // Split `dst` into disjoint mutable slices matching each converted job's validated range.
            let mut cursor = 0usize;
            let mut rest: &mut [u8] = dst;
            let mut assigned: Vec<(ConvertedJob<'_>, &mut [u8])> =
                Vec::with_capacity(converted_jobs.len());
            for job in converted_jobs {
                let gap = job.off - cursor;
                let len = job.end - job.off;
                let (_, after_gap) = rest.split_at_mut(gap);
                let (slot, tail) = after_gap.split_at_mut(len);
                rest = tail;
                cursor = job.end;
                assigned.push((job, slot));
            }
            // Round-robin distribute jobs across worker buckets to balance large and small tensors.
            let mut buckets: Vec<Vec<(ConvertedJob<'_>, &mut [u8])>> =
                (0..workers).map(|_| Vec::new()).collect();
            for (idx, item) in assigned.into_iter().enumerate() {
                buckets[idx % workers].push(item);
            }
            let converted_bytes: Result<u64> = std::thread::scope(|s| {
                let handles: Vec<_> = buckets
                    .into_iter()
                    .filter(|b| !b.is_empty())
                    .map(|bucket| {
                        s.spawn(move || -> Result<u64> {
                            let mut local_bytes = 0u64;
                            for (job, slot) in bucket {
                                let raw = checkpoint.read(component, job.key).map_err(|e| {
                                    describe_checkpoint_read_error(
                                        checkpoint,
                                        component,
                                        Some(&layout.name),
                                        Some(job.key),
                                        None,
                                        e,
                                    )
                                })?;
                                local_bytes = local_bytes.saturating_add(raw.len() as u64);
                                let bytes = convert_packed_tensor_bytes(
                                    job.role,
                                    job.src_dtype,
                                    raw,
                                    job.expected_len,
                                    job.key,
                                )?;
                                let elem_bytes = if job.role == "convert_f32" { 4 } else { 2 };
                                let bytes = permute_channels_last_conv_weight_bytes(
                                    bytes,
                                    job.src_shape,
                                    job.dst_shape,
                                    elem_bytes,
                                );
                                slot.copy_from_slice(&bytes);
                            }
                            Ok(local_bytes)
                        })
                    })
                    .collect();
                let mut total = 0u64;
                for h in handles {
                    let b = h.join().map_err(|_| {
                        Error::Weights(format!(
                            "worker panicked while converting region {:?} tensors",
                            layout.name
                        ))
                    })??;
                    total = total.saturating_add(b);
                }
                Ok(total)
            });
            disk_bytes_read = disk_bytes_read.saturating_add(converted_bytes?);
        }
    }

    if !direct_copies.is_empty() {
        direct_copies.sort_unstable_by_key(|c| (c.off, c.end));
        let mut cursor = 0usize;
        let mut rest: &mut [u8] = dst;
        let mut targets: Vec<(&Location, &mut [u8])> = Vec::with_capacity(direct_copies.len());
        for copy in &direct_copies {
            let gap = copy.off - cursor;
            let len = copy.end - copy.off;
            let (_, after_gap) = rest.split_at_mut(gap);
            let (slot, tail) = after_gap.split_at_mut(len);
            targets.push((&copy.loc, slot));
            rest = tail;
            cursor = copy.end;
        }
        checkpoint.read_targets_host(&mut targets).map_err(|err| {
            // Map a missing chunk digest (or batch read failure) back to the specific tensor/part
            // in this region so errors never surface as a bare opaque TensorFS hash.
            let owner = if let tensorfs::store::Error::Absent(ref sha) = err {
                let header = checkpoint.header();
                header
                    .chunks
                    .iter()
                    .position(|c| c.sha256 == *sha)
                    .and_then(|chunk_idx| {
                        direct_copies.iter().find(|c| {
                            c.loc.chunk as usize == chunk_idx
                                || header.spans(&c.loc).iter().any(|s| s.chunk == chunk_idx)
                        })
                    })
            } else {
                None
            };
            let (tensor_key, part_role) = owner
                .map(|c| (Some(c.key), (!c.role.is_empty()).then_some(c.role)))
                .unwrap_or_else(|| {
                    direct_copies
                        .first()
                        .map(|c| (Some(c.key), (!c.role.is_empty()).then_some(c.role)))
                        .unwrap_or((None, None))
                });
            describe_checkpoint_read_error(
                checkpoint,
                component,
                Some(&layout.name),
                tensor_key,
                part_role,
                err,
            )
        })?;
    }

    Ok(disk_bytes_read)
}

#[allow(dead_code)]
pub(crate) fn convert_packed_tensor_bytes(
    role: &str,
    src_dtype: &str,
    raw: Vec<u8>,
    expected_part_len: u64,
    tensor_key: &str,
) -> Result<Vec<u8>> {
    let bytes = match role {
        "decoded_bf16" | "convert_bf16" => convert_raw_to_bf16(src_dtype, raw)?,
        "convert_f32" => convert_raw_to_f32(src_dtype, raw)?,
        other => {
            return Err(Error::Weights(format!(
                "unsupported packed conversion role {other:?} for tensor {tensor_key:?}"
            )));
        }
    };
    if bytes.len() as u64 != expected_part_len {
        return Err(Error::Weights(format!(
            "tensor {tensor_key:?} converted byte length {} != planned part length {expected_part_len} (role={role:?}, src_dtype={src_dtype:?})",
            bytes.len()
        )));
    }
    Ok(bytes)
}

/// Returns `true` when `src_shape` is a channels-last convolution kernel layout
/// (`[C_out, K..., C_in]`, e.g. 4D `[O, Kh, Kw, I]` or 5D `[O, Kt, Kh, Kw, I]`, as stored by
/// TensorFS `int8.convrot` conv checkpoints such as `lbh-123-ai/h3-latent-upscaler`) and
/// `dst_shape` is the corresponding channels-first layout `[C_out, C_in, K...]`.
pub(crate) fn is_channels_last_conv_perm(src_shape: &[u64], dst_shape: &[u64]) -> bool {
    let ndim = src_shape.len();
    ndim >= 4
        && ndim == dst_shape.len()
        && src_shape != dst_shape
        && src_shape[0] == dst_shape[0]
        && src_shape[ndim - 1] == dst_shape[1]
        && src_shape[1..ndim - 1] == dst_shape[2..]
}

/// Transpose a channels-last convolution weight buffer `[C_out, K..., C_in]` into channels-first
/// `[C_out, C_in, K...]` when `is_channels_last_conv_perm(src_shape, dst_shape)` holds.
/// No-op when shapes already match or when `C_in <= 1` or `prod(K...) <= 1`.
pub(crate) fn permute_channels_last_conv_weight_bytes(
    bytes: Vec<u8>,
    src_shape: &[u64],
    dst_shape: &[u64],
    elem_bytes: usize,
) -> Vec<u8> {
    if !is_channels_last_conv_perm(src_shape, dst_shape) || elem_bytes == 0 {
        return bytes;
    }
    let c_out = dst_shape[0] as usize;
    let c_in = dst_shape[1] as usize;
    let k_prod: usize = dst_shape[2..].iter().map(|&d| d as usize).product();
    if c_out == 0 || c_in <= 1 || k_prod <= 1 {
        return bytes;
    }
    let expected = c_out * c_in * k_prod * elem_bytes;
    if bytes.len() != expected {
        return bytes;
    }
    let mut out = vec![0u8; expected];
    let slice_elems = c_in * k_prod;
    let slice_bytes = slice_elems * elem_bytes;
    let workers = if expected >= PARALLEL_CONVERT_MIN_OUT_BYTES && c_out > 1 {
        pack_conversion_worker_count(c_out).min(8)
    } else {
        1
    };
    if workers <= 1 {
        for o in 0..c_out {
            let o_base = o * slice_elems;
            for k in 0..k_prod {
                let src_k_base = o_base + k * c_in;
                for i in 0..c_in {
                    let src_off = (src_k_base + i) * elem_bytes;
                    let dst_off = (o_base + i * k_prod + k) * elem_bytes;
                    out[dst_off..dst_off + elem_bytes]
                        .copy_from_slice(&bytes[src_off..src_off + elem_bytes]);
                }
            }
        }
        return out;
    }

    let chunk_o = c_out.div_ceil(workers);
    let src_bytes = bytes.as_slice();
    std::thread::scope(|s| {
        let mut dst_rem = out.as_mut_slice();
        let mut o_start = 0usize;
        let mut handles = Vec::with_capacity(workers);
        while o_start < c_out {
            let take_o = chunk_o.min(c_out - o_start);
            let take_bytes = take_o * slice_bytes;
            let (dst_chunk, dst_tail) = dst_rem.split_at_mut(take_bytes);
            dst_rem = dst_tail;
            let src_chunk = &src_bytes[o_start * slice_bytes..(o_start + take_o) * slice_bytes];
            handles.push(s.spawn(move || {
                for local_o in 0..take_o {
                    let o_base = local_o * slice_elems;
                    for k in 0..k_prod {
                        let src_k_base = o_base + k * c_in;
                        for i in 0..c_in {
                            let src_off = (src_k_base + i) * elem_bytes;
                            let dst_off = (o_base + i * k_prod + k) * elem_bytes;
                            dst_chunk[dst_off..dst_off + elem_bytes]
                                .copy_from_slice(&src_chunk[src_off..src_off + elem_bytes]);
                        }
                    }
                }
            }));
            o_start += take_o;
        }
        for h in handles {
            let _ = h.join();
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashMap};

    use tensorfs::format::{
        Body, ClassRef, Component, Config, Dtype, Encoding, Header, Location, Metadata, ObjectRef,
        Part, Tensor, Value,
    };

    use super::*;
    use crate::raw_graph::BlockGraphSpec;
    use crate::models::{BlockGroupSpec, DenoiseGeometry, ExpectedTensor};

    struct TestDitArch {
        blocks: usize,
    }

    impl DitArchitecture for TestDitArch {
        fn family(&self) -> &'static str {
            "flux2"
        }

        fn variant_name(&self) -> String {
            "test-dit".into()
        }

        fn component_name(&self) -> &'static str {
            "transformer"
        }

        fn class_names(&self) -> &'static [&'static str] {
            &["TestDitModel"]
        }

        fn expected_tensors(&self) -> Vec<ExpectedTensor> {
            let mut out = vec![ExpectedTensor {
                key: "x_embedder.weight".into(),
                shape: vec![256, 64],
                quantizable: false,
                optional: false,
            }];
            for i in 0..self.blocks {
                out.push(ExpectedTensor {
                    key: format!("blocks.{i}.attn.to_q.weight"),
                    shape: vec![256, 256],
                    quantizable: true,
                    optional: false,
                });
                out.push(ExpectedTensor {
                    key: format!("blocks.{i}.attn.to_out.weight"),
                    shape: vec![256, 256],
                    quantizable: true,
                    optional: false,
                });
                out.push(ExpectedTensor {
                    key: format!("blocks.{i}.norm.weight"),
                    shape: vec![256],
                    quantizable: false,
                    optional: false,
                });
            }
            out
        }

        fn block_groups(&self) -> Vec<BlockGroupSpec> {
            let mut groups = vec![BlockGroupSpec {
                name: "pinned_shared".into(),
                kind: BlockGroupKind::PinnedShared,
                tensor_keys: vec!["x_embedder.weight".into()],
                stage_only: false,
            }];
            for i in 0..self.blocks {
                groups.push(BlockGroupSpec {
                    name: format!("block_{i}"),
                    kind: BlockGroupKind::StreamedBlock,
                    tensor_keys: vec![
                        format!("blocks.{i}.attn.to_q.weight"),
                        format!("blocks.{i}.attn.to_out.weight"),
                        format!("blocks.{i}.norm.weight"),
                    ],
                    stage_only: false,
                });
            }
            groups
        }

        fn block_graph_spec(
            &self,
            block_index: usize,
            _geom: &DenoiseGeometry,
            _lane: QuantLane,
        ) -> BlockGraphSpec {
            BlockGraphSpec {
                block_index,
                name: format!("block_{block_index}"),
                region_bytes: 0,
                estimated_ms: 1.0,
                ops: Vec::new(),
            }
        }
    }

    fn align_chunk(offset: u64) -> u64 {
        let align = cozytensors::format::ALIGN;
        (offset + align - 1) & !(align - 1)
    }

    fn make_test_header_for_lane(model: &TestDitArch, lane: QuantLane) -> Header {
        let mut cursor = 0u64;
        let mut tensors = Vec::new();
        for exp in model.expected_tensors() {
            let eff_lane = if exp.quantizable { lane } else { QuantLane::Bf16 };
            let tensor = match eff_lane {
                QuantLane::Bf16 | QuantLane::Fp16 => {
                    cursor = align_chunk(cursor);
                    let dtype = Dtype::BF16;
                    let len = dtype.byte_len(&exp.shape).unwrap();
                    let loc = Location {
                        chunk: 0,
                        offset: cursor,
                        length: len,
                    };
                    cursor += len;
                    Tensor {
                        key: exp.key,
                        dtype,
                        shape: exp.shape,
                        body: Body::Data(loc),
                    }
                }
                QuantLane::Int8ConvRot => {
                    let rows = exp.shape[0];
                    cursor = align_chunk(cursor);
                    let w_len = Dtype::I8.byte_len(&exp.shape).unwrap();
                    let w_part = Part {
                        role: "weight".into(),
                        dtype: Dtype::I8,
                        shape: exp.shape.clone(),
                        chunk: 0,
                        offset: cursor,
                        length: w_len,
                    };
                    cursor += w_len;
                    cursor = align_chunk(cursor);
                    let s_shape = vec![rows];
                    let s_len = Dtype::F32.byte_len(&s_shape).unwrap();
                    let s_part = Part {
                        role: "scale".into(),
                        dtype: Dtype::F32,
                        shape: s_shape,
                        chunk: 0,
                        offset: cursor,
                        length: s_len,
                    };
                    cursor += s_len;
                    let mut params = Metadata::new();
                    params.insert("rotation".into(), Value::Str("kron_regular_h4".into()));
                    params.insert("rotation_size".into(), Value::Int(256));
                    Tensor {
                        key: exp.key,
                        dtype: Dtype::BF16,
                        shape: exp.shape,
                        body: Body::Encoded {
                            encoding: Encoding {
                                scheme: "int8.convrot".into(),
                                params,
                            },
                            parts: vec![w_part, s_part],
                        },
                    }
                }
                QuantLane::Fp8Rowwise => {
                    let rows = exp.shape[0];
                    cursor = align_chunk(cursor);
                    let w_len = Dtype::F8_E4M3.byte_len(&exp.shape).unwrap();
                    let w_part = Part {
                        role: "weight".into(),
                        dtype: Dtype::F8_E4M3,
                        shape: exp.shape.clone(),
                        chunk: 0,
                        offset: cursor,
                        length: w_len,
                    };
                    cursor += w_len;
                    cursor = align_chunk(cursor);
                    let s_shape = vec![rows];
                    let s_len = Dtype::F32.byte_len(&s_shape).unwrap();
                    let s_part = Part {
                        role: "scale".into(),
                        dtype: Dtype::F32,
                        shape: s_shape,
                        chunk: 0,
                        offset: cursor,
                        length: s_len,
                    };
                    cursor += s_len;
                    Tensor {
                        key: exp.key,
                        dtype: Dtype::BF16,
                        shape: exp.shape,
                        body: Body::Encoded {
                            encoding: Encoding {
                                scheme: "fp8.rowwise".into(),
                                params: Metadata::new(),
                            },
                            parts: vec![w_part, s_part],
                        },
                    }
                }
                QuantLane::Nvfp4 => {
                    let rows = exp.shape[0];
                    let cols = exp.shape[1];
                    cursor = align_chunk(cursor);
                    let w_len = Dtype::F4.byte_len(&exp.shape).unwrap();
                    let w_part = Part {
                        role: "weight".into(),
                        dtype: Dtype::F4,
                        shape: exp.shape.clone(),
                        chunk: 0,
                        offset: cursor,
                        length: w_len,
                    };
                    cursor += w_len;
                    cursor = align_chunk(cursor);
                    let s_shape = vec![rows, cols / 16];
                    let s_len = Dtype::F8_E4M3.byte_len(&s_shape).unwrap();
                    let s_part = Part {
                        role: "scale".into(),
                        dtype: Dtype::F8_E4M3,
                        shape: s_shape,
                        chunk: 0,
                        offset: cursor,
                        length: s_len,
                    };
                    cursor += s_len;
                    cursor = align_chunk(cursor);
                    let g_shape = vec![1];
                    let g_len = Dtype::F32.byte_len(&g_shape).unwrap();
                    let g_part = Part {
                        role: "scale_2".into(),
                        dtype: Dtype::F32,
                        shape: g_shape,
                        chunk: 0,
                        offset: cursor,
                        length: g_len,
                    };
                    cursor += g_len;
                    let mut params = Metadata::new();
                    params.insert("block_size".into(), Value::Int(16));
                    params.insert("global_scale".into(), Value::Str("multiply".into()));
                    params.insert("nibble_order".into(), Value::Str("low_first".into()));
                    params.insert("scale_layout".into(), Value::Str("row_major".into()));
                    Tensor {
                        key: exp.key,
                        dtype: Dtype::BF16,
                        shape: exp.shape,
                        body: Body::Encoded {
                            encoding: Encoding {
                                scheme: "nvfp4".into(),
                                params,
                            },
                            parts: vec![w_part, s_part, g_part],
                        },
                    }
                }
                QuantLane::W4A8ConvRot => {
                    let rows = exp.shape[0];
                    let cols = exp.shape[1];
                    cursor = align_chunk(cursor);
                    let w_shape = vec![rows, cols / 2];
                    let w_len = rows * (cols / 2);
                    let w_part = Part {
                        role: "weight".into(),
                        dtype: Dtype::U8,
                        shape: w_shape,
                        chunk: 0,
                        offset: cursor,
                        length: w_len,
                    };
                    cursor += w_len;
                    cursor = align_chunk(cursor);
                    let gs_shape = vec![rows, cols / 16];
                    let gs_len = Dtype::F8_E4M3.byte_len(&gs_shape).unwrap();
                    let gs_part = Part {
                        role: "group_scale".into(),
                        dtype: Dtype::F8_E4M3,
                        shape: gs_shape,
                        chunk: 0,
                        offset: cursor,
                        length: gs_len,
                    };
                    cursor += gs_len;
                    cursor = align_chunk(cursor);
                    let s_shape = vec![rows];
                    let s_len = Dtype::F32.byte_len(&s_shape).unwrap();
                    let s_part = Part {
                        role: "scale".into(),
                        dtype: Dtype::F32,
                        shape: s_shape,
                        chunk: 0,
                        offset: cursor,
                        length: s_len,
                    };
                    cursor += s_len;
                    let mut params = Metadata::new();
                    params.insert("group_size".into(), Value::Int(16));
                    params.insert("rotation".into(), Value::Str("kron_regular_h4".into()));
                    params.insert("rotation_size".into(), Value::Int(256));
                    Tensor {
                        key: exp.key,
                        dtype: Dtype::BF16,
                        shape: exp.shape,
                        body: Body::Encoded {
                            encoding: Encoding {
                                scheme: "w4a8.convrot".into(),
                                params,
                            },
                            parts: vec![w_part, gs_part, s_part],
                        },
                    }
                }
                other => unreachable!("unexpected test lane {other:?}"),
            };
            tensors.push(tensor);
        }
        cursor = align_chunk(cursor);
        let chunk = ObjectRef {
            sha256: "a".repeat(64),
            length: cursor,
        };
        let comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("diffusers", "0.36.0", "TestDitModel"),
            config: Config::new(),
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        };
        Header::new(vec![chunk], None, vec![comp], Metadata::new()).unwrap()
    }

    #[test]
    fn resolves_dit_across_bf16_int8_fp8_and_nvfp4_with_256b_alignment() {
        let model = TestDitArch { blocks: 8 };
        for lane in [
            QuantLane::Bf16,
            QuantLane::Int8ConvRot,
            QuantLane::Fp8Rowwise,
            QuantLane::Nvfp4,
            QuantLane::W4A8ConvRot,
        ] {
            let header = make_test_header_for_lane(&model, lane);
            let resolved = CheckpointResolver::resolve(&header, &model).unwrap();
            assert_eq!(resolved.total_tensors, 1 + 8 * 3);
            assert_eq!(resolved.blocks.len(), 8);
            assert_eq!(resolved.dominant_lane, lane);
            for region in std::iter::once(&resolved.pinned).chain(resolved.blocks.iter()) {
                assert_eq!(region.aligned_bytes % VARENA_PART_ALIGN, 0);
                for t in &region.tensors {
                    for p in &t.parts {
                        assert_eq!(p.region_offset % VARENA_PART_ALIGN, 0);
                    }
                }
            }
            if matches!(lane, QuantLane::Nvfp4 | QuantLane::W4A8ConvRot) {
                assert!(
                    resolved.total_stored_bytes * 3 < resolved.total_logical_bytes,
                    "expected {lane:?} stored bytes ({}) << logical bytes ({})",
                    resolved.total_stored_bytes,
                    resolved.total_logical_bytes
                );
            }
        }
    }

    #[test]
    fn refuses_missing_nvfp4_scale2_part() {
        let model = TestDitArch { blocks: 4 };
        let header = make_test_header_for_lane(&model, QuantLane::Nvfp4);
        let mut comp = header.component("transformer").unwrap().clone();
        let target = comp
            .tensors
            .iter_mut()
            .find(|t| t.key == "blocks.0.attn.to_out.weight")
            .unwrap();
        if let Body::Encoded { parts, .. } = &mut target.body {
            parts.retain(|p| p.role != "scale_2");
        }
        let bad = Header::new(header.chunks.clone(), None, vec![comp], Metadata::new()).unwrap();
        let err = CheckpointResolver::resolve(&bad, &model).unwrap_err();
        assert!(err.to_string().contains("scale_2"), "unexpected error: {err}");
    }

    #[test]
    fn refuses_non_canonical_comfyui_and_divide_nvfp4_params() {
        let model = TestDitArch { blocks: 4 };
        for (param_key, bad_val, expect_substr) in [
            ("nibble_order", "high_first", "high_first"),
            ("scale_layout", "cublas_128x4", "cublas_128x4"),
            ("global_scale", "divide", "divide"),
        ] {
            let header = make_test_header_for_lane(&model, QuantLane::Nvfp4);
            let mut comp = header.component("transformer").unwrap().clone();
            let target = comp
                .tensors
                .iter_mut()
                .find(|t| t.key == "blocks.0.attn.to_q.weight")
                .unwrap();
            if let Body::Encoded { encoding, .. } = &mut target.body {
                encoding
                    .params
                    .insert(param_key.into(), Value::Str(bad_val.into()));
            }
            let bad =
                Header::new(header.chunks.clone(), None, vec![comp], Metadata::new()).unwrap();
            let err = CheckpointResolver::resolve(&bad, &model).unwrap_err();
            assert!(
                err.to_string().contains(expect_substr),
                "expected {expect_substr} refusal for {param_key}={bad_val}, got: {err}"
            );
        }
    }

    #[test]
    fn refuses_missing_w4a8_group_scale_part() {
        let model = TestDitArch { blocks: 4 };
        let header = make_test_header_for_lane(&model, QuantLane::W4A8ConvRot);
        let mut comp = header.component("transformer").unwrap().clone();
        let target = comp
            .tensors
            .iter_mut()
            .find(|t| t.key == "blocks.0.attn.to_out.weight")
            .unwrap();
        if let Body::Encoded { parts, .. } = &mut target.body {
            parts.retain(|p| p.role != "group_scale");
        }
        let bad = Header::new(header.chunks.clone(), None, vec![comp], Metadata::new()).unwrap();
        let err = CheckpointResolver::resolve(&bad, &model).unwrap_err();
        assert!(
            err.to_string().contains("group_scale"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn packed_tensor_conversion_handles_decoded_bf16_validates_alignment_and_exact_length() {
        // 1. decoded_bf16 with F32 source converts cleanly to BF16 (2 elems -> 4 bytes)
        let f32_raw: Vec<u8> = [1.0f32, -2.5f32]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let bf16_from_f32 =
            convert_packed_tensor_bytes("decoded_bf16", "F32", f32_raw.clone(), 4, "w.f32").unwrap();
        assert_eq!(bf16_from_f32.len(), 4);
        assert_eq!(
            crate::diffusion::bf16_bits_to_f32(u16::from_le_bytes([bf16_from_f32[0], bf16_from_f32[1]])),
            1.0
        );
        assert_eq!(
            crate::diffusion::bf16_bits_to_f32(u16::from_le_bytes([bf16_from_f32[2], bf16_from_f32[3]])),
            -2.5
        );

        // 2. decoded_bf16 with F16 source converts cleanly to BF16
        let f16_raw: Vec<u8> = [0x3c00u16, 0xbc00u16]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        let bf16_from_f16 =
            convert_packed_tensor_bytes("decoded_bf16", "F16", f16_raw.clone(), 4, "w.f16").unwrap();
        assert_eq!(
            crate::diffusion::bf16_bits_to_f32(u16::from_le_bytes([bf16_from_f16[0], bf16_from_f16[1]])),
            1.0
        );
        assert_eq!(
            crate::diffusion::bf16_bits_to_f32(u16::from_le_bytes([bf16_from_f16[2], bf16_from_f16[3]])),
            -1.0
        );

        // 3. decoded_bf16 with BF16 source is zero-copy passthrough
        let bf16_pass =
            convert_packed_tensor_bytes("decoded_bf16", "BF16", bf16_from_f32.clone(), 4, "w.bf16")
                .unwrap();
        assert_eq!(bf16_pass, bf16_from_f32);

        // 4. convert_f32 with F16 and BF16 sources
        let f32_from_f16 =
            convert_packed_tensor_bytes("convert_f32", "F16", f16_raw, 8, "bn.f16").unwrap();
        assert_eq!(f32::from_le_bytes(f32_from_f16[0..4].try_into().unwrap()), 1.0);
        assert_eq!(f32::from_le_bytes(f32_from_f16[4..8].try_into().unwrap()), -1.0);

        // 5. Reject unaligned remainder bytes instead of silently dropping them
        assert!(convert_packed_tensor_bytes("convert_bf16", "F16", vec![0u8; 3], 2, "odd.f16").is_err());
        assert!(convert_packed_tensor_bytes("convert_bf16", "F32", vec![0u8; 6], 2, "odd.f32").is_err());
        assert!(convert_packed_tensor_bytes("convert_f32", "BF16", vec![0u8; 3], 4, "odd.bf16").is_err());
        assert!(convert_packed_tensor_bytes("convert_f32", "F32", vec![0u8; 5], 4, "odd.f32").is_err());

        // 6. Reject length mismatch against planned part.length (never clobber adjacent tensor)
        let err = convert_packed_tensor_bytes("decoded_bf16", "F32", f32_raw, 8, "w.mismatch")
            .unwrap_err();
        assert!(err.to_string().contains("planned part length"), "unexpected error: {err}");
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn host_map_region_fill_handles_odd_length_2d_synthetic_fallback() {
        use std::sync::Arc;

        // Regression test: odd-length 2D tensor (`[3, 3]` u8 -> 9 bytes) with synthetic fallback
        // must never panic by slicing an even-length BF16 tile (which previously yielded 8 bytes).
        let layout = BlockRegionLayout {
            name: "odd_test".into(),
            kind: BlockGroupKind::PinnedShared,
            aligned_bytes: 512,
            raw_stored_bytes: 17,
            logical_bytes: 17,
            dominant_lane: QuantLane::Bf16,
            tensors: vec![
                BoundTensor {
                    key: "explicit.f32".into(),
                    logical_dtype: "f32".into(),
                    logical_shape: vec![2],
                    lane: QuantLane::Bf16,
                    stored_bytes: 8,
                    logical_bytes: 8,
                    parts: vec![BoundPart {
                        role: String::new(),
                        dtype: "f32".into(),
                        shape: vec![2],
                        region_offset: 0,
                        length: 8,
                        chunk: 0,
                        chunk_offset: 0,
                    }],
                },
                BoundTensor {
                    key: "missing.u8_2d".into(),
                    logical_dtype: "u8".into(),
                    logical_shape: vec![3, 3],
                    lane: QuantLane::Bf16,
                    stored_bytes: 9,
                    logical_bytes: 9,
                    parts: vec![BoundPart {
                        role: String::new(),
                        dtype: "u8".into(),
                        shape: vec![3, 3],
                        region_offset: 256,
                        length: 9,
                        chunk: 0,
                        chunk_offset: 0,
                    }],
                },
            ],
        };

        let mut host = BTreeMap::new();
        let explicit_bytes: Vec<u8> = [1.5f32, -2.25f32]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        host.insert("explicit.f32".to_owned(), Arc::new(explicit_bytes.clone()));

        let mut dst = vec![0u8; 512];
        varena_bind::fill_host_map_region_bytes(&layout, &mut dst, &host, Some(42)).unwrap();
        assert_eq!(&dst[0..8], explicit_bytes.as_slice());
        assert!(dst[256..265].iter().any(|&b| b != 0));

        // Without fallback_seed (strict mode), missing tensor fails loudly.
        let mut strict_dst = vec![0u8; 512];
        assert!(
            varena_bind::fill_host_map_region_bytes(&layout, &mut strict_dst, &host, None).is_err()
        );
    }

    #[test]
    fn quant_lane_accepts_plain_i64_and_i32_buffers() {
        let scalar_i64 = Tensor {
            key: "bn.num_batches_tracked".into(),
            dtype: Dtype::I64,
            shape: vec![],
            body: Body::Data(Location {
                chunk: 0,
                offset: 0,
                length: 8,
            }),
        };
        assert_eq!(quant_lane_from_tensor(&scalar_i64).unwrap(), QuantLane::Bf16);

        let index_i64 = Tensor {
            key: "bb.layers.0.blocks.0.attn.relative_position_index".into(),
            dtype: Dtype::I64,
            shape: vec![49, 49],
            body: Body::Data(Location {
                chunk: 0,
                offset: 4096,
                length: 49 * 49 * 8,
            }),
        };
        assert_eq!(quant_lane_from_tensor(&index_i64).unwrap(), QuantLane::Bf16);

        let index_i32 = Tensor {
            key: "pos_idx".into(),
            dtype: Dtype::I32,
            shape: vec![16],
            body: Body::Data(Location {
                chunk: 0,
                offset: 32768,
                length: 16 * 4,
            }),
        };
        assert_eq!(quant_lane_from_tensor(&index_i32).unwrap(), QuantLane::Bf16);

        let unsupported_f64 = Tensor {
            key: "unsupported_extra".into(),
            dtype: Dtype::F64,
            shape: vec![1],
            body: Body::Data(Location {
                chunk: 0,
                offset: 36864,
                length: 8,
            }),
        };
        let err = quant_lane_from_tensor(&unsupported_f64).unwrap_err();
        assert!(
            err.to_string().contains("unsupported plain dtype F64"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn pack_checkpoint_region_bytes_batches_multipart_reads_and_rejects_overlap() {
        let dir = tempfile::tempdir().unwrap();
        let store = tensorfs::store::Store::open(dir.path()).unwrap();

        // Two chunks (12 KiB each) with deterministic distinct byte patterns and 4 KiB-aligned offsets.
        let c0: Vec<u8> = (0u32..12288).map(|i| ((i * 7 + 5) % 251) as u8).collect();
        let mut c1: Vec<u8> = (0u32..12288).map(|i| ((i * 13 + 19) % 241) as u8).collect();
        // Put two exact F32 values at offset 4096 in chunk 1 for the convert_bf16 tensor.
        let conv_f32: Vec<u8> = [1.5f32, -3.25f32]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        c1[4096..4104].copy_from_slice(&conv_f32);

        let o0 = store.put_bytes(&c0).unwrap();
        let o1 = store.put_bytes(&c1).unwrap();

        let weight_loc = Location {
            chunk: 0,
            offset: 0,
            length: 192,
        };
        let scale_loc = Location {
            chunk: 1,
            offset: 0,
            length: 32,
        };
        let plain_loc = Location {
            chunk: 0,
            offset: 4096,
            length: 96,
        };
        let conv_loc = Location {
            chunk: 1,
            offset: 4096,
            length: 8,
        };

        let comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("test", "1", "BatchPack"),
            config: Config::default(),
            tensors: vec![
                Tensor {
                    key: "blocks.0.attn.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![16, 12],
                    body: Body::Encoded {
                        encoding: Encoding {
                            scheme: "int8.convrot".into(),
                            params: BTreeMap::from([
                                ("rotation".into(), Value::Str("kron_regular_h4".into())),
                                ("rotation_size".into(), Value::Int(4)),
                            ]),
                        },
                        parts: vec![
                            Part {
                                role: "weight".into(),
                                dtype: Dtype::I8,
                                shape: vec![16, 12],
                                chunk: weight_loc.chunk,
                                offset: weight_loc.offset,
                                length: weight_loc.length,
                            },
                            Part {
                                role: "scale".into(),
                                dtype: Dtype::F32,
                                shape: vec![8],
                                chunk: scale_loc.chunk,
                                offset: scale_loc.offset,
                                length: scale_loc.length,
                            },
                        ],
                    },
                },
                Tensor {
                    key: "blocks.0.norm.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![48],
                    body: Body::Data(plain_loc),
                },
                Tensor {
                    key: "blocks.0.conv.weight".into(),
                    dtype: Dtype::F32,
                    shape: vec![2],
                    body: Body::Data(conv_loc),
                },
            ],
            assets: BTreeMap::new(),
            ..Default::default()
        };
        let header = Header::new(vec![o0, o1], None, vec![comp], Metadata::new()).unwrap();
        let header_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint_by_digest(&header_ref.sha256).unwrap();

        // Intentionally place region offsets out of order (768, 256, 0, 1024) to verify sorting.
        let layout = BlockRegionLayout {
            name: "block_0".into(),
            kind: BlockGroupKind::StreamedBlock,
            aligned_bytes: 1280,
            raw_stored_bytes: 192 + 32 + 96 + 4,
            logical_bytes: 192 + 32 + 96 + 4,
            dominant_lane: QuantLane::Int8ConvRot,
            tensors: vec![
                BoundTensor {
                    key: "blocks.0.attn.weight".into(),
                    logical_dtype: "BF16".into(),
                    logical_shape: vec![16, 12],
                    lane: QuantLane::Int8ConvRot,
                    stored_bytes: 224,
                    logical_bytes: 384,
                    parts: vec![
                        BoundPart {
                            role: "weight".into(),
                            dtype: "I8".into(),
                            shape: vec![16, 12],
                            region_offset: 768,
                            length: 192,
                            chunk: weight_loc.chunk,
                            chunk_offset: weight_loc.offset,
                        },
                        BoundPart {
                            role: "scale".into(),
                            dtype: "F32".into(),
                            shape: vec![8],
                            region_offset: 256,
                            length: 32,
                            chunk: scale_loc.chunk,
                            chunk_offset: scale_loc.offset,
                        },
                    ],
                },
                BoundTensor {
                    key: "blocks.0.norm.weight".into(),
                    logical_dtype: "BF16".into(),
                    logical_shape: vec![48],
                    lane: QuantLane::Bf16,
                    stored_bytes: 96,
                    logical_bytes: 96,
                    parts: vec![BoundPart {
                        role: String::new(),
                        dtype: "BF16".into(),
                        shape: vec![48],
                        region_offset: 0,
                        length: 96,
                        chunk: plain_loc.chunk,
                        chunk_offset: plain_loc.offset,
                    }],
                },
                BoundTensor {
                    key: "blocks.0.conv.weight".into(),
                    logical_dtype: "BF16".into(),
                    logical_shape: vec![2],
                    lane: QuantLane::Bf16,
                    stored_bytes: 4,
                    logical_bytes: 4,
                    parts: vec![BoundPart {
                        role: "convert_bf16".into(),
                        dtype: "BF16".into(),
                        shape: vec![2],
                        region_offset: 1024,
                        length: 4,
                        chunk: conv_loc.chunk,
                        chunk_offset: conv_loc.offset,
                    }],
                },
            ],
        };

        let mut dst = vec![0u8; 1280];
        let bytes_read = pack_checkpoint_region_bytes(&ck, "transformer", &layout, &mut dst).unwrap();
        assert_eq!(bytes_read, 192 + 32 + 96 + 8);

        // Verify byte-for-byte match for every packed slot and zeroed gaps.
        assert_eq!(&dst[0..96], &c0[4096..4096 + 96]);
        assert!(dst[96..256].iter().all(|&b| b == 0));
        assert_eq!(&dst[256..256 + 32], &c1[0..32]);
        assert!(dst[288..768].iter().all(|&b| b == 0));
        assert_eq!(&dst[768..768 + 192], &c0[0..192]);
        assert!(dst[960..1024].iter().all(|&b| b == 0));
        let expected_bf16 = convert_packed_tensor_bytes(
            "convert_bf16",
            "F32",
            conv_f32,
            4,
            "blocks.0.conv.weight",
        )
        .unwrap();
        assert_eq!(&dst[1024..1028], expected_bf16.as_slice());
        assert!(dst[1028..].iter().all(|&b| b == 0));

        // Overlapping direct-copy ranges must fail loudly with Error::Weights.
        let mut overlapping = layout.clone();
        overlapping.tensors[0].parts[1].region_offset = 64; // overlaps [0..96]
        let mut overlap_dst = vec![0u8; 1280];
        let err = pack_checkpoint_region_bytes(&ck, "transformer", &overlapping, &mut overlap_dst)
            .unwrap_err();
        assert!(
            err.to_string().contains("overlapping"),
            "expected overlap error, got: {err}"
        );

        // Converted range overlapping a direct-copy range must also fail loudly.
        let mut conv_overlap = layout.clone();
        conv_overlap.tensors[2].parts[0].region_offset = 768; // overlaps [768..960]
        let mut conv_overlap_dst = vec![0u8; 1280];
        let err2 = pack_checkpoint_region_bytes(
            &ck,
            "transformer",
            &conv_overlap,
            &mut conv_overlap_dst,
        )
        .unwrap_err();
        assert!(
            err2.to_string().contains("overlapping"),
            "expected converted/direct overlap error, got: {err2}"
        );
    }

    #[test]
    fn pack_checkpoint_region_bytes_parallel_conversion_matches_sequential_bit_for_bit() {
        let dir = tempfile::tempdir().unwrap();
        let store = tensorfs::store::Store::open(dir.path()).unwrap();

        let mut chunk = vec![0u8; 6 * 4096];
        let mut comp_tensors = Vec::new();
        let mut bound_tensors = Vec::new();
        for idx in 0..6usize {
            let vals: Vec<f32> = (0..16)
                .map(|j| ((idx * 16 + j) as f32) * 0.125 - 3.0)
                .collect();
            let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let chunk_off = (idx * 4096) as u64;
            chunk[chunk_off as usize..chunk_off as usize + raw.len()].copy_from_slice(&raw);
            let key = format!("layers.{idx}.weight");
            comp_tensors.push(Tensor {
                key: key.clone(),
                dtype: Dtype::F32,
                shape: vec![16],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: chunk_off,
                    length: raw.len() as u64,
                }),
            });
            // Place in reverse order to also verify sorting before disjoint slice splitting.
            let reg_off = ((5 - idx) * 256) as u64;
            bound_tensors.push(BoundTensor {
                key,
                logical_dtype: "BF16".into(),
                logical_shape: vec![16],
                lane: QuantLane::Bf16,
                stored_bytes: 32,
                logical_bytes: 32,
                parts: vec![BoundPart {
                    role: "convert_bf16".into(),
                    dtype: "BF16".into(),
                    shape: vec![16],
                    region_offset: reg_off,
                    length: 32,
                    chunk: 0,
                    chunk_offset: chunk_off,
                }],
            });
        }

        let obj = store.put_bytes(&chunk).unwrap();
        let comp = Component {
            name: "unet".into(),
            class: ClassRef::new("test", "1", "ParallelPack"),
            config: Config::default(),
            tensors: comp_tensors,
            assets: BTreeMap::new(),
            ..Default::default()
        };
        let header = Header::new(vec![obj], None, vec![comp], Metadata::new()).unwrap();
        let header_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint_by_digest(&header_ref.sha256).unwrap();

        let layout = BlockRegionLayout {
            name: "parallel_conv".into(),
            kind: BlockGroupKind::StreamedBlock,
            aligned_bytes: 6 * 256,
            raw_stored_bytes: 6 * 32,
            logical_bytes: 6 * 32,
            dominant_lane: QuantLane::Bf16,
            tensors: bound_tensors,
        };

        let mut seq_dst = vec![0u8; 6 * 256];
        let mut par_dst = vec![0u8; 6 * 256];
        let seq_bytes =
            pack_checkpoint_region_bytes_with_workers(&ck, "unet", &layout, &mut seq_dst, 1)
                .unwrap();
        let par_bytes =
            pack_checkpoint_region_bytes_with_workers(&ck, "unet", &layout, &mut par_dst, 4)
                .unwrap();
        assert_eq!(seq_bytes, 6 * 64);
        assert_eq!(par_bytes, seq_bytes);
        assert_eq!(par_dst, seq_dst);
    }

    #[test]
    fn permute_channels_last_conv_weight_bytes_handles_5d_4d_and_noop_shapes() {
        // 5D channels-last [O=2, Kt=2, Kh=2, Kw=2, I=3] -> channels-first [O=2, I=3, Kt=2, Kh=2, Kw=2]
        let src_5d = [2u64, 2, 2, 2, 3];
        let dst_5d = [2u64, 3, 2, 2, 2];
        assert!(is_channels_last_conv_perm(&src_5d, &dst_5d));
        let mut raw_bf16 = Vec::new();
        for o in 0u16..2 {
            for k in 0u16..8 {
                for i in 0u16..3 {
                    let tag = (o << 12) | (i << 8) | k;
                    raw_bf16.extend_from_slice(&tag.to_le_bytes());
                }
            }
        }
        let permuted = permute_channels_last_conv_weight_bytes(raw_bf16, &src_5d, &dst_5d, 2);
        let mut idx = 0usize;
        for o in 0u16..2 {
            for i in 0u16..3 {
                for k in 0u16..8 {
                    let got = u16::from_le_bytes([permuted[idx], permuted[idx + 1]]);
                    assert_eq!(got, (o << 12) | (i << 8) | k);
                    idx += 2;
                }
            }
        }

        // 4D channels-last [O=2, Kh=3, Kw=3, I=4] -> channels-first [O=2, I=4, Kh=3, Kw=3] (F32)
        let src_4d = [2u64, 3, 3, 4];
        let dst_4d = [2u64, 4, 3, 3];
        assert!(is_channels_last_conv_perm(&src_4d, &dst_4d));
        let mut raw_f32 = Vec::new();
        for o in 0u32..2 {
            for k in 0u32..9 {
                for i in 0u32..4 {
                    let val = (o * 100 + i * 10 + k) as f32;
                    raw_f32.extend_from_slice(&val.to_le_bytes());
                }
            }
        }
        let permuted_4d = permute_channels_last_conv_weight_bytes(raw_f32, &src_4d, &dst_4d, 4);
        let mut idx4 = 0usize;
        for o in 0u32..2 {
            for i in 0u32..4 {
                for k in 0u32..9 {
                    let got = f32::from_le_bytes(permuted_4d[idx4..idx4 + 4].try_into().unwrap());
                    assert_eq!(got, (o * 100 + i * 10 + k) as f32);
                    idx4 += 4;
                }
            }
        }

        // 1x1x1 [O=4, 1, 1, 1, I=4] -> [O=4, I=4, 1, 1, 1] is byte-identical (fast no-op).
        let src_1x1 = [4u64, 1, 1, 1, 4];
        let dst_1x1 = [4u64, 4, 1, 1, 1];
        assert!(is_channels_last_conv_perm(&src_1x1, &dst_1x1));
        let data_1x1: Vec<u8> = (0u8..32).collect();
        assert_eq!(
            permute_channels_last_conv_weight_bytes(data_1x1.clone(), &src_1x1, &dst_1x1, 2),
            data_1x1
        );

        // Identical shapes and rank-2 matrices must not permute.
        assert!(!is_channels_last_conv_perm(&dst_5d, &dst_5d));
        assert!(!is_channels_last_conv_perm(&[16, 32], &[16, 32]));
    }

    #[test]
    fn missing_tensorfs_chunk_surfaces_component_tensor_region_and_object_hash() {
        let dir = tempfile::tempdir().unwrap();
        let store = tensorfs::store::Store::open(dir.path()).unwrap();

        let present_chunk = vec![0u8; 4096];
        let present_obj = store.put_bytes(&present_chunk).unwrap();
        // Absent chunk digest — never written into the local store.
        let missing_sha = "3764057e9d42925dcc58097f7e564fadc5fbb1c7123ad92d097a4e310092b93a";
        let missing_obj = ObjectRef {
            sha256: missing_sha.to_owned(),
            length: 8192,
        };

        let comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("test", "1", "MissingChunkTest"),
            config: Config::default(),
            tensors: vec![
                Tensor {
                    key: "layers.0.norm.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![16],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: 32,
                    }),
                },
                Tensor {
                    key: "layers.0.attention.to_q.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![16],
                    body: Body::Data(Location {
                        chunk: 1,
                        offset: 0,
                        length: 32,
                    }),
                },
                Tensor {
                    key: "layers.0.attention.to_k.weight".into(),
                    dtype: Dtype::F32,
                    shape: vec![16],
                    body: Body::Data(Location {
                        chunk: 1,
                        offset: 4096,
                        length: 64,
                    }),
                },
            ],
            assets: BTreeMap::new(),
            ..Default::default()
        };
        let header = Header::new(
            vec![present_obj, missing_obj],
            None,
            vec![comp],
            Metadata::new(),
        )
        .unwrap();
        let header_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint_by_digest(&header_ref.sha256).unwrap();

        // 1. Direct-copy path (`read_targets_host`) must identify the exact tensor on missing chunk 1.
        let direct_layout = BlockRegionLayout {
            name: "block_0".into(),
            kind: BlockGroupKind::StreamedBlock,
            aligned_bytes: 512,
            raw_stored_bytes: 64,
            logical_bytes: 64,
            dominant_lane: QuantLane::Bf16,
            tensors: vec![
                BoundTensor {
                    key: "layers.0.norm.weight".into(),
                    logical_dtype: "BF16".into(),
                    logical_shape: vec![16],
                    lane: QuantLane::Bf16,
                    stored_bytes: 32,
                    logical_bytes: 32,
                    parts: vec![BoundPart {
                        role: String::new(),
                        dtype: "BF16".into(),
                        shape: vec![16],
                        region_offset: 0,
                        length: 32,
                        chunk: 0,
                        chunk_offset: 0,
                    }],
                },
                BoundTensor {
                    key: "layers.0.attention.to_q.weight".into(),
                    logical_dtype: "BF16".into(),
                    logical_shape: vec![16],
                    lane: QuantLane::Bf16,
                    stored_bytes: 32,
                    logical_bytes: 32,
                    parts: vec![BoundPart {
                        role: String::new(),
                        dtype: "BF16".into(),
                        shape: vec![16],
                        region_offset: 256,
                        length: 32,
                        chunk: 1,
                        chunk_offset: 0,
                    }],
                },
            ],
        };
        let mut dst = vec![0u8; 512];
        let direct_err =
            pack_checkpoint_region_bytes_with_workers(&ck, "transformer", &direct_layout, &mut dst, 1)
                .unwrap_err()
                .to_string();
        assert!(direct_err.contains("transformer"), "{direct_err}");
        assert!(
            direct_err.contains("layers.0.attention.to_q.weight"),
            "{direct_err}"
        );
        assert!(direct_err.contains("block_0"), "{direct_err}");
        assert!(direct_err.contains(missing_sha), "{direct_err}");
        assert!(direct_err.contains("not downloaded locally"), "{direct_err}");
        assert!(
            direct_err.contains(&header_ref.sha256[..12]),
            "{direct_err}"
        );

        // 2. Converted-tensor path (`checkpoint.read`) must also report component + tensor + hash.
        let conv_layout = BlockRegionLayout {
            name: "block_0_conv".into(),
            kind: BlockGroupKind::StreamedBlock,
            aligned_bytes: 256,
            raw_stored_bytes: 32,
            logical_bytes: 32,
            dominant_lane: QuantLane::Bf16,
            tensors: vec![BoundTensor {
                key: "layers.0.attention.to_k.weight".into(),
                logical_dtype: "BF16".into(),
                logical_shape: vec![16],
                lane: QuantLane::Bf16,
                stored_bytes: 32,
                logical_bytes: 32,
                parts: vec![BoundPart {
                    role: "convert_bf16".into(),
                    dtype: "BF16".into(),
                    shape: vec![16],
                    region_offset: 0,
                    length: 32,
                    chunk: 1,
                    chunk_offset: 4096,
                }],
            }],
        };
        let mut conv_dst = vec![0u8; 256];
        let conv_err =
            pack_checkpoint_region_bytes_with_workers(&ck, "transformer", &conv_layout, &mut conv_dst, 1)
                .unwrap_err()
                .to_string();
        assert!(conv_err.contains("transformer"), "{conv_err}");
        assert!(
            conv_err.contains("layers.0.attention.to_k.weight"),
            "{conv_err}"
        );
        assert!(conv_err.contains("block_0_conv"), "{conv_err}");
        assert!(conv_err.contains(missing_sha), "{conv_err}");
        assert!(conv_err.contains("not downloaded locally"), "{conv_err}");
    }

    #[test]
    fn direct_chunk_plan_matches_packed_bytes_across_window_sizes_and_falls_back_on_transforms() {
        use tensorfs::format::{ClassRef, Component, Config, Dtype, Encoding, Metadata, Part, Tensor, Value};
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();

        // Build a two-chunk block checkpoint with a cross-chunk spanning tensor and an encoded
        // `int8.convrot` tensor (`weight` + `scale`).
        let c0: Vec<u8> = (0u32..12_288).map(|i| ((i * 7 + 5) % 251) as u8).collect();
        let c1: Vec<u8> = (0u32..16_384).map(|i| ((i * 13 + 17) % 241) as u8).collect();
        let o0 = store.put_bytes(&c0).unwrap();
        let o1 = store.put_bytes(&c1).unwrap();

        let mut enc_params = BTreeMap::new();
        enc_params.insert("rotation".into(), Value::Str("kron_regular_h4".into()));
        enc_params.insert("rotation_size".into(), Value::Int(256));
        let comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("test", "1", "DirectPlan"),
            config: Config::default(),
            tensors: vec![
                Tensor {
                    key: "blocks.0.norm.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![512],
                    body: Body::Data(Location { chunk: 0, offset: 0, length: 1024 }),
                },
                // Cross-chunk spanning tensor: last 4096 bytes of c0 + first 2048 bytes of c1.
                Tensor {
                    key: "blocks.0.attn.qkv.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![3072],
                    body: Body::Data(Location { chunk: 0, offset: 8192, length: 6144 }),
                },
                Tensor {
                    key: "blocks.0.attn.out.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![64, 64],
                    body: Body::Encoded {
                        encoding: Encoding { scheme: "int8.convrot".into(), params: enc_params },
                        parts: vec![
                            Part {
                                role: "weight".into(),
                                dtype: Dtype::I8,
                                shape: vec![64, 64],
                                chunk: 1,
                                offset: 4096,
                                length: 4096,
                            },
                            Part {
                                role: "scale".into(),
                                dtype: Dtype::F32,
                                shape: vec![64],
                                chunk: 1,
                                offset: 8192,
                                length: 256,
                            },
                        ],
                    },
                },
            ],
            assets: BTreeMap::new(),
            ..Default::default()
        };
        let header = Header::new(vec![o0, o1], None, vec![comp], Metadata::new()).unwrap();
        let header_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint(&header_ref).unwrap();

        // Build a transform-free region layout (plain BF16 + native int8.convrot parts).
        let layout = pack_region(
            "blocks.0",
            BlockGroupKind::StreamedBlock,
            vec![
                BoundTensor {
                    key: "blocks.0.norm.weight".into(),
                    logical_dtype: "bf16".into(),
                    logical_shape: vec![512],
                    lane: QuantLane::Bf16,
                    stored_bytes: 1024,
                    logical_bytes: 1024,
                    parts: vec![BoundPart {
                        role: String::new(),
                        dtype: "bf16".into(),
                        shape: vec![512],
                        region_offset: 0,
                        length: 1024,
                        chunk: 0,
                        chunk_offset: 0,
                    }],
                },
                BoundTensor {
                    key: "blocks.0.attn.qkv.weight".into(),
                    logical_dtype: "bf16".into(),
                    logical_shape: vec![3072],
                    lane: QuantLane::Bf16,
                    stored_bytes: 6144,
                    logical_bytes: 6144,
                    parts: vec![BoundPart {
                        role: String::new(),
                        dtype: "bf16".into(),
                        shape: vec![3072],
                        region_offset: 0,
                        length: 6144,
                        chunk: 0,
                        chunk_offset: 8192,
                    }],
                },
                BoundTensor {
                    key: "blocks.0.attn.out.weight".into(),
                    logical_dtype: "bf16".into(),
                    logical_shape: vec![64, 64],
                    lane: QuantLane::Int8ConvRot,
                    stored_bytes: 4096 + 256,
                    logical_bytes: 64 * 64 * 2,
                    parts: vec![
                        BoundPart {
                            role: "weight".into(),
                            dtype: "i8".into(),
                            shape: vec![64, 64],
                            region_offset: 0,
                            length: 4096,
                            chunk: 1,
                            chunk_offset: 4096,
                        },
                        BoundPart {
                            role: "scale".into(),
                            dtype: "f32".into(),
                            shape: vec![64],
                            region_offset: 0,
                            length: 256,
                            chunk: 1,
                            chunk_offset: 8192,
                        },
                    ],
                },
            ],
        );
        let alloc_len = (layout.aligned_bytes as usize).max(256);

        // Reference bytes produced by the existing PackedHostRegion packer.
        let mut expected = vec![0u8; alloc_len];
        pack_checkpoint_region_bytes(&ck, "transformer", &layout, &mut expected).unwrap();

        // DirectChunkPlan must activate (Some) and pass chunk-presence check.
        let plan = DirectChunkPlan::try_from_layout(ck.header(), &layout, alloc_len)
            .unwrap()
            .expect("transform-free region must use direct chunk streaming fast path");
        assert_eq!(plan.unique_chunk_count(), 2);
        plan.validate_chunks_present(&ck, "transformer", "blocks.0")
            .unwrap();

        // Test streaming across multiple window sizes (including tiny odd windows that split
        // mid-span and across alignment padding gaps!) and assert 100% bit-exact parity.
        for window_size in [333usize, 1024, 4096, alloc_len] {
            let mut streamed = vec![0xAAu8; alloc_len];
            let mut open_files = BTreeMap::new();
            let mut off = 0usize;
            while off < alloc_len {
                let n = (alloc_len - off).min(window_size);
                plan.fill_window(
                    &ck,
                    "transformer",
                    "blocks.0",
                    &mut open_files,
                    off,
                    &mut streamed[off..off + n],
                )
                .unwrap();
                off += n;
            }
            assert_eq!(
                streamed, expected,
                "direct chunk streaming mismatch at window_size={window_size}"
            );
        }

        // Transformed layouts (`decoded_bf16`, `convert_bf16`, `convert_f32`) must return `Ok(None)`
        // so `CheckpointRegionSource` falls back cleanly to `PackedHostRegion`.
        for role in ["decoded_bf16", "convert_bf16", "convert_f32"] {
            let mut transformed = layout.clone();
            transformed.tensors[0].parts[0].role = role.to_owned();
            let maybe_plan =
                DirectChunkPlan::try_from_layout(ck.header(), &transformed, alloc_len).unwrap();
            assert!(
                maybe_plan.is_none(),
                "role {role:?} must fall back to PackedHostRegion"
            );
        }
    }

    #[test]
    fn direct_chunk_plan_with_small_converted_patches_matches_packed_bytes_across_window_sizes() {
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype as TfDtype, Location, Tensor as TfTensor,
        };
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::open(dir.path()).expect("open store");

        // Chunk 0: 256 F32 norm weights (1024 B) + raw BF16 linear weights (4096 B) + 128 BF16 scales (256 B)
        let mut c0 = Vec::new();
        for i in 0..256usize {
            let v = (i as f32 - 128.0) * 0.125;
            c0.extend_from_slice(&v.to_le_bytes());
        }
        let norm_len = c0.len() as u64; // 1024 B F32 -> 512 B BF16
        c0.resize(4096, 0);
        let raw_off = c0.len() as u64;
        for i in 0..4096usize {
            c0.push(((i * 37 + 13) & 0xff) as u8);
        }
        c0.resize(12288, 0);
        let scale_off = c0.len() as u64;
        for i in 0..128usize {
            let bits = (0x3F80u16).wrapping_add((i as u16) & 0x3F);
            c0.extend_from_slice(&bits.to_le_bytes());
        }
        let scale_src_len = 256u64; // 128 BF16 -> 512 B F32
        let obj0 = store.put_bytes(&c0).expect("put c0");

        let comp = Component {
            name: "transformer".into(),
            class: ClassRef::default(),
            config: Config::default(),
            tensors: vec![
                TfTensor {
                    key: "blocks.0.norm1.weight".into(),
                    dtype: TfDtype::F32,
                    shape: vec![256],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: norm_len,
                    }),
                },
                TfTensor {
                    key: "blocks.0.attn.to_q.weight".into(),
                    dtype: TfDtype::BF16,
                    shape: vec![2048],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: raw_off,
                        length: 4096,
                    }),
                },
                TfTensor {
                    key: "blocks.0.scale1".into(),
                    dtype: TfDtype::BF16,
                    shape: vec![128],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: scale_off,
                        length: scale_src_len,
                    }),
                },
            ],
            ..Component::default()
        };
        let hdr = Header::new(vec![obj0], None, vec![comp], Default::default()).unwrap();
        let hdr_ref = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint(&hdr_ref).unwrap();

        let layout = pack_region(
            "blocks.0",
            BlockGroupKind::StreamedBlock,
            vec![
                BoundTensor {
                    key: "blocks.0.norm1.weight".into(),
                    logical_dtype: "bf16".into(),
                    logical_shape: vec![256],
                    lane: QuantLane::Bf16,
                    stored_bytes: 512,
                    logical_bytes: 512,
                    parts: vec![BoundPart {
                        role: "convert_bf16".into(),
                        dtype: "bf16".into(),
                        shape: vec![256],
                        region_offset: 0,
                        length: 512,
                        chunk: 0,
                        chunk_offset: 0,
                    }],
                },
                BoundTensor {
                    key: "blocks.0.attn.to_q.weight".into(),
                    logical_dtype: "bf16".into(),
                    logical_shape: vec![2048],
                    lane: QuantLane::Bf16,
                    stored_bytes: 4096,
                    logical_bytes: 4096,
                    parts: vec![BoundPart {
                        role: String::new(),
                        dtype: "bf16".into(),
                        shape: vec![2048],
                        region_offset: 0,
                        length: 4096,
                        chunk: 0,
                        chunk_offset: raw_off,
                    }],
                },
                BoundTensor {
                    key: "blocks.0.scale1".into(),
                    logical_dtype: "f32".into(),
                    logical_shape: vec![128],
                    lane: QuantLane::Bf16,
                    stored_bytes: 512,
                    logical_bytes: 512,
                    parts: vec![BoundPart {
                        role: "convert_f32".into(),
                        dtype: "f32".into(),
                        shape: vec![128],
                        region_offset: 0,
                        length: 512,
                        chunk: 0,
                        chunk_offset: scale_off,
                    }],
                },
            ],
        );
        let alloc_len = (layout.aligned_bytes as usize).max(256);

        let mut expected = vec![0u8; alloc_len];
        pack_checkpoint_region_bytes(&ck, "transformer", &layout, &mut expected).unwrap();

        let (plan, patch_read) =
            DirectChunkPlan::try_from_checkpoint_layout(&ck, "transformer", &layout, alloc_len)
                .unwrap()
                .expect("mixed layout with small converted norms/scales must use DirectChunkPlan");
        assert_eq!(plan.patches.len(), 2);
        assert_eq!(patch_read, norm_len + scale_src_len);
        assert_eq!(plan.total_data_bytes, 512 + 4096 + 512);
        plan.validate_chunks_present(&ck, "transformer", "blocks.0")
            .unwrap();

        // Stream across tiny/odd/full windows (including windows overlapping ONLY a patch,
        // splitting mid-patch, and crossing alignment gaps) and assert bit-exact parity.
        for window_size in [17usize, 256, 333, 1024, alloc_len] {
            let mut streamed = vec![0xA5u8; alloc_len];
            let mut open_files = BTreeMap::new();
            let mut off = 0usize;
            while off < alloc_len {
                let n = (alloc_len - off).min(window_size);
                plan.fill_window(
                    &ck,
                    "transformer",
                    "blocks.0",
                    &mut open_files,
                    off,
                    &mut streamed[off..off + n],
                )
                .unwrap();
                off += n;
            }
            assert_eq!(
                streamed, expected,
                "patched direct chunk streaming mismatch at window_size={window_size}"
            );
        }

        // Regions containing ONLY converted tensors (zero direct-copy spans) fall back to PackedHostRegion.
        let converted_only = pack_region(
            "converted_only",
            BlockGroupKind::PinnedShared,
            vec![layout.tensors[0].clone()],
        );
        let conv_alloc = (converted_only.aligned_bytes as usize).max(256);
        assert!(
            DirectChunkPlan::try_from_checkpoint_layout(
                &ck,
                "transformer",
                &converted_only,
                conv_alloc,
            )
            .unwrap()
            .is_none(),
            "converted-only layout with zero direct spans must fall back to PackedHostRegion"
        );
    }

    #[test]
    fn direct_chunk_plan_parallel_pread_large_window_matches_packed_bytes() {
        use tensorfs::format::{Body, ClassRef, Component, Config, Dtype as TfDtype, Location, Tensor as TfTensor};
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::open(dir.path()).expect("open store");
        let mib = 1usize << 20;

        // Build two large chunks (~10 MiB + ~8 MiB = 18 MiB) so `fill_window` exercises the
        // parallel `pread` fan-out path (`>= 8 MiB`), including inter-span zero padding!
        let mut c0 = vec![0u8; 10 * mib];
        for (i, b) in c0.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(31) ^ (i >> 9)) & 0xff) as u8;
        }
        let mut c1 = vec![0u8; 8 * mib];
        for (i, b) in c1.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(17).wrapping_add(0x5A) ^ (i >> 7)) & 0xff) as u8;
        }
        let obj0 = store.put_bytes(&c0).expect("put c0");
        let obj1 = store.put_bytes(&c1).expect("put c1");

        let comp = Component {
            name: "transformer".into(),
            class: ClassRef::default(),
            config: Config::default(),
            tensors: vec![
                TfTensor {
                    key: "blocks.0.w0".into(),
                    dtype: TfDtype::U8,
                    shape: vec![c0.len() as u64],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: c0.len() as u64,
                    }),
                },
                TfTensor {
                    key: "blocks.0.w1".into(),
                    dtype: TfDtype::U8,
                    shape: vec![c1.len() as u64],
                    body: Body::Data(Location {
                        chunk: 1,
                        offset: 0,
                        length: c1.len() as u64,
                    }),
                },
            ],
            ..Component::default()
        };
        let hdr = Header::new(vec![obj0, obj1], None, vec![comp], Default::default()).unwrap();
        let hdr_ref = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint(&hdr_ref).unwrap();

        // Place w0 at offset 0 and w1 after a 4 KiB alignment padding gap, plus a 1 KiB trailing gap.
        let gap = 4096usize;
        let w1_off = c0.len() + gap;
        let alloc_len = w1_off + c1.len() + 1024;
        let layout = BlockRegionLayout {
            name: "blocks.0".into(),
            kind: BlockGroupKind::StreamedBlock,
            logical_bytes: (c0.len() + c1.len()) as u64,
            aligned_bytes: alloc_len as u64,
            raw_stored_bytes: (c0.len() + c1.len()) as u64,
            dominant_lane: QuantLane::Bf16,
            tensors: vec![
                BoundTensor {
                    key: "blocks.0.w0".into(),
                    logical_dtype: "u8".into(),
                    logical_shape: vec![c0.len() as u64],
                    lane: QuantLane::Bf16,
                    stored_bytes: c0.len() as u64,
                    logical_bytes: c0.len() as u64,
                    parts: vec![BoundPart {
                        role: String::new(),
                        dtype: "u8".into(),
                        shape: vec![c0.len() as u64],
                        region_offset: 0,
                        length: c0.len() as u64,
                        chunk: 0,
                        chunk_offset: 0,
                    }],
                },
                BoundTensor {
                    key: "blocks.0.w1".into(),
                    logical_dtype: "u8".into(),
                    logical_shape: vec![c1.len() as u64],
                    lane: QuantLane::Bf16,
                    stored_bytes: c1.len() as u64,
                    logical_bytes: c1.len() as u64,
                    parts: vec![BoundPart {
                        role: String::new(),
                        dtype: "u8".into(),
                        shape: vec![c1.len() as u64],
                        region_offset: w1_off as u64,
                        length: c1.len() as u64,
                        chunk: 1,
                        chunk_offset: 0,
                    }],
                },
            ],
        };

        let plan = DirectChunkPlan::try_from_layout(ck.header(), &layout, alloc_len)
            .unwrap()
            .expect("must use direct chunk plan");

        let mut dst = vec![0xEEu8; alloc_len];
        let mut open_files = BTreeMap::new();
        plan.fill_window(&ck, "transformer", "blocks.0", &mut open_files, 0, &mut dst)
            .unwrap();
        assert_eq!(&dst[..c0.len()], c0.as_slice());
        assert!(dst[c0.len()..w1_off].iter().all(|&b| b == 0), "inter-span gap must be zeroed");
        assert_eq!(&dst[w1_off..w1_off + c1.len()], c1.as_slice());
        assert!(dst[w1_off + c1.len()..].iter().all(|&b| b == 0), "trailing gap must be zeroed");
    }

    #[test]
    fn shared_chunk_sha_deduplicates_host_ram_across_two_distinct_checkpoints() {
        use tensorfs::format::{ClassRef, Component, Config};
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::open(dir.path()).expect("open store");
        let shared_payload = vec![0x3Cu8; 4096];
        let unique_a = vec![0x11u8; 4096];
        let unique_b = vec![0x22u8; 4096];

        let shared_chunk = store.put_bytes(&shared_payload).expect("put shared");
        let chunk_a = store.put_bytes(&unique_a).expect("put unique_a");
        let chunk_b = store.put_bytes(&unique_b).expect("put unique_b");

        let make_ck = |unique_chunk: tensorfs::format::ObjectRef| {
            let header = Header::new(
                vec![shared_chunk.clone(), unique_chunk],
                None,
                vec![Component {
                    name: "transformer".into(),
                    class: ClassRef::new("cozy", "0", "strassen"),
                    config: Config::new(),
                    tensors: vec![
                        Tensor {
                            key: "block.0.weight".into(),
                            dtype: Dtype::BF16,
                            shape: vec![2048],
                            body: Body::Data(Location {
                                chunk: 0,
                                offset: 0,
                                length: 4096,
                            }),
                        },
                        Tensor {
                            key: "block.1.weight".into(),
                            dtype: Dtype::BF16,
                            shape: vec![2048],
                            body: Body::Data(Location {
                                chunk: 1,
                                offset: 0,
                                length: 4096,
                            }),
                        },
                    ],
                    assets: BTreeMap::new(),
                    config_file: None,
                }],
                BTreeMap::new(),
            )
            .expect("header");
            let href = store
                .put_bytes(&header.to_cbor().expect("cbor"))
                .expect("put header");
            store.checkpoint(&href).expect("open checkpoint")
        };

        let ck_a = make_ck(chunk_a);
        let ck_b = make_ck(chunk_b);

        let block_layout = |name: &str, key: &str, chunk_idx: u64| BlockRegionLayout {
            name: name.into(),
            kind: BlockGroupKind::StreamedBlock,
            aligned_bytes: 4096,
            raw_stored_bytes: 4096,
            logical_bytes: 4096,
            dominant_lane: QuantLane::Bf16,
            tensors: vec![BoundTensor {
                key: key.into(),
                logical_dtype: "BF16".into(),
                logical_shape: vec![2048],
                lane: QuantLane::Bf16,
                stored_bytes: 4096,
                logical_bytes: 4096,
                parts: vec![BoundPart {
                    role: String::new(),
                    dtype: "BF16".into(),
                    shape: vec![2048],
                    region_offset: 0,
                    length: 4096,
                    chunk: chunk_idx,
                    chunk_offset: 0,
                }],
            }],
        };

        let shared_layout = block_layout("block_0", "block.0.weight", 0);
        let unique_layout = block_layout("block_1", "block.1.weight", 1);

        // Shared block produces identical chunk SHA-256 across both distinct checkpoints!
        let sha_a0 =
            compute_region_content_sha256(&ck_a, "transformer", &shared_layout, 4096).expect("sha a0");
        let sha_b0 =
            compute_region_content_sha256(&ck_b, "transformer", &shared_layout, 4096).expect("sha b0");
        assert_eq!(sha_a0, sha_b0);
        // 1-to-1 single-chunk fast path returns the exact TensorFS chunk SHA-256.
        assert_eq!(
            Some(sha_a0),
            parse_chunk_sha256(&shared_chunk.sha256),
            "1-to-1 block must key directly by TensorFS chunk SHA-256"
        );

        // Unique block produces distinct chunk SHA-256 across the two checkpoints.
        let sha_a1 =
            compute_region_content_sha256(&ck_a, "transformer", &unique_layout, 4096).expect("sha a1");
        let sha_b1 =
            compute_region_content_sha256(&ck_b, "transformer", &unique_layout, 4096).expect("sha b1");
        assert_ne!(sha_a1, sha_b1);

        // Pre-pack Model A's shared block, then Model B's shared block -> shares 1 host allocation!
        let (slab_a, read_a, dedup_a) =
            prepack_checkpoint_region_host_bytes(&ck_a, "transformer", &shared_layout)
                .expect("pack A");
        let (slab_b, read_b, dedup_b) =
            prepack_checkpoint_region_host_bytes(&ck_b, "transformer", &shared_layout)
                .expect("pack B");
        assert!(!dedup_a);
        assert!(dedup_b, "Model B must deduplicate Model A's shared chunk in host RAM");
        assert_eq!(read_a, 4096);
        assert_eq!(read_b, 0, "Model B must perform 0 disk reads on deduplicated chunk");
        assert!(Arc::ptr_eq(&slab_a, &slab_b));
        assert_eq!(Arc::strong_count(&slab_a), 2);
        assert_eq!(slab_b.data().as_ref(), shared_payload.as_slice());

        // Dropping Model A's slab keeps Model B's slab valid!
        drop(slab_a);
        assert_eq!(Arc::strong_count(&slab_b), 1);
        assert_eq!(slab_b.data().as_ref(), shared_payload.as_slice());
        drop(slab_b);
    }

    #[test]
    fn transformed_roles_differing_scales_and_fallback_keys_never_collide_across_checkpoints() {
        use tensorfs::format::{ClassRef, Component, Config, Encoding, Part};
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::open(dir.path()).expect("open store");
        let raw_weights = vec![0x42u8; 256];
        let scale_a = vec![0x01u8; 32];
        let scale_b = vec![0x02u8; 32];

        let raw_chunk = store.put_bytes(&raw_weights).expect("put raw");
        let scale_chunk_a = store.put_bytes(&scale_a).expect("put scale a");
        let scale_chunk_b = store.put_bytes(&scale_b).expect("put scale b");

        // 1. Two encoded checkpoints sharing the EXACT same weight chunk (`chunk: 0`) but with
        //    DIFFERENT scale chunks (`chunk: 1`): `decoded_bf16` must NOT take the 1-to-1 raw
        //    chunk fast path and must produce DISTINCT content SHA-256s!
        let make_encoded_ck = |scale_chunk: tensorfs::format::ObjectRef| {
            let header = Header::new(
                vec![raw_chunk.clone(), scale_chunk],
                None,
                vec![Component {
                    name: "transformer".into(),
                    class: ClassRef::new("cozy", "0", "strassen"),
                    config: Config::new(),
                    tensors: vec![Tensor {
                        key: "w.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![16, 16],
                        body: Body::Encoded {
                            encoding: Encoding {
                                scheme: "fp8.rowwise".into(),
                                params: BTreeMap::new(),
                            },
                            parts: vec![
                                Part {
                                    role: "weight".into(),
                                    dtype: Dtype::F8_E4M3,
                                    shape: vec![16, 16],
                                    chunk: 0,
                                    offset: 0,
                                    length: 256,
                                },
                                Part {
                                    role: "scale".into(),
                                    dtype: Dtype::F32,
                                    shape: vec![8],
                                    chunk: 1,
                                    offset: 0,
                                    length: 32,
                                },
                            ],
                        },
                    }],
                    assets: BTreeMap::new(),
                    config_file: None,
                }],
                BTreeMap::new(),
            )
            .expect("header");
            let href = store
                .put_bytes(&header.to_cbor().expect("cbor"))
                .expect("put header");
            store.checkpoint(&href).expect("open")
        };

        let ck_enc_a = make_encoded_ck(scale_chunk_a);
        let ck_enc_b = make_encoded_ck(scale_chunk_b);

        let decoded_layout = BlockRegionLayout {
            name: "block_0".into(),
            kind: BlockGroupKind::StreamedBlock,
            aligned_bytes: 256,
            raw_stored_bytes: 256,
            logical_bytes: 512,
            dominant_lane: QuantLane::Bf16,
            tensors: vec![BoundTensor {
                key: "w.weight".into(),
                logical_dtype: "BF16".into(),
                logical_shape: vec![16, 16],
                lane: QuantLane::Bf16,
                stored_bytes: 256,
                logical_bytes: 512,
                parts: vec![BoundPart {
                    role: "decoded_bf16".into(),
                    dtype: "BF16".into(),
                    shape: vec![16, 16],
                    region_offset: 0,
                    length: 256,
                    chunk: 0,
                    chunk_offset: 0,
                }],
            }],
        };

        let sha_enc_a = compute_region_content_sha256(&ck_enc_a, "transformer", &decoded_layout, 256)
            .expect("encoded sha A");
        let sha_enc_b = compute_region_content_sha256(&ck_enc_b, "transformer", &decoded_layout, 256)
            .expect("encoded sha B");
        let raw_chunk_sha = parse_chunk_sha256(&raw_chunk.sha256).unwrap();
        assert_ne!(sha_enc_a, raw_chunk_sha, "decoded_bf16 must NOT alias raw chunk SHA");
        assert_ne!(
            sha_enc_a, sha_enc_b,
            "decoded_bf16 checkpoints with differing scale chunks must NEVER collide"
        );

        // 2. `convert_f32` over the same raw bytes with different source dtypes (F16 vs BF16) must
        //    NOT alias raw chunk SHA and must NOT collide with each other!
        let make_plain_ck = |src_dtype: Dtype| {
            let header = Header::new(
                vec![raw_chunk.clone()],
                None,
                vec![Component {
                    name: "transformer".into(),
                    class: ClassRef::new("cozy", "0", "strassen"),
                    config: Config::new(),
                    tensors: vec![Tensor {
                        key: "norm.weight".into(),
                        dtype: src_dtype,
                        shape: vec![128],
                        body: Body::Data(Location {
                            chunk: 0,
                            offset: 0,
                            length: 256,
                        }),
                    }],
                    assets: BTreeMap::new(),
                    config_file: None,
                }],
                BTreeMap::new(),
            )
            .expect("header");
            let href = store
                .put_bytes(&header.to_cbor().expect("cbor"))
                .expect("put header");
            store.checkpoint(&href).expect("open")
        };

        let ck_f16 = make_plain_ck(Dtype::F16);
        let ck_bf16 = make_plain_ck(Dtype::BF16);
        let convert_f32_layout = BlockRegionLayout {
            name: "norm".into(),
            kind: BlockGroupKind::PinnedShared,
            aligned_bytes: 256,
            raw_stored_bytes: 256,
            logical_bytes: 512,
            dominant_lane: QuantLane::Bf16,
            tensors: vec![BoundTensor {
                key: "norm.weight".into(),
                logical_dtype: "F32".into(),
                logical_shape: vec![128],
                lane: QuantLane::Bf16,
                stored_bytes: 256,
                logical_bytes: 512,
                parts: vec![BoundPart {
                    role: "convert_f32".into(),
                    dtype: "F32".into(),
                    shape: vec![128],
                    region_offset: 0,
                    length: 256,
                    chunk: 0,
                    chunk_offset: 0,
                }],
            }],
        };
        let sha_f16 =
            compute_region_content_sha256(&ck_f16, "transformer", &convert_f32_layout, 256)
                .expect("f16 sha");
        let sha_bf16 =
            compute_region_content_sha256(&ck_bf16, "transformer", &convert_f32_layout, 256)
                .expect("bf16 sha");
        assert_ne!(sha_f16, raw_chunk_sha, "convert_f32 must NOT alias raw chunk SHA");
        assert_ne!(
            sha_f16, sha_bf16,
            "convert_f32 with different source dtypes must NEVER collide"
        );

        // 3. Fallback keys (`fallback_region_host_key`) include `checkpoint.id().sha256` so two
        //    distinct checkpoints with identical layout names NEVER collide when content SHA is None.
        let fb_a = fallback_region_host_key(&ck_enc_a, "transformer", &decoded_layout, 256);
        let fb_b = fallback_region_host_key(&ck_enc_b, "transformer", &decoded_layout, 256);
        assert_ne!(
            fb_a, fb_b,
            "fallback host pool keys must be scoped by checkpoint.id().sha256"
        );
    }

    #[test]
    fn windows_seek_read_exact_loop_handles_short_reads_interrupts_and_eof() {
        let backing: Vec<u8> = (0u8..32).collect();
        let mut out = [0u8; 10];
        let mut calls = 0usize;
        read_exact_at_loop(5, &mut out, |chunk, off| {
            calls += 1;
            if calls == 2 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::Interrupted,
                    "retry",
                ));
            }
            let start = off as usize;
            let take = chunk.len().min(3).min(backing.len().saturating_sub(start));
            chunk[..take].copy_from_slice(&backing[start..start + take]);
            Ok(take)
        })
        .expect("short-read + Interrupted sequence must complete");
        assert_eq!(&out, &backing[5..15]);

        let mut short_out = [0u8; 10];
        let err = read_exact_at_loop(28, &mut short_out, |chunk, off| {
            let start = off as usize;
            let take = chunk.len().min(backing.len().saturating_sub(start));
            chunk[..take].copy_from_slice(&backing[start..start + take]);
            Ok(take)
        })
        .expect_err("truncated read must return UnexpectedEof");
        assert_eq!(err.kind(), std::io::ErrorKind::UnexpectedEof);
    }

    #[test]
    fn default_pinned_host_budget_respects_tier_caps_and_env_override() {
        let gib = 1024u64 * 1024 * 1024;
        // Low-RAM hosts (< 32 GiB): min(70% of RAM, total - 4 GiB OS floor)
        // 8 GiB host -> min(5.6 GiB, 4 GiB) = 4 GiB (4 GiB OS floor dominates safely)
        assert_eq!(
            compute_default_pinned_host_budget_bytes(Some(8 * gib), None),
            (4 * gib) as usize
        );
        // 16 GiB host -> min(11.2 GiB, 12 GiB) = 11.2 GiB (preserves 4.8 GiB for OS)
        assert_eq!(
            compute_default_pinned_host_budget_bytes(Some(16 * gib), None),
            ((16 * gib as u128 * 70) / 100) as usize
        );
        // >= 32 GiB hosts: min(70% of RAM, total - 8 GiB OS floor)
        // 32 GiB host -> min(22.4 GiB, 24 GiB) = 22.4 GiB (fits H3 hoisted 19.3 GB streamed DiT!)
        assert_eq!(
            compute_default_pinned_host_budget_bytes(Some(32 * gib), None),
            ((32 * gib as u128 * 70) / 100) as usize
        );
        // 64 GiB host -> min(44.8 GiB, 56 GiB) = 44.8 GiB (was 20 GiB; keeps 19.2 GiB for OS)
        assert_eq!(
            compute_default_pinned_host_budget_bytes(Some(64 * gib), None),
            ((64 * gib as u128 * 70) / 100) as usize
        );
        // 128 GiB host -> min(89.6 GiB, 120 GiB) = 89.6 GiB
        assert_eq!(
            compute_default_pinned_host_budget_bytes(Some(128 * gib), None),
            ((128 * gib as u128 * 70) / 100) as usize
        );
        // 256 GiB host -> min(179.2 GiB, 248 GiB) = 179.2 GiB
        assert_eq!(
            compute_default_pinned_host_budget_bytes(Some(256 * gib), None),
            ((256 * gib as u128 * 70) / 100) as usize
        );
        // Tiny 4 GiB host -> 4 GiB - 4 GiB floor = 0 B (never OOMs)
        assert_eq!(compute_default_pinned_host_budget_bytes(Some(4 * gib), None), 0);
        // Unknown host RAM -> conservative 12 GiB fallback
        assert_eq!(
            compute_default_pinned_host_budget_bytes(None, None),
            FALLBACK_DEFAULT_PINNED_HOST_BUDGET_BYTES
        );
        // Explicit override (including 0 to disable pinned caching)
        assert_eq!(
            compute_default_pinned_host_budget_bytes(Some(128 * gib), Some("2048")),
            2048 * 1024 * 1024
        );
        assert_eq!(
            compute_default_pinned_host_budget_bytes(Some(128 * gib), Some("0")),
            0
        );
        // Unparseable string falls back to measured-RAM formula
        assert_eq!(
            compute_default_pinned_host_budget_bytes(Some(32 * gib), Some("not-a-number")),
            ((32 * gib as u128 * 70) / 100) as usize
        );
        // Linux `/proc/meminfo` parser sanity
        let sample = "MemTotal:       65536000 kB\nMemFree:        123456 kB\n";
        assert_eq!(
            parse_proc_meminfo_total_bytes(sample),
            Some(65_536_000u64 * 1024)
        );
    }

    #[test]
    fn host_admission_safety_floor_honors_admission_without_double_floor() {
        let gib = 1024u64 * 1024 * 1024;
        let mib = 1024usize * 1024;
        let budget = GlobalPinnedHostBudget::with_limit(20 * gib as usize);

        assert_eq!(PINNED_HOST_SAFETY_FLOOR_BYTES, 0);

        // Exactly bytes + floor -> allowed!
        let exact = (512 * mib as u64 + PINNED_HOST_SAFETY_FLOOR_BYTES) as i64;
        assert!(host_admission_allows_pin(exact, 512 * mib));
        let res = budget
            .try_reserve_admitted(512 * mib, exact)
            .expect("exact admission floor must be admitted");
        assert_eq!(budget.used_bytes(), 512 * mib);
        drop(res);
        assert_eq!(budget.used_bytes(), 0);

        // 1 byte below bytes + floor -> refused without mutating budget!
        assert!(!host_admission_allows_pin(exact - 1, 512 * mib));
        assert!(budget.try_reserve_admitted(512 * mib, exact - 1).is_none());
        assert_eq!(budget.used_bytes(), 0);

        // Negative or zero admission -> refused!
        assert!(!host_admission_allows_pin(0, 4096));
        assert!(!host_admission_allows_pin(-1024, 4096));
        assert!(budget.try_reserve_admitted(4096, -1).is_none());

        // Unreadable / unbounded (`i64::MAX`) -> allowed (bounded by GlobalPinnedHostBudget)!
        assert!(host_admission_allows_pin(i64::MAX, 512 * mib));
    }

    #[test]
    fn direct_fill_promotion_skips_cold_full_resident_and_promotes_refill_or_streaming() {
        // Cold load (fill 0) on FullResident pins 0 bytes.
        assert!(!should_promote_direct_fill(0, false));
        // Second+ fill (refill after eviction/demotion) always promotes.
        assert!(should_promote_direct_fill(1, false));
        assert!(should_promote_direct_fill(5, false));
        // Active streaming (`!= FullResident`) promotes on first fill.
        assert!(should_promote_direct_fill(0, true));
        assert!(should_promote_direct_fill(1, true));
    }

    #[test]
    fn pinned_slab_registry_evicts_lru_back_to_direct_and_credits_budget() {
        let mib = 1024usize * 1024;
        let budget = GlobalPinnedHostBudget::with_limit(20 * mib);
        let reg = PinnedSlabRegistry::new();

        // Simulate 3 DirectChunkSource pinned slots holding RAII budget reservations.
        let slot_a = Arc::new(EvictablePinnedSlot::<Arc<PinnedHostReservation>>::new(
            "model_a:dit".into(),
            4 * mib,
        ));
        let slot_b = Arc::new(EvictablePinnedSlot::<Arc<PinnedHostReservation>>::new(
            "model_b:dit".into(),
            6 * mib,
        ));
        let slot_c = Arc::new(EvictablePinnedSlot::<Arc<PinnedHostReservation>>::new(
            "model_c:dit".into(),
            5 * mib,
        ));
        reg.register(Arc::downgrade(&slot_a) as Weak<dyn EvictablePinnedEntry>);
        reg.register(Arc::downgrade(&slot_b) as Weak<dyn EvictablePinnedEntry>);
        reg.register(Arc::downgrade(&slot_c) as Weak<dyn EvictablePinnedEntry>);

        slot_a.set(Arc::new(budget.try_reserve(4 * mib).unwrap()));
        slot_b.set(Arc::new(budget.try_reserve(6 * mib).unwrap()));
        slot_c.set(Arc::new(budget.try_reserve(5 * mib).unwrap()));
        assert_eq!(reg.total_pinned_bytes(), 15 * mib);
        assert_eq!(budget.used_bytes(), 15 * mib);

        // Touch `slot_a` so LRU order becomes: `slot_b` (oldest) -> `slot_c` -> `slot_a` (newest).
        assert!(slot_a.get_and_touch().is_some());

        // Evict at least 5 MiB while protecting `model_b`: skips `slot_b`, evicts `slot_c` (5 MiB)!
        let freed = reg.evict_to_fit(5 * mib, Some("model_b"));
        assert_eq!(freed, 5 * mib);
        assert!(!slot_c.is_present(), "slot_c must be evicted cleanly back to DirectChunkSource");
        assert!(slot_b.is_present(), "excluded model_b must remain pinned");
        assert!(slot_a.is_present(), "recently touched model_a must remain pinned");
        assert_eq!(budget.used_bytes(), 10 * mib);

        // Evict at least 1 MiB without exclusion: evicts `slot_b` (oldest remaining, 6 MiB).
        let freed2 = reg.evict_to_fit(mib, None);
        assert_eq!(freed2, 6 * mib);
        assert!(!slot_b.is_present());
        assert!(slot_a.is_present());
        assert_eq!(budget.used_bytes(), 4 * mib);

        // Evict all remaining drops `slot_a` and credits budget back to 0.
        let freed3 = reg.evict_all(None);
        assert_eq!(freed3, 4 * mib);
        assert!(!slot_a.is_present());
        assert_eq!(reg.total_pinned_bytes(), 0);
        assert_eq!(budget.used_bytes(), 0);
    }

    #[test]
    fn distinct_per_model_owner_tag_allows_model_b_to_evict_model_a_denoise_slabs() {
        let mib = 1024usize * 1024;
        let budget = GlobalPinnedHostBudget::with_limit(20 * mib);
        let reg = PinnedSlabRegistry::new();

        // Both models use identical varena set_name `"denoise"` and component `"transformer"`,
        // differentiated by checkpoint SHA via `direct_pinned_owner_tag`.
        let owner_a = direct_pinned_owner_tag("aaaa1111", "transformer", "denoise");
        let owner_b = direct_pinned_owner_tag("bbbb2222", "transformer", "denoise");

        let slot_a = Arc::new(EvictablePinnedSlot::<Arc<PinnedHostReservation>>::new(
            owner_a.clone(),
            6 * mib,
        ));
        let slot_b = Arc::new(EvictablePinnedSlot::<Arc<PinnedHostReservation>>::new(
            owner_b.clone(),
            6 * mib,
        ));
        reg.register(Arc::downgrade(&slot_a) as Weak<dyn EvictablePinnedEntry>);
        reg.register(Arc::downgrade(&slot_b) as Weak<dyn EvictablePinnedEntry>);

        slot_a.set(Arc::new(budget.try_reserve(6 * mib).unwrap()));
        slot_b.set(Arc::new(budget.try_reserve(6 * mib).unwrap()));

        // Model B excludes its own `owner_b` -> Model A's `"denoise"` slab IS evicted cleanly,
        // while Model B's own `"denoise"` slab stays protected!
        let freed = reg.evict_to_fit(6 * mib, Some(&owner_b));
        assert_eq!(freed, 6 * mib);
        assert!(!slot_a.is_present(), "Model A denoise slab must be evicted by Model B");
        assert!(slot_b.is_present(), "Model B own denoise slab must remain protected");

        // Checkpoint-SHA prefix exclusion (`"bbbb2222"`, as used by `cozy-runtime`) protects
        // Model B's `"{sha}:transformer:denoise"` slabs while allowing other checkpoints to evict.
        assert_eq!(reg.evict_to_fit_excluding_any(6 * mib, &["bbbb2222"]), 0);
        assert!(slot_b.is_present());
        assert_eq!(reg.evict_to_fit_excluding_any(6 * mib, &["cccc3333"]), 6 * mib);
        assert!(!slot_b.is_present());
        assert_eq!(budget.used_bytes(), 0);
    }

    #[test]
    fn evict_matching_owners_excluding_drops_failed_owner_and_preserves_siblings() {
        let mib = 1024usize * 1024;
        let (budget, reg) = (GlobalPinnedHostBudget::with_limit(20 * mib), PinnedSlabRegistry::new());
        let mk = |sha: &str, bytes: usize| {
            let s = Arc::new(EvictablePinnedSlot::<Arc<PinnedHostReservation>>::new(direct_pinned_owner_tag(sha, "transformer", "denoise"), bytes));
            reg.register(Arc::downgrade(&s) as Weak<dyn EvictablePinnedEntry>);
            s.set(Arc::new(budget.try_reserve(bytes).unwrap()));
            s
        };
        let (slot_failed, slot_sibling) = (mk("aaaa1111", 6 * mib), mk("bbbb2222", 5 * mib));
        assert_eq!(reg.evict_matching_owners_excluding(&["aaaa1111"], &["bbbb2222"]), 6 * mib);
        assert!(!slot_failed.is_present() && slot_sibling.is_present() && budget.used_bytes() == 5 * mib);
        assert_eq!(reg.evict_matching_owners_excluding(&["bbbb2222"], &["bbbb2222"]), 0);
        assert!(slot_sibling.is_present());
    }

    #[test]
    fn shared_arc_slab_eviction_reports_zero_freed_until_final_reference_drops() {
        let mib = 1024usize * 1024;
        let budget = GlobalPinnedHostBudget::with_limit(20 * mib);
        let reg = PinnedSlabRegistry::new();

        // Shared deduplicated slab (or in-flight `RetainedAsyncFill`) referenced by two slots.
        let shared_res = Arc::new(budget.try_reserve(5 * mib).unwrap());
        let unique_res = Arc::new(budget.try_reserve(4 * mib).unwrap());

        let slot_shared_1 = Arc::new(EvictablePinnedSlot::<Arc<PinnedHostReservation>>::new(
            "ckpt_1:dit:denoise".into(),
            5 * mib,
        ));
        let slot_shared_2 = Arc::new(EvictablePinnedSlot::<Arc<PinnedHostReservation>>::new(
            "ckpt_2:dit:denoise".into(),
            5 * mib,
        ));
        let slot_unique = Arc::new(EvictablePinnedSlot::<Arc<PinnedHostReservation>>::new(
            "ckpt_3:dit:denoise".into(),
            4 * mib,
        ));
        reg.register(Arc::downgrade(&slot_shared_1) as Weak<dyn EvictablePinnedEntry>);
        reg.register(Arc::downgrade(&slot_shared_2) as Weak<dyn EvictablePinnedEntry>);
        reg.register(Arc::downgrade(&slot_unique) as Weak<dyn EvictablePinnedEntry>);

        slot_shared_1.set(Arc::clone(&shared_res));
        slot_shared_2.set(Arc::clone(&shared_res));
        slot_unique.set(unique_res);
        // Drop local extra clone so strong_count == 2 (shared across slot_shared_1 & slot_shared_2).
        drop(shared_res);
        assert_eq!(budget.used_bytes(), 9 * mib);

        // Request 4 MiB freed while protecting `ckpt_2`:
        // 1. `slot_shared_1` is oldest, gets cleared, but `slot_shared_2` still holds the Arc ->
        //    reports **0** freed bytes (no phantom credit!), so evictor continues!
        // 2. `slot_unique` is evicted next and actually frees 4 MiB -> loop stops with exact 4 MiB!
        let freed = reg.evict_to_fit(4 * mib, Some("ckpt_2"));
        assert_eq!(freed, 4 * mib);
        assert!(!slot_shared_1.is_present());
        assert!(slot_shared_2.is_present());
        assert!(!slot_unique.is_present());
        assert_eq!(budget.used_bytes(), 5 * mib);

        // Now evicting `slot_shared_2` drops the FINAL reference and reports exact 5 MiB freed!
        let freed2 = reg.evict_to_fit(5 * mib, None);
        assert_eq!(freed2, 5 * mib);
        assert!(!slot_shared_2.is_present());
        assert_eq!(budget.used_bytes(), 0);
    }

    #[test]
    fn global_pinned_host_budget_enforces_across_loaders_and_credits_back_on_drop() {
        let mib = 1024usize * 1024;
        let budget = GlobalPinnedHostBudget::with_limit(10 * mib);

        // Simulate 3 independent WeightLoaders sharing one process-wide pinned host budget.
        let loader_a_1 = budget
            .try_reserve(4 * mib)
            .expect("loader A block 1 fits (4/10 MiB)");
        let loader_b_1 = budget
            .try_reserve(4 * mib)
            .expect("loader B block 1 fits (8/10 MiB)");
        assert_eq!(budget.used_bytes(), 8 * mib);
        assert_eq!(budget.remaining_bytes(), 2 * mib);

        // Loader C requesting 3 MiB MUST fall back (`None`) instead of overshooting 10 MiB!
        assert!(
            budget.try_reserve(3 * mib).is_none(),
            "cross-loader pinned reservation must refuse overshoot"
        );
        assert_eq!(budget.used_bytes(), 8 * mib);

        // Loader C requesting 2 MiB fits right up to the exact cap.
        let loader_c_1 = budget
            .try_reserve(2 * mib)
            .expect("loader C exact-cap block fits (10/10 MiB)");
        assert_eq!(budget.used_bytes(), 10 * mib);
        assert_eq!(budget.remaining_bytes(), 0);
        assert!(budget.try_reserve(1).is_none());

        // Zero-byte reservations always succeed without altering used_bytes.
        let zero = budget.try_reserve(0).expect("zero reservation succeeds");
        assert_eq!(zero.bytes(), 0);
        drop(zero);
        assert_eq!(budget.used_bytes(), 10 * mib);

        // Dropping loader A's reservation credits back exact 4 MiB immediately.
        drop(loader_a_1);
        assert_eq!(budget.used_bytes(), 6 * mib);
        assert_eq!(budget.remaining_bytes(), 4 * mib);

        // Loader C's 3 MiB request now succeeds cleanly!
        let loader_c_2 = budget
            .try_reserve(3 * mib)
            .expect("after drop credit-back, 3 MiB fits (9/10 MiB)");
        assert_eq!(budget.used_bytes(), 9 * mib);

        // Dropping all remaining reservations returns used_bytes to exactly 0.
        drop(loader_b_1);
        drop(loader_c_1);
        drop(loader_c_2);
        assert_eq!(budget.used_bytes(), 0);
        assert_eq!(budget.remaining_bytes(), 10 * mib);
    }

    #[test]
    fn global_pinned_host_budget_concurrent_threads_never_exceed_limit() {
        let cap = 16usize * 1024;
        let budget = GlobalPinnedHostBudget::with_limit(cap);
        let peak_seen = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::new();
        for _ in 0..8 {
            let b = Arc::clone(&budget);
            let peak = Arc::clone(&peak_seen);
            handles.push(std::thread::spawn(move || {
                let mut held = Vec::new();
                for _ in 0..64 {
                    if let Some(res) = b.try_reserve(1024) {
                        let used = b.used_bytes();
                        assert!(used <= cap, "concurrent reservation exceeded cap: {used} > {cap}");
                        peak.fetch_max(used, Ordering::Relaxed);
                        held.push(res);
                    } else if let Some(oldest) = held.pop() {
                        drop(oldest);
                    }
                }
                drop(held);
            }));
        }
        for h in handles {
            h.join().expect("worker thread panicked");
        }
        assert_eq!(budget.used_bytes(), 0, "all reservations must credit back to 0");
        assert!(peak_seen.load(Ordering::Relaxed) <= cap);
    }

    #[test]
    fn shared_pinned_host_weight_cache_reuses_across_gpus_and_survives_drop() {
        let mib = 1024usize * 1024;
        let budget = GlobalPinnedHostBudget::with_limit(32 * mib);
        let cache = SharedPinnedHostWeightCache::<Arc<PinnedHostReservation>>::new();

        let key = SharedPinnedRegionKey::new("sha256:ckpt_a", "transformer", "blocks.0", 8 * mib);
        let sha_0: ChunkSha256 = [0x11; 32];
        let owner_a = direct_pinned_owner_tag("sha256:ckpt_a", "transformer", "denoise");

        // GPU 0 binds `blocks.0` and populates a portable pinned host slab (e.g. D2H capture).
        let gpu0_slot = cache.get_or_create_slot(key.clone(), Some(sha_0), owner_a.clone());
        assert!(!gpu0_slot.is_present());
        gpu0_slot.set(Arc::new(budget.try_reserve(8 * mib).unwrap()));
        assert_eq!(budget.used_bytes(), 8 * mib);
        assert_eq!(cache.stats().populated_slabs, 1);
        assert_eq!(cache.stats().cached_bytes, 8 * mib);

        // GPU 0 unloads/drops its `BoundBlockRegion`: pinned slab MUST remain cached in host RAM!
        drop(gpu0_slot);
        assert_eq!(budget.used_bytes(), 8 * mib);
        assert_eq!(cache.stats().populated_slabs, 1);

        // GPU 1 loads the same checkpoint region: gets an instant hit reusing the exact same slab
        // with 0 extra host RAM allocated!
        let gpu1_slot = cache.get_or_create_slot(key.clone(), Some(sha_0), owner_a);
        assert!(gpu1_slot.is_present());
        let hit = gpu1_slot.get_and_touch().expect("GPU 1 must hit GPU 0's cached slab");
        assert_eq!(hit.bytes(), 8 * mib);
        assert_eq!(budget.used_bytes(), 8 * mib);
        assert!(cache.stats().hits >= 1);

        // Distinct checkpoint sharing identical immutable `content_sha` deduplicates to ONE slot!
        let key_b = SharedPinnedRegionKey::new("sha256:ckpt_b", "transformer", "blocks.0", 8 * mib);
        let owner_b = direct_pinned_owner_tag("sha256:ckpt_b", "transformer", "denoise");
        let ckpt_b_hit = cache
            .get(&key_b, Some(sha_0))
            .expect("content_sha lookup must hit across checkpoints");
        assert!(Arc::ptr_eq(&hit, &ckpt_b_hit));
        assert_eq!(cache.stats().content_dedup_hits, 1);

        let ckpt_b_slot = cache.get_or_create_slot(key_b, Some(sha_0), owner_b);
        assert!(Arc::ptr_eq(&gpu1_slot, &ckpt_b_slot));
        assert_eq!(cache.stats().populated_slabs, 1, "shared content_sha must count ONCE");
        assert_eq!(cache.stats().cached_bytes, 8 * mib);

        // Protecting `sha256:ckpt_b` MUST also protect the deduplicated slot shared with `ckpt_a`!
        drop(hit);
        drop(ckpt_b_hit);
        assert_eq!(cache.evict_lru_to_fit(8 * mib, &["sha256:ckpt_b"]), 0);
        assert_eq!(budget.used_bytes(), 8 * mib);

        // Unprotected eviction frees exact 8 MiB and credits budget back to 0.
        drop(gpu1_slot);
        drop(ckpt_b_slot);
        assert_eq!(cache.evict_lru_to_fit(8 * mib, &[]), 8 * mib);
        assert_eq!(budget.used_bytes(), 0);
        assert_eq!(cache.stats().populated_slabs, 0);
        assert_eq!(cache.stats().tracked_keys, 0, "unreferenced empty entries must be pruned");
    }

    #[test]
    fn shared_pinned_host_weight_cache_evicts_lru_under_host_admission_pressure() {
        let mib = 1024usize * 1024;
        let budget = GlobalPinnedHostBudget::with_limit(32 * mib);
        let registry = Arc::new(PinnedSlabRegistry::new());
        let cache =
            SharedPinnedHostWeightCache::<Arc<PinnedHostReservation>>::with_registry(Arc::clone(
                &registry,
            ));

        let k1 = SharedPinnedRegionKey::new("ckpt_1", "dit", "b0", 6 * mib);
        let k2 = SharedPinnedRegionKey::new("ckpt_2", "dit", "b0", 6 * mib);
        let k3 = SharedPinnedRegionKey::new("ckpt_3", "dit", "b0", 6 * mib);

        cache.insert(
            k1.clone(),
            None,
            direct_pinned_owner_tag("ckpt_1", "dit", "denoise"),
            Arc::new(budget.try_reserve(6 * mib).unwrap()),
        );
        cache.insert(
            k2.clone(),
            None,
            direct_pinned_owner_tag("ckpt_2", "dit", "denoise"),
            Arc::new(budget.try_reserve(6 * mib).unwrap()),
        );
        cache.insert(
            k3.clone(),
            None,
            direct_pinned_owner_tag("ckpt_3", "dit", "denoise"),
            Arc::new(budget.try_reserve(6 * mib).unwrap()),
        );
        assert_eq!(registry.total_pinned_bytes(), 18 * mib);

        // Touch `k1` so LRU order becomes: `k2` (oldest) -> `k3` -> `k1` (newest).
        assert!(cache.get(&k1, None).is_some());

        // Host admission only has 2 MiB headroom while incoming model `ckpt_3` needs 6 MiB
        // (shortfall = 4 MiB): `try_admit_or_evict` evicts oldest unprotected `k2` (6 MiB >= 4 MiB)
        // while keeping `k3` (excluded) and `k1` (most recently used) intact!
        assert!(cache.try_admit_or_evict(6 * mib, (2 * mib) as i64, &["ckpt_3"]));
        assert!(cache.get(&k2, None).is_none(), "oldest slab k2 must be evicted");
        assert!(cache.get(&k3, None).is_some(), "excluded slab k3 must remain cached");
        assert!(cache.get(&k1, None).is_some(), "MRU slab k1 must remain cached");
        assert_eq!(budget.used_bytes(), 12 * mib);
        assert_eq!(cache.stats().evictions, 1);
        assert_eq!(cache.stats().evicted_bytes, (6 * mib) as u64);

        // Clear releases remaining 12 MiB cleanly.
        assert_eq!(cache.clear(), 12 * mib);
        assert_eq!(budget.used_bytes(), 0);
        assert_eq!(registry.total_pinned_bytes(), 0);
    }

    #[test]
    fn ggml_repack_keeps_blocks_verbatim_reserves_512_elem_tail_and_dit_refuses_ggml() {
        use cozytensors::{Encoding, GgmlQuant, Part, Tensor};

        // 1. Community GGUF diffusion checkpoints remain refused on Strassen's DiT lane resolver.
        for &quant in GgmlQuant::ALL {
            let cols = 512u64;
            let blocks = cols / quant.block_size();
            let len = 4 * blocks * quant.struct_bytes();
            let tensor = Tensor {
                key: format!("blocks.0.attn.to_q.weight.{}", quant.scheme_name()),
                dtype: Dtype::BF16,
                shape: vec![4, cols],
                body: Body::Encoded {
                    encoding: Encoding::ggml(quant),
                    parts: vec![Part {
                        role: "blocks".into(),
                        dtype: Dtype::U8,
                        shape: vec![4, blocks, quant.struct_bytes()],
                        chunk: 0,
                        offset: 0,
                        length: len,
                    }],
                },
            };
            let err = quant_lane_from_tensor(&tensor).unwrap_err();
            assert!(
                err.to_string().contains("not a Strassen DiT lane"),
                "diffusion DiT path must keep GGML out until owner rules, got: {err}"
            );
        }

        // 2. `repack_for_execution` keeps GGML `blocks` tensors verbatim (never decoding to BF16)
        //    and `pack_region` reserves the exact 512-element zeroed row tail (`510 B` for q8_0
        //    at ne0=544, where varena's 256 B alignment alone would leave an insufficient gap).
        let q8_len = 4 * 17 * 34; // 2312 B; tail = (512 - 32)/32 * 34 = 510 B -> end 2822 -> align 3072
        let ggml_tensor = BoundTensor {
            key: "blk.0.ffn_down.weight".into(),
            logical_dtype: "f16".into(),
            logical_shape: vec![4, 544],
            lane: QuantLane::Bf16,
            stored_bytes: q8_len,
            logical_bytes: 4 * 544 * 2,
            parts: vec![BoundPart {
                role: "blocks".into(),
                dtype: "U8".into(),
                shape: vec![4, 17, 34],
                region_offset: 0,
                length: q8_len,
                chunk: 3,
                chunk_offset: 4096,
            }],
        };
        let neighbor_norm = BoundTensor {
            key: "blk.0.ffn_norm.weight".into(),
            logical_dtype: "f32".into(),
            logical_shape: vec![544],
            lane: QuantLane::Bf16,
            stored_bytes: 544 * 4,
            logical_bytes: 544 * 4,
            parts: vec![BoundPart {
                role: String::new(),
                dtype: "F32".into(),
                shape: vec![544],
                region_offset: 0,
                length: 544 * 4,
                chunk: 3,
                chunk_offset: 8192,
            }],
        };
        let block = pack_region(
            "blk.0",
            BlockGroupKind::StreamedBlock,
            vec![ggml_tensor.clone(), neighbor_norm],
        );
        // Gap between ggml tensor end (2312) and neighbor start MUST be >= 510 B!
        let ggml_end = block.tensors[0].parts[0].region_offset + block.tensors[0].parts[0].length;
        let neighbor_start = block.tensors[1].parts[0].region_offset;
        assert!(
            neighbor_start - ggml_end >= 510,
            "expected >= 510 B zeroed tail gap, got {}",
            neighbor_start - ggml_end
        );
        assert_eq!(neighbor_start, align_up_256(q8_len + 510));

        let resolved = ResolvedModelWeights {
            component: "model".into(),
            dominant_lane: QuantLane::Bf16,
            total_tensors: 2,
            total_stored_bytes: block.raw_stored_bytes,
            total_logical_bytes: block.logical_bytes,
            pinned: pack_region("pinned", BlockGroupKind::PinnedShared, vec![]),
            blocks: vec![block],
        };
        for allow_int8 in [false, true] {
            let repacked = resolved.repack_for_execution(allow_int8);
            let t0 = &repacked.blocks[0].tensors[0];
            assert_eq!(t0.parts.len(), 1);
            assert_eq!(t0.parts[0].role, "blocks", "repack_for_execution must keep GGML verbatim");
            assert_eq!(t0.parts[0].length, q8_len);
            assert_eq!(t0.parts[0].chunk, 3);
            assert_eq!(t0.parts[0].chunk_offset, 4096);
            assert_eq!(
                repacked.blocks[0].tensors[1].parts[0].region_offset,
                align_up_256(q8_len + 510)
            );
        }
    }

    #[test]
    fn metadata_content_sha256_requires_zero_chunk_payload_files_on_disk() {
        use tensorfs::format::{ClassRef, Component, Config};
        use tensorfs::store::Store;

        // Build a checkpoint whose header references a 16 MiB chunk SHA-256 WITHOUT ever writing
        // the 16 MiB payload file to disk — proves `compute_region_content_sha256` keys purely
        // from TensorFS header chunk digests with ZERO payload disk I/O!
        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::open(dir.path()).expect("open store");
        let absent_sha = "1234567890abcdef1234567890abcdef1234567890abcdef1234567890abcdef";
        let chunk_ref = ObjectRef {
            sha256: absent_sha.to_owned(),
            length: 16 * 1024 * 1024,
        };
        let comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("cozy", "0", "strassen"),
            config: Config::new(),
            tensors: vec![
                Tensor {
                    key: "block.0.q.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![2048, 2048],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: 8 * 1024 * 1024,
                    }),
                },
                Tensor {
                    key: "block.0.k.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![2048, 2048],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 8 * 1024 * 1024,
                        length: 8 * 1024 * 1024,
                    }),
                },
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        let header = Header::new(vec![chunk_ref], None, vec![comp], Metadata::new()).unwrap();
        let href = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint(&href).unwrap();

        let layout = pack_region(
            "block_0",
            BlockGroupKind::StreamedBlock,
            vec![
                BoundTensor {
                    key: "block.0.q.weight".into(),
                    logical_dtype: "bf16".into(),
                    logical_shape: vec![2048, 2048],
                    lane: QuantLane::Bf16,
                    stored_bytes: 8 * 1024 * 1024,
                    logical_bytes: 8 * 1024 * 1024,
                    parts: vec![BoundPart {
                        role: String::new(),
                        dtype: "bf16".into(),
                        shape: vec![2048, 2048],
                        region_offset: 0,
                        length: 8 * 1024 * 1024,
                        chunk: 0,
                        chunk_offset: 0,
                    }],
                },
                BoundTensor {
                    key: "block.0.k.weight".into(),
                    logical_dtype: "bf16".into(),
                    logical_shape: vec![2048, 2048],
                    lane: QuantLane::Bf16,
                    stored_bytes: 8 * 1024 * 1024,
                    logical_bytes: 8 * 1024 * 1024,
                    parts: vec![BoundPart {
                        role: String::new(),
                        dtype: "bf16".into(),
                        shape: vec![2048, 2048],
                        region_offset: 0,
                        length: 8 * 1024 * 1024,
                        chunk: 0,
                        chunk_offset: 8 * 1024 * 1024,
                    }],
                },
            ],
        );
        let alloc_len = layout.aligned_bytes as usize;
        let sha1 = compute_region_content_sha256(&ck, "transformer", &layout, alloc_len)
            .expect("metadata SHA-256 must succeed without chunk payload file on disk");
        let sha2 = compute_region_content_sha256(&ck, "transformer", &layout, alloc_len)
            .expect("metadata SHA-256 must be deterministic");
        assert_eq!(sha1, sha2);

        // `DirectChunkPlan::try_from_checkpoint_layout` ALSO builds purely from metadata with
        // 0 disk bytes read for untransformed regions!
        let (plan, patch_read) =
            DirectChunkPlan::try_from_checkpoint_layout(&ck, "transformer", &layout, alloc_len)
                .expect("plan build must not read absent payload chunk")
                .expect("untransformed region must produce DirectChunkPlan");
        assert_eq!(patch_read, 0);
        assert_eq!(plan.total_data_bytes, 16 * 1024 * 1024);
    }

    #[test]
    fn direct_fill_on_pass_never_blocks_step1_and_promotes_only_refills() {
        // Cold first load (`prev_fills == 0`): ALWAYS false across all PinClasses & streaming_hint
        // so Step 1 streams via pre-allocated ping-pong staging with ZERO per-block cuMemHostAlloc!
        for class in [
            varena::PinClass::Evictable,
            varena::PinClass::StreamTail,
            varena::PinClass::LoopPrefix,
        ] {
            assert!(!should_promote_direct_fill_on_pass(0, false, class));
            assert!(!should_promote_direct_fill_on_pass(0, true, class));
            // Actual refill (`prev_fills >= 1`) always promotes to SharedPinnedHostWeightCache!
            assert!(should_promote_direct_fill_on_pass(1, false, class));
            assert!(should_promote_direct_fill_on_pass(1, true, class));
        }
    }

    #[test]
    fn prefetch_pipeline_parallel_bounce_streaming_and_pinned_cache_reuse_across_cancel() {
        use tensorfs::format::{ClassRef, Component, Config};
        use tensorfs::store::Store;

        #[derive(Clone)]
        struct TestCachedBytes(Arc<Vec<u8>>);
        impl PinnedBackingPayload for TestCachedBytes {
            fn is_sole_owner(&self) -> bool {
                Arc::strong_count(&self.0) == 1
            }
            fn drop_and_measure_freed(self, _expected: usize) -> usize {
                match Arc::try_unwrap(self.0) {
                    Ok(v) => v.len(),
                    Err(_) => 0,
                }
            }
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let store = Store::open(dir.path()).expect("open store");
        let block_bytes = 5 * 1024 * 1024usize; // 5 MiB (> 4 MiB parallel threshold!)

        let mut expected_blocks: Vec<Vec<u8>> = Vec::new();
        let mut obj_refs = Vec::new();
        let mut tensors = Vec::new();
        for b in 0..4usize {
            let data: Vec<u8> = (0..block_bytes)
                .map(|i| ((i.wrapping_mul(19 + b * 7) ^ (b * 53)) & 0xff) as u8)
                .collect();
            obj_refs.push(store.put_bytes(&data).unwrap());
            tensors.push(Tensor {
                key: format!("blocks.{b}.weight"),
                dtype: Dtype::U8,
                shape: vec![block_bytes as u64],
                body: Body::Data(Location {
                    chunk: b as u64,
                    offset: 0,
                    length: block_bytes as u64,
                }),
            });
            expected_blocks.push(data);
        }
        let comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("cozy", "0", "strassen"),
            config: Config::new(),
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        };
        let header = Header::new(obj_refs, None, vec![comp], Metadata::new()).unwrap();
        let href = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint(&href).unwrap();

        // Build 4 PrefetchItems: 2 StreamTail + 2 LoopPrefix (submitted out of priority order
        // to prove `PrefetchPipeline` prioritizes `LoopPrefix` ahead of `StreamTail`!).
        let mut items = Vec::new();
        for b in 0..4usize {
            let layout = pack_region(
                &format!("block_{b}"),
                BlockGroupKind::StreamedBlock,
                vec![BoundTensor {
                    key: format!("blocks.{b}.weight"),
                    logical_dtype: "u8".into(),
                    logical_shape: vec![block_bytes as u64],
                    lane: QuantLane::Bf16,
                    stored_bytes: block_bytes as u64,
                    logical_bytes: block_bytes as u64,
                    parts: vec![BoundPart {
                        role: String::new(),
                        dtype: "u8".into(),
                        shape: vec![block_bytes as u64],
                        region_offset: 0,
                        length: block_bytes as u64,
                        chunk: b as u64,
                        chunk_offset: 0,
                    }],
                }],
            );
            let alloc_len = layout.aligned_bytes as usize;
            let plan = DirectChunkPlan::try_from_layout(ck.header(), &layout, alloc_len)
                .unwrap()
                .unwrap();
            let sha = compute_region_content_sha256(&ck, "transformer", &layout, alloc_len);
            let pin_class = if b >= 2 {
                varena::PinClass::LoopPrefix
            } else {
                varena::PinClass::StreamTail
            };
            items.push(PrefetchItem {
                name: format!("block_{b}"),
                plan,
                pin_class,
                shared_key: SharedPinnedRegionKey::new(
                    &ck.id().sha256,
                    "transformer",
                    format!("block_{b}"),
                    alloc_len,
                ),
                content_sha: sha,
                owner_tag: direct_pinned_owner_tag(&ck.id().sha256, "transformer", "denoise"),
            });
        }

        let cache = SharedPinnedHostWeightCache::<TestCachedBytes>::new();
        let cancel_a = AtomicBool::new(false);
        let cfg = PrefetchPipelineConfig {
            io_workers: 3,
            ring_slots: 4,
            vram_margin_bytes: 0,
        };

        // Request A: streams cold from disk through `PageableBouncePool` + bounded ring, caches
        // populated slabs into `SharedPinnedHostWeightCache`, then cancels after receiving the
        // first 2 (`LoopPrefix`) blocks!
        let mut seen_order_a = Vec::new();
        let stats_a = PrefetchPipeline::run_with_cache(
            cfg,
            &ck,
            "transformer",
            &items,
            Some(&cache),
            |v| v.0.as_slice(),
            &cancel_a,
            |item, bytes| {
                let idx: usize = item.name.strip_prefix("block_").unwrap().parse().unwrap();
                assert_eq!(bytes, expected_blocks[idx].as_slice());
                cache.insert(
                    item.shared_key.clone(),
                    item.content_sha,
                    item.owner_tag.clone(),
                    TestCachedBytes(Arc::new(bytes.to_vec())),
                );
                seen_order_a.push(idx);
                if seen_order_a.len() == 2 {
                    cancel_a.store(true, Ordering::Release);
                }
                Ok(true)
            },
        )
        .unwrap();
        assert_eq!(
            seen_order_a,
            vec![2, 3],
            "LoopPrefix blocks (2, 3) must be delivered BEFORE StreamTail blocks (0, 1)"
        );
        assert_eq!(stats_a.regions_completed, 2);
        assert!(global_pageable_bounce_pool().pooled_count() >= 1);

        // Request A cancelled -> cached slabs remain intact (Owner decision 2026-12-21)!
        assert_eq!(cache.stats().populated_slabs, 2);

        // Request B runs all 4 blocks:
        // - Blocks 2 & 3 hit `SharedPinnedHostWeightCache` with 0 disk bytes read!
        // - Blocks 0 & 1 stream from disk via parallel pageable-bounce `pread`!
        let cancel_b = AtomicBool::new(false);
        let mut seen_order_b = Vec::new();
        let stats_b = PrefetchPipeline::run_with_cache(
            cfg,
            &ck,
            "transformer",
            &items,
            Some(&cache),
            |v| v.0.as_slice(),
            &cancel_b,
            |item, bytes| {
                let idx: usize = item.name.strip_prefix("block_").unwrap().parse().unwrap();
                assert_eq!(bytes, expected_blocks[idx].as_slice());
                seen_order_b.push(idx);
                Ok(true)
            },
        )
        .unwrap();
        assert_eq!(seen_order_b, vec![2, 3, 0, 1]);
        assert_eq!(stats_b.regions_completed, 4);
        assert_eq!(
            stats_b.bytes_reused_from_pinned_cache,
            (2 * block_bytes) as u64,
            "Request B must reuse Request A's 2 cached blocks with 0 disk I/O"
        );
        assert_eq!(
            stats_b.bytes_read_from_disk,
            (2 * block_bytes) as u64,
            "Request B must read ONLY the 2 uncached blocks from disk"
        );
        assert_eq!(cache.clear(), 2 * block_bytes);
    }

    #[test]
    fn parallel_large_tensor_dtype_conversion_and_conv_permute_match_expected() {
        // Exercises the >= 4 MiB parallel path in `convert_raw_to_bf16` (F32->BF16, F16->BF16),
        // `convert_raw_to_f32` (BF16->F32), and `permute_channels_last_conv_weight_bytes`!
        let elems = 2 * 1024 * 1024usize; // 2M elems -> 8 MiB F32 / 4 MiB BF16
        let f32_raw: Vec<u8> = (0..elems)
            .flat_map(|i| (((i % 257) as f32 - 128.0) * 0.25).to_le_bytes())
            .collect();
        let bf16 = convert_raw_to_bf16("F32", f32_raw).unwrap();
        assert_eq!(bf16.len(), elems * 2);
        // Spot-check start, middle, and end elements across worker chunk boundaries.
        for idx in [0usize, 1, elems / 3, elems / 2, elems - 2, elems - 1] {
            let expected = ((idx % 257) as f32 - 128.0) * 0.25;
            let got = crate::diffusion::bf16_bits_to_f32(u16::from_le_bytes([
                bf16[idx * 2],
                bf16[idx * 2 + 1],
            ]));
            assert_eq!(got, expected, "mismatch at elem {idx}");
        }

        let roundtrip_f32 = convert_raw_to_f32("BF16", bf16).unwrap();
        assert_eq!(roundtrip_f32.len(), elems * 4);
        for idx in [0usize, elems / 4, elems / 2, elems - 1] {
            let expected = ((idx % 257) as f32 - 128.0) * 0.25;
            let got = f32::from_le_bytes(
                roundtrip_f32[idx * 4..idx * 4 + 4].try_into().unwrap(),
            );
            assert_eq!(got, expected, "BF16->F32 mismatch at elem {idx}");
        }

        // Large 4D channels-last conv permute: [O=64, Kh=3, Kw=3, I=4096] BF16 (~4.7 MiB > 4 MiB).
        let src_shape = [64u64, 3, 3, 4096];
        let dst_shape = [64u64, 4096, 3, 3];
        let total_elems = (64 * 3 * 3 * 4096) as usize;
        let mut raw_conv = vec![0u8; total_elems * 2];
        for (idx, chunk) in raw_conv.chunks_exact_mut(2).enumerate() {
            let val = ((idx * 13 + 7) & 0xffff) as u16;
            chunk.copy_from_slice(&val.to_le_bytes());
        }
        let permuted =
            permute_channels_last_conv_weight_bytes(raw_conv.clone(), &src_shape, &dst_shape, 2);
        assert_eq!(permuted.len(), raw_conv.len());
        for &(o, i, k) in &[(0usize, 0usize, 0usize), (17, 1023, 5), (63, 4095, 8)] {
            let src_idx = (o * 9 * 4096 + k * 4096 + i) * 2;
            let dst_idx = (o * 4096 * 9 + i * 9 + k) * 2;
            assert_eq!(
                &permuted[dst_idx..dst_idx + 2],
                &raw_conv[src_idx..src_idx + 2],
                "parallel conv permute mismatch at (o={o}, i={i}, k={k})"
            );
        }
    }
}
