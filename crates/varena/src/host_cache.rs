//! Unified SHA-256 LRU [`PinnedHostCache`] and host-RAM budget authority.
//!
//! Replaces Strassen's duplicate host caches with ONE process-wide content-addressed LRU cache
//! bounded by `min(70% of RAM, RAM - os_floor)` and checked against live `MemAvailable` / cgroup
//! headroom via [`crate::ledger::host`].
#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use crate::chunk_slab::ChunkSha256;
use crate::ledger::host as host_ledger;

/// Default fraction of total host RAM eligible for pinned weight caching (`70%`).
pub const DEFAULT_HOST_CACHE_PCT: u64 = 70;

/// Host-RAM OS headroom floor (`8 GiB`) reserved on hosts with `>= 32 GiB` total RAM.
pub const HOST_OS_FLOOR_STANDARD_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// Host-RAM OS headroom floor (`4 GiB`) reserved on low-RAM hosts (`< 32 GiB` total RAM).
pub const HOST_OS_FLOOR_SMALL_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Threshold (`32 GiB`) separating the 4 GiB and 8 GiB OS headroom floors.
pub const HOST_OS_FLOOR_THRESHOLD_BYTES: u64 = 32 * 1024 * 1024 * 1024;

/// Conservative fallback cap when total host RAM cannot be queried from the OS (`12 GiB`).
pub const FALLBACK_HOST_CACHE_BUDGET_BYTES: usize = 12 * 1024 * 1024 * 1024;

/// Compute the deterministic host-cache byte ceiling:
/// `min(70% * total_ram, total_ram - os_floor)` where `os_floor = 8 GiB` on `>= 32 GiB` hosts
/// and `4 GiB` on `< 32 GiB` hosts.
pub fn compute_host_cache_limit_bytes(
    total_ram_bytes: Option<u64>,
    env_override_mib: Option<&str>,
) -> usize {
    if let Some(raw) = env_override_mib
        && let Ok(mib) = raw.trim().parse::<u64>()
    {
        return usize::try_from(mib.saturating_mul(1024 * 1024)).unwrap_or(usize::MAX);
    }
    let Some(total) = total_ram_bytes.filter(|&t| t > 0) else {
        return FALLBACK_HOST_CACHE_BUDGET_BYTES;
    };
    let os_floor = if total >= HOST_OS_FLOOR_THRESHOLD_BYTES {
        HOST_OS_FLOOR_STANDARD_BYTES
    } else {
        HOST_OS_FLOOR_SMALL_BYTES
    };
    let pct_cap = ((total as u128) * (DEFAULT_HOST_CACHE_PCT as u128) / 100) as u64;
    let floor_cap = total.saturating_sub(os_floor);
    usize::try_from(pct_cap.min(floor_cap)).unwrap_or(usize::MAX)
}

/// Detect total host RAM from `varena::ledger::host::budget()` (with `/proc/meminfo` fallback).
pub fn detect_total_host_ram_bytes() -> Option<u64> {
    let b = host_ledger::budget();
    if b.total > 0
        && let Ok(total) = u64::try_from(b.total)
    {
        return Some(total);
    }
    #[cfg(target_os = "linux")]
    {
        let raw = std::fs::read_to_string("/proc/meminfo").ok()?;
        for line in raw.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                let kib = rest.split_whitespace().next()?.parse::<u64>().ok()?;
                return Some(kib.saturating_mul(1024));
            }
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Pure check whether `admission_bytes` (live `MemAvailable`/cgroup minus OS reserve) allows
/// pinning `bytes`.
#[inline]
pub fn host_admission_allows(admission_bytes: i64, bytes: usize) -> bool {
    if bytes == 0 || admission_bytes == i64::MAX {
        return true;
    }
    if admission_bytes <= 0 {
        return false;
    }
    (admission_bytes as u64) >= (bytes as u64)
}

/// Live `MemAvailable`/cgroup admission check for pinning `bytes`.
#[inline]
pub fn live_host_admission_allows(bytes: usize) -> bool {
    let now = host_ledger::budget();
    host_admission_allows(host_ledger::admission(&now), bytes)
}

/// Atomic byte-budget tracker for pinned host memory.
#[derive(Debug)]
pub struct PinnedHostBudget {
    limit_bytes: usize,
    used_bytes: AtomicUsize,
}

/// RAII reservation crediting `bytes` back to [`PinnedHostBudget`] on drop.
#[derive(Debug)]
pub struct PinnedHostReservation {
    budget: Arc<PinnedHostBudget>,
    bytes: usize,
}

impl PinnedHostReservation {
    #[inline]
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for PinnedHostReservation {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.budget
                .used_bytes
                .fetch_sub(self.bytes, Ordering::AcqRel);
        }
    }
}

impl PinnedHostBudget {
    /// Create a budget with an explicit byte limit.
    pub fn with_limit(limit_bytes: usize) -> Arc<Self> {
        Arc::new(Self {
            limit_bytes,
            used_bytes: AtomicUsize::new(0),
        })
    }

    #[inline]
    pub fn limit_bytes(&self) -> usize {
        self.limit_bytes
    }

    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.used_bytes.load(Ordering::Acquire)
    }

    #[inline]
    pub fn remaining_bytes(&self) -> usize {
        self.limit_bytes.saturating_sub(self.used_bytes())
    }

    /// Atomically reserve `bytes` if `used + bytes <= limit`.
    pub fn try_reserve(self: &Arc<Self>, bytes: usize) -> Option<PinnedHostReservation> {
        if bytes == 0 {
            return Some(PinnedHostReservation {
                budget: Arc::clone(self),
                bytes: 0,
            });
        }
        let ok = self
            .used_bytes
            .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                let next = cur.checked_add(bytes)?;
                (next <= self.limit_bytes).then_some(next)
            })
            .is_ok();
        ok.then(|| PinnedHostReservation {
            budget: Arc::clone(self),
            bytes,
        })
    }

    /// Reserve `bytes` if BOTH `used + bytes <= limit` AND `admission_bytes` permits `bytes`.
    pub fn try_reserve_admitted(
        self: &Arc<Self>,
        bytes: usize,
        admission_bytes: i64,
    ) -> Option<PinnedHostReservation> {
        if !host_admission_allows(admission_bytes, bytes) {
            return None;
        }
        self.try_reserve(bytes)
    }

    /// Reserve `bytes` against BOTH this budget and live `MemAvailable`/cgroup admission.
    pub fn try_reserve_live(self: &Arc<Self>, bytes: usize) -> Option<PinnedHostReservation> {
        let now = host_ledger::budget();
        self.try_reserve_admitted(bytes, host_ledger::admission(&now))
    }

    /// Reserve `bytes` against BOTH this budget AND the cross-process host pin reservation guard.
    pub fn try_reserve_live_for_alloc(
        self: &Arc<Self>,
        bytes: usize,
    ) -> Option<(PinnedHostReservation, host_ledger::HostPinReservation)> {
        let host_guard = host_ledger::try_reserve_pin(bytes as u64, 0)?;
        let Some(budget_guard) = self.try_reserve(bytes) else {
            drop(host_guard);
            return None;
        };
        Some((budget_guard, host_guard))
    }
}

/// Process-wide default [`PinnedHostBudget`] sized to `min(70% RAM, RAM - os_floor)`.
pub fn global_pinned_host_budget() -> &'static Arc<PinnedHostBudget> {
    static BUDGET: OnceLock<Arc<PinnedHostBudget>> = OnceLock::new();
    BUDGET.get_or_init(|| {
        let env_override = std::env::var("COZY_PINNED_HOST_BUDGET_MIB").ok();
        let limit =
            compute_host_cache_limit_bytes(detect_total_host_ram_bytes(), env_override.as_deref());
        PinnedHostBudget::with_limit(limit)
    })
}

/// Payload stored inside [`PinnedHostCache`].
pub trait HostCachePayload: Clone + Send + Sync + 'static {
    /// Exact byte size occupied by this payload in host RAM.
    fn byte_len(&self) -> usize;
}

impl HostCachePayload for Arc<Vec<u8>> {
    #[inline]
    fn byte_len(&self) -> usize {
        self.len()
    }
}

impl HostCachePayload for Arc<[u8]> {
    #[inline]
    fn byte_len(&self) -> usize {
        self.len()
    }
}

/// Snapshot of [`PinnedHostCache`] statistics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PinnedHostCacheStats {
    pub limit_bytes: usize,
    pub cached_bytes: usize,
    pub entry_count: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub evicted_bytes: u64,
}

struct CacheEntry<T> {
    owner_tag: String,
    bytes: usize,
    last_used_seq: AtomicU64,
    payload: RwLock<Option<T>>,
}

struct CacheInner<T> {
    entries: HashMap<ChunkSha256, Arc<CacheEntry<T>>>,
    cached_bytes: usize,
}

/// Unified SHA-256 content-addressed LRU pinned host-RAM cache.
///
/// Bounded by `limit_bytes` (`min(70% RAM, RAM - os_floor)`) and checked against live
/// `MemAvailable`/cgroup headroom before inserting new entries. Evicts oldest-used entries
/// (optionally protecting active `exclude_owners`) automatically on pressure.
pub struct PinnedHostCache<T: HostCachePayload = Arc<Vec<u8>>> {
    limit_bytes: usize,
    inner: Mutex<CacheInner<T>>,
    seq: AtomicU64,
    hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
    evicted_bytes: AtomicU64,
}

impl<T: HostCachePayload> PinnedHostCache<T> {
    /// Create a cache with the default `min(70% RAM, RAM - os_floor)` limit.
    pub fn new() -> Self {
        Self::with_limit(global_pinned_host_budget().limit_bytes())
    }

    /// Create a cache with an explicit byte ceiling (ideal for unit tests).
    pub fn with_limit(limit_bytes: usize) -> Self {
        Self {
            limit_bytes,
            inner: Mutex::new(CacheInner {
                entries: HashMap::new(),
                cached_bytes: 0,
            }),
            seq: AtomicU64::new(1),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            evicted_bytes: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn limit_bytes(&self) -> usize {
        self.limit_bytes
    }

    /// Look up `sha` in the cache, bumping its LRU sequence on hit.
    pub fn get(&self, sha: &ChunkSha256) -> Option<T> {
        let entry = {
            let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.entries.get(sha).cloned()
        };
        if let Some(entry) = entry {
            let payload = entry
                .payload
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            if let Some(val) = payload {
                let tick = self.seq.fetch_add(1, Ordering::Relaxed);
                entry.last_used_seq.store(tick, Ordering::Release);
                self.hits.fetch_add(1, Ordering::Relaxed);
                return Some(val);
            }
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        None
    }

    /// Insert `value` under `sha` (tagged with `owner_tag`), evicting LRU entries outside
    /// `exclude_owners` if needed to stay within `self.limit_bytes` and `admission_bytes`.
    ///
    /// Returns `true` if inserted, or `false` if `value.byte_len()` exceeds the cache limit
    /// or live host admission even after LRU eviction.
    pub fn insert_admitted(
        &self,
        sha: ChunkSha256,
        owner_tag: impl Into<String>,
        value: T,
        admission_bytes: i64,
        exclude_owners: &[&str],
    ) -> bool {
        let bytes = value.byte_len();
        if bytes > self.limit_bytes {
            return false;
        }
        // Check cache budget + live admission, evicting LRU victims if needed.
        let needed_for_limit = {
            let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = guard.entries.get(&sha) {
                let tick = self.seq.fetch_add(1, Ordering::Relaxed);
                existing.last_used_seq.store(tick, Ordering::Release);
                *existing.payload.write().unwrap_or_else(|e| e.into_inner()) = Some(value);
                return true;
            }
            guard
                .cached_bytes
                .saturating_add(bytes)
                .saturating_sub(self.limit_bytes)
        };
        let needed_for_admission = if host_admission_allows(admission_bytes, bytes) {
            0
        } else if admission_bytes < 0 {
            bytes.saturating_add(
                usize::try_from(admission_bytes.unsigned_abs()).unwrap_or(usize::MAX),
            )
        } else {
            bytes.saturating_sub(admission_bytes as usize)
        };
        let to_evict = needed_for_limit.max(needed_for_admission);
        if to_evict > 0 {
            let freed = self.evict_lru(to_evict, exclude_owners);
            if freed < needed_for_admission {
                return false;
            }
        }
        let tick = self.seq.fetch_add(1, Ordering::Relaxed);
        let entry = Arc::new(CacheEntry {
            owner_tag: owner_tag.into(),
            bytes,
            last_used_seq: AtomicU64::new(tick),
            payload: RwLock::new(Some(value)),
        });
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.cached_bytes.saturating_add(bytes) > self.limit_bytes {
            return false;
        }
        if let Some(prev) = guard.entries.insert(sha, entry) {
            guard.cached_bytes = guard.cached_bytes.saturating_sub(prev.bytes);
        }
        guard.cached_bytes = guard.cached_bytes.saturating_add(bytes);
        true
    }

    /// Live `MemAvailable`/cgroup variant of [`Self::insert_admitted`].
    pub fn insert(
        &self,
        sha: ChunkSha256,
        owner_tag: impl Into<String>,
        value: T,
        exclude_owners: &[&str],
    ) -> bool {
        let now = host_ledger::budget();
        let admission = host_ledger::admission(&now);
        self.insert_admitted(sha, owner_tag, value, admission, exclude_owners)
    }

    /// Evict least-recently-used entries (skipping any whose `owner_tag` is in `exclude_owners`)
    /// until at least `target_bytes` have been released. Returns exact bytes freed.
    pub fn evict_lru(&self, target_bytes: usize, exclude_owners: &[&str]) -> usize {
        if target_bytes == 0 {
            return 0;
        }
        let victims: Vec<(ChunkSha256, Arc<CacheEntry<T>>)> = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let mut candidates: Vec<(u64, ChunkSha256, usize)> = guard
                .entries
                .iter()
                .filter(|(_, e)| !exclude_owners.iter().any(|&ex| ex == e.owner_tag))
                .map(|(&sha, e)| (e.last_used_seq.load(Ordering::Acquire), sha, e.bytes))
                .collect();
            candidates.sort_unstable_by_key(|&(seq, _, _)| seq);

            let mut chosen = Vec::new();
            let mut acc = 0usize;
            for (_, sha, bytes) in candidates {
                if acc >= target_bytes {
                    break;
                }
                if let Some(entry) = guard.entries.remove(&sha) {
                    guard.cached_bytes = guard.cached_bytes.saturating_sub(entry.bytes);
                    acc = acc.saturating_add(bytes);
                    chosen.push((sha, entry));
                }
            }
            chosen
        };
        // Drop payloads strictly outside `self.inner` lock.
        let mut freed = 0usize;
        for (_, entry) in victims {
            let dropped = entry
                .payload
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .take();
            if dropped.is_some() {
                freed = freed.saturating_add(entry.bytes);
                self.evictions.fetch_add(1, Ordering::Relaxed);
                self.evicted_bytes
                    .fetch_add(entry.bytes as u64, Ordering::Relaxed);
            }
        }
        freed
    }

    /// Remove a specific SHA-256 entry from the cache.
    pub fn remove(&self, sha: &ChunkSha256) -> usize {
        let removed = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.entries.remove(sha).inspect(|entry| {
                guard.cached_bytes = guard.cached_bytes.saturating_sub(entry.bytes);
            })
        };
        if let Some(entry) = removed {
            let _ = entry
                .payload
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .take();
            entry.bytes
        } else {
            0
        }
    }

    /// Clear all cached entries and return bytes released.
    pub fn clear(&self) -> usize {
        self.evict_lru(usize::MAX, &[])
    }

    /// Snapshot current statistics.
    pub fn stats(&self) -> PinnedHostCacheStats {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        PinnedHostCacheStats {
            limit_bytes: self.limit_bytes,
            cached_bytes: guard.cached_bytes,
            entry_count: guard.entries.len(),
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            evicted_bytes: self.evicted_bytes.load(Ordering::Relaxed),
        }
    }
}

impl<T: HostCachePayload> Default for PinnedHostCache<T> {
    fn default() -> Self {
        Self::new()
    }
}

/// Process-wide unified `PinnedHostCache` for captured evicted GPU regions and raw weight slabs.
pub fn global_pinned_host_cache() -> &'static PinnedHostCache<Arc<Vec<u8>>> {
    static CACHE: OnceLock<PinnedHostCache<Arc<Vec<u8>>>> = OnceLock::new();
    CACHE.get_or_init(PinnedHostCache::new)
}
