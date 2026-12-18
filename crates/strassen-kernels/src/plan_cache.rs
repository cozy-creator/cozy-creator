//! Entry-count and byte-budget bounded LRU cache for cuDNN plan metadata (`cr-360`).
//!
//! Ensures plan caches never grow unbounded across multi-duration / multi-resolution workloads.

use std::collections::{HashMap, VecDeque};
use std::hash::Hash;

/// Default maximum cached cuDNN plan entries per process.
pub const DEFAULT_CUDNN_PLAN_CACHE_MAX_ENTRIES: usize = 512;

/// Default maximum tracked bytes across cached cuDNN plan entries per process (64 MiB).
pub const DEFAULT_CUDNN_PLAN_CACHE_MAX_BYTES: usize = 64 * 1024 * 1024;

#[derive(Debug, Clone)]
struct Entry<V> {
    value: V,
    bytes: usize,
    seq: u64,
}

/// Deterministic LRU cache bounded by BOTH entry count (`max_entries`) and tracked bytes
/// (`max_bytes`).
#[derive(Debug)]
pub struct BoundedLruPlanCache<K, V> {
    max_entries: usize,
    max_bytes: usize,
    total_bytes: usize,
    next_seq: u64,
    map: HashMap<K, Entry<V>>,
    lru: VecDeque<(K, u64)>,
}

impl<K, V> BoundedLruPlanCache<K, V>
where
    K: Eq + Hash + Clone,
{
    /// Create a new bounded LRU plan cache enforcing both `max_entries` and `max_bytes`.
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            max_bytes: max_bytes.max(1),
            total_bytes: 0,
            next_seq: 1,
            map: HashMap::new(),
            lru: VecDeque::new(),
        }
    }

    /// Number of live cached entries.
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Whether the cache has no entries.
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Total tracked bytes currently held by live cached entries.
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Maximum live entry count.
    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    /// Maximum tracked byte budget.
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Look up `key`, refreshing its LRU recency on hit.
    pub fn get(&mut self, key: &K) -> Option<&V> {
        let seq = self.bump_seq();
        if let Some(entry) = self.map.get_mut(key) {
            entry.seq = seq;
            self.lru.push_back((key.clone(), seq));
            self.compact_lru_if_needed();
            return self.map.get(key).map(|e| &e.value);
        }
        None
    }

    /// Insert or update `key` with `value` and tracked `bytes`, evicting least-recently-used
    /// entries until both `len() <= max_entries` and `total_bytes() <= max_bytes` (preserving
    /// the newly inserted entry even if its individual size exceeds `max_bytes`).
    ///
    /// Returns all evicted `(key, value)` pairs in eviction order so callers can destroy
    /// associated native resources deterministically.
    pub fn insert(&mut self, key: K, value: V, bytes: usize) -> Vec<(K, V)> {
        let mut evicted = Vec::new();
        if let Some(old) = self.map.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
            evicted.push((key.clone(), old.value));
        }

        while !self.map.is_empty()
            && (self.map.len() >= self.max_entries
                || self.total_bytes.saturating_add(bytes) > self.max_bytes)
        {
            if let Some(pair) = self.evict_oldest() {
                evicted.push(pair);
            } else {
                break;
            }
        }

        let seq = self.bump_seq();
        self.map.insert(
            key.clone(),
            Entry {
                value,
                bytes,
                seq,
            },
        );
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.lru.push_back((key, seq));
        self.compact_lru_if_needed();
        evicted
    }

    /// Remove all entries from the cache.
    pub fn clear(&mut self) {
        self.map.clear();
        self.lru.clear();
        self.total_bytes = 0;
    }

    fn bump_seq(&mut self) -> u64 {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1).max(1);
        seq
    }

    fn evict_oldest(&mut self) -> Option<(K, V)> {
        while let Some((k, seq)) = self.lru.pop_front() {
            let matches_live = self.map.get(&k).is_some_and(|e| e.seq == seq);
            if matches_live && let Some(entry) = self.map.remove(&k) {
                self.total_bytes = self.total_bytes.saturating_sub(entry.bytes);
                return Some((k, entry.value));
            }
        }
        None
    }

    fn compact_lru_if_needed(&mut self) {
        if self.lru.len() > self.map.len().saturating_mul(4).saturating_add(64) {
            let mut live: Vec<(u64, K)> = self
                .map
                .iter()
                .map(|(k, e)| (e.seq, k.clone()))
                .collect();
            live.sort_unstable_by_key(|(seq, _)| *seq);
            self.lru.clear();
            for (seq, k) in live {
                self.lru.push_back((k, seq));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lru_plan_cache_evicts_past_entry_count_and_respects_recency() {
        let mut cache = BoundedLruPlanCache::new(3, 1024 * 1024);
        assert!(cache.insert("k1", 1usize, 100).is_empty());
        assert!(cache.insert("k2", 2usize, 100).is_empty());
        assert!(cache.insert("k3", 3usize, 100).is_empty());
        assert_eq!(cache.len(), 3);
        assert_eq!(cache.total_bytes(), 300);

        // Touch k1 so k2 becomes least-recently-used.
        assert_eq!(cache.get(&"k1"), Some(&1));

        let evicted = cache.insert("k4", 4usize, 100);
        assert_eq!(evicted, vec![("k2", 2)]);
        assert_eq!(cache.len(), 3);
        assert_eq!(cache.total_bytes(), 300);
        assert!(cache.get(&"k2").is_none());
        assert_eq!(cache.get(&"k1"), Some(&1));
        assert_eq!(cache.get(&"k3"), Some(&3));
        assert_eq!(cache.get(&"k4"), Some(&4));
    }

    #[test]
    fn lru_plan_cache_evicts_past_byte_budget() {
        let mut cache = BoundedLruPlanCache::new(64, 1000);
        assert!(cache.insert(1u32, "a", 400).is_empty());
        assert!(cache.insert(2u32, "b", 400).is_empty());
        assert_eq!(cache.total_bytes(), 800);

        // Inserting a 500-byte entry must evict key 1 (oldest) so total_bytes == 900 <= 1000.
        let evicted = cache.insert(3u32, "c", 500);
        assert_eq!(evicted, vec![(1u32, "a")]);
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.total_bytes(), 900);

        // Inserting a 700-byte entry must evict both 2 and 3 so total_bytes == 700 <= 1000.
        let evicted2 = cache.insert(4u32, "d", 700);
        assert_eq!(evicted2, vec![(2u32, "b"), (3u32, "c")]);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.total_bytes(), 700);
        assert_eq!(cache.get(&4u32), Some(&"d"));
    }
}
