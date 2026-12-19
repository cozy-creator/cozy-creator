//! 8-slot inline quantized activation cache with full view/layout/transform/prologue/epoch
//! identity and alias-aware mutation invalidation (`cr-416`).
//!
//! Strictly `#![forbid(unsafe_code)]`, zero heap allocation for the 8-slot cache table, and
//! zero hardcoded model names.

#![forbid(unsafe_code)]

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::kernels::QuantLane;
use crate::v1::tensor::{DType, Tensor};

/// Fixed inline stack capacity of [`QuantActCache`] (covers Q/K/V/FFN reuse within a block).
pub const QUANT_ACT_CACHE_SLOTS: usize = 8;

/// Maximum stride dimensions stored inline in [`QuantActKey`].
pub const QUANT_ACT_MAX_STRIDE_DIMS: usize = 4;

/// Tracks per-`storage_id` mutation epochs plus scratch-scope rewind epochs so writing through
/// ANY alias/view of a physical buffer, rewinding a scratch scope, or recycling storage
/// invalidates cached quantized activations immediately (`cr-416`).
#[derive(Debug, Clone, Default)]
pub struct StorageEpochTable {
    storage_epochs: HashMap<u64, u64>,
    scratch_storage_ids: HashMap<u64, u64>,
    scratch_scope_epoch: u64,
    next_epoch: u64,
}

impl StorageEpochTable {
    pub fn new() -> Self {
        Self {
            storage_epochs: HashMap::new(),
            scratch_storage_ids: HashMap::new(),
            scratch_scope_epoch: 0,
            next_epoch: 1,
        }
    }

    fn alloc_epoch(&mut self) -> u64 {
        let e = self.next_epoch;
        self.next_epoch = self.next_epoch.wrapping_add(1).max(1);
        e
    }

    /// Register `storage_id` as scratch-backed so [`Self::rewind_scratch_scope`] invalidates it.
    pub fn register_scratch_storage(&mut self, storage_id: u64) -> u64 {
        let epoch = self.alloc_epoch();
        self.storage_epochs.insert(storage_id, epoch);
        self.scratch_storage_ids.insert(storage_id, self.scratch_scope_epoch);
        epoch
    }

    /// Current effective mutation epoch for `storage_id` (`0` if untouched).
    #[inline]
    pub fn current_epoch(&self, storage_id: u64) -> u64 {
        self.storage_epochs.get(&storage_id).copied().unwrap_or(0)
    }

    /// Bump `storage_id`'s mutation epoch whenever ANY mutating op writes through `storage_id`
    /// or any zero-copy view/alias sharing `storage_id`.
    pub fn mark_mutated(&mut self, storage_id: u64) -> u64 {
        let epoch = self.alloc_epoch();
        self.storage_epochs.insert(storage_id, epoch);
        epoch
    }

    /// Rewind a lexical scratch scope: bumps epochs for every scratch-backed storage ID so stale
    /// quantized activations from an exited scope can never hit after address reuse.
    pub fn rewind_scratch_scope(&mut self) -> Vec<u64> {
        self.scratch_scope_epoch = self.scratch_scope_epoch.wrapping_add(1);
        let ids: Vec<u64> = self.scratch_storage_ids.keys().copied().collect();
        for &id in &ids {
            let epoch = self.alloc_epoch();
            self.storage_epochs.insert(id, epoch);
        }
        ids
    }

    /// Bump `storage_id`'s epoch when its backing physical storage is recycled/reallocated.
    pub fn recycle_storage(&mut self, storage_id: u64) -> u64 {
        self.mark_mutated(storage_id)
    }
}

/// Complete structural identity key for a cached quantized activation (`cr-416`).
///
/// Keying on `(storage_id, byte_offset, logical_rows, logical_cols, relevant_strides, dtype,
/// lane, transform_params_hash, prologue_id, storage_mutation_epoch)` guarantees that:
/// - `[16, 256]` vs `[8, 512]` zero-copy views on the same contiguous storage produce DISTINCT
///   keys (16 vs 8 per-row scales);
/// - writes through any alias or scratch scope rewind bump `storage_mutation_epoch` and miss;
/// - clean Q/K/V multi-reads of the exact same immutable activation hit!
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct QuantActKey {
    pub storage_id: u64,
    pub byte_offset: usize,
    pub logical_rows: usize,
    pub logical_cols: usize,
    pub relevant_strides: [usize; QUANT_ACT_MAX_STRIDE_DIMS],
    pub stride_ndim: u8,
    pub dtype: DType,
    pub lane: QuantLane,
    pub transform_params_hash: u64,
    pub prologue_id: u64,
    pub storage_mutation_epoch: u64,
}

impl QuantActKey {
    /// Construct a [`QuantActKey`] directly from a [`Tensor`] view (interpreting the last dim as
    /// `logical_cols` and the product of leading dims as `logical_rows`).
    pub fn from_tensor(
        storage_id: u64,
        byte_offset: usize,
        tensor: &Tensor,
        lane: QuantLane,
        transform_params_hash: u64,
        prologue_id: u64,
        epochs: &StorageEpochTable,
    ) -> Self {
        let shape = tensor.shape();
        let (logical_rows, logical_cols) = match shape.len() {
            0 => (1, 1),
            1 => (1, shape[0]),
            n => {
                let cols = shape[n - 1];
                let rows = shape[..n - 1].iter().copied().product();
                (rows, cols)
            }
        };
        Self::from_view(
            storage_id,
            byte_offset,
            logical_rows,
            logical_cols,
            tensor.strides(),
            tensor.dtype(),
            lane,
            transform_params_hash,
            prologue_id,
            epochs.current_epoch(storage_id),
        )
    }

    /// Construct a [`QuantActKey`] from explicit view geometry, transform/prologue hashes, and
    /// current `storage_mutation_epoch`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_view(
        storage_id: u64,
        byte_offset: usize,
        logical_rows: usize,
        logical_cols: usize,
        strides: &[usize],
        dtype: DType,
        lane: QuantLane,
        transform_params_hash: u64,
        prologue_id: u64,
        storage_mutation_epoch: u64,
    ) -> Self {
        let mut relevant_strides = [0usize; QUANT_ACT_MAX_STRIDE_DIMS];
        let take = strides.len().min(QUANT_ACT_MAX_STRIDE_DIMS);
        // Capture the innermost (trailing) strides that govern row/column traversal.
        let start = strides.len().saturating_sub(take);
        relevant_strides[..take].copy_from_slice(&strides[start..]);
        Self {
            storage_id,
            byte_offset,
            logical_rows,
            logical_cols,
            relevant_strides,
            stride_ndim: take as u8,
            dtype,
            lane,
            transform_params_hash,
            prologue_id,
            storage_mutation_epoch,
        }
    }
}

/// Telemetry counters for [`QuantActCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantActCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub invalidations: u64,
    pub evictions: u64,
}

#[derive(Debug, Clone)]
struct CacheSlot<V> {
    key: QuantActKey,
    value: V,
    last_used_tick: u64,
}

/// 8-slot inline stack cache for quantized activations (`cr-416`).
#[derive(Debug, Clone)]
pub struct QuantActCache<V> {
    slots: [Option<CacheSlot<V>>; QUANT_ACT_CACHE_SLOTS],
    tick: u64,
    stats: QuantActCacheStats,
}

impl<V> Default for QuantActCache<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V> QuantActCache<V> {
    /// Construct an empty 8-slot inline activation cache.
    pub fn new() -> Self {
        Self {
            slots: std::array::from_fn(|_| None),
            tick: 0,
            stats: QuantActCacheStats::default(),
        }
    }

    /// Number of currently occupied slots (`0..=8`).
    pub fn len(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub const fn stats(&self) -> QuantActCacheStats {
        self.stats
    }

    /// Look up `key`, validating `storage_mutation_epoch` against `epochs`. Any stale entry for
    /// `key.storage_id` whose epoch no longer matches is evicted immediately.
    pub fn get_checked(&mut self, key: &QuantActKey, epochs: &StorageEpochTable) -> Option<&V> {
        let live_epoch = epochs.current_epoch(key.storage_id);
        if live_epoch != key.storage_mutation_epoch {
            self.invalidate_storage(key.storage_id);
            self.stats.misses += 1;
            return None;
        }
        self.get(key)
    }

    /// Look up an exact [`QuantActKey`] hit and refresh its LRU recency tick.
    pub fn get(&mut self, key: &QuantActKey) -> Option<&V> {
        let found_idx = self
            .slots
            .iter()
            .position(|slot| slot.as_ref().is_some_and(|s| s.key == *key));
        if let Some(idx) = found_idx {
            self.tick = self.tick.wrapping_add(1);
            self.stats.hits += 1;
            let slot = self.slots[idx].as_mut().expect("matched slot exists");
            slot.last_used_tick = self.tick;
            return Some(&slot.value);
        }
        self.stats.misses += 1;
        None
    }

    /// Insert or replace `key -> value`, evicting the least-recently-used slot when all 8 slots
    /// are occupied.
    pub fn insert(&mut self, key: QuantActKey, value: V) {
        self.tick = self.tick.wrapping_add(1);
        let now = self.tick;

        // 1. Update matching key in place.
        for slot in &mut self.slots {
            if let Some(existing) = slot.as_mut()
                && existing.key == key
            {
                existing.value = value;
                existing.last_used_tick = now;
                return;
            }
        }

        // 2. Claim first free slot.
        for slot in &mut self.slots {
            if slot.is_none() {
                *slot = Some(CacheSlot {
                    key,
                    value,
                    last_used_tick: now,
                });
                return;
            }
        }

        // 3. Evict LRU slot.
        let mut lru_idx = 0usize;
        let mut lru_tick = u64::MAX;
        for (idx, slot) in self.slots.iter().enumerate() {
            if let Some(s) = slot
                && s.last_used_tick < lru_tick
            {
                lru_tick = s.last_used_tick;
                lru_idx = idx;
            }
        }
        self.slots[lru_idx] = Some(CacheSlot {
            key,
            value,
            last_used_tick: now,
        });
        self.stats.evictions += 1;
    }

    /// Invalidate EVERY cached entry backed by `storage_id` (regardless of view offset/shape).
    /// Returns the number of evicted slots.
    pub fn invalidate_storage(&mut self, storage_id: u64) -> usize {
        let mut removed = 0usize;
        for slot in &mut self.slots {
            if slot.as_ref().is_some_and(|s| s.key.storage_id == storage_id) {
                *slot = None;
                removed += 1;
            }
        }
        self.stats.invalidations += removed as u64;
        removed
    }

    /// Invalidate every entry whose `storage_id` was touched by a scratch scope rewind or storage
    /// recycling event.
    pub fn invalidate_storages(&mut self, storage_ids: &[u64]) -> usize {
        let mut removed = 0usize;
        for &id in storage_ids {
            removed += self.invalidate_storage(id);
        }
        removed
    }

    /// Mark `storage_id` mutated in `epochs` AND immediately drop all cached entries backed by
    /// `storage_id` (alias-aware write barrier).
    pub fn on_write_through_storage(
        &mut self,
        epochs: &mut StorageEpochTable,
        storage_id: u64,
    ) -> usize {
        epochs.mark_mutated(storage_id);
        self.invalidate_storage(storage_id)
    }

    /// Rewind a scratch scope in `epochs` AND immediately drop all cached scratch entries.
    pub fn on_scope_rewind(&mut self, epochs: &mut StorageEpochTable) -> usize {
        let ids = epochs.rewind_scratch_scope();
        self.invalidate_storages(&ids)
    }

    /// Drop every cached entry.
    pub fn clear(&mut self) {
        let mut removed = 0usize;
        for slot in &mut self.slots {
            if slot.take().is_some() {
                removed += 1;
            }
        }
        self.stats.invalidations += removed as u64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v1::ctx::StepCtx;

    #[test]
    fn reshaped_views_on_same_storage_produce_distinct_keys() {
        let ctx = StepCtx::new(1024 * 1024);
        let base = ctx.alloc([16, 256], DType::Bf16).unwrap();
        let view_16x256 = base.view([16, 256]).unwrap();
        let view_8x512 = base.view([8, 512]).unwrap();

        let mut epochs = StorageEpochTable::new();
        let sid = 42u64;
        epochs.register_scratch_storage(sid);

        let k16 = QuantActKey::from_tensor(sid, 0, &view_16x256, QuantLane::Int8ConvRot, 1, 0, &epochs);
        let k8 = QuantActKey::from_tensor(sid, 0, &view_8x512, QuantLane::Int8ConvRot, 1, 0, &epochs);
        assert_ne!(k16, k8, "[16, 256] and [8, 512] views must never collide");
        assert_eq!((k16.logical_rows, k16.logical_cols), (16, 256));
        assert_eq!((k8.logical_rows, k8.logical_cols), (8, 512));

        let mut cache: QuantActCache<&'static str> = QuantActCache::new();
        cache.insert(k16, "scales_16");
        cache.insert(k8, "scales_8");
        assert_eq!(cache.get_checked(&k16, &epochs), Some(&"scales_16"));
        assert_eq!(cache.get_checked(&k8, &epochs), Some(&"scales_8"));
    }

    #[test]
    fn clean_qkv_multi_reads_hit_and_alias_write_or_scope_rewind_invalidates() {
        let mut epochs = StorageEpochTable::new();
        let storage_id = 1001u64;
        let epoch0 = epochs.register_scratch_storage(storage_id);

        let key = QuantActKey::from_view(
            storage_id,
            0,
            1024,
            3072,
            &[3072, 1],
            DType::Bf16,
            QuantLane::Int8ConvRot,
            0xabc1,
            0,
            epoch0,
        );
        let mut cache: QuantActCache<u32> = QuantActCache::new();
        cache.insert(key, 77);

        // Clean Q, K, V multi-reads of the same immutable activation must all hit!
        assert_eq!(cache.get_checked(&key, &epochs), Some(&77)); // to_q
        assert_eq!(cache.get_checked(&key, &epochs), Some(&77)); // to_k
        assert_eq!(cache.get_checked(&key, &epochs), Some(&77)); // to_v
        assert_eq!(cache.stats().hits, 3);
        assert_eq!(cache.stats().misses, 0);

        // Write through an alias of the same storage_id invalidates immediately.
        let evicted = cache.on_write_through_storage(&mut epochs, storage_id);
        assert_eq!(evicted, 1);
        assert_eq!(cache.get_checked(&key, &epochs), None);

        // Re-insert under new epoch, then rewind scratch scope -> invalidated immediately!
        let epoch1 = epochs.current_epoch(storage_id);
        assert_ne!(epoch1, epoch0);
        let key1 = QuantActKey::from_view(
            storage_id,
            0,
            1024,
            3072,
            &[3072, 1],
            DType::Bf16,
            QuantLane::Int8ConvRot,
            0xabc1,
            0,
            epoch1,
        );
        cache.insert(key1, 88);
        assert_eq!(cache.get_checked(&key1, &epochs), Some(&88));

        let rewound = cache.on_scope_rewind(&mut epochs);
        assert_eq!(rewound, 1);
        assert_eq!(cache.get_checked(&key1, &epochs), None);
    }

    #[test]
    fn inline_8_slot_cache_evicts_lru_on_9th_distinct_key() {
        let epochs = StorageEpochTable::new();
        let mut cache: QuantActCache<usize> = QuantActCache::new();
        let mut keys = Vec::new();
        for i in 0..9usize {
            let k = QuantActKey::from_view(
                (i + 1) as u64,
                0,
                16,
                256,
                &[256, 1],
                DType::Bf16,
                QuantLane::Fp8Rowwise,
                0,
                0,
                epochs.current_epoch((i + 1) as u64),
            );
            keys.push(k);
        }
        for i in 0..8 {
            cache.insert(keys[i], i);
        }
        // Touch key 0 so key 1 becomes the LRU victim.
        assert_eq!(cache.get(&keys[0]), Some(&0));
        cache.insert(keys[8], 8);
        assert_eq!(cache.len(), QUANT_ACT_CACHE_SLOTS);
        assert_eq!(cache.stats().evictions, 1);
        assert_eq!(cache.get(&keys[1]), None);
        assert_eq!(cache.get(&keys[0]), Some(&0));
        assert_eq!(cache.get(&keys[8]), Some(&8));
    }
}
