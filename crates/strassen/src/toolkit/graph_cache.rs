//! Complete structural [`GraphKey`] and bounded-LRU RAII [`GraphCache`] (`cr-416`).
//!
//! Strictly `#![forbid(unsafe_code)]` with ZERO hardcoded model names:
//! - [`GraphKey`] hashes the resolved implementation ID, exact input/output tensor shapes +
//!   strides + dtypes, execution regime tag + ordered reference segment lengths/roles, LoRA
//!   epoch, attention policy, communicator generation + physical ranks, workspace/VA binding
//!   fingerprint, and captured scalars — eliminating caller-assembled geometry-hash footguns.
//! - [`GraphCache`] manages bounded slots with an O(1) free-list and explicit RAII
//!   [`GraphOwner`] handles: dropping a discarded owner IMMEDIATELY retires its executables and
//!   returns its slot indices to the free-list (closing the 2-slot table exhaustion bug where
//!   two discarded owners blocked a 3rd distinct slot!).

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use crate::adapter::QuantPolicy;
use crate::shape::DimVec;
use crate::v1::tensor::{DType, Tensor};
use crate::{Error, Result};

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[inline]
fn fnv_mix(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

pub fn quant_policy_hash(policy: &QuantPolicy) -> u64 {
    struct FnvHasher(u64);
    impl Hasher for FnvHasher {
        fn finish(&self) -> u64 { self.0 }
        fn write(&mut self, bytes: &[u8]) { self.0 = fnv_mix(self.0, bytes); }
    }
    let mut h = FnvHasher(FNV_OFFSET);
    policy.preference.hash(&mut h);
    policy.layer_overrides.len().hash(&mut h);
    for (k, l) in &policy.layer_overrides { k.hash(&mut h); l.hash(&mut h); }
    h.finish()
}

/// Exact structural + storage-VA signature of one input or output tensor captured inside a graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TensorSig {
    pub shape: DimVec,
    pub strides: DimVec,
    pub dtype: DType,
    pub byte_offset: usize,
    /// Storage/VA identity fingerprint (`Tensor::storage_va_fingerprint()`, or `0` for symbolic
    /// `from_contiguous` signatures without a live backing tensor). Prevents warm CUDA Graphs
    /// from replaying freed persistent tensor pointers across requests.
    #[serde(default)]
    pub storage_fingerprint: u64,
}

impl TensorSig {
    pub fn from_tensor(tensor: &Tensor, byte_offset: usize) -> Self {
        let strides = DimVec::from_slice(tensor.strides()).unwrap_or_default();
        Self {
            shape: tensor.dim_vec(),
            strides,
            dtype: tensor.dtype(),
            byte_offset,
            storage_fingerprint: tensor.storage_va_fingerprint(),
        }
    }

    pub fn from_contiguous(shape: &[usize], dtype: DType, byte_offset: usize) -> Result<Self> {
        let dims = DimVec::from_slice(shape)?;
        let strides = dims.contiguous_strides()?;
        Ok(Self {
            shape: dims,
            strides,
            dtype,
            byte_offset,
            storage_fingerprint: 0,
        })
    }
}

/// One ordered packed reference segment (e.g., Ref2VA / multi-reference tokens) where segment
/// ordering and roles vary independently of total sequence length (`cr-416`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RefSegmentMeta {
    pub role_tag: u32,
    pub token_len: usize,
    pub start_offset: usize,
}

/// Generic execution regime metadata (e.g., `"dense"` vs `"sparse_step4"`, plus ordered packed
/// reference segments).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExecutionRegime {
    pub tag: String,
    pub ref_segments: Vec<RefSegmentMeta>,
}

impl ExecutionRegime {
    pub fn new(tag: impl Into<String>) -> Self {
        Self {
            tag: tag.into(),
            ref_segments: Vec::new(),
        }
    }

    pub fn with_segments(mut self, segments: Vec<RefSegmentMeta>) -> Self {
        self.ref_segments = segments;
        self
    }

    /// Deterministic hash over regime tag and exact ordered segment roles/lengths/offsets.
    pub fn hash_u64(&self) -> u64 {
        let mut h = fnv_mix(FNV_OFFSET, self.tag.as_bytes());
        h = fnv_mix(h, &[0xff]);
        h = fnv_mix(h, &(self.ref_segments.len() as u64).to_le_bytes());
        for seg in &self.ref_segments {
            h = fnv_mix(h, &seg.role_tag.to_le_bytes());
            h = fnv_mix(h, &(seg.token_len as u64).to_le_bytes());
            h = fnv_mix(h, &(seg.start_offset as u64).to_le_bytes());
        }
        h
    }
}

/// Complete automatic structural key for a captured executable graph (`cr-416`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GraphKey {
    pub model_instance_id: u64,
    pub device_ctx_gen: u64,
    pub arena_id: u64,
    pub workspace_va_fingerprint: u64,
    pub block_idx: usize,
    pub phase: u16,
    pub resolved_impl_id: u64,
    pub regime_hash: u64,
    pub lora_epoch: u64,
    pub scratch_gen: u64,
    pub attention_policy_hash: u64,
    #[serde(default)]
    pub quant_policy_hash: u64,
    pub comm_gen: u64,
    pub ordered_physical_ranks: Vec<u32>,
    pub io_sigs: Vec<TensorSig>,
    pub captured_scalars_hash: u64,
}

impl GraphKey {
    pub fn builder(block_idx: usize, phase: u16) -> GraphKeyBuilder {
        GraphKeyBuilder::new(block_idx, phase)
    }

    /// Deterministic 64-bit structural fingerprint of this key.
    pub fn fingerprint(&self) -> u64 {
        let mut h = FNV_OFFSET;
        h = fnv_mix(h, &self.model_instance_id.to_le_bytes());
        h = fnv_mix(h, &self.device_ctx_gen.to_le_bytes());
        h = fnv_mix(h, &self.arena_id.to_le_bytes());
        h = fnv_mix(h, &self.workspace_va_fingerprint.to_le_bytes());
        h = fnv_mix(h, &(self.block_idx as u64).to_le_bytes());
        h = fnv_mix(h, &self.phase.to_le_bytes());
        h = fnv_mix(h, &self.resolved_impl_id.to_le_bytes());
        h = fnv_mix(h, &self.regime_hash.to_le_bytes());
        h = fnv_mix(h, &self.lora_epoch.to_le_bytes());
        h = fnv_mix(h, &self.scratch_gen.to_le_bytes());
        h = fnv_mix(h, &self.attention_policy_hash.to_le_bytes());
        h = fnv_mix(h, &self.quant_policy_hash.to_le_bytes());
        h = fnv_mix(h, &self.comm_gen.to_le_bytes());
        h = fnv_mix(h, &(self.ordered_physical_ranks.len() as u64).to_le_bytes());
        for &r in &self.ordered_physical_ranks {
            h = fnv_mix(h, &r.to_le_bytes());
        }
        h = fnv_mix(h, &(self.io_sigs.len() as u64).to_le_bytes());
        for sig in &self.io_sigs {
            h = fnv_mix(h, &[sig.dtype as u8]);
            h = fnv_mix(h, &(sig.byte_offset as u64).to_le_bytes());
            h = fnv_mix(h, &sig.storage_fingerprint.to_le_bytes());
            for &d in sig.shape.as_slice() {
                h = fnv_mix(h, &(d as u64).to_le_bytes());
            }
            for &s in sig.strides.as_slice() {
                h = fnv_mix(h, &(s as u64).to_le_bytes());
            }
        }
        fnv_mix(h, &self.captured_scalars_hash.to_le_bytes())
    }
}

/// Ergonomic builder for [`GraphKey`].
#[derive(Debug, Clone)]
pub struct GraphKeyBuilder {
    key: GraphKey,
}

impl GraphKeyBuilder {
    pub fn new(block_idx: usize, phase: u16) -> Self {
        Self {
            key: GraphKey {
                model_instance_id: 0,
                device_ctx_gen: 0,
                arena_id: 0,
                workspace_va_fingerprint: 0,
                block_idx,
                phase,
                resolved_impl_id: 0,
                regime_hash: ExecutionRegime::new("default").hash_u64(),
                lora_epoch: 0,
                scratch_gen: 0,
                attention_policy_hash: 0,
                quant_policy_hash: 0,
                comm_gen: 0,
                ordered_physical_ranks: vec![0],
                io_sigs: Vec::new(),
                captured_scalars_hash: 0,
            },
        }
    }

    pub fn model_instance_id(mut self, id: u64) -> Self {
        self.key.model_instance_id = id;
        self
    }

    pub fn device_ctx_gen(mut self, generation: u64) -> Self {
        self.key.device_ctx_gen = generation;
        self
    }

    pub fn arena_id(mut self, id: u64) -> Self {
        self.key.arena_id = id;
        self
    }

    pub fn workspace_va_fingerprint(mut self, fp: u64) -> Self {
        self.key.workspace_va_fingerprint = fp;
        self
    }

    pub fn resolved_impl_id(mut self, id: u64) -> Self {
        self.key.resolved_impl_id = id;
        self
    }

    pub fn regime(mut self, regime: &ExecutionRegime) -> Self {
        self.key.regime_hash = regime.hash_u64();
        self
    }

    pub fn lora_epoch(mut self, epoch: u64) -> Self {
        self.key.lora_epoch = epoch;
        self
    }

    pub fn scratch_gen(mut self, generation: u64) -> Self {
        self.key.scratch_gen = generation;
        self
    }

    pub fn attention_policy_hash(mut self, hash: u64) -> Self {
        self.key.attention_policy_hash = hash;
        self
    }

    pub fn quant_policy_hash(mut self, hash: u64) -> Self { self.key.quant_policy_hash = hash; self }
    pub fn quant_policy(mut self, policy: &QuantPolicy) -> Self { self.key.quant_policy_hash = quant_policy_hash(policy); self }

    pub fn comm(mut self, comm_gen: u64, ordered_physical_ranks: Vec<u32>) -> Self {
        self.key.comm_gen = comm_gen;
        self.key.ordered_physical_ranks = ordered_physical_ranks;
        self
    }

    pub fn io_sigs(mut self, sigs: Vec<TensorSig>) -> Self {
        self.key.io_sigs = sigs;
        self
    }

    pub fn push_io_sig(mut self, sig: TensorSig) -> Self {
        self.key.io_sigs.push(sig);
        self
    }

    pub fn captured_scalars_f32(mut self, scalars: &[f32]) -> Self {
        let mut h = FNV_OFFSET;
        for &s in scalars {
            h = fnv_mix(h, &s.to_bits().to_le_bytes());
        }
        self.key.captured_scalars_hash = h;
        self
    }

    pub fn build(self) -> GraphKey {
        self.key
    }
}

/// Outcome of executing a lookup/capture against [`GraphOwner`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphLookupOutcome {
    Hit { slot_idx: usize },
    Captured { slot_idx: usize },
}

/// Snapshot telemetry for [`GraphCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphCacheStats {
    pub capacity: usize,
    pub active_slots: usize,
    pub free_slots: usize,
    pub live_owners: usize,
    pub hits: u64,
    pub misses: u64,
    pub captures: u64,
    pub lru_evictions: u64,
    pub owner_drops_freed: u64,
    pub total_retired: u64,
}

type RetireHook<E> = Box<dyn Fn(usize, E) + Send + Sync>;

struct GraphEntry<E> {
    owner_id: u64,
    slot_idx: usize,
    exec: E,
    last_used_tick: u64,
}

struct GraphCacheInner<E> {
    capacity: usize,
    next_owner_id: u64,
    tick: u64,
    free_slots: Vec<usize>,
    entries: HashMap<GraphKey, GraphEntry<E>>,
    live_owners: usize,
    hits: u64,
    misses: u64,
    captures: u64,
    lru_evictions: u64,
    owner_drops_freed: u64,
    total_retired: u64,
    on_retire: Option<RetireHook<E>>,
}

impl<E> GraphCacheInner<E> {
    fn retire_entry(&mut self, entry: GraphEntry<E>) {
        self.free_slots.push(entry.slot_idx);
        self.total_retired += 1;
        if let Some(ref hook) = self.on_retire {
            hook(entry.slot_idx, entry.exec);
        }
    }

    fn evict_lru_slot(&mut self) -> Option<usize> {
        let lru_key = self
            .entries
            .iter()
            .min_by_key(|(_, entry)| entry.last_used_tick)
            .map(|(k, _)| k.clone())?;
        let removed = self.entries.remove(&lru_key)?;
        let slot_idx = removed.slot_idx;
        self.lru_evictions += 1;
        self.retire_entry(removed);
        // `retire_entry` pushed `slot_idx` onto `free_slots`; pop it back to hand to caller.
        let popped = self.free_slots.pop();
        debug_assert_eq!(popped, Some(slot_idx));
        Some(slot_idx)
    }
}

/// Bounded-LRU RAII CUDA/execution graph cache with O(1) free-list slot reclamation (`cr-416`).
///
/// Owners acquired via [`GraphCache::create_owner`] release every slot they hold IMMEDIATELY on
/// `Drop`, preventing slot table exhaustion across recycled/discarded owners.
#[derive(Clone)]
pub struct GraphCache<E> {
    inner: Arc<Mutex<GraphCacheInner<E>>>,
}

impl<E: std::fmt::Debug> std::fmt::Debug for GraphCache<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = self.stats();
        f.debug_struct("GraphCache")
            .field("capacity", &s.capacity)
            .field("active_slots", &s.active_slots)
            .field("free_slots", &s.free_slots)
            .field("live_owners", &s.live_owners)
            .finish()
    }
}

impl<E> GraphCache<E> {
    /// Construct a bounded-LRU RAII graph cache with `capacity` physical slots (`>= 1`).
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        // Pop from back in ascending slot order (`0, 1, 2, ...`).
        let free_slots: Vec<usize> = (0..cap).rev().collect();
        Self {
            inner: Arc::new(Mutex::new(GraphCacheInner {
                capacity: cap,
                next_owner_id: 1,
                tick: 0,
                free_slots,
                entries: HashMap::with_capacity(cap),
                live_owners: 0,
                hits: 0,
                misses: 0,
                captures: 0,
                lru_evictions: 0,
                owner_drops_freed: 0,
                total_retired: 0,
                on_retire: None,
            })),
        }
    }

    /// Attach a retire/fence callback invoked synchronously whenever an executable is evicted or
    /// its [`GraphOwner`] drops (e.g., to wait on its last-launch `CUevent` before
    /// `cuGraphExecDestroy`).
    pub fn with_retire_hook(
        self,
        hook: impl Fn(usize, E) + Send + Sync + 'static,
    ) -> Self {
        {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.on_retire = Some(Box::new(hook));
        }
        self
    }

    /// Mint a new RAII [`GraphOwner`] bound to this cache. Dropping the returned handle
    /// IMMEDIATELY retires all slots captured under that owner and returns them to the free-list.
    pub fn create_owner(&self) -> GraphOwner<E> {
        let owner_id = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let id = inner.next_owner_id;
            inner.next_owner_id = inner.next_owner_id.wrapping_add(1).max(1);
            inner.live_owners += 1;
            id
        };
        GraphOwner {
            owner_id,
            cache: Self {
                inner: Arc::clone(&self.inner),
            },
        }
    }

    /// Snapshot telemetry counters.
    pub fn stats(&self) -> GraphCacheStats {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        GraphCacheStats {
            capacity: inner.capacity,
            active_slots: inner.entries.len(),
            free_slots: inner.free_slots.len(),
            live_owners: inner.live_owners,
            hits: inner.hits,
            misses: inner.misses,
            captures: inner.captures,
            lru_evictions: inner.lru_evictions,
            owner_drops_freed: inner.owner_drops_freed,
            total_retired: inner.total_retired,
        }
    }

    /// Evict least-recently-used entries down to `target_active`, firing retire hooks & freeing slots.
    pub fn trim(&self, target_active: usize) -> usize {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut evicted = 0;
        while inner.entries.len() > target_active {
            let Some(k) = inner.entries.iter().min_by_key(|(_, e)| e.last_used_tick).map(|(k, _)| k.clone()) else { break };
            if let Some(entry) = inner.entries.remove(&k) { inner.lru_evictions += 1; inner.retire_entry(entry); evicted += 1; }
        }
        evicted
    }

    /// Explicitly retire all cached entries across all owners.
    pub fn clear(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let drained: Vec<GraphEntry<E>> = inner.entries.drain().map(|(_, v)| v).collect();
        for entry in drained {
            inner.retire_entry(entry);
        }
    }
}

/// RAII owner handle into a [`GraphCache`]. Dropping a [`GraphOwner`] IMMEDIATELY retires every
/// slot captured by this owner and frees its slot indices for future owners/keys.
pub struct GraphOwner<E> {
    owner_id: u64,
    cache: GraphCache<E>,
}

impl<E> GraphOwner<E> {
    #[inline]
    pub const fn owner_id(&self) -> u64 {
        self.owner_id
    }

    /// Number of currently live slots belonging to this owner.
    pub fn owned_slot_count(&self) -> usize {
        let inner = self.cache.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner
            .entries
            .values()
            .filter(|e| e.owner_id == self.owner_id)
            .count()
    }

    /// Look up `key` or capture a new executable via `capture_fn(slot_idx)`.
    ///
    /// If `key` hits, runs `on_replay(slot_idx, &exec)` and returns [`GraphLookupOutcome::Hit`].
    /// On miss, claims a free slot (or evicts the global LRU entry if at capacity), calls
    /// `capture_fn(slot_idx)`, inserts the executable owned by this handle, and returns
    /// [`GraphLookupOutcome::Captured`].
    pub fn get_or_capture<R>(
        &self,
        key: GraphKey,
        capture_fn: impl FnOnce(usize) -> Result<(E, R)>,
        on_replay: impl FnOnce(usize, &E) -> Result<R>,
    ) -> Result<(GraphLookupOutcome, R)> {
        self.get_or_capture_with(
            key,
            &mut (),
            |slot, _| capture_fn(slot),
            |slot, exec, _| on_replay(slot, exec),
        )
    }

    /// Context-threading variant of [`Self::get_or_capture`] that passes `&mut S` into whichever
    /// of `capture_fn` or `on_replay` executes, eliminating double-mutable-borrow conflicts.
    pub fn get_or_capture_with<S, R>(
        &self,
        key: GraphKey,
        state: &mut S,
        capture_fn: impl FnOnce(usize, &mut S) -> Result<(E, R)>,
        on_replay: impl FnOnce(usize, &E, &mut S) -> Result<R>,
    ) -> Result<(GraphLookupOutcome, R)> {
        // Fast hit check under lock.
        {
            let mut inner = self.cache.inner.lock().unwrap_or_else(|e| e.into_inner());
            if inner.entries.contains_key(&key) {
                inner.tick = inner.tick.wrapping_add(1);
                let now = inner.tick;
                inner.hits += 1;
                let entry = inner.entries.get_mut(&key).expect("entry just checked");
                entry.last_used_tick = now;
                let slot_idx = entry.slot_idx;
                let out = on_replay(slot_idx, &entry.exec, state)?;
                return Ok((GraphLookupOutcome::Hit { slot_idx }, out));
            }
            inner.misses += 1;
        }

        // Acquire a slot index (from O(1) free-list, or global LRU eviction if full).
        let slot_idx = {
            let mut inner = self.cache.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(slot) = inner.free_slots.pop() {
                slot
            } else if let Some(slot) = inner.evict_lru_slot() {
                slot
            } else {
                return Err(Error::Schedule(format!(
                    "GraphCache capacity {} exhausted with no evictable slots",
                    inner.capacity
                )));
            }
        };

        // Run capture outside lock; return slot cleanly if capture fails!
        let (exec, out) = match capture_fn(slot_idx, state) {
            Ok(pair) => pair,
            Err(err) => {
                let mut inner = self.cache.inner.lock().unwrap_or_else(|e| e.into_inner());
                inner.free_slots.push(slot_idx);
                return Err(err);
            }
        };

        {
            let mut inner = self.cache.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.tick = inner.tick.wrapping_add(1);
            let now = inner.tick;
            inner.captures += 1;
            if let Some(prev) = inner.entries.insert(
                key,
                GraphEntry {
                    owner_id: self.owner_id,
                    slot_idx,
                    exec,
                    last_used_tick: now,
                },
            ) {
                inner.retire_entry(prev);
            }
        }
        Ok((GraphLookupOutcome::Captured { slot_idx }, out))
    }

    /// Explicitly retire all slots held by this owner without dropping the handle yet.
    pub fn release_owned_slots(&self) -> usize {
        let mut inner = self.cache.inner.lock().unwrap_or_else(|e| e.into_inner());
        let owned_keys: Vec<GraphKey> = inner
            .entries
            .iter()
            .filter(|(_, e)| e.owner_id == self.owner_id)
            .map(|(k, _)| k.clone())
            .collect();
        let count = owned_keys.len();
        for k in owned_keys {
            if let Some(entry) = inner.entries.remove(&k) {
                inner.retire_entry(entry);
            }
        }
        count
    }
}

impl<E> Drop for GraphOwner<E> {
    fn drop(&mut self) {
        let mut inner = self.cache.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.live_owners = inner.live_owners.saturating_sub(1);
        let owned_keys: Vec<GraphKey> = inner
            .entries
            .iter()
            .filter(|(_, e)| e.owner_id == self.owner_id)
            .map(|(k, _)| k.clone())
            .collect();
        for k in owned_keys {
            if let Some(entry) = inner.entries.remove(&k) {
                inner.owner_drops_freed += 1;
                inner.retire_entry(entry);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    fn sample_key(block: usize, regime: &ExecutionRegime, lora_epoch: u64) -> GraphKey {
        GraphKey::builder(block, 0)
            .model_instance_id(1)
            .device_ctx_gen(1)
            .arena_id(7)
            .workspace_va_fingerprint(0xdead_beef)
            .resolved_impl_id(42)
            .regime(regime)
            .lora_epoch(lora_epoch)
            .scratch_gen(3)
            .attention_policy_hash(9)
            .comm(1, vec![0, 1])
            .push_io_sig(TensorSig::from_contiguous(&[1, 1024, 1536], DType::Bf16, 0).unwrap())
            .captured_scalars_f32(&[1.0, 0.5])
            .build()
    }

    #[test]
    fn graph_key_distinguishes_dense_vs_sparse_regime_and_ref_segment_roles() {
        let dense = ExecutionRegime::new("dense");
        let sparse = ExecutionRegime::new("sparse_step4");
        let k_dense = sample_key(0, &dense, 0);
        let k_sparse = sample_key(0, &sparse, 0);
        assert_ne!(k_dense, k_sparse);
        assert_ne!(k_dense.fingerprint(), k_sparse.fingerprint());

        // Equal total tokens (512 + 256 == 768), DIFFERENT segment role order -> MUST differ!
        let segs_a = ExecutionRegime::new("ref2va").with_segments(vec![
            RefSegmentMeta {
                role_tag: 1,
                token_len: 512,
                start_offset: 0,
            },
            RefSegmentMeta {
                role_tag: 2,
                token_len: 256,
                start_offset: 512,
            },
        ]);
        let segs_b = ExecutionRegime::new("ref2va").with_segments(vec![
            RefSegmentMeta {
                role_tag: 2,
                token_len: 256,
                start_offset: 0,
            },
            RefSegmentMeta {
                role_tag: 1,
                token_len: 512,
                start_offset: 256,
            },
        ]);
        let k_a = sample_key(0, &segs_a, 0);
        let k_b = sample_key(0, &segs_b, 0);
        assert_ne!(k_a, k_b);
        assert_ne!(k_a.fingerprint(), k_b.fingerprint());

        // LoRA A -> B -> A epoch bump produces distinct key.
        assert_ne!(sample_key(0, &dense, 1), sample_key(0, &dense, 2));
    }

    #[test]
    fn bounded_2_slot_graph_cache_frees_discarded_owners_so_3rd_distinct_key_succeeds() {
        // Reproduces and closes Codex's 2-slot table exhaustion bug:
        // Two discarded owners on a 2-slot cache MUST immediately return their slots on Drop
        // so a 3rd distinct owner & key succeeds with zero leaked slots or handles!
        let retired = Arc::new(AtomicUsize::new(0));
        let retired_cb = Arc::clone(&retired);
        let cache: GraphCache<String> = GraphCache::new(2).with_retire_hook(move |_slot, _exec| {
            retired_cb.fetch_add(1, Ordering::AcqRel);
        });

        let r0 = ExecutionRegime::new("regime_0");
        let r1 = ExecutionRegime::new("regime_1");
        let r2 = ExecutionRegime::new("regime_2");

        {
            let owner_a = cache.create_owner();
            let owner_b = cache.create_owner();

            let (out_a, val_a) = owner_a
                .get_or_capture(
                    sample_key(0, &r0, 0),
                    |slot| Ok((format!("exec_a_{slot}"), 10)),
                    |_slot, _| Ok(10),
                )
                .unwrap();
            assert!(matches!(out_a, GraphLookupOutcome::Captured { .. }));
            assert_eq!(val_a, 10);

            let (out_b, val_b) = owner_b
                .get_or_capture(
                    sample_key(1, &r1, 0),
                    |slot| Ok((format!("exec_b_{slot}"), 20)),
                    |_slot, _| Ok(20),
                )
                .unwrap();
            assert!(matches!(out_b, GraphLookupOutcome::Captured { .. }));
            assert_eq!(val_b, 20);
            assert_eq!(cache.stats().active_slots, 2);
            assert_eq!(cache.stats().free_slots, 0);
            // Both owner_a and owner_b drop right here!
        }

        // Immediately after dropping owner_a and owner_b, BOTH slots are retired & free!
        let st = cache.stats();
        assert_eq!(st.active_slots, 0);
        assert_eq!(st.free_slots, 2);
        assert_eq!(st.live_owners, 0);
        assert_eq!(st.owner_drops_freed, 2);
        assert_eq!(retired.load(Ordering::Acquire), 2);

        // 3rd distinct owner & key acquires a clean freed slot and replays cleanly!
        let owner_c = cache.create_owner();
        let k_c = sample_key(2, &r2, 0);
        let (out_c1, _) = owner_c
            .get_or_capture(
                k_c.clone(),
                |slot| Ok((format!("exec_c_{slot}"), 30)),
                |_slot, _| Ok(30),
            )
            .unwrap();
        assert!(matches!(out_c1, GraphLookupOutcome::Captured { .. }));
        let (out_c2, val_c2) = owner_c
            .get_or_capture(
                k_c,
                |_| unreachable!("second call must hit cache"),
                |_slot, _| Ok(31),
            )
            .unwrap();
        assert!(matches!(out_c2, GraphLookupOutcome::Hit { .. }));
        assert_eq!(val_c2, 31);
        assert_eq!(cache.stats().active_slots, 1);
        assert_eq!(cache.stats().hits, 1);
    }

    #[test]
    fn bounded_lru_recycles_more_distinct_keys_than_slot_limit_without_growth() {
        let retired = Arc::new(AtomicUsize::new(0));
        let retired_cb = Arc::clone(&retired);
        let cache: GraphCache<usize> = GraphCache::new(2).with_retire_hook(move |_slot, _exec| {
            retired_cb.fetch_add(1, Ordering::AcqRel);
        });
        let owner = cache.create_owner();

        for i in 0..6usize {
            let reg = ExecutionRegime::new(format!("r_{i}"));
            let (outcome, _) = owner
                .get_or_capture(sample_key(i, &reg, 0), |slot| Ok((slot, i)), |_, _| Ok(i))
                .unwrap();
            assert!(matches!(outcome, GraphLookupOutcome::Captured { .. }));
            assert!(cache.stats().active_slots <= 2);
        }
        let st = cache.stats();
        assert_eq!(st.active_slots, 2);
        assert_eq!(st.lru_evictions, 4);
        assert_eq!(retired.load(Ordering::Acquire), 4);
    }

    #[test]
    fn tensor_sig_distinguishes_distinct_persistent_allocations_with_same_shape() {
        let ctx1 = crate::v1::ctx::StepCtx::new(64 * 1024);
        let ctx2 = crate::v1::ctx::StepCtx::new(64 * 1024);
        let a = ctx1.alloc_persistent([64, 128], DType::F32).unwrap();
        let a_clone = a.clone();
        let b_same_ctx = ctx1.alloc_persistent([64, 128], DType::F32).unwrap();
        let b_other_ctx = ctx2.alloc_persistent([64, 128], DType::F32).unwrap();

        let sig_a = TensorSig::from_tensor(&a, 0);
        let sig_a_clone = TensorSig::from_tensor(&a_clone, 0);
        let sig_b_same = TensorSig::from_tensor(&b_same_ctx, 0);
        let sig_b_other = TensorSig::from_tensor(&b_other_ctx, 0);

        assert_eq!(sig_a, sig_a_clone);
        assert_ne!(sig_a.storage_fingerprint, 0);
        assert_ne!(
            sig_a, sig_b_same,
            "fresh persistent tensor on same StepCtx must have distinct TensorSig"
        );
        assert_ne!(
            sig_a, sig_b_other,
            "fresh persistent tensor on different StepCtx must have distinct TensorSig"
        );

        let k_a = GraphKey::builder(0, 0).push_io_sig(sig_a).build();
        let k_a2 = GraphKey::builder(0, 0).push_io_sig(sig_a_clone).build();
        let k_b = GraphKey::builder(0, 0).push_io_sig(sig_b_other).build();
        assert_eq!(k_a.fingerprint(), k_a2.fingerprint());
        assert_ne!(k_a.fingerprint(), k_b.fingerprint());
    }
}
