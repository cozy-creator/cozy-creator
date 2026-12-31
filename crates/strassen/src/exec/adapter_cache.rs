//! Adapters (LoRA, DoRA) merged into weights: what applies to a weight, the CPU merge, and the
//! copies of merged weights kept in RAM.
//!
//! A GPU engine merges a weight where it lands, right after its checkpoint bytes are uploaded
//! (`gpu_merge`). It keeps a copy in RAM only for weights that are streamed every step. A CPU engine
//! merges when it loads the weight. Neither falls back to the other.
//!
//! [`BakedWeightKey`] names the store, its revision and the adapter stack, so a copy is never used
//! for another checkpoint or another set of adapters.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use serde::{Deserialize, Serialize};

use crate::{Memory, ShortAt, Shortage};
use crate::exec::executor::ExecError;
use crate::exec::graph::{DType, WeightEncoding, nvfp4_scale_at};
use crate::adapter::{LoraDelta, LoraEpochDigest, LoraSet};

/// Default host-memory budget for [`BakedWeightCache`] (`2 GiB`).
pub const DEFAULT_BAKED_WEIGHT_CACHE_BYTES: usize = 2 * 1024 * 1024 * 1024;

static NEXT_SOURCE_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

/// Allocate a process-global, non-recycled monotonic weight-source instance identifier so
/// distinct checkpoint stores sharing one [`BakedWeightCache`] can never collide (`cr-444` P0-1).
#[inline]
pub fn next_source_instance_id() -> u64 {
    NEXT_SOURCE_INSTANCE_ID.fetch_add(1, Ordering::Relaxed)
}

/// Deterministic 256-bit digest of an ordered active [`LoraSet`] (`[0u8; 32]` iff empty or all
/// adapters have zero strength).
pub fn compute_lora_set_digest(loras: &LoraSet) -> [u8; 32] {
    lora_epoch_digest_to_bytes(loras.epoch_digest())
}

#[inline]
fn lora_epoch_digest_to_bytes(digest: LoraEpochDigest) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, word) in digest.0.iter().enumerate() {
        out[i * 8..(i + 1) * 8].copy_from_slice(&word.to_le_bytes());
    }
    out
}

/// Deterministic 256-bit digest over an ordered stack of `(overlay_name, slot_filter, loras)`
/// active adapters (`[0u8; 32]` when no active adapters exist).
pub fn compute_adapter_stack_digest<'a>(
    stack: impl IntoIterator<Item = (&'a str, Option<&'a str>, &'a LoraSet)>,
) -> [u8; 32] {
    let active: Vec<_> = stack
        .into_iter()
        .filter_map(|(name, slot_filter, loras)| {
            let d = loras.epoch_digest();
            (!d.is_zero()).then_some((name, slot_filter, d))
        })
        .collect();
    if active.is_empty() {
        return [0u8; 32];
    }
    const SEEDS: [u64; 4] = [
        0xcbf2_9ce4_8422_2325,
        0x8422_2325_cbf2_9ce4,
        0x9e37_79b9_7f4a_7c15,
        0xbf58_476d_1ce4_e5b9,
    ];
    const PRIMES: [u64; 4] = [
        0x0000_0100_0000_01b3,
        0x0000_0100_0000_01c9,
        0x0000_0100_0000_01df,
        0x0000_0100_0000_01f3,
    ];
    let mut state = SEEDS;
    let mix_u64 = |st: &mut [u64; 4], v: u64| {
        for (lane, slot) in st.iter_mut().enumerate() {
            *slot ^= v.wrapping_add((lane as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            *slot = slot
                .wrapping_mul(PRIMES[lane])
                .rotate_left(11 + (lane as u32) * 5);
        }
    };
    let mix_str = |st: &mut [u64; 4], s: &str| {
        mix_u64(st, s.len() as u64);
        let mut chunks = s.as_bytes().chunks_exact(8);
        for c in chunks.by_ref() {
            mix_u64(
                st,
                u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]),
            );
        }
        if !chunks.remainder().is_empty() {
            let mut tail = [0u8; 8];
            tail[..chunks.remainder().len()].copy_from_slice(chunks.remainder());
            mix_u64(st, u64::from_le_bytes(tail));
        }
    };

    mix_u64(&mut state, active.len() as u64);
    for (name, slot_filter, d) in active {
        mix_str(&mut state, name);
        mix_str(&mut state, slot_filter.unwrap_or("*"));
        for w in d.0 {
            mix_u64(&mut state, w);
        }
    }

    let mut out = [0u8; 32];
    for (i, &lane) in state.iter().enumerate() {
        let z = (lane ^ (lane >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let z = z ^ (z >> 31);
        out[i * 8..(i + 1) * 8].copy_from_slice(&z.to_le_bytes());
    }
    if out == [0u8; 32] {
        out[0] = 1;
    }
    out
}

/// Cache key uniquely identifying one baked weight tensor bound to its owning source instance,
/// base revision, LoRA epoch, 256-bit adapter content digest, encoding, and conversion policy.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BakedWeightKey {
    pub source_id: u64,
    pub base_revision: u64,
    pub slot: String,
    pub key: String,
    pub lora_epoch: u64,
    pub adapter_digest: [u8; 32],
    pub encoding: WeightEncoding,
    pub conversion_policy: u8,
}

impl BakedWeightKey {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        source_id: u64,
        base_revision: u64,
        slot: impl Into<String>,
        key: impl Into<String>,
        lora_epoch: u64,
        adapter_digest: [u8; 32],
        encoding: WeightEncoding,
        conversion_policy: u8,
    ) -> Self {
        Self {
            source_id,
            base_revision,
            slot: slot.into(),
            key: key.into(),
            lora_epoch,
            adapter_digest,
            encoding,
            conversion_policy,
        }
    }
}

/// Telemetry snapshot for [`BakedWeightCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BakedWeightCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub bakes: u64,
    pub gpu_bakes: u64,
    pub cpu_bakes: u64,
    pub evictions: u64,
    pub stale_rejections: u64,
    /// Live cached payloads plus invalidated payloads still borrowed by readers.
    pub current_bytes: usize,
    pub max_bytes: usize,
    pub entries: usize,
}

struct CacheInner {
    access_seq: u64,
    dynamic_host_ceiling: Option<usize>,
    entries: HashMap<BakedWeightKey, (Arc<Vec<u8>>, u64)>,
    lru: BTreeMap<u64, BakedWeightKey>,
    retired: Vec<(Weak<Vec<u8>>, usize)>,
    stats: BakedWeightCacheStats,
}

impl CacheInner {
    fn new(max_bytes: usize, dynamic_host_ceiling: Option<usize>) -> Self {
        Self {
            access_seq: 0,
            dynamic_host_ceiling,
            entries: HashMap::new(),
            lru: BTreeMap::new(),
            retired: Vec::new(),
            stats: BakedWeightCacheStats {
                max_bytes,
                ..Default::default()
            },
        }
    }

    fn next_seq(&mut self) -> u64 {
        self.access_seq = self.access_seq.wrapping_add(1);
        self.access_seq
    }

    // A DMA reader may outlive a binding change. Revoke lookup immediately
    // without crediting memory until the last reader releases the allocation.
    fn reap_retired(&mut self) {
        self.retired.retain(|(weak, len)| {
            if weak.strong_count() > 0 {
                return true;
            }
            self.stats.current_bytes -= len;
            false
        });
    }

    fn remove_key(&mut self, key: &BakedWeightKey) -> bool {
        let Some((bytes, seq)) = self.entries.remove(key) else {
            return false;
        };
        self.lru.remove(&seq);
        if Arc::strong_count(&bytes) > 1 {
            self.retired.push((Arc::downgrade(&bytes), bytes.len()));
        } else {
            self.stats.current_bytes -= bytes.len();
        }
        self.stats.entries = self.entries.len();
        true
    }

    fn oldest_unborrowed(&self) -> Option<BakedWeightKey> {
        let unborrowed = |k: &&BakedWeightKey| self.entries.get(*k).is_some_and(|(v, _)| Arc::strong_count(v) == 1);
        self.lru.values().find(unborrowed).cloned()
    }

    /// Drops the oldest entries until the machine has `enough` RAM. What is borrowed stays: dropping it would free
    /// nothing, and a plan that holds its copies counts on them.
    fn make_room_in_ram(&mut self, enough: impl Fn() -> bool) -> bool {
        while !enough() {
            let Some(victim) = self.oldest_unborrowed() else {
                return false;
            };
            self.remove_key(&victim);
            self.stats.evictions = self.stats.evictions.saturating_add(1);
        }
        true
    }

    fn insert(&mut self, key: BakedWeightKey, bytes: Arc<Vec<u8>>) -> Result<(), ExecError> {
        let len = bytes.len();
        if self.stats.max_bytes == 0 || len > self.stats.max_bytes {
            // Oversized individual weights are served by the existing streaming path.
            return Ok(());
        }
        self.reap_retired();
        self.remove_key(&key);
        while self.stats.current_bytes.saturating_add(len) > self.stats.max_bytes {
            let Some(victim) = self.oldest_unborrowed() else {
                let free = self.stats.max_bytes.saturating_sub(self.stats.current_bytes) as u64;
                return Err(ExecError::OutOfMemory {
                    location: "baked weight cache: host buffers still in use".into(),
                    requested_bytes: len as u64,
                    available_bytes: free,
                    short: Shortage {
                        asked: Some(len as u64),
                        free: Some(free),
                        reserved: Some(self.stats.current_bytes as u64),
                        limit: Some(self.stats.max_bytes as u64),
                        ..Shortage::of(Memory::Ram, ShortAt::Lora)
                    },
                });
            };
            self.remove_key(&victim);
            self.stats.evictions = self.stats.evictions.saturating_add(1);
        }
        // Under multi-process / container cgroup memory pressure (e.g. 2-GPU Ulysses upscale with
        // a 5.8 GiB rank-576 LoRA on a 62 GB cgroup host), re-check live OS/cgroup headroom before
        // retaining additional baked host copies, or skip host caching (the caller still holds
        // `Arc<Vec<u8>>` for immediate H2D upload). This copy is in RAM already, so it counts.
        if self.dynamic_host_ceiling.is_some() && !self.make_room_in_ram(varena::live_host_ram_suffices) {
            return Ok(());
        }
        let seq = self.next_seq();
        self.stats.current_bytes = self.stats.current_bytes.saturating_add(len);
        self.lru.insert(seq, key.clone());
        self.entries.insert(key, (bytes, seq));
        self.stats.entries = self.entries.len();
        Ok(())
    }
}

/// Thread-safe, byte-bounded LRU cache of baked weights keyed by [`BakedWeightKey`].
pub struct BakedWeightCache {
    inner: Mutex<CacheInner>,
}

impl Default for BakedWeightCache {
    fn default() -> Self {
        let ceiling =
            varena::compute_host_cache_limit_bytes(varena::detect_total_host_ram_bytes(), None)
                .max(DEFAULT_BAKED_WEIGHT_CACHE_BYTES);
        Self::with_dynamic_host_ceiling(DEFAULT_BAKED_WEIGHT_CACHE_BYTES, ceiling)
    }
}

impl BakedWeightCache {
    /// Create a hard-capped [`BakedWeightCache`] with fixed upper limit `max_bytes`.
    pub fn new(max_bytes: usize) -> Self {
        Self {
            inner: Mutex::new(CacheInner::new(max_bytes, None)),
        }
    }

    /// Create a [`BakedWeightCache`] starting at `initial_bytes` that may grow up to
    /// `host_ceiling_bytes` (checked against live `MemAvailable` admission) when an active
    /// plan's adapted weights exceed `initial_bytes` (`A9`).
    pub fn with_dynamic_host_ceiling(initial_bytes: usize, host_ceiling_bytes: usize) -> Self {
        let cap = host_ceiling_bytes.max(initial_bytes);
        Self {
            inner: Mutex::new(CacheInner::new(initial_bytes, Some(cap))),
        }
    }

    #[inline]
    pub fn max_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stats
            .max_bytes
    }

    /// Bytes that can be kept for a plan that misses `missing`, counting entries nobody borrows as
    /// free. Grows up to the host ceiling, but only if that makes all of `missing` fit.
    #[cfg(any(feature = "cuda", test))]
    pub(crate) fn room_for_plan(&self, missing: usize) -> usize {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.reap_retired();
        let free = inner
            .stats
            .max_bytes
            .saturating_sub(inner.stats.current_bytes);
        let room = inner
            .entries
            .values()
            .filter(|(bytes, _)| Arc::strong_count(bytes) == 1)
            .fold(free, |room, (bytes, _)| room.saturating_add(bytes.len()));
        let grow = missing.saturating_sub(room);
        let grown = inner.stats.max_bytes.saturating_add(grow);
        if grow == 0
            || inner.dynamic_host_ceiling.is_none_or(|c| grown > c)
            || !varena::global_pinned_host_budget().may_return(grow)
        {
            return room;
        }
        inner.stats.max_bytes = grown;
        missing
    }

    /// Whether the machine has memory for `bytes` more right now.
    #[cfg(feature = "cuda")]
    pub(crate) fn admits(&self, bytes: usize) -> bool {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.dynamic_host_ceiling.is_none() || varena::global_pinned_host_budget().may_return(bytes)
    }

    /// Drops entries that nobody reads, the longest unread first, until `bytes` are free. They can be made again. Returns how many went.
    pub fn give_ram(&self, bytes: u64) -> u64 {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let before = inner.stats.current_bytes;
        let gone = |inner: &CacheInner| (before - inner.stats.current_bytes) as u64;
        while gone(&inner) < bytes {
            let Some(oldest) = inner.oldest_unborrowed() else { break };
            inner.remove_key(&oldest);
            inner.stats.evictions = inner.stats.evictions.saturating_add(1);
        }
        let gave = gone(&inner);
        drop(inner);
        if gave > 0 {
            platform::heap::give_back();
        }
        gave
    }

    pub fn get(&self, key: &BakedWeightKey) -> Option<Arc<Vec<u8>>> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(&(_, old_seq)) = inner.entries.get(key) else {
            inner.stats.misses = inner.stats.misses.saturating_add(1);
            return None;
        };
        let new_seq = inner.next_seq();
        inner.lru.remove(&old_seq);
        inner.lru.insert(new_seq, key.clone());
        let entry = inner.entries.get_mut(key)?;
        entry.1 = new_seq;
        let bytes = Arc::clone(&entry.0);
        inner.stats.hits = inner.stats.hits.saturating_add(1);
        Some(bytes)
    }

    /// Offer an optional cache entry. Decline when outstanding readers occupy the budget.
    pub fn insert(&self, key: BakedWeightKey, bytes: Arc<Vec<u8>>) {
        let _ = self
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, bytes);
    }

    /// Return cached bytes on hit, or run `bake` outside the lock on miss and re-verify
    /// `is_fresh()` before inserting into the cache so stale in-flight bakes are rejected.
    pub fn get_or_bake_checked(
        &self,
        key: BakedWeightKey,
        is_fresh: impl Fn() -> bool,
        bake: impl FnOnce() -> Result<Vec<u8>, ExecError>,
    ) -> Result<Arc<Vec<u8>>, ExecError> {
        if let Some(hit) = self.get(&key) {
            return Ok(hit);
        }
        let arc = Arc::new(bake()?);
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if !is_fresh() {
            inner.stats.stale_rejections = inner.stats.stale_rejections.saturating_add(1);
            return Err(ExecError::Backend {
                context: format!("baked_weight_cache({}:{})", key.slot, key.key),
                detail:
                    "stale in-flight adapter bake rejected: base revision or lora epoch changed"
                        .to_owned(),
            });
        }
        inner.stats.bakes = inner.stats.bakes.saturating_add(1);
        inner.stats.cpu_bakes = inner.stats.cpu_bakes.saturating_add(1);
        // Another loader may have finished this exact bake while our lock
        // was released. Preserve its readers and avoid charging it twice.
        if let Some((published, _)) = inner.entries.get(&key) {
            return Ok(Arc::clone(published));
        }
        inner.insert(key, Arc::clone(&arc))?;
        Ok(arc)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn count_gpu_merge(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.stats.bakes = inner.stats.bakes.saturating_add(1);
        inner.stats.gpu_bakes = inner.stats.gpu_bakes.saturating_add(1);
    }

    /// Remove all entries belonging strictly to `source_id`, leaving other sources untouched.
    pub fn invalidate_source(&self, source_id: u64) -> usize {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let stale: Vec<_> = inner
            .entries
            .keys()
            .filter(|k| k.source_id == source_id)
            .cloned()
            .collect();
        stale.into_iter().filter(|k| inner.remove_key(k)).count()
    }

    pub fn clear(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.reap_retired();
        let keys: Vec<_> = inner.entries.keys().cloned().collect();
        for key in keys {
            inner.remove_key(&key);
        }
    }

    pub fn stats(&self) -> BakedWeightCacheStats {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.reap_retired();
        inner.stats
    }
}

/// The adapters that apply to one weight, and where its merged copy is kept in RAM.
pub struct WeightAdapters {
    name: String,
    module: String,
    encoding: WeightEncoding,
    bytes: usize,
    shape: (usize, usize),
    /// In merge order. Each has at least one delta for `module`.
    sets: Vec<Arc<LoraSet>>,
    cache: Arc<BakedWeightCache>,
    cache_key: BakedWeightKey,
}

impl WeightAdapters {
    /// `None` if none of `sets` changes the weight.
    pub(crate) fn new(
        cache_key: BakedWeightKey,
        module: &str,
        bytes: usize,
        sets: Vec<Arc<LoraSet>>,
        cache: Arc<BakedWeightCache>,
    ) -> Option<Self> {
        let sets: Vec<_> = sets
            .into_iter()
            .filter(|set| !set.deltas_for(module).is_empty())
            .collect();
        let shape = {
            let first = sets.first()?.deltas_for(module)[0];
            (first.out_features, first.in_features)
        };
        Some(Self {
            name: format!("{}:{}", cache_key.slot, cache_key.key),
            module: module.to_owned(),
            encoding: cache_key.encoding,
            bytes,
            shape,
            sets,
            cache,
            cache_key,
        })
    }

    /// The merged weight, if RAM has it.
    pub(crate) fn ram_copy(&self) -> Option<Arc<Vec<u8>>> {
        self.cache.get(&self.cache_key)
    }

    /// The merged weight for a CPU engine.
    pub(crate) fn merged_on_cpu(
        &self,
        is_fresh: impl Fn() -> bool,
        base: impl FnOnce() -> Result<Vec<u8>, ExecError>,
    ) -> Result<Arc<Vec<u8>>, ExecError> {
        self.cache
            .get_or_bake_checked(self.cache_key.clone(), is_fresh, || {
                let mut bytes = base()?;
                if self.one_refit() {
                    let deltas = &self.passes()[0];
                    return bake_quantized_stack(self.encoding, deltas, &self.module, &bytes, self.rounding(0, 0))
                        .map_err(|e| self.explain(e));
                }
                let spec = DenseWeightSpec::new(self.encoding, self.shape.0, self.shape.1);
                for (pass, set) in self.sets.iter().enumerate() {
                    bytes = if self.encoding == WeightEncoding::Int8 {
                        let (rows, cols) = self.shape;
                        bake_int8_convrot_cpu(set, &self.module, &bytes, rows, cols, self.rounding(pass, 0))
                    } else {
                        bake_weight_bytes(set, &self.module, &bytes, spec)
                    }
                    .map_err(|e| self.explain(e))?;
                }
                Ok(bytes)
            })
    }

    /// `err` with the LoRAs being merged, the weight, and what to do about it.
    pub(crate) fn explain(&self, err: ExecError) -> ExecError {
        let mut names: Vec<&str> = Vec::new();
        for delta in self.passes().into_iter().flatten() {
            if !names.contains(&delta.adapter_name) {
                names.push(delta.adapter_name);
            }
        }
        let what = format!(
            "merging LoRA {} into {}",
            names.join(" and LoRA "),
            self.name
        );
        const WITHOUT: &str = "Render without the LoRA, or with another version of it.";
        match err {
            ExecError::OutOfMemory {
                location,
                requested_bytes,
                available_bytes,
                short,
            } => ExecError::OutOfMemory {
                location: format!(
                    "{location}, {what} (render a smaller or shorter output, or without the LoRA)"
                ),
                requested_bytes,
                available_bytes,
                short: Shortage { at: ShortAt::Lora, ..short },
            },
            ExecError::Unsupported { detail, .. } => ExecError::Unsupported {
                context: what,
                detail: format!("{detail}. {WITHOUT}"),
            },
            ExecError::Backend { detail, .. } => ExecError::Backend {
                context: what,
                detail: format!("{detail}. {WITHOUT}"),
            },
            other => other,
        }
    }

    /// How `pass` rounds, and in it the rewrite by `delta` alone if there is one for each.
    pub(crate) fn rounding(&self, pass: usize, delta: usize) -> MergeRounding {
        MergeRounding::new(&self.module, pass, delta)
    }

    /// All of FP8's, NVFP4's and W4A8's adapters are added before one requantization.
    fn one_refit(&self) -> bool {
        matches!(self.encoding, WeightEncoding::Fp8 | WeightEncoding::NvFp4 | WeightEncoding::W4a8)
    }

    /// The deltas, grouped by how many times the weight is rewritten.
    pub(crate) fn passes(&self) -> Vec<Vec<LoraDelta<'_>>> {
        let sets = self.sets.iter().map(|set| set.deltas_for(&self.module));
        if self.one_refit() {
            vec![sets.flatten().collect()]
        } else {
            sets.collect()
        }
    }
}

#[cfg(feature = "cuda")]
impl WeightAdapters {
    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    pub(crate) fn encoding(&self) -> WeightEncoding {
        self.encoding
    }


    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    pub(crate) fn shape(&self) -> (usize, usize) {
        self.shape
    }

    pub(crate) fn shape_i32(&self) -> Result<(i32, i32), ExecError> {
        match (i32::try_from(self.shape.0), i32::try_from(self.shape.1)) {
            (Ok(rows), Ok(cols)) => Ok((rows, cols)),
            _ => Err(ExecError::Backend {
                context: self.name.clone(),
                detail: format!("shape {:?} exceeds i32::MAX", self.shape),
            }),
        }
    }

    /// The largest total rank merged at once.
    pub(crate) fn max_rank(&self) -> usize {
        self.passes()
            .iter()
            .map(|deltas| deltas.iter().map(|d| d.rank).sum())
            .max()
            .unwrap_or(0)
    }

    pub(crate) fn cache(&self) -> &Arc<BakedWeightCache> {
        &self.cache
    }

    pub(crate) fn count_gpu_merge(&self) {
        self.cache.count_gpu_merge();
    }

    /// Stores the merged weight and returns it, unless the cache has no room for it.
    pub(crate) fn keep_in_ram(&self, merged: Vec<u8>) -> Option<Arc<Vec<u8>>> {
        self.cache.insert(self.cache_key.clone(), Arc::new(merged));
        self.ram_copy()
    }
}

/// Logical 2D weight shape and encoding metadata needed to apply a LoRA/DoRA delta safely.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DenseWeightSpec {
    pub encoding: WeightEncoding,
    pub out_features: usize,
    pub in_features: usize,
}

impl DenseWeightSpec {
    pub const fn new(encoding: WeightEncoding, out_features: usize, in_features: usize) -> Self {
        Self {
            encoding,
            out_features,
            in_features,
        }
    }

    pub const fn dense_dtype(self) -> Option<DType> {
        match self.encoding {
            WeightEncoding::Bf16 => Some(DType::Bf16),
            WeightEncoding::F16 => Some(DType::Fp16),
            WeightEncoding::F32 => Some(DType::F32),
            _ => None,
        }
    }
}

/// Block size of canonical `int8.convrot` orthonormal regular Hadamard rotation (`H4^⊗4 / 16`).
pub const INT8_CONVROT_BLOCK: usize = 256;
/// Block size of canonical `nvfp4` group-16 E2M1 block scaling.
pub const NVFP4_BLOCK: usize = 16;
const INT8_CONVROT_SCALE_FLOOR: f32 = 1e-12;
const FP8_E4M3_MAX: f32 = 448.0;
const FP8_ROW_SCALE_FLOOR: f32 = 1e-12;
const NVFP4_LEVELS: f32 = FP8_E4M3_MAX * 6.0;

/// Exact OCP E4M3FN decode matching `crates/strassen-kernels/csrc/custom/lora_bake.cu::decode_e4m3`.
#[inline]
pub fn decode_e4m3_f32(code: u8) -> f32 {
    let abs_code = u32::from(code & 0x7F);
    let field = abs_code >> 3;
    let mant = abs_code & 0x7;
    let mag = if abs_code == 0x7F {
        FP8_E4M3_MAX
    } else if field == 0 {
        (mant as f32) * 0.001_953_125
    } else {
        ((mant + 8) as f32) * f32::from_bits((field + 117) << 23)
    };
    if (code & 0x80) != 0 { -mag } else { mag }
}

/// Exact OCP E4M3FN nearest-even encode matching `lora_bake.cu::encode_e4m3_nearest`.
#[inline]
pub fn encode_e4m3_nearest(val: f32) -> u8 {
    if val.is_nan() {
        return 0;
    }
    let sign = if val < 0.0 { 0x80u8 } else { 0x00u8 };
    let mag = val.abs();
    if mag >= FP8_E4M3_MAX {
        return sign | 0x7E;
    }
    if mag < 0.015_625 {
        let c = (mag * 512.0).round_ties_even() as u32;
        return sign | (c as u8);
    }
    let bits = mag.to_bits();
    let lsb = (bits >> 20) & 1;
    let rounded = (bits + (0x7_FFFF + lsb)) >> 20;
    let code = rounded.saturating_sub(960).min(126) as u8;
    sign | code
}

/// Smallest positive E4M3FN code whose decoded value is `>= need` (matching `lora_bake.cu::e4m3_at_least`).
#[inline]
fn e4m3_at_least(need: f32) -> u8 {
    if !(need > 0.0) {
        return 0;
    }
    if need < 0.015_625 {
        return ((need * 512.0).ceil() as i32).clamp(0, 126) as u8;
    }
    if need >= FP8_E4M3_MAX {
        return 126;
    }
    let bits = (need.to_bits() + 0xF_FFFF) & 0xFFF0_0000;
    let normal = (((bits >> 23) as i32 - 120) << 3) | (((bits >> 20) & 7) as i32);
    normal.clamp(0, 126) as u8
}

/// Exact E2M1 nibble decode matching `lora_bake.cu::decode_e2m1`.
#[inline]
pub fn decode_e2m1_f32(code: u8) -> f32 {
    let mag = match code & 7 {
        0 => 0.0,
        1 => 0.5,
        2 => 1.0,
        3 => 1.5,
        4 => 2.0,
        5 => 3.0,
        6 => 4.0,
        _ => 6.0,
    };
    if (code & 8) != 0 { -mag } else { mag }
}

/// Exact E2M1 nearest-even encode matching `lora_bake.cu::encode_e2m1_nearest`.
#[inline]
pub fn encode_e2m1_nearest(val: f32, preserve_neg_zero: bool) -> u8 {
    if val.is_nan() {
        return 0;
    }
    let mag = val.abs();
    let mut c = 0u8;
    if mag > 0.25 {
        c = 1;
    }
    if mag >= 0.75 {
        c = 2;
    }
    if mag > 1.25 {
        c = 3;
    }
    if mag >= 1.75 {
        c = 4;
    }
    if mag > 2.50 {
        c = 5;
    }
    if mag >= 3.50 {
        c = 6;
    }
    if mag > 5.00 {
        c = 7;
    }
    let neg = if c == 0 && mag <= 1e-5 {
        preserve_neg_zero
    } else {
        val.is_sign_negative()
    };
    c | if neg { 8 } else { 0 }
}

/// Encode a row-major `[out_features, in_features]` F32 matrix into canonical packed
/// `fp8.rowwise` (`WeightEncoding::Fp8::quant_layout`) bytes.
pub fn encode_fp8_rowwise_packed(
    weights_f32: &[f32],
    out_features: usize,
    in_features: usize,
) -> Result<Vec<u8>, ExecError> {
    if out_features == 0 || in_features == 0 {
        return Err(ExecError::Unsupported {
            context: "encode_fp8_rowwise_packed".to_owned(),
            detail: format!("shape [{out_features}, {in_features}] must be non-zero"),
        });
    }
    let elem_count = out_features
        .checked_mul(in_features)
        .ok_or_else(|| ExecError::Backend {
            context: "encode_fp8_rowwise_packed".to_owned(),
            detail: "weight size overflow".to_owned(),
        })?;
    if weights_f32.len() != elem_count {
        return Err(ExecError::ByteLengthMismatch {
            context: "encode_fp8_rowwise_packed".to_owned(),
            expected: elem_count * 4,
            actual: weights_f32.len() * 4,
        });
    }
    let layout = WeightEncoding::Fp8
        .quant_layout(&[out_features, in_features])
        .ok_or_else(|| ExecError::Backend {
            context: "encode_fp8_rowwise_packed".to_owned(),
            detail: format!("invalid shape [{out_features}, {in_features}]"),
        })?;
    let total_bytes = usize::try_from(layout.bytes).map_err(|_| ExecError::Backend {
        context: "encode_fp8_rowwise_packed".to_owned(),
        detail: "packed byte size overflows usize".to_owned(),
    })?;
    let scale_off = layout.offset("scale").expect("fp8 layout has scale") as usize;
    let mut packed = vec![0u8; total_bytes];
    for r in 0..out_features {
        let src_row = &weights_f32[r * in_features..(r + 1) * in_features];
        let row_amax = src_row.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
        let scale = (row_amax / FP8_E4M3_MAX).max(FP8_ROW_SCALE_FLOOR);
        packed[scale_off + r * 4..scale_off + (r + 1) * 4].copy_from_slice(&scale.to_le_bytes());
        let dst_row = &mut packed[r * in_features..(r + 1) * in_features];
        for (dst, &v) in dst_row.iter_mut().zip(src_row) {
            *dst = encode_e4m3_nearest(v / scale);
        }
    }
    Ok(packed)
}

/// Decode canonical packed `fp8.rowwise` bytes (`WeightEncoding::Fp8::quant_layout`) back into
/// row-major `[out_features, in_features]` F32 weights.
pub fn decode_fp8_rowwise_packed(
    packed: &[u8],
    out_features: usize,
    in_features: usize,
) -> Result<Vec<f32>, ExecError> {
    if out_features == 0 || in_features == 0 {
        return Err(ExecError::Unsupported {
            context: "decode_fp8_rowwise_packed".to_owned(),
            detail: format!("shape [{out_features}, {in_features}] must be non-zero"),
        });
    }
    let layout = WeightEncoding::Fp8
        .quant_layout(&[out_features, in_features])
        .ok_or_else(|| ExecError::Backend {
            context: "decode_fp8_rowwise_packed".to_owned(),
            detail: format!("invalid shape [{out_features}, {in_features}]"),
        })?;
    let expected = usize::try_from(layout.bytes).map_err(|_| ExecError::Backend {
        context: "decode_fp8_rowwise_packed".to_owned(),
        detail: "packed byte size overflows usize".to_owned(),
    })?;
    if packed.len() != expected {
        return Err(ExecError::ByteLengthMismatch {
            context: "decode_fp8_rowwise_packed".to_owned(),
            expected,
            actual: packed.len(),
        });
    }
    let scale_off = layout.offset("scale").expect("fp8 layout has scale") as usize;
    let mut out = vec![0.0_f32; out_features * in_features];
    for r in 0..out_features {
        let s_slice = &packed[scale_off + r * 4..scale_off + (r + 1) * 4];
        let scale = f32::from_le_bytes([s_slice[0], s_slice[1], s_slice[2], s_slice[3]]);
        let src_row = &packed[r * in_features..(r + 1) * in_features];
        let dst_row = &mut out[r * in_features..(r + 1) * in_features];
        for (dst, &code) in dst_row.iter_mut().zip(src_row) {
            *dst = decode_e4m3_f32(code) * scale;
        }
    }
    Ok(out)
}

/// Encode a row-major `[out_features, in_features]` F32 matrix into canonical packed `nvfp4`
/// (`WeightEncoding::NvFp4::quant_layout`) bytes (`in_features % 16 == 0`).
pub fn encode_nvfp4_packed(
    weights_f32: &[f32],
    out_features: usize,
    in_features: usize,
) -> Result<Vec<u8>, ExecError> {
    if out_features == 0 || in_features == 0 || !in_features.is_multiple_of(NVFP4_BLOCK) {
        return Err(ExecError::Unsupported {
            context: "encode_nvfp4_packed".to_owned(),
            detail: format!(
                "out_features ({out_features}) > 0 and in_features ({in_features}) > 0 divisible by {NVFP4_BLOCK} required"
            ),
        });
    }
    let elem_count = out_features
        .checked_mul(in_features)
        .ok_or_else(|| ExecError::Backend {
            context: "encode_nvfp4_packed".to_owned(),
            detail: "weight size overflow".to_owned(),
        })?;
    if weights_f32.len() != elem_count {
        return Err(ExecError::ByteLengthMismatch {
            context: "encode_nvfp4_packed".to_owned(),
            expected: elem_count * 4,
            actual: weights_f32.len() * 4,
        });
    }
    let layout = WeightEncoding::NvFp4
        .quant_layout(&[out_features, in_features])
        .ok_or_else(|| ExecError::Backend {
            context: "encode_nvfp4_packed".to_owned(),
            detail: format!("invalid shape [{out_features}, {in_features}]"),
        })?;
    let total_bytes = usize::try_from(layout.bytes).map_err(|_| ExecError::Backend {
        context: "encode_nvfp4_packed".to_owned(),
        detail: "packed byte size overflows usize".to_owned(),
    })?;
    let s_off = layout.offset("scale").expect("nvfp4 layout has scale") as usize;
    let s2_off = layout.offset("scale_2").expect("nvfp4 layout has scale_2") as usize;
    let global_amax = weights_f32
        .iter()
        .fold(0.0_f32, |acc, &v| acc.max(v.abs()));
    let scale_2 = if global_amax > 0.0 {
        global_amax / NVFP4_LEVELS
    } else {
        1.0
    };
    let num_blocks = in_features / NVFP4_BLOCK;
    let row_bytes = in_features / 2;
    let mut packed = vec![0u8; total_bytes];
    packed[s2_off..s2_off + 4].copy_from_slice(&scale_2.to_le_bytes());
    for r in 0..out_features {
        let src_row = &weights_f32[r * in_features..(r + 1) * in_features];
        for blk in 0..num_blocks {
            let block = &src_row[blk * NVFP4_BLOCK..(blk + 1) * NVFP4_BLOCK];
            let block_amax = block.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
            let need = if scale_2 > 0.0 {
                block_amax / (6.0 * scale_2)
            } else {
                0.0
            };
            let sc_code = e4m3_at_least(need);
            packed[s_off + nvfp4_scale_at(r, blk, num_blocks)] = sc_code;
            let unit = decode_e4m3_f32(sc_code) * scale_2;
            for i in 0..8 {
                let p0 = if unit > 0.0 { block[2 * i] / unit } else { 0.0 };
                let p1 = if unit > 0.0 {
                    block[2 * i + 1] / unit
                } else {
                    0.0
                };
                let c0 = encode_e2m1_nearest(p0, false);
                let c1 = encode_e2m1_nearest(p1, false);
                packed[r * row_bytes + blk * 8 + i] = (c0 & 0x0F) | ((c1 & 0x0F) << 4);
            }
        }
    }
    Ok(packed)
}

/// Decode canonical packed `nvfp4` bytes (`WeightEncoding::NvFp4::quant_layout`) back into
/// row-major `[out_features, in_features]` F32 weights.
pub fn decode_nvfp4_packed(
    packed: &[u8],
    out_features: usize,
    in_features: usize,
) -> Result<Vec<f32>, ExecError> {
    if out_features == 0 || in_features == 0 || !in_features.is_multiple_of(NVFP4_BLOCK) {
        return Err(ExecError::Unsupported {
            context: "decode_nvfp4_packed".to_owned(),
            detail: format!(
                "out_features ({out_features}) > 0 and in_features ({in_features}) > 0 divisible by {NVFP4_BLOCK} required"
            ),
        });
    }
    let layout = WeightEncoding::NvFp4
        .quant_layout(&[out_features, in_features])
        .ok_or_else(|| ExecError::Backend {
            context: "decode_nvfp4_packed".to_owned(),
            detail: format!("invalid shape [{out_features}, {in_features}]"),
        })?;
    let expected = usize::try_from(layout.bytes).map_err(|_| ExecError::Backend {
        context: "decode_nvfp4_packed".to_owned(),
        detail: "packed byte size overflows usize".to_owned(),
    })?;
    if packed.len() != expected {
        return Err(ExecError::ByteLengthMismatch {
            context: "decode_nvfp4_packed".to_owned(),
            expected,
            actual: packed.len(),
        });
    }
    let s_off = layout.offset("scale").expect("nvfp4 layout has scale") as usize;
    let s2_off = layout.offset("scale_2").expect("nvfp4 layout has scale_2") as usize;
    let scale_2 = f32::from_le_bytes([
        packed[s2_off],
        packed[s2_off + 1],
        packed[s2_off + 2],
        packed[s2_off + 3],
    ]);
    let num_blocks = in_features / NVFP4_BLOCK;
    let row_bytes = in_features / 2;
    let mut out = vec![0.0_f32; out_features * in_features];
    for r in 0..out_features {
        let dst_row = &mut out[r * in_features..(r + 1) * in_features];
        for blk in 0..num_blocks {
            let sc_code = packed[s_off + nvfp4_scale_at(r, blk, num_blocks)] & 0x7F;
            let eff_scale = decode_e4m3_f32(sc_code) * scale_2;
            let col_base = blk * NVFP4_BLOCK;
            for i in 0..8 {
                let byte = packed[r * row_bytes + blk * 8 + i];
                dst_row[col_base + 2 * i] = decode_e2m1_f32(byte & 0x0F) * eff_scale;
                dst_row[col_base + 2 * i + 1] = decode_e2m1_f32(byte >> 4) * eff_scale;
            }
        }
    }
    Ok(out)
}

#[inline]
fn h4_regular_f32(a: &mut f32, b: &mut f32, c: &mut f32, d: &mut f32) {
    let s = (*a + *b) + (*c + *d);
    let y0 = s - 2.0 * *d;
    let y1 = s - 2.0 * *c;
    let y2 = s - 2.0 * *b;
    let y3 = s - 2.0 * *a;
    *a = y0;
    *b = y1;
    *c = y2;
    *d = y3;
}

/// Exact in-place orthonormal regular Hadamard-256 (`H4^⊗4 / 16`) transform applied to every
/// 256-element block of `buf` (symmetric involution: `H256^T = H256`, `H256 * H256 = I`).
/// Verbatim parity with `crates/strassen-kernels/csrc/custom/lora_bake.cu::fwht256_regular_4groups_smem`.
pub fn fwht256_regular_in_place(buf: &mut [f32]) {
    for block in buf.chunks_exact_mut(INT8_CONVROT_BLOCK) {
        // Stage 0: stride 1
        for b in (0..INT8_CONVROT_BLOCK).step_by(4) {
            let (mut x0, mut x1, mut x2, mut x3) =
                (block[b], block[b + 1], block[b + 2], block[b + 3]);
            h4_regular_f32(&mut x0, &mut x1, &mut x2, &mut x3);
            block[b] = x0;
            block[b + 1] = x1;
            block[b + 2] = x2;
            block[b + 3] = x3;
        }
        // Stage 1: stride 4
        for base in (0..INT8_CONVROT_BLOCK).step_by(16) {
            for o in 0..4 {
                let b = base + o;
                let (mut x0, mut x1, mut x2, mut x3) =
                    (block[b], block[b + 4], block[b + 8], block[b + 12]);
                h4_regular_f32(&mut x0, &mut x1, &mut x2, &mut x3);
                block[b] = x0;
                block[b + 4] = x1;
                block[b + 8] = x2;
                block[b + 12] = x3;
            }
        }
        // Stage 2: stride 16
        for base in (0..INT8_CONVROT_BLOCK).step_by(64) {
            for o in 0..16 {
                let b = base + o;
                let (mut x0, mut x1, mut x2, mut x3) =
                    (block[b], block[b + 16], block[b + 32], block[b + 48]);
                h4_regular_f32(&mut x0, &mut x1, &mut x2, &mut x3);
                block[b] = x0;
                block[b + 16] = x1;
                block[b + 32] = x2;
                block[b + 48] = x3;
            }
        }
        // Stage 3: stride 64 + orthonormal scale 1/16
        for b in 0..64 {
            let (mut x0, mut x1, mut x2, mut x3) =
                (block[b], block[b + 64], block[b + 128], block[b + 192]);
            h4_regular_f32(&mut x0, &mut x1, &mut x2, &mut x3);
            block[b] = x0 * 0.0625;
            block[b + 64] = x1 * 0.0625;
            block[b + 128] = x2 * 0.0625;
            block[b + 192] = x3 * 0.0625;
        }
    }
}

/// Encode a row-major `[out_features, in_features]` F32 matrix into canonical packed
/// `int8.convrot` (`WeightEncoding::Int8::quant_layout`) bytes (`in_features % 256 == 0`).
pub fn encode_int8_convrot_packed(
    weights_f32: &[f32],
    out_features: usize,
    in_features: usize,
) -> Result<Vec<u8>, ExecError> {
    if in_features == 0 || !in_features.is_multiple_of(INT8_CONVROT_BLOCK) {
        return Err(ExecError::Unsupported {
            context: "encode_int8_convrot_packed".to_owned(),
            detail: format!(
                "in_features ({in_features}) must be > 0 and divisible by {INT8_CONVROT_BLOCK}"
            ),
        });
    }
    let elem_count = out_features
        .checked_mul(in_features)
        .ok_or_else(|| ExecError::Backend {
            context: "encode_int8_convrot_packed".to_owned(),
            detail: "weight size overflow".to_owned(),
        })?;
    if weights_f32.len() != elem_count {
        return Err(ExecError::ByteLengthMismatch {
            context: "encode_int8_convrot_packed".to_owned(),
            expected: elem_count * 4,
            actual: weights_f32.len() * 4,
        });
    }
    let layout = WeightEncoding::Int8
        .quant_layout(&[out_features, in_features])
        .ok_or_else(|| ExecError::Backend {
            context: "encode_int8_convrot_packed".to_owned(),
            detail: format!("invalid shape [{out_features}, {in_features}]"),
        })?;
    let total_bytes = usize::try_from(layout.bytes).map_err(|_| ExecError::Backend {
        context: "encode_int8_convrot_packed".to_owned(),
        detail: "packed byte size overflows usize".to_owned(),
    })?;
    let scale_off = layout.offset("scale").expect("int8 layout has scale") as usize;
    let mut packed = vec![0u8; total_bytes];
    let mut row_rot = vec![0.0_f32; in_features];
    for r in 0..out_features {
        row_rot.copy_from_slice(&weights_f32[r * in_features..(r + 1) * in_features]);
        fwht256_regular_in_place(&mut row_rot);
        let row_amax = row_rot.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
        let scale = (row_amax / 127.0).max(INT8_CONVROT_SCALE_FLOOR);
        packed[scale_off + r * 4..scale_off + (r + 1) * 4].copy_from_slice(&scale.to_le_bytes());
        let dst_row = &mut packed[r * in_features..(r + 1) * in_features];
        for (dst, &v) in dst_row.iter_mut().zip(&row_rot) {
            let q = (v / scale).round_ties_even().clamp(-127.0, 127.0) as i8;
            *dst = q as u8;
        }
    }
    Ok(packed)
}

/// Decode canonical packed `int8.convrot` bytes (`WeightEncoding::Int8::quant_layout`) back into
/// unrotated row-major `[out_features, in_features]` F32 weights.
pub fn decode_int8_convrot_packed(
    packed: &[u8],
    out_features: usize,
    in_features: usize,
) -> Result<Vec<f32>, ExecError> {
    if in_features == 0 || !in_features.is_multiple_of(INT8_CONVROT_BLOCK) {
        return Err(ExecError::Unsupported {
            context: "decode_int8_convrot_packed".to_owned(),
            detail: format!(
                "in_features ({in_features}) must be > 0 and divisible by {INT8_CONVROT_BLOCK}"
            ),
        });
    }
    let layout = WeightEncoding::Int8
        .quant_layout(&[out_features, in_features])
        .ok_or_else(|| ExecError::Backend {
            context: "decode_int8_convrot_packed".to_owned(),
            detail: format!("invalid shape [{out_features}, {in_features}]"),
        })?;
    let expected = usize::try_from(layout.bytes).map_err(|_| ExecError::Backend {
        context: "decode_int8_convrot_packed".to_owned(),
        detail: "packed byte size overflows usize".to_owned(),
    })?;
    if packed.len() != expected {
        return Err(ExecError::ByteLengthMismatch {
            context: "decode_int8_convrot_packed".to_owned(),
            expected,
            actual: packed.len(),
        });
    }
    let scale_off = layout.offset("scale").expect("int8 layout has scale") as usize;
    let mut out = vec![0.0_f32; out_features * in_features];
    for r in 0..out_features {
        let s_slice = &packed[scale_off + r * 4..scale_off + (r + 1) * 4];
        let scale = f32::from_le_bytes([s_slice[0], s_slice[1], s_slice[2], s_slice[3]]);
        let src_row = &packed[r * in_features..(r + 1) * in_features];
        let dst_row = &mut out[r * in_features..(r + 1) * in_features];
        for (dst, &qb) in dst_row.iter_mut().zip(src_row) {
            *dst = f32::from(qb as i8) * scale;
        }
        fwht256_regular_in_place(dst_row);
    }
    Ok(out)
}

/// Merges `loras` into canonical packed `int8.convrot` bytes on the CPU.
pub fn bake_int8_convrot_weight_bytes(
    loras: &LoraSet,
    module_key: &str,
    base_packed_bytes: &[u8],
    out_features: usize,
    in_features: usize,
) -> Result<Vec<u8>, ExecError> {
    bake_int8_convrot_cpu(loras, module_key, base_packed_bytes, out_features, in_features, MergeRounding::new(module_key, 0, 0))
}

/// Adds row `r` of each delta to `merged_rot`, that row of the weight in the rotated basis. `delta_row` is room for one row.
fn add_deltas_rotated(deltas: &[LoraDelta<'_>], r: usize, merged_rot: &mut [f32], delta_row: &mut [f32]) {
    let cols = merged_rot.len();
    // Apply deltas sequentially in the orthonormal rotated basis so DoRA matches
    // `crate::adapter::apply_deltas_f64` verbatim for all `strength` values and stacks.
    for d in deltas {
        delta_row.fill(0.0);
        let rank = d.rank;
        let scale = if d.dora_magnitude.is_some() {
            d.lora_scale
        } else {
            d.effective_scale
        };
        let up_row = &d.up[r * rank..(r + 1) * rank];
        for (ri, &u) in up_row.iter().enumerate() {
            let factor = u * scale;
            let down_row = &d.down[ri * cols..(ri + 1) * cols];
            for (acc, &dv) in delta_row.iter_mut().zip(down_row) {
                *acc = factor.mul_add(dv, *acc);
            }
        }
        fwht256_regular_in_place(delta_row);
        if let Some(mag) = d.dora_magnitude {
            let mut v_norm_sq = 0.0_f64;
            for (merged, delta) in merged_rot.iter().zip(&*delta_row) {
                let v = f64::from(*merged) + f64::from(*delta);
                v_norm_sq += v * v;
            }
            let v_norm = v_norm_sq.sqrt();
            let g = if v_norm > 0.0 {
                f64::from(mag[r]) / v_norm
            } else {
                1.0
            };
            let alpha = f64::from(d.strength);
            for (merged, delta) in merged_rot.iter_mut().zip(&*delta_row) {
                let w = f64::from(*merged);
                let v = w + f64::from(*delta);
                *merged = (w + alpha * (g * v - w)) as f32;
            }
        } else {
            for (merged, delta) in merged_rot.iter_mut().zip(&*delta_row) {
                *merged += delta;
            }
        }
    }
}

fn bake_int8_convrot_cpu(
    loras: &LoraSet,
    module_key: &str,
    base_packed_bytes: &[u8],
    out_features: usize,
    in_features: usize,
    rounding: MergeRounding,
) -> Result<Vec<u8>, ExecError> {
    let ctx_name = format!("int8_convrot_lora_bake({module_key})");
    if in_features == 0 || !in_features.is_multiple_of(INT8_CONVROT_BLOCK) {
        return Err(ExecError::Unsupported {
            context: ctx_name,
            detail: format!(
                "int8.convrot LoRA bake requires in_features ({in_features}) > 0 and divisible by {INT8_CONVROT_BLOCK}"
            ),
        });
    }
    let layout = WeightEncoding::Int8
        .quant_layout(&[out_features, in_features])
        .ok_or_else(|| ExecError::Backend {
            context: ctx_name.clone(),
            detail: format!("invalid int8.convrot shape [{out_features}, {in_features}]"),
        })?;
    let packed_bytes = usize::try_from(layout.bytes).map_err(|_| ExecError::Backend {
        context: ctx_name.clone(),
        detail: "packed byte size overflows usize".to_owned(),
    })?;
    if base_packed_bytes.len() != packed_bytes {
        return Err(ExecError::ByteLengthMismatch {
            context: ctx_name,
            expected: packed_bytes,
            actual: base_packed_bytes.len(),
        });
    }
    let deltas = loras.deltas_for(module_key);
    if deltas.is_empty() {
        return Ok(base_packed_bytes.to_vec());
    }
    for d in &deltas {
        if d.out_features != out_features || d.in_features != in_features {
            return Err(ExecError::Backend {
                context: ctx_name,
                detail: format!(
                    "LoRA adapter {:?} shape [{}, {}] != [{out_features}, {in_features}]",
                    d.adapter_name, d.out_features, d.in_features
                ),
            });
        }
        if !d.strength.is_finite() || !d.lora_scale.is_finite() || !d.effective_scale.is_finite() {
            return Err(ExecError::Backend {
                context: ctx_name,
                detail: format!("LoRA adapter {:?} has non-finite scale", d.adapter_name),
            });
        }
    }

    let scale_off = layout.offset("scale").expect("int8 layout has scale") as usize;
    let mut out = vec![0u8; packed_bytes];
    let mut delta_row = vec![0.0_f32; in_features];
    let mut merged_rot = vec![0.0_f32; in_features];

    for r in 0..out_features {
        let s_slice = &base_packed_bytes[scale_off + r * 4..scale_off + (r + 1) * 4];
        let old_scale = f32::from_le_bytes([s_slice[0], s_slice[1], s_slice[2], s_slice[3]]);
        let src_row = &base_packed_bytes[r * in_features..(r + 1) * in_features];

        for c in 0..in_features {
            merged_rot[c] = f32::from(src_row[c] as i8) * old_scale;
        }
        add_deltas_rotated(&deltas, r, &mut merged_rot, &mut delta_row);

        let row_amax = merged_rot.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
        let new_scale = (row_amax / 127.0).max(INT8_CONVROT_SCALE_FLOOR);
        out[scale_off + r * 4..scale_off + (r + 1) * 4].copy_from_slice(&new_scale.to_le_bytes());

        let dst_row = &mut out[r * in_features..(r + 1) * in_features];
        for (col, dst) in dst_row.iter_mut().enumerate() {
            let draw = unit(rounding.bits(WeightEncoding::Int8, (out_features, in_features), r, col));
            *dst = (merged_rot[col] / new_scale + draw).floor().clamp(-127.0, 127.0) as i8 as u8;
        }
    }

    Ok(out)
}

/// Rounds a merged quantized weight up as often as the value is near the next step, so a change much smaller than a step arrives on
/// average; to the nearest step it would be lost, as the weight lies on the steps already.
///
/// The numbers come from the weight's name and the place in it alone, the same on every card, and here as in `lora_bake.cu`. Not from the
/// LoRAs: a weight stays merged when a LoRA for others joins, and would then differ from the same request's in a new process.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MergeRounding {
    seed: u32,
}

impl MergeRounding {
    /// For a rewrite of the weight `module`. Two with the same numbers would add up their errors.
    pub(crate) fn new(module: &str, pass: usize, delta: usize) -> Self {
        let digest = cozytensors::sha256::digest(module.as_bytes());
        let seed = u32::from_le_bytes([digest[0], digest[1], digest[2], digest[3]]);
        Self { seed: seed ^ (pass as u32).wrapping_mul(0xBB67_AE85) ^ (delta as u32).wrapping_mul(0x85EB_CA77) }
    }

    /// The rows one launch of the kernel takes: it counts a place from the first of them. NVFP4 has one scale for all rows, so it goes in one.
    pub(crate) fn rows_at_once(encoding: WeightEncoding, rows: usize, cols: usize) -> usize {
        if encoding == WeightEncoding::NvFp4 { rows.max(1) } else { (MERGED_AT_ONCE / (cols.max(1) * 4)).max(16) }
    }

    /// For the launch that begins at row `first`.
    pub(crate) fn seed(self, first: usize) -> u32 {
        self.seed.wrapping_add((first as u32).wrapping_mul(0x9E37_79B9))
    }

    /// The random bits of an element, as the kernel draws them (Philox-4x32-10).
    fn bits(self, encoding: WeightEncoding, (rows, cols): (usize, usize), row: usize, col: usize) -> u32 {
        let first = row - row % Self::rows_at_once(encoding, rows, cols);
        let place = ((row - first) * cols + col) as u64;
        philox([place as u32, (place >> 32) as u32, 0, 0], [self.seed(first), self.seed(first) ^ 0x9E37_79B9])
    }
}

/// The first word of Philox-4x32-10.
fn philox(mut c: [u32; 4], mut k: [u32; 2]) -> u32 {
    for _ in 0..10 {
        let (a, b) = (u64::from(c[0]) * 0xD251_1F53, u64::from(c[2]) * 0xCD9E_8D57);
        c = [(b >> 32) as u32 ^ c[1] ^ k[0], b as u32, (a >> 32) as u32 ^ c[3] ^ k[1], a as u32];
        k = [k[0].wrapping_add(0x9E37_79B9), k[1].wrapping_add(0xBB67_AE85)];
    }
    c[0]
}

/// Bytes of `up @ down` in FP32 that are made at a time. The rounding counts from here: another size gives every picture with a LoRA other numbers.
const MERGED_AT_ONCE: usize = 8 * 1024 * 1024;

/// [0, 1), as `lora_bake.cu::noise_to_unit_f32`.
fn unit(bits: u32) -> f32 {
    (bits >> 8) as f32 * (1.0 / 16_777_216.0)
}

/// As `lora_bake.cu::encode_e4m3_stochastic`.
fn encode_e4m3_stochastic(val: f32, bits: u32) -> u8 {
    if val.is_nan() {
        return 0;
    }
    let mag = val.abs().min(FP8_E4M3_MAX);
    let small = mag < 0.015_625;
    let lifted = if small { mag + 0.015_625 } else { mag };
    let code = (((lifted.to_bits() + (bits >> 12)) >> 20) - if small { 968 } else { 960 }).min(126) as u8;
    if val < 0.0 { code | 0x80 } else { code }
}

/// As `lora_bake.cu::encode_e2m1_stochastic`.
fn encode_e2m1_stochastic(val: f32, draw: f32, preserve_neg_zero: bool) -> u8 {
    if val.is_nan() {
        return 0;
    }
    let mag = val.abs().min(6.0);
    let step = if mag < 2.0 { 0.5 } else if mag < 4.0 { 1.0 } else { 2.0 };
    let low = ((mag / step).floor() * step).min(6.0);
    let at = if low < 2.0 { low * 2.0 } else if low < 4.0 { low + 2.0 } else if low < 6.0 { 6.0 } else { 7.0 };
    let code = (at as u8 + u8::from(draw < (mag - low) / step)).min(7);
    let neg = if code == 0 && val.abs() <= 1e-5 { preserve_neg_zero } else { val.is_sign_negative() };
    code | if neg { 8 } else { 0 }
}

pub(crate) fn reject_refit_dora(deltas: &[LoraDelta<'_>], context: &str) -> Result<(), ExecError> {
    if deltas.iter().any(|d| d.dora_magnitude.is_some()) {
        return Err(ExecError::Unsupported {
            context: context.into(),
            detail: "FP8, NVFP4 and W4A8 scale refitting requires additive LoRA deltas. \
                     DoRA magnitude blending is unsupported".into(),
        });
    }
    Ok(())
}

/// Refit once for a logical weight, even when several named adapter sets
/// contribute factors. The borrowed descriptors preserve alpha/rank and order.
pub(crate) fn bake_quantized_stack(
    encoding: WeightEncoding,
    deltas: &[LoraDelta<'_>],
    module_key: &str,
    base: &[u8],
    rounding: MergeRounding,
) -> Result<Vec<u8>, ExecError> {
    let Some(first) = deltas.first() else {
        return Ok(base.to_vec());
    };
    let bake = match encoding {
        WeightEncoding::Fp8 => bake_fp8_rowwise_cpu,
        WeightEncoding::NvFp4 => bake_nvfp4_cpu,
        WeightEncoding::W4a8 => bake_w4a8_cpu,
        _ => {
            return Err(ExecError::Unsupported {
                context: format!("lora_bake({module_key})"),
                detail: format!("no stacked scale refit for {encoding}"),
            });
        }
    };
    bake(
        deltas,
        module_key,
        base,
        first.out_features,
        first.in_features,
        rounding,
    )
}

fn bake_fp8_rowwise_cpu(
    deltas: &[LoraDelta<'_>],
    module_key: &str,
    base_packed_bytes: &[u8],
    out_features: usize,
    in_features: usize,
    rounding: MergeRounding,
) -> Result<Vec<u8>, ExecError> {
    let ctx_name = format!("fp8_rowwise_lora_bake({module_key})");
    if out_features == 0 || in_features == 0 {
        return Err(ExecError::Unsupported {
            context: ctx_name,
            detail: format!(
                "fp8.rowwise LoRA bake requires non-zero shape [{out_features}, {in_features}]"
            ),
        });
    }
    let layout = WeightEncoding::Fp8
        .quant_layout(&[out_features, in_features])
        .ok_or_else(|| ExecError::Backend {
            context: ctx_name.clone(),
            detail: format!("invalid fp8.rowwise shape [{out_features}, {in_features}]"),
        })?;
    let packed_bytes = usize::try_from(layout.bytes).map_err(|_| ExecError::Backend {
        context: ctx_name.clone(),
        detail: "packed byte size overflows usize".to_owned(),
    })?;
    if base_packed_bytes.len() != packed_bytes {
        return Err(ExecError::ByteLengthMismatch {
            context: ctx_name,
            expected: packed_bytes,
            actual: base_packed_bytes.len(),
        });
    }
    if deltas.is_empty() {
        return Ok(base_packed_bytes.to_vec());
    }
    reject_refit_dora(deltas, &ctx_name)?;
    for d in deltas {
        if d.out_features != out_features || d.in_features != in_features {
            return Err(ExecError::Backend {
                context: ctx_name,
                detail: format!(
                    "LoRA adapter {:?} shape [{}, {}] != [{out_features}, {in_features}]",
                    d.adapter_name, d.out_features, d.in_features
                ),
            });
        }
        if !d.strength.is_finite() || !d.lora_scale.is_finite() || !d.effective_scale.is_finite() {
            return Err(ExecError::Backend {
                context: ctx_name,
                detail: format!("LoRA adapter {:?} has non-finite scale", d.adapter_name),
            });
        }
    }

    let scale_off = layout.offset("scale").expect("fp8 layout has scale") as usize;
    let mut out = vec![0u8; packed_bytes];
    let mut merged = vec![0.0_f32; in_features];

    for r in 0..out_features {
        let s_slice = &base_packed_bytes[scale_off + r * 4..scale_off + (r + 1) * 4];
        let old_scale = f32::from_le_bytes([s_slice[0], s_slice[1], s_slice[2], s_slice[3]]);
        let src_row = &base_packed_bytes[r * in_features..(r + 1) * in_features];
        for (c, &code) in src_row.iter().enumerate() {
            merged[c] = decode_e4m3_f32(code) * old_scale;
        }
        for d in deltas {
            let rank = d.rank;
            let eff = d.effective_scale;
            let up_row = &d.up[r * rank..(r + 1) * rank];
            for (ri, &u) in up_row.iter().enumerate() {
                let factor = u * eff;
                let down_row = &d.down[ri * in_features..(ri + 1) * in_features];
                for (acc, &dv) in merged.iter_mut().zip(down_row) {
                    *acc = factor.mul_add(dv, *acc);
                }
            }
        }

        let row_amax = merged.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
        let new_scale = (row_amax / FP8_E4M3_MAX).max(FP8_ROW_SCALE_FLOOR);
        out[scale_off + r * 4..scale_off + (r + 1) * 4].copy_from_slice(&new_scale.to_le_bytes());
        let dst_row = &mut out[r * in_features..(r + 1) * in_features];
        for (col, dst) in dst_row.iter_mut().enumerate() {
            let bits = rounding.bits(WeightEncoding::Fp8, (out_features, in_features), r, col);
            *dst = encode_e4m3_stochastic(merged[col] / new_scale, bits);
        }
    }
    Ok(out)
}

/// Merges `loras` into canonical packed `fp8.rowwise` bytes on the CPU.
pub fn bake_fp8_rowwise_weight_bytes(
    loras: &LoraSet,
    module_key: &str,
    base_packed_bytes: &[u8],
    out_features: usize,
    in_features: usize,
) -> Result<Vec<u8>, ExecError> {
    bake_fp8_rowwise_cpu(
        &loras.deltas_for(module_key),
        module_key,
        base_packed_bytes,
        out_features,
        in_features,
        MergeRounding::new(module_key, 0, 0),
    )
}

fn bake_nvfp4_cpu(
    deltas: &[LoraDelta<'_>],
    module_key: &str,
    base_packed_bytes: &[u8],
    out_features: usize,
    in_features: usize,
    rounding: MergeRounding,
) -> Result<Vec<u8>, ExecError> {
    let ctx_name = format!("nvfp4_lora_bake({module_key})");
    if out_features == 0 || in_features == 0 || !in_features.is_multiple_of(NVFP4_BLOCK) {
        return Err(ExecError::Unsupported {
            context: ctx_name,
            detail: format!(
                "nvfp4 LoRA bake requires out_features ({out_features}) > 0 and in_features ({in_features}) > 0 divisible by {NVFP4_BLOCK}"
            ),
        });
    }
    let layout = WeightEncoding::NvFp4
        .quant_layout(&[out_features, in_features])
        .ok_or_else(|| ExecError::Backend {
            context: ctx_name.clone(),
            detail: format!("invalid nvfp4 shape [{out_features}, {in_features}]"),
        })?;
    let packed_bytes = usize::try_from(layout.bytes).map_err(|_| ExecError::Backend {
        context: ctx_name.clone(),
        detail: "packed byte size overflows usize".to_owned(),
    })?;
    if base_packed_bytes.len() != packed_bytes {
        return Err(ExecError::ByteLengthMismatch {
            context: ctx_name,
            expected: packed_bytes,
            actual: base_packed_bytes.len(),
        });
    }
    if deltas.is_empty() {
        return Ok(base_packed_bytes.to_vec());
    }
    reject_refit_dora(deltas, &ctx_name)?;
    for d in deltas {
        if d.out_features != out_features || d.in_features != in_features {
            return Err(ExecError::Backend {
                context: ctx_name,
                detail: format!(
                    "LoRA adapter {:?} shape [{}, {}] != [{out_features}, {in_features}]",
                    d.adapter_name, d.out_features, d.in_features
                ),
            });
        }
        if !d.strength.is_finite() || !d.lora_scale.is_finite() || !d.effective_scale.is_finite() {
            return Err(ExecError::Backend {
                context: ctx_name,
                detail: format!("LoRA adapter {:?} has non-finite scale", d.adapter_name),
            });
        }
    }

    let s_off = layout.offset("scale").expect("nvfp4 layout has scale") as usize;
    let s2_off = layout.offset("scale_2").expect("nvfp4 layout has scale_2") as usize;
    let mut merged = decode_nvfp4_packed(base_packed_bytes, out_features, in_features)?;
    for r in 0..out_features {
        let row = &mut merged[r * in_features..(r + 1) * in_features];
        for d in deltas {
            let rank = d.rank;
            let eff = d.effective_scale;
            let up_row = &d.up[r * rank..(r + 1) * rank];
            for (ri, &u) in up_row.iter().enumerate() {
                let factor = u * eff;
                let down_row = &d.down[ri * in_features..(ri + 1) * in_features];
                for (acc, &dv) in row.iter_mut().zip(down_row) {
                    *acc = factor.mul_add(dv, *acc);
                }
            }
        }
    }

    // The scales stay, so what the LoRAs don't change stays as it is. Only a block that outgrows its scale gets another, up to the weight's
    // largest value.
    let scale_2 = f32::from_le_bytes(base_packed_bytes[s2_off..s2_off + 4].try_into().expect("four bytes"));
    let num_blocks = in_features / NVFP4_BLOCK;
    let row_bytes = in_features / 2;
    let mut out = base_packed_bytes.to_vec();
    for r in 0..out_features {
        let row = &merged[r * in_features..(r + 1) * in_features];
        for blk in 0..num_blocks {
            let block = &row[blk * NVFP4_BLOCK..(blk + 1) * NVFP4_BLOCK];
            let block_amax = block.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
            let need = if scale_2 > 0.0 { block_amax / (6.0 * scale_2) } else { 0.0 };
            let old_code = base_packed_bytes[s_off + nvfp4_scale_at(r, blk, num_blocks)] & 0x7F;
            let sc_code = if need * 6.0 > decode_e4m3_f32(old_code) * 7.0 { e4m3_at_least(need) } else { old_code };
            out[s_off + nvfp4_scale_at(r, blk, num_blocks)] = sc_code;
            let step = decode_e4m3_f32(sc_code) * scale_2;
            let code = |at: usize, was_neg: bool| {
                let draw = unit(rounding.bits(WeightEncoding::NvFp4, (out_features, in_features), r, blk * NVFP4_BLOCK + at));
                encode_e2m1_stochastic(if step > 0.0 { block[at] / step } else { 0.0 }, draw, was_neg)
            };
            for i in 0..8 {
                let orig = base_packed_bytes[r * row_bytes + blk * 8 + i];
                out[r * row_bytes + blk * 8 + i] = code(2 * i, orig & 0x0F >= 8) | (code(2 * i + 1, orig >> 4 >= 8) << 4);
            }
        }
    }
    Ok(out)
}

/// Merges `loras` into canonical packed `nvfp4` bytes on the CPU.
pub fn bake_nvfp4_weight_bytes(
    loras: &LoraSet,
    module_key: &str,
    base_packed_bytes: &[u8],
    out_features: usize,
    in_features: usize,
) -> Result<Vec<u8>, ExecError> {
    bake_nvfp4_cpu(
        &loras.deltas_for(module_key),
        module_key,
        base_packed_bytes,
        out_features,
        in_features,
        MergeRounding::new(module_key, 0, 0),
    )
}

/// The parts of a packed `w4a8.convrot` weight `[rows, cols]`.
struct W4a8<'a> {
    codes: &'a [u8],
    groups: &'a [u8],
    scales: &'a [u8],
    codebook: [f32; 16],
}

const W4A8_GROUP: usize = 16;

impl<'a> W4a8<'a> {
    fn of(packed: &'a [u8], rows: usize, cols: usize, context: &str) -> Result<Self, ExecError> {
        let layout = WeightEncoding::W4a8.quant_layout(&[rows, cols]).filter(|_| cols > 0 && cols.is_multiple_of(INT8_CONVROT_BLOCK));
        let layout = layout.ok_or_else(|| ExecError::Unsupported {
            context: context.to_owned(),
            detail: format!("w4a8.convrot needs columns in blocks of {INT8_CONVROT_BLOCK}, got [{rows}, {cols}]"),
        })?;
        if packed.len() as u64 != layout.bytes {
            return Err(ExecError::ByteLengthMismatch { context: context.to_owned(), expected: layout.bytes as usize, actual: packed.len() });
        }
        let part = |at: usize| {
            let part = layout.parts()[at];
            &packed[part.offset as usize..(part.offset + part.bytes) as usize]
        };
        let levels = part(3);
        let codebook = std::array::from_fn(|q| f32::from_le_bytes(std::array::from_fn(|b| levels[q * 4 + b])));
        Ok(Self { codes: part(0), groups: part(1), scales: part(2), codebook })
    }

    /// The INT8 values a group's 16 codes stand for, as `w4a8_unpack` makes them.
    fn levels(codebook: &[f32; 16], group_scale: u8) -> [f32; 16] {
        let scale = decode_e4m3_f32(group_scale);
        codebook.map(|level| {
            let value = level * scale;
            if value.is_nan() { 0.0 } else { value.round_ties_even().clamp(-127.0, 127.0) }
        })
    }

    fn scale(&self, row: usize) -> f32 {
        f32::from_le_bytes(std::array::from_fn(|b| self.scales[row * 4 + b]))
    }

    /// Row `row` in the rotated basis.
    fn row(&self, row: usize, out: &mut [f32]) {
        let (cols, scale) = (out.len(), self.scale(row));
        let groups = &self.groups[row * cols / W4A8_GROUP..];
        let codes = &self.codes[row * cols / 2..];
        for (at, group) in out.chunks_exact_mut(W4A8_GROUP).enumerate() {
            let levels = Self::levels(&self.codebook, groups[at]);
            for (i, value) in group.iter_mut().enumerate() {
                let pair = codes[at * 8 + i / 2];
                *value = levels[usize::from(if i % 2 == 0 { pair & 15 } else { pair >> 4 })] * scale;
            }
        }
    }
}

/// Decodes packed `w4a8.convrot` bytes into row-major F32 weights.
pub fn decode_w4a8_packed(packed: &[u8], out_features: usize, in_features: usize) -> Result<Vec<f32>, ExecError> {
    let weight = W4a8::of(packed, out_features, in_features, "decode_w4a8_packed")?;
    let mut out = vec![0.0_f32; out_features * in_features];
    for (r, row) in out.chunks_exact_mut(in_features).enumerate() {
        weight.row(r, row);
        fwht256_regular_in_place(row);
    }
    Ok(out)
}

/// Merges `deltas` into packed `w4a8.convrot` bytes. The scales stay, so what the LoRAs don't change stays as it is. A group that
/// outgrows its 16 levels gets a larger scale, and a row that outgrows INT8 gets new ones throughout.
fn bake_w4a8_cpu(
    deltas: &[LoraDelta<'_>],
    module_key: &str,
    base: &[u8],
    rows: usize,
    cols: usize,
    rounding: MergeRounding,
) -> Result<Vec<u8>, ExecError> {
    let context = format!("w4a8_lora_bake({module_key})");
    let weight = W4a8::of(base, rows, cols, &context)?;
    if let Some(d) = deltas.iter().find(|d| (d.out_features, d.in_features) != (rows, cols)) {
        let detail = format!("LoRA adapter {:?} shape [{}, {}] != [{rows}, {cols}]", d.adapter_name, d.out_features, d.in_features);
        return Err(ExecError::Backend { context, detail });
    }
    if let Some(d) = deltas.iter().find(|d| ![d.strength, d.lora_scale, d.effective_scale].iter().all(|v| v.is_finite())) {
        return Err(ExecError::Backend { context, detail: format!("LoRA adapter {:?} has non-finite scale", d.adapter_name) });
    }
    reject_refit_dora(deltas, &context)?;
    if deltas.is_empty() {
        return Ok(base.to_vec());
    }
    let layout = WeightEncoding::W4a8.quant_layout(&[rows, cols]).expect("checked with the parts");
    let top = weight.codebook.iter().fold(0.0_f32, |top, level| top.max(level.abs()));
    let largest = |values: &[f32]| values.iter().fold(0.0_f32, |max, v| max.max(v.abs()));
    let mut out = base.to_vec();
    let (codes, rest) = out.split_at_mut(layout.parts()[1].offset as usize);
    let (groups, scales) = rest.split_at_mut((layout.parts()[2].offset - layout.parts()[1].offset) as usize);
    let some_rows = |first: usize, codes: &mut [u8], groups: &mut [u8], scales: &mut [u8]| {
        let (mut row, mut room) = (vec![0.0_f32; cols], vec![0.0_f32; cols]);
        for (n, codes) in codes.chunks_exact_mut(cols / 2).enumerate() {
            let r = first + n;
            weight.row(r, &mut row);
            add_deltas_rotated(deltas, r, &mut row, &mut room);
            let mut scale = weight.scale(r);
            let outgrown = largest(&row) > scale * 127.0 * W4A8_WITHIN;
            if outgrown {
                scale = largest(&row) / 127.0;
                scales[n * 4..(n + 1) * 4].copy_from_slice(&scale.to_le_bytes());
            }
            for (g, group) in row.chunks_exact(W4A8_GROUP).enumerate() {
                let need = if scale > 0.0 { largest(group) / scale } else { 0.0 };
                let group_scale = &mut groups[n * cols / W4A8_GROUP + g];
                let mut levels = W4a8::levels(&weight.codebook, *group_scale);
                if outgrown || need > largest(&levels) * W4A8_WITHIN {
                    *group_scale = e4m3_at_least(need.min(127.0) / top);
                    levels = W4a8::levels(&weight.codebook, *group_scale);
                }
                for (i, value) in group.iter().enumerate() {
                    let draw = unit(rounding.bits(WeightEncoding::W4a8, (rows, cols), r, g * W4A8_GROUP + i));
                    let code = between_levels(&levels, if scale > 0.0 { value / scale } else { 0.0 }, draw);
                    let pair = &mut codes[g * 8 + i / 2];
                    *pair = if i % 2 == 0 { *pair & 0xF0 | code } else { *pair & 0x0F | code << 4 };
                }
            }
        }
    };
    let at_once = rows.div_ceil(std::thread::available_parallelism().map_or(1, |n| n.get())).max(1);
    std::thread::scope(|scope| {
        let parts = codes[..rows * cols / 2].chunks_mut(at_once * cols / 2);
        let parts = parts.zip(groups.chunks_mut(at_once * cols / W4A8_GROUP)).zip(scales.chunks_mut(at_once * 4));
        for (n, ((codes, groups), scales)) in parts.enumerate() {
            let some_rows = &some_rows;
            scope.spawn(move || some_rows(n * at_once, codes, groups, scales));
        }
    });
    Ok(out)
}

/// How far a value may lie beyond the largest level before its group gets a larger scale: about half the way to the level before it.
const W4A8_WITHIN: f32 = 1.1;

/// The code of one of the two levels around `value`, the upper one as often as `value` is near it. The levels ascend.
fn between_levels(levels: &[f32; 16], value: f32, draw: f32) -> u8 {
    let above = levels.partition_point(|&level| level <= value);
    match above {
        0 => 0,
        16 => 15,
        _ => (above - 1 + usize::from(draw < (value - levels[above - 1]) / (levels[above] - levels[above - 1]))) as u8,
    }
}

/// Merges `loras` into dense, `int8.convrot`, `fp8.rowwise`, `nvfp4` or `w4a8.convrot` weight bytes on the CPU.
pub fn bake_weight_bytes(
    loras: &LoraSet,
    module_key: &str,
    base: &[u8],
    spec: DenseWeightSpec,
) -> Result<Vec<u8>, ExecError> {
    let (n, k) = (spec.out_features, spec.in_features);
    match spec.encoding {
        WeightEncoding::Bf16 | WeightEncoding::F16 | WeightEncoding::F32 => {
            bake_dense_weight_bytes(loras, module_key, base, spec)
        }
        WeightEncoding::Int8 => bake_int8_convrot_weight_bytes(loras, module_key, base, n, k),
        WeightEncoding::Fp8 => bake_fp8_rowwise_weight_bytes(loras, module_key, base, n, k),
        WeightEncoding::NvFp4 => bake_nvfp4_weight_bytes(loras, module_key, base, n, k),
        WeightEncoding::W4a8 => bake_w4a8_cpu(&loras.deltas_for(module_key), module_key, base, n, k, MergeRounding::new(module_key, 0, 0)),
        other => Err(ExecError::Unsupported {
            context: format!("lora_bake({module_key})"),
            detail: format!("LoRA baking on quantized {other} weight is unsupported"),
        }),
    }
}

/// Merges `loras` into dense bytes on the CPU, in `f64`, DoRA included.
pub fn bake_dense_weight_bytes(
    loras: &LoraSet,
    module_key: &str,
    base_bytes: &[u8],
    spec: DenseWeightSpec,
) -> Result<Vec<u8>, ExecError> {
    let Some(dtype) = spec.dense_dtype() else {
        return Err(ExecError::Unsupported {
            context: format!("lora_bake({module_key})"),
            detail: format!(
                "cannot dense-bake LoRA onto quantized {} weight",
                spec.encoding
            ),
        });
    };
    let map_err = |e: crate::Error| ExecError::Backend {
        context: format!("lora_bake({module_key})"),
        detail: e.to_string(),
    };
    let baked = match dtype {
        DType::Bf16 => loras
            .bake_bf16_weight(module_key, base_bytes, spec.out_features, spec.in_features)
            .map_err(map_err)?,
        DType::Fp16 => loras
            .bake_fp16_weight(module_key, base_bytes, spec.out_features, spec.in_features)
            .map_err(map_err)?,
        DType::F32 => {
            let expected = spec
                .out_features
                .checked_mul(spec.in_features)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| ExecError::Backend {
                    context: format!("lora_bake_f32({module_key})"),
                    detail: "byte size overflow".into(),
                })?;
            if base_bytes.len() != expected {
                return Err(ExecError::ByteLengthMismatch {
                    context: format!("lora_bake_f32({module_key})"),
                    expected,
                    actual: base_bytes.len(),
                });
            }
            let base_f32: Vec<f32> = base_bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let merged = loras
                .bake_f32_weight(module_key, &base_f32, spec.out_features, spec.in_features)
                .map_err(map_err)?;
            merged.into_iter().flat_map(f32::to_le_bytes).collect()
        }
        other => {
            return Err(ExecError::Unsupported {
                context: format!("lora_bake({module_key})"),
                detail: format!("unsupported dtype {other}"),
            });
        }
    };
    Ok(baked)
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::atomic::AtomicBool;

    use super::*;
    use crate::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta};

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn decode_f32(bytes: &[u8]) -> Vec<f32> {
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    #[test]
    fn short_ram_drops_no_copy_that_a_plan_holds() {
        let key = |n| BakedWeightKey::new(n, 1, "model", "proj", 0, [0; 32], WeightEncoding::Int8, 0);
        let mut cache = CacheInner::new(64, Some(64));
        let held = Arc::new(vec![0; 8]);
        cache.insert(key(1), Arc::clone(&held)).unwrap();
        cache.insert(key(2), Arc::new(vec![0; 8])).unwrap();
        assert!(!cache.make_room_in_ram(|| false));
        assert!(cache.entries.keys().eq([&key(1)]));
        assert_eq!((cache.stats.current_bytes, cache.stats.evictions), (8, 1));
    }

    #[test]
    fn a_need_for_ram_takes_what_is_longest_unread_and_nobody_holds() {
        let key = |n| BakedWeightKey::new(n, 1, "model", "proj", 0, [0; 32], WeightEncoding::Int8, 0);
        let cache = BakedWeightCache::new(64);
        let held = Arc::new(vec![0; 8]);
        cache.insert(key(1), Arc::clone(&held));
        (2..5).for_each(|n| cache.insert(key(n), Arc::new(vec![0; 8])));
        assert!(cache.get(&key(2)).is_some());
        assert_eq!(cache.give_ram(9), 16);
        assert_eq!([1, 2, 3, 4].map(|n| cache.get(&key(n)).is_some()), [true, true, false, false]);
        assert_eq!(cache.give_ram(100), 8);
        assert!(cache.get(&key(1)).is_some());
    }

    /// The RAM is full of weights with a LoRA worked in: a step whose values have to wait there gets what it needs from those that
    /// nobody reads, and no more of them go than that takes (cr-732).
    #[test]
    fn a_step_gets_ram_from_merged_weights_that_nobody_reads() {
        struct Merged(BakedWeightCache);
        impl crate::exec::cuda_backend::WeightByteSource for Merged {
            fn load_weight_bytes(&self, _: &str, key: &str) -> Result<Vec<u8>, ExecError> {
                Err(ExecError::Backend { context: "test".into(), detail: key.into() })
            }
            fn give_ram(&self, bytes: u64) -> u64 {
                self.0.give_ram(bytes)
            }
        }
        const RAM: usize = 64;
        let merged = Merged(BakedWeightCache::new(RAM));
        let read = Arc::new(vec![0; 16]);
        for n in 0..4 {
            let bytes = if n == 0 { Arc::clone(&read) } else { Arc::new(vec![0; 16]) };
            merged.0.insert(BakedWeightKey::new(n, 1, "model", "proj", 0, [0; 32], WeightEncoding::Int8, 0), bytes);
        }
        let held = || merged.0.stats().current_bytes;
        let step = |bytes: usize| {
            let budget = varena::PinnedHostBudget::with_limit(RAM);
            let short = || (bytes + held()).saturating_sub(RAM) as u64;
            crate::exec::cuda_backend::ram_for_a_step(&budget, bytes, Some(&merged), short, || (bytes + held() <= RAM).then_some(())).is_some()
        };
        assert_eq!(held(), RAM);
        assert!(step(24) && held() == 32);
        assert!(step(32) && held() == 32, "there was room already");
        assert!(!step(56) && held() == 16, "the one that is read stays");
    }

    #[test]
    fn nvfp4_scales_lie_in_cublaslts_order() {
        use crate::exec::graph::{nvfp4_scale_bytes, nvfp4_scales_in_order};
        // Four blocks of a row side by side, 32 rows 16 apart, the next 32 rows 4 further; then the next four blocks, then the next 128 rows.
        for ((row, blk), at) in [((0, 3), 3), ((1, 0), 16), ((32, 1), 5), ((127, 3), 511), ((0, 4), 512), ((128, 0), 1024)] {
            assert_eq!(nvfp4_scale_at(row, blk, 6), at, "({row}, {blk})");
        }
        for (n, blocks) in [(130, 6), (256, 8)] {
            let k = blocks * 16;
            let rows: Vec<u8> = (0..n * blocks).map(|i| (i % 127) as u8).collect();
            let mut card = vec![0; nvfp4_scale_bytes(n as u64, k as u64).unwrap() as usize];
            nvfp4_scales_in_order(&rows, n, k, &mut card).unwrap();
            assert!((0..n * blocks).all(|i| card[nvfp4_scale_at(i / blocks, i % blocks, blocks)] == rows[i]));
            assert!(nvfp4_scales_in_order(&rows[1..], n, k, &mut card).is_err());

            // The ring's readers take it in pieces, from a file that has it in two.
            let mut file = tempfile::tempfile().unwrap();
            std::io::Write::write_all(&mut file, &[&[9; 7], &rows[500..], &rows[..500]].concat()).unwrap();
            let (file, rest) = (Arc::new(file), rows.len() - 500);
            let pieces = vec![(Arc::clone(&file), 7 + rest as u64, 500), (file, 7, rest)];
            let scales = crate::exec::cuda_backend::Nvfp4ScaleFile::new(n, k, pieces).unwrap();
            for piece in [64, 1000, 1024, 5000] {
                let mut out = vec![0xAA; card.len()];
                for (nth, out) in out.chunks_mut(piece).enumerate() {
                    scales.read(nth * piece, out).unwrap();
                }
                assert_eq!(out, card, "in pieces of {piece}");
            }
        }
    }

    #[test]
    fn source_scoped_keys_lru_bound_stale_rejection_and_dora_zero_norm() {
        let src_a = next_source_instance_id();
        let src_b = next_source_instance_id();
        assert_ne!(src_a, src_b);

        let dora = LoraLayerDelta::new(
            "blk.0.proj",
            2,
            2,
            1,
            1.0,
            vec![1.0, 0.0],
            vec![0.0, 0.0],
            Some(vec![10.0, 7.0]),
            LoraFormat::Dora,
        )
        .unwrap();
        let lora = LoraLayerDelta::new(
            "blk.1.proj",
            2,
            2,
            1,
            1.0,
            vec![1.0, 1.0],
            vec![2.0, 3.0],
            None,
            LoraFormat::StandardLora,
        )
        .unwrap();
        let loras = LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            "dora_test",
            LoraFormat::Dora,
            0.5,
            vec![dora, lora],
        ));
        let digest = compute_lora_set_digest(&loras);
        assert_ne!(digest, [0u8; 32]);

        let cache = BakedWeightCache::new(32); // fits two 16B weights
        let key_a = BakedWeightKey::new(
            src_a,
            1,
            "model",
            "blk.0.proj.weight",
            1,
            digest,
            WeightEncoding::F32,
            0,
        );
        let key_b = BakedWeightKey::new(
            src_b,
            1,
            "model",
            "blk.0.proj.weight",
            1,
            digest,
            WeightEncoding::F32,
            0,
        );
        assert_ne!(key_a, key_b);

        let base_a = f32_bytes(&[3.0, 4.0, 0.0, 0.0]);
        let base_b = f32_bytes(&[6.0, 8.0, 0.0, 0.0]);
        let spec = DenseWeightSpec::new(WeightEncoding::F32, 2, 2);

        let first_a = cache
            .get_or_bake_checked(
                key_a.clone(),
                || true,
                || bake_dense_weight_bytes(&loras, "blk.0.proj", &base_a, spec),
            )
            .unwrap();
        let second_a = cache
            .get_or_bake_checked(key_a.clone(), || true, || panic!("must hit cache"))
            .unwrap();
        assert_eq!(first_a, second_a);
        let vals_a = decode_f32(&first_a);
        assert!((vals_a[0] - 4.5).abs() < 1e-6 && (vals_a[1] - 6.0).abs() < 1e-6);
        assert_eq!(&vals_a[2..4], &[0.0, 0.0]);

        let first_b = cache
            .get_or_bake_checked(
                key_b.clone(),
                || true,
                || bake_dense_weight_bytes(&loras, "blk.0.proj", &base_b, spec),
            )
            .unwrap();
        assert_ne!(first_a, first_b, "distinct sources must never collide");

        // Invalidating source A leaves source B cached.
        assert_eq!(cache.invalidate_source(src_a), 1);
        assert!(cache.get(&key_a).is_none());
        assert!(cache.get(&key_b).is_some());

        // Stale in-flight publication is rejected and never inserted.
        let fresh = AtomicBool::new(true);
        let stale_key = BakedWeightKey::new(
            src_a,
            1,
            "model",
            "blk.1.proj.weight",
            1,
            digest,
            WeightEncoding::F32,
            0,
        );
        let err = cache.get_or_bake_checked(
            stale_key.clone(),
            || fresh.load(Ordering::Acquire),
            || {
                fresh.store(false, Ordering::Release);
                Ok(f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
            },
        );
        assert!(err.is_err());
        assert!(cache.get(&stale_key).is_none());
        assert_eq!(cache.stats().stale_rejections, 1);

        // Quantized weights are refused loudly with ExecError::Unsupported on dense-only helper.
        let q_spec = DenseWeightSpec::new(WeightEncoding::Int8, 2, 2);
        let q_err = bake_dense_weight_bytes(&loras, "blk.0.proj", &[0u8; 4], q_spec);
        assert!(matches!(q_err, Err(ExecError::Unsupported { .. })));
    }

    /// The writer's levels (`tensorfs-tools`, `w4a8.rs`), each group's scale from its largest value.
    pub(crate) fn encode_w4a8_packed(plain: &[f32], rows: usize, cols: usize) -> Result<Vec<u8>, ExecError> {
        const LEVELS: [f32; 16] = [
            -0.980602, -0.794529, -0.638165, -0.500986, -0.377321, -0.263187, -0.155210, -0.050720,
            0.052541, 0.156985, 0.265284, 0.379533, 0.502636, 0.638953, 0.794876, 0.980671,
        ];
        let layout = WeightEncoding::W4a8.quant_layout(&[rows, cols]).unwrap();
        let at = |part: usize| layout.parts()[part].offset as usize;
        let mut out = vec![0u8; layout.bytes as usize];
        for (q, level) in LEVELS.iter().enumerate() {
            out[at(3) + q * 4..at(3) + (q + 1) * 4].copy_from_slice(&level.to_le_bytes());
        }
        let largest = |values: &[f32]| values.iter().fold(0.0_f32, |max, v| max.max(v.abs()));
        for (r, row) in plain.chunks_exact(cols).enumerate() {
            let mut row = row.to_vec();
            fwht256_regular_in_place(&mut row);
            let scale = largest(&row) / 127.0;
            out[at(2) + r * 4..at(2) + (r + 1) * 4].copy_from_slice(&scale.to_le_bytes());
            for (g, group) in row.chunks_exact(16).enumerate() {
                let place = r * cols / 16 + g;
                out[at(1) + place] = e4m3_at_least(largest(group) / scale / 0.980671);
                let levels = W4a8::levels(&LEVELS, out[at(1) + place]);
                for (i, value) in group.iter().enumerate() {
                    let off = |q: &usize| (levels[*q] - value / scale).abs();
                    let code = (0..16).min_by(|a, b| off(a).total_cmp(&off(b))).unwrap() as u8;
                    out[place * 8 + i / 2] |= if i % 2 == 0 { code } else { code << 4 };
                }
            }
        }
        Ok(out)
    }

    /// A code is the lower or the upper neighbour, on average the value itself, and nothing beyond the ends.
    #[test]
    fn w4a8_rounds_between_levels_that_are_not_evenly_spaced() {
        let levels: [f32; 16] = std::array::from_fn(|q| (q * q) as f32 - 100.0);
        let value = -100.0 + 9.0 + 2.0;
        let mean = (0..1000).map(|i| levels[usize::from(between_levels(&levels, value, i as f32 / 1000.0))]).sum::<f32>() / 1000.0;
        assert!((mean - value).abs() < 0.02, "{mean} for {value}");
        assert_eq!([-1e9, -100.0, 125.0, 1e9].map(|value| between_levels(&levels, value, 0.5)), [0, 0, 15, 15]);
    }

    /// A LoRA's change is often a hundredth of a quantized weight's step. Rounded to the nearest step it would be gone.
    #[test]
    fn a_change_of_a_hundredth_of_a_step_arrives_and_a_strong_one_adds_no_more_than_a_rounding() {
        let (rows, cols) = (256usize, 4096usize);
        // Sums of uniform numbers, so that most weights are small beside their row's largest, as in a model.
        let mut state = 7u64;
        let mut some = || {
            (0..6).map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
            }).sum::<f32>()
        };
        let plain: Vec<f32> = (0..rows * cols).map(|_| some()).collect();
        let (up, down): (Vec<f32>, Vec<f32>) = ((0..rows).map(|_| some()).collect(), (0..cols).map(|_| some()).collect());
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum::<f64>();
        let minus = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a - b).collect::<Vec<f32>>();
        type Encode = fn(&[f32], usize, usize) -> Result<Vec<u8>, ExecError>;
        type Decode = fn(&[u8], usize, usize) -> Result<Vec<f32>, ExecError>;
        // NVFP4's largest value of a block can't grow by less than a sixth, so a little is lost there, and as in W4A8's groups.
        for (encoding, encode, decode, arrives) in [
            (WeightEncoding::Int8, encode_int8_convrot_packed as Encode, decode_int8_convrot_packed as Decode, 0.95),
            (WeightEncoding::Fp8, encode_fp8_rowwise_packed, decode_fp8_rowwise_packed, 0.95),
            (WeightEncoding::NvFp4, encode_nvfp4_packed, decode_nvfp4_packed, 0.9),
            (WeightEncoding::W4a8, encode_w4a8_packed, decode_w4a8_packed, 0.9),
        ] {
            let packed = encode(&plain, rows, cols).unwrap();
            let base = decode(&packed, rows, cols).unwrap();
            let one_rounding = minus(&base, &plain);
            let error = dot(&one_rounding, &one_rounding);
            // A step is about 12^0.5 roundings.
            let step = (error / (rows * cols) as f64).sqrt() * 12f64.sqrt();
            let merged = |strength: f32| {
                let layer = LoraLayerDelta::new("proj", cols, rows, 1, 1.0, down.clone(), up.clone(), None, LoraFormat::StandardLora).unwrap();
                let set = LoraSet::empty().with_adapter(LoraAdapter::from_layers("lora", LoraFormat::StandardLora, strength, vec![layer]));
                let bytes = bake_weight_bytes(&set, "proj", &packed, DenseWeightSpec::new(encoding, rows, cols)).unwrap();
                let change: Vec<f32> = up.iter().flat_map(|u| down.iter().map(move |d| u * d * strength)).collect();
                (bytes, change)
            };
            let added = |bytes: &[u8], change: &[f32]| {
                let off = minus(&minus(&decode(bytes, rows, cols).unwrap(), &base), change);
                (dot(&off, &off) / error).sqrt()
            };
            let size = (dot(&up, &up) * dot(&down, &down) / (rows * cols) as f64).sqrt();
            let weak = (0.01 * step / size) as f32;
            let (bytes, change) = merged(weak);
            assert_eq!(bytes, merged(weak).0, "{encoding}: the same LoRA gives the same weight");
            // A little more of the LoRA changes little: the numbers don't depend on it.
            let (stronger, _) = merged(weak * 1.05);
            let moved = minus(&decode(&stronger, rows, cols).unwrap(), &decode(&bytes, rows, cols).unwrap());
            let off = minus(&decode(&bytes, rows, cols).unwrap(), &base);
            assert!(dot(&moved, &moved) < 0.2 * dot(&off, &off), "{encoding}: 5 % more of the LoRA draws other numbers");
            let arrived = dot(&minus(&decode(&bytes, rows, cols).unwrap(), &base), &change) / dot(&change, &change);
            assert!((arrives..1.05).contains(&arrived), "{encoding}: {arrived:.3} of the LoRA arrives");
            // NVFP4 with scales fitted anew would round the whole weight once more.
            let more = added(&bytes, &change);
            assert!(more < 0.4, "{encoding}: a weak LoRA adds {more:.2} of the error of one rounding");

            let (bytes, change) = merged(0.3);
            let more = added(&bytes, &change);
            assert!(more < 1.6, "{encoding}: a strong LoRA adds {more:.2} of the error of one rounding");
        }
    }

    #[test]
    fn the_numbers_are_those_the_kernel_draws() {
        // The published test vector of Philox-4x32-10.
        assert_eq!(philox([0; 4], [0; 2]), 0x6627_e8d5);
        // A launch counts from its own first row, and no two launches of a weight draw the same.
        let shape = (2048, 4096);
        let rounding = MergeRounding::new("proj", 0, 0);
        assert_ne!(MergeRounding::new("proj", 1, 0).seed(0), MergeRounding::new("proj", 0, 1).seed(0));
        let at = |row, col| rounding.bits(WeightEncoding::Int8, shape, row, col);
        assert_eq!(MergeRounding::rows_at_once(WeightEncoding::Int8, shape.0, shape.1), 512);
        assert_eq!(at(512, 3), philox([3, 0, 0, 0], [rounding.seed(512), rounding.seed(512) ^ 0x9E37_79B9]));
        assert_ne!(at(512, 3), at(0, 3));
    }

    #[test]
    fn int8_convrot_native_lora_bake_matches_analytical_dequant_plus_delta() {
        // A9: Native `int8.convrot` (`H4^⊗4 / 16` Hadamard-256) LoRA baking parity test with
        // alpha != rank (`alpha = 12.0, rank = 4, strength = 0.75`).
        let (out_f, in_f, rank) = (8usize, 256usize, 4usize);
        let mut base_f32 = vec![0.0_f32; out_f * in_f];
        for r in 0..out_f {
            for c in 0..in_f {
                let x = ((r * 31 + c * 17) % 97) as f32 / 97.0 - 0.5;
                base_f32[r * in_f + c] = x * 1.4;
            }
        }
        let base_packed = encode_int8_convrot_packed(&base_f32, out_f, in_f).unwrap();
        let base_dequant = decode_int8_convrot_packed(&base_packed, out_f, in_f).unwrap();

        let mut down = vec![0.0_f32; rank * in_f];
        let mut up = vec![0.0_f32; out_f * rank];
        for ri in 0..rank {
            for c in 0..in_f {
                down[ri * in_f + c] = (((ri * 13 + c * 7) % 29) as f32 / 29.0 - 0.5) * 0.4;
            }
        }
        for r in 0..out_f {
            for ri in 0..rank {
                up[r * rank + ri] = (((r * 11 + ri * 5) % 23) as f32 / 23.0 - 0.5) * 0.5;
            }
        }
        let alpha = 12.0_f32;
        let strength = 0.75_f32;
        let eff_scale = (alpha / rank as f32) * strength;
        let delta = LoraLayerDelta::new(
            "blk.0.proj",
            in_f,
            out_f,
            rank,
            alpha,
            down.clone(),
            up.clone(),
            None,
            LoraFormat::StandardLora,
        )
        .unwrap();
        let loras = LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            "int8_lora",
            LoraFormat::StandardLora,
            strength,
            vec![delta],
        ));

        let baked_packed = bake_weight_bytes(
            &loras,
            "blk.0.proj",
            &base_packed,
            DenseWeightSpec::new(WeightEncoding::Int8, out_f, in_f),
        )
        .expect("native int8.convrot LoRA bake must succeed");
        assert_eq!(baked_packed.len(), base_packed.len());
        assert_ne!(baked_packed, base_packed);

        let baked_dequant = decode_int8_convrot_packed(&baked_packed, out_f, in_f).unwrap();

        // Compare against analytical `dequant(W_int8) + eff_scale * (up @ down)`.
        let mut max_err = 0.0_f32;
        let mut sum_sq_err = 0.0_f64;
        let mut max_delta_mag = 0.0_f32;
        for r in 0..out_f {
            for c in 0..in_f {
                let mut d = 0.0_f32;
                for ri in 0..rank {
                    d += up[r * rank + ri] * down[ri * in_f + c];
                }
                d *= eff_scale;
                max_delta_mag = max_delta_mag.max(d.abs());
                let want = base_dequant[r * in_f + c] + d;
                let got = baked_dequant[r * in_f + c];
                let err = (got - want).abs();
                max_err = max_err.max(err);
                sum_sq_err += f64::from(err) * f64::from(err);
            }
        }
        let rmse = (sum_sq_err / (out_f * in_f) as f64).sqrt();
        assert!(
            max_delta_mag > 0.1,
            "test LoRA delta must be non-trivial, got max_delta_mag={max_delta_mag}"
        );
        // INT8 per-row quantization step is ~amax/127 (~0.008), rotated error is Gaussian-spread.
        assert!(
            rmse < 0.015 && max_err < 0.06,
            "int8.convrot LoRA parity outside INT8 tolerance: rmse={rmse:.6}, max_err={max_err:.6}"
        );

        // Non-256-aligned Int8 columns must still refuse loudly with Unsupported.
        let bad_err = bake_int8_convrot_weight_bytes(&loras, "blk.0.proj", &[0u8; 256], 2, 128);
        assert!(matches!(bad_err, Err(ExecError::Unsupported { .. })));
    }

    #[test]
    fn fp8_rowwise_and_nvfp4_native_lora_bake_match_analytical_dequant_plus_delta() {
        let (out_f, in_f, rank) = (16usize, 64usize, 4usize);
        let mut base_f32 = vec![0.0_f32; out_f * in_f];
        for r in 0..out_f {
            for c in 0..in_f {
                let x = ((r * 29 + c * 13) % 89) as f32 / 89.0 - 0.5;
                base_f32[r * in_f + c] = x * 1.2;
            }
        }
        let mut down = vec![0.0_f32; rank * in_f];
        let mut up = vec![0.0_f32; out_f * rank];
        for ri in 0..rank {
            for c in 0..in_f {
                down[ri * in_f + c] = (((ri * 17 + c * 7) % 31) as f32 / 31.0 - 0.5) * 0.45;
            }
        }
        for r in 0..out_f {
            for ri in 0..rank {
                up[r * rank + ri] = (((r * 11 + ri * 5) % 23) as f32 / 23.0 - 0.5) * 0.55;
            }
        }
        let alpha = 8.0_f32;
        let strength = 0.75_f32;
        let eff_scale = (alpha / rank as f32) * strength;
        let delta = LoraLayerDelta::new(
            "blk.0.proj",
            in_f,
            out_f,
            rank,
            alpha,
            down.clone(),
            up.clone(),
            None,
            LoraFormat::StandardLora,
        )
        .unwrap();
        let loras = LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            "quant_lora",
            LoraFormat::StandardLora,
            strength,
            vec![delta],
        ));

        // 1. FP8 rowwise LoRA bake parity vs analytical `dequant(W_fp8) + eff_scale * (up @ down)`.
        let fp8_base = encode_fp8_rowwise_packed(&base_f32, out_f, in_f).unwrap();
        let fp8_base_deq = decode_fp8_rowwise_packed(&fp8_base, out_f, in_f).unwrap();
        let fp8_baked = bake_weight_bytes(
            &loras,
            "blk.0.proj",
            &fp8_base,
            DenseWeightSpec::new(WeightEncoding::Fp8, out_f, in_f),
        )
        .expect("fp8.rowwise LoRA bake must succeed");
        assert_eq!(fp8_baked.len(), fp8_base.len());
        assert_ne!(fp8_baked, fp8_base);
        let fp8_baked_deq = decode_fp8_rowwise_packed(&fp8_baked, out_f, in_f).unwrap();
        let mut fp8_sq_err = 0.0_f64;
        let mut fp8_max_err = 0.0_f32;
        for r in 0..out_f {
            for c in 0..in_f {
                let mut d = 0.0_f32;
                for ri in 0..rank {
                    d += up[r * rank + ri] * down[ri * in_f + c];
                }
                let want = fp8_base_deq[r * in_f + c] + d * eff_scale;
                let err = (fp8_baked_deq[r * in_f + c] - want).abs();
                fp8_max_err = fp8_max_err.max(err);
                fp8_sq_err += f64::from(err) * f64::from(err);
            }
        }
        let fp8_rmse = (fp8_sq_err / (out_f * in_f) as f64).sqrt();
        assert!(
            fp8_rmse < 0.04 && fp8_max_err < 0.16,
            "fp8.rowwise LoRA parity outside E4M3 tolerance: rmse={fp8_rmse:.6}, max_err={fp8_max_err:.6}"
        );

        // 2. NVFP4 LoRA bake parity vs analytical `dequant(W_nvfp4) + eff_scale * (up @ down)`.
        let fp4_base = encode_nvfp4_packed(&base_f32, out_f, in_f).unwrap();
        let fp4_base_deq = decode_nvfp4_packed(&fp4_base, out_f, in_f).unwrap();
        let fp4_baked = bake_weight_bytes(
            &loras,
            "blk.0.proj",
            &fp4_base,
            DenseWeightSpec::new(WeightEncoding::NvFp4, out_f, in_f),
        )
        .expect("nvfp4 LoRA bake must succeed");
        assert_eq!(fp4_baked.len(), fp4_base.len());
        assert_ne!(fp4_baked, fp4_base);
        let fp4_baked_deq = decode_nvfp4_packed(&fp4_baked, out_f, in_f).unwrap();
        let mut fp4_sq_err = 0.0_f64;
        let mut fp4_sum_sq_want = 0.0_f64;
        for r in 0..out_f {
            for c in 0..in_f {
                let mut d = 0.0_f32;
                for ri in 0..rank {
                    d += up[r * rank + ri] * down[ri * in_f + c];
                }
                let want = fp4_base_deq[r * in_f + c] + d * eff_scale;
                let err = f64::from(fp4_baked_deq[r * in_f + c] - want);
                fp4_sq_err += err * err;
                fp4_sum_sq_want += f64::from(want) * f64::from(want);
            }
        }
        let fp4_rel_l2 = (fp4_sq_err / fp4_sum_sq_want.max(1e-12)).sqrt();
        assert!(
            fp4_rel_l2 < 0.25,
            "nvfp4 LoRA parity outside E2M1 block-16 tolerance: rel_l2={fp4_rel_l2:.6}"
        );

        // Non-16-aligned NVFP4 columns must refuse loudly with Unsupported.
        let bad_fp4 = bake_nvfp4_weight_bytes(&loras, "blk.0.proj", &[0u8; 256], 4, 12);
        assert!(matches!(bad_fp4, Err(ExecError::Unsupported { .. })));
    }
}
