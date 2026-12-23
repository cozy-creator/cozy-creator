//! Bounded source-scoped baked LoRA/DoRA weight cache and pre-Ready GPU-bake hook
//! (`cr-430`, `cr-444` P0-1, `review-5400-exec` S1/S2).
//!
//! Architecture invariants:
//! - Every weight source owns a process-global monotonic `source_id` via
//!   [`next_source_instance_id`]. [`BakedWeightKey`] includes
//!   `(source_id, base_revision, slot, key, lora_epoch, adapter_digest, encoding, conversion_policy)`
//!   so two stores sharing one [`BakedWeightCache`] NEVER cross-hit another checkpoint.
//! - In-flight bakes are checked against `(base_revision, lora_epoch)` via
//!   [`BakedWeightCache::get_or_bake_checked`] before insertion so stale bakes are rejected.
//! - GPU baking (`Engine::is_cuda()`) runs strictly BEFORE `Ready` and never silently falls back
//!   to CPU baking on GPU OOM or silently drops DoRA magnitudes.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use serde::{Deserialize, Serialize};

use crate::exec::executor::ExecError;
use crate::exec::graph::{DType, WeightEncoding};
use crate::v1::adapter::{LoraDelta, LoraEpochDigest, LoraSet};
use crate::v1::engine::Engine;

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

    fn insert(&mut self, key: BakedWeightKey, bytes: Arc<Vec<u8>>) -> Result<(), ExecError> {
        let len = bytes.len();
        if self.stats.max_bytes == 0 || len > self.stats.max_bytes {
            // Oversized individual weights are served by the existing streaming path.
            return Ok(());
        }
        self.reap_retired();
        self.remove_key(&key);
        while self.stats.current_bytes.saturating_add(len) > self.stats.max_bytes {
            let victim = self
                .lru
                .values()
                .find(|k| {
                    self.entries
                        .get(*k)
                        .is_some_and(|(v, _)| Arc::strong_count(v) == 1)
                })
                .cloned();
            let Some(victim) = victim else {
                return Err(ExecError::OutOfMemory {
                    location: "baked weight cache: host buffers still in use".into(),
                    requested_bytes: len as u64,
                    available_bytes: self
                        .stats
                        .max_bytes
                        .saturating_sub(self.stats.current_bytes)
                        as u64,
                });
            };
            self.remove_key(&victim);
            self.stats.evictions = self.stats.evictions.saturating_add(1);
        }
        // Under multi-process / container cgroup memory pressure (e.g. 2-GPU Ulysses upscale with
        // a 5.8 GiB rank-576 LoRA on a 62 GB cgroup host), re-check live OS/cgroup headroom before
        // retaining additional baked host copies: evict oldest LRU entries until headroom allows,
        // or skip host caching (the caller still holds `Arc<Vec<u8>>` for immediate H2D upload).
        if self.dynamic_host_ceiling.is_some() {
            while !self.lru.is_empty() && !varena::live_host_admission_allows(len) {
                let Some((&oldest_seq, _)) = self.lru.iter().next() else {
                    break;
                };
                if let Some(evicted_key) = self.lru.remove(&oldest_seq)
                    && let Some((evicted, _)) = self.entries.remove(&evicted_key)
                {
                    self.stats.current_bytes =
                        self.stats.current_bytes.saturating_sub(evicted.len());
                    self.stats.evictions = self.stats.evictions.saturating_add(1);
                }
            }
            if !varena::live_host_admission_allows(len) {
                self.stats.entries = self.entries.len();
                return Ok(());
            }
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

    /// Attempt to expand `max_bytes` to cover `required_bytes` if this cache has a dynamic
    /// host-RAM ceiling (`A9`) and live OS memory admission permits the increase.
    pub fn try_grow_for_plan(&self, required_bytes: usize) -> bool {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if required_bytes <= inner.stats.max_bytes {
            return true;
        }
        let Some(ceiling) = inner.dynamic_host_ceiling else {
            return false;
        };
        if required_bytes > ceiling {
            return false;
        }
        let delta = required_bytes.saturating_sub(inner.stats.max_bytes);
        if !varena::live_host_admission_allows(delta) {
            return false;
        }
        inner.stats.max_bytes = required_bytes;
        true
    }

    #[inline]
    pub fn max_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stats
            .max_bytes
    }

    #[inline]
    pub fn has_dynamic_host_ceiling(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .dynamic_host_ceiling
            .is_some()
    }

    /// Unused capacity plus entries the LRU can actually evict. Plan hits
    /// are borrowed during this check, so they are charged exactly once.
    pub(crate) fn available_for_misses(&self) -> usize {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.reap_retired();
        let free = inner
            .stats
            .max_bytes
            .saturating_sub(inner.stats.current_bytes);
        inner
            .entries
            .values()
            .filter(|(bytes, _)| Arc::strong_count(bytes) == 1)
            .fold(free, |room, (bytes, _)| room.saturating_add(bytes.len()))
    }

    pub(crate) fn contains_all(&self, held: &[(BakedWeightKey, Arc<Vec<u8>>)]) -> bool {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        held.iter().all(|(key, bytes)| {
            inner
                .entries
                .get(key)
                .is_some_and(|(v, _)| Arc::ptr_eq(bytes, v))
        })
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
        bake: impl FnOnce() -> Result<(Vec<u8>, bool), ExecError>,
    ) -> Result<Arc<Vec<u8>>, ExecError> {
        if let Some(hit) = self.get(&key) {
            return Ok(hit);
        }
        let (bytes, used_gpu) = bake()?;
        let arc = Arc::new(bytes);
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
        if used_gpu {
            inner.stats.gpu_bakes = inner.stats.gpu_bakes.saturating_add(1);
        } else {
            inner.stats.cpu_bakes = inner.stats.cpu_bakes.saturating_add(1);
        }
        // Another loader may have finished this exact bake while our lock
        // was released. Preserve its readers and avoid charging it twice.
        if let Some((published, _)) = inner.entries.get(&key) {
            return Ok(Arc::clone(published));
        }
        inner.insert(key, Arc::clone(&arc))?;
        Ok(arc)
    }

    /// Return cached bytes on hit, or run `bake` outside the lock (`(bytes, used_gpu)`) on miss.
    pub fn get_or_bake(
        &self,
        key: BakedWeightKey,
        bake: impl FnOnce() -> Result<(Vec<u8>, bool), ExecError>,
    ) -> Result<Arc<Vec<u8>>, ExecError> {
        self.get_or_bake_checked(key, || true, bake)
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

    /// Remove stale entries for `source_id` whose `(base_revision, lora_epoch, adapter_digest)`
    /// no longer match, without disturbing any other source sharing this cache.
    pub fn retain_source_epoch(
        &self,
        source_id: u64,
        base_revision: u64,
        lora_epoch: u64,
        adapter_digest: [u8; 32],
    ) -> usize {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let stale: Vec<_> = inner
            .entries
            .keys()
            .filter(|k| {
                k.source_id == source_id
                    && (k.base_revision != base_revision
                        || k.lora_epoch != lora_epoch
                        || k.adapter_digest != adapter_digest)
            })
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
            WeightEncoding::Int8
            | WeightEncoding::Fp8
            | WeightEncoding::NvFp4
            | WeightEncoding::GgmlQ8_0
            | WeightEncoding::GgmlQ5_0
            | WeightEncoding::GgmlQ5_1
            | WeightEncoding::GgmlQ4K
            | WeightEncoding::GgmlQ5K
            | WeightEncoding::GgmlQ6K => None,
        }
    }
}

/// GPU-bake hook invoked BEFORE `Ready` (or inside a pre-allocated pre-Ready scratch workspace)
/// when [`Engine::is_cuda`] is `true`.
///
/// Must NEVER silently fall back to CPU baking on GPU OOM or silently drop DoRA magnitudes;
/// unsupported lanes must return `Err(ExecError::Unsupported { .. })`.
pub trait DenseLoraGpuBakeHook: Send + Sync {
    #[allow(clippy::too_many_arguments)]
    fn try_bake_dense_bytes(
        &self,
        engine: &Engine,
        loras: &LoraSet,
        module_key: &str,
        base_bytes: &[u8],
        dtype: DType,
        out_features: usize,
        in_features: usize,
    ) -> Result<Option<Vec<u8>>, ExecError>;

    /// Native GPU `int8.convrot` (`H4^⊗4 / 16` regular Hadamard-256) LoRA baking over canonical
    /// packed `[weight, scale]` bytes (`A9`).
    #[allow(clippy::too_many_arguments)]
    fn try_bake_int8_convrot_bytes(
        &self,
        engine: &Engine,
        loras: &LoraSet,
        module_key: &str,
        base_packed_bytes: &[u8],
        out_features: usize,
        in_features: usize,
    ) -> Result<Option<Vec<u8>>, ExecError> {
        let _ = (
            engine,
            loras,
            module_key,
            base_packed_bytes,
            out_features,
            in_features,
        );
        Ok(None)
    }

    /// Native GPU `fp8.rowwise` (OCP E4M3FN weights + per-row F32 scales) LoRA baking over
    /// canonical packed `[weight, scale]` bytes (`cr-434` Item 7).
    #[allow(clippy::too_many_arguments)]
    fn try_bake_fp8_rowwise_bytes(
        &self,
        engine: &Engine,
        loras: &LoraSet,
        module_key: &str,
        base_packed_bytes: &[u8],
        out_features: usize,
        in_features: usize,
    ) -> Result<Option<Vec<u8>>, ExecError> {
        let _ = (
            engine,
            loras,
            module_key,
            base_packed_bytes,
            out_features,
            in_features,
        );
        Ok(None)
    }

    /// Native GPU `nvfp4` (group-16 E2M1 `low_first` nibbles + E4M3 block scales + global F32
    /// `scale_2`) LoRA baking over canonical packed `[weight, scale, scale_2]` bytes (`cr-434` Item 7).
    #[allow(clippy::too_many_arguments)]
    fn try_bake_nvfp4_bytes(
        &self,
        engine: &Engine,
        loras: &LoraSet,
        module_key: &str,
        base_packed_bytes: &[u8],
        out_features: usize,
        in_features: usize,
    ) -> Result<Option<Vec<u8>>, ExecError> {
        let _ = (
            engine,
            loras,
            module_key,
            base_packed_bytes,
            out_features,
            in_features,
        );
        Ok(None)
    }
}

/// Pre-Ready reusable CUDA device scratch workspace for bounded streaming-window LoRA baking
/// when a plan's total adapted weights exceed `BakedWeightCache::max_bytes()` (`A9`).
///
/// Allocated strictly BEFORE `Ready` so post-Ready `weight_h2d` performs ZERO device allocations.
#[cfg(feature = "cuda")]
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct CudaBakeScratchReq {
    pub(crate) up_bytes: usize,
    pub(crate) down_bytes: usize,
    pub(crate) f32_bytes: usize,
    pub(crate) raw_bytes: usize,
    pub(crate) dst_packed_bytes: usize,
    pub(crate) amax_scratch_bytes: usize,
    pub(crate) row_gain_bytes: usize,
}

#[cfg(feature = "cuda")]
#[derive(Default)]
pub(crate) struct PreallocatedCudaBakeScratch {
    up_buf: Option<crate::cuda_ffi::DeviceBuf>,
    down_buf: Option<crate::cuda_ffi::DeviceBuf>,
    delta_buf: Option<crate::cuda_ffi::DeviceBuf>,
    w_f32_buf: Option<crate::cuda_ffi::DeviceBuf>,
    raw_buf: Option<crate::cuda_ffi::DeviceBuf>,
    dst_packed_buf: Option<crate::cuda_ffi::DeviceBuf>,
    amax_scratch_buf: Option<crate::cuda_ffi::DeviceBuf>,
    row_gain_buf: Option<crate::cuda_ffi::DeviceBuf>,
    pinned_up: Option<crate::cuda_ffi::PinnedHostBuf>,
    pinned_down: Option<crate::cuda_ffi::PinnedHostBuf>,
    pinned_src: Option<crate::cuda_ffi::PinnedHostBuf>,
    pinned_dst: Option<crate::cuda_ffi::PinnedHostBuf>,
}

#[cfg(feature = "cuda")]
impl PreallocatedCudaBakeScratch {
    pub(crate) fn clear(&mut self) {
        self.up_buf = None;
        self.down_buf = None;
        self.delta_buf = None;
        self.w_f32_buf = None;
        self.raw_buf = None;
        self.dst_packed_buf = None;
        self.amax_scratch_buf = None;
        self.row_gain_buf = None;
        self.pinned_up = None;
        self.pinned_down = None;
        self.pinned_src = None;
        self.pinned_dst = None;
    }

    pub(crate) fn ensure_capacity(
        &mut self,
        engine: &Engine,
        req: CudaBakeScratchReq,
    ) -> Result<(), ExecError> {
        use crate::cuda_ffi::{DeviceBuf, PinnedHostBuf};

        let cuda = engine.cuda_inner().map_err(|e| ExecError::Backend {
            context: "preallocate_cuda_lora_bake_scratch".to_owned(),
            detail: e.to_string(),
        })?;
        let (driver, device, stream) = (cuda.driver_arc(), cuda.device(), cuda.compute_stream());
        let ensure_buf =
            |slot: &mut Option<DeviceBuf>, needed: usize, tag: &str| -> Result<(), ExecError> {
                if needed == 0 {
                    return Ok(());
                }
                if slot.as_ref().is_some_and(|b| b.bytes() >= needed) {
                    return Ok(());
                }
                let alloc_len = needed.max(256);
                let buf =
                    DeviceBuf::alloc_on_stream(Arc::clone(&driver), device, alloc_len, stream)
                        .map_err(|e| map_cuda_bake_err(tag, alloc_len, e))?;
                *slot = Some(buf);
                Ok(())
            };
        ensure_buf(&mut self.up_buf, req.up_bytes, "lora_bake_scratch_up")?;
        ensure_buf(&mut self.down_buf, req.down_bytes, "lora_bake_scratch_down")?;
        ensure_buf(
            &mut self.delta_buf,
            req.f32_bytes,
            "lora_bake_scratch_delta",
        )?;
        ensure_buf(&mut self.w_f32_buf, req.f32_bytes, "lora_bake_scratch_wf32")?;
        ensure_buf(&mut self.raw_buf, req.raw_bytes, "lora_bake_scratch_raw")?;
        ensure_buf(
            &mut self.dst_packed_buf,
            req.dst_packed_bytes,
            "lora_bake_scratch_dst",
        )?;
        ensure_buf(
            &mut self.amax_scratch_buf,
            req.amax_scratch_bytes,
            "lora_bake_scratch_amax",
        )?;
        ensure_buf(
            &mut self.row_gain_buf,
            req.row_gain_bytes,
            "lora_bake_scratch_row_gain",
        )?;
        // Budgeted page-locked staging buffers for async H2D + fast D2H during cold LoRA baking;
        // gracefully omitted when `GlobalPinnedHostBudget` or `MemAvailable` is tight.
        let budget = varena::global_pinned_host_budget();
        let ensure_pinned = |slot: &mut Option<PinnedHostBuf>, needed: usize| {
            if needed == 0 || slot.as_ref().is_some_and(|b| b.len() >= needed) {
                return;
            }
            *slot = None;
            if let Ok(Some(buf)) =
                PinnedHostBuf::try_alloc_zeroed_budgeted(Arc::clone(&driver), needed, budget)
            {
                *slot = Some(buf);
            }
        };
        ensure_pinned(&mut self.pinned_up, req.up_bytes);
        ensure_pinned(&mut self.pinned_down, req.down_bytes);
        ensure_pinned(&mut self.pinned_src, req.raw_bytes);
        ensure_pinned(&mut self.pinned_dst, req.dst_packed_bytes);
        Ok(())
    }
}

/// Default [`DenseLoraGpuBakeHook`] running cuBLASLt FP32 `B @ A` + F32 addition (for dense
/// BF16/FP16/F32) and native `lora_bake_int8_convrot` (for `int8.convrot`) on CUDA when
/// `engine.is_cuda()` is `true`. Refuses GPU DoRA with [`ExecError::Unsupported`] and propagates
/// GPU OOM as [`ExecError::OutOfMemory`] rather than silently falling back to CPU baking.
#[derive(Debug, Default, Clone, Copy)]
pub struct EngineDenseLoraGpuBaker;

impl DenseLoraGpuBakeHook for EngineDenseLoraGpuBaker {
    fn try_bake_dense_bytes(
        &self,
        engine: &Engine,
        loras: &LoraSet,
        module_key: &str,
        base_bytes: &[u8],
        dtype: DType,
        out_features: usize,
        in_features: usize,
    ) -> Result<Option<Vec<u8>>, ExecError> {
        if !engine.is_cuda() {
            return Ok(None);
        }
        #[cfg(feature = "cuda")]
        {
            bake_dense_lora_cuda(
                engine,
                loras,
                module_key,
                base_bytes,
                dtype,
                out_features,
                in_features,
                None,
            )
            .map(Some)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (
                loras,
                module_key,
                base_bytes,
                dtype,
                out_features,
                in_features,
            );
            Err(ExecError::Unsupported {
                context: format!("gpu_lora_bake({module_key})"),
                detail: "CUDA engine requested GPU LoRA bake in a build without `cuda` feature"
                    .to_owned(),
            })
        }
    }

    fn try_bake_int8_convrot_bytes(
        &self,
        engine: &Engine,
        loras: &LoraSet,
        module_key: &str,
        base_packed_bytes: &[u8],
        out_features: usize,
        in_features: usize,
    ) -> Result<Option<Vec<u8>>, ExecError> {
        if !engine.is_cuda() {
            return Ok(None);
        }
        #[cfg(feature = "cuda")]
        {
            bake_int8_convrot_lora_cuda(
                engine,
                loras,
                module_key,
                base_packed_bytes,
                out_features,
                in_features,
                None,
            )
            .map(Some)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (
                loras,
                module_key,
                base_packed_bytes,
                out_features,
                in_features,
            );
            Err(ExecError::Unsupported {
                context: format!("gpu_int8_convrot_lora_bake({module_key})"),
                detail: "CUDA engine requested GPU int8.convrot LoRA bake in a build without `cuda` feature"
                    .to_owned(),
            })
        }
    }

    fn try_bake_fp8_rowwise_bytes(
        &self,
        engine: &Engine,
        loras: &LoraSet,
        module_key: &str,
        base_packed_bytes: &[u8],
        out_features: usize,
        in_features: usize,
    ) -> Result<Option<Vec<u8>>, ExecError> {
        if !engine.is_cuda() {
            return Ok(None);
        }
        #[cfg(feature = "cuda")]
        {
            bake_fp8_rowwise_lora_cuda(
                engine,
                &loras.deltas_for(module_key),
                module_key,
                base_packed_bytes,
                out_features,
                in_features,
                None,
            )
            .map(Some)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (
                loras,
                module_key,
                base_packed_bytes,
                out_features,
                in_features,
            );
            Err(ExecError::Unsupported {
                context: format!("gpu_fp8_rowwise_lora_bake({module_key})"),
                detail: "CUDA engine requested GPU fp8.rowwise LoRA bake in a build without `cuda` feature"
                    .to_owned(),
            })
        }
    }

    fn try_bake_nvfp4_bytes(
        &self,
        engine: &Engine,
        loras: &LoraSet,
        module_key: &str,
        base_packed_bytes: &[u8],
        out_features: usize,
        in_features: usize,
    ) -> Result<Option<Vec<u8>>, ExecError> {
        if !engine.is_cuda() {
            return Ok(None);
        }
        #[cfg(feature = "cuda")]
        {
            bake_nvfp4_lora_cuda(
                engine,
                &loras.deltas_for(module_key),
                module_key,
                base_packed_bytes,
                out_features,
                in_features,
                None,
            )
            .map(Some)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (
                loras,
                module_key,
                base_packed_bytes,
                out_features,
                in_features,
            );
            Err(ExecError::Unsupported {
                context: format!("gpu_nvfp4_lora_bake({module_key})"),
                detail: "CUDA engine requested GPU nvfp4 LoRA bake in a build without `cuda` feature"
                    .to_owned(),
            })
        }
    }
}

#[cfg(feature = "cuda")]
fn map_cuda_bake_err(context: &str, requested: usize, err: crate::Error) -> ExecError {
    match err {
        crate::Error::Cancelled => ExecError::Cancelled,
        crate::Error::Unsupported(msg) => ExecError::Unsupported {
            context: context.to_owned(),
            detail: msg,
        },
        crate::Error::OutOfMemory(msg) => ExecError::OutOfMemory {
            location: format!("{context}: {msg}"),
            requested_bytes: requested as u64,
            available_bytes: 0,
        },
        crate::Error::ForeignMemoryPressure {
            requested_bytes,
            available_driver_bytes,
            ..
        } => ExecError::OutOfMemory {
            location: context.to_owned(),
            requested_bytes: requested_bytes as u64,
            available_bytes: available_driver_bytes as u64,
        },
        other => ExecError::Backend {
            context: context.to_owned(),
            detail: other.to_string(),
        },
    }
}

#[cfg(feature = "cuda")]
fn pack_single_delta_factors(
    d: &crate::v1::adapter::LoraDelta<'_>,
    scale: f32,
    out_features: usize,
    in_features: usize,
    ctx_name: &str,
) -> Result<(Vec<u8>, Vec<u8>, usize), ExecError> {
    let ctx_err = |detail: String| ExecError::Backend {
        context: ctx_name.to_owned(),
        detail,
    };
    if d.out_features != out_features || d.in_features != in_features {
        return Err(ctx_err(format!(
            "LoRA adapter {:?} shape [{}, {}] != [{out_features}, {in_features}]",
            d.adapter_name, d.out_features, d.in_features
        )));
    }
    if !d.strength.is_finite() || !d.lora_scale.is_finite() || !scale.is_finite() {
        return Err(ctx_err(format!(
            "LoRA adapter {:?} has non-finite scale",
            d.adapter_name
        )));
    }
    let r = d.rank;
    if r == 0 {
        return Ok((Vec::new(), Vec::new(), 0));
    }
    let mut up_bytes = vec![0u8; out_features * r * 4];
    for (i, &v) in d.up.iter().enumerate() {
        up_bytes[i * 4..(i + 1) * 4].copy_from_slice(&(v * scale).to_le_bytes());
    }
    let mut down_bytes = vec![0u8; r * in_features * 4];
    for (i, &v) in d.down.iter().enumerate() {
        down_bytes[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
    Ok((up_bytes, down_bytes, r))
}

/// Exact low-rank Hadamard-256 Gram DoRA row-gain & rescaled-`up` calculation (`GEMINI-NEXT-9` §3.5).
///
/// Since `H256` is orthonormal (`H256 H256^T = I`), for rotated packed `W_rot = Q * old_scale`:
///   `v_o = W_rot[o] + lora_scale * B_o @ (A H256)`
///   `||v_o||_2^2 = ||W_rot[o]||_2^2 + 2 s <W_rot[o], B_o A_rot> + s^2 B_o (A_rot A_rot^T) B_o^T`
///   `g_o = mag[o] / ||v_o||_2` (or `1.0` if `||v_o||_2 == 0`, preserving zero rows)
///   `row_gain[o] = 1 - strength + strength * g_o`
///   `up_eff[o, r] = strength * g_o * lora_scale * B[o, r]`
#[cfg(feature = "cuda")]
fn compute_int8_convrot_dora_row_gains(
    packed: &[u8],
    scale_off: usize,
    d: &crate::v1::adapter::LoraDelta<'_>,
    mag: &[f32],
    out_features: usize,
    in_features: usize,
    ctx_name: &str,
) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>, usize), ExecError> {
    let ctx_err = |detail: String| ExecError::Backend {
        context: ctx_name.to_owned(),
        detail,
    };
    if d.out_features != out_features || d.in_features != in_features {
        return Err(ctx_err(format!(
            "DoRA adapter {:?} shape [{}, {}] != [{out_features}, {in_features}]",
            d.adapter_name, d.out_features, d.in_features
        )));
    }
    if mag.len() != out_features {
        return Err(ctx_err(format!(
            "DoRA magnitude len {} != out_features {out_features}",
            mag.len()
        )));
    }
    if !d.strength.is_finite() || !d.lora_scale.is_finite() {
        return Err(ctx_err(format!(
            "DoRA adapter {:?} has non-finite scale",
            d.adapter_name
        )));
    }
    let rank = d.rank;
    // Rotate only the `rank` rows of `down` (`A`) into the Hadamard-256 basis.
    let mut a_rot = d.down.to_vec();
    for r in 0..rank {
        fwht256_regular_in_place(&mut a_rot[r * in_features..(r + 1) * in_features]);
    }
    // Exact f64 Gram matrix G[r1, r2] = <A_rot[r1], A_rot[r2]>.
    let mut gram = vec![0.0_f64; rank * rank];
    for r1 in 0..rank {
        let a1 = &a_rot[r1 * in_features..(r1 + 1) * in_features];
        for r2 in r1..rank {
            let a2 = &a_rot[r2 * in_features..(r2 + 1) * in_features];
            let dot: f64 = a1
                .iter()
                .zip(a2.iter())
                .map(|(&x, &y)| f64::from(x) * f64::from(y))
                .sum();
            gram[r1 * rank + r2] = dot;
            gram[r2 * rank + r1] = dot;
        }
    }

    let lora_scale = f64::from(d.lora_scale);
    let alpha = f64::from(d.strength);
    let mut row_gain_bytes = vec![0u8; out_features * 4];
    let mut up_bytes = vec![0u8; out_features * rank * 4];
    let mut wa = vec![0.0_f64; rank];
    let mut bs = vec![0.0_f64; rank];

    for o in 0..out_features {
        let s_sl = &packed[scale_off + o * 4..scale_off + (o + 1) * 4];
        let old_scale = f64::from(f32::from_le_bytes([s_sl[0], s_sl[1], s_sl[2], s_sl[3]]));
        let q_row = &packed[o * in_features..(o + 1) * in_features];

        let q_sq: i64 = q_row
            .iter()
            .map(|&qb| {
                let v = i64::from(qb as i8);
                v * v
            })
            .sum();
        let w_norm_sq = old_scale * old_scale * (q_sq as f64);

        for r in 0..rank {
            let a_row = &a_rot[r * in_features..(r + 1) * in_features];
            let dot_qa: f64 = q_row
                .iter()
                .zip(a_row.iter())
                .map(|(&qb, &av)| f64::from(qb as i8) * f64::from(av))
                .sum();
            wa[r] = old_scale * dot_qa;
            bs[r] = lora_scale * f64::from(d.up[o * rank + r]);
        }

        let mut cross = 0.0_f64;
        let mut quad = 0.0_f64;
        for r1 in 0..rank {
            cross += bs[r1] * wa[r1];
            let mut g_b = 0.0_f64;
            for r2 in 0..rank {
                g_b += gram[r1 * rank + r2] * bs[r2];
            }
            quad += bs[r1] * g_b;
        }
        let v_norm = (w_norm_sq + 2.0 * cross + quad).max(0.0).sqrt();
        let g_o = if v_norm > 0.0 {
            f64::from(mag[o]) / v_norm
        } else {
            1.0
        };
        let gain = (1.0 - alpha + alpha * g_o) as f32;
        row_gain_bytes[o * 4..(o + 1) * 4].copy_from_slice(&gain.to_le_bytes());

        let up_coeff = alpha * g_o * lora_scale;
        for r in 0..rank {
            let u = (up_coeff * f64::from(d.up[o * rank + r])) as f32;
            let off = (o * rank + r) * 4;
            up_bytes[off..off + 4].copy_from_slice(&u.to_le_bytes());
        }
    }

    let mut down_bytes = vec![0u8; rank * in_features * 4];
    for (i, &v) in d.down.iter().enumerate() {
        down_bytes[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
    Ok((row_gain_bytes, up_bytes, down_bytes, rank))
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn bake_dense_lora_cuda(
    engine: &Engine,
    loras: &LoraSet,
    module_key: &str,
    base_bytes: &[u8],
    dtype: DType,
    out_features: usize,
    in_features: usize,
    scratch: Option<&PreallocatedCudaBakeScratch>,
) -> Result<Vec<u8>, ExecError> {
    use crate::cuda_ffi::DeviceBuf;

    let deltas = loras.deltas_for(module_key);
    if deltas.is_empty() {
        return Ok(base_bytes.to_vec());
    }
    let has_dora = deltas.iter().any(|d| d.dora_magnitude.is_some());
    let ctx_name = format!("gpu_lora_bake({module_key})");
    let ctx_err = |detail: String| ExecError::Backend {
        context: ctx_name.clone(),
        detail,
    };
    let dtype_code = match dtype {
        DType::F32 => 0,
        DType::Bf16 => 1,
        DType::Fp16 => 2,
        other => {
            return Err(ExecError::Unsupported {
                context: ctx_name,
                detail: format!("unsupported dense LoRA dtype {other}"),
            });
        }
    };
    let elem_count = out_features
        .checked_mul(in_features)
        .ok_or_else(|| ctx_err("weight size overflow".into()))?;
    let expected_bytes = elem_count
        .checked_mul(dtype.byte_size())
        .ok_or_else(|| ctx_err("byte size overflow".into()))?;
    if base_bytes.len() != expected_bytes {
        return Err(ExecError::ByteLengthMismatch {
            context: ctx_name,
            expected: expected_bytes,
            actual: base_bytes.len(),
        });
    }
    if elem_count == 0 {
        return Ok(base_bytes.to_vec());
    }

    let (stacked_up, stacked_down, total_rank) = if !has_dora {
        pack_stacked_lora_factors(&deltas, out_features, in_features, &ctx_name)?
    } else {
        let max_r = deltas.iter().map(|d| d.rank).max().unwrap_or(0);
        (Vec::new(), Vec::new(), max_r)
    };
    if !has_dora && total_rank == 0 {
        return Ok(base_bytes.to_vec());
    }

    let cuda = engine.cuda_inner().map_err(|e| ctx_err(e.to_string()))?;
    let (driver, device, stream) = (cuda.driver_arc(), cuda.device(), cuda.compute_stream());
    let alloc = |bytes: usize| -> Result<DeviceBuf, ExecError> {
        let len = bytes.max(256);
        DeviceBuf::alloc_on_stream(Arc::clone(&driver), device, len, stream)
            .map_err(|e| map_cuda_bake_err(&ctx_name, len, e))
    };
    let f32_bytes = elem_count
        .checked_mul(4)
        .ok_or_else(|| ctx_err("f32 scratch overflow".into()))?;
    let up_need = if !has_dora {
        stacked_up.len()
    } else {
        out_features.saturating_mul(total_rank).saturating_mul(4)
    };
    let down_need = if !has_dora {
        stacked_down.len()
    } else {
        total_rank.saturating_mul(in_features).saturating_mul(4)
    };
    let row_gain_need = if has_dora { out_features * 4 } else { 0 };

    let owned_up;
    let owned_down;
    let owned_delta;
    let owned_wf32;
    let owned_raw;
    let owned_row_gain;
    let (up_buf, down_buf, delta_buf, w_f32_buf, raw_buf, row_gain_buf) = if let Some(sc) = scratch
    {
        fn check_sc<'a>(
            opt: Option<&'a DeviceBuf>,
            need: usize,
            name: &str,
            ctx_name: &str,
        ) -> Result<&'a DeviceBuf, ExecError> {
            opt.filter(|b| b.bytes() >= need).ok_or_else(|| ExecError::Backend {
                context: ctx_name.to_owned(),
                detail: format!(
                    "pre-allocated CUDA bake scratch '{name}' missing or < {need} B"
                ),
            })
        }
        (
            check_sc(sc.up_buf.as_ref(), up_need, "up", &ctx_name)?,
            check_sc(sc.down_buf.as_ref(), down_need, "down", &ctx_name)?,
            check_sc(sc.delta_buf.as_ref(), f32_bytes, "delta", &ctx_name)?,
            check_sc(sc.w_f32_buf.as_ref(), f32_bytes, "w_f32", &ctx_name)?,
            if dtype != DType::F32 {
                Some(check_sc(
                    sc.raw_buf.as_ref(),
                    expected_bytes,
                    "raw",
                    &ctx_name,
                )?)
            } else {
                None
            },
            if row_gain_need > 0 {
                Some(check_sc(
                    sc.row_gain_buf.as_ref(),
                    row_gain_need,
                    "row_gain",
                    &ctx_name,
                )?)
            } else {
                None
            },
        )
    } else {
        owned_up = alloc(up_need)?;
        owned_down = alloc(down_need)?;
        owned_delta = alloc(f32_bytes)?;
        owned_wf32 = alloc(f32_bytes)?;
        owned_raw = if dtype != DType::F32 {
            Some(alloc(expected_bytes)?)
        } else {
            None
        };
        owned_row_gain = if row_gain_need > 0 {
            Some(alloc(row_gain_need)?)
        } else {
            None
        };
        (
            &owned_up,
            &owned_down,
            &owned_delta,
            &owned_wf32,
            owned_raw.as_ref(),
            owned_row_gain.as_ref(),
        )
    };

    let map_err = |e: crate::Error| map_cuda_bake_err(&ctx_name, 0, e);
    if let Some(raw) = raw_buf {
        raw.upload_sync(base_bytes, stream).map_err(map_err)?;
        cuda.ops()
            .cast_dtype(
                raw.ptr(),
                w_f32_buf.ptr(),
                elem_count as i64,
                dtype_code,
                0,
                stream,
            )
            .map_err(map_err)?;
    } else {
        w_f32_buf.upload_sync(base_bytes, stream).map_err(map_err)?;
    }

    if !has_dora {
        up_buf.upload_sync(&stacked_up, stream).map_err(map_err)?;
        down_buf
            .upload_sync(&stacked_down, stream)
            .map_err(map_err)?;
        cuda.cublas()
            .matmul_nn_f32(
                up_buf.ptr(),
                down_buf.ptr(),
                delta_buf.ptr(),
                out_features,
                in_features,
                total_rank,
                cuda.cublas_workspace(),
                stream,
            )
            .map_err(map_err)?;
        cuda.ops()
            .add_f32_inplace(w_f32_buf.ptr(), delta_buf.ptr(), elem_count as i64, stream)
            .map_err(map_err)?;
    } else {
        let cv = cuda.conv_vae_ops().ok_or_else(|| ExecError::Unsupported {
            context: ctx_name.clone(),
            detail: "CUDA GPU DoRA requires conv_vae sidecar ops (l2_normalize_f32 + spatial_gate_f32)".to_owned(),
        })?;
        let rg_buf = row_gain_buf.expect("row_gain_buf allocated when has_dora");
        for d in &deltas {
            if let Some(mag) = d.dora_magnitude {
                if mag.len() != out_features {
                    return Err(ctx_err(format!(
                        "DoRA magnitude len {} != out_features {out_features}",
                        mag.len()
                    )));
                }
                let (up_b, down_b, r) = pack_single_delta_factors(
                    d,
                    d.lora_scale,
                    out_features,
                    in_features,
                    &ctx_name,
                )?;
                if r > 0 {
                    up_buf.upload_sync(&up_b, stream).map_err(map_err)?;
                    down_buf.upload_sync(&down_b, stream).map_err(map_err)?;
                    cuda.cublas()
                        .matmul_nn_f32(
                            up_buf.ptr(),
                            down_buf.ptr(),
                            delta_buf.ptr(),
                            out_features,
                            in_features,
                            r,
                            cuda.cublas_workspace(),
                            stream,
                        )
                        .map_err(map_err)?;
                    // delta_buf = v = W + lora_scale * (B @ A)
                    cuda.ops()
                        .add_f32_inplace(delta_buf.ptr(), w_f32_buf.ptr(), elem_count as i64, stream)
                        .map_err(map_err)?;
                } else {
                    // Zero-rank DoRA: v = W -> copy W into delta_buf via 0 + W.
                    let zeros_rg = vec![0u8; out_features * 4];
                    rg_buf.upload_sync(&zeros_rg, stream).map_err(map_err)?;
                    cv.mul_spatial_gate_nchw(
                        crate::tensor::DType::F32,
                        delta_buf.ptr(),
                        rg_buf.ptr(),
                        delta_buf.ptr(),
                        out_features,
                        in_features,
                        1,
                        stream,
                    )
                    .map_err(map_err)?;
                    cuda.ops()
                        .add_f32_inplace(delta_buf.ptr(), w_f32_buf.ptr(), elem_count as i64, stream)
                        .map_err(map_err)?;
                }
                // delta_buf = v / ||v||_2 (0 for zero rows with eps = 1e-30)
                cv.l2_normalize_rows_f32(
                    delta_buf.ptr(),
                    delta_buf.ptr(),
                    out_features,
                    in_features,
                    1e-30_f32,
                    stream,
                )
                .map_err(map_err)?;
                // Scale W by (1 - strength) and delta_buf by (strength * mag[o]), then add!
                let mut keep_bytes = vec![0u8; out_features * 4];
                let keep_f = (1.0 - f64::from(d.strength)) as f32;
                for o in 0..out_features {
                    keep_bytes[o * 4..(o + 1) * 4].copy_from_slice(&keep_f.to_le_bytes());
                }
                rg_buf.upload_sync(&keep_bytes, stream).map_err(map_err)?;
                cv.mul_spatial_gate_nchw(
                    crate::tensor::DType::F32,
                    w_f32_buf.ptr(),
                    rg_buf.ptr(),
                    w_f32_buf.ptr(),
                    out_features,
                    in_features,
                    1,
                    stream,
                )
                .map_err(map_err)?;
                let mut mag_bytes = vec![0u8; out_features * 4];
                for o in 0..out_features {
                    let sm = (f64::from(d.strength) * f64::from(mag[o])) as f32;
                    mag_bytes[o * 4..(o + 1) * 4].copy_from_slice(&sm.to_le_bytes());
                }
                rg_buf.upload_sync(&mag_bytes, stream).map_err(map_err)?;
                cv.mul_spatial_gate_nchw(
                    crate::tensor::DType::F32,
                    delta_buf.ptr(),
                    rg_buf.ptr(),
                    delta_buf.ptr(),
                    out_features,
                    in_features,
                    1,
                    stream,
                )
                .map_err(map_err)?;
                cuda.ops()
                    .add_f32_inplace(w_f32_buf.ptr(), delta_buf.ptr(), elem_count as i64, stream)
                    .map_err(map_err)?;
            } else {
                let (up_b, down_b, r) = pack_single_delta_factors(
                    d,
                    d.effective_scale,
                    out_features,
                    in_features,
                    &ctx_name,
                )?;
                if r == 0 {
                    continue;
                }
                up_buf.upload_sync(&up_b, stream).map_err(map_err)?;
                down_buf.upload_sync(&down_b, stream).map_err(map_err)?;
                cuda.cublas()
                    .matmul_nn_f32(
                        up_buf.ptr(),
                        down_buf.ptr(),
                        delta_buf.ptr(),
                        out_features,
                        in_features,
                        r,
                        cuda.cublas_workspace(),
                        stream,
                    )
                    .map_err(map_err)?;
                cuda.ops()
                    .add_f32_inplace(w_f32_buf.ptr(), delta_buf.ptr(), elem_count as i64, stream)
                    .map_err(map_err)?;
            }
        }
    }

    let mut out = vec![0u8; expected_bytes];
    if let Some(raw) = raw_buf {
        cuda.ops()
            .cast_dtype(
                w_f32_buf.ptr(),
                raw.ptr(),
                elem_count as i64,
                0,
                dtype_code,
                stream,
            )
            .map_err(map_err)?;
        raw.download_sync(&mut out, stream).map_err(map_err)?;
    } else {
        w_f32_buf.download_sync(&mut out, stream).map_err(map_err)?;
    }
    Ok(out)
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn bake_int8_convrot_lora_cuda(
    engine: &Engine,
    loras: &LoraSet,
    module_key: &str,
    base_packed_bytes: &[u8],
    out_features: usize,
    in_features: usize,
    scratch: Option<&mut PreallocatedCudaBakeScratch>,
) -> Result<Vec<u8>, ExecError> {
    let mut out = base_packed_bytes.to_vec();
    bake_int8_convrot_lora_cuda_in_place(
        engine,
        loras,
        module_key,
        &mut out,
        out_features,
        in_features,
        scratch,
    )?;
    Ok(out)
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn bake_int8_convrot_lora_cuda_in_place(
    engine: &Engine,
    loras: &LoraSet,
    module_key: &str,
    packed_io: &mut [u8],
    out_features: usize,
    in_features: usize,
    mut scratch: Option<&mut PreallocatedCudaBakeScratch>,
) -> Result<(), ExecError> {
    let base_packed_bytes: &[u8] = &*packed_io;
    use crate::cuda_ffi::{DeviceBuf, LoraBakeDeltaArgs};
    use crate::v1::adapter::{QuantBakeGrid, QuantBakeRounding};

    let ctx_name = format!("gpu_int8_convrot_lora_bake({module_key})");
    let ctx_err = |detail: String| ExecError::Backend {
        context: ctx_name.clone(),
        detail,
    };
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
        .ok_or_else(|| {
            ctx_err(format!(
                "invalid int8.convrot shape [{out_features}, {in_features}]"
            ))
        })?;
    let packed_bytes = usize::try_from(layout.bytes)
        .map_err(|_| ctx_err("packed int8.convrot byte size overflows usize".into()))?;
    if base_packed_bytes.len() != packed_bytes {
        return Err(ExecError::ByteLengthMismatch {
            context: ctx_name,
            expected: packed_bytes,
            actual: base_packed_bytes.len(),
        });
    }
    let deltas = loras.deltas_for(module_key);
    if deltas.is_empty() || out_features == 0 {
        return Ok(());
    }
    let has_dora = deltas.iter().any(|d| d.dora_magnitude.is_some());
    let rows_i32 =
        i32::try_from(out_features).map_err(|_| ctx_err("out_features exceeds i32::MAX".into()))?;
    let cols_i32 =
        i32::try_from(in_features).map_err(|_| ctx_err("in_features exceeds i32::MAX".into()))?;

    let cuda = engine.cuda_inner().map_err(|e| ctx_err(e.to_string()))?;
    if !cuda.ops().has_lora_bake_int8_convrot() {
        return Err(ExecError::Unsupported {
            context: ctx_name,
            detail: "loaded kernel sidecar does not export lora_bake_int8_hadamard (refusing silent CPU fallback)".to_owned(),
        });
    }
    let (driver, device, stream) = (cuda.driver_arc(), cuda.device(), cuda.compute_stream());
    let alloc = |bytes: usize| -> Result<DeviceBuf, ExecError> {
        let len = bytes.max(256);
        DeviceBuf::alloc_on_stream(Arc::clone(&driver), device, len, stream)
            .map_err(|e| map_cuda_bake_err(&ctx_name, len, e))
    };

    let (stacked_up, stacked_down, max_rank) = if !has_dora {
        pack_stacked_lora_factors(&deltas, out_features, in_features, &ctx_name)?
    } else {
        let mr = deltas.iter().map(|d| d.rank).max().unwrap_or(0);
        (Vec::new(), Vec::new(), mr)
    };
    if !has_dora && max_rank == 0 {
        return Ok(());
    }
    let up_need = if !has_dora {
        stacked_up.len()
    } else {
        out_features.saturating_mul(max_rank).saturating_mul(4)
    };
    let down_need = if !has_dora {
        stacked_down.len()
    } else {
        max_rank.saturating_mul(in_features).saturating_mul(4)
    };
    let row_gain_need = if has_dora { out_features * 4 } else { 0 };

    let owned_up;
    let owned_down;
    let owned_src;
    let owned_dst;
    let owned_row_gain;
    let (up_buf, down_buf, src_buf, dst_buf, row_gain_buf, pinned_up, pinned_down, pinned_src, pinned_dst) =
        if let Some(sc) = scratch.as_deref_mut() {
            fn check_sc<'a>(
                opt: Option<&'a DeviceBuf>,
                need: usize,
                name: &str,
                ctx_name: &str,
            ) -> Result<&'a DeviceBuf, ExecError> {
                opt.filter(|b| b.bytes() >= need).ok_or_else(|| ExecError::Backend {
                    context: ctx_name.to_owned(),
                    detail: format!(
                        "pre-allocated CUDA bake scratch '{name}' missing or < {need} B"
                    ),
                })
            }
            (
                check_sc(sc.up_buf.as_ref(), up_need, "up", &ctx_name)?,
                check_sc(sc.down_buf.as_ref(), down_need, "down", &ctx_name)?,
                check_sc(sc.raw_buf.as_ref(), packed_bytes, "src_packed", &ctx_name)?,
                check_sc(
                    sc.dst_packed_buf.as_ref(),
                    packed_bytes,
                    "dst_packed",
                    &ctx_name,
                )?,
                if row_gain_need > 0 {
                    Some(check_sc(
                        sc.row_gain_buf.as_ref(),
                        row_gain_need,
                        "row_gain",
                        &ctx_name,
                    )?)
                } else {
                    None
                },
                sc.pinned_up.as_mut().filter(|b| b.len() >= up_need),
                sc.pinned_down.as_mut().filter(|b| b.len() >= down_need),
                sc.pinned_src.as_mut().filter(|b| b.len() >= packed_bytes),
                sc.pinned_dst.as_mut().filter(|b| b.len() >= packed_bytes),
            )
        } else {
            owned_up = alloc(up_need)?;
            owned_down = alloc(down_need)?;
            owned_src = alloc(packed_bytes)?;
            owned_dst = alloc(packed_bytes)?;
            owned_row_gain = if row_gain_need > 0 {
                Some(alloc(row_gain_need)?)
            } else {
                None
            };
            (
                &owned_up,
                &owned_down,
                &owned_src,
                &owned_dst,
                owned_row_gain.as_ref(),
                None,
                None,
                None,
                None,
            )
        };

    let map_err = |e: crate::Error| map_cuda_bake_err(&ctx_name, packed_bytes, e);
    let w_off = layout.offset("weight").unwrap_or(0);
    let s_off = layout
        .offset("scale")
        .ok_or_else(|| ctx_err("int8.convrot layout missing scale part".into()))?;
    let s_off_u = s_off as usize;

    if !has_dora {
        let rank_i32 = i32::try_from(max_rank)
            .map_err(|_| ctx_err("total_rank exceeds i32::MAX".into()))?;
        if let (Some(pu), Some(pd), Some(ps), Some(pdst)) =
            (pinned_up, pinned_down, pinned_src, pinned_dst)
        {
            fn copy_slice_fast(dst: &mut [u8], src: &[u8]) {
                if dst.len() >= 8 * 1024 * 1024 {
                    let threads = (dst.len() / (4 * 1024 * 1024)).clamp(2, 8);
                    let stride = dst.len().div_ceil(threads).next_multiple_of(4096);
                    std::thread::scope(|scope| {
                        let (mut d_rem, mut s_rem) = (dst, src);
                        while !d_rem.is_empty() {
                            let take = d_rem.len().min(stride);
                            let (dh, dt) = d_rem.split_at_mut(take);
                            let (sh, st) = s_rem.split_at(take);
                            scope.spawn(move || dh.copy_from_slice(sh));
                            d_rem = dt;
                            s_rem = st;
                        }
                    });
                } else {
                    dst.copy_from_slice(src);
                }
            }
            pu.as_mut_slice()[..stacked_up.len()].copy_from_slice(&stacked_up);
            pd.as_mut_slice()[..stacked_down.len()].copy_from_slice(&stacked_down);
            copy_slice_fast(&mut ps.as_mut_slice()[..packed_bytes], packed_io);
            up_buf
                .upload_at_from_pinned_async(0, pu, 0, stacked_up.len(), stream)
                .map_err(map_err)?;
            down_buf
                .upload_at_from_pinned_async(0, pd, 0, stacked_down.len(), stream)
                .map_err(map_err)?;
            src_buf
                .upload_at_from_pinned_async(0, ps, 0, packed_bytes, stream)
                .map_err(map_err)?;
            let args = LoraBakeDeltaArgs {
                up: Some(up_buf.ptr()),
                down: Some(down_buf.ptr()),
                rank: rank_i32,
                alpha: 1.0,
                rounding: QuantBakeRounding::Feedback,
                grid: QuantBakeGrid::Refit,
                ..Default::default()
            };
            cuda.ops()
                .lora_bake_int8_convrot(
                    src_buf.ptr() + w_off,
                    src_buf.ptr() + s_off,
                    dst_buf.ptr() + w_off,
                    dst_buf.ptr() + s_off,
                    rows_i32,
                    cols_i32,
                    &args,
                    stream,
                )
                .map_err(map_err)?;
            dst_buf
                .download_at_to_pinned_sync(0, pdst, packed_bytes, stream)
                .map_err(map_err)?;
            copy_slice_fast(packed_io, &pdst.as_slice()[..packed_bytes]);
        } else {
            up_buf.upload_sync(&stacked_up, stream).map_err(map_err)?;
            down_buf
                .upload_sync(&stacked_down, stream)
                .map_err(map_err)?;
            src_buf.upload_sync(packed_io, stream).map_err(map_err)?;
            let args = LoraBakeDeltaArgs {
                up: Some(up_buf.ptr()),
                down: Some(down_buf.ptr()),
                rank: rank_i32,
                alpha: 1.0,
                rounding: QuantBakeRounding::Feedback,
                grid: QuantBakeGrid::Refit,
                ..Default::default()
            };
            cuda.ops()
                .lora_bake_int8_convrot(
                    src_buf.ptr() + w_off,
                    src_buf.ptr() + s_off,
                    dst_buf.ptr() + w_off,
                    dst_buf.ptr() + s_off,
                    rows_i32,
                    cols_i32,
                    &args,
                    stream,
                )
                .map_err(map_err)?;
            dst_buf.download_sync(packed_io, stream).map_err(map_err)?;
        }
    } else {
        let rg_buf = row_gain_buf.expect("row_gain_buf allocated when has_dora");
        for d in &deltas {
            src_buf.upload_sync(packed_io, stream).map_err(map_err)?;
            let args = if let Some(mag) = d.dora_magnitude {
                let (rg_bytes, up_b, down_b, r) = compute_int8_convrot_dora_row_gains(
                    packed_io,
                    s_off_u,
                    d,
                    mag,
                    out_features,
                    in_features,
                    &ctx_name,
                )?;
                let rank_i32 =
                    i32::try_from(r).map_err(|_| ctx_err("rank exceeds i32::MAX".into()))?;
                rg_buf.upload_sync(&rg_bytes, stream).map_err(map_err)?;
                if r > 0 {
                    up_buf.upload_sync(&up_b, stream).map_err(map_err)?;
                    down_buf.upload_sync(&down_b, stream).map_err(map_err)?;
                }
                LoraBakeDeltaArgs {
                    up: (r > 0).then(|| up_buf.ptr()),
                    down: (r > 0).then(|| down_buf.ptr()),
                    rank: rank_i32,
                    alpha: 1.0,
                    row_gain: Some(rg_buf.ptr()),
                    rounding: QuantBakeRounding::Feedback,
                    grid: QuantBakeGrid::Refit,
                    ..Default::default()
                }
            } else {
                let (up_b, down_b, r) = pack_single_delta_factors(
                    d,
                    d.effective_scale,
                    out_features,
                    in_features,
                    &ctx_name,
                )?;
                if r == 0 {
                    continue;
                }
                let rank_i32 =
                    i32::try_from(r).map_err(|_| ctx_err("rank exceeds i32::MAX".into()))?;
                up_buf.upload_sync(&up_b, stream).map_err(map_err)?;
                down_buf.upload_sync(&down_b, stream).map_err(map_err)?;
                LoraBakeDeltaArgs {
                    up: Some(up_buf.ptr()),
                    down: Some(down_buf.ptr()),
                    rank: rank_i32,
                    alpha: 1.0,
                    rounding: QuantBakeRounding::Feedback,
                    grid: QuantBakeGrid::Refit,
                    ..Default::default()
                }
            };
            cuda.ops()
                .lora_bake_int8_convrot(
                    src_buf.ptr() + w_off,
                    src_buf.ptr() + s_off,
                    dst_buf.ptr() + w_off,
                    dst_buf.ptr() + s_off,
                    rows_i32,
                    cols_i32,
                    &args,
                    stream,
                )
                .map_err(map_err)?;
            dst_buf.download_sync(packed_io, stream).map_err(map_err)?;
        }
    }

    let w_len = out_features * in_features;
    let s_len = out_features * 4;
    if w_len < s_off_u {
        packed_io[w_len..s_off_u].fill(0);
    }
    if s_off_u + s_len < packed_bytes {
        packed_io[s_off_u + s_len..].fill(0);
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn bake_fp8_rowwise_lora_cuda(
    engine: &Engine,
    deltas: &[LoraDelta<'_>],
    module_key: &str,
    base_packed_bytes: &[u8],
    out_features: usize,
    in_features: usize,
    scratch: Option<&PreallocatedCudaBakeScratch>,
) -> Result<Vec<u8>, ExecError> {
    use crate::cuda_ffi::{DeviceBuf, LoraBakeDeltaArgs};
    use crate::v1::adapter::{QuantBakeGrid, QuantBakeRounding};

    let ctx_name = format!("gpu_fp8_rowwise_lora_bake({module_key})");
    let ctx_err = |detail: String| ExecError::Backend {
        context: ctx_name.clone(),
        detail,
    };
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
        .ok_or_else(|| {
            ctx_err(format!(
                "invalid fp8.rowwise shape [{out_features}, {in_features}]"
            ))
        })?;
    let packed_bytes = usize::try_from(layout.bytes)
        .map_err(|_| ctx_err("packed fp8.rowwise byte size overflows usize".into()))?;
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
    let (up_bytes, down_bytes, total_rank) =
        pack_stacked_lora_factors(deltas, out_features, in_features, &ctx_name)?;
    if total_rank == 0 {
        return Ok(base_packed_bytes.to_vec());
    }
    let rows_i32 =
        i32::try_from(out_features).map_err(|_| ctx_err("out_features exceeds i32::MAX".into()))?;
    let cols_i32 =
        i32::try_from(in_features).map_err(|_| ctx_err("in_features exceeds i32::MAX".into()))?;
    let rank_i32 =
        i32::try_from(total_rank).map_err(|_| ctx_err("total_rank exceeds i32::MAX".into()))?;

    let cuda = engine.cuda_inner().map_err(|e| ctx_err(e.to_string()))?;
    if !cuda.ops().has_lora_bake_fp8_rowwise() {
        return Err(ExecError::Unsupported {
            context: ctx_name,
            detail: "loaded kernel sidecar does not export lora_bake_fp8_rowwise (refusing silent CPU fallback)".to_owned(),
        });
    }
    let (driver, device, stream) = (cuda.driver_arc(), cuda.device(), cuda.compute_stream());
    let alloc = |bytes: usize| -> Result<DeviceBuf, ExecError> {
        let len = bytes.max(256);
        DeviceBuf::alloc_on_stream(Arc::clone(&driver), device, len, stream)
            .map_err(|e| map_cuda_bake_err(&ctx_name, len, e))
    };

    let owned_up;
    let owned_down;
    let owned_src;
    let owned_dst;
    let (up_buf, down_buf, src_buf, dst_buf) = if let Some(sc) = scratch {
        fn check_sc<'a>(
            opt: Option<&'a DeviceBuf>,
            need: usize,
            name: &str,
            ctx_name: &str,
        ) -> Result<&'a DeviceBuf, ExecError> {
            opt.filter(|b| b.bytes() >= need).ok_or_else(|| ExecError::Backend {
                context: ctx_name.to_owned(),
                detail: format!(
                    "pre-allocated CUDA bake scratch '{name}' missing or < {need} B"
                ),
            })
        }
        (
            check_sc(sc.up_buf.as_ref(), up_bytes.len(), "up", &ctx_name)?,
            check_sc(sc.down_buf.as_ref(), down_bytes.len(), "down", &ctx_name)?,
            check_sc(sc.raw_buf.as_ref(), packed_bytes, "src_packed", &ctx_name)?,
            check_sc(
                sc.dst_packed_buf.as_ref(),
                packed_bytes,
                "dst_packed",
                &ctx_name,
            )?,
        )
    } else {
        owned_up = alloc(up_bytes.len())?;
        owned_down = alloc(down_bytes.len())?;
        owned_src = alloc(packed_bytes)?;
        owned_dst = alloc(packed_bytes)?;
        (&owned_up, &owned_down, &owned_src, &owned_dst)
    };

    let map_err = |e: crate::Error| map_cuda_bake_err(&ctx_name, packed_bytes, e);
    up_buf.upload_sync(&up_bytes, stream).map_err(map_err)?;
    down_buf.upload_sync(&down_bytes, stream).map_err(map_err)?;
    src_buf
        .upload_sync(base_packed_bytes, stream)
        .map_err(map_err)?;

    let w_off = layout.offset("weight").unwrap_or(0);
    let s_off = layout
        .offset("scale")
        .ok_or_else(|| ctx_err("fp8.rowwise layout missing scale part".into()))?;
    let args = LoraBakeDeltaArgs {
        up: Some(up_buf.ptr()),
        down: Some(down_buf.ptr()),
        rank: rank_i32,
        alpha: 1.0,
        rounding: QuantBakeRounding::Feedback,
        grid: QuantBakeGrid::Refit,
        ..Default::default()
    };
    cuda.ops()
        .lora_bake_fp8_rowwise(
            src_buf.ptr() + w_off,
            src_buf.ptr() + s_off,
            dst_buf.ptr() + w_off,
            dst_buf.ptr() + s_off,
            rows_i32,
            cols_i32,
            &args,
            stream,
        )
        .map_err(map_err)?;

    let mut out = vec![0u8; packed_bytes];
    dst_buf.download_sync(&mut out, stream).map_err(map_err)?;
    let w_len = out_features * in_features;
    let s_off_u = s_off as usize;
    let s_len = out_features * 4;
    if w_len < s_off_u {
        out[w_len..s_off_u].fill(0);
    }
    if s_off_u + s_len < packed_bytes {
        out[s_off_u + s_len..].fill(0);
    }
    Ok(out)
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn bake_nvfp4_lora_cuda(
    engine: &Engine,
    deltas: &[LoraDelta<'_>],
    module_key: &str,
    base_packed_bytes: &[u8],
    out_features: usize,
    in_features: usize,
    scratch: Option<&PreallocatedCudaBakeScratch>,
) -> Result<Vec<u8>, ExecError> {
    use crate::cuda_ffi::{DeviceBuf, LoraBakeDeltaArgs};
    use crate::v1::adapter::{QuantBakeGrid, QuantBakeRounding};

    let ctx_name = format!("gpu_nvfp4_lora_bake({module_key})");
    let ctx_err = |detail: String| ExecError::Backend {
        context: ctx_name.clone(),
        detail,
    };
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
        .ok_or_else(|| {
            ctx_err(format!(
                "invalid nvfp4 shape [{out_features}, {in_features}]"
            ))
        })?;
    let packed_bytes = usize::try_from(layout.bytes)
        .map_err(|_| ctx_err("packed nvfp4 byte size overflows usize".into()))?;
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
    let (up_bytes, down_bytes, total_rank) =
        pack_stacked_lora_factors(deltas, out_features, in_features, &ctx_name)?;
    if total_rank == 0 {
        return Ok(base_packed_bytes.to_vec());
    }
    let rows_i32 =
        i32::try_from(out_features).map_err(|_| ctx_err("out_features exceeds i32::MAX".into()))?;
    let cols_i32 =
        i32::try_from(in_features).map_err(|_| ctx_err("in_features exceeds i32::MAX".into()))?;
    let rank_i32 =
        i32::try_from(total_rank).map_err(|_| ctx_err("total_rank exceeds i32::MAX".into()))?;

    let cuda = engine.cuda_inner().map_err(|e| ctx_err(e.to_string()))?;
    if !cuda.ops().has_lora_bake_nvfp4() {
        return Err(ExecError::Unsupported {
            context: ctx_name,
            detail: "loaded kernel sidecar does not export lora_bake_nvfp4 (refusing silent CPU fallback)".to_owned(),
        });
    }
    let (driver, device, stream) = (cuda.driver_arc(), cuda.device(), cuda.compute_stream());
    let alloc = |bytes: usize| -> Result<DeviceBuf, ExecError> {
        let len = bytes.max(256);
        DeviceBuf::alloc_on_stream(Arc::clone(&driver), device, len, stream)
            .map_err(|e| map_cuda_bake_err(&ctx_name, len, e))
    };

    let owned_up;
    let owned_down;
    let owned_src;
    let owned_dst;
    let owned_amax;
    let (up_buf, down_buf, src_buf, dst_buf, amax_buf) = if let Some(sc) = scratch {
        fn check_sc<'a>(
            opt: Option<&'a DeviceBuf>,
            need: usize,
            name: &str,
            ctx_name: &str,
        ) -> Result<&'a DeviceBuf, ExecError> {
            opt.filter(|b| b.bytes() >= need).ok_or_else(|| ExecError::Backend {
                context: ctx_name.to_owned(),
                detail: format!(
                    "pre-allocated CUDA bake scratch '{name}' missing or < {need} B"
                ),
            })
        }
        (
            check_sc(sc.up_buf.as_ref(), up_bytes.len(), "up", &ctx_name)?,
            check_sc(sc.down_buf.as_ref(), down_bytes.len(), "down", &ctx_name)?,
            check_sc(sc.raw_buf.as_ref(), packed_bytes, "src_packed", &ctx_name)?,
            check_sc(
                sc.dst_packed_buf.as_ref(),
                packed_bytes,
                "dst_packed",
                &ctx_name,
            )?,
            check_sc(sc.amax_scratch_buf.as_ref(), 4, "amax_scratch", &ctx_name)?,
        )
    } else {
        owned_up = alloc(up_bytes.len())?;
        owned_down = alloc(down_bytes.len())?;
        owned_src = alloc(packed_bytes)?;
        owned_dst = alloc(packed_bytes)?;
        owned_amax = alloc(256)?;
        (&owned_up, &owned_down, &owned_src, &owned_dst, &owned_amax)
    };

    let map_err = |e: crate::Error| map_cuda_bake_err(&ctx_name, packed_bytes, e);
    up_buf.upload_sync(&up_bytes, stream).map_err(map_err)?;
    down_buf.upload_sync(&down_bytes, stream).map_err(map_err)?;
    src_buf
        .upload_sync(base_packed_bytes, stream)
        .map_err(map_err)?;

    let w_off = layout.offset("weight").unwrap_or(0);
    let s_off = layout
        .offset("scale")
        .ok_or_else(|| ctx_err("nvfp4 layout missing scale part".into()))?;
    let s2_off = layout
        .offset("scale_2")
        .ok_or_else(|| ctx_err("nvfp4 layout missing scale_2 part".into()))?;
    let args = LoraBakeDeltaArgs {
        up: Some(up_buf.ptr()),
        down: Some(down_buf.ptr()),
        rank: rank_i32,
        alpha: 1.0,
        rounding: QuantBakeRounding::Feedback,
        grid: QuantBakeGrid::Refit,
        ..Default::default()
    };
    cuda.ops()
        .lora_bake_nvfp4(
            src_buf.ptr() + w_off,
            src_buf.ptr() + s_off,
            src_buf.ptr() + s2_off,
            dst_buf.ptr() + w_off,
            dst_buf.ptr() + s_off,
            dst_buf.ptr() + s2_off,
            Some(amax_buf.ptr()),
            rows_i32,
            cols_i32,
            &args,
            stream,
        )
        .map_err(map_err)?;

    let mut out = vec![0u8; packed_bytes];
    dst_buf.download_sync(&mut out, stream).map_err(map_err)?;
    let w_len = out_features * (in_features / 2);
    let s_off_u = s_off as usize;
    let s_len = out_features * (in_features / NVFP4_BLOCK);
    let s2_off_u = s2_off as usize;
    if w_len < s_off_u {
        out[w_len..s_off_u].fill(0);
    }
    if s_off_u + s_len < s2_off_u {
        out[s_off_u + s_len..s2_off_u].fill(0);
    }
    if s2_off_u + 4 < packed_bytes {
        out[s2_off_u + 4..].fill(0);
    }
    Ok(out)
}

#[cfg(feature = "cuda")]
fn pack_stacked_lora_factors(
    deltas: &[crate::v1::adapter::LoraDelta<'_>],
    out_features: usize,
    in_features: usize,
    ctx_name: &str,
) -> Result<(Vec<u8>, Vec<u8>, usize), ExecError> {
    let ctx_err = |detail: String| ExecError::Backend {
        context: ctx_name.to_owned(),
        detail,
    };
    let mut total_rank = 0usize;
    for d in deltas {
        if d.out_features != out_features || d.in_features != in_features {
            return Err(ctx_err(format!(
                "LoRA adapter {:?} shape [{}, {}] != [{out_features}, {in_features}]",
                d.adapter_name, d.out_features, d.in_features
            )));
        }
        if !d.strength.is_finite() || !d.lora_scale.is_finite() || !d.effective_scale.is_finite() {
            return Err(ctx_err(format!(
                "LoRA adapter {:?} has non-finite scale",
                d.adapter_name
            )));
        }
        total_rank = total_rank
            .checked_add(d.rank)
            .ok_or_else(|| ctx_err("stacked rank overflow".into()))?;
    }
    if total_rank == 0 {
        return Ok((Vec::new(), Vec::new(), 0));
    }
    let mut up_bytes = vec![0u8; out_features * total_rank * 4];
    let mut down_bytes = vec![0u8; total_rank * in_features * 4];
    let mut r_cursor = 0usize;
    for d in deltas {
        let (r, s) = (d.rank, d.effective_scale);
        for o in 0..out_features {
            for (ri, &v) in d.up[o * r..(o + 1) * r].iter().enumerate() {
                let off = (o * total_rank + r_cursor + ri) * 4;
                up_bytes[off..off + 4].copy_from_slice(&(v * s).to_le_bytes());
            }
        }
        for ri in 0..r {
            for (ci, &v) in d.down[ri * in_features..(ri + 1) * in_features]
                .iter()
                .enumerate()
            {
                let off = ((r_cursor + ri) * in_features + ci) * 4;
                down_bytes[off..off + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        r_cursor += r;
    }
    Ok((up_bytes, down_bytes, total_rank))
}

/// Block size of canonical `int8.convrot` orthonormal regular Hadamard rotation (`H4^⊗4 / 16`).
pub const INT8_CONVROT_BLOCK: usize = 256;
/// Block size of canonical `nvfp4` group-16 E2M1 block scaling.
pub const NVFP4_BLOCK: usize = 16;
const INT8_CONVROT_SCALE_FLOOR: f32 = 1e-12;
const INT8_CONVROT_FEEDBACK_RUN: usize = 32;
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
            packed[s_off + r * num_blocks + blk] = sc_code;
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
            let sc_code = packed[s_off + r * num_blocks + blk] & 0x7F;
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

fn bake_int8_convrot_cpu(
    loras: &LoraSet,
    module_key: &str,
    base_packed_bytes: &[u8],
    out_features: usize,
    in_features: usize,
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
        // Apply deltas sequentially in the orthonormal rotated basis so DoRA matches
        // `v1::adapter::apply_deltas_f64` verbatim for all `strength` values and stacks.
        for d in &deltas {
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
                let down_row = &d.down[ri * in_features..(ri + 1) * in_features];
                for (acc, &dv) in delta_row.iter_mut().zip(down_row) {
                    *acc = factor.mul_add(dv, *acc);
                }
            }
            fwht256_regular_in_place(&mut delta_row);
            if let Some(mag) = d.dora_magnitude {
                let mut v_norm_sq = 0.0_f64;
                for c in 0..in_features {
                    let v = f64::from(merged_rot[c]) + f64::from(delta_row[c]);
                    v_norm_sq += v * v;
                }
                let v_norm = v_norm_sq.sqrt();
                let g = if v_norm > 0.0 {
                    f64::from(mag[r]) / v_norm
                } else {
                    1.0
                };
                let alpha = f64::from(d.strength);
                for c in 0..in_features {
                    let w = f64::from(merged_rot[c]);
                    let v = w + f64::from(delta_row[c]);
                    merged_rot[c] = (w + alpha * (g * v - w)) as f32;
                }
            } else {
                for c in 0..in_features {
                    merged_rot[c] += delta_row[c];
                }
            }
        }

        let row_amax = merged_rot.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
        let new_scale = (row_amax / 127.0).max(INT8_CONVROT_SCALE_FLOOR);
        out[scale_off + r * 4..scale_off + (r + 1) * 4].copy_from_slice(&new_scale.to_le_bytes());

        // 32-column deterministic error-feedback quantization (verbatim parity with `lora_bake.cu`).
        let dst_row = &mut out[r * in_features..(r + 1) * in_features];
        for run_start in (0..in_features).step_by(INT8_CONVROT_FEEDBACK_RUN) {
            let run_end = (run_start + INT8_CONVROT_FEEDBACK_RUN).min(in_features);
            let mut carry = 0.0_f32;
            for col in run_start..run_end {
                let want = (merged_rot[col] / new_scale) + carry;
                let qf = want.round_ties_even().clamp(-127.0, 127.0);
                dst_row[col] = (qf as i8) as u8;
                carry = want - qf;
            }
        }
    }

    Ok(out)
}

/// Native `int8.convrot` LoRA baking over canonical packed `[weight, scale]` bytes (`A9`):
/// - On a CUDA [`Engine`], invokes `lora_bake_int8_convrot` via `gpu_hook` (never silently
///   falling back to CPU on GPU OOM or missing sidecar kernel!).
/// - On CPU engines (`engine` is `None` or `!engine.is_cuda()`), runs the exact regular
///   Hadamard-256 (`H4^⊗4 / 16`) reference baker with 32-column error feedback.
pub fn bake_int8_convrot_weight_bytes(
    loras: &LoraSet,
    module_key: &str,
    base_packed_bytes: &[u8],
    out_features: usize,
    in_features: usize,
    engine: Option<&Engine>,
    gpu_hook: Option<&dyn DenseLoraGpuBakeHook>,
) -> Result<(Vec<u8>, bool), ExecError> {
    if let Some(eng) = engine
        && eng.is_cuda()
    {
        let hook = gpu_hook.ok_or_else(|| ExecError::Unsupported {
            context: format!("int8_convrot_lora_bake({module_key})"),
            detail: "CUDA engine requires a DenseLoraGpuBakeHook (refusing silent CPU merge)"
                .to_owned(),
        })?;
        let baked = hook
            .try_bake_int8_convrot_bytes(
                eng,
                loras,
                module_key,
                base_packed_bytes,
                out_features,
                in_features,
            )?
            .ok_or_else(|| ExecError::Unsupported {
                context: format!("int8_convrot_lora_bake({module_key})"),
                detail: "GPU LoRA baker declined int8.convrot lane (refusing silent CPU fallback)"
                    .to_owned(),
            })?;
        return Ok((baked, true));
    }
    let baked = bake_int8_convrot_cpu(
        loras,
        module_key,
        base_packed_bytes,
        out_features,
        in_features,
    )?;
    Ok((baked, false))
}

fn reject_refit_dora(deltas: &[LoraDelta<'_>], context: &str) -> Result<(), ExecError> {
    if deltas.iter().any(|d| d.dora_magnitude.is_some()) {
        return Err(ExecError::Unsupported {
            context: context.into(),
            detail: "FP8/NVFP4 scale refitting requires additive LoRA deltas. \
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
    engine: Option<&Engine>,
    #[cfg(feature = "cuda")] scratch: Option<&PreallocatedCudaBakeScratch>,
) -> Result<(Vec<u8>, bool), ExecError> {
    let Some(first) = deltas.first() else {
        return Ok((base.to_vec(), false));
    };
    let (n, k) = (first.out_features, first.in_features);
    let unsupported = || ExecError::Unsupported {
        context: format!("lora_bake({module_key})"),
        detail: format!("no stacked scale refit for {encoding} on this backend"),
    };
    if let Some(eng) = engine.filter(|e| e.is_cuda()) {
        #[cfg(feature = "cuda")]
        {
            let bake = match encoding {
                WeightEncoding::Fp8 => bake_fp8_rowwise_lora_cuda,
                WeightEncoding::NvFp4 => bake_nvfp4_lora_cuda,
                _ => return Err(unsupported()),
            };
            return bake(eng, deltas, module_key, base, n, k, scratch).map(|b| (b, true));
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = eng;
            return Err(unsupported());
        }
    }
    let bake = match encoding {
        WeightEncoding::Fp8 => bake_fp8_rowwise_cpu,
        WeightEncoding::NvFp4 => bake_nvfp4_cpu,
        _ => return Err(unsupported()),
    };
    bake(deltas, module_key, base, n, k).map(|b| (b, false))
}

fn bake_fp8_rowwise_cpu(
    deltas: &[LoraDelta<'_>],
    module_key: &str,
    base_packed_bytes: &[u8],
    out_features: usize,
    in_features: usize,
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
        for run_start in (0..in_features).step_by(INT8_CONVROT_FEEDBACK_RUN) {
            let run_end = (run_start + INT8_CONVROT_FEEDBACK_RUN).min(in_features);
            let mut carry = 0.0_f32;
            for col in run_start..run_end {
                let want = (merged[col] / new_scale) + carry;
                let code = encode_e4m3_nearest(want);
                dst_row[col] = code;
                carry = want - decode_e4m3_f32(code);
            }
        }
    }
    Ok(out)
}

/// Native `fp8.rowwise` LoRA baking over canonical packed `[weight, scale]` bytes (`cr-434` Item 7):
/// - On a CUDA [`Engine`], invokes `lora_bake_fp8_rowwise` via `gpu_hook` (never silently
///   falling back to CPU on GPU OOM or missing sidecar kernel!).
/// - On CPU engines (`engine` is `None` or `!engine.is_cuda()`), runs the exact E4M3FN reference
///   baker with 32-column error feedback matching `lora_bake.cu`.
pub fn bake_fp8_rowwise_weight_bytes(
    loras: &LoraSet,
    module_key: &str,
    base_packed_bytes: &[u8],
    out_features: usize,
    in_features: usize,
    engine: Option<&Engine>,
    gpu_hook: Option<&dyn DenseLoraGpuBakeHook>,
) -> Result<(Vec<u8>, bool), ExecError> {
    if let Some(eng) = engine
        && eng.is_cuda()
    {
        let hook = gpu_hook.ok_or_else(|| ExecError::Unsupported {
            context: format!("fp8_rowwise_lora_bake({module_key})"),
            detail: "CUDA engine requires a DenseLoraGpuBakeHook (refusing silent CPU merge)"
                .to_owned(),
        })?;
        let baked = hook
            .try_bake_fp8_rowwise_bytes(
                eng,
                loras,
                module_key,
                base_packed_bytes,
                out_features,
                in_features,
            )?
            .ok_or_else(|| ExecError::Unsupported {
                context: format!("fp8_rowwise_lora_bake({module_key})"),
                detail: "GPU LoRA baker declined fp8.rowwise lane (refusing silent CPU fallback)"
                    .to_owned(),
            })?;
        return Ok((baked, true));
    }
    let baked = bake_fp8_rowwise_cpu(
        &loras.deltas_for(module_key),
        module_key,
        base_packed_bytes,
        out_features,
        in_features,
    )?;
    Ok((baked, false))
}

fn bake_nvfp4_cpu(
    deltas: &[LoraDelta<'_>],
    module_key: &str,
    base_packed_bytes: &[u8],
    out_features: usize,
    in_features: usize,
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

    let global_amax = merged.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
    let new_scale_2 = if global_amax > 0.0 {
        global_amax / NVFP4_LEVELS
    } else {
        1.0
    };
    let num_blocks = in_features / NVFP4_BLOCK;
    let row_bytes = in_features / 2;
    let mut out = vec![0u8; packed_bytes];
    out[s2_off..s2_off + 4].copy_from_slice(&new_scale_2.to_le_bytes());
    for r in 0..out_features {
        let row = &merged[r * in_features..(r + 1) * in_features];
        for blk in 0..num_blocks {
            let block = &row[blk * NVFP4_BLOCK..(blk + 1) * NVFP4_BLOCK];
            let block_amax = block.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
            let need = if new_scale_2 > 0.0 {
                block_amax / (6.0 * new_scale_2)
            } else {
                0.0
            };
            let sc_code = e4m3_at_least(need);
            out[s_off + r * num_blocks + blk] = sc_code;
            let unit = decode_e4m3_f32(sc_code) * new_scale_2;
            let mut carry = 0.0_f32;
            for i in 0..8 {
                let orig = base_packed_bytes[r * row_bytes + blk * 8 + i];
                let old_neg0 = (orig & 0x0F) >= 8;
                let old_neg1 = (orig >> 4) >= 8;
                let p0 = if unit > 0.0 { block[2 * i] / unit } else { 0.0 };
                let w0 = p0 + carry;
                let c0 = encode_e2m1_nearest(w0, old_neg0);
                carry = w0 - decode_e2m1_f32(c0);

                let p1 = if unit > 0.0 {
                    block[2 * i + 1] / unit
                } else {
                    0.0
                };
                let w1 = p1 + carry;
                let c1 = encode_e2m1_nearest(w1, old_neg1);
                carry = w1 - decode_e2m1_f32(c1);

                out[r * row_bytes + blk * 8 + i] = (c0 & 0x0F) | ((c1 & 0x0F) << 4);
            }
        }
    }
    Ok(out)
}

/// Native `nvfp4` LoRA baking over canonical packed `[weight, scale, scale_2]` bytes (`cr-434` Item 7):
/// - On a CUDA [`Engine`], invokes `lora_bake_nvfp4` via `gpu_hook` (never silently falling back
///   to CPU on GPU OOM or missing sidecar kernel!).
/// - On CPU engines (`engine` is `None` or `!engine.is_cuda()`), runs the exact group-16 E2M1
///   reference baker with 16-element error feedback matching `lora_bake.cu`.
pub fn bake_nvfp4_weight_bytes(
    loras: &LoraSet,
    module_key: &str,
    base_packed_bytes: &[u8],
    out_features: usize,
    in_features: usize,
    engine: Option<&Engine>,
    gpu_hook: Option<&dyn DenseLoraGpuBakeHook>,
) -> Result<(Vec<u8>, bool), ExecError> {
    if let Some(eng) = engine
        && eng.is_cuda()
    {
        let hook = gpu_hook.ok_or_else(|| ExecError::Unsupported {
            context: format!("nvfp4_lora_bake({module_key})"),
            detail: "CUDA engine requires a DenseLoraGpuBakeHook (refusing silent CPU merge)"
                .to_owned(),
        })?;
        let baked = hook
            .try_bake_nvfp4_bytes(
                eng,
                loras,
                module_key,
                base_packed_bytes,
                out_features,
                in_features,
            )?
            .ok_or_else(|| ExecError::Unsupported {
                context: format!("nvfp4_lora_bake({module_key})"),
                detail: "GPU LoRA baker declined nvfp4 lane (refusing silent CPU fallback)"
                    .to_owned(),
            })?;
        return Ok((baked, true));
    }
    let baked = bake_nvfp4_cpu(
        &loras.deltas_for(module_key),
        module_key,
        base_packed_bytes,
        out_features,
        in_features,
    )?;
    Ok((baked, false))
}

/// Pre-Ready adapter baking over dense (`Bf16`/`F16`/`F32`), native `int8.convrot`
/// (`WeightEncoding::Int8`, `in_features % 256 == 0`), `fp8.rowwise` (`WeightEncoding::Fp8`),
/// and `nvfp4` (`WeightEncoding::NvFp4`, `in_features % 16 == 0`) weights (`A9`, `cr-434` Item 7).
pub fn bake_weight_bytes(
    loras: &LoraSet,
    module_key: &str,
    base_bytes: &[u8],
    spec: DenseWeightSpec,
    engine: Option<&Engine>,
    gpu_hook: Option<&dyn DenseLoraGpuBakeHook>,
) -> Result<(Vec<u8>, bool), ExecError> {
    match spec.encoding {
        WeightEncoding::Bf16 | WeightEncoding::F16 | WeightEncoding::F32 => {
            bake_dense_weight_bytes(loras, module_key, base_bytes, spec, engine, gpu_hook)
        }
        WeightEncoding::Int8 => bake_int8_convrot_weight_bytes(
            loras,
            module_key,
            base_bytes,
            spec.out_features,
            spec.in_features,
            engine,
            gpu_hook,
        ),
        WeightEncoding::Fp8 => bake_fp8_rowwise_weight_bytes(
            loras,
            module_key,
            base_bytes,
            spec.out_features,
            spec.in_features,
            engine,
            gpu_hook,
        ),
        WeightEncoding::NvFp4 => bake_nvfp4_weight_bytes(
            loras,
            module_key,
            base_bytes,
            spec.out_features,
            spec.in_features,
            engine,
            gpu_hook,
        ),
        other => Err(ExecError::Unsupported {
            context: format!("lora_bake({module_key})"),
            detail: format!("LoRA baking on quantized {other} weight is unsupported"),
        }),
    }
}

/// Crate-internal adapter bake supporting pre-allocated CUDA scratch reuse (`A9`) so
/// bounded streaming-window bakes perform ZERO device allocations after `Ready`.
#[cfg(feature = "cuda")]
pub(crate) fn bake_weight_bytes_with_cuda_scratch(
    loras: &LoraSet,
    module_key: &str,
    mut base_bytes: Vec<u8>,
    spec: DenseWeightSpec,
    engine: Option<&Engine>,
    scratch: Option<&mut PreallocatedCudaBakeScratch>,
) -> Result<(Vec<u8>, bool), ExecError> {
    if let Some(eng) = engine
        && eng.is_cuda()
    {
        return match spec.encoding {
            WeightEncoding::Bf16 | WeightEncoding::F16 | WeightEncoding::F32 => {
                let dtype = spec.dense_dtype().expect("dense encoding");
                bake_dense_lora_cuda(
                    eng,
                    loras,
                    module_key,
                    &base_bytes,
                    dtype,
                    spec.out_features,
                    spec.in_features,
                    scratch.as_deref(),
                )
                .map(|b| (b, true))
            }
            WeightEncoding::Int8 => {
                bake_int8_convrot_lora_cuda_in_place(
                    eng,
                    loras,
                    module_key,
                    &mut base_bytes,
                    spec.out_features,
                    spec.in_features,
                    scratch,
                )?;
                Ok((base_bytes, true))
            }
            WeightEncoding::Fp8 => bake_fp8_rowwise_lora_cuda(
                eng,
                &loras.deltas_for(module_key),
                module_key,
                &base_bytes,
                spec.out_features,
                spec.in_features,
                scratch.as_deref(),
            )
            .map(|b| (b, true)),
            WeightEncoding::NvFp4 => bake_nvfp4_lora_cuda(
                eng,
                &loras.deltas_for(module_key),
                module_key,
                &base_bytes,
                spec.out_features,
                spec.in_features,
                scratch.as_deref(),
            )
            .map(|b| (b, true)),
            other => Err(ExecError::Unsupported {
                context: format!("lora_bake({module_key})"),
                detail: format!("LoRA baking on quantized {other} weight is unsupported"),
            }),
        };
    }
    bake_weight_bytes(
        loras,
        module_key,
        &base_bytes,
        spec,
        engine,
        Some(&EngineDenseLoraGpuBaker),
    )
}

/// Pre-Ready adapter baking over dense `base_bytes`:
/// - On a CUDA [`Engine`], uses `gpu_hook` exclusively and refuses unsupported lanes (GPU DoRA,
///   quantized weights) or GPU OOM loudly rather than silently mixing GPU and CPU baking.
/// - On CPU engines (`engine` is `None` or `!engine.is_cuda()`), uses the exact `f64` [`LoraSet`]
///   baker (including DoRA per-row norm + zero-norm preservation).
pub fn bake_dense_weight_bytes(
    loras: &LoraSet,
    module_key: &str,
    base_bytes: &[u8],
    spec: DenseWeightSpec,
    engine: Option<&Engine>,
    gpu_hook: Option<&dyn DenseLoraGpuBakeHook>,
) -> Result<(Vec<u8>, bool), ExecError> {
    let Some(dtype) = spec.dense_dtype() else {
        return Err(ExecError::Unsupported {
            context: format!("lora_bake({module_key})"),
            detail: format!(
                "cannot dense-bake LoRA onto quantized {} weight",
                spec.encoding
            ),
        });
    };
    if let Some(eng) = engine
        && eng.is_cuda()
    {
        let hook = gpu_hook.ok_or_else(|| ExecError::Unsupported {
            context: format!("lora_bake({module_key})"),
            detail: "CUDA engine requires a DenseLoraGpuBakeHook (refusing silent CPU merge)"
                .to_owned(),
        })?;
        let baked = hook
            .try_bake_dense_bytes(
                eng,
                loras,
                module_key,
                base_bytes,
                dtype,
                spec.out_features,
                spec.in_features,
            )?
            .ok_or_else(|| ExecError::Unsupported {
                context: format!("lora_bake({module_key})"),
                detail: "GPU LoRA baker declined unsupported adapter lane (refusing silent CPU fallback)"
                    .to_owned(),
            })?;
        return Ok((baked, true));
    }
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
    Ok((baked, false))
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;

    use super::*;
    use crate::v1::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta};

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
            .get_or_bake(key_a.clone(), || {
                bake_dense_weight_bytes(&loras, "blk.0.proj", &base_a, spec, None, None)
            })
            .unwrap();
        let second_a = cache
            .get_or_bake(key_a.clone(), || panic!("must hit cache"))
            .unwrap();
        assert_eq!(first_a, second_a);
        let vals_a = decode_f32(&first_a);
        assert!((vals_a[0] - 4.5).abs() < 1e-6 && (vals_a[1] - 6.0).abs() < 1e-6);
        assert_eq!(&vals_a[2..4], &[0.0, 0.0]);

        let first_b = cache
            .get_or_bake(key_b.clone(), || {
                bake_dense_weight_bytes(&loras, "blk.0.proj", &base_b, spec, None, None)
            })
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
                Ok((f32_bytes(&[1.0, 2.0, 3.0, 4.0]), false))
            },
        );
        assert!(err.is_err());
        assert!(cache.get(&stale_key).is_none());
        assert_eq!(cache.stats().stale_rejections, 1);

        // Quantized weights are refused loudly with ExecError::Unsupported on dense-only helper.
        let q_spec = DenseWeightSpec::new(WeightEncoding::Int8, 2, 2);
        let q_err = bake_dense_weight_bytes(&loras, "blk.0.proj", &[0u8; 4], q_spec, None, None);
        assert!(matches!(q_err, Err(ExecError::Unsupported { .. })));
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

        let (baked_packed, used_gpu) = bake_weight_bytes(
            &loras,
            "blk.0.proj",
            &base_packed,
            DenseWeightSpec::new(WeightEncoding::Int8, out_f, in_f),
            None,
            None,
        )
        .expect("native int8.convrot LoRA bake must succeed");
        assert!(!used_gpu);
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
        let bad_err =
            bake_int8_convrot_weight_bytes(&loras, "blk.0.proj", &[0u8; 256], 2, 128, None, None);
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
        let (fp8_baked, used_gpu) = bake_weight_bytes(
            &loras,
            "blk.0.proj",
            &fp8_base,
            DenseWeightSpec::new(WeightEncoding::Fp8, out_f, in_f),
            None,
            None,
        )
        .expect("fp8.rowwise LoRA bake must succeed");
        assert!(!used_gpu);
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
        let (fp4_baked, used_gpu_fp4) = bake_weight_bytes(
            &loras,
            "blk.0.proj",
            &fp4_base,
            DenseWeightSpec::new(WeightEncoding::NvFp4, out_f, in_f),
            None,
            None,
        )
        .expect("nvfp4 LoRA bake must succeed");
        assert!(!used_gpu_fp4);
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
        let bad_fp4 = bake_nvfp4_weight_bytes(&loras, "blk.0.proj", &[0u8; 256], 4, 12, None, None);
        assert!(matches!(bad_fp4, Err(ExecError::Unsupported { .. })));
    }
}
