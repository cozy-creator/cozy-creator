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
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use crate::exec::executor::ExecError;
use crate::exec::graph::{DType, WeightEncoding};
use crate::v1::adapter::{LoraEpochDigest, LoraSet};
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
        .filter(|(_, _, loras)| !loras.epoch_digest().is_zero())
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
    for (name, slot_filter, loras) in active {
        mix_str(&mut state, name);
        mix_str(&mut state, slot_filter.unwrap_or("*"));
        let d = loras.epoch_digest();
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
    pub current_bytes: usize,
    pub max_bytes: usize,
    pub entries: usize,
}

struct CacheInner {
    access_seq: u64,
    entries: HashMap<BakedWeightKey, (Arc<Vec<u8>>, u64)>,
    lru: BTreeMap<u64, BakedWeightKey>,
    stats: BakedWeightCacheStats,
}

impl CacheInner {
    fn new(max_bytes: usize) -> Self {
        Self {
            access_seq: 0,
            entries: HashMap::new(),
            lru: BTreeMap::new(),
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

    fn remove_key(&mut self, key: &BakedWeightKey) -> bool {
        let Some((bytes, seq)) = self.entries.remove(key) else {
            return false;
        };
        self.lru.remove(&seq);
        self.stats.current_bytes = self.stats.current_bytes.saturating_sub(bytes.len());
        self.stats.entries = self.entries.len();
        true
    }

    fn insert(&mut self, key: BakedWeightKey, bytes: Arc<Vec<u8>>) {
        let len = bytes.len();
        if self.stats.max_bytes == 0 || len > self.stats.max_bytes {
            return;
        }
        self.remove_key(&key);
        while self.stats.current_bytes.saturating_add(len) > self.stats.max_bytes {
            let Some((&oldest_seq, _)) = self.lru.iter().next() else {
                break;
            };
            if let Some(evicted_key) = self.lru.remove(&oldest_seq)
                && let Some((evicted, _)) = self.entries.remove(&evicted_key)
            {
                self.stats.current_bytes = self.stats.current_bytes.saturating_sub(evicted.len());
                self.stats.evictions = self.stats.evictions.saturating_add(1);
            }
        }
        let seq = self.next_seq();
        self.stats.current_bytes = self.stats.current_bytes.saturating_add(len);
        self.lru.insert(seq, key.clone());
        self.entries.insert(key, (bytes, seq));
        self.stats.entries = self.entries.len();
    }
}

/// Thread-safe, byte-bounded LRU cache of baked weights keyed by [`BakedWeightKey`].
pub struct BakedWeightCache {
    inner: Mutex<CacheInner>,
}

impl Default for BakedWeightCache {
    fn default() -> Self {
        Self::new(DEFAULT_BAKED_WEIGHT_CACHE_BYTES)
    }
}

impl BakedWeightCache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            inner: Mutex::new(CacheInner::new(max_bytes)),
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

    pub fn insert(&self, key: BakedWeightKey, bytes: Arc<Vec<u8>>) {
        self.inner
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
        inner.insert(key, Arc::clone(&arc));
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
        inner.entries.clear();
        inner.lru.clear();
        inner.stats.current_bytes = 0;
        inner.stats.entries = 0;
    }

    pub fn stats(&self) -> BakedWeightCacheStats {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).stats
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
            | WeightEncoding::GgmlQ4K => None,
        }
    }
}

/// GPU-bake hook invoked BEFORE `Ready` when [`Engine::is_cuda`] is `true`.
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
}

/// Default [`DenseLoraGpuBakeHook`] running cuBLASLt FP32 `B @ A` + F32 addition on CUDA when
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
) -> Result<Vec<u8>, ExecError> {
    use crate::cuda_ffi::DeviceBuf;

    let deltas = loras.deltas_for(module_key);
    if deltas.is_empty() {
        return Ok(base_bytes.to_vec());
    }
    if deltas.iter().any(|d| d.dora_magnitude.is_some()) {
        return Err(ExecError::Unsupported {
            context: format!("gpu_lora_bake({module_key})"),
            detail: "CUDA GPU DoRA baking is unsupported before Ready (refusing silent CPU fallback or dropping DoRA magnitude)".to_owned(),
        });
    }
    let ctx_err = |detail: String| ExecError::Backend {
        context: format!("gpu_lora_bake({module_key})"),
        detail,
    };
    let dtype_code = match dtype {
        DType::F32 => 0,
        DType::Bf16 => 1,
        DType::Fp16 => 2,
        other => {
            return Err(ExecError::Unsupported {
                context: format!("gpu_lora_bake({module_key})"),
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
            context: format!("gpu_lora_bake({module_key})"),
            expected: expected_bytes,
            actual: base_bytes.len(),
        });
    }
    let mut total_rank = 0usize;
    for d in &deltas {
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
    if total_rank == 0 || elem_count == 0 {
        return Ok(base_bytes.to_vec());
    }

    let mut up_bytes = vec![0u8; out_features * total_rank * 4];
    let mut down_bytes = vec![0u8; total_rank * in_features * 4];
    let mut r_cursor = 0usize;
    for d in &deltas {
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

    let cuda = engine.cuda_inner().map_err(|e| ctx_err(e.to_string()))?;
    let (driver, device, stream) = (cuda.driver_arc(), cuda.device(), cuda.compute_stream());
    let alloc = |bytes: usize| -> Result<DeviceBuf, ExecError> {
        DeviceBuf::alloc_on_stream(Arc::clone(&driver), device, bytes.max(256), stream).map_err(
            |e| match e {
                crate::Error::Cancelled => ExecError::Cancelled,
                crate::Error::OutOfMemory(msg) => ExecError::OutOfMemory {
                    location: format!("gpu_lora_bake({module_key}): {msg}"),
                    requested_bytes: bytes.max(256) as u64,
                    available_bytes: 0,
                },
                crate::Error::ForeignMemoryPressure {
                    requested_bytes,
                    available_driver_bytes,
                    ..
                } => ExecError::OutOfMemory {
                    location: format!("gpu_lora_bake({module_key})"),
                    requested_bytes: requested_bytes as u64,
                    available_bytes: available_driver_bytes as u64,
                },
                other => ctx_err(other.to_string()),
            },
        )
    };
    let f32_bytes = elem_count
        .checked_mul(4)
        .ok_or_else(|| ctx_err("f32 scratch overflow".into()))?;
    let up_buf = alloc(up_bytes.len())?;
    let down_buf = alloc(down_bytes.len())?;
    let delta_buf = alloc(f32_bytes)?;
    let w_f32_buf = alloc(f32_bytes)?;
    let raw_buf = if dtype != DType::F32 {
        Some(alloc(expected_bytes)?)
    } else {
        None
    };

    let map_err = |e: crate::Error| match e {
        crate::Error::Cancelled => ExecError::Cancelled,
        other => ctx_err(other.to_string()),
    };
    up_buf.upload_sync(&up_bytes, stream).map_err(map_err)?;
    down_buf.upload_sync(&down_bytes, stream).map_err(map_err)?;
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
    if let Some(ref raw) = raw_buf {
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
    cuda.ops()
        .add_f32_inplace(w_f32_buf.ptr(), delta_buf.ptr(), elem_count as i64, stream)
        .map_err(map_err)?;
    let mut out = vec![0u8; expected_bytes];
    if let Some(ref raw) = raw_buf {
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

        // Quantized weights are refused loudly with ExecError::Unsupported.
        let q_spec = DenseWeightSpec::new(WeightEncoding::Int8, 2, 2);
        let q_err = bake_dense_weight_bytes(&loras, "blk.0.proj", &[0u8; 4], q_spec, None, None);
        assert!(matches!(q_err, Err(ExecError::Unsupported { .. })));
    }
}
