//! Bounded epoch-keyed baked LoRA/DoRA weight cache and GPU-bake hook (`cr-430`, `X7`).
//!
//! Caches merged `(slot, key, lora_epoch_digest)` buffers under a byte-bounded LRU budget so
//! streamed weight loads and cross-plan switches never re-bake deltas on a single CPU thread.
//! Preserves exact `f64` DoRA per-out-row norm + zero-norm preservation via [`LoraSet`], and
//! exposes [`DenseLoraGpuBakeHook`] so `Engine::is_cuda()` delegates dense LoRA updates to GPU.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, RwLock};

use serde::{Deserialize, Serialize};

use crate::exec::cuda_backend::WeightByteSource;
use crate::exec::executor::ExecError;
use crate::exec::graph::{DType, WeightEncoding};
use crate::v1::adapter::{LoraEpochDigest, LoraSet};
use crate::v1::engine::Engine;

/// Default host-memory budget for [`BakedWeightCache`] (`2 GiB`).
pub const DEFAULT_BAKED_WEIGHT_CACHE_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// Cache key identifying one baked weight tensor under an active LoRA epoch.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BakedWeightKey {
    pub slot: String,
    pub key: String,
    pub lora_epoch_digest: LoraEpochDigest,
}

impl BakedWeightKey {
    pub fn new(slot: impl Into<String>, key: impl Into<String>, lora_epoch_digest: LoraEpochDigest) -> Self {
        Self { slot: slot.into(), key: key.into(), lora_epoch_digest }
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
            stats: BakedWeightCacheStats { max_bytes, ..Default::default() },
        }
    }

    fn next_seq(&mut self) -> u64 {
        self.access_seq = self.access_seq.wrapping_add(1);
        self.access_seq
    }

    fn remove_key(&mut self, key: &BakedWeightKey) -> bool {
        let Some((bytes, seq)) = self.entries.remove(key) else { return false };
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
            let Some((&oldest_seq, _)) = self.lru.iter().next() else { break };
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

/// Thread-safe, byte-bounded LRU cache of baked `(slot, key, lora_epoch_digest)` weights.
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
        Self { inner: Mutex::new(CacheInner::new(max_bytes)) }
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
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).insert(key, bytes);
    }

    /// Return cached bytes on hit, or run `bake` outside the lock (`(bytes, used_gpu)`) on miss.
    pub fn get_or_bake(
        &self,
        key: BakedWeightKey,
        bake: impl FnOnce() -> Result<(Vec<u8>, bool), ExecError>,
    ) -> Result<Arc<Vec<u8>>, ExecError> {
        if let Some(hit) = self.get(&key) {
            return Ok(hit);
        }
        let (bytes, used_gpu) = bake()?;
        let arc = Arc::new(bytes);
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.stats.bakes = inner.stats.bakes.saturating_add(1);
        if used_gpu {
            inner.stats.gpu_bakes = inner.stats.gpu_bakes.saturating_add(1);
        } else {
            inner.stats.cpu_bakes = inner.stats.cpu_bakes.saturating_add(1);
        }
        inner.insert(key, Arc::clone(&arc));
        Ok(arc)
    }

    pub fn invalidate_epoch(&self, digest: LoraEpochDigest) -> usize {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let stale: Vec<_> = inner.entries.keys().filter(|k| k.lora_epoch_digest == digest).cloned().collect();
        stale.into_iter().filter(|k| inner.remove_key(k)).count()
    }

    pub fn retain_epoch(&self, active_digest: LoraEpochDigest) -> usize {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let stale: Vec<_> = inner.entries.keys().filter(|k| k.lora_epoch_digest != active_digest).cloned().collect();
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
        Self { encoding, out_features, in_features }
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

/// GPU-bake hook invoked when [`Engine::is_cuda`] is `true` and dense resident weights are updated.
pub trait DenseLoraGpuBakeHook: Send + Sync {
    /// Bake `loras` onto dense `base_bytes` (`[out_features, in_features]` in `dtype`) on `engine`.
    /// Returning `Ok(None)` falls back cleanly to exact host `f64` [`LoraSet`] baking (e.g., for
    /// DoRA per-row magnitude rescaling or transient GPU OOM).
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
/// `engine.is_cuda()` is `true`, delegating DoRA layers to exact host `f64` per-row norm baking.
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
            bake_dense_lora_cuda(engine, loras, module_key, base_bytes, dtype, out_features, in_features)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (loras, module_key, base_bytes, dtype, out_features, in_features);
            Ok(None)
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
) -> Result<Option<Vec<u8>>, ExecError> {
    use crate::cuda_ffi::DeviceBuf;

    let deltas = loras.deltas_for(module_key);
    if deltas.is_empty() {
        return Ok(Some(base_bytes.to_vec()));
    }
    if deltas.iter().any(|d| d.dora_magnitude.is_some()) {
        return Ok(None);
    }
    let ctx_err = |detail: String| ExecError::Backend { context: format!("gpu_lora_bake({module_key})"), detail };
    let dtype_code = match dtype {
        DType::F32 => 0,
        DType::Bf16 => 1,
        DType::Fp16 => 2,
        other => return Err(ctx_err(format!("unsupported dense LoRA dtype {other}"))),
    };
    let elem_count = out_features.checked_mul(in_features).ok_or_else(|| ctx_err("weight size overflow".into()))?;
    let expected_bytes = elem_count.checked_mul(dtype.byte_size()).ok_or_else(|| ctx_err("byte size overflow".into()))?;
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
            return Err(ctx_err(format!("LoRA adapter {:?} has non-finite scale", d.adapter_name)));
        }
        total_rank = total_rank.checked_add(d.rank).ok_or_else(|| ctx_err("stacked rank overflow".into()))?;
    }
    if total_rank == 0 || elem_count == 0 {
        return Ok(Some(base_bytes.to_vec()));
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
            for (ci, &v) in d.down[ri * in_features..(ri + 1) * in_features].iter().enumerate() {
                let off = ((r_cursor + ri) * in_features + ci) * 4;
                down_bytes[off..off + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        r_cursor += r;
    }

    let Ok(cuda) = engine.cuda_inner() else { return Ok(None) };
    let (driver, device, stream) = (cuda.driver_arc(), cuda.device(), cuda.compute_stream());
    let alloc = |bytes: usize| -> Result<Option<DeviceBuf>, ExecError> {
        match DeviceBuf::alloc_on_stream(Arc::clone(&driver), device, bytes.max(256), stream) {
            Ok(b) => Ok(Some(b)),
            Err(e) if e.is_oom() => Ok(None),
            Err(e) => Err(ctx_err(e.to_string())),
        }
    };
    let f32_bytes = elem_count.checked_mul(4).ok_or_else(|| ctx_err("f32 scratch overflow".into()))?;
    let (Some(up_buf), Some(down_buf), Some(delta_buf), Some(w_f32_buf)) = (
        alloc(up_bytes.len())?,
        alloc(down_bytes.len())?,
        alloc(f32_bytes)?,
        alloc(f32_bytes)?,
    ) else {
        return Ok(None);
    };
    let raw_buf = if dtype != DType::F32 {
        let Some(b) = alloc(expected_bytes)? else { return Ok(None) };
        Some(b)
    } else {
        None
    };

    let map_err = |e: crate::Error| ctx_err(e.to_string());
    up_buf.upload_sync(&up_bytes, stream).map_err(map_err)?;
    down_buf.upload_sync(&down_bytes, stream).map_err(map_err)?;
    cuda.cublas()
        .matmul_nn_f32(
            up_buf.ptr(), down_buf.ptr(), delta_buf.ptr(),
            out_features, in_features, total_rank, cuda.cublas_workspace(), stream,
        )
        .map_err(map_err)?;
    if let Some(ref raw) = raw_buf {
        raw.upload_sync(base_bytes, stream).map_err(map_err)?;
        cuda.ops().cast_dtype(raw.ptr(), w_f32_buf.ptr(), elem_count as i64, dtype_code, 0, stream).map_err(map_err)?;
    } else {
        w_f32_buf.upload_sync(base_bytes, stream).map_err(map_err)?;
    }
    cuda.ops().add_f32_inplace(w_f32_buf.ptr(), delta_buf.ptr(), elem_count as i64, stream).map_err(map_err)?;
    let mut out = vec![0u8; expected_bytes];
    if let Some(ref raw) = raw_buf {
        cuda.ops().cast_dtype(w_f32_buf.ptr(), raw.ptr(), elem_count as i64, 0, dtype_code, stream).map_err(map_err)?;
        raw.download_sync(&mut out, stream).map_err(map_err)?;
    } else {
        w_f32_buf.download_sync(&mut out, stream).map_err(map_err)?;
    }
    Ok(Some(out))
}

/// Bake `loras` onto dense `base_bytes`, delegating to `gpu_hook` when `engine.is_cuda()` and
/// falling back cleanly to exact `f64` [`LoraSet`] baking (with DoRA zero-norm preservation).
pub fn bake_dense_weight_bytes(
    loras: &LoraSet,
    module_key: &str,
    base_bytes: &[u8],
    spec: DenseWeightSpec,
    engine: Option<&Engine>,
    gpu_hook: Option<&dyn DenseLoraGpuBakeHook>,
) -> Result<(Vec<u8>, bool), ExecError> {
    let Some(dtype) = spec.dense_dtype() else {
        return Err(ExecError::Backend {
            context: format!("lora_bake({module_key})"),
            detail: format!("cannot dense-bake LoRA onto quantized {} weight", spec.encoding),
        });
    };
    if let (Some(eng), Some(hook)) = (engine, gpu_hook)
        && eng.is_cuda()
        && let Some(baked) = hook.try_bake_dense_bytes(
            eng, loras, module_key, base_bytes, dtype, spec.out_features, spec.in_features,
        )?
    {
        return Ok((baked, true));
    }
    let map_err = |e: crate::Error| ExecError::Backend { context: format!("lora_bake({module_key})"), detail: e.to_string() };
    let baked = match dtype {
        DType::Bf16 => loras.bake_bf16_weight(module_key, base_bytes, spec.out_features, spec.in_features).map_err(map_err)?,
        DType::Fp16 => loras.bake_fp16_weight(module_key, base_bytes, spec.out_features, spec.in_features).map_err(map_err)?,
        DType::F32 => {
            let expected = spec.out_features.checked_mul(spec.in_features).and_then(|n| n.checked_mul(4))
                .ok_or_else(|| ExecError::Backend { context: format!("lora_bake_f32({module_key})"), detail: "byte size overflow".into() })?;
            if base_bytes.len() != expected {
                return Err(ExecError::ByteLengthMismatch {
                    context: format!("lora_bake_f32({module_key})"),
                    expected,
                    actual: base_bytes.len(),
                });
            }
            let base_f32: Vec<f32> = base_bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let merged = loras.bake_f32_weight(module_key, &base_f32, spec.out_features, spec.in_features).map_err(map_err)?;
            merged.into_iter().flat_map(f32::to_le_bytes).collect()
        }
        other => return Err(ExecError::Backend { context: format!("lora_bake({module_key})"), detail: format!("unsupported dtype {other}") }),
    };
    Ok((baked, false))
}

/// [`WeightByteSource`] overlay caching LoRA/DoRA-merged weights in a [`BakedWeightCache`] keyed
/// by `(slot, key, lora_epoch_digest)` with optional CUDA GPU bake delegation.
pub struct CachedLoraWeightSource {
    base: Arc<dyn WeightByteSource>,
    specs: BTreeMap<(String, String), DenseWeightSpec>,
    active: RwLock<(Arc<LoraSet>, LoraEpochDigest)>,
    cache: Arc<BakedWeightCache>,
    engine: Option<Arc<Engine>>,
    gpu_hook: Arc<dyn DenseLoraGpuBakeHook>,
}

impl CachedLoraWeightSource {
    pub fn new(
        base: Arc<dyn WeightByteSource>,
        specs: BTreeMap<(String, String), DenseWeightSpec>,
        cache: Arc<BakedWeightCache>,
    ) -> Self {
        Self {
            base,
            specs,
            active: RwLock::new((LoraSet::empty_arc(), LoraEpochDigest::ZERO)),
            cache,
            engine: None,
            gpu_hook: Arc::new(EngineDenseLoraGpuBaker),
        }
    }

    pub fn with_engine(mut self, engine: Arc<Engine>) -> Self {
        self.engine = Some(engine);
        self
    }

    pub fn with_gpu_bake_hook(mut self, hook: Arc<dyn DenseLoraGpuBakeHook>) -> Self {
        self.gpu_hook = hook;
        self
    }

    pub fn set_loras(&self, loras: Arc<LoraSet>) -> LoraEpochDigest {
        let digest = loras.epoch_digest();
        *self.active.write().unwrap_or_else(|e| e.into_inner()) = (loras, digest);
        digest
    }

    pub fn set_loras_and_prune_cache(&self, loras: Arc<LoraSet>) -> LoraEpochDigest {
        let digest = self.set_loras(loras);
        self.cache.retain_epoch(digest);
        digest
    }

    pub fn active_epoch(&self) -> LoraEpochDigest {
        self.active.read().unwrap_or_else(|e| e.into_inner()).1
    }

    pub fn cache(&self) -> &Arc<BakedWeightCache> {
        &self.cache
    }

    pub fn load_weight_bytes_arc(&self, slot: &str, key: &str) -> Result<Arc<Vec<u8>>, ExecError> {
        let (loras, epoch) = {
            let guard = self.active.read().unwrap_or_else(|e| e.into_inner());
            (Arc::clone(&guard.0), guard.1)
        };
        if epoch.is_zero() || loras.is_empty() {
            return self.base.load_weight_bytes(slot, key).map(Arc::new);
        }
        let Some(module_key) = key.strip_suffix(".weight") else {
            return self.base.load_weight_bytes(slot, key).map(Arc::new);
        };
        if loras.deltas_for(module_key).is_empty() {
            return self.base.load_weight_bytes(slot, key).map(Arc::new);
        }
        let spec = *self.specs.get(&(slot.to_owned(), key.to_owned())).ok_or_else(|| ExecError::Backend {
            context: format!("cached_lora_load({slot}:{key})"),
            detail: "active LoRA targets weight without registered DenseWeightSpec".to_owned(),
        })?;
        if spec.dense_dtype().is_none() {
            return Err(ExecError::Backend {
                context: format!("cached_lora_load({slot}:{key})"),
                detail: format!("refusing host LoRA merge on quantized {} weight", spec.encoding),
            });
        }
        self.cache.get_or_bake(BakedWeightKey::new(slot, key, epoch), || {
            let base_bytes = self.base.load_weight_bytes(slot, key)?;
            bake_dense_weight_bytes(
                &loras, module_key, &base_bytes, spec, self.engine.as_deref(), Some(self.gpu_hook.as_ref()),
            )
        })
    }
}

impl WeightByteSource for CachedLoraWeightSource {
    fn load_weight_bytes(&self, slot: &str, key: &str) -> Result<Vec<u8>, ExecError> {
        self.load_weight_bytes_arc(slot, key).map(|arc| (*arc).clone())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::v1::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta};

    struct CountingBase {
        weights: BTreeMap<(String, String), Vec<u8>>,
        loads: AtomicUsize,
    }

    impl WeightByteSource for CountingBase {
        fn load_weight_bytes(&self, slot: &str, key: &str) -> Result<Vec<u8>, ExecError> {
            self.loads.fetch_add(1, Ordering::Relaxed);
            self.weights.get(&(slot.to_owned(), key.to_owned())).cloned().ok_or_else(|| {
                ExecError::MissingWeight { slot: slot.to_owned(), key: key.to_owned() }
            })
        }
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn decode_f32(bytes: &[u8]) -> Vec<f32> {
        bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    #[test]
    fn epoch_cache_avoids_rebake_enforces_lru_bound_and_preserves_dora_zero_norm() {
        let mut weights = BTreeMap::new();
        weights.insert(("model".into(), "blk.0.proj.weight".into()), f32_bytes(&[3.0, 4.0, 0.0, 0.0]));
        weights.insert(("model".into(), "blk.1.proj.weight".into()), f32_bytes(&[1.0, 2.0, 3.0, 4.0]));
        weights.insert(("model".into(), "blk.2.q.weight".into()), vec![0u8; 4]);
        let base = Arc::new(CountingBase { weights, loads: AtomicUsize::new(0) });

        let mut specs = BTreeMap::new();
        specs.insert(("model".into(), "blk.0.proj.weight".into()), DenseWeightSpec::new(WeightEncoding::F32, 2, 2));
        specs.insert(("model".into(), "blk.1.proj.weight".into()), DenseWeightSpec::new(WeightEncoding::F32, 2, 2));
        specs.insert(("model".into(), "blk.2.q.weight".into()), DenseWeightSpec::new(WeightEncoding::Int8, 2, 2));

        let cache = Arc::new(BakedWeightCache::new(16)); // fits exactly one 2x2 F32 weight
        let overlay = CachedLoraWeightSource::new(
            Arc::clone(&base) as Arc<dyn WeightByteSource>,
            specs,
            Arc::clone(&cache),
        );

        let dora = LoraLayerDelta::new(
            "blk.0.proj", 2, 2, 1, 1.0, vec![1.0, 0.0], vec![0.0, 0.0], Some(vec![10.0, 7.0]), LoraFormat::Dora,
        ).unwrap();
        let lora = LoraLayerDelta::new(
            "blk.1.proj", 2, 2, 1, 1.0, vec![1.0, 1.0], vec![2.0, 3.0], None, LoraFormat::StandardLora,
        ).unwrap();
        let quant = LoraLayerDelta::new(
            "blk.2.q", 2, 2, 1, 1.0, vec![1.0, 0.0], vec![1.0, 0.0], None, LoraFormat::StandardLora,
        ).unwrap();
        let loras = Arc::new(LoraSet::empty().with_adapter(
            LoraAdapter::from_layers("dora_test", LoraFormat::Dora, 0.5, vec![dora, lora, quant]),
        ));
        let epoch_a = overlay.set_loras(Arc::clone(&loras));
        assert!(!epoch_a.is_zero());

        let first = overlay.load_weight_bytes("model", "blk.0.proj.weight").unwrap();
        let second = overlay.load_weight_bytes("model", "blk.0.proj.weight").unwrap();
        assert_eq!(first, second);
        let vals = decode_f32(&first);
        assert!((vals[0] - 4.5).abs() < 1e-6 && (vals[1] - 6.0).abs() < 1e-6);
        assert_eq!(&vals[2..4], &[0.0, 0.0]); // zero-norm DoRA row preserved with zero NaN
        assert_eq!(base.loads.load(Ordering::Relaxed), 1);
        let st = cache.stats();
        assert_eq!((st.bakes, st.hits, st.misses, st.evictions), (1, 1, 1, 0));

        let v1 = decode_f32(&overlay.load_weight_bytes("model", "blk.1.proj.weight").unwrap());
        assert_eq!(v1, vec![2.0, 3.0, 4.5, 5.5]);
        assert_eq!((cache.stats().evictions, cache.stats().current_bytes, cache.stats().entries), (1, 16, 1));
        assert!(overlay.load_weight_bytes("model", "blk.2.q.weight").unwrap_err().to_string().contains("quantized"));

        let mut ad2 = loras.adapters()[0].clone();
        ad2.strength = 1.0;
        let epoch_b = overlay.set_loras(Arc::new(LoraSet::empty().with_adapter(ad2)));
        assert_ne!(epoch_a, epoch_b);
        assert_eq!(decode_f32(&overlay.load_weight_bytes("model", "blk.1.proj.weight").unwrap()), vec![3.0, 4.0, 6.0, 7.0]);
    }
}
