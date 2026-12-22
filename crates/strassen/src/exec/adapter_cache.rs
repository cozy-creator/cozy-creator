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
    pub fn new(
        slot: impl Into<String>,
        key: impl Into<String>,
        lora_epoch_digest: LoraEpochDigest,
    ) -> Self {
        Self {
            slot: slot.into(),
            key: key.into(),
            lora_epoch_digest,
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
        Self {
            inner: Mutex::new(CacheInner::new(max_bytes)),
        }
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
        let stale: Vec<_> = inner
            .entries
            .keys()
            .filter(|k| k.lora_epoch_digest == digest)
            .cloned()
            .collect();
        stale.into_iter().filter(|k| inner.remove_key(k)).count()
    }

    pub fn retain_epoch(&self, active_digest: LoraEpochDigest) -> usize {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let stale: Vec<_> = inner
            .entries
            .keys()
            .filter(|k| k.lora_epoch_digest != active_digest)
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
            bake_dense_lora_cuda(
                engine,
                loras,
                module_key,
                base_bytes,
                dtype,
                out_features,
                in_features,
            )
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
    let ctx_err = |detail: String| ExecError::Backend {
        context: format!("gpu_lora_bake({module_key})"),
        detail,
    };
    let dtype_code = match dtype {
        DType::F32 => 0,
        DType::Bf16 => 1,
        DType::Fp16 => 2,
        other => return Err(ctx_err(format!("unsupported dense LoRA dtype {other}"))),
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

    let Ok(cuda) = engine.cuda_inner() else {
        return Ok(None);
    };
    let (driver, device, stream) = (cuda.driver_arc(), cuda.device(), cuda.compute_stream());
    let alloc = |bytes: usize| -> Result<Option<DeviceBuf>, ExecError> {
        match DeviceBuf::alloc_on_stream(Arc::clone(&driver), device, bytes.max(256), stream) {
            Ok(b) => Ok(Some(b)),
            Err(e) if e.is_oom() => Ok(None),
            Err(e) => Err(ctx_err(e.to_string())),
        }
    };
    let f32_bytes = elem_count
        .checked_mul(4)
        .ok_or_else(|| ctx_err("f32 scratch overflow".into()))?;
    let (Some(up_buf), Some(down_buf), Some(delta_buf), Some(w_f32_buf)) = (
        alloc(up_bytes.len())?,
        alloc(down_bytes.len())?,
        alloc(f32_bytes)?,
        alloc(f32_bytes)?,
    ) else {
        return Ok(None);
    };
    let raw_buf = if dtype != DType::F32 {
        let Some(b) = alloc(expected_bytes)? else {
            return Ok(None);
        };
        Some(b)
    } else {
        None
    };

    let map_err = |e: crate::Error| ctx_err(e.to_string());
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
            detail: format!(
                "cannot dense-bake LoRA onto quantized {} weight",
                spec.encoding
            ),
        });
    };
    if let (Some(eng), Some(hook)) = (engine, gpu_hook)
        && eng.is_cuda()
        && let Some(baked) = hook.try_bake_dense_bytes(
            eng,
            loras,
            module_key,
            base_bytes,
            dtype,
            spec.out_features,
            spec.in_features,
        )?
    {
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
            return Err(ExecError::Backend {
                context: format!("lora_bake({module_key})"),
                detail: format!("unsupported dtype {other}"),
            });
        }
    };
    Ok((baked, false))
}

/// Bake `loras` (including exact `f64` DoRA row magnitudes) onto either dense (`Bf16`/`F16`/`F32`)
/// OR native quantized (`Int8` ConvRot, `Fp8` Rowwise, `NvFp4`) packed weight buffers.
///
/// On CUDA (`engine.is_cuda()`), non-DoRA quantized targets dispatch directly to the sidecar's
/// native `lora_bake_int8_convrot` / `lora_bake_fp8_rowwise` / `lora_bake_nvfp4` GPU kernels;
/// DoRA targets and CPU fallbacks apply exact `f64` [`LoraSet::bake_f32_weight`] and re-encode
/// into the canonical [`WeightEncoding::quant_layout`].
pub fn bake_weight_bytes(
    loras: &LoraSet,
    module_key: &str,
    base_bytes: &[u8],
    spec: DenseWeightSpec,
    engine: Option<&Engine>,
    gpu_hook: Option<&dyn DenseLoraGpuBakeHook>,
) -> Result<(Vec<u8>, bool), ExecError> {
    if spec.dense_dtype().is_some() {
        return bake_dense_weight_bytes(loras, module_key, base_bytes, spec, engine, gpu_hook);
    }
    let deltas = loras.deltas_for(module_key);
    if deltas.is_empty() {
        return Ok((base_bytes.to_vec(), false));
    }
    #[cfg(feature = "cuda")]
    if let Some(eng) = engine
        && eng.is_cuda()
        && !deltas.iter().any(|d| d.dora_magnitude.is_some())
        && let Some(baked) = try_bake_quantized_lora_cuda(eng, loras, module_key, base_bytes, spec)?
    {
        return Ok((baked, true));
    }
    let baked = bake_quantized_weight_cpu(loras, module_key, base_bytes, spec)?;
    Ok((baked, false))
}

#[cfg(feature = "cuda")]
fn try_bake_quantized_lora_cuda(
    engine: &Engine,
    loras: &LoraSet,
    module_key: &str,
    base_bytes: &[u8],
    spec: DenseWeightSpec,
) -> Result<Option<Vec<u8>>, ExecError> {
    use crate::cuda_ffi::{DeviceBuf, LoraBakeDeltaArgs};
    use crate::v1::adapter::{QuantBakeGrid, QuantBakeRounding};

    const DELTA_SCRATCH_CAP_BYTES: usize = 64 * 1024 * 1024;
    let ctx_err = |detail: String| ExecError::Backend {
        context: format!("gpu_quant_lora_bake({module_key})"),
        detail,
    };
    let (n, k) = (spec.out_features, spec.in_features);
    let Some(layout) = spec.encoding.quant_layout(&[n, k]) else {
        return Err(ctx_err(format!(
            "no quant layout for {} [{n}, {k}]",
            spec.encoding
        )));
    };
    let expected_bytes = usize::try_from(layout.bytes)
        .map_err(|_| ctx_err("quant layout byte size overflows usize".into()))?;
    if base_bytes.len() != expected_bytes {
        return Err(ExecError::ByteLengthMismatch {
            context: format!("gpu_quant_lora_bake({module_key})"),
            expected: expected_bytes,
            actual: base_bytes.len(),
        });
    }
    let Ok(cuda) = engine.cuda_inner() else {
        return Ok(None);
    };
    let has_kernel = match spec.encoding {
        WeightEncoding::Int8 => k.is_multiple_of(256) && cuda.ops().has_lora_bake_int8_convrot(),
        WeightEncoding::Fp8 => cuda.ops().has_lora_bake_fp8_rowwise(),
        WeightEncoding::NvFp4 => k.is_multiple_of(16) && cuda.ops().has_lora_bake_nvfp4(),
        _ => false,
    };
    if !has_kernel {
        return Ok(None);
    }

    let deltas = loras.deltas_for(module_key);
    let mut total_rank = 0usize;
    for d in &deltas {
        if d.out_features != n || d.in_features != k {
            return Err(ctx_err(format!(
                "LoRA adapter {:?} shape [{}, {}] != [{n}, {k}]",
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
    if total_rank == 0 || n == 0 || k == 0 {
        return Ok(Some(base_bytes.to_vec()));
    }

    let mut up_bytes = vec![0u8; n * total_rank * 4];
    let mut down_bytes = vec![0u8; total_rank * k * 4];
    let mut r_cursor = 0usize;
    for d in &deltas {
        let (r, s) = (d.rank, d.effective_scale);
        for o in 0..n {
            for (ri, &v) in d.up[o * r..(o + 1) * r].iter().enumerate() {
                let off = (o * total_rank + r_cursor + ri) * 4;
                up_bytes[off..off + 4].copy_from_slice(&(v * s).to_le_bytes());
            }
        }
        for ri in 0..r {
            for (ci, &v) in d.down[ri * k..(ri + 1) * k].iter().enumerate() {
                let off = ((r_cursor + ri) * k + ci) * 4;
                down_bytes[off..off + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        r_cursor += r;
    }

    let (driver, device, stream) = (cuda.driver_arc(), cuda.device(), cuda.compute_stream());
    let alloc = |bytes: usize| -> Result<Option<DeviceBuf>, ExecError> {
        match DeviceBuf::alloc_on_stream(Arc::clone(&driver), device, bytes.max(256), stream) {
            Ok(b) => Ok(Some(b)),
            Err(e) if e.is_oom() => Ok(None),
            Err(e) => Err(ctx_err(e.to_string())),
        }
    };
    let (Some(src_buf), Some(dst_buf), Some(up_buf), Some(down_buf)) = (
        alloc(expected_bytes)?,
        alloc(expected_bytes)?,
        alloc(up_bytes.len())?,
        alloc(down_bytes.len())?,
    ) else {
        return Ok(None);
    };
    let delta_bytes = n
        .checked_mul(k)
        .and_then(|e| e.checked_mul(4))
        .unwrap_or(DELTA_SCRATCH_CAP_BYTES)
        .min(DELTA_SCRATCH_CAP_BYTES);
    let delta_buf = alloc(delta_bytes)?;

    let map_err = |e: crate::Error| ctx_err(e.to_string());
    src_buf.upload_sync(base_bytes, stream).map_err(map_err)?;
    dst_buf.upload_sync(base_bytes, stream).map_err(map_err)?;
    up_buf.upload_sync(&up_bytes, stream).map_err(map_err)?;
    down_buf.upload_sync(&down_bytes, stream).map_err(map_err)?;

    let parts = layout.parts();
    let w_off_base = parts[0].offset;
    let s_off_base = parts[1].offset;
    let s2_off_base = parts.get(2).map(|p| p.offset);
    let k_i32 = i32::try_from(k).map_err(|_| ctx_err("k overflows i32".into()))?;
    let total_rank_i32 =
        i32::try_from(total_rank).map_err(|_| ctx_err("rank overflows i32".into()))?;
    let grid = match spec.encoding {
        WeightEncoding::Int8 | WeightEncoding::Fp8 => QuantBakeGrid::Refit,
        WeightEncoding::NvFp4 => QuantBakeGrid::Keep,
        _ => unreachable!(),
    };
    let launch =
        |row_start: usize, strip_rows: usize, args: &LoraBakeDeltaArgs| -> Result<(), ExecError> {
            let rows_i32 =
                i32::try_from(strip_rows).map_err(|_| ctx_err("rows overflow i32".into()))?;
            match spec.encoding {
                WeightEncoding::Int8 => {
                    let w_off = (row_start * k) as u64;
                    let s_off = (row_start * 4) as u64;
                    cuda.ops().lora_bake_int8_convrot(
                        src_buf.ptr() + w_off_base + w_off,
                        src_buf.ptr() + s_off_base + s_off,
                        dst_buf.ptr() + w_off_base + w_off,
                        dst_buf.ptr() + s_off_base + s_off,
                        rows_i32,
                        k_i32,
                        args,
                        stream,
                    )
                }
                WeightEncoding::Fp8 => {
                    let w_off = (row_start * k) as u64;
                    let s_off = (row_start * 4) as u64;
                    cuda.ops().lora_bake_fp8_rowwise(
                        src_buf.ptr() + w_off_base + w_off,
                        src_buf.ptr() + s_off_base + s_off,
                        dst_buf.ptr() + w_off_base + w_off,
                        dst_buf.ptr() + s_off_base + s_off,
                        rows_i32,
                        k_i32,
                        args,
                        stream,
                    )
                }
                WeightEncoding::NvFp4 => {
                    let s2 = s2_off_base.ok_or_else(|| ctx_err("nvfp4 missing scale_2".into()))?;
                    let w_off = (row_start * (k / 2)) as u64;
                    let s_off = (row_start * (k / 16)) as u64;
                    cuda.ops().lora_bake_nvfp4(
                        src_buf.ptr() + w_off_base + w_off,
                        src_buf.ptr() + s_off_base + s_off,
                        src_buf.ptr() + s2,
                        dst_buf.ptr() + w_off_base + w_off,
                        dst_buf.ptr() + s_off_base + s_off,
                        dst_buf.ptr() + s2,
                        None,
                        rows_i32,
                        k_i32,
                        args,
                        stream,
                    )
                }
                _ => unreachable!(),
            }
            .map_err(map_err)
        };

    let max_strip_rows = delta_buf.as_ref().and_then(|buf| {
        let row_bytes = k.checked_mul(4)?;
        let raw = buf.bytes().checked_div(row_bytes)?;
        if raw == 0 {
            None
        } else if raw >= n {
            Some(n)
        } else if raw >= 16 {
            Some(raw & !15)
        } else {
            Some(raw)
        }
    });

    if let (Some(d_buf), Some(strip_cap)) = (delta_buf.as_ref(), max_strip_rows) {
        let args = LoraBakeDeltaArgs {
            dense_delta: Some(d_buf.ptr()),
            dense_delta_is_bf16: false,
            dense_scale: 1.0,
            rounding: QuantBakeRounding::Feedback,
            grid,
            seed: 0,
            ..LoraBakeDeltaArgs::default()
        };
        let mut row_start = 0usize;
        while row_start < n {
            let strip_rows = (n - row_start).min(strip_cap);
            let up_strip_ptr = up_buf.ptr() + (row_start * total_rank * 4) as u64;
            cuda.cublas()
                .matmul_nn_f32(
                    up_strip_ptr,
                    down_buf.ptr(),
                    d_buf.ptr(),
                    strip_rows,
                    k,
                    total_rank,
                    cuda.cublas_workspace(),
                    stream,
                )
                .map_err(map_err)?;
            launch(row_start, strip_rows, &args)?;
            row_start += strip_rows;
        }
    } else {
        let args = LoraBakeDeltaArgs {
            up: Some(up_buf.ptr()),
            down: Some(down_buf.ptr()),
            rank: total_rank_i32,
            alpha: 1.0,
            rounding: QuantBakeRounding::Feedback,
            grid,
            seed: 0,
            ..LoraBakeDeltaArgs::default()
        };
        launch(0, n, &args)?;
    }

    let mut out = vec![0u8; expected_bytes];
    dst_buf.download_sync(&mut out, stream).map_err(map_err)?;
    Ok(Some(out))
}

fn decode_e4m3_byte(code: u8) -> f32 {
    let abs_code = u32::from(code) & 0x7F;
    let field = abs_code >> 3;
    let mant = abs_code & 0x7;
    let mag = if abs_code == 0x7F {
        448.0f32
    } else if field == 0 {
        (mant as f32) * 0.001_953_125f32
    } else {
        ((mant + 8) as f32) * f32::from_bits((field + 117) << 23)
    };
    if (code & 0x80) != 0 { -mag } else { mag }
}

fn encode_e4m3_nearest(val: f32) -> u8 {
    if val.is_nan() {
        return 0;
    }
    let sign = if val.is_sign_negative() { 0x80u8 } else { 0u8 };
    let mag = val.abs();
    if mag >= 448.0 {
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

fn e4m3_at_least(need: f32) -> u8 {
    if need.is_nan() || need <= 0.0 {
        return 0;
    }
    if need < 0.015_625 {
        return ((need * 512.0).ceil() as u32).min(126) as u8;
    }
    if need >= 448.0 {
        return 126;
    }
    let bits = (need.to_bits() + 0xF_FFFF) & 0xFFF0_0000;
    let normal = (((bits >> 23) as i32 - 120) << 3) | (((bits >> 20) & 7) as i32);
    normal.clamp(0, 126) as u8
}

fn decode_e2m1_nibble(code: u8) -> f32 {
    let m = code & 7;
    let mag = match m {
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

fn encode_e2m1_nearest(val: f32) -> u8 {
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
    if val.is_sign_negative() && c > 0 {
        c | 8
    } else {
        c
    }
}

fn bake_quantized_weight_cpu(
    loras: &LoraSet,
    module_key: &str,
    base_bytes: &[u8],
    spec: DenseWeightSpec,
) -> Result<Vec<u8>, ExecError> {
    use crate::v1::nn::norm::hadamard256_f64;

    let ctx_err = |detail: String| ExecError::Backend {
        context: format!("quant_lora_bake({module_key})"),
        detail,
    };
    let (n, k) = (spec.out_features, spec.in_features);
    let Some(layout) = spec.encoding.quant_layout(&[n, k]) else {
        return Err(ctx_err(format!(
            "cannot bake LoRA/DoRA onto unsupported quantized encoding {}",
            spec.encoding
        )));
    };
    let total_bytes = usize::try_from(layout.bytes)
        .map_err(|_| ctx_err("quant layout byte size overflows usize".into()))?;
    if base_bytes.len() != total_bytes {
        return Err(ExecError::ByteLengthMismatch {
            context: format!("quant_lora_bake({module_key})"),
            expected: total_bytes,
            actual: base_bytes.len(),
        });
    }
    let parts = layout.parts();
    let w_off = parts[0].offset as usize;
    let s_off = parts[1].offset as usize;

    // 1. Dequantize packed quantized bytes to unrotated row-major F32 `[n, k]`.
    let mut base_f32 = vec![0.0_f32; n * k];
    match spec.encoding {
        WeightEncoding::Int8 => {
            if !k.is_multiple_of(256) {
                return Err(ctx_err(format!(
                    "int8.convrot requires in_features ({k}) % 256 == 0"
                )));
            }
            let mut row_f64 = vec![0.0_f64; k];
            for r in 0..n {
                let sc = f32::from_le_bytes(
                    base_bytes[s_off + r * 4..s_off + r * 4 + 4]
                        .try_into()
                        .expect("4 B"),
                );
                let q_row = &base_bytes[w_off + r * k..w_off + (r + 1) * k];
                for (dst, &qb) in row_f64.iter_mut().zip(q_row) {
                    *dst = f64::from(qb as i8) * f64::from(sc);
                }
                for block in row_f64.as_chunks_mut::<256>().0 {
                    hadamard256_f64(block);
                }
                let out_row = &mut base_f32[r * k..(r + 1) * k];
                for (dst, &v) in out_row.iter_mut().zip(&row_f64) {
                    *dst = (v * 0.0625) as f32;
                }
            }
        }
        WeightEncoding::Fp8 => {
            for r in 0..n {
                let sc = f32::from_le_bytes(
                    base_bytes[s_off + r * 4..s_off + r * 4 + 4]
                        .try_into()
                        .expect("4 B"),
                );
                let q_row = &base_bytes[w_off + r * k..w_off + (r + 1) * k];
                let out_row = &mut base_f32[r * k..(r + 1) * k];
                for (dst, &code) in out_row.iter_mut().zip(q_row) {
                    *dst = decode_e4m3_byte(code) * sc;
                }
            }
        }
        WeightEncoding::NvFp4 => {
            if !k.is_multiple_of(16) {
                return Err(ctx_err(format!(
                    "nvfp4 requires in_features ({k}) % 16 == 0"
                )));
            }
            let s2_off = parts[2].offset as usize;
            let scale2 =
                f32::from_le_bytes(base_bytes[s2_off..s2_off + 4].try_into().expect("4 B"));
            let blks = k / 16;
            for r in 0..n {
                let w_row = &base_bytes[w_off + r * (k / 2)..w_off + (r + 1) * (k / 2)];
                let s_row = &base_bytes[s_off + r * blks..s_off + (r + 1) * blks];
                let out_row = &mut base_f32[r * k..(r + 1) * k];
                for b in 0..blks {
                    let eff = decode_e4m3_byte(s_row[b] & 0x7F) * scale2;
                    for i in 0..8 {
                        let packed = w_row[b * 8 + i];
                        out_row[b * 16 + 2 * i] = decode_e2m1_nibble(packed & 0x0F) * eff;
                        out_row[b * 16 + 2 * i + 1] = decode_e2m1_nibble(packed >> 4) * eff;
                    }
                }
            }
        }
        other => {
            return Err(ctx_err(format!(
                "cannot bake LoRA/DoRA onto unsupported quantized encoding {other}"
            )));
        }
    }

    // 2. Apply stacked LoRA + exact `f64` DoRA row magnitudes (with zero-norm preservation).
    let merged = loras
        .bake_f32_weight(module_key, &base_f32, n, k)
        .map_err(|e| ctx_err(e.to_string()))?;

    // 3. Re-encode into canonical packed `WeightEncoding::quant_layout`.
    let mut out = vec![0u8; total_bytes];
    match spec.encoding {
        WeightEncoding::Int8 => {
            let mut rot = vec![0.0_f64; k];
            for r in 0..n {
                let row = &merged[r * k..(r + 1) * k];
                for (dst, &src) in rot.iter_mut().zip(row) {
                    *dst = f64::from(src);
                }
                for block in rot.as_chunks_mut::<256>().0 {
                    hadamard256_f64(block);
                }
                let mut amax = 0.0_f64;
                for v in &mut rot {
                    *v *= 0.0625;
                    amax = amax.max(v.abs());
                }
                let sc = ((amax / 127.0) as f32).max(1e-12);
                out[s_off + r * 4..s_off + r * 4 + 4].copy_from_slice(&sc.to_le_bytes());
                let inv = 1.0_f64 / f64::from(sc);
                let dst_row = &mut out[w_off + r * k..w_off + (r + 1) * k];
                for run_start in (0..k).step_by(32) {
                    let run_end = (run_start + 32).min(k);
                    let mut carry = 0.0_f64;
                    for (dst, &rv) in dst_row[run_start..run_end]
                        .iter_mut()
                        .zip(&rot[run_start..run_end])
                    {
                        let want = rv * inv + carry;
                        let qf = want.round_ties_even().clamp(-127.0, 127.0);
                        *dst = (qf as i8) as u8;
                        carry = want - qf;
                    }
                }
            }
        }
        WeightEncoding::Fp8 => {
            for r in 0..n {
                let row = &merged[r * k..(r + 1) * k];
                let amax = row.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
                let sc = (amax / 448.0).max(1e-12);
                out[s_off + r * 4..s_off + r * 4 + 4].copy_from_slice(&sc.to_le_bytes());
                let dst_row = &mut out[w_off + r * k..w_off + (r + 1) * k];
                for (dst, &v) in dst_row.iter_mut().zip(row) {
                    *dst = encode_e4m3_nearest(v / sc);
                }
            }
        }
        WeightEncoding::NvFp4 => {
            let s2_off = parts[2].offset as usize;
            let amax = merged.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
            let scale2 = if amax > 0.0 {
                amax / (6.0 * 448.0)
            } else {
                1.0
            };
            out[s2_off..s2_off + 4].copy_from_slice(&scale2.to_le_bytes());
            let blks = k / 16;
            for r in 0..n {
                let row = &merged[r * k..(r + 1) * k];
                let w_row = &mut out[w_off + r * (k / 2)..w_off + (r + 1) * (k / 2)];
                let s_row = &mut out[s_off + r * blks..s_off + (r + 1) * blks];
                for b in 0..blks {
                    let blk_slice = &row[b * 16..(b + 1) * 16];
                    let blk_amax = blk_slice.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
                    let need = if scale2 > 0.0 {
                        blk_amax / (6.0 * scale2)
                    } else {
                        0.0
                    };
                    let sc_code = e4m3_at_least(need);
                    s_row[b] = sc_code;
                    let eff = decode_e4m3_byte(sc_code) * scale2;
                    let inv = if eff > 0.0 { 1.0 / eff } else { 0.0 };
                    for i in 0..8 {
                        let lo = encode_e2m1_nearest(blk_slice[2 * i] * inv);
                        let hi = encode_e2m1_nearest(blk_slice[2 * i + 1] * inv);
                        w_row[b * 8 + i] = (lo & 0x0F) | ((hi & 0x0F) << 4);
                    }
                }
            }
        }
        _ => unreachable!(),
    }
    Ok(out)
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
        let spec = *self
            .specs
            .get(&(slot.to_owned(), key.to_owned()))
            .ok_or_else(|| ExecError::Backend {
                context: format!("cached_lora_load({slot}:{key})"),
                detail: "active LoRA targets weight without registered DenseWeightSpec".to_owned(),
            })?;
        if spec.dense_dtype().is_none() {
            return Err(ExecError::Backend {
                context: format!("cached_lora_load({slot}:{key})"),
                detail: format!(
                    "refusing host LoRA merge on quantized {} weight",
                    spec.encoding
                ),
            });
        }
        self.cache
            .get_or_bake(BakedWeightKey::new(slot, key, epoch), || {
                let base_bytes = self.base.load_weight_bytes(slot, key)?;
                bake_dense_weight_bytes(
                    &loras,
                    module_key,
                    &base_bytes,
                    spec,
                    self.engine.as_deref(),
                    Some(self.gpu_hook.as_ref()),
                )
            })
    }
}

impl WeightByteSource for CachedLoraWeightSource {
    fn load_weight_bytes(&self, slot: &str, key: &str) -> Result<Vec<u8>, ExecError> {
        self.load_weight_bytes_arc(slot, key)
            .map(|arc| (*arc).clone())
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
            self.weights
                .get(&(slot.to_owned(), key.to_owned()))
                .cloned()
                .ok_or_else(|| ExecError::MissingWeight {
                    slot: slot.to_owned(),
                    key: key.to_owned(),
                })
        }
    }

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
    fn epoch_cache_avoids_rebake_enforces_lru_bound_and_preserves_dora_zero_norm() {
        let mut weights = BTreeMap::new();
        weights.insert(
            ("model".into(), "blk.0.proj.weight".into()),
            f32_bytes(&[3.0, 4.0, 0.0, 0.0]),
        );
        weights.insert(
            ("model".into(), "blk.1.proj.weight".into()),
            f32_bytes(&[1.0, 2.0, 3.0, 4.0]),
        );
        weights.insert(("model".into(), "blk.2.q.weight".into()), vec![0u8; 4]);
        let base = Arc::new(CountingBase {
            weights,
            loads: AtomicUsize::new(0),
        });

        let mut specs = BTreeMap::new();
        specs.insert(
            ("model".into(), "blk.0.proj.weight".into()),
            DenseWeightSpec::new(WeightEncoding::F32, 2, 2),
        );
        specs.insert(
            ("model".into(), "blk.1.proj.weight".into()),
            DenseWeightSpec::new(WeightEncoding::F32, 2, 2),
        );
        specs.insert(
            ("model".into(), "blk.2.q.weight".into()),
            DenseWeightSpec::new(WeightEncoding::Int8, 2, 2),
        );

        let cache = Arc::new(BakedWeightCache::new(16)); // fits exactly one 2x2 F32 weight
        let overlay = CachedLoraWeightSource::new(
            Arc::clone(&base) as Arc<dyn WeightByteSource>,
            specs,
            Arc::clone(&cache),
        );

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
        let quant = LoraLayerDelta::new(
            "blk.2.q",
            2,
            2,
            1,
            1.0,
            vec![1.0, 0.0],
            vec![1.0, 0.0],
            None,
            LoraFormat::StandardLora,
        )
        .unwrap();
        let loras = Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            "dora_test",
            LoraFormat::Dora,
            0.5,
            vec![dora, lora, quant],
        )));
        let epoch_a = overlay.set_loras(Arc::clone(&loras));
        assert!(!epoch_a.is_zero());

        let first = overlay
            .load_weight_bytes("model", "blk.0.proj.weight")
            .unwrap();
        let second = overlay
            .load_weight_bytes("model", "blk.0.proj.weight")
            .unwrap();
        assert_eq!(first, second);
        let vals = decode_f32(&first);
        assert!((vals[0] - 4.5).abs() < 1e-6 && (vals[1] - 6.0).abs() < 1e-6);
        assert_eq!(&vals[2..4], &[0.0, 0.0]); // zero-norm DoRA row preserved with zero NaN
        assert_eq!(base.loads.load(Ordering::Relaxed), 1);
        let st = cache.stats();
        assert_eq!((st.bakes, st.hits, st.misses, st.evictions), (1, 1, 1, 0));

        let v1 = decode_f32(
            &overlay
                .load_weight_bytes("model", "blk.1.proj.weight")
                .unwrap(),
        );
        assert_eq!(v1, vec![2.0, 3.0, 4.5, 5.5]);
        assert_eq!(
            (
                cache.stats().evictions,
                cache.stats().current_bytes,
                cache.stats().entries
            ),
            (1, 16, 1)
        );
        assert!(
            overlay
                .load_weight_bytes("model", "blk.2.q.weight")
                .unwrap_err()
                .to_string()
                .contains("quantized")
        );

        let mut ad2 = loras.adapters()[0].clone();
        ad2.strength = 1.0;
        let epoch_b = overlay.set_loras(Arc::new(LoraSet::empty().with_adapter(ad2)));
        assert_ne!(epoch_a, epoch_b);
        assert_eq!(
            decode_f32(
                &overlay
                    .load_weight_bytes("model", "blk.1.proj.weight")
                    .unwrap()
            ),
            vec![3.0, 4.0, 6.0, 7.0]
        );
    }
}
