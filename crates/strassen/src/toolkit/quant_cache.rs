//! Write-versioned 8-slot inline quantized activation cache (`cr-416`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};
use serde::{Deserialize, Serialize};
use crate::kernels::QuantLane;
use crate::shape::DimVec;
use crate::v1::tensor::{DType, Tensor};
use crate::Result;

pub const QUANT_ACT_CACHE_SLOTS: usize = 8;
pub const ROTATION_NONE: u64 = 0;
pub const ROTATION_CONVROT_256: u64 = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum QuantScheme { Int8ConvRot, Fp8Rowwise, Fp8Tensorwise, Nvfp4 }

impl QuantScheme {
    #[inline]
    pub const fn from_quant_lane(lane: QuantLane) -> Option<Self> {
        match lane {
            QuantLane::Int8ConvRot | QuantLane::W4A8ConvRot => Some(Self::Int8ConvRot),
            QuantLane::Fp8Rowwise => Some(Self::Fp8Rowwise),
            QuantLane::Fp8Tensorwise => Some(Self::Fp8Tensorwise),
            QuantLane::Nvfp4 => Some(Self::Nvfp4),
            QuantLane::Bf16 | QuantLane::Fp16 | QuantLane::SvdqNvfp4 => None,
        }
    }
    #[inline]
    pub const fn default_rotation_tag(self) -> u64 {
        if matches!(self, Self::Int8ConvRot) { ROTATION_CONVROT_256 } else { ROTATION_NONE }
    }
}

/// Write-versioned lookup key `(storage_id, byte_offset, write_version, quant_scheme, rotation_tag, shape, ...)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct QuantActKey {
    pub storage_id: u64, pub byte_offset: usize, pub write_version: u64,
    pub quant_scheme: QuantScheme, pub rotation_tag: u64, pub shape: DimVec,
    pub strides: DimVec, pub dtype: DType, pub prologue_tag: u64,
}

impl QuantActKey {
    pub fn from_tensor(t: &Tensor, quant_scheme: QuantScheme, rotation_tag: u64, prologue_tag: u64) -> Self {
        Self {
            storage_id: t.storage_id(), byte_offset: t.effective_byte_offset(), write_version: t.write_version(),
            quant_scheme, rotation_tag, shape: t.dim_vec(),
            strides: DimVec::from_slice(t.strides()).unwrap_or_default(), dtype: t.dtype(), prologue_tag,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CachedQuantAct {
    pub q_act: Tensor, pub act_scales: Tensor,
    pub scratch_epoch: Option<u64>, pub src_scratch_epoch: Option<u64>,
}

impl CachedQuantAct {
    pub fn new(q_act: Tensor, act_scales: Tensor, scratch_epoch: Option<u64>, src_scratch_epoch: Option<u64>) -> Self {
        Self { q_act, act_scales, scratch_epoch, src_scratch_epoch }
    }
    #[inline] pub fn is_live(&self) -> bool { self.q_act.is_live() && self.act_scales.is_live() }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantActCacheStats { pub hits: u64, pub misses: u64, pub inserts: u64, pub invalidations: u64, pub evictions: u64 }

#[derive(Debug, Clone)]
struct CacheSlot { key: QuantActKey, value: CachedQuantAct, last_used_tick: u64 }
#[derive(Debug)]
struct QuantActCacheInner { slots: [Option<CacheSlot>; QUANT_ACT_CACHE_SLOTS], tick: u64, stats: QuantActCacheStats }

/// Thread-safe 8-slot inline write-versioned LRU cache for quantized activations (`cr-416`).
#[derive(Debug, Clone)]
pub struct QuantActCache { inner: Arc<Mutex<QuantActCacheInner>> }
impl Default for QuantActCache { fn default() -> Self { Self::new() } }

impl QuantActCache {
    pub fn new() -> Self {
        Self { inner: Arc::new(Mutex::new(QuantActCacheInner { slots: std::array::from_fn(|_| None), tick: 0, stats: QuantActCacheStats::default() })) }
    }
    pub fn get(&self, key: &QuantActKey) -> Option<CachedQuantAct> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = inner.slots.iter().position(|s| s.as_ref().is_some_and(|e| e.key == *key)) {
            if !inner.slots[i].as_ref().is_some_and(|e| e.value.is_live()) {
                inner.slots[i] = None; inner.stats.invalidations += 1; inner.stats.misses += 1;
                return None;
            }
            inner.tick = inner.tick.wrapping_add(1);
            let now = inner.tick;
            inner.stats.hits += 1;
            let slot = inner.slots[i].as_mut().expect("matched slot");
            slot.last_used_tick = now;
            return Some(slot.value.clone());
        }
        inner.stats.misses += 1;
        None
    }
    pub fn insert(&self, key: QuantActKey, value: CachedQuantAct) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.tick = inner.tick.wrapping_add(1);
        let now = inner.tick;
        inner.stats.inserts += 1;
        for slot in &mut inner.slots {
            if let Some(e) = slot.as_mut() && e.key == key { e.value = value; e.last_used_tick = now; return; }
        }
        let mut dead_cleared = 0u64;
        let mut target = None;
        for (i, slot) in inner.slots.iter_mut().enumerate() {
            if slot.as_ref().is_some_and(|e| !e.value.is_live()) { *slot = None; dead_cleared += 1; }
            if target.is_none() && slot.is_none() { target = Some(i); }
        }
        inner.stats.invalidations += dead_cleared;
        if let Some(i) = target {
            inner.slots[i] = Some(CacheSlot { key, value, last_used_tick: now });
            return;
        }
        let lru = inner.slots.iter().enumerate().min_by_key(|(_, s)| s.as_ref().map_or(u64::MAX, |e| e.last_used_tick)).map_or(0, |(i, _)| i);
        inner.slots[lru] = Some(CacheSlot { key, value, last_used_tick: now });
        inner.stats.evictions += 1;
    }
    pub fn get_or_quantize(&self, key: QuantActKey, f: impl FnOnce() -> Result<CachedQuantAct>) -> Result<(CachedQuantAct, bool)> {
        if let Some(hit) = self.get(&key) { return Ok((hit, true)); }
        let fresh = f()?;
        self.insert(key, fresh.clone());
        Ok((fresh, false))
    }
    pub fn invalidate_scratch_epoch(&self, epoch: u64) -> usize {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut removed = 0;
        for slot in &mut inner.slots {
            if slot.as_ref().is_some_and(|e| e.value.scratch_epoch == Some(epoch) || e.value.src_scratch_epoch == Some(epoch) || !e.value.is_live()) {
                *slot = None;
                removed += 1;
            }
        }
        inner.stats.invalidations += removed as u64;
        removed
    }
    pub fn clear(&self) -> usize {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut removed = 0;
        for slot in &mut inner.slots {
            if slot.take().is_some() { removed += 1; }
        }
        inner.stats.invalidations += removed as u64;
        removed
    }
    pub fn len(&self) -> usize { self.inner.lock().unwrap_or_else(|e| e.into_inner()).slots.iter().filter(|s| s.is_some()).count() }
    pub fn is_empty(&self) -> bool { self.len() == 0 }
    pub fn stats(&self) -> QuantActCacheStats { self.inner.lock().unwrap_or_else(|e| e.into_inner()).stats }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v1::ctx::StepCtx;

    #[test]
    fn quant_act_key_lru_scope_drop_and_reset_scratch_invariants() {
        let ctx = StepCtx::new(512 * 1024);
        ctx.begin_step();
        let x = ctx.alloc_persistent([16, 256], DType::Bf16).unwrap();
        let k16 = QuantActKey::from_tensor(&x.view([16, 256]).unwrap(), QuantScheme::Int8ConvRot, ROTATION_CONVROT_256, 0);
        assert!(k16 != QuantActKey::from_tensor(&x.view([8, 512]).unwrap(), QuantScheme::Int8ConvRot, ROTATION_CONVROT_256, 0)
            && k16 != QuantActKey::from_tensor(&x, QuantScheme::Fp8Rowwise, 0, 0)
            && k16 != QuantActKey::from_tensor(&x, QuantScheme::Int8ConvRot, 128, 0));
        x.bump_write_version();
        let k_mut = QuantActKey::from_tensor(&x, QuantScheme::Int8ConvRot, ROTATION_CONVROT_256, 0);
        assert_eq!(k_mut.write_version, k16.write_version + 1);

        let cache = QuantActCache::new();
        let mk = |c: &StepCtx| CachedQuantAct::new(c.alloc([4, 16], DType::Fp8E4m3).unwrap(), c.alloc([4], DType::F32).unwrap(), Some(c.scratch().current_epoch()), None);
        let keys: Vec<_> = (0..9).map(|_| QuantActKey::from_tensor(&ctx.alloc_persistent([4, 16], DType::Bf16).unwrap(), QuantScheme::Fp8Rowwise, 0, 0)).collect();
        for k in &keys[..8] { cache.insert(*k, mk(&ctx)); }
        assert!(cache.get(&keys[0]).is_some());
        cache.insert(keys[8], mk(&ctx));
        assert_eq!((cache.len(), cache.stats().evictions), (QUANT_ACT_CACHE_SLOTS, 1));
        assert!(cache.get(&keys[1]).is_none() && cache.get(&keys[0]).is_some() && cache.get(&keys[8]).is_some());

        let mut inner_k = None;
        ctx.scope(|s| {
            let sx = s.alloc([4, 16], DType::Bf16)?;
            let k = QuantActKey::from_tensor(&sx, QuantScheme::Int8ConvRot, ROTATION_CONVROT_256, 0);
            s.quant_act_cache().insert(k, mk(s));
            assert!(s.quant_act_cache().get(&k).is_some());
            inner_k = Some(k);
            Ok(())
        }).unwrap();
        assert!(ctx.quant_act_cache().is_empty() && ctx.quant_act_cache().get(&inner_k.unwrap()).is_none());
        ctx.quant_act_cache().insert(k_mut, mk(&ctx));
        ctx.reset_scratch();
        assert!(ctx.quant_act_cache().is_empty() && ctx.quant_act_cache().get(&k_mut).is_none());
    }
}
