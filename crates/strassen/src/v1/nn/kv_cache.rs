//! Shared multi-layer static prefix KV-cache (`strassen::nn::PrefixKvCache`).
//!
//! Chooses automatically between GPU-resident per-layer persistent tensors and O(1-layer)
//! fixed-VA staging + host-RAM offloading while exposing persistent buffer handles via
//! [`PrefixKvCache::io_tensors`] for automatic [`StepCtx::begin_step_with`] VA hashing.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::v1::ctx::StepCtx;
use crate::v1::nn::ops::copy_into;
use crate::v1::tensor::{DType, Tensor};
use crate::{Error, Result};

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;
const LIVE_VRAM_HEADROOM_BYTES: u64 = 4 * GIB;

/// Placement strategy for static multi-layer prefix K/V caches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrefixKvPlacement {
    GpuResident,
    HostOffloaded,
}

/// Planned geometry, byte footprint, and placement for a [`PrefixKvCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefixKvCacheSpec {
    pub num_layers: usize,
    pub kv_len: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub dtype: DType,
    pub per_layer_bytes: u64,
    pub total_bytes: u64,
    pub placement: PrefixKvPlacement,
}

impl PrefixKvCacheSpec {
    /// Plan without materializing storage, for schedules that may have no prefix readers.
    pub fn for_ctx(
        ctx: &StepCtx, num_layers: usize, kv_len: usize, num_kv_heads: usize,
        head_dim: usize, dtype: DType,
    ) -> Result<Self> {
        ctx.check_cancelled()?;
        let mut available = ctx.vram_budget_bytes();
        if ctx.engine().is_cuda() {
            let (used, total) = ctx.engine().mem_info().ok_or_else(|| {
                Error::Schedule("cannot query live device memory for prefix cache".into())
            })?;
            available = available.min(total.saturating_sub(used).saturating_sub(LIVE_VRAM_HEADROOM_BYTES));
        }
        Self::plan(num_layers, kv_len, num_kv_heads, head_dim, dtype, available)
    }

    /// Plan a [`PrefixKvCacheSpec`] and choose [`PrefixKvPlacement`] automatically from cache
    /// geometry, `dtype`, and `available_vram_bytes`.
    pub fn plan(
        num_layers: usize, kv_len: usize, num_kv_heads: usize, head_dim: usize,
        dtype: DType, available_vram_bytes: u64,
    ) -> Result<Self> {
        if num_layers == 0 || num_kv_heads == 0 || head_dim == 0 {
            return Err(Error::Config(format!(
                "PrefixKvCache requires non-zero num_layers ({num_layers}), num_kv_heads ({num_kv_heads}), and head_dim ({head_dim})"
            )));
        }
        let per_layer_bytes = (kv_len as u64)
            .checked_mul(num_kv_heads as u64)
            .and_then(|v| v.checked_mul(head_dim as u64))
            .and_then(|v| v.checked_mul(dtype.byte_size() as u64))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| Error::Config("PrefixKvCache per-layer byte size overflow".into()))?;
        let total_bytes = per_layer_bytes
            .checked_mul(num_layers as u64)
            .ok_or_else(|| Error::Config("PrefixKvCache total byte size overflow".into()))?;
        let placement = if available_vram_bytes <= 10 * GIB {
            PrefixKvPlacement::HostOffloaded
        } else if available_vram_bytes >= 24 * GIB {
            if total_bytes > (available_vram_bytes / 5).max(512 * MIB) { PrefixKvPlacement::HostOffloaded } else { PrefixKvPlacement::GpuResident }
        } else if total_bytes > 512 * MIB {
            PrefixKvPlacement::HostOffloaded
        } else {
            PrefixKvPlacement::GpuResident
        };
        Ok(Self { num_layers, kv_len, num_kv_heads, head_dim, dtype, per_layer_bytes, total_bytes, placement })
    }

    #[inline]
    pub const fn with_placement(mut self, placement: PrefixKvPlacement) -> Self { self.placement = placement; self }

    #[inline]
    fn layer_shape(&self) -> [usize; 4] { [1, self.kv_len, self.num_kv_heads, self.head_dim] }
}

#[derive(Debug)]
enum PrefixKvStorage {
    GpuResident { k: Vec<Tensor>, v: Vec<Tensor> },
    HostOffloaded { k_host: Vec<Vec<u8>>, v_host: Vec<Vec<u8>>, k_staging: Box<Tensor>, v_staging: Box<Tensor>, staged_layer: Option<usize> },
}

/// Reusable multi-layer static prefix KV-cache supporting GPU-resident and fixed-VA host-offloaded staging.
#[derive(Debug)]
pub struct PrefixKvCache {
    spec: PrefixKvCacheSpec,
    populated: Vec<bool>,
    storage: PrefixKvStorage,
}

impl PrefixKvCache {
    /// Allocate a [`PrefixKvCache`] choosing placement automatically from `available_vram_bytes`.
    pub fn new(
        ctx: &StepCtx, num_layers: usize, kv_len: usize, num_kv_heads: usize, head_dim: usize,
        dtype: DType, available_vram_bytes: u64,
    ) -> Result<Self> {
        Self::with_spec(ctx, PrefixKvCacheSpec::plan(num_layers, kv_len, num_kv_heads, head_dim, dtype, available_vram_bytes)?)
    }

    /// Allocate a [`PrefixKvCache`] inspecting `ctx.vram_budget_bytes()` and live CUDA free VRAM.
    pub fn auto(ctx: &StepCtx, num_layers: usize, kv_len: usize, num_kv_heads: usize, head_dim: usize, dtype: DType) -> Result<Self> {
        Self::with_spec(ctx, PrefixKvCacheSpec::for_ctx(ctx, num_layers, kv_len, num_kv_heads, head_dim, dtype)?)
    }

    /// Allocate a [`PrefixKvCache`] from an explicit [`PrefixKvCacheSpec`].
    pub fn with_spec(ctx: &StepCtx, spec: PrefixKvCacheSpec) -> Result<Self> {
        ctx.check_cancelled()?;
        // A caller can override placement or deserialize a spec. Recheck extents against the
        // actual geometry before allocating. The allocator still arbitrates concurrent demand.
        let budget = ctx.vram_budget_bytes();
        let checked = PrefixKvCacheSpec::plan(
            spec.num_layers, spec.kv_len, spec.num_kv_heads, spec.head_dim, spec.dtype, budget,
        )?.with_placement(spec.placement);
        if spec != checked {
            return Err(Error::Config("prefix cache byte counts disagree with geometry".into()));
        }
        let required = match spec.placement {
            PrefixKvPlacement::GpuResident => spec.total_bytes,
            PrefixKvPlacement::HostOffloaded => spec.per_layer_bytes,
        };
        if required > budget {
            return Err(Error::OutOfMemory(format!(
                "prefix cache {:?} needs at least {required} device bytes, budget {budget}", spec.placement
            )));
        }
        let shape = spec.layer_shape();
        let storage = match spec.placement {
            PrefixKvPlacement::GpuResident => PrefixKvStorage::GpuResident {
                k: (0..spec.num_layers).map(|_| ctx.alloc_persistent(shape, spec.dtype)).collect::<Result<_>>()?,
                v: (0..spec.num_layers).map(|_| ctx.alloc_persistent(shape, spec.dtype)).collect::<Result<_>>()?,
            },
            PrefixKvPlacement::HostOffloaded => PrefixKvStorage::HostOffloaded {
                k_host: vec![Vec::new(); spec.num_layers],
                v_host: vec![Vec::new(); spec.num_layers],
                k_staging: Box::new(ctx.alloc_persistent(shape, spec.dtype)?),
                v_staging: Box::new(ctx.alloc_persistent(shape, spec.dtype)?),
                staged_layer: None,
            },
        };
        Ok(Self { populated: vec![false; spec.num_layers], spec, storage })
    }

    #[inline] pub const fn spec(&self) -> PrefixKvCacheSpec { self.spec }
    #[inline] pub const fn placement(&self) -> PrefixKvPlacement { self.spec.placement }
    #[inline] pub const fn num_layers(&self) -> usize { self.spec.num_layers }
    #[inline] pub fn is_layer_populated(&self, layer_idx: usize) -> bool { self.populated.get(layer_idx).copied().unwrap_or(false) }

    /// Begin a step consuming the complete prefix. Staged copies must run on every layer
    /// of every step, so they cannot live inside a replayable block. Resident blocks can
    /// replay when their bindings and attention schedule agree.
    pub fn begin_cached_step(
        &self, ctx: &mut StepCtx, step: usize, steps: usize, inputs: &[&Tensor],
    ) -> Result<()> {
        ctx.check_cancelled()?;
        if step >= steps {
            return Err(Error::Schedule(format!("prefix read step {step} outside {steps} steps")));
        }
        if let Some(i) = self.populated.iter().position(|&ready| !ready) {
            return Err(Error::Schedule(format!("prefix cache layer {i} is unpopulated")));
        }
        if self.placement() == PrefixKvPlacement::HostOffloaded || !ctx.cuda_graphs_enabled() {
            ctx.begin_step();
        } else {
            let policy = ctx.attn_policy();
            let dense = step < policy.dense_first_steps || steps - step <= policy.dense_last_steps;
            let regime = if dense { "static_prefix_dense" } else { "static_prefix" };
            let mut bindings = self.io_tensors();
            bindings.extend_from_slice(inputs);
            ctx.begin_step_with(regime, &bindings);
        }
        Ok(())
    }

    /// Store one layer's prefix `(k, v)` tensors (`[1, kv_len, num_kv_heads, head_dim]` or `[kv_len, num_kv_heads, head_dim]`).
    pub fn store_layer(&mut self, ctx: &StepCtx, layer_idx: usize, k: &Tensor, v: &Tensor) -> Result<()> {
        ctx.check_cancelled()?;
        self.check_layer(layer_idx)?;
        let (k_4d, v_4d) = (self.normalize_tensor(k, "k")?, self.normalize_tensor(v, "v")?);
        // Neither half of a failed rewrite may be published, including on cancellation.
        self.populated[layer_idx] = false;
        match &mut self.storage {
            PrefixKvStorage::GpuResident { k: k_slots, v: v_slots } => {
                copy_into(ctx, &k_4d, &mut k_slots[layer_idx])?;
                ctx.check_cancelled()?;
                copy_into(ctx, &v_4d, &mut v_slots[layer_idx])?;
            }
            PrefixKvStorage::HostOffloaded { k_host, v_host, k_staging, v_staging, staged_layer } => {
                *staged_layer = None;
                k_host[layer_idx] = download_layer(ctx, &k_4d, k_staging)?;
                ctx.check_cancelled()?;
                v_host[layer_idx] = download_layer(ctx, &v_4d, v_staging)?;
            }
        }
        ctx.check_cancelled()?;
        self.populated[layer_idx] = true;
        Ok(())
    }

    /// Load one layer's prefix `(k, v)` tensors (GPU-resident directly, or staged into fixed-VA buffers).
    pub fn load_layer(&mut self, ctx: &StepCtx, layer_idx: usize) -> Result<(&Tensor, &Tensor)> {
        ctx.check_cancelled()?;
        self.check_layer(layer_idx)?;
        if !self.populated[layer_idx] {
            return Err(Error::Config(format!("PrefixKvCache::load_layer called for unpopulated layer {layer_idx}")));
        }
        match &mut self.storage {
            PrefixKvStorage::GpuResident { k, v } => Ok((&k[layer_idx], &v[layer_idx])),
            PrefixKvStorage::HostOffloaded { k_host, v_host, k_staging, v_staging, staged_layer } => {
                if *staged_layer != Some(layer_idx) {
                    *staged_layer = None;
                    ctx.upload_bytes_into(k_staging, &k_host[layer_idx])?;
                    ctx.check_cancelled()?;
                    ctx.upload_bytes_into(v_staging, &v_host[layer_idx])?;
                    ctx.check_cancelled()?;
                    *staged_layer = Some(layer_idx);
                }
                Ok((&**k_staging, &**v_staging))
            }
        }
    }

    /// Persistent cache or staging tensors whose VAs should be hashed by [`StepCtx::begin_step_with`].
    pub fn io_tensors(&self) -> Vec<&Tensor> {
        match &self.storage {
            PrefixKvStorage::GpuResident { k, v } => k.iter().chain(v.iter()).collect(),
            PrefixKvStorage::HostOffloaded { k_staging, v_staging, .. } => vec![&**k_staging, &**v_staging],
        }
    }

    fn check_layer(&self, layer_idx: usize) -> Result<()> {
        if layer_idx >= self.spec.num_layers {
            return Err(Error::Config(format!("PrefixKvCache layer_idx {layer_idx} out of bounds for {} layers", self.spec.num_layers)));
        }
        Ok(())
    }

    fn normalize_tensor(&self, tensor: &Tensor, label: &str) -> Result<Tensor> {
        tensor.validate_live()?;
        if tensor.dtype() != self.spec.dtype {
            return Err(Error::Config(format!("PrefixKvCache {label} dtype {} != expected {}", tensor.dtype(), self.spec.dtype)));
        }
        let exp_4d = self.spec.layer_shape();
        if tensor.shape() == exp_4d { return Ok(tensor.clone()); }
        let exp_3d = [self.spec.kv_len, self.spec.num_kv_heads, self.spec.head_dim];
        if tensor.shape() == exp_3d { return tensor.unsqueeze(0); }
        Err(Error::Config(format!("PrefixKvCache {label} shape {:?} != expected {exp_4d:?} (or {exp_3d:?})", tensor.shape())))
    }
}

fn download_layer(ctx: &StepCtx, tensor: &Tensor, staging: &mut Tensor) -> Result<Vec<u8>> {
    if ctx.engine().is_cuda() {
        // Copy scratch views into our full persistent buffer on the compute stream. The
        // synchronous download can then read it directly without a temporary device allocation.
        copy_into(ctx, tensor, staging)?;
        ctx.check_cancelled()?;
        return ctx.to_host_bytes(staging);
    }
    if tensor.is_contiguous() { return ctx.to_host_bytes(tensor); }
    ctx.scope(|s| s.to_host_bytes(&tensor.contiguous(s)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuses_forged_sizes_and_insufficient_space_even_for_one_staged_layer() {
        let ctx = StepCtx::new(4096).with_vram_budget_bytes(32);
        let spec = PrefixKvCacheSpec::for_ctx(&ctx, 3, 4, 1, 2, DType::Bf16).unwrap();
        assert_eq!(spec.per_layer_bytes, 32);
        assert_eq!(PrefixKvCache::with_spec(&ctx, spec).unwrap().io_tensors().len(), 2);
        let forced = spec.with_placement(PrefixKvPlacement::GpuResident);
        assert!(PrefixKvCache::with_spec(&ctx, forced).unwrap_err().is_oom());
        let forged = PrefixKvCacheSpec { total_bytes: 1, ..forced };
        assert!(matches!(PrefixKvCache::with_spec(&ctx, forged), Err(Error::Config(_))));
        assert!(PrefixKvCache::auto(&ctx, 3, 5, 1, 2, DType::Bf16).unwrap_err().is_oom());
        assert!(PrefixKvCache::auto(&ctx, 3, usize::MAX, 8, 128, DType::F32).is_err());
    }

    #[test]
    fn resident_replay_tracks_bindings_and_dense_windows_while_offload_stages_every_layer() {
        use crate::v1::adapter::AttentionPolicy;
        use crate::v1::weights::WeightLoader;
        let mut ctx = StepCtx::new(4096)
            .with_cuda_graphs(true)
            .with_attn_policy(AttentionPolicy::auto().with_dense_windows(0, 1));
        let mut blocks = WeightLoader::synthetic(crate::QuantLane::Bf16, 42)
            .streamed_blocks(2, |i| format!("block_{i}"), |i, _| Ok(i)).unwrap();
        let input = ctx.alloc_persistent([2], DType::F32).unwrap();
        let replacement = ctx.alloc_persistent([2], DType::F32).unwrap();
        for budget in [24 * GIB, 6 * GIB] {
            let mut cache = PrefixKvCache::new(&ctx, 2, 1, 1, 1, DType::F32, budget).unwrap();
            assert!(cache.begin_cached_step(&mut ctx, 1, 6, &[&input]).is_err());
            for i in 0..2 {
                let kv = ctx.from_host_f32(&[i as f32], [1, 1, 1]).unwrap();
                cache.store_layer(&ctx, i, &kv, &kv).unwrap();
            }
            let mut calls = Vec::new();
            let before = ctx.telemetry().host_transfers;
            for step in 1..6 {
                let binding = if step < 4 { &input } else { &replacement };
                cache.begin_cached_step(&mut ctx, step, 6, &[binding]).unwrap();
                blocks.for_each_auto(&mut ctx, |c, i, _| {
                    cache.load_layer(c, i)?;
                    calls.push((step, i));
                    Ok(())
                }).unwrap();
            }
            let transfers = ctx.telemetry().host_transfers - before;
            if cache.placement() == PrefixKvPlacement::GpuResident {
                // Step 3 replays. Replacing a binding and entering a dense window each re-warm.
                assert_eq!(calls, [(1,0),(1,1),(2,0),(2,1),(4,0),(4,1),(5,0),(5,1)]);
                let stats = ctx.graph_stats().unwrap();
                assert_eq!((stats.captures, stats.replays, stats.invalidations), (2, 2, 4));
                assert_eq!(transfers, 0);
            } else {
                assert_eq!(calls.len(), 10);
                assert_eq!(transfers, 20);
                assert!(ctx.active_step_geom_hash().is_none());
            }
        }
    }

    #[test]
    fn cancellation_during_staging_aborts_reads_and_a_fresh_request_has_no_values() {
        use std::sync::atomic::Ordering;
        let ctx = StepCtx::new(4096);
        let allocate = || PrefixKvCache::auto(&ctx, 2, 1, 1, 1, DType::F32).unwrap();
        let mut cache = allocate();
        let kv = ctx.from_host_f32(&[1.0], [1, 1, 1]).unwrap();
        for i in 0..2 {
            cache.store_layer(&ctx, i, &kv, &kv).unwrap();
        }
        cache.load_layer(&ctx, 0).unwrap();
        let before = ctx.telemetry().host_transfers;
        ctx.cancel_token().store(true, Ordering::Relaxed);
        assert!(cache.load_layer(&ctx, 1).is_err());
        assert!(cache.store_layer(&ctx, 0, &kv, &kv).is_err());
        assert_eq!(ctx.telemetry().host_transfers, before);
        drop(cache);
        ctx.cancel_token().store(false, Ordering::Relaxed);
        let mut next = allocate();
        assert!(next.load_layer(&ctx, 0).is_err());
        let new = ctx.from_host_f32(&[2.0], [1, 1, 1]).unwrap();
        next.store_layer(&ctx, 0, &new, &new).unwrap();
        let (k, v) = next.load_layer(&ctx, 0).unwrap();
        assert_eq!(ctx.to_host_f32(k).unwrap(), [2.0]);
        assert_eq!(ctx.to_host_f32(v).unwrap(), [2.0]);
    }

    #[test]
    fn failed_second_upload_cannot_leave_a_mixed_staged_pair() {
        let ctx = StepCtx::new(4096);
        let mut cache = PrefixKvCache::new(&ctx, 2, 1, 1, 1, DType::F32, 6 * GIB).unwrap();
        for i in 0..2 {
            let k = ctx.from_host_f32(&[i as f32], [1, 1, 1]).unwrap();
            let v = ctx.from_host_f32(&[10.0 + i as f32], [1, 1, 1]).unwrap();
            cache.store_layer(&ctx, i, &k, &v).unwrap();
        }
        cache.load_layer(&ctx, 0).unwrap();
        // Let K overwrite the shared slot, then make V fail its byte-length check.
        let PrefixKvStorage::HostOffloaded { v_host, .. } = &mut cache.storage else {
            panic!("expected staging");
        };
        v_host[1].clear();
        assert!(cache.load_layer(&ctx, 1).is_err());
        let (k, v) = cache.load_layer(&ctx, 0).unwrap();
        assert_eq!(ctx.to_host_f32(k).unwrap(), [0.0]);
        assert_eq!(ctx.to_host_f32(v).unwrap(), [10.0]);
    }

    #[test]
    fn prefix_kv_cache_placement_policy_and_validation() {
        let low = PrefixKvCacheSpec::plan(32, 256, 8, 128, DType::Bf16, 6 * GIB).unwrap();
        assert_eq!((low.placement, low.per_layer_bytes, low.total_bytes), (PrefixKvPlacement::HostOffloaded, 2 * 256 * 8 * 128 * 2, 32 * 2 * 256 * 8 * 128 * 2));
        assert_eq!(PrefixKvCacheSpec::plan(32, 256, 8, 128, DType::Bf16, 24 * GIB).unwrap().placement, PrefixKvPlacement::GpuResident);
        assert_eq!(PrefixKvCacheSpec::plan(60, 16_384, 32, 128, DType::Bf16, 24 * GIB).unwrap().placement, PrefixKvPlacement::HostOffloaded);
        assert!(PrefixKvCacheSpec::plan(0, 8, 2, 16, DType::Bf16, 24 * GIB).is_err());
        assert!(PrefixKvCacheSpec::plan(2, 8, 0, 16, DType::Bf16, 24 * GIB).is_err());
        assert!(PrefixKvCacheSpec::plan(2, 8, 2, 0, DType::Bf16, 24 * GIB).is_err());
    }

    #[test]
    fn prefix_kv_cache_gpu_resident_and_host_offloaded_roundtrip_and_fixed_staging_va() {
        let mut ctx = StepCtx::new(64 * 1024);
        let (layers, kv_len, heads, hd) = (3usize, 4usize, 2usize, 4usize);
        let mk = |l: usize, b: f32| (0..kv_len * heads * hd).map(|i| (l as f32) * 10.0 + (i as f32) * 0.25 + b).collect::<Vec<_>>();

        // 1. GpuResident (BF16): bit-exact roundtrip + io_tensors covers all 2 * layers buffers.
        let mut gpu = PrefixKvCache::new(&ctx, layers, kv_len, heads, hd, DType::Bf16, 24 * GIB).unwrap();
        assert_eq!((gpu.placement(), gpu.io_tensors().len()), (PrefixKvPlacement::GpuResident, 2 * layers));
        assert!(gpu.load_layer(&ctx, 0).is_err());
        let (mut ek, mut ev) = (Vec::new(), Vec::new());
        for l in 0..layers {
            let k = ctx.from_host_f32_as_bf16(&mk(l, 0.5), [1, kv_len, heads, hd]).unwrap();
            let v = ctx.from_host_f32_as_bf16(&mk(l, -1.25), [kv_len, heads, hd]).unwrap();
            ek.push(ctx.to_host_bytes(&k).unwrap());
            ev.push(ctx.to_host_bytes(&v).unwrap());
            gpu.store_layer(&ctx, l, &k, &v).unwrap();
            assert!(gpu.is_layer_populated(l));
        }
        for l in 0..layers {
            let (ko, vo) = gpu.load_layer(&ctx, l).unwrap();
            assert_eq!((ko.shape(), ctx.to_host_bytes(ko).unwrap(), ctx.to_host_bytes(vo).unwrap()), ([1, kv_len, heads, hd].as_slice(), ek[l].clone(), ev[l].clone()));
        }

        // 2. HostOffloaded (F32): bit-exact roundtrip + identical fixed staging VA across layers.
        let mut host = PrefixKvCache::new(&ctx, layers, kv_len, heads, hd, DType::F32, 6 * GIB).unwrap();
        assert_eq!((host.placement(), host.io_tensors().len()), (PrefixKvPlacement::HostOffloaded, 2));
        let (va_k, va_v) = (host.io_tensors()[0].storage_va_fingerprint(), host.io_tensors()[1].storage_va_fingerprint());
        let sig_before = ctx.begin_step_with("cached", &host.io_tensors());
        let (mut ekf, mut evf) = (Vec::new(), Vec::new());
        for l in 0..layers {
            let (kv, vv) = (mk(l, 1.5), mk(l, -3.75));
            let k = ctx.from_host_f32(&kv, [1, kv_len, heads, hd]).unwrap();
            let v = ctx.from_host_f32(&vv, [1, kv_len, heads, hd]).unwrap();
            ekf.push(kv);
            evf.push(vv);
            host.store_layer(&ctx, l, &k, &v).unwrap();
        }
        for l in [0, 1, 2, 0] {
            let (ko, vo) = host.load_layer(&ctx, l).unwrap();
            assert_eq!((ko.storage_va_fingerprint(), vo.storage_va_fingerprint()), (va_k, va_v));
            assert_eq!((ctx.to_host_f32(ko).unwrap(), ctx.to_host_f32(vo).unwrap()), (ekf[l].clone(), evf[l].clone()));
        }
        assert_eq!(sig_before, ctx.begin_step_with("cached", &host.io_tensors()));

        // Validation checks.
        let bad = ctx.alloc_persistent([1, kv_len, heads, hd], DType::Bf16).unwrap();
        assert!(host.store_layer(&ctx, 0, &bad, &bad).is_err() && host.load_layer(&ctx, layers).is_err());
    }
}
