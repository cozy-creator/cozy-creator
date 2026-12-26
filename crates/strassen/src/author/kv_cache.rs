//! Request-branded KV cache authoring handle (`strassen::KvCache`, `cr-577`).
//!
//! Serves both:
//! - **Diffusion clean-condition KV caching** (`qwen-image-2`, whose references never attend to
//!   the picture): step 0 writes `(K_cond, V_cond)` per layer; steps 1..N overlap
//!   `prefetch_layer(l + 1)` with `read_layer(l)` + `ops.sdpa_with_kv_prefix(...)`.
//! - **Autoregressive LLMs / VLMs** (`qwen-lm`, `strassen-model`): prefill & decode write/append
//!   layered `(K, V)` with Tier 0 `DeviceDirect` zero-copy residency when VRAM fits and seamless
//!   Tier 1 (`PinnedHost`) spillover under tight VRAM caps.
//!
//! Strictly `#![forbid(unsafe_code)]`, invariant in `'r`, NOT `Clone`, and RAII-reclaimed on
//! [`Drop`] (including on error or panic unwind).

#![forbid(unsafe_code)]

use std::marker::PhantomData;
use std::sync::{Arc, Mutex};

use crate::author::facade::{SharedHost, Tensor};
use crate::author::net::{AuthorError, AuthorResult};

pub use crate::exec::kv_cache::{
    KvCacheConfig, KvCacheStats, KvLayerInfo, KvResidencyPolicy, KvScaleGranularity,
    KvStorageDType, KvTier,
};

use crate::author::facade::RoomBeside;

type Brand<'a> = PhantomData<fn(&'a ()) -> &'a ()>;

/// From RAM, one layer is read while the next is on its way.
const LAYERS_ON_THEIR_WAY: u64 = 2;

/// What a cache needs beside a model's steps ([`crate::author::Request::place_kv_cache`]), in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvCacheNeeds {
    pub layers: usize,
    /// Each layer, as it is stored.
    pub layer: u64,
    /// On the card in a step that reads the cache, wherever its layers lie.
    pub beside: u64,
    /// Whether the cache saves more than it costs to load the model's blocks again in every step, where they can't stay beside it.
    pub outweighs_loading: bool,
    /// Whether the cache pays only on the card, as for a few steps, which don't make up for the RAM that has to be pinned.
    pub only_on_card: bool,
}

impl KvCacheNeeds {
    pub(crate) fn all(&self) -> u64 {
        self.layers as u64 * self.layer
    }

    /// Whether there is a cache depends only on how large card and RAM are, as it can change what the model makes. Where it lies doesn't
    /// change it, so that depends on what is free now.
    pub(crate) fn place(&self, room: RoomBeside) -> Option<KvResidencyPolicy> {
        let blocks_stay = room.on_card >= self.beside + LAYERS_ON_THEIR_WAY * self.layer;
        let from_ram = !self.only_on_card && room.in_ram >= self.all() && (blocks_stay || self.outweighs_loading);
        let whole = self.beside + self.all();
        if room.on_card >= whole && (room.now >= whole || !from_ram) {
            return Some(KvResidencyPolicy::ForceVram);
        }
        from_ram.then_some(KvResidencyPolicy::ForceHost)
    }
}

/// Request-scoped layered KV cache, on the card and in pinned host RAM.
///
/// Created via [`crate::author::Request::create_kv_cache`]. Intentionally NOT `Clone` and
/// invariant in `'r` so handles cannot escape the owning request or accept tensors from another
/// request. Dropping [`KvCache<'r>`] immediately frees all Tier 0 VRAM handles and Tier 1
/// `varena::PinnedHostBudget` reservations.
pub struct KvCache<'r> {
    host: SharedHost<'r>,
    request_id: u64,
    request_nonce: u64,
    cache_id: u64,
    config: KvCacheConfig,
    tensor_drop_queue: Arc<Mutex<Vec<u64>>>,
    kv_drop_queue: Arc<Mutex<Vec<u64>>>,
    _brand: Brand<'r>,
}

impl std::fmt::Debug for KvCache<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KvCache")
            .field("request_id", &self.request_id)
            .field("cache_id", &self.cache_id)
            .field("num_layers", &self.config.num_layers)
            .field("storage_dtype", &self.config.storage_dtype)
            .field("policy", &self.config.policy)
            .finish()
    }
}

impl<'r> KvCache<'r> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        host: SharedHost<'r>,
        request_id: u64,
        request_nonce: u64,
        cache_id: u64,
        config: KvCacheConfig,
        tensor_drop_queue: Arc<Mutex<Vec<u64>>>,
        kv_drop_queue: Arc<Mutex<Vec<u64>>>,
    ) -> Self {
        Self {
            host,
            request_id,
            request_nonce,
            cache_id,
            config,
            tensor_drop_queue,
            kv_drop_queue,
            _brand: PhantomData,
        }
    }

    /// Number of configured transformer layers (`0..num_layers`).
    #[inline]
    pub fn num_layers(&self) -> usize {
        self.config.num_layers
    }

    /// Immutable configuration of this KV cache.
    #[inline]
    pub fn config(&self) -> &KvCacheConfig {
        &self.config
    }

    fn check_tensor(&self, op: &str, t: &Tensor<'r>) -> AuthorResult<()> {
        if t.request_nonce() != self.request_nonce || t.request_id() != self.request_id {
            return Err(AuthorError::InvalidOp {
                op: op.into(),
                detail: "tensor handle belongs to a different request".into(),
            });
        }
        Ok(())
    }

    /// Write (or overwrite) the cached `(k, v)` tensors for `layer`.
    ///
    /// Returns the physical [`KvTier`] where `layer` was placed. If neither card nor RAM has room for it, that's an error
    /// [`AuthorError::is_oom`] knows, and the layers written before stay: the model computes this one anew when it needs it.
    pub fn write_layer(
        &mut self,
        layer: usize,
        k: &Tensor<'r>,
        v: &Tensor<'r>,
    ) -> AuthorResult<KvTier> {
        self.check_tensor("KvCache::write_layer(k)", k)?;
        self.check_tensor("KvCache::write_layer(v)", v)?;
        let mut h = self.host.borrow_mut();
        if h.is_cancelled() {
            return Err(AuthorError::Cancelled);
        }
        h.kv_cache_write_layer(self.cache_id, layer, k.handle_id(), v.handle_id())
    }

    /// Append `(k_new, v_new)` along `seq_axis` (typically `1` for `[B, S, H_kv, D]`) onto
    /// `layer`'s cached `(K, V)`, or initialize `layer` if empty.
    ///
    /// Returns the physical [`KvTier`] where the updated layer now resides.
    pub fn append_layer(
        &mut self,
        layer: usize,
        k_new: &Tensor<'r>,
        v_new: &Tensor<'r>,
        seq_axis: usize,
    ) -> AuthorResult<KvTier> {
        self.check_tensor("KvCache::append_layer(k)", k_new)?;
        self.check_tensor("KvCache::append_layer(v)", v_new)?;
        let mut h = self.host.borrow_mut();
        if h.is_cancelled() {
            return Err(AuthorError::Cancelled);
        }
        h.kv_cache_append_layer(
            self.cache_id,
            layer,
            k_new.handle_id(),
            v_new.handle_id(),
            seq_axis,
        )
    }

    /// Asynchronously prefetch `layer` into the next rotating VRAM staging slot (overlapped on
    /// `copy_stream` on CUDA).
    ///
    /// Call `kv.prefetch_layer(layer + 1)` while `compute_stream` executes `layer`.
    pub fn prefetch_layer(&mut self, layer: usize) -> AuthorResult<()> {
        let mut h = self.host.borrow_mut();
        if h.is_cancelled() {
            return Err(AuthorError::Cancelled);
        }
        h.kv_cache_prefetch_layer(self.cache_id, layer)
    }

    /// Read `(k, v)` for `layer` as request-branded device-resident [`Tensor<'r>`] handles ready
    /// to pass into `req.compute(...)` and [`crate::author::Ops::sdpa_with_kv_prefix`].
    pub fn read_layer(&mut self, layer: usize) -> AuthorResult<(Tensor<'r>, Tensor<'r>)> {
        let (k_rec, v_rec) = {
            let mut h = self.host.borrow_mut();
            if h.is_cancelled() {
                return Err(AuthorError::Cancelled);
            }
            h.kv_cache_read_layer(self.cache_id, layer)?
        };
        let k = Tensor::from_handle_record(
            k_rec,
            self.request_id,
            self.request_nonce,
            Arc::clone(&self.tensor_drop_queue),
            None,
        );
        let v = Tensor::from_handle_record(
            v_rec,
            self.request_id,
            self.request_nonce,
            Arc::clone(&self.tensor_drop_queue),
            None,
        );
        Ok((k, v))
    }

    /// Clear `layer` immediately, releasing its VRAM or pinned host RAM.
    pub fn clear_layer(&mut self, layer: usize) -> AuthorResult<()> {
        self.host
            .borrow_mut()
            .kv_cache_clear_layer(self.cache_id, layer)
    }

    /// Clear all layers immediately, releasing all VRAM and pinned host RAM.
    pub fn clear(&mut self) -> AuthorResult<()> {
        self.host.borrow_mut().kv_cache_clear(self.cache_id)
    }

    /// Inspect metadata (`KvTier`, stored/logical bytes, `TensorDesc`s, `device_direct_eligible`)
    /// for `layer`, or `None` if unpopulated.
    pub fn layer_info(&self, layer: usize) -> AuthorResult<Option<KvLayerInfo>> {
        self.host.borrow().kv_cache_layer_info(self.cache_id, layer)
    }

    /// Current residency tier of `layer`, or `None` if unpopulated.
    pub fn layer_tier(&self, layer: usize) -> AuthorResult<Option<KvTier>> {
        Ok(self.layer_info(layer)?.map(|i| i.tier))
    }

    /// Aggregate occupancy, prefetch hit/miss, and transfer telemetry.
    pub fn stats(&self) -> AuthorResult<KvCacheStats> {
        self.host.borrow().kv_cache_stats(self.cache_id)
    }
}

impl Drop for KvCache<'_> {
    fn drop(&mut self) {
        // Eagerly destroy the cache on Drop so host/VRAM budgets are reclaimed immediately (including
        // during panic unwind!). Fall back to the deferred queue only if the host RefCell is currently borrowed.
        if let Ok(mut h) = self.host.try_borrow_mut() {
            h.destroy_kv_cache(self.cache_id);
        } else if let Ok(mut q) = self.kv_drop_queue.lock() {
            q.push(self.cache_id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::author::facade::{SessionRequestHost, with_request};
    use crate::author::host_tensor::HostTensor;
    use crate::author::ops::{Attn, Causal};
    use crate::author::pending::block_on;
    use crate::author::pipeline::{OperationId, RequestSpec};
    use crate::author::session::AuthorSession;
    use crate::engine::Engine;
    use crate::exec::HardwareBudget;
    use crate::exec::graph::{DType, TensorDesc};
    use crate::kernels::SmArch;

    fn make_session(host_budget_limit: usize) -> (AuthorSession, Arc<varena::PinnedHostBudget>) {
        let budget = varena::PinnedHostBudget::with_limit(host_budget_limit);
        let spec = RequestSpec::new(
            1,
            OperationId::new("test", "kv_cache"),
            HardwareBudget {
                usable_vram_bytes: 64 * 1024 * 1024,
                vram_cap_bytes: None,
                pcie_h2d_gbps: 25.0,
                steps: 1,
                block_compute_ms_hint: 1.0,
            },
        );
        let mut session = AuthorSession::new(Engine::cpu(SmArch::Sm120), spec);
        session
            .backend_mut()
            .set_host_ram_tier_budget(Arc::clone(&budget));
        (session, budget)
    }

    #[test]
    fn a_cache_lies_on_the_card_if_it_can_and_the_same_model_always_has_one_or_never() {
        use KvResidencyPolicy::{ForceHost, ForceVram};
        let short = KvCacheNeeds { layers: 50, layer: 2, beside: 10, outweighs_loading: false, only_on_card: false };
        let place = |on_card, now, in_ram| short.place(RoomBeside { on_card, now, in_ram });
        assert_eq!(place(110, 110, 100), Some(ForceVram));
        assert_eq!(place(110, 109, 100), Some(ForceHost), "another program holds some of the card");
        assert_eq!(place(110, 0, 99), Some(ForceVram), "too little RAM: the card has to make room");
        assert_eq!(place(109, 109, 100), Some(ForceHost));
        assert_eq!(place(14, 0, 100), Some(ForceHost));
        assert_eq!(place(109, 109, 99), None);
        assert_eq!(place(13, 13, 100), None, "a block would have to leave the card");
        let long = KvCacheNeeds { outweighs_loading: true, ..short };
        assert_eq!(long.place(RoomBeside { on_card: 0, now: 0, in_ram: 100 }), Some(ForceHost));
        assert_eq!(long.place(RoomBeside { on_card: 0, now: 0, in_ram: 99 }), None);
        let few_steps = KvCacheNeeds { only_on_card: true, ..short };
        for now in 0..=110 {
            assert_eq!(few_steps.place(RoomBeside { on_card: 110, now, in_ram: 100 }), Some(ForceVram), "{now} are free: the card makes room");
            assert_eq!(few_steps.place(RoomBeside { on_card: 109, now, in_ram: 100 }), None, "{now} are free: too large for the card");
        }
        for (on_card, in_ram) in [(110, 100), (110, 99), (109, 100), (109, 99), (14, 100), (13, 100)] {
            let always = place(on_card, on_card, in_ram).is_some();
            assert!((0..=on_card).all(|now| place(on_card, now, in_ram).is_some() == always), "{on_card}, {in_ram}");
        }
    }

    fn det_bf16_host_tensor(shape: &[usize], seed: usize) -> HostTensor {
        let numel: usize = shape.iter().product();
        let vals: Vec<f32> = (0..numel)
            .map(|i| (((i * 41 + seed * 137 + 19) % 101) as f32 - 50.0) * 0.04)
            .collect();
        let bytes = crate::author::pipeline::encode_f32_slice(&vals, DType::Bf16).unwrap();
        HostTensor::from_raw(TensorDesc::contiguous(shape.to_vec(), DType::Bf16), bytes).unwrap()
    }

    #[test]
    fn dit_clean_condition_kv_prefix_matches_joint_sdpa_on_the_card_and_in_ram() {
        let cases = [
            (KvResidencyPolicy::ForceVram, KvStorageDType::Bf16, 1e-4_f32),
            (KvResidencyPolicy::ForceHost, KvStorageDType::Bf16, 1e-4_f32),
            (KvResidencyPolicy::ForceHost, KvStorageDType::Fp8E4m3, 0.08_f32),
        ];

        let heads = 2usize;
        let hd = 8usize;
        let s_cond = 6usize;
        let s_tgt = 4usize;

        for (policy, storage_dtype, tol) in cases {
            let (mut session, budget) = make_session(4 * 1024 * 1024);
            let mut host = SessionRequestHost::new(&mut session);

            let (cached_out, joint_out, stats) = with_request(&mut host, |req| -> AuthorResult<_> {
                let q_t = block_on(req.import(det_bf16_host_tensor(&[1, s_tgt, heads, hd], 1)))?;
                let k_c = block_on(req.import(det_bf16_host_tensor(&[1, s_cond, heads, hd], 2)))?;
                let v_c = block_on(req.import(det_bf16_host_tensor(&[1, s_cond, heads, hd], 3)))?;
                let k_t = block_on(req.import(det_bf16_host_tensor(&[1, s_tgt, heads, hd], 4)))?;
                let v_t = block_on(req.import(det_bf16_host_tensor(&[1, s_tgt, heads, hd], 5)))?;

                let cfg = KvCacheConfig::new(2)
                    .with_storage_dtype(storage_dtype)
                    .with_policy(policy);
                let mut kv = req.create_kv_cache(cfg)?;

                // Step 0: write clean condition K/V for layers 0 and 1.
                kv.write_layer(0, &k_c, &v_c)?;
                kv.write_layer(1, &k_c, &v_c)?;

                // Step 1: prefetch layer 0, then overlap prefetch(1) while executing layer 0!
                kv.prefetch_layer(0)?;
                kv.prefetch_layer(1)?;
                let (k_cached, v_cached) = kv.read_layer(0)?;

                let out_cached = block_on(req.compute(
                    &(&q_t, &k_cached, &v_cached, &k_t, &v_t),
                    |ops, (q, kc, vc, kt, vt)| {
                        let attn = Attn::new(heads, heads, hd);
                        ops.sdpa_with_kv_prefix(q, Some((kc, vc)), (kt, vt), &attn)
                    },
                ))?;

                let out_joint = block_on(req.compute(
                    &(&q_t, &k_c, &v_c, &k_t, &v_t),
                    |ops, (q, kc, vc, kt, vt)| {
                        let attn = Attn::new(heads, heads, hd);
                        let k_all = ops.concat(&[kc, kt], 1)?;
                        let v_all = ops.concat(&[vc, vt], 1)?;
                        ops.attention(q, &[(k_all, v_all)], &attn)
                    },
                ))?;

                let c_host = block_on(req.readback(&out_cached))?;
                let j_host = block_on(req.readback(&out_joint))?;
                let st = kv.stats()?;
                drop(kv);
                Ok((c_host.to_f32()?, j_host.to_f32()?, st))
            })
            .expect("DiT KV prefix SDPA run must succeed");

            let max_diff = cached_out
                .iter()
                .zip(joint_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff <= tol,
                "policy={policy:?} storage={storage_dtype:?}: max_diff={max_diff} > tol={tol}"
            );
            if policy != KvResidencyPolicy::ForceVram {
                assert_eq!(stats.prefetch_hits, 1, "layer 0 prefetch must hit");
                assert_eq!(stats.prefetch_misses, 0);
            }
            // Drop of KvCache released all host budget.
            assert_eq!(budget.used_bytes(), 0);
        }
    }

    /// One step of a model that computes a graph for each of its `layers`, as Qwen-Image 2.1 where the card is small. Other programs
    /// need RAM while it computes layer `asked`.
    fn step<'r>(
        req: &mut crate::author::Request<'r>,
        kv: &mut KvCache<'r>,
        x: &Tensor<'r>,
        layers: usize,
        asked: Option<(usize, &varena::PinnedHostBudget)>,
    ) -> AuthorResult<()> {
        for layer in 0..layers {
            let (k, v) = kv.read_layer(layer)?;
            if let Some((_, ram)) = asked.filter(|(at, _)| *at == layer) {
                ram.owe(1, 1);
            }
            block_on(req.compute(&(x, &k, &v), |ops, (x, k, v)| {
                ops.sdpa_with_kv_prefix(x, Some((k, v)), (x, x), &Attn::new(2, 2, 8))
            }))?;
        }
        Ok(())
    }

    #[test]
    fn a_step_block_by_block_gives_ram_back_within_it() {
        let (mut session, budget) = make_session(4 << 20);
        with_request(&mut SessionRequestHost::new(&mut session), |req| -> AuthorResult<()> {
            let [x, k, v] = [1, 2, 3].map(|seed| block_on(req.import(det_bf16_host_tensor(&[1, 6, 2, 8], seed))).unwrap());
            let mut kv = req.create_kv_cache(KvCacheConfig::new(8).with_policy(KvResidencyPolicy::ForceHost))?;
            for layer in 0..8 {
                kv.write_layer(layer, &k, &v)?;
            }
            step(req, &mut kv, &x, 8, None)?;
            let short = step(req, &mut kv, &x, 8, Some((3, &budget))).unwrap_err();
            assert!(short.is_oom(), "{short}");
            assert_eq!((kv.stats()?.host_layers, kv.layer_tier(7)?, budget.owed_bytes()), (7, None, (0, 0)));
            step(req, &mut kv, &x, 7, None)
        })
        .unwrap();
    }

    #[test]
    fn llm_incremental_append_and_causal_sdpa_prefix_match_full_causal_sdpa() {
        let (mut session, _budget) = make_session(4 * 1024 * 1024);
        let mut host = SessionRequestHost::new(&mut session);

        let heads = 2usize;
        let hd = 8usize;

        let (inc_out, full_out) = with_request(&mut host, |req| -> AuthorResult<_> {
            let k0 = block_on(req.import(det_bf16_host_tensor(&[1, 3, heads, hd], 10)))?;
            let v0 = block_on(req.import(det_bf16_host_tensor(&[1, 3, heads, hd], 11)))?;
            let k1 = block_on(req.import(det_bf16_host_tensor(&[1, 2, heads, hd], 12)))?;
            let v1 = block_on(req.import(det_bf16_host_tensor(&[1, 2, heads, hd], 13)))?;
            let q2 = block_on(req.import(det_bf16_host_tensor(&[1, 1, heads, hd], 14)))?;
            let k2 = block_on(req.import(det_bf16_host_tensor(&[1, 1, heads, hd], 15)))?;
            let v2 = block_on(req.import(det_bf16_host_tensor(&[1, 1, heads, hd], 16)))?;

            let mut kv = req.create_kv_cache(
                KvCacheConfig::new(1).with_policy(KvResidencyPolicy::ForceHost),
            )?;
            kv.append_layer(0, &k0, &v0, 1)?;
            kv.append_layer(0, &k1, &v1, 1)?;
            let (k_pref, v_pref) = kv.read_layer(0)?;
            assert_eq!(k_pref.shape(), &[1, 5, heads, hd]);

            let out_inc = block_on(req.compute(
                &(&q2, &k_pref, &v_pref, &k2, &v2),
                |ops, (q, kp, vp, kl, vl)| {
                    let mut causal_attn = Attn::new(heads, heads, hd);
                    causal_attn.causal = Causal::BottomRight;
                    ops.sdpa_with_kv_prefix(q, Some((kp, vp)), (kl, vl), &causal_attn)
                },
            ))?;

            let out_full = block_on(req.compute(
                &(&q2, &k0, &v0, &k1, &v1, &k2, &v2),
                |ops, (q, k0, v0, k1, v1, k2, v2)| {
                    let mut causal_attn = Attn::new(heads, heads, hd);
                    causal_attn.causal = Causal::BottomRight;
                    let k_all = ops.concat(&[k0, k1, k2], 1)?;
                    let v_all = ops.concat(&[v0, v1, v2], 1)?;
                    ops.attention(q, &[(k_all, v_all)], &causal_attn)
                },
            ))?;

            Ok((
                block_on(req.readback(&out_inc))?.to_f32()?,
                block_on(req.readback(&out_full))?.to_f32()?,
            ))
        })
        .expect("LLM incremental append + causal SDPA must succeed");

        let max_diff = inc_out
            .iter()
            .zip(full_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff < 1e-4, "causal prefix SDPA mismatch: {max_diff}");
    }
}
