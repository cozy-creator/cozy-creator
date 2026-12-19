//! Generic warm DiT/UNet [`ModelSession`] (`WarmDitSession<M, V, RK>`), monotonic session IDs,
//! and Tier-2 VMM plan suspension guards (`VmmSuspendable` / `VmmPlanSuspendGuard`, `cr-402`).
//!
//! Replaces 15× copy-pasted `NEXT_SESSION_INSTANCE_ID` atomics, 24× hand-written `impl
//! ModelSession` blocks, and repeated `suspend_vmm_plans`/`resume_vmm_plans` yield closures while
//! enforcing GPU resource drop-order safety by construction.

#![forbid(unsafe_code)]

use std::any::Any;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use strassen::adapter::LoraSet;
use strassen::graph_cache::GraphCache;
use strassen::{Engine, StepGraph};

use crate::denoise::SlotPool;
use crate::error::Result;
use crate::plugin::ModelSession;

const DEFAULT_GRAPH_CACHE_CAPACITY: usize = 16;
const DEFAULT_MAX_AUX_CACHE_ENTRIES: usize = 8;

static NEXT_SESSION_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

/// Allocate a process-unique, monotonically increasing non-zero session instance ID suitable for
/// [`strassen::graph_cache::GraphKey::model_instance_id`].
#[inline]
pub fn next_session_instance_id() -> u64 {
    NEXT_SESSION_INSTANCE_ID.fetch_add(1, Ordering::Relaxed)
}

// ============================================================================
// VmmSuspendable & VmmPlanSuspendGuard (Tier-2 Preemption RAII)
// ============================================================================

/// Transformer / model weight container that supports suspending and resuming VMM prefetch /
/// streaming plans across Tier-2 [`strassen::StepYieldGate`] yields or heavy single-stage peaks
/// (such as large-frame VAE decoding).
pub trait VmmSuspendable {
    /// Suspend active VMM streaming plans before reclaiming VRAM weight pages.
    fn suspend_vmm_plans(&mut self);

    /// Resume VMM streaming plans after VRAM is available again, optionally re-activating eager
    /// prefetch plans (`allow_activate`).
    fn resume_vmm_plans(
        &mut self,
        loras: &Arc<LoraSet>,
        allow_activate: bool,
    ) -> strassen::Result<()>;
}

/// RAII guard that suspends VMM streaming plans on construction and guarantees resumption on drop
/// (or via explicit [`Self::resume`] to propagate errors cleanly).
pub struct VmmPlanSuspendGuard<'a, T: VmmSuspendable + ?Sized> {
    target: &'a mut T,
    loras: Arc<LoraSet>,
    allow_activate: bool,
    resumed: bool,
}

impl<'a, T: VmmSuspendable + ?Sized> VmmPlanSuspendGuard<'a, T> {
    /// Suspend `target`'s VMM plans immediately and return a guard that resumes them on exit.
    pub fn suspend(target: &'a mut T, loras: Arc<LoraSet>, allow_activate: bool) -> Self {
        target.suspend_vmm_plans();
        Self {
            target,
            loras,
            allow_activate,
            resumed: false,
        }
    }

    /// Synchronize `engine`, suspend `target`'s VMM plans, reclaim `engine`'s resident VMM weight
    /// pages, and return `(guard, reclaimed_bytes)`.
    pub fn suspend_and_reclaim(
        target: &'a mut T,
        engine: &Engine,
        loras: Arc<LoraSet>,
        allow_activate: bool,
    ) -> strassen::Result<(Self, u64)> {
        engine.sync_compute()?;
        target.suspend_vmm_plans();
        let reclaimed = engine.reclaim_own_vmm_weights() as u64;
        Ok((
            Self {
                target,
                loras,
                allow_activate,
                resumed: false,
            },
            reclaimed,
        ))
    }

    /// Update whether resumption should activate VMM prefetch plans.
    #[inline]
    pub fn set_allow_activate(&mut self, allow_activate: bool) {
        self.allow_activate = allow_activate;
    }

    /// Explicitly resume VMM plans now, surfacing any Strassen error cleanly.
    pub fn resume(mut self) -> strassen::Result<()> {
        self.resumed = true;
        self.target
            .resume_vmm_plans(&self.loras, self.allow_activate)
    }
}

impl<T: VmmSuspendable + ?Sized> Drop for VmmPlanSuspendGuard<'_, T> {
    fn drop(&mut self) {
        if !self.resumed {
            self.resumed = true;
            let _ = self
                .target
                .resume_vmm_plans(&self.loras, self.allow_activate);
        }
    }
}

// ============================================================================
// WarmDitSession<M, V, RK>
// ============================================================================

/// Generic warm GPU/CPU [`ModelSession`] for DiT / UNet plugins with strict GPU drop ordering.
///
/// Type parameters:
/// - `M`: Primary resident model / transformer / UNet weights.
/// - `V`: Optional companion VAE or secondary stage handle (defaults to `()`).
/// - `RK`: Cache key type for auxiliary geometry caches such as persistent RoPE tables (defaults
///   to `()`).
///
/// # Drop Order Invariant (Safety-Critical)
/// Rust executes [`Drop::drop`] first and then drops struct fields strictly in declaration order:
/// 1. `step_graph`, `graph_cache`, `slots`, and `aux_caches` (CUDA graphs, persistent fixed-VA
///    tensor slots, and cached RoPE / conditioning tensors) are destroyed FIRST while `model`,
///    `vae`, and `engine` are still alive.
/// 2. `model` and `vae` (weight buffers & VMM weight regions) drop SECOND.
/// 3. `extra_engines` and `engine` (GPU contexts & `varena` allocators) drop LAST.
pub struct WarmDitSession<M, V = (), RK = ()>
where
    M: Send + 'static,
    V: Send + 'static,
    RK: Send + 'static,
{
    // 1. Graphs, caches, and persistent tensor slots MUST drop FIRST.
    pub step_graph: StepGraph,
    pub graph_cache: GraphCache<()>,
    pub slots: SlotPool,
    aux_caches: Vec<(RK, Box<dyn Any + Send>)>,

    // 2. Resident model weights & companion VAE drop SECOND.
    pub model: M,
    pub vae: Option<V>,

    // Non-GPU state & configuration.
    pub loras: Arc<LoraSet>,
    pub lora_epoch: u64,
    pub instance_id: u64,
    pub use_graphs: bool,
    handles_own_adapters: bool,
    drop_vae_on_release_scratch: bool,
    max_aux_cache_entries: usize,

    // 3. Engines MUST drop LAST.
    extra_engines: Vec<Arc<Engine>>,
    pub engine: Arc<Engine>,
}

impl<M, V, RK> WarmDitSession<M, V, RK>
where
    M: Send + 'static,
    V: Send + 'static,
    RK: Send + 'static,
{
    /// Construct a new [`WarmDitSession`] with a process-unique [`Self::instance_id`].
    pub fn new(engine: Arc<Engine>, model: M, use_graphs: bool) -> Self {
        let cuda_graphs = use_graphs && engine.is_cuda();
        Self {
            step_graph: StepGraph::new(cuda_graphs),
            graph_cache: GraphCache::new(DEFAULT_GRAPH_CACHE_CAPACITY),
            slots: SlotPool::new(),
            aux_caches: Vec::new(),
            model,
            vae: None,
            loras: LoraSet::empty_arc(),
            lora_epoch: 0,
            instance_id: next_session_instance_id(),
            use_graphs,
            handles_own_adapters: false,
            drop_vae_on_release_scratch: false,
            max_aux_cache_entries: DEFAULT_MAX_AUX_CACHE_ENTRIES,
            extra_engines: Vec::new(),
            engine,
        }
    }

    /// Attach a companion VAE handle (on the same engine).
    pub fn with_vae(mut self, vae: V) -> Self {
        self.vae = Some(vae);
        self
    }

    /// Attach a companion VAE handle together with an optional separate VAE [`Engine`].
    pub fn with_vae_and_engine(mut self, vae: V, vae_engine: Option<Arc<Engine>>) -> Self {
        self.vae = Some(vae);
        if let Some(eng) = vae_engine {
            self.register_extra_engine(eng);
        }
        self
    }

    /// Override the bounded LRU capacity of [`Self::graph_cache`].
    pub fn with_graph_cache_capacity(mut self, capacity: usize) -> Self {
        self.graph_cache = GraphCache::new(capacity.max(1));
        self
    }

    /// Override the bounded capacity of auxiliary geometry caches (default: `8`).
    pub fn with_max_aux_cache_entries(mut self, max_entries: usize) -> Self {
        self.max_aux_cache_entries = max_entries.max(1);
        self
    }

    /// Mark whether this session manages specialized adapter stacks internally
    /// ([`ModelSession::handles_own_adapters`]).
    pub fn with_handles_own_adapters(mut self, handles_own: bool) -> Self {
        self.handles_own_adapters = handles_own;
        self
    }

    /// Control whether [`ModelSession::release_scratch`] drops `self.vae` (useful when `V` is a
    /// borrowed shared-VAE handle that should detach on scratch release).
    pub fn with_drop_vae_on_release_scratch(mut self, drop_vae: bool) -> Self {
        self.drop_vae_on_release_scratch = drop_vae;
        self
    }

    /// Replace or clear the companion VAE handle and optionally register its separate [`Engine`].
    pub fn set_vae(&mut self, vae: Option<V>, vae_engine: Option<Arc<Engine>>) {
        self.vae = vae;
        if let Some(eng) = vae_engine {
            self.register_extra_engine(eng);
        }
    }

    /// Register an additional [`Engine`] owned/referenced by this session (deduplicated by `Arc`
    /// identity against both `self.engine` and existing `extra_engines`).
    pub fn register_extra_engine(&mut self, engine: Arc<Engine>) {
        if Arc::ptr_eq(&self.engine, &engine)
            || self.extra_engines.iter().any(|e| Arc::ptr_eq(e, &engine))
        {
            return;
        }
        self.extra_engines.push(engine);
    }

    /// Synchronize compute and destroy/clear all captured step graphs and graph-cache entries.
    pub fn invalidate_graphs(&mut self) {
        let _ = self.engine.sync_compute();
        self.step_graph.clear_and_destroy(&self.engine);
        self.step_graph = StepGraph::new(self.use_graphs && self.engine.is_cuda());
        self.graph_cache.clear();
    }

    /// Update active runtime LoRAs in-place, bumping [`Self::lora_epoch`] and invalidating CUDA
    /// graphs ONLY when the adapter stack actually changed. Returns `true` if changed.
    pub fn apply_loras(&mut self, loras: Arc<LoraSet>) -> bool {
        let unchanged = Arc::ptr_eq(&self.loras, &loras)
            || (self.loras.is_empty() && loras.is_empty())
            || self.loras.fingerprint() == loras.fingerprint();
        self.loras = loras;
        if !unchanged {
            self.lora_epoch = self.lora_epoch.wrapping_add(1);
            self.invalidate_graphs();
            true
        } else {
            false
        }
    }

    /// Resolve effective runtime LoRAs for an invocation: prefer non-empty `ctx_loras`, else fall
    /// back to the session's resident [`Self::loras`].
    #[inline]
    pub fn effective_loras(&self, ctx_loras: &Arc<LoraSet>) -> Arc<LoraSet> {
        if ctx_loras.is_empty() {
            Arc::clone(&self.loras)
        } else {
            Arc::clone(ctx_loras)
        }
    }

    /// Move the persistent fixed-VA [`SlotPool`] out of the session for a denoise loop.
    #[inline]
    pub fn take_slots(&mut self) -> SlotPool {
        std::mem::take(&mut self.slots)
    }

    /// Return a persistent fixed-VA [`SlotPool`] to the session for warm Step-0 replay reuse.
    #[inline]
    pub fn restore_slots(&mut self, slots: SlotPool) {
        self.slots = slots;
    }

    /// Drop all auxiliary cached entries (e.g., cached RoPE tables).
    #[inline]
    pub fn clear_aux_caches(&mut self) {
        self.aux_caches.clear();
    }

    /// Number of entries currently stored in the auxiliary cache.
    #[inline]
    pub fn aux_cache_len(&self) -> usize {
        self.aux_caches.len()
    }

    /// Look up a typed auxiliary cached entry by `key`.
    pub fn cache_get<T: 'static>(&self, key: &RK) -> Option<&T>
    where
        RK: PartialEq,
    {
        self.aux_caches
            .iter()
            .find(|(k, _)| k == key)
            .and_then(|(_, v)| v.downcast_ref::<T>())
    }

    /// Insert or replace a typed auxiliary cached entry under `key`, evicting the oldest entry if
    /// the bounded cache capacity is exceeded.
    pub fn cache_insert<T: Send + 'static>(&mut self, key: RK, value: T)
    where
        RK: PartialEq,
    {
        if let Some(pos) = self.aux_caches.iter().position(|(k, _)| k == &key) {
            self.aux_caches.remove(pos);
        } else if self.aux_caches.len() >= self.max_aux_cache_entries {
            self.aux_caches.remove(0);
        }
        self.aux_caches.push((key, Box::new(value)));
    }

    /// Reuse a cached `T` for `key`, or build, store, and return a fresh one on cache miss.
    pub fn cache_get_or_try_insert<T, E>(
        &mut self,
        key: RK,
        build: impl FnOnce() -> std::result::Result<T, E>,
    ) -> std::result::Result<T, E>
    where
        T: Clone + Send + 'static,
        RK: PartialEq,
    {
        if let Some(pos) = self.aux_caches.iter().position(|(k, _)| k == &key)
            && let Some(cached) = self.aux_caches[pos].1.downcast_ref::<T>().cloned()
        {
            // Promote hit to most-recently-used position.
            let entry = self.aux_caches.remove(pos);
            self.aux_caches.push(entry);
            return Ok(cached);
        }
        let fresh = build()?;
        self.cache_insert(key, fresh.clone());
        Ok(fresh)
    }
}

impl<M, V, RK> WarmDitSession<M, V, RK>
where
    M: VmmSuspendable + Send + 'static,
    V: Send + 'static,
    RK: Send + 'static,
{
    /// Standard Tier-2 `on_suspend` handler for [`crate::DenoiseLoop`]: sync compute, suspend VMM
    /// streaming plans on `self.model`, and reclaim VMM weight pages on `self.engine`.
    pub fn suspend_for_yield(&mut self) -> strassen::Result<u64> {
        self.engine.sync_compute()?;
        self.model.suspend_vmm_plans();
        Ok(self.engine.reclaim_own_vmm_weights() as u64)
    }

    /// Standard Tier-2 `on_resume` handler for [`crate::DenoiseLoop`].
    pub fn resume_from_yield(
        &mut self,
        loras: &Arc<LoraSet>,
        allow_activate: bool,
    ) -> strassen::Result<()> {
        self.model.resume_vmm_plans(loras, allow_activate)
    }

    /// Create an RAII [`VmmPlanSuspendGuard`] around `self.model`.
    pub fn suspend_guard(
        &mut self,
        loras: Arc<LoraSet>,
        allow_activate: bool,
    ) -> VmmPlanSuspendGuard<'_, M> {
        VmmPlanSuspendGuard::suspend(&mut self.model, loras, allow_activate)
    }
}

impl<M, V, RK> Drop for WarmDitSession<M, V, RK>
where
    M: Send + 'static,
    V: Send + 'static,
    RK: Send + 'static,
{
    fn drop(&mut self) {
        // Explicitly destroy CUDA graphs and drop persistent/cached GPU buffers BEFORE Rust drops
        // `model`, `vae`, `extra_engines`, and `engine` in declaration order.
        let _ = self.engine.sync_compute();
        self.step_graph.clear_and_destroy(&self.engine);
        self.graph_cache.clear();
        self.slots.clear();
        self.aux_caches.clear();
    }
}

impl<M, V, RK> ModelSession for WarmDitSession<M, V, RK>
where
    M: Send + 'static,
    V: Send + 'static,
    RK: Send + 'static,
{
    fn engines(&self) -> Vec<Arc<Engine>> {
        let mut out = Vec::with_capacity(1 + self.extra_engines.len());
        out.push(Arc::clone(&self.engine));
        for eng in &self.extra_engines {
            if !out.iter().any(|existing| Arc::ptr_eq(existing, eng)) {
                out.push(Arc::clone(eng));
            }
        }
        out
    }

    fn supports_host_ram_demotion(&self) -> bool {
        self.engines().iter().any(|e| e.use_vmm_streaming())
    }

    fn handles_own_adapters(&self) -> bool {
        self.handles_own_adapters
    }

    fn set_loras(&mut self, loras: Arc<LoraSet>) -> Result<()> {
        let _ = self.apply_loras(loras);
        Ok(())
    }

    fn release_scratch(&mut self) {
        let _ = self.engine.sync_compute();
        self.invalidate_graphs();
        self.slots.clear();
        self.aux_caches.clear();
        if self.drop_vae_on_release_scratch {
            self.vae = None;
        }
        for eng in &self.extra_engines {
            eng.release_ephemeral_buffers();
        }
        self.engine.release_ephemeral_buffers();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use strassen::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta};
    use strassen::SmArch;

    use super::*;

    struct DropRecorder {
        label: &'static str,
        engine: Arc<Engine>,
        events: Arc<Mutex<Vec<(&'static str, usize)>>>,
    }

    impl Drop for DropRecorder {
        fn drop(&mut self) {
            // Record both drop order and live `engine` strong count while this field drops.
            self.events
                .lock()
                .unwrap()
                .push((self.label, Arc::strong_count(&self.engine)));
        }
    }

    #[test]
    fn next_session_instance_id_is_monotonic_and_nonzero() {
        let a = next_session_instance_id();
        let b = next_session_instance_id();
        let c = next_session_instance_id();
        assert!(a >= 1);
        assert!(b > a);
        assert!(c > b);
    }

    #[test]
    fn warm_dit_session_drops_caches_before_model_before_vae_before_engine() {
        let engine = Engine::cpu(SmArch::Sm89);
        let events: Arc<Mutex<Vec<(&'static str, usize)>>> = Arc::new(Mutex::new(Vec::new()));

        let model = DropRecorder {
            label: "model",
            engine: Arc::clone(&engine),
            events: Arc::clone(&events),
        };
        let vae = DropRecorder {
            label: "vae",
            engine: Arc::clone(&engine),
            events: Arc::clone(&events),
        };
        let cached = DropRecorder {
            label: "aux_cache",
            engine: Arc::clone(&engine),
            events: Arc::clone(&events),
        };

        let mut session: WarmDitSession<DropRecorder, DropRecorder, &'static str> =
            WarmDitSession::new(Arc::clone(&engine), model, false).with_vae(vae);
        session.cache_insert("rope_1024", cached);

        // 1 local `engine` + 1 `session.engine` + 3 DropRecorders = 5.
        assert_eq!(Arc::strong_count(&engine), 5);
        drop(session);

        // After session drop, ONLY our local `engine` clone remains alive.
        assert_eq!(Arc::strong_count(&engine), 1);

        let recorded = events.lock().unwrap().clone();
        let labels: Vec<&'static str> = recorded.iter().map(|(l, _)| *l).collect();
        assert_eq!(
            labels,
            vec!["aux_cache", "model", "vae"],
            "aux_caches must drop BEFORE model which must drop BEFORE vae"
        );
        // Every single destructor MUST observe `session.engine` still alive (strong_count >= 2
        // excluding the recorder's own clone, i.e., >= 3 total for vae!).
        assert!(recorded[0].1 >= 5, "engine must be alive when aux_cache drops");
        assert!(recorded[1].1 >= 4, "engine must be alive when model drops");
        assert!(recorded[2].1 >= 3, "engine must be alive when vae drops");
    }

    #[test]
    fn warm_dit_session_model_session_loras_caches_and_release_scratch() {
        let engine = Engine::cpu(SmArch::Sm89);
        let vae_engine = Engine::cpu(SmArch::Sm89);

        let mut session: WarmDitSession<String, String, u32> =
            WarmDitSession::new(Arc::clone(&engine), "dit_weights".into(), false)
                .with_vae_and_engine("shared_vae".into(), Some(Arc::clone(&vae_engine)))
                .with_max_aux_cache_entries(2)
                .with_drop_vae_on_release_scratch(true);

        // Duplicate registration of primary or extra engine is deduplicated.
        session.register_extra_engine(Arc::clone(&engine));
        session.register_extra_engine(Arc::clone(&vae_engine));
        assert_eq!(session.engines().len(), 2);

        // Bounded LRU aux cache hits and evicts oldest entry.
        let mut builds = 0usize;
        let v1: String = session
            .cache_get_or_try_insert(1, || -> strassen::Result<String> {
                builds += 1;
                Ok("rope_1".into())
            })
            .unwrap();
        let v1_again: String = session
            .cache_get_or_try_insert(1, || -> strassen::Result<String> {
                builds += 1;
                Ok("should_not_rebuild".into())
            })
            .unwrap();
        assert_eq!(v1, "rope_1");
        assert_eq!(v1_again, "rope_1");
        assert_eq!(builds, 1);

        session.cache_insert(2, "rope_2".to_owned());
        // Touch key 1 so key 2 is oldest, then insert key 3 to evict key 2.
        let _: String = session
            .cache_get_or_try_insert(1, || -> strassen::Result<String> { unreachable!() })
            .unwrap();
        session.cache_insert(3, "rope_3".to_owned());
        assert_eq!(session.aux_cache_len(), 2);
        assert!(session.cache_get::<String>(&1).is_some());
        assert!(session.cache_get::<String>(&2).is_none());
        assert!(session.cache_get::<String>(&3).is_some());

        // set_loras bumps lora_epoch only on actual changes.
        assert_eq!(session.lora_epoch, 0);
        session.set_loras(LoraSet::empty_arc()).unwrap();
        assert_eq!(session.lora_epoch, 0);

        let delta = LoraLayerDelta::new(
            "blocks.0.to_q",
            2,
            2,
            1,
            1.0,
            vec![1.0, 0.0],
            vec![0.0, 1.0],
            None,
            LoraFormat::StandardLora,
        )
        .unwrap();
        let non_empty = Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            "turbo",
            LoraFormat::StandardLora,
            1.0,
            vec![delta],
        )));
        session.set_loras(Arc::clone(&non_empty)).unwrap();
        assert_eq!(session.lora_epoch, 1);
        session.set_loras(Arc::clone(&non_empty)).unwrap();
        assert_eq!(session.lora_epoch, 1);

        // release_scratch clears caches and drops borrowed VAE when configured.
        session.release_scratch();
        assert_eq!(session.aux_cache_len(), 0);
        assert!(session.vae.is_none());
    }

    #[test]
    fn vmm_plan_suspend_guard_resumes_explicitly_and_on_drop() {
        #[derive(Default)]
        struct MockVmmModel {
            suspended: usize,
            resumed: Vec<bool>,
        }

        impl VmmSuspendable for MockVmmModel {
            fn suspend_vmm_plans(&mut self) {
                self.suspended += 1;
            }

            fn resume_vmm_plans(
                &mut self,
                _loras: &Arc<LoraSet>,
                allow_activate: bool,
            ) -> strassen::Result<()> {
                self.resumed.push(allow_activate);
                Ok(())
            }
        }

        let mut model = MockVmmModel::default();
        let engine = Engine::cpu(SmArch::Sm89);

        // Explicit resume via guard.
        {
            let (mut guard, reclaimed) =
                VmmPlanSuspendGuard::suspend_and_reclaim(&mut model, &engine, LoraSet::empty_arc(), false)
                    .unwrap();
            assert_eq!(reclaimed, 0);
            guard.set_allow_activate(true);
            guard.resume().unwrap();
        }
        assert_eq!(model.suspended, 1);
        assert_eq!(model.resumed, vec![true]);

        // Implicit RAII resume on drop (e.g. error early return).
        {
            let _guard = VmmPlanSuspendGuard::suspend(&mut model, LoraSet::empty_arc(), false);
        }
        assert_eq!(model.suspended, 2);
        assert_eq!(model.resumed, vec![true, false]);
    }
}
