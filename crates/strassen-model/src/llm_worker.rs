//! Cooperative worker-driven multi-request LLM host (`WorkerLlmHost`) driving pure
//! `#[entrypoint]` operations step-by-step on a single dedicated GPU worker thread with:
//!
//! - **ZERO request-wide `Mutex<AuthorSession>`**: callers submit typed [`LlmWorkerJob`]s over a
//!   non-blocking channel and stream committed [`TextDelta`] events while the worker interleaves
//!   concurrent generations step-for-step!
//! - **ONE shared pinned weight set, ONE shared VRAM budget, ONE `Engine` / `varena` authority,
//!   and ONE project-scoped `LlmPrefixCache`**: multiple concurrent chats share weights without
//!   duplicating GiB of VRAM and contend fairly under one memory cap.
//! - **Instant cooperative cancellation & zero orphans**: cancelling one active chat drops its
//!   `Session<'r>` on the next step boundary, releasing its KV buffers back to `varena` right away
//!   so surviving or newly arriving chats can immediately grow into the freed capacity.
//!
//! Strictly `#![forbid(unsafe_code)]`, zero `cozy-runtime` dependency.

#![forbid(unsafe_code)]

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::task::{Context, Poll, Wake, Waker};

use serde_json::Value;
use strassen::Engine;
use strassen::adapter::LoraSet;
use strassen::author::facade::{RequestPool, SessionRequestHost, with_request_pool};
use strassen::author::{
    AdapterOverlay, ArtifactStore, AuthorResult, AuthorSession, CancelToken,
    CheckpointWeightStore, DispatchToken, LlmRuntimeStats, OperationId, OperationRegistry,
    RequestSpec, WeightSlot,
};
use strassen::exec::{
    BakedWeightCache, HardwareBudget, LiveBackendConfig, LiveExecBackend, PinnedDmaConfig,
    compute_lora_set_digest,
};
use strassen::prelude::TextDelta;
use strassen::tokenizer::Tokenizer;

use crate::author_host::{
    canonicalize_llm_lora_set, map_author_error, mount_native_llm_checkpoint_slot,
    stage_entrypoint_media_into_store,
};
use crate::entrypoint_pkg::{
    EntrypointMountPlan, EntrypointPrepareHints, SlotMountKind, StagedMediaRegistration,
    StagedVideoRegistration,
};
use crate::error::{ModelError, Result};
use crate::native_llm::MountedNativeLlm;
use crate::weights::{VRAM_CAP_BYTES_RESOURCE_KEY, WeightSlots};

const WORKER_LORA_ADAPTER_NAME: &str = "__worker_llm_loras__";
const UNMEASURED_PCIE_H2D_GBPS: f64 = 16.0;
const UNMEASURED_BLOCK_COMPUTE_MS: f64 = 1.0;

struct NoopWake;

impl Wake for NoopWake {
    fn wake(self: Arc<Self>) {}
    fn wake_by_ref(self: &Arc<Self>) {}
}

/// One typed `#[entrypoint]` LLM request submitted to [`WorkerLlmHost`].
pub struct LlmWorkerJob {
    pub request_id: u64,
    pub package: String,
    pub entrypoint: String,
    pub expected_schema_hash: Option<u64>,
    pub payload: Value,
    /// Already-decoded, staged-resolved concrete `#[entrypoint]` input (`cr-455`, zero JSON re-parse).
    pub decoded_input: Option<Box<dyn Any + Send + Sync>>,
    pub registry: Arc<OperationRegistry>,
    pub authority_scope: Option<String>,
    pub cancel: Arc<AtomicBool>,
    pub loras: Arc<LoraSet>,
    pub staged_media: Vec<StagedMediaRegistration>,
    pub staged_media_digests: BTreeMap<String, String>,
    pub staged_image_max_edge: Option<u32>,
    pub staged_videos: Vec<StagedVideoRegistration>,
    pub resolved_slot_configs: BTreeMap<String, Value>,
    /// Per-request typed immutable resources (`req.prepared::<T>()`) swapped per lane (`cr-455`).
    pub prepared_resources: BTreeMap<String, Arc<dyn Any + Send + Sync>>,
}

impl LlmWorkerJob {
    /// Build a worker job directly from prepared [`EntrypointPrepareHints`].
    #[allow(clippy::too_many_arguments)]
    pub fn from_hints(
        request_id: u64,
        package: impl Into<String>,
        expected_schema_hash: Option<u64>,
        registry: Arc<OperationRegistry>,
        hints: &EntrypointPrepareHints,
        authority_scope: Option<String>,
        cancel: Arc<AtomicBool>,
        loras: Arc<LoraSet>,
    ) -> Self {
        Self {
            request_id,
            package: package.into(),
            entrypoint: hints.canonical_entrypoint.clone(),
            expected_schema_hash,
            payload: hints.payload.clone(),
            decoded_input: hints.take_decoded_input(),
            registry,
            authority_scope,
            cancel,
            loras,
            staged_media: hints.staged_media.clone(),
            staged_media_digests: hints.staged_media_digests.clone(),
            staged_image_max_edge: hints.staged_image_max_edge,
            staged_videos: hints.staged_videos.clone(),
            resolved_slot_configs: hints.resolved_slot_configs.clone(),
            prepared_resources: hints.prepared_resources.clone(),
        }
    }
}

/// Terminal result returned by [`WorkerLlmHost::submit_and_stream`].
#[derive(Debug, Clone)]
pub struct LlmWorkerOutcome {
    pub raw_output: Value,
    pub output_meta: BTreeMap<String, Value>,
    pub peak_vram_bytes: u64,
    pub llm_stats: LlmRuntimeStats,
    pub pinned_uploaded_bytes_delta: u64,
    pub pinned_weights_evicted_delta: u64,
    pub resident_pinned_bytes: u64,
    pub cuda_graph_captures_delta: u64,
    pub cuda_graph_replays_delta: u64,
}

enum WorkerCmd {
    Submit {
        job: LlmWorkerJob,
        delta_tx: mpsc::Sender<TextDelta>,
        reply_tx: mpsc::Sender<Result<LlmWorkerOutcome>>,
    },
    ForgetProject {
        project: String,
        reply_tx: mpsc::Sender<usize>,
    },
    ReleaseScratch {
        reply_tx: mpsc::Sender<()>,
    },
    Demote {
        reply_tx: mpsc::Sender<()>,
    },
    TryReclaimIdle {
        reply_tx: mpsc::Sender<usize>,
    },
    Shutdown,
}

/// Cooperative single-worker multi-request LLM execution host (`DESIGN.md` / `LLM-REVIEW.md`).
///
/// Shares ONE `Engine`, ONE `LiveExecBackend` (ONE resident pinned weight set), ONE `oom_limit_bytes`
/// budget, and ONE project-scoped `LlmPrefixCache` across arbitrary concurrent `#[entrypoint]`
/// calls without holding any request-wide mutex across generation.
pub struct WorkerLlmHost {
    // Drop order is safety-critical: `_reclaim_guard` unregisters BEFORE `cmd_tx`/`worker_thread`
    // shuts down so the `varena` WarmCache callback never observes a half-torn-down worker.
    #[cfg(feature = "cuda")]
    _reclaim_guard: Option<varena::HookGuard>,
    engine: Arc<Engine>,
    cmd_tx: mpsc::Sender<WorkerCmd>,
    active_count: Arc<AtomicUsize>,
    resident_pinned_bytes: Arc<AtomicU64>,
    allocated_arena_bytes: Arc<AtomicU64>,
    worker_thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl WorkerLlmHost {
    /// Spawn a dedicated cooperative worker thread owning one mounted native LLM [`AuthorSession`].
    pub fn open_for_plan(
        engine: Arc<Engine>,
        weights: &WeightSlots,
        plan: &EntrypointMountPlan,
    ) -> Result<Self> {
        let cap = weights
            .resource::<u64>(VRAM_CAP_BYTES_RESOURCE_KEY)
            .map(|v| *v)
            .filter(|&b| b > 0);
        let store = Arc::new(CheckpointWeightStore::new());
        store.clear_adapters();
        let baked_cache = Arc::new(BakedWeightCache::default());
        store.attach_baked_cache(Arc::clone(&baked_cache), Some(Arc::clone(&engine)));

        let mut default_slot = if plan.default_slot.is_empty() {
            WeightSlot::DEFAULT.to_owned()
        } else {
            plan.default_slot.clone()
        };
        let mut slot_configs = BTreeMap::new();
        let mut tokenizers = BTreeMap::new();
        let mut declared_roles = BTreeSet::new();
        let mut native_llm_slot: Option<(String, MountedNativeLlm)> = None;

        for slot in &plan.slots {
            let ckpt_opt = weights
                .checkpoint(&slot.weight_slot)
                .or_else(|| weights.checkpoint_by_leaf(&slot.weight_slot))
                .or_else(|| {
                    slot.fallback_weight_slots.iter().find_map(|s| {
                        weights
                            .checkpoint(s)
                            .or_else(|| weights.checkpoint_by_leaf(s))
                    })
                });
            match &slot.kind {
                SlotMountKind::NativeLlm => {
                    let Some(ckpt) = ckpt_opt else {
                        if slot.required {
                            return Err(ModelError::Weights(format!(
                                "missing required native LLM checkpoint slot `{}`",
                                slot.weight_slot
                            )));
                        }
                        continue;
                    };
                    let comp = weights.component_name(&slot.weight_slot);
                    let (mounted, llm_meta) = mount_native_llm_checkpoint_slot(
                        &store,
                        &slot.slot_name,
                        ckpt,
                        comp,
                    )?;
                    default_slot = slot.slot_name.clone();
                    declared_roles.insert(slot.slot_name.clone());
                    declared_roles.insert("llm_meta".to_owned());
                    slot_configs.insert(slot.slot_name.clone(), mounted.config_json.clone());
                    slot_configs.insert("llm_meta".to_owned(), llm_meta);
                    tokenizers.insert(slot.slot_name.clone(), mounted.tokenizer.clone());
                    native_llm_slot = Some((slot.slot_name.clone(), mounted));
                }
                _ => {
                    return Err(ModelError::Execution(format!(
                        "WorkerLlmHost only mounts NativeLlm slots (got slot `{}`)",
                        slot.slot_name
                    )));
                }
            }
        }
        for (k, v) in &plan.extra_slot_configs {
            declared_roles.insert(k.clone());
            slot_configs.insert(k.clone(), v.clone());
        }
        for r in &plan.declared_roles {
            declared_roles.insert(r.clone());
        }

        Self::spawn_worker(
            engine,
            cap,
            store,
            baked_cache,
            default_slot,
            slot_configs,
            tokenizers,
            declared_roles,
            native_llm_slot,
        )
    }

    /// Spawn a cooperative worker directly from an already-mounted [`CheckpointWeightStore`] and
    /// slot configs/tokenizers (also used by deterministic CPU & GPU unit tests).
    #[allow(clippy::too_many_arguments)]
    pub fn open_mounted(
        engine: Arc<Engine>,
        vram_cap_bytes: Option<u64>,
        store: Arc<CheckpointWeightStore>,
        default_slot: impl Into<String>,
        slot_configs: BTreeMap<String, Value>,
        tokenizers: BTreeMap<String, Tokenizer>,
        native_llm_slot: Option<(String, MountedNativeLlm)>,
    ) -> Result<Self> {
        let baked_cache = Arc::new(BakedWeightCache::default());
        store.attach_baked_cache(Arc::clone(&baked_cache), Some(Arc::clone(&engine)));
        let mut declared_roles: BTreeSet<String> = slot_configs.keys().cloned().collect();
        declared_roles.extend(tokenizers.keys().cloned());
        Self::spawn_worker(
            engine,
            vram_cap_bytes,
            store,
            baked_cache,
            default_slot.into(),
            slot_configs,
            tokenizers,
            declared_roles,
            native_llm_slot,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_worker(
        engine: Arc<Engine>,
        vram_cap_bytes: Option<u64>,
        store: Arc<CheckpointWeightStore>,
        baked_cache: Arc<BakedWeightCache>,
        default_slot: String,
        slot_configs: BTreeMap<String, Value>,
        tokenizers: BTreeMap<String, Tokenizer>,
        declared_roles: BTreeSet<String>,
        native_llm_slot: Option<(String, MountedNativeLlm)>,
    ) -> Result<Self> {
        let cap = vram_cap_bytes.filter(|&b| b > 0);
        let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCmd>();
        let (init_tx, init_rx) = mpsc::channel::<Result<()>>();
        let active_count = Arc::new(AtomicUsize::new(0));
        let resident_pinned_bytes = Arc::new(AtomicU64::new(0));
        let allocated_arena_bytes = Arc::new(AtomicU64::new(0));

        let w_engine = Arc::clone(&engine);
        let w_active = Arc::clone(&active_count);
        let w_pinned = Arc::clone(&resident_pinned_bytes);
        let w_arena = Arc::clone(&allocated_arena_bytes);

        let handle = std::thread::Builder::new()
            .name("cozy-llm-worker".into())
            .spawn(move || {
                let init_backend = (|| -> Result<AuthorSession> {
                    if w_engine.is_cuda() {
                        let _ = w_engine.bind_current_thread_context();
                    }
                    let config = LiveBackendConfig {
                        enable_cuda_graphs: w_engine.is_cuda(),
                        oom_limit_bytes: cap,
                    };
                    let mut backend = if w_engine.is_cuda() {
                        LiveExecBackend::with_config_cuda(Arc::clone(&w_engine), config)
                            .map_err(|e| ModelError::Execution(e.to_string()))?
                    } else {
                        LiveExecBackend::with_config(Arc::clone(&w_engine), config)
                    };
                    backend.set_pinned_dma_config(PinnedDmaConfig::default());
                    backend.set_retain_pinned_within_budget(true);

                    let raw_usable = Some(w_engine.vram_budget_bytes())
                        .filter(|&b| b > 0)
                        .or_else(|| {
                            w_engine
                                .mem_info()
                                .map(|(used, total)| total.saturating_sub(used))
                                .filter(|&b| b > 0)
                        })
                        .or(cap)
                        .unwrap_or(64 * 1024 * 1024);
                    let usable_vram_bytes = match cap {
                        Some(limit) => raw_usable.min(limit),
                        None => raw_usable,
                    };
                    let budget = HardwareBudget {
                        usable_vram_bytes,
                        vram_cap_bytes: cap,
                        pcie_h2d_gbps: UNMEASURED_PCIE_H2D_GBPS,
                        steps: 1,
                        block_compute_ms_hint: UNMEASURED_BLOCK_COMPUTE_MS,
                    };
                    let spec = RequestSpec::new(
                        1,
                        OperationId::new("strassen-llm", "worker"),
                        budget,
                    );
                    let mut session = AuthorSession::with_backend(backend, spec);
                    session.rebind_weights(Arc::clone(&store));
                    Ok(session)
                })();

                let mut session = match init_backend {
                    Ok(s) => {
                        let _ = init_tx.send(Ok(()));
                        s
                    }
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                        return;
                    }
                };

                let state = WorkerLoopState {
                    engine: w_engine,
                    store,
                    baked_cache,
                    default_slot,
                    slot_configs,
                    tokenizers,
                    declared_roles,
                    native_llm_slot,
                    active_lora_fp: Some([0u8; 32]),
                    active_count: w_active,
                    resident_pinned_bytes: w_pinned,
                    allocated_arena_bytes: w_arena,
                };
                run_worker_loop(&mut session, state, cmd_rx);
            })
            .map_err(|e| ModelError::Execution(format!("spawn cozy-llm-worker thread: {e}")))?;

        match init_rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                let _ = handle.join();
                return Err(e);
            }
            Err(_) => {
                let _ = handle.join();
                return Err(ModelError::Execution(
                    "cozy-llm-worker thread exited before initialization completed".into(),
                ));
            }
        }

        #[cfg(feature = "cuda")]
        let reclaim_guard = if engine.is_cuda() {
            let dev = engine.device_ordinal();
            let owner_id = engine.varena_owner_id();
            varena::GpuMemoryManager::get(dev).map(|mgr| {
                let hook_tx = cmd_tx.clone();
                let hook_active = Arc::clone(&active_count);
                let mut hook = varena::FnReclaimHook::new(
                    format!("gpu{dev}:worker_llm_host"),
                    varena::HookPriority::WarmCache,
                    move |_| {
                        // Never deadlock or disrupt in-flight concurrent LLM requests!
                        if hook_active.load(Ordering::Acquire) > 0 {
                            return 0;
                        }
                        let (tx, rx) = mpsc::channel();
                        if hook_tx.send(WorkerCmd::TryReclaimIdle { reply_tx: tx }).is_err() {
                            return 0;
                        }
                        rx.recv_timeout(std::time::Duration::from_secs(2))
                            .unwrap_or(0)
                    },
                );
                if let Some(oid) = owner_id {
                    hook = hook.with_owner_id(oid);
                }
                mgr.register_hook(Arc::new(hook))
            })
        } else {
            None
        };

        Ok(Self {
            #[cfg(feature = "cuda")]
            _reclaim_guard: reclaim_guard,
            engine,
            cmd_tx,
            active_count,
            resident_pinned_bytes,
            allocated_arena_bytes,
            worker_thread: Mutex::new(Some(handle)),
        })
    }

    /// Borrow the shared [`Engine`].
    #[inline]
    pub fn engine(&self) -> &Arc<Engine> {
        &self.engine
    }

    /// Number of concurrently executing LLM requests currently interleaved on the worker.
    #[inline]
    pub fn active_requests(&self) -> usize {
        self.active_count.load(Ordering::Acquire)
    }

    /// Returns `true` while one or more concurrent LLM requests are executing on this worker.
    #[inline]
    pub fn is_busy(&self) -> bool {
        self.active_requests() > 0
    }

    /// Live resident pinned GPU weight bytes tracked by this worker's `LiveExecBackend`.
    #[inline]
    pub fn resident_pinned_bytes(&self) -> u64 {
        self.resident_pinned_bytes.load(Ordering::Relaxed)
    }

    /// Whether this worker supports host-RAM demotion (releasing GPU pinned weights & arena
    /// buffers cleanly while keeping checkpoint descriptors hot on the host).
    #[inline]
    pub fn supports_host_ram_demotion(&self) -> bool {
        true
    }

    /// Whether this worker currently holds mapped GPU weights or arena allocations.
    pub fn has_mapped_gpu_weights(&self) -> bool {
        self.resident_pinned_bytes.load(Ordering::Relaxed) > 0
            || self.allocated_arena_bytes.load(Ordering::Relaxed) > 0
            || self.engine.vmm_weight_vram_bytes() > 0
    }

    /// Submit one `#[entrypoint]` LLM job to the cooperative worker and stream committed
    /// [`TextDelta`] events live to `on_delta` on the caller's thread (ZERO worker blocking and
    /// ZERO request-wide mutex!).
    pub fn submit_and_stream<F>(
        &self,
        job: LlmWorkerJob,
        mut on_delta: F,
    ) -> Result<LlmWorkerOutcome>
    where
        F: FnMut(&TextDelta),
    {
        let (delta_tx, delta_rx) = mpsc::channel::<TextDelta>();
        let (reply_tx, reply_rx) = mpsc::channel::<Result<LlmWorkerOutcome>>();
        self.cmd_tx
            .send(WorkerCmd::Submit {
                job,
                delta_tx,
                reply_tx,
            })
            .map_err(|_| ModelError::Execution("cozy-llm-worker thread has exited".into()))?;

        // `delta_tx` is dropped by the worker as soon as this task finishes/cancels/errors, so
        // `delta_rx.recv()` wakes instantaneously per committed token and terminates cleanly.
        while let Ok(delta) = delta_rx.recv() {
            on_delta(&delta);
        }
        reply_rx.recv().map_err(|_| {
            ModelError::Execution("cozy-llm-worker exited before replying to submitted job".into())
        })?
    }

    /// Evict cached reusable LLM KV/GDN prefixes belonging strictly to `project`.
    pub fn forget_project(&self, project: &str) -> usize {
        let (tx, rx) = mpsc::channel();
        if self
            .cmd_tx
            .send(WorkerCmd::ForgetProject {
                project: project.to_owned(),
                reply_tx: tx,
            })
            .is_err()
        {
            return 0;
        }
        rx.recv().unwrap_or(0)
    }

    /// Release ephemeral GPU scratch buffers while preserving warm pinned weights.
    pub fn release_scratch(&self) {
        let (tx, rx) = mpsc::channel();
        if self
            .cmd_tx
            .send(WorkerCmd::ReleaseScratch { reply_tx: tx })
            .is_ok()
        {
            let _ = rx.recv();
        }
    }

    /// Demote resident GPU weights and prefix caches cleanly (used on `Map(Ram)` / eviction).
    pub fn demote(&self) {
        let (tx, rx) = mpsc::channel();
        if self.cmd_tx.send(WorkerCmd::Demote { reply_tx: tx }).is_ok() {
            let _ = rx.recv();
        }
    }
}

impl Drop for WorkerLlmHost {
    fn drop(&mut self) {
        #[cfg(feature = "cuda")]
        {
            self._reclaim_guard = None;
        }
        let _ = self.cmd_tx.send(WorkerCmd::Shutdown);
        if let Ok(mut guard) = self.worker_thread.lock()
            && let Some(handle) = guard.take()
        {
            let _ = handle.join();
        }
    }
}

struct WorkerLoopState {
    engine: Arc<Engine>,
    store: Arc<CheckpointWeightStore>,
    baked_cache: Arc<BakedWeightCache>,
    default_slot: String,
    slot_configs: BTreeMap<String, Value>,
    tokenizers: BTreeMap<String, Tokenizer>,
    declared_roles: BTreeSet<String>,
    native_llm_slot: Option<(String, MountedNativeLlm)>,
    active_lora_fp: Option<[u8; 32]>,
    active_count: Arc<AtomicUsize>,
    resident_pinned_bytes: Arc<AtomicU64>,
    allocated_arena_bytes: Arc<AtomicU64>,
}

impl WorkerLoopState {
    fn refresh_residency(&self, session: &AuthorSession) {
        self.resident_pinned_bytes
            .store(session.backend().resident_pinned_bytes(), Ordering::Relaxed);
        self.allocated_arena_bytes.store(
            session.backend().allocated_arena_bytes() as u64,
            Ordering::Relaxed,
        );
    }

    fn default_vision_fps(&self) -> f64 {
        self.slot_configs
            .get("llm_meta")
            .and_then(|v| v.get("vision_sample_fps"))
            .and_then(Value::as_f64)
            .filter(|&f| f.is_finite() && f > 0.0)
            .unwrap_or(strassen_llm::qwen3_vl::DEFAULT_VIDEO_SAMPLE_FPS)
    }

    fn sync_loras(&mut self, session: &mut AuthorSession, loras: &Arc<LoraSet>) -> Result<()> {
        let incoming_fp = compute_lora_set_digest(loras);
        let is_empty = loras.is_empty() || incoming_fp == [0u8; 32];
        if self.active_lora_fp == Some(incoming_fp) {
            return Ok(());
        }
        if is_empty {
            self.store.clear_adapters();
            session.rebind_weights(Arc::clone(&self.store));
            self.active_lora_fp = Some(incoming_fp);
            return Ok(());
        }
        let effective: Arc<LoraSet> = if let Some((ref llm_slot, ref mounted)) = self.native_llm_slot
        {
            Arc::new(canonicalize_llm_lora_set(
                &self.store,
                llm_slot,
                mounted.arch.as_str(),
                loras,
            )?)
        } else {
            Arc::clone(loras)
        };
        self.store
            .set_adapter_stack(vec![(
                WORKER_LORA_ADAPTER_NAME.to_owned(),
                AdapterOverlay::from_lora_set(effective),
            )])
            .map_err(map_author_error)?;
        session.rebind_weights(Arc::clone(&self.store));
        self.active_lora_fp = Some(incoming_fp);
        Ok(())
    }
}

struct ActiveTask<'r> {
    request_id: u64,
    authority_scope: Option<String>,
    cancel: Arc<AtomicBool>,
    cancel_token: CancelToken,
    delta_tx: mpsc::Sender<TextDelta>,
    reply_tx: mpsc::Sender<Result<LlmWorkerOutcome>>,
    artifacts: Arc<Mutex<ArtifactStore>>,
    resolved_slot_configs: BTreeMap<String, Value>,
    prepared_resources: BTreeMap<String, Arc<dyn Any + Send + Sync>>,
    output_meta: BTreeMap<String, Value>,
    active_stream_item: usize,
    peak_vram_bytes: u64,
    llm_stats: LlmRuntimeStats,
    pinned_uploaded_start: u64,
    pinned_evicted_start: u64,
    graph_caps_start: u64,
    graph_reps_start: u64,
    fut: Pin<Box<dyn Future<Output = AuthorResult<Value>> + 'r>>,
}

fn accumulate_llm_stats(dst: &mut LlmRuntimeStats, delta: LlmRuntimeStats) {
    dst.graph_recordings = dst.graph_recordings.saturating_add(delta.graph_recordings);
    dst.graph_reuses = dst.graph_reuses.saturating_add(delta.graph_reuses);
    dst.in_place_kv_writes = dst.in_place_kv_writes.saturating_add(delta.in_place_kv_writes);
    dst.cow_kv_writes = dst.cow_kv_writes.saturating_add(delta.cow_kv_writes);
    dst.kv_grows = dst.kv_grows.saturating_add(delta.kv_grows);
    dst.prefix_cache_hits = dst.prefix_cache_hits.saturating_add(delta.prefix_cache_hits);
    dst.prefix_cache_misses = dst.prefix_cache_misses.saturating_add(delta.prefix_cache_misses);
    dst.last_prefill_us = dst.last_prefill_us.saturating_add(delta.last_prefill_us);
    if dst.last_ttft_us == 0 && delta.last_ttft_us > 0 {
        dst.last_ttft_us = delta.last_ttft_us;
    }
    if dst.last_first_visible_text_us == 0 && delta.last_first_visible_text_us > 0 {
        dst.last_first_visible_text_us = delta.last_first_visible_text_us;
    }
    dst.last_decode_us = dst.last_decode_us.saturating_add(delta.last_decode_us);
    dst.last_prefill_tokens = dst
        .last_prefill_tokens
        .saturating_add(delta.last_prefill_tokens);
    dst.last_decode_steps = dst.last_decode_steps.saturating_add(delta.last_decode_steps);
}

fn handle_idle_cmd(
    cmd: WorkerCmd,
    session: &mut AuthorSession,
    state: &mut WorkerLoopState,
) -> Option<(LlmWorkerJob, mpsc::Sender<TextDelta>, mpsc::Sender<Result<LlmWorkerOutcome>>)> {
    match cmd {
        WorkerCmd::Submit {
            job,
            delta_tx,
            reply_tx,
        } => Some((job, delta_tx, reply_tx)),
        WorkerCmd::ForgetProject { project, reply_tx } => {
            let dropped = session.forget_llm_prefix_scope(&project);
            state.refresh_residency(session);
            let _ = reply_tx.send(dropped);
            None
        }
        WorkerCmd::ReleaseScratch { reply_tx } => {
            session.drain_ephemeral_keep_pinned();
            state.refresh_residency(session);
            let _ = reply_tx.send(());
            None
        }
        WorkerCmd::Demote { reply_tx } => {
            session.drain_ephemeral();
            state.baked_cache.invalidate_source(state.store.source_id());
            let _ = state.engine.reclaim_own_vmm_weights();
            state.refresh_residency(session);
            let _ = reply_tx.send(());
            None
        }
        WorkerCmd::TryReclaimIdle { reply_tx } => {
            let pinned_before = session.backend().resident_pinned_bytes() as usize;
            let arena_before = session.backend().allocated_arena_bytes();
            let vmm_before = state.engine.vmm_weight_vram_bytes() as usize;
            let before = pinned_before
                .saturating_add(arena_before)
                .saturating_add(vmm_before);
            let freed = if before == 0 {
                0
            } else {
                session.drain_ephemeral();
                let vmm_freed = state.engine.reclaim_own_vmm_weights();
                pinned_before
                    .saturating_add(arena_before)
                    .saturating_add(vmm_freed)
            };
            state.refresh_residency(session);
            let _ = reply_tx.send(freed);
            None
        }
        WorkerCmd::Shutdown => None,
    }
}

fn admit_job<'r>(
    pool: &RequestPool<'r>,
    dispatch_token: &Arc<DispatchToken>,
    engine_ref: &Arc<Engine>,
    default_vision_fps: f64,
    job: LlmWorkerJob,
    delta_tx: mpsc::Sender<TextDelta>,
    reply_tx: mpsc::Sender<Result<LlmWorkerOutcome>>,
) -> Option<ActiveTask<'r>> {
    if job.cancel.load(Ordering::Acquire) {
        drop(delta_tx);
        let _ = reply_tx.send(Err(ModelError::Cancelled));
        return None;
    }
    // Input names are local to the invocation. A failed admission drops its
    // partial store here without touching any running task or retained weights.
    let artifacts = Arc::new(Mutex::new(ArtifactStore::new()));
    if let Err(err) = stage_entrypoint_media_into_store(
        &artifacts,
        &job.staged_media,
        &job.staged_media_digests,
        job.staged_image_max_edge,
        &job.staged_videos,
        default_vision_fps,
        &job.cancel,
    ) {
        drop(artifacts);
        drop(delta_tx);
        let _ = reply_tx.send(Err(err));
        return None;
    }
    let (p_up, p_ev, _res_b, g_cap, g_rep) =
        pool.with_host_mut(|h| h.backend_residency_counters());
    let cancel_token = CancelToken::from_flag(Arc::clone(&job.cancel));
    let req_id = job.request_id.max(1);
    let mut req = pool.mint_request(req_id);
    let token = Arc::clone(dispatch_token);
    let reg = Arc::clone(&job.registry);
    let pkg = job.package;
    let ep = job.entrypoint;
    let hash = job.expected_schema_hash;
    let payload = job.payload;
    let decoded_input = job.decoded_input;
    let fut: Pin<Box<dyn Future<Output = AuthorResult<Value>> + 'r>> = Box::pin(async move {
        match decoded_input {
            Some(decoded) => {
                reg.dispatch_decoded(&token, &pkg, &ep, hash, &mut req, decoded)
                    .await
            }
            None => {
                reg.dispatch(&token, &pkg, &ep, hash, &mut req, payload)
                    .await
            }
        }
    });
    let start_vram = engine_ref.mem_info().map_or(0, |(used, _)| used);
    Some(ActiveTask {
        request_id: req_id,
        authority_scope: job.authority_scope,
        cancel: job.cancel,
        cancel_token,
        delta_tx,
        reply_tx,
        artifacts,
        resolved_slot_configs: job.resolved_slot_configs,
        prepared_resources: job.prepared_resources,
        output_meta: BTreeMap::new(),
        active_stream_item: 0,
        peak_vram_bytes: start_vram,
        llm_stats: LlmRuntimeStats::default(),
        pinned_uploaded_start: p_up,
        pinned_evicted_start: p_ev,
        graph_caps_start: g_cap,
        graph_reps_start: g_rep,
        fut,
    })
}

fn run_worker_loop(
    session: &mut AuthorSession,
    mut state: WorkerLoopState,
    cmd_rx: mpsc::Receiver<WorkerCmd>,
) {
    let waker = Waker::from(Arc::new(NoopWake));
    let mut deferred_submits: VecDeque<(
        LlmWorkerJob,
        mpsc::Sender<TextDelta>,
        mpsc::Sender<Result<LlmWorkerOutcome>>,
    )> = VecDeque::new();
    let mut deferred_cmds: VecDeque<WorkerCmd> = VecDeque::new();
    let mut shutdown_requested = false;

    loop {
        while let Some(cmd) = deferred_cmds.pop_front() {
            if matches!(cmd, WorkerCmd::Shutdown) {
                shutdown_requested = true;
                break;
            }
            if let Some(sub) = handle_idle_cmd(cmd, session, &mut state) {
                deferred_submits.push_back(sub);
            }
        }
        if shutdown_requested {
            break;
        }

        let first_submit = if let Some(sub) = deferred_submits.pop_front() {
            sub
        } else {
            match cmd_rx.recv() {
                Ok(WorkerCmd::Shutdown) | Err(_) => break,
                Ok(cmd) => match handle_idle_cmd(cmd, session, &mut state) {
                    Some(sub) => sub,
                    None => continue,
                },
            }
        };

        // Synchronize the initial job's LoRA stack before entering the cooperative pool.
        let batch_lora_fp = compute_lora_set_digest(&first_submit.0.loras);
        if let Err(err) = state.sync_loras(session, &first_submit.0.loras) {
            let (_, delta_tx, reply_tx) = first_submit;
            drop(delta_tx);
            let _ = reply_tx.send(Err(err));
            continue;
        }

        let dispatch_token = Arc::new(session.dispatch_token());
        let mut active_had_error = false;
        let engine_ref = Arc::clone(&state.engine);
        let default_vision_fps = state.default_vision_fps();
        let active_counter = Arc::clone(&state.active_count);

        {
            let mut host = SessionRequestHost::new(session)
                .with_default_slot(state.default_slot.clone());
            for (k, v) in &state.slot_configs {
                host = host.with_slot_config_json(k, v.clone());
            }
            for (k, t) in &state.tokenizers {
                host = host.with_tokenizer(k, t.clone());
            }
            for r in &state.declared_roles {
                host = host.with_declared_role(r);
            }

            with_request_pool(&mut host, |pool| {
                let mut active: VecDeque<ActiveTask<'_>> = VecDeque::new();
                if let Some(t) = admit_job(
                    pool,
                    &dispatch_token,
                    &engine_ref,
                    default_vision_fps,
                    first_submit.0,
                    first_submit.1,
                    first_submit.2,
                ) {
                    active.push_back(t);
                }
                active_counter.store(active.len(), Ordering::Release);

                while let Some(mut task) = active.pop_front() {
                    // Drain any newly arrived concurrent requests or out-of-band controls between
                    // EVERY single token step so concurrent chats interleave immediately!
                    while let Ok(cmd) = cmd_rx.try_recv() {
                        match cmd {
                            WorkerCmd::Submit {
                                job,
                                delta_tx,
                                reply_tx,
                            } => {
                                let fp = compute_lora_set_digest(&job.loras);
                                if fp == batch_lora_fp {
                                    if let Some(t) = admit_job(
                                        pool,
                                        &dispatch_token,
                                        &engine_ref,
                                        default_vision_fps,
                                        job,
                                        delta_tx,
                                        reply_tx,
                                    ) {
                                        active.push_back(t);
                                    }
                                } else {
                                    deferred_submits.push_back((job, delta_tx, reply_tx));
                                }
                            }
                            WorkerCmd::ForgetProject { project, reply_tx } => {
                                let dropped =
                                    pool.with_host_mut(|h| h.forget_llm_prefix_scope(&project));
                                let _ = reply_tx.send(dropped);
                            }
                            WorkerCmd::TryReclaimIdle { reply_tx } => {
                                let _ = reply_tx.send(0);
                            }
                            other => deferred_cmds.push_back(other),
                        }
                    }
                    active_counter.store(active.len() + 1, Ordering::Release);

                    // Instant cancellation check BEFORE polling this lane.
                    if task.cancel.load(Ordering::Acquire) {
                        let reply_tx = task.reply_tx;
                        drop(task.fut);
                        drop(task.delta_tx);
                        pool.with_host_mut(|h| h.reclaim_dropped_handles());
                        drop(task.artifacts);
                        let _ = reply_tx.send(Err(ModelError::Cancelled));
                        active_counter.store(active.len(), Ordering::Release);
                        continue;
                    }

                    // Activate this lane's per-request hooks, typed prepared resources, & slot configs.
                    let mut saved_cfgs: Vec<(String, Option<Value>)> =
                        Vec::with_capacity(task.resolved_slot_configs.len());
                    let mut saved_resources: Vec<(String, Option<Arc<dyn Any + Send + Sync>>)> =
                        Vec::with_capacity(task.prepared_resources.len());
                    pool.with_host_mut(|h| {
                        h.swap_lane_artifacts(&mut task.artifacts);
                        h.set_lane_request_id(Some(task.request_id));
                        h.set_lane_cancel_token(task.cancel_token.clone());
                        h.set_lane_authority_scope(task.authority_scope.clone());
                        h.set_active_stream_item(task.active_stream_item);
                        let _ = h.swap_lane_text_delta_tx(Some(task.delta_tx.clone()));
                        let prev_meta =
                            h.swap_lane_output_meta(std::mem::take(&mut task.output_meta));
                        let _ = prev_meta;
                        let _ = h.take_lane_llm_stats();
                        for (k, v) in &task.resolved_slot_configs {
                            let prev = h.swap_lane_slot_config(k, Some(v.clone()));
                            saved_cfgs.push((k.clone(), prev));
                        }
                        for (k, v) in &task.prepared_resources {
                            let prev = h.swap_lane_host_resource(k, Some(Arc::clone(v)));
                            saved_resources.push((k.clone(), prev));
                        }
                    });

                    let mut cx = Context::from_waker(&waker);
                    let poll_res = strassen::exec::with_request_cancellation(
                        Arc::clone(&task.cancel),
                        || task.fut.as_mut().poll(&mut cx),
                    );

                    if let Some((used, _)) = engine_ref.mem_info() {
                        task.peak_vram_bytes = task.peak_vram_bytes.max(used);
                    }

                    // Restore per-lane hooks & accumulate stats.
                    let step_stats = pool.with_host_mut(|h| {
                        for (k, prev) in saved_resources.into_iter().rev() {
                            let _ = h.swap_lane_host_resource(&k, prev);
                        }
                        for (k, prev) in saved_cfgs.into_iter().rev() {
                            let _ = h.swap_lane_slot_config(&k, prev);
                        }
                        let _ = h.swap_lane_text_delta_tx(None);
                        task.output_meta = h.swap_lane_output_meta(BTreeMap::new());
                        task.active_stream_item = h.active_stream_item();
                        h.set_lane_request_id(None);
                        h.swap_lane_artifacts(&mut task.artifacts);
                        h.take_lane_llm_stats()
                    });
                    accumulate_llm_stats(&mut task.llm_stats, step_stats);

                    match poll_res {
                        Poll::Pending => {
                            if task.cancel.load(Ordering::Acquire) {
                                let reply_tx = task.reply_tx;
                                drop(task.fut);
                                drop(task.delta_tx);
                                pool.with_host_mut(|h| h.reclaim_dropped_handles());
                                drop(task.artifacts);
                                active_counter.store(active.len(), Ordering::Release);
                                let _ = reply_tx.send(Err(ModelError::Cancelled));
                            } else {
                                active.push_back(task);
                                active_counter.store(active.len(), Ordering::Release);
                            }
                        }
                        Poll::Ready(res) => {
                            let reply_tx = task.reply_tx;
                            let output_meta = std::mem::take(&mut task.output_meta);
                            let llm_stats = task.llm_stats;
                            let peak_vram_bytes = task.peak_vram_bytes;
                            let p_up = task.pinned_uploaded_start;
                            let p_ev = task.pinned_evicted_start;
                            let g_cap = task.graph_caps_start;
                            let g_rep = task.graph_reps_start;
                            // Drop task future & delta sender FIRST so KV tensors return to the
                            // drop queue immediately AND the caller's `delta_rx` exits cleanly.
                            drop(task.fut);
                            drop(task.delta_tx);
                            let (p_up_end, p_ev_end, resident_end, g_cap_end, g_rep_end) =
                                pool.with_host_mut(|h| {
                                    h.reclaim_dropped_handles();
                                    h.backend_residency_counters()
                                });
                            drop(task.artifacts);
                            let mapped = match res {
                                Ok(raw_output) => Ok(LlmWorkerOutcome {
                                    raw_output,
                                    output_meta,
                                    peak_vram_bytes,
                                    llm_stats,
                                    pinned_uploaded_bytes_delta: p_up_end.saturating_sub(p_up),
                                    pinned_weights_evicted_delta: p_ev_end.saturating_sub(p_ev),
                                    resident_pinned_bytes: resident_end,
                                    cuda_graph_captures_delta: g_cap_end.saturating_sub(g_cap),
                                    cuda_graph_replays_delta: g_rep_end.saturating_sub(g_rep),
                                }),
                                Err(err) => {
                                    active_had_error = true;
                                    Err(map_author_error(err))
                                }
                            };
                            active_counter.store(active.len(), Ordering::Release);
                            let _ = reply_tx.send(mapped);
                        }
                    }
                }
            });
            drop(host);
        }

        if active_had_error {
            session.drain_ephemeral_keep_pinned();
        } else {
            session.settle_request_keep_warm();
        }
        state.refresh_residency(session);
        state.active_count.store(0, Ordering::Release);
    }

    session.drain_ephemeral();
    state.baked_cache.invalidate_source(state.store.source_id());
    let _ = state.engine.reclaim_own_vmm_weights();
    state.refresh_residency(session);
}

#[cfg(test)]
mod tests {
    use super::*;
    use cozy_plugin_spec::ModelInputs;
    use strassen::SmArch;
    use strassen::prelude::{Request, entrypoint};

    #[derive(ModelInputs)]
    #[cozy(entrypoint = "coop_step", summary = "Synthetic multi-step cooperative worker test")]
    struct CoopInputs {
        tag: String,
        #[cozy(default = 8, range(1..=128))]
        steps: u32,
    }

    struct YieldOnce(bool);
    impl Future for YieldOnce {
        type Output = ();
        fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
            if self.0 {
                Poll::Ready(())
            } else {
                self.0 = true;
                cx.waker().wake_by_ref();
                Poll::Pending
            }
        }
    }

    #[entrypoint(package = "_/test-coop-llm")]
    async fn coop_step(req: &mut Request<'_>, args: CoopInputs) -> AuthorResult<Value> {
        let CoopInputsFields { tag, steps } = args.into_fields();
        for i in 0..steps {
            req.check_cancelled()?;
            req.set_output_meta("last_step", serde_json::json!(i + 1));
            std::thread::sleep(std::time::Duration::from_millis(5));
            YieldOnce(false).await;
        }
        Ok(serde_json::json!({ "text": format!("{tag}:{steps}") }))
    }

    #[test]
    fn worker_llm_host_interleaves_concurrent_tasks_cancels_one_and_serves_third() {
        let engine = Engine::cpu(SmArch::Sm120);
        let store = Arc::new(CheckpointWeightStore::new());
        let host = Arc::new(
            WorkerLlmHost::open_mounted(
                engine,
                None,
                store,
                "model",
                BTreeMap::new(),
                BTreeMap::new(),
                None,
            )
            .expect("open CPU WorkerLlmHost"),
        );

        let mut reg = OperationRegistry::new();
        reg.register(&COOP_STEP_REGISTRATION).unwrap();
        let reg = Arc::new(reg);

        let cancel_a = Arc::new(AtomicBool::new(false));
        let cancel_b = Arc::new(AtomicBool::new(false));

        let make_job = |req_id: u64, tag: &str, steps: u32, cancel: Arc<AtomicBool>| LlmWorkerJob {
            request_id: req_id,
            package: "_/test-coop-llm".into(),
            entrypoint: "coop_step".into(),
            expected_schema_hash: Some(COOP_STEP_REGISTRATION.schema_hash()),
            payload: serde_json::json!({ "tag": tag, "steps": steps }),
            decoded_input: None,
            registry: Arc::clone(&reg),
            authority_scope: Some(format!("proj-{tag}")),
            cancel,
            loras: LoraSet::empty_arc(),
            staged_media: Vec::new(),
            staged_media_digests: BTreeMap::new(),
            staged_image_max_edge: None,
            staged_videos: Vec::new(),
            resolved_slot_configs: BTreeMap::new(),
            prepared_resources: BTreeMap::new(),
        };

        // Launch A (long, will be cancelled mid-flight) and B (survivor) simultaneously!
        let h_a = Arc::clone(&host);
        let job_a = make_job(1, "A", 40, Arc::clone(&cancel_a));
        let th_a = std::thread::spawn(move || h_a.submit_and_stream(job_a, |_| {}));

        let h_b = Arc::clone(&host);
        let job_b = make_job(2, "B", 12, Arc::clone(&cancel_b));
        let th_b = std::thread::spawn(move || h_b.submit_and_stream(job_b, |_| {}));

        // Wait briefly until both tasks are concurrently active on the single worker thread.
        let mut saw_both_active = false;
        for _ in 0..80 {
            if host.active_requests() >= 2 {
                saw_both_active = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert!(
            saw_both_active,
            "expected both concurrent tasks interleaved on ONE WorkerLlmHost"
        );

        // Cancel Task A mid-flight while Task B continues undisturbed.
        cancel_a.store(true, Ordering::Release);

        let res_a = th_a.join().unwrap();
        assert!(
            matches!(res_a, Err(ModelError::Cancelled)),
            "cancelled task A must return Cancelled, got: {res_a:?}"
        );
        let out_b = th_b.join().unwrap().expect("survivor task B must succeed");
        assert_eq!(out_b.raw_output["text"], "B:12");

        // Serve Task C immediately after cancel + survivor completion (zero orphans).
        let out_c = host
            .submit_and_stream(make_job(3, "C", 4, Arc::new(AtomicBool::new(false))), |_| {})
            .expect("3rd task C must succeed cleanly");
        assert_eq!(out_c.raw_output["text"], "C:4");
        assert_eq!(host.active_requests(), 0);
    }
}
