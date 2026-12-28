//! Cooperative worker-driven multi-request LLM host (`WorkerLlmHost`) driving pure
//! `#[entrypoint]` operations step-by-step on a single dedicated GPU worker thread with:
//!
//! - **ZERO request-wide `Mutex<AuthorSession>`**: callers submit typed [`LlmWorkerJob`]s over a
//!   non-blocking channel and stream committed [`TextDelta`] events while the worker interleaves
//!   concurrent generations step-for-step!
//! - **ONE shared [`ExecHostCore`]** (ONE pinned weight set, ONE shared VRAM budget, ONE `Engine`
//!   / `varena` authority, ONE project-scoped `LlmPrefixCache`, and ONE atomic LoRA/reclaim engine)
//!   plus O(1) per-lane isolation via [`LaneState`] + `RequestPool::swap_lane` (zero per-token
//!   clones).
//! - **Instant cooperative cancellation & zero orphans**: cancelling one active chat drops its
//!   `Session<'r>` on the next step boundary, releasing its KV buffers back to `varena` right away
//!   so surviving or newly arriving chats can immediately grow into the freed capacity.
//!
//! Strictly `#![forbid(unsafe_code)]`, zero `cozy-runtime` dependency.

#![forbid(unsafe_code)]

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::task::{Context, Poll, Wake, Waker};
use std::time::Instant;

use serde_json::Value;
use strassen::Engine;
use strassen::adapter::LoraSet;
use strassen::author::facade::{LaneState, RequestPool, with_request_pool};
use strassen::author::{
    ArtifactStore, AuthorResult, CancelToken, CheckpointWeightStore, DispatchToken,
    LlmRuntimeStats, OperationRegistry, WeightSlot,
};
use strassen::engine::WarmCacheReclaimGuard;
use strassen::exec::signs::LOOK_EVERY;
use strassen::exec::{BakedWeightCache, compute_lora_set_digest};
use strassen::llm::prelude::TextDelta;
use strassen::tokenizer::Tokenizer;

use crate::entrypoint_pkg::{
    EntrypointMountPlan, EntrypointPrepareHints, SlotMountKind, StagedMediaRegistration,
    StagedVideoRegistration,
};
use crate::error::{ModelError, Result};
use crate::exec_core::{
    ExecHostCore, IdleReclaimReport, ResidencyAtomics, build_engine_budget, initial_request_spec,
    map_author_error, mount_native_llm_checkpoint_slot, stage_entrypoint_media_into_store,
};
use crate::native_llm::{LLM_RUNTIME_RESOURCE_KEY, MountedNativeLlm};
use crate::weights::{VRAM_CAP_BYTES_RESOURCE_KEY, WeightSlots};

const WORKER_LORA_ADAPTER_NAME: &str = "__worker_llm_loras__";

/// Exact GPU memory reclamation breakdown returned by [`WorkerLlmHost::try_reclaim_idle`].
pub type WorkerReclaimReport = IdleReclaimReport;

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
    /// The call's own, for its videos' frames.
    pub folder: Option<PathBuf>,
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
            folder: None,
        }
    }
}

/// What a job says while it runs.
pub enum Heard<'a> {
    Words(&'a TextDelta),
    /// It has no new words, but its card goes on ([`strassen::exec::signs`]): it loads, reads the prompt or writes what isn't shown yet.
    Sign,
}

/// Terminal result returned by [`WorkerLlmHost::submit_and_stream`].
#[derive(Debug, Clone)]
pub struct LlmWorkerOutcome {
    pub raw_output: Value,
    pub output_meta: BTreeMap<String, Value>,
    pub warnings: Vec<Value>,
    pub peak_vram_bytes: u64,
    pub llm_stats: LlmRuntimeStats,
    pub pinned_uploaded_bytes_delta: u64,
    pub pinned_weights_evicted_delta: u64,
    pub resident_pinned_bytes: u64,
    pub cuda_graph_captures_delta: u64,
    pub cuda_graph_replays_delta: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WorkerPhase {
    /// Parked in `cmd_rx.recv()` with zero active tasks and empty deferred queues.
    Idle,
    /// Executing a command, synchronizing LoRAs, admitting/polling tasks, or settling.
    Busy,
    /// Worker loop is exiting or has exited.
    Closed,
}

struct WorkerReclaimGateState {
    phase: WorkerPhase,
    worker_thread: Option<std::thread::ThreadId>,
    reclaim_in_flight: bool,
}

/// Deterministic idle-reclaim synchronizer between `varena`'s `WarmCache` hook and the dedicated
/// `cozy-llm-worker` thread (ZERO wall-clock timeouts, ZERO self-deadlock, ZERO blocking on
/// active LLM tasks).
struct WorkerReclaimGate {
    state: Mutex<WorkerReclaimGateState>,
}

impl WorkerReclaimGate {
    fn new() -> Self {
        Self {
            state: Mutex::new(WorkerReclaimGateState {
                phase: WorkerPhase::Busy,
                worker_thread: None,
                reclaim_in_flight: false,
            }),
        }
    }

    fn bind_worker_thread(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.worker_thread = Some(std::thread::current().id());
        st.phase = WorkerPhase::Busy;
    }

    fn is_idle(&self) -> bool {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.phase == WorkerPhase::Idle && !st.reclaim_in_flight
    }

    fn enter_idle(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.phase != WorkerPhase::Closed {
            st.phase = WorkerPhase::Idle;
        }
    }

    /// Transition `Idle -> Busy`, returning `true` if a `TryReclaimIdle` command was already
    /// pushed onto `cmd_tx` while the worker was marked `Idle`.
    fn enter_busy(&self) -> bool {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.phase != WorkerPhase::Closed {
            st.phase = WorkerPhase::Busy;
        }
        st.reclaim_in_flight
    }

    fn finish_reclaim(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.reclaim_in_flight = false;
    }

    fn close(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.phase = WorkerPhase::Closed;
        st.reclaim_in_flight = false;
    }

    fn try_reclaim_idle(
        &self,
        cmd_tx: &mpsc::Sender<WorkerCmd>,
        target_bytes: usize,
    ) -> WorkerReclaimReport {
        if target_bytes == 0 {
            return WorkerReclaimReport::default();
        }
        let caller = std::thread::current().id();
        let reply_rx = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.worker_thread == Some(caller)
                || st.phase != WorkerPhase::Idle
                || st.reclaim_in_flight
            {
                return WorkerReclaimReport::default();
            }
            let (reply_tx, reply_rx) = mpsc::channel();
            if cmd_tx
                .send(WorkerCmd::TryReclaimIdle {
                    target_bytes,
                    reply_tx,
                })
                .is_err()
            {
                st.phase = WorkerPhase::Closed;
                return WorkerReclaimReport::default();
            }
            st.reclaim_in_flight = true;
            reply_rx
        };
        reply_rx.recv().unwrap_or_default()
    }
}

struct WorkerGateCloseGuard {
    gate: Arc<WorkerReclaimGate>,
    active_count: Arc<AtomicUsize>,
}

impl Drop for WorkerGateCloseGuard {
    fn drop(&mut self) {
        self.active_count.store(0, Ordering::Release);
        self.gate.close();
    }
}

/// RAII guard activating a task's [`LaneState`] on `pool` for the duration of a single `poll()`
/// and unconditionally restoring the idle host lane on normal return OR panic unwind.
struct LaneSwapGuard<'a, 'r> {
    pool: &'a RequestPool<'r>,
    lane: &'a mut LaneState,
}

impl<'a, 'r> LaneSwapGuard<'a, 'r> {
    fn activate(pool: &'a RequestPool<'r>, lane: &'a mut LaneState) -> Self {
        pool.swap_lane(lane);
        Self { pool, lane }
    }
}

impl Drop for LaneSwapGuard<'_, '_> {
    fn drop(&mut self) {
        self.pool.swap_lane(self.lane);
    }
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
    SetVramCapController {
        controller: Option<Arc<strassen::LiveVramCapController>>,
    },
    ApplyLiveVramCap {
        cap_bytes: Option<u64>,
        reply_tx: mpsc::Sender<(u64, u64)>,
    },
    TryReclaimIdle {
        target_bytes: usize,
        reply_tx: mpsc::Sender<WorkerReclaimReport>,
    },
    Shutdown,
}

/// Cooperative single-worker multi-request LLM execution host (`DESIGN.md` / `LLM-REVIEW.md`).
///
/// Shares ONE [`ExecHostCore`] (ONE `Engine`, ONE `LiveExecBackend` / resident pinned weight set,
/// ONE `oom_limit_bytes` budget, and ONE project-scoped `LlmPrefixCache`) across arbitrary
/// concurrent `#[entrypoint]` calls without holding any request-wide mutex across generation.
pub struct WorkerLlmHost {
    // Drop order is safety-critical: `_reclaim_guard` unregisters BEFORE `cmd_tx`/`worker_thread`
    // shuts down so the `varena` WarmCache callback never observes a half-torn-down worker.
    _reclaim_guard: Option<WarmCacheReclaimGuard>,
    engine: Arc<Engine>,
    cmd_tx: mpsc::Sender<WorkerCmd>,
    reclaim_gate: Arc<WorkerReclaimGate>,
    active_count: Arc<AtomicUsize>,
    residency: Arc<ResidencyAtomics>,
    store: Arc<CheckpointWeightStore>,
    baked_cache: Arc<BakedWeightCache>,
    worker_thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl WorkerLlmHost {
    /// Spawn a dedicated cooperative worker thread owning one mounted native LLM [`ExecHostCore`].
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

        let mut default_slot = if plan.default_slot.is_empty() {
            WeightSlot::DEFAULT.to_owned()
        } else {
            plan.default_slot.clone()
        };
        let mut slot_configs = BTreeMap::new();
        let mut session_resources: BTreeMap<String, Arc<dyn Any + Send + Sync>> = BTreeMap::new();
        let mut tokenizers = BTreeMap::new();
        let mut declared_roles = BTreeSet::new();
        let mut native_llm_slot: Option<(String, MountedNativeLlm)> = None;

        for slot in &plan.slots {
            let ckpt_and_comp = weights
                .checkpoint_and_component_by_leaf(&slot.weight_slot)
                .or_else(|| {
                    slot.fallback_weight_slots
                        .iter()
                        .find_map(|s| weights.checkpoint_and_component_by_leaf(s))
                });
            match &slot.kind {
                SlotMountKind::NativeLlm => {
                    let Some((ckpt, comp)) = ckpt_and_comp else {
                        if slot.required {
                            return Err(ModelError::Weights(format!(
                                "missing required native LLM checkpoint slot `{}`",
                                slot.weight_slot
                            )));
                        }
                        continue;
                    };
                    let (mounted, runtime) =
                        mount_native_llm_checkpoint_slot(&store, &slot.slot_name, ckpt, comp)?;
                    default_slot = slot.slot_name.clone();
                    declared_roles.insert(slot.slot_name.clone());
                    slot_configs.insert(slot.slot_name.clone(), mounted.config_json.clone());
                    session_resources
                        .insert(LLM_RUNTIME_RESOURCE_KEY.to_owned(), Arc::new(runtime));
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
        for (k, res) in &plan.extra_resources {
            session_resources.insert(k.clone(), Arc::clone(res));
        }
        for r in &plan.declared_roles {
            declared_roles.insert(r.clone());
        }

        Self::spawn_worker(
            engine,
            cap,
            store,
            default_slot,
            slot_configs,
            session_resources,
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
        let mut declared_roles: BTreeSet<String> = slot_configs.keys().cloned().collect();
        declared_roles.extend(tokenizers.keys().cloned());
        let mut session_resources: BTreeMap<String, Arc<dyn Any + Send + Sync>> = BTreeMap::new();
        if let Some((slot, mounted)) = &native_llm_slot {
            session_resources.insert(
                LLM_RUNTIME_RESOURCE_KEY.to_owned(),
                Arc::new(mounted.runtime(slot, None, None)),
            );
        }
        Self::spawn_worker(
            engine,
            vram_cap_bytes,
            store,
            default_slot.into(),
            slot_configs,
            session_resources,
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
        default_slot: String,
        slot_configs: BTreeMap<String, Value>,
        session_resources: BTreeMap<String, Arc<dyn Any + Send + Sync>>,
        tokenizers: BTreeMap<String, Tokenizer>,
        declared_roles: BTreeSet<String>,
        native_llm_slot: Option<(String, MountedNativeLlm)>,
    ) -> Result<Self> {
        let cap = vram_cap_bytes.filter(|&b| b > 0);
        let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCmd>();
        let (init_tx, init_rx) = mpsc::channel::<Result<()>>();
        let active_count = Arc::new(AtomicUsize::new(0));
        let residency = Arc::new(ResidencyAtomics::default());
        let reclaim_gate = Arc::new(WorkerReclaimGate::new());
        let baked_cache = Arc::new(BakedWeightCache::default());
        store.attach_baked_cache(Arc::clone(&baked_cache));

        let w_engine = Arc::clone(&engine);
        let w_active = Arc::clone(&active_count);
        let w_residency = Arc::clone(&residency);
        let w_gate = Arc::clone(&reclaim_gate);
        let w_store = Arc::clone(&store);
        let w_baked = Arc::clone(&baked_cache);

        let handle = std::thread::Builder::new()
            .name("cozy-llm-worker".into())
            .spawn(move || {
                let init_core = (|| -> Result<ExecHostCore> {
                    if w_engine.is_cuda() {
                        let _ = w_engine.bind_current_thread_context();
                    }
                    let budget = build_engine_budget(&w_engine, cap, 1)?;
                    let spec = initial_request_spec("strassen-llm", "worker", budget);
                    let mut core = ExecHostCore::open_with_store(
                        Arc::clone(&w_engine),
                        w_engine.is_cuda(),
                        cap,
                        w_engine.is_cuda(),
                        None,
                        spec,
                        w_store,
                        Some(w_baked),
                        true,
                        Some(w_residency),
                    )?;
                    core.default_slot = default_slot;
                    core.slot_configs = slot_configs;
                    core.session_resources = session_resources;
                    core.tokenizers = tokenizers;
                    core.declared_roles = declared_roles;
                    core.native_llm_slot = native_llm_slot;
                    Ok(core)
                })();

                let _close_guard = WorkerGateCloseGuard {
                    gate: Arc::clone(&w_gate),
                    active_count: Arc::clone(&w_active),
                };
                let core = match init_core {
                    Ok(c) => {
                        w_gate.bind_worker_thread();
                        w_gate.enter_idle();
                        let _ = init_tx.send(Ok(()));
                        c
                    }
                    Err(e) => {
                        w_gate.close();
                        let _ = init_tx.send(Err(e));
                        return;
                    }
                };

                let state = WorkerLoopState {
                    core,
                    reclaim_gate: w_gate,
                    active_count: w_active,
                };
                run_worker_loop(state, cmd_rx);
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

        let dev = engine.device_ordinal();
        let est_gate = Arc::clone(&reclaim_gate);
        let est_residency = Arc::clone(&residency);
        let hook_gate = Arc::clone(&reclaim_gate);
        let hook_tx = cmd_tx.clone();
        let (ram_gate, ram_tx, ram_residency) = (Arc::clone(&reclaim_gate), cmd_tx.clone(), Arc::clone(&residency));
        let reclaim_guard = Some(engine.register_idle_model(
            format!("gpu{dev}:worker_llm_host"),
            move || {
                if !est_gate.is_idle() {
                    return 0;
                }
                est_residency.total_gpu_bytes() as usize
            },
            move |target_bytes| {
                let _ = hook_gate.try_reclaim_idle(&hook_tx, target_bytes);
                // varena counts the freed slabs itself once their fences complete.
                0
            },
            // A mixture's experts are locked for as long as their slots are on the card, so it goes with them (cr-745).
            move |_| {
                let keeps = ram_gate.is_idle() && ram_residency.host_ram_tier_in_use();
                if keeps {
                    let _ = ram_gate.try_reclaim_idle(&ram_tx, usize::MAX);
                }
                keeps
            },
        ));

        Ok(Self {
            _reclaim_guard: reclaim_guard,
            engine,
            cmd_tx,
            reclaim_gate,
            active_count,
            residency,
            store,
            baked_cache,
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
        self.residency.pinned_bytes()
    }

    /// As [`HostAuthorSession::keeps_host_ram`](crate::author_host::HostAuthorSession::keeps_host_ram).
    pub fn keeps_host_ram(&self) -> bool {
        self.residency.host_ram_tier_in_use()
            || !self.store.adapter_names().is_empty()
            || self.baked_cache.stats().current_bytes > 0
    }

    /// Whether this worker supports host-RAM demotion (releasing GPU pinned weights & arena
    /// buffers cleanly while keeping checkpoint descriptors hot on the host).
    #[inline]
    pub fn supports_host_ram_demotion(&self) -> bool {
        true
    }

    /// Whether this worker currently holds mapped GPU weights or arena allocations.
    pub fn has_mapped_gpu_weights(&self) -> bool {
        self.residency.total_gpu_bytes() > 0
    }

    /// Deterministically reclaim idle pinned weights, arena buffers and cached prefix tensors
    /// without blocking active tasks or using any wall-clock timeout.
    pub fn try_reclaim_idle(&self, target_bytes: usize) -> WorkerReclaimReport {
        self.reclaim_gate
            .try_reclaim_idle(&self.cmd_tx, target_bytes)
    }

    /// Submit one `#[entrypoint]` LLM job to the cooperative worker and stream committed
    /// [`TextDelta`] events live to `told` on the caller's thread (ZERO worker blocking and
    /// ZERO request-wide mutex!), and signs where words are long in coming.
    pub fn submit_and_stream<F>(
        &self,
        job: LlmWorkerJob,
        mut told: F,
    ) -> Result<LlmWorkerOutcome>
    where
        F: FnMut(Heard<'_>),
    {
        let (delta_tx, delta_rx) = mpsc::channel::<TextDelta>();
        let (reply_tx, reply_rx) = mpsc::channel::<Result<LlmWorkerOutcome>>();
        let signs = self.engine.signs();
        let mut seen = signs.given();
        self.cmd_tx
            .send(WorkerCmd::Submit {
                job,
                delta_tx,
                reply_tx,
            })
            .map_err(|_| ModelError::Execution("cozy-llm-worker thread has exited".into()))?;

        // `delta_tx` is dropped by the worker as soon as this task finishes/cancels/errors, so
        // the wait wakes instantaneously per committed token and terminates cleanly.
        loop {
            match delta_rx.recv_timeout(LOOK_EVERY) {
                Ok(delta) => told(Heard::Words(&delta)),
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    let given = signs.given();
                    if given != std::mem::replace(&mut seen, given) {
                        told(Heard::Sign);
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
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

    /// Attach or clear a shared [`strassen::LiveVramCapController`] on this LLM worker (`cr-721` Phase 3).
    pub fn set_vram_cap_controller(
        &self,
        controller: Option<Arc<strassen::LiveVramCapController>>,
    ) {
        let _ = self
            .cmd_tx
            .send(WorkerCmd::SetVramCapController { controller });
    }

    /// Apply a live VRAM cap change on this LLM worker when idle (`cr-721` Phase 3).
    pub fn apply_live_vram_cap(&self, cap_bytes: Option<u64>) -> (u64, u64) {
        let (tx, rx) = mpsc::channel();
        if self
            .cmd_tx
            .send(WorkerCmd::ApplyLiveVramCap {
                cap_bytes,
                reply_tx: tx,
            })
            .is_ok()
        {
            rx.recv().unwrap_or((0, 0))
        } else {
            (0, 0)
        }
    }
}

impl Drop for WorkerLlmHost {
    fn drop(&mut self) {
        self._reclaim_guard = None;
        let _ = self.cmd_tx.send(WorkerCmd::Shutdown);
        if let Ok(mut guard) = self.worker_thread.lock()
            && let Some(handle) = guard.take()
        {
            let _ = handle.join();
        }
    }
}

struct WorkerLoopState {
    core: ExecHostCore,
    reclaim_gate: Arc<WorkerReclaimGate>,
    active_count: Arc<AtomicUsize>,
}

struct ActiveTask<'r> {
    arrived: Instant,
    cancel: Arc<AtomicBool>,
    lane: LaneState,
    reply_tx: mpsc::Sender<Result<LlmWorkerOutcome>>,
    peak_vram_bytes: u64,
    llm_stats: LlmRuntimeStats,
    pinned_uploaded_start: u64,
    pinned_evicted_start: u64,
    graph_caps_start: u64,
    graph_reps_start: u64,
    fut: Pin<Box<dyn Future<Output = AuthorResult<Value>> + 'r>>,
}

/// Chats take turns, unless the card can't hold the state of all: then it would be copied for every token, so the one
/// that came first goes on to its end. One that is canceled doesn't wait.
fn next_task<'r>(active: &mut VecDeque<ActiveTask<'r>>, all_fit: bool) -> Option<ActiveTask<'r>> {
    if all_fit {
        return active.pop_front();
    }
    let canceled = active.iter().position(|task| task.cancel.load(Ordering::Acquire));
    let next = canceled.or_else(|| (0..active.len()).min_by_key(|&at| active[at].arrived));
    active.remove(next?)
}

fn accumulate_llm_stats(dst: &mut LlmRuntimeStats, delta: LlmRuntimeStats) {
    dst.graph_recordings = dst.graph_recordings.saturating_add(delta.graph_recordings);
    dst.graph_reuses = dst.graph_reuses.saturating_add(delta.graph_reuses);
    dst.in_place_kv_writes = dst
        .in_place_kv_writes
        .saturating_add(delta.in_place_kv_writes);
    dst.cow_kv_writes = dst.cow_kv_writes.saturating_add(delta.cow_kv_writes);
    dst.kv_grows = dst.kv_grows.saturating_add(delta.kv_grows);
    dst.prefix_cache_hits = dst.prefix_cache_hits.saturating_add(delta.prefix_cache_hits);
    dst.prefix_cache_misses = dst
        .prefix_cache_misses
        .saturating_add(delta.prefix_cache_misses);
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
    state: &mut WorkerLoopState,
) -> Option<(
    LlmWorkerJob,
    mpsc::Sender<TextDelta>,
    mpsc::Sender<Result<LlmWorkerOutcome>>,
)> {
    match cmd {
        WorkerCmd::Submit {
            job,
            delta_tx,
            reply_tx,
        } => Some((job, delta_tx, reply_tx)),
        WorkerCmd::ForgetProject { project, reply_tx } => {
            let dropped = state.core.forget_project(&project);
            let _ = reply_tx.send(dropped);
            None
        }
        WorkerCmd::ReleaseScratch { reply_tx } => {
            state.core.release_scratch();
            let _ = reply_tx.send(());
            None
        }
        WorkerCmd::Demote { reply_tx } => {
            state.core.demote();
            let _ = reply_tx.send(());
            None
        }
        WorkerCmd::SetVramCapController { controller } => {
            state.core.set_vram_cap_controller(controller);
            None
        }
        WorkerCmd::ApplyLiveVramCap {
            cap_bytes,
            reply_tx,
        } => {
            let out = state.core.apply_live_vram_cap(cap_bytes);
            let _ = reply_tx.send(out);
            None
        }
        WorkerCmd::TryReclaimIdle {
            target_bytes,
            reply_tx,
        } => {
            let report = state.core.reclaim_idle(target_bytes);
            state.reclaim_gate.finish_reclaim();
            let _ = reply_tx.send(report);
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
    let mut artifacts = ArtifactStore::new();
    artifacts.set_folder(job.folder);
    let artifacts = Arc::new(Mutex::new(artifacts));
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
    let (p_up, p_ev, _res_b, g_cap, g_rep) = pool.backend_residency_counters();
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
    let lane = LaneState {
        request_id: Some(req_id),
        authority_scope: LaneState::normalize_authority_scope(job.authority_scope),
        artifacts,
        text_delta_tx: Some(delta_tx),
        slot_config_overrides: job.resolved_slot_configs,
        host_resource_overrides: job.prepared_resources,
        ..LaneState::new(cancel_token)
    };
    Some(ActiveTask {
        arrived: Instant::now(),
        cancel: job.cancel,
        lane,
        reply_tx,
        peak_vram_bytes: start_vram,
        llm_stats: LlmRuntimeStats::default(),
        pinned_uploaded_start: p_up,
        pinned_evicted_start: p_ev,
        graph_caps_start: g_cap,
        graph_reps_start: g_rep,
        fut,
    })
}

fn drain_pending_reclaim_before_work(
    cmd_rx: &mpsc::Receiver<WorkerCmd>,
    gate: &WorkerReclaimGate,
    deferred_cmds: &mut VecDeque<WorkerCmd>,
) {
    while let Ok(queued) = cmd_rx.try_recv() {
        match queued {
            WorkerCmd::TryReclaimIdle { reply_tx, .. } => {
                gate.finish_reclaim();
                let _ = reply_tx.send(WorkerReclaimReport::default());
                break;
            }
            other => deferred_cmds.push_back(other),
        }
    }
}

fn run_worker_loop(mut state: WorkerLoopState, cmd_rx: mpsc::Receiver<WorkerCmd>) {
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
            if let Some(sub) = handle_idle_cmd(cmd, &mut state) {
                deferred_submits.push_back(sub);
            }
        }
        if shutdown_requested {
            break;
        }

        let first_submit = if let Some(sub) = deferred_submits.pop_front() {
            sub
        } else {
            let next_cmd = match cmd_rx.try_recv() {
                Ok(cmd) => Ok(cmd),
                Err(mpsc::TryRecvError::Empty) => {
                    state.reclaim_gate.enter_idle();
                    // Nothing waits, so chats are copied into RAM for when the model leaves the card, and after each tensor of one it
                    // looks whether anything came.
                    let mut copied = false;
                    loop {
                        match cmd_rx.try_recv() {
                            Ok(cmd) => break Ok(cmd),
                            Err(mpsc::TryRecvError::Empty) if state.core.copy_chats_ahead() => copied = true,
                            Err(mpsc::TryRecvError::Empty) => {
                                if copied {
                                    strassen::author::chats_are_copied();
                                }
                                break cmd_rx.recv();
                            }
                            Err(mpsc::TryRecvError::Disconnected) => break Err(mpsc::RecvError),
                        }
                    }
                }
                Err(mpsc::TryRecvError::Disconnected) => Err(mpsc::RecvError),
            };
            let pending_reclaim = state.reclaim_gate.enter_busy();
            match next_cmd {
                Ok(WorkerCmd::Shutdown) | Err(_) => break,
                Ok(cmd) => {
                    let is_reclaim = matches!(cmd, WorkerCmd::TryReclaimIdle { .. });
                    match handle_idle_cmd(cmd, &mut state) {
                        Some(sub) => {
                            if pending_reclaim && !is_reclaim {
                                drain_pending_reclaim_before_work(
                                    &cmd_rx,
                                    &state.reclaim_gate,
                                    &mut deferred_cmds,
                                );
                            }
                            sub
                        }
                        None => continue,
                    }
                }
            }
        };

        // Synchronize the initial job's LoRA stack before entering the cooperative pool.
        let batch_lora_fp = compute_lora_set_digest(&first_submit.0.loras);
        if let Err(err) = state
            .core
            .sync_loras(&first_submit.0.loras, WORKER_LORA_ADAPTER_NAME)
        {
            let (_, delta_tx, reply_tx) = first_submit;
            drop(delta_tx);
            if deferred_cmds.is_empty() && deferred_submits.is_empty() {
                state.reclaim_gate.enter_idle();
            }
            let _ = reply_tx.send(Err(err));
            continue;
        }

        let mut active_had_error = false;
        let engine_ref = Arc::clone(state.core.engine());
        let default_vision_fps = state.core.default_vision_fps();
        let active_counter = Arc::clone(&state.active_count);
        let gate_ref = Arc::clone(&state.reclaim_gate);
        let mut final_reply: Option<(
            mpsc::Sender<Result<LlmWorkerOutcome>>,
            Result<LlmWorkerOutcome>,
        )> = None;

        {
            let mut sess_guard = state.core.session.lock().unwrap_or_else(|e| e.into_inner());
            let dispatch_token = Arc::new(sess_guard.dispatch_token());
            let mut host = state.core.build_base_request_host(&mut sess_guard);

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

                while let Some(mut task) = next_task(&mut active, pool.running_chats_fit()) {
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
                                let dropped = pool.forget_llm_prefix_scope(&project);
                                let _ = reply_tx.send(dropped);
                            }
                            WorkerCmd::SetVramCapController { controller } => {
                                pool.set_vram_cap_controller(controller);
                            }
                            WorkerCmd::ApplyLiveVramCap {
                                cap_bytes,
                                reply_tx,
                            } => {
                                let out = pool.apply_live_vram_cap(cap_bytes);
                                let _ = reply_tx.send(out);
                            }
                            WorkerCmd::TryReclaimIdle { reply_tx, .. } => {
                                gate_ref.finish_reclaim();
                                let _ = reply_tx.send(WorkerReclaimReport::default());
                            }
                            other => deferred_cmds.push_back(other),
                        }
                    }
                    // Apply any out-of-band `Command::SetVramCap` cleanly between token steps
                    // while this worker thread exclusively holds `sess_guard` (`cr-721` Phase 3).
                    pool.apply_pending_live_vram_cap();
                    active_counter.store(active.len() + 1, Ordering::Release);

                    // Instant cancellation check BEFORE polling this lane.
                    if task.cancel.load(Ordering::Acquire) {
                        let reply_tx = task.reply_tx;
                        drop(task.fut);
                        task.lane.text_delta_tx = None;
                        pool.reclaim_dropped_handles();
                        drop(task.lane);
                        active_counter.store(active.len(), Ordering::Release);
                        if active.is_empty() {
                            final_reply = Some((reply_tx, Err(ModelError::Cancelled)));
                        } else {
                            let _ = reply_tx.send(Err(ModelError::Cancelled));
                        }
                        continue;
                    }

                    // Activate this lane in O(1) via a single swap (zero per-token clones);
                    // RAII guard unconditionally swaps the idle lane back even on unwind.
                    let poll_res = {
                        let _lane_guard = LaneSwapGuard::activate(pool, &mut task.lane);
                        let mut cx = Context::from_waker(&waker);
                        strassen::exec::with_request_cancellation(
                            Arc::clone(&task.cancel),
                            || task.fut.as_mut().poll(&mut cx),
                        )
                    };

                    if let Some((used, _)) = engine_ref.mem_info() {
                        task.peak_vram_bytes = task.peak_vram_bytes.max(used);
                    }

                    accumulate_llm_stats(
                        &mut task.llm_stats,
                        std::mem::take(&mut task.lane.llm_stats),
                    );

                    match poll_res {
                        Poll::Pending => {
                            if task.cancel.load(Ordering::Acquire) {
                                let reply_tx = task.reply_tx;
                                drop(task.fut);
                                task.lane.text_delta_tx = None;
                                pool.reclaim_dropped_handles();
                                drop(task.lane);
                                active_counter.store(active.len(), Ordering::Release);
                                if active.is_empty() {
                                    final_reply = Some((reply_tx, Err(ModelError::Cancelled)));
                                } else {
                                    let _ = reply_tx.send(Err(ModelError::Cancelled));
                                }
                            } else {
                                active.push_back(task);
                                active_counter.store(active.len(), Ordering::Release);
                            }
                        }
                        Poll::Ready(res) => {
                            let reply_tx = task.reply_tx;
                            let output_meta = std::mem::take(&mut task.lane.output_meta);
                            let warnings = std::mem::take(&mut task.lane.warnings);
                            let llm_stats = task.llm_stats;
                            let peak_vram_bytes = task.peak_vram_bytes;
                            let p_up = task.pinned_uploaded_start;
                            let p_ev = task.pinned_evicted_start;
                            let g_cap = task.graph_caps_start;
                            let g_rep = task.graph_reps_start;
                            // Drop task future & delta sender FIRST so KV tensors return to the
                            // drop queue immediately AND the caller's `delta_rx` exits cleanly.
                            drop(task.fut);
                            task.lane.text_delta_tx = None;
                            pool.reclaim_dropped_handles();
                            let (p_up_end, p_ev_end, resident_end, g_cap_end, g_rep_end) =
                                pool.backend_residency_counters();
                            drop(task.lane);
                            let mapped = match res {
                                Ok(raw_output) => Ok(LlmWorkerOutcome {
                                    raw_output,
                                    output_meta,
                                    warnings,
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
                            if active.is_empty() {
                                final_reply = Some((reply_tx, mapped));
                            } else {
                                let _ = reply_tx.send(mapped);
                            }
                        }
                    }
                }
                // Drain any live `SetVramCap` that arrived during the final token of the last task
                // before leaving the active pool so it is never orphaned (`cr-721` Phase 3).
                pool.apply_pending_live_vram_cap();
            });
            drop(host);

            if active_had_error {
                sess_guard.drain_ephemeral_keep_pinned();
            } else {
                sess_guard.settle_request_keep_warm(true);
            }
            state.core.sync_residency_locked(&sess_guard);
        }

        state.active_count.store(0, Ordering::Release);
        if deferred_cmds.is_empty() && deferred_submits.is_empty() {
            state.reclaim_gate.enter_idle();
        }
        if let Some((reply_tx, outcome)) = final_reply {
            let _ = reply_tx.send(outcome);
        }
    }

    state.core.demote();
}

#[cfg(test)]
mod tests {
    use super::*;
    use cozy_plugin_spec::ModelInputs;
    use serde::{Deserialize, Serialize};
    use strassen::SmArch;
    use strassen::prelude::{HostTensor, Request, entrypoint};

    #[derive(ModelInputs)]
    #[cozy(
        entrypoint = "coop_step",
        summary = "Synthetic multi-step cooperative worker test"
    )]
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

    #[derive(Debug, Clone, Deserialize, Serialize)]
    struct LaneCfg {
        label: String,
    }

    #[derive(Debug)]
    struct LaneSecret(String);

    #[derive(ModelInputs)]
    #[cozy(
        entrypoint = "lane_iso",
        summary = "Verifies O(1) LaneState isolation across concurrently interleaved tasks"
    )]
    struct LaneIsoInputs {
        expected_label: String,
        expected_width: u32,
        expected_stream_item: u32,
        #[cozy(default = 6, range(1..=64))]
        steps: u32,
    }

    #[entrypoint(package = "_/test-lane-iso")]
    async fn lane_iso(req: &mut Request<'_>, args: LaneIsoInputs) -> AuthorResult<Value> {
        let LaneIsoInputsFields {
            expected_label,
            expected_width,
            expected_stream_item,
            steps,
        } = args.into_fields();
        req.set_stream_item(expected_stream_item as usize);
        req.set_output_meta("owner", serde_json::json!(expected_label));
        for step in 0..steps {
            req.check_cancelled()?;
            // 1. Per-lane slot config override MUST shadow session-shared config without leaking.
            let cfg: LaneCfg = req.config("override_slot")?;
            assert_eq!(cfg.label, expected_label, "slot_config_overrides leaked");
            // 2. Session-shared slot config remains visible underneath lane overrides.
            let shared: LaneCfg = req.config("shared_slot")?;
            assert_eq!(shared.label, "shared_base");
            // 3. Per-lane host resource override MUST remain isolated per lane.
            let secret = req
                .host_resource::<LaneSecret>("lane_secret")
                .expect("lane host_resource override must be visible");
            assert_eq!(secret.0, expected_label, "host_resource_overrides leaked");
            // 4. Per-lane ArtifactStore isolates identically-named staged image `"img0"`.
            let img = req.staged_image("img0")?;
            assert_eq!(
                img.width(),
                expected_width,
                "staged artifact leaked across lanes"
            );
            req.set_output_meta("step", serde_json::json!(step + 1));
            std::thread::sleep(std::time::Duration::from_millis(4));
            YieldOnce(false).await;
        }
        Ok(serde_json::json!({
            "label": expected_label,
            "width": expected_width,
            "stream_item": expected_stream_item,
        }))
    }

    #[derive(ModelInputs)]
    #[cozy(entrypoint = "clips", summary = "Opens one input video after the other")]
    struct ClipsInputs {
        folder: String,
    }

    #[entrypoint(package = "_/test-clips")]
    async fn clips(req: &mut Request<'_>, args: ClipsInputs) -> AuthorResult<Value> {
        use strassen::author::Artifact;
        let ClipsInputsFields { folder } = args.into_fields();
        let files = || std::fs::read_dir(&folder).unwrap().count();
        assert_eq!(files(), 0, "nothing is unpacked before it's asked for");
        let mut seen = Vec::new();
        for id in ["a", "b", "a"] {
            req.release_staged_videos(&[id])?;
            let video = req.staged_video(id)?;
            assert_eq!(req.staged_video(id)?, video);
            assert_eq!(files(), 1, "only this one's frames");
            assert!(video.frame_count() > 0);
            let frame_bytes = video.byte_len() / u64::from(video.frame_count());
            let spool_len = std::fs::read_dir(&folder)
                .unwrap()
                .next()
                .unwrap()
                .unwrap()
                .metadata()
                .unwrap()
                .len();
            assert_eq!(spool_len, video.byte_len());
            seen.push((video.width(), frame_bytes));
        }
        Ok(serde_json::json!(seen))
    }

    #[test]
    fn a_calls_videos_are_unpacked_one_at_a_time_in_its_folder() {
        if !strassen_media::mux::ffmpeg_available() {
            return;
        }
        let (dir, folder) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let staged_videos = [("a", 64), ("b", 32)].map(|(id, width)| {
            let path = dir.path().join(format!("{id}.mp4"));
            let made = std::process::Command::new("ffmpeg")
                .args(["-v", "error", "-f", "lavfi", "-i", &format!("testsrc2=s={width}x32:r=8:d=1"), "-pix_fmt", "yuv420p"])
                .arg(&path)
                .status();
            assert!(made.unwrap().success());
            StagedVideoRegistration { artifact_id: id.into(), path, fps: Some(4.0), min_frames: None, max_frames: None, max_edge: None, video_end: None }
        });
        let store = Arc::new(CheckpointWeightStore::new());
        let host = WorkerLlmHost::open_mounted(Engine::cpu(SmArch::Sm120), None, store, "model", BTreeMap::new(), BTreeMap::new(), None).unwrap();
        let mut registry = OperationRegistry::new();
        registry.register(&CLIPS_REGISTRATION).unwrap();
        let job = LlmWorkerJob {
            request_id: 1,
            package: "_/test-clips".into(),
            entrypoint: "clips".into(),
            expected_schema_hash: Some(CLIPS_REGISTRATION.schema_hash()),
            payload: serde_json::json!({ "folder": folder.path() }),
            decoded_input: None,
            registry: Arc::new(registry),
            authority_scope: None,
            cancel: Arc::new(AtomicBool::new(false)),
            loras: LoraSet::empty_arc(),
            staged_media: Vec::new(),
            staged_media_digests: BTreeMap::new(),
            staged_image_max_edge: None,
            staged_videos: staged_videos.to_vec(),
            resolved_slot_configs: BTreeMap::new(),
            prepared_resources: BTreeMap::new(),
            folder: Some(folder.path().into()),
        };
        let out = host.submit_and_stream(job, |_| {}).unwrap();
        assert_eq!(out.raw_output, serde_json::json!([[64, 64 * 32 * 3], [32, 32 * 32 * 3], [64, 64 * 32 * 3]]));
        assert_eq!(std::fs::read_dir(folder.path()).unwrap().count(), 0, "they go with the call");
    }

    #[test]
    fn worker_llm_host_isolates_concurrent_lane_states_across_interleaved_polls() {
        let dir = tempfile::tempdir().unwrap();
        let img_a_path = dir.path().join("a.png");
        let img_b_path = dir.path().join("b.png");
        std::fs::write(
            &img_a_path,
            strassen_media::image::encode_png_rgb(&vec![10u8; 4 * 4 * 3], 4, 4).unwrap(),
        )
        .unwrap();
        std::fs::write(
            &img_b_path,
            strassen_media::image::encode_png_rgb(&vec![200u8; 6 * 4 * 3], 6, 4).unwrap(),
        )
        .unwrap();

        let engine = Engine::cpu(SmArch::Sm120);
        let store = Arc::new(CheckpointWeightStore::new());
        let mut base_cfgs = BTreeMap::new();
        base_cfgs.insert(
            "shared_slot".to_owned(),
            serde_json::json!({ "label": "shared_base" }),
        );
        base_cfgs.insert(
            "override_slot".to_owned(),
            serde_json::json!({ "label": "session_default" }),
        );
        let host = Arc::new(
            WorkerLlmHost::open_mounted(
                engine,
                None,
                store,
                "model",
                base_cfgs,
                BTreeMap::new(),
                None,
            )
            .expect("open CPU WorkerLlmHost"),
        );

        let mut reg = OperationRegistry::new();
        reg.register(&LANE_ISO_REGISTRATION).unwrap();
        let reg = Arc::new(reg);

        let make_iso_job =
            |req_id: u64, label: &str, width: u32, item: u32, img_path: std::path::PathBuf| {
                let mut slot_cfgs = BTreeMap::new();
                slot_cfgs.insert(
                    "override_slot".to_owned(),
                    serde_json::json!({ "label": label }),
                );
                let mut res: BTreeMap<String, Arc<dyn Any + Send + Sync>> = BTreeMap::new();
                res.insert(
                    "lane_secret".to_owned(),
                    Arc::new(LaneSecret(label.to_owned())),
                );
                LlmWorkerJob {
                    request_id: req_id,
                    package: "_/test-lane-iso".into(),
                    entrypoint: "lane_iso".into(),
                    expected_schema_hash: Some(LANE_ISO_REGISTRATION.schema_hash()),
                    payload: serde_json::json!({
                        "expected_label": label,
                        "expected_width": width,
                        "expected_stream_item": item,
                        "steps": 12,
                    }),
                    decoded_input: None,
                    registry: Arc::clone(&reg),
                    authority_scope: Some(format!("scope-{label}")),
                    cancel: Arc::new(AtomicBool::new(false)),
                    loras: LoraSet::empty_arc(),
                    staged_media: vec![StagedMediaRegistration {
                        artifact_id: "img0".into(),
                        path: img_path,
                        media_type: "image/png".into(),
                    }],
                    staged_media_digests: BTreeMap::new(),
                    staged_image_max_edge: None,
                    staged_videos: Vec::new(),
                    resolved_slot_configs: slot_cfgs,
                    prepared_resources: res,
                    folder: None,
                }
            };

        let h_a = Arc::clone(&host);
        let job_a = make_iso_job(10, "lane-A", 4, 1, img_a_path);
        let th_a = std::thread::spawn(move || h_a.submit_and_stream(job_a, |_| {}));

        let h_b = Arc::clone(&host);
        let job_b = make_iso_job(20, "lane-B", 6, 2, img_b_path);
        let th_b = std::thread::spawn(move || h_b.submit_and_stream(job_b, |_| {}));

        let out_a = th_a.join().unwrap().expect("lane A must succeed");
        let out_b = th_b.join().unwrap().expect("lane B must succeed");
        assert_eq!(out_a.raw_output["label"], "lane-A");
        assert_eq!(out_a.output_meta["owner"], "lane-A");
        assert_eq!(out_a.output_meta["step"], 12);
        assert_eq!(out_b.raw_output["label"], "lane-B");
        assert_eq!(out_b.output_meta["owner"], "lane-B");
        assert_eq!(out_b.output_meta["step"], 12);
    }

    #[test]
    fn worker_llm_host_isolates_text_deltas_stream_items_and_authority_scoped_prefix_cache() {
        use strassen::llm::prelude::{
            Cache, GenerateOptions, Kv, Lm, LmOut, Pos, Stream, Toks,
        };
        use strassen::prelude::{Attn, Causal, Ops, Tokens};

        fn tiny_stream_lm<'g>(
            o: &Ops<'g>,
            t: &Toks<'g>,
            p: &Pos<'g>,
            kv: &mut Kv<'g>,
        ) -> AuthorResult<LmOut<'g>> {
            let emb = t.embed(o, "token_embd", 1.0)?;
            let seq_len = o.shape(emb)?[0];
            let x = o.reshape(emb, [1, seq_len, 4])?;
            let q = o.reshape(x, [1, seq_len, 1, 4])?;
            let k = o.reshape(x, [1, seq_len, 1, 4])?;
            let v = o.reshape(x, [1, seq_len, 1, 4])?;
            let mut attn = Attn::new(1, 1, 4);
            attn.causal = Causal::BottomRight;
            let y = kv.attend(o, 0, Cache::Full, q, Some((k, v)), &attn)?;
            let y_flat = o.reshape(y, [1, seq_len, 4])?;
            let logits = if p.needs_logits() {
                let selected = o.gather_rows(y_flat, p.outputs(), 1)?;
                Some(o.linear("output", selected, 8)?)
            } else {
                None
            };
            Ok(LmOut {
                logits,
                hidden: None,
            })
        }

        const STREAM_LM: Lm = Lm {
            forward: tiny_stream_lm,
            media: None,
            draft: None,
            chat_dialect: None,
        };

        #[derive(ModelInputs)]
        #[cozy(
            entrypoint = "stream_gen",
            summary = "Streams tokens on a reusable session under a specific stream_item"
        )]
        struct StreamGenInputs {
            stream_item: u32,
            #[cozy(default = 3, range(1..=16))]
            max_tokens: u32,
        }

        #[entrypoint(package = "_/test-stream-iso")]
        async fn stream_gen(req: &mut Request<'_>, args: StreamGenInputs) -> AuthorResult<Value> {
            let StreamGenInputsFields {
                stream_item,
                max_tokens,
            } = args.into_fields();
            req.set_stream_item(stream_item as usize);
            let mut s = req.session("model").reusable();
            let prompt = Tokens::from_ids(&[0, 1, 2, 3]);
            let opts = GenerateOptions {
                max_tokens,
                stream: Stream::Parts,
                ..Default::default()
            };
            let generated = req.generate(&mut s, &prompt, &STREAM_LM, &opts).await?;
            Ok(serde_json::json!({
                "text": generated.text,
                "cached": generated.usage.cached,
                "generated": generated.usage.generated,
            }))
        }

        let engine = Engine::cpu(SmArch::Sm120);
        let store = Arc::new(CheckpointWeightStore::new());
        store
            .insert_f32("model", "token_embd.weight", [8, 4], &[0.25_f32; 32])
            .unwrap();
        store
            .insert_f32("model", "output.weight", [8, 4], &[0.5_f32; 32])
            .unwrap();
        let mut cfgs = BTreeMap::new();
        cfgs.insert("model".to_owned(), serde_json::json!({}));
        let mut toks = BTreeMap::new();
        toks.insert(
            "model".to_owned(),
            Tokenizer::from_whitespace_vocab(&["a", "b", "c", "d", "e", "f", "g", "h"]),
        );
        let host = Arc::new(
            WorkerLlmHost::open_mounted(engine, None, store, "model", cfgs, toks, None)
                .expect("open streaming WorkerLlmHost"),
        );

        let mut reg = OperationRegistry::new();
        reg.register(&STREAM_GEN_REGISTRATION).unwrap();
        let reg = Arc::new(reg);

        let make_stream_job = |req_id: u64, scope: &str, item: u32| LlmWorkerJob {
            request_id: req_id,
            package: "_/test-stream-iso".into(),
            entrypoint: "stream_gen".into(),
            expected_schema_hash: Some(STREAM_GEN_REGISTRATION.schema_hash()),
            payload: serde_json::json!({ "stream_item": item, "max_tokens": 3 }),
            decoded_input: None,
            registry: Arc::clone(&reg),
            authority_scope: Some(scope.to_owned()),
            cancel: Arc::new(AtomicBool::new(false)),
            loras: LoraSet::empty_arc(),
            staged_media: Vec::new(),
            staged_media_digests: BTreeMap::new(),
            staged_image_max_edge: None,
            staged_videos: Vec::new(),
            resolved_slot_configs: BTreeMap::new(),
            prepared_resources: BTreeMap::new(),
            folder: None,
        };

        // Run A (proj-A, item=1) and B (proj-B, item=2) concurrently on ONE WorkerLlmHost.
        let h_a = Arc::clone(&host);
        let job_a = make_stream_job(1, "proj-A", 1);
        let th_a = std::thread::spawn(move || {
            let mut items = Vec::new();
            let out = h_a.submit_and_stream(job_a, |heard| if let Heard::Words(d) = heard { items.push(d.item) });
            (out, items)
        });
        let h_b = Arc::clone(&host);
        let job_b = make_stream_job(2, "proj-B", 2);
        let th_b = std::thread::spawn(move || {
            let mut items = Vec::new();
            let out = h_b.submit_and_stream(job_b, |heard| if let Heard::Words(d) = heard { items.push(d.item) });
            (out, items)
        });

        let (res_a, items_a) = th_a.join().unwrap();
        let (res_b, items_b) = th_b.join().unwrap();
        let out_a = res_a.expect("stream A succeeds");
        let out_b = res_b.expect("stream B succeeds");
        assert!(!items_a.is_empty() && items_a.iter().all(|&i| i == 1));
        assert!(!items_b.is_empty() && items_b.iter().all(|&i| i == 2));
        assert_eq!(out_a.llm_stats.last_decode_steps, 2);
        assert_eq!(out_b.llm_stats.last_decode_steps, 2);

        // Forgetting proj-A evicts ONLY proj-A's prefix cache; proj-B still hits!
        assert!(host.forget_project("proj-A") > 0);
        let follow_a = host
            .submit_and_stream(make_stream_job(3, "proj-A", 1), |_| {})
            .unwrap();
        let follow_b = host
            .submit_and_stream(make_stream_job(4, "proj-B", 2), |_| {})
            .unwrap();
        assert_eq!(
            follow_a.raw_output["cached"], 0,
            "proj-A prefix must miss after forget_project(\"proj-A\")"
        );
        assert!(
            follow_b.raw_output["cached"].as_u64().unwrap_or(0) > 0,
            "proj-B prefix must remain isolated and hit after forgetting proj-A"
        );
    }

    /// Two chats of which only one fits took turns, and every token copied both their states.
    #[test]
    fn the_answer_that_came_first_goes_on_when_not_all_fit() {
        let start = Instant::now();
        let came = |second: u64| start + std::time::Duration::from_secs(second);
        // As turns left them: the first one is last in line.
        let mut active: VecDeque<_> = [2, 3, 1]
            .map(|second| {
                let cancel = Arc::new(AtomicBool::new(false));
                ActiveTask {
                    arrived: came(second),
                    lane: LaneState::new(CancelToken::from_flag(Arc::clone(&cancel))),
                    cancel,
                    reply_tx: mpsc::channel().0,
                    peak_vram_bytes: 0,
                    llm_stats: LlmRuntimeStats::default(),
                    pinned_uploaded_start: 0,
                    pinned_evicted_start: 0,
                    graph_caps_start: 0,
                    graph_reps_start: 0,
                    fut: Box::pin(std::future::pending()),
                }
            })
            .into();
        let turns = |active: &mut VecDeque<ActiveTask<'_>>, all_fit| {
            [(); 4].map(|()| {
                let task = next_task(active, all_fit).unwrap();
                let second = (task.arrived - start).as_secs();
                active.push_back(task);
                second
            })
        };
        assert_eq!(turns(&mut active, true), [2, 3, 1, 2]);
        assert_eq!(turns(&mut active, false), [1; 4]);
        active.iter().find(|task| task.arrived == came(3)).unwrap().cancel.store(true, Ordering::Release);
        assert_eq!(turns(&mut active, false), [3; 4], "a canceled one ends at once");
        assert!(next_task(&mut VecDeque::new(), false).is_none());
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
            folder: None,
        };

        let h_a = Arc::clone(&host);
        let job_a = make_job(1, "A", 40, Arc::clone(&cancel_a));
        let th_a = std::thread::spawn(move || h_a.submit_and_stream(job_a, |_| {}));

        let h_b = Arc::clone(&host);
        let job_b = make_job(2, "B", 12, Arc::clone(&cancel_b));
        let th_b = std::thread::spawn(move || h_b.submit_and_stream(job_b, |_| {}));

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

        cancel_a.store(true, Ordering::Release);

        let res_a = th_a.join().unwrap();
        assert!(
            matches!(res_a, Err(ModelError::Cancelled)),
            "cancelled task A must return Cancelled, got: {res_a:?}"
        );
        let out_b = th_b.join().unwrap().expect("survivor task B must succeed");
        assert_eq!(out_b.raw_output["text"], "B:12");

        let out_c = host
            .submit_and_stream(
                make_job(3, "C", 4, Arc::new(AtomicBool::new(false))),
                |_| {},
            )
            .expect("3rd task C must succeed cleanly");
        assert_eq!(out_c.raw_output["text"], "C:4");
        assert_eq!(host.active_requests(), 0);
    }

    #[derive(ModelInputs)]
    #[cozy(entrypoint = "slow_load", summary = "Loads two weights, each read only once the one before was heard of")]
    struct SlowLoadInputs {
        #[cozy(default = 2, range(1..=2))]
        weights: u32,
    }

    #[entrypoint(package = "_/test-slow-load")]
    async fn slow_load(req: &mut Request<'_>, args: SlowLoadInputs) -> AuthorResult<Value> {
        let SlowLoadInputsFields { weights } = args.into_fields();
        let heard = req.host_resource::<Mutex<mpsc::Receiver<()>>>("heard").unwrap();
        for key in ["first", "second"].into_iter().take(weights as usize) {
            let x = req.import(HostTensor::from_f32(&[1.0_f32; 8], [1, 8])?).await?;
            let y = req.compute(&x, |ops, v| ops.linear(key, v, 8)).await?;
            req.readback(&y).await?;
            heard.lock().unwrap().recv_timeout(std::time::Duration::from_secs(60)).expect("a loaded weight is heard of before the first word");
        }
        Ok(serde_json::json!(weights))
    }

    /// The reader goes on only once who waits has heard of the last weight, so this is a load of any length, without a word.
    #[test]
    fn a_chat_that_loads_is_heard_of() {
        let store = Arc::new(CheckpointWeightStore::new());
        for key in ["first.weight", "second.weight"] {
            store.insert_f32("model", key, [8, 8], &[1.0; 64]).unwrap();
        }
        let host = WorkerLlmHost::open_mounted(Engine::cpu(SmArch::Sm120), None, store, "model", BTreeMap::new(), BTreeMap::new(), None).unwrap();
        let mut registry = OperationRegistry::new();
        registry.register(&SLOW_LOAD_REGISTRATION).unwrap();
        let (hear, heard) = mpsc::channel::<()>();
        let job = LlmWorkerJob {
            request_id: 1,
            package: "_/test-slow-load".into(),
            entrypoint: "slow_load".into(),
            expected_schema_hash: Some(SLOW_LOAD_REGISTRATION.schema_hash()),
            payload: serde_json::json!({}),
            decoded_input: None,
            registry: Arc::new(registry),
            authority_scope: None,
            cancel: Arc::new(AtomicBool::new(false)),
            loras: LoraSet::empty_arc(),
            staged_media: Vec::new(),
            staged_media_digests: BTreeMap::new(),
            staged_image_max_edge: None,
            staged_videos: Vec::new(),
            resolved_slot_configs: BTreeMap::new(),
            prepared_resources: BTreeMap::from([("heard".to_owned(), Arc::new(Mutex::new(heard)) as Arc<dyn Any + Send + Sync>)]),
            folder: None,
        };
        let mut signs = 0;
        let out = host.submit_and_stream(job, |heard| match heard {
            Heard::Words(_) => panic!("it says nothing"),
            Heard::Sign => {
                signs += 1;
                let _ = hear.send(());
            }
        });
        assert_eq!(out.unwrap().raw_output, serde_json::json!(2));
        assert_eq!(signs, 2);
    }

    #[derive(ModelInputs)]
    #[cozy(
        entrypoint = "reclaim_linear",
        summary = "Synthetic linear-weight pinning entrypoint for deterministic reclaim tests"
    )]
    struct ReclaimLinearInputs {
        #[cozy(default = 1, range(1..=64))]
        steps: u32,
    }

    #[entrypoint(package = "_/test-reclaim-llm")]
    async fn reclaim_linear(
        req: &mut Request<'_>,
        args: ReclaimLinearInputs,
    ) -> AuthorResult<Value> {
        let ReclaimLinearInputsFields { steps } = args.into_fields();
        let x = req.import(HostTensor::from_f32(&[1.0_f32; 8], [1, 8])?).await?;
        let y = req.compute(&x, |ops, v| ops.linear("proj", v, 8)).await?;
        for _ in 1..steps {
            req.check_cancelled()?;
            YieldOnce(false).await;
        }
        let out = req.readback(&y).await?;
        let sum: f32 = out.to_f32()?.into_iter().sum();
        Ok(serde_json::json!({ "sum": sum }))
    }

    #[test]
    fn worker_llm_host_reclaim_is_deterministic_reports_actual_freed_bytes_and_skips_when_busy() {
        let engine = Engine::cpu(SmArch::Sm120);
        let store = Arc::new(CheckpointWeightStore::new());
        let mut eye = vec![0.0_f32; 8 * 8];
        for i in 0..8 {
            eye[i * 8 + i] = 1.0;
        }
        store
            .insert_f32("model", "proj.weight", [8, 8], &eye)
            .unwrap();
        let expected_pinned_bytes = 8 * 8 * std::mem::size_of::<f32>();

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
        reg.register(&RECLAIM_LINEAR_REGISTRATION).unwrap();
        reg.register(&COOP_STEP_REGISTRATION).unwrap();
        let reg = Arc::new(reg);

        let linear_job = |req_id: u64, steps: u32, cancel: Arc<AtomicBool>| LlmWorkerJob {
            request_id: req_id,
            package: "_/test-reclaim-llm".into(),
            entrypoint: "reclaim_linear".into(),
            expected_schema_hash: Some(RECLAIM_LINEAR_REGISTRATION.schema_hash()),
            payload: serde_json::json!({ "steps": steps }),
            decoded_input: None,
            registry: Arc::clone(&reg),
            authority_scope: None,
            cancel,
            loras: LoraSet::empty_arc(),
            staged_media: Vec::new(),
            staged_media_digests: BTreeMap::new(),
            staged_image_max_edge: None,
            staged_videos: Vec::new(),
            resolved_slot_configs: BTreeMap::new(),
            prepared_resources: BTreeMap::new(),
            folder: None,
        };

        let out = host
            .submit_and_stream(linear_job(1, 1, Arc::new(AtomicBool::new(false))), |_| {})
            .expect("reclaim_linear should succeed");
        assert_eq!(out.raw_output["sum"].as_f64(), Some(8.0));
        assert_eq!(host.active_requests(), 0);
        assert_eq!(host.resident_pinned_bytes(), expected_pinned_bytes as u64);
        assert!(host.has_mapped_gpu_weights());

        let rep = host.try_reclaim_idle(usize::MAX);
        assert_eq!(rep.retired_pinned_bytes, expected_pinned_bytes);
        assert!(rep.total_released_bytes() >= expected_pinned_bytes);
        assert_eq!(host.resident_pinned_bytes(), 0);
        assert!(!host.has_mapped_gpu_weights());

        assert_eq!(
            host.try_reclaim_idle(usize::MAX),
            WorkerReclaimReport::default()
        );

        host.submit_and_stream(linear_job(2, 1, Arc::new(AtomicBool::new(false))), |_| {})
            .expect("second reclaim_linear should succeed");
        assert_eq!(host.resident_pinned_bytes(), expected_pinned_bytes as u64);
        assert_eq!(host.try_reclaim_idle(0), WorkerReclaimReport::default());
        assert_eq!(host.resident_pinned_bytes(), expected_pinned_bytes as u64);

        let cancel_busy = Arc::new(AtomicBool::new(false));
        let busy_job = LlmWorkerJob {
            request_id: 3,
            package: "_/test-coop-llm".into(),
            entrypoint: "coop_step".into(),
            expected_schema_hash: Some(COOP_STEP_REGISTRATION.schema_hash()),
            payload: serde_json::json!({ "tag": "busy", "steps": 128 }),
            decoded_input: None,
            registry: Arc::clone(&reg),
            authority_scope: None,
            cancel: Arc::clone(&cancel_busy),
            loras: LoraSet::empty_arc(),
            staged_media: Vec::new(),
            staged_media_digests: BTreeMap::new(),
            staged_image_max_edge: None,
            staged_videos: Vec::new(),
            resolved_slot_configs: BTreeMap::new(),
            prepared_resources: BTreeMap::new(),
            folder: None,
        };
        let h_busy = Arc::clone(&host);
        let th_busy = std::thread::spawn(move || h_busy.submit_and_stream(busy_job, |_| {}));
        while host.active_requests() == 0 {
            std::thread::yield_now();
        }
        assert_eq!(
            host.try_reclaim_idle(usize::MAX),
            WorkerReclaimReport::default(),
            "reclaim hook must skip immediately while a task is active"
        );
        assert!(host.active_requests() >= 1);
        assert_eq!(host.resident_pinned_bytes(), expected_pinned_bytes as u64);

        cancel_busy.store(true, Ordering::Release);
        let busy_res = th_busy.join().unwrap();
        assert!(matches!(busy_res, Err(ModelError::Cancelled)));
        assert_eq!(host.active_requests(), 0);

        let after_cancel = host.try_reclaim_idle(usize::MAX);
        assert_eq!(after_cancel.retired_pinned_bytes, expected_pinned_bytes);
        assert_eq!(host.resident_pinned_bytes(), 0);

        let self_gate = WorkerReclaimGate::new();
        let (tx, _rx) = mpsc::channel();
        self_gate.bind_worker_thread();
        self_gate.enter_idle();
        assert_eq!(
            self_gate.try_reclaim_idle(&tx, usize::MAX),
            WorkerReclaimReport::default()
        );

        let closed_gate = WorkerReclaimGate::new();
        let (tx2, rx2) = mpsc::channel();
        closed_gate.enter_idle();
        drop(rx2);
        assert_eq!(
            closed_gate.try_reclaim_idle(&tx2, usize::MAX),
            WorkerReclaimReport::default()
        );
    }
}
