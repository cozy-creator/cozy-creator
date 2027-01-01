//! Imperative single-threaded reactor shell for `Engine::NodeScheduler` (`cl-1443`, `cl-1444`, `cr-497`).
//!
//! Owns [`Core`], the permanent 1-worker-per-GPU pool (`0..N-1`), and [`SharedHostWeightPool`] /
//! [`HostRamBudget`] behind one `mpsc` inbox channel (zero two-mutex races!). Dedicated per-worker
//! reader threads + exit watchers push unsolicited Option B frames (`ResidencyReport`, `Nccl*`)
//! and immediate EOF/exit (`Event::WorkerExited`) straight into the reactor inbox.
//! Status and liveness polls read lock-free `RwLock` / `AtomicBool` snapshots without touching `Core`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock, Weak, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use executor_api::{
    AbortNcclComm, Answer, AttachSharedWeightSlab, Cancel, Command as WireCommand,
    DetachSharedWeightSlab, Event as WireEvent, ForgetProject, Frame, GiveBackRam, GpuResidency, Hello,
    InitNcclComm, Invoke, Load, MintNcclUniqueId, NcclBootstrap, PrepareRequest, Release,
    SetVramCap, Start, Yield as WireYield,
};
use platform::ipc::LocalStream;
use platform::shm::SharedSlabRo;

use super::core::{Core, PartialYieldPlan};
use super::event_log::{ReplayReport, SchedulerEventLog};
use super::host_budget::{HostRamBudget, SharedHostWeightPool, SharedSlabLease};
use super::leases::{WorkerLeaseOwner, WorkerLeaseTable};
use super::types::{
    Command as CoreCommand, Event as CoreEvent, ExternalGpuLease, FreeMemory, GpuDeviceInfo,
    GpuState, GpuStatusOverlay, JobSpec, PairwiseTopology, Tick,
};
use crate::arbiter_client::{
    ArbiterClient, ArbiterClientConfig, ArbiterError, ArbiterHooks, ArbiterRuntimeStatus,
    CancelHandle, IdleReleaseOutcome, LeaseGrant, LeaseRequest, PartialYieldOutcome,
    PendingReleaseCompletion, YieldReleaseOutcome,
};
use crate::device_executor::{self, DeviceExecutor};
use crate::sealed_vault::{RootKey, RunKey};
use crate::seam;
use crate::storage::SharedStoreWriter;
use executor_api::{JobId, PhysicalGpuId, ScopeId};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SchedulerReleaseOutcome { NotManaged, Confirmed, Unconfirmed }

struct PendingUnloadConfirm {
    gpu: PhysicalGpuId, owner: WorkerLeaseOwner, constructions: Vec<String>, lease_ids: Vec<String>,
    client: WorkerClient, waiter: Option<(mpsc::Receiver<io::Result<Frame>>, Option<Arc<platform::signal::Signal>>)>,
}

fn hello_confirms_unload(frame: &Frame, constructions: &[String], lease_ids: &[String]) -> bool {
    lease_ids.iter().all(|id| !frame.hello.active_leases.iter().any(|a| a == id))
        && frame.resident_models.as_deref().is_none_or(|models| {
            !models.iter().any(|m| m.tier != executor_api::ResidencyTier::Cold && constructions.iter().any(|c| c == &m.construction))
        })
}

/// Lock-free per-GPU occupancy snapshot exported by the reactor for status and quoting.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct GpuOccupancy {
    pub(crate) gpu: PhysicalGpuId,
    pub(crate) ordinal: u32,
    pub(crate) out_of_service: bool,
    /// Non-empty when this GPU is `Out` due to a worker spawn failure (not actively spawning).
    pub(crate) spawn_fault_reason: Option<String>,
    /// True when a failed spawn on this GPU is eligible for bounded-backoff demand recovery.
    pub(crate) spawn_retryable: bool,
    /// True when the worker exited deterministically during startup/registration (`EndedBeforeStart`)
    /// rather than experiencing lost GPU hardware or a transient OS spawn error (`cr-454`).
    pub(crate) spawn_init_error: bool,
    /// Retained startup stderr tail from a deterministic worker initialization failure (`cr-454`).
    pub(crate) spawn_stderr_tail: Option<String>,
    pub(crate) busy: bool,
    pub(crate) job_id: Option<JobId>,
    pub(crate) root_key: Option<RootKey>,
    pub(crate) run_key: Option<RunKey>,
    pub(crate) worker_pid: Option<u32>,
    pub(crate) birth: Option<platform::process::Birth>,
    pub(crate) worker_incarnation: u64,
}

/// Correlated yield/pause/resume lifecycle event emitted to `config::MACHINE` and optional
/// run-log hooks (`cl-1445`, `cr-497`).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) struct PreemptionLogRecord {
    pub(crate) run_id: String,
    pub(crate) job_id: JobId,
    pub(crate) timestamp_utc: String,
    pub(crate) event: &'static str,
    pub(crate) gpu: PhysicalGpuId,
    pub(crate) next_step: u32,
    pub(crate) total_steps: u32,
}
pub(crate) type PreemptionEventHook = Arc<dyn Fn(&PreemptionLogRecord) + Send + Sync>;

/// Optional metadata associating a scheduled [`JobId`] with Engine's run/root identity.
#[derive(Clone, Debug, Default)]
pub(crate) struct JobMeta {
    pub(crate) root_key: Option<RootKey>,
    pub(crate) run_key: Option<RunKey>,
    pub(crate) parent_run_key: Option<RunKey>,
    /// Ordered ancestor run keys (closest parent -> outermost GPU ancestor / root) so children
    /// spawned across intermediate deviceless CPU workflows still link back to their parked GPU
    /// ancestor (`GEMINI-NEXT-11` §4 #5 Hang 1).
    pub(crate) ancestor_run_keys: Vec<RunKey>,
    /// True when this GPU job executes inside an isolated standalone worker process rather than
    /// the GPU's permanent `cozy-runtime` worker (for example, packages declaring custom GPU
    /// kernels), so live `ShrinkVram` will not falsely confirm from an idle permanent worker.
    pub(crate) uses_standalone_worker: bool,
}

/// Progress callback invoked from a worker's dedicated reader thread during an active `Invoke`.
pub(crate) type ProgressFn = Arc<dyn Fn(u32, &Frame) + Send + Sync>;
/// Request callback invoked from a worker's dedicated reader thread for `Event::Request`.
/// Supports single-hop deferred completion pushes via `Option<&device_executor::AnswerPush>` (`cl-1495`).
pub(crate) type RequestFn = Arc<
    dyn Fn(
            u32,
            &Frame,
            Option<File>,
            Option<&device_executor::AnswerPush>,
        ) -> io::Result<device_executor::SeamReply>
        + Send
        + Sync,
>;
/// Liveness verdict callback invoked by the `cl-1435` evidence-based tracker on permanent worker RPCs.
pub(crate) type LivenessFn = Arc<dyn Fn(&platform::liveness::Report) + Send + Sync>;

/// Which RPC phase of a permanent-worker call failed (`P1-1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WorkerRpcPhase { Start, Load, PrepareRequest, Invoke }
impl WorkerRpcPhase {
    pub(crate) const fn as_str(self) -> &'static str {
        match self { Self::Start => "start", Self::Load => "load", Self::PrepareRequest => "prepare_request", Self::Invoke => "invoke" }
    }
}

/// Captured exit status & stderr tail from reaping a permanent worker (`P1-1`).
#[derive(Debug)]
pub(crate) struct WorkerExitEvidence {
    pub(crate) ended: Option<device_executor::Ended>, pub(crate) stderr_tail: String,
    pub(crate) exit_unproven: Option<String>, pub(crate) reason: String,
}

/// Typed error returned by [`GangGrant::execute_gang`] preserving phase, reuse, exit status,
/// stderr tail, and optional `cl-1435` stall evidence (`P1-1`/`P1-12`).
#[derive(Debug)]
pub(crate) struct WorkerCallError {
    pub(crate) pid: Option<u32>, pub(crate) phase: WorkerRpcPhase,
    pub(crate) reused_worker: bool, pub(crate) channel_lost: bool,
    pub(crate) refusal_code: Option<String>, pub(crate) ended: Option<device_executor::Ended>,
    pub(crate) stderr_tail: String, pub(crate) exit_unproven: Option<String>,
    pub(crate) stalled: Option<device_executor::ExecutorStalled>, pub(crate) message: String,
}

impl WorkerCallError {
    /// True when a reused permanent worker dropped IPC before `Invoke` (`Start`/`Load`/`PrepareRequest`).
    pub(crate) fn is_retryable_pre_invoke_drop(&self) -> bool {
        self.reused_worker && self.channel_lost && self.stalled.is_none()
            && matches!(self.phase, WorkerRpcPhase::Start | WorkerRpcPhase::Load | WorkerRpcPhase::PrepareRequest)
    }
}

impl std::fmt::Display for WorkerCallError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(stalled) = &self.stalled { return write!(f, "{stalled}"); }
        write!(f, "{}", self.message)?;
        if let Some(ended) = &self.ended { write!(f, " (exit: {})", ended.status)?; }
        else if let Some(u) = &self.exit_unproven { write!(f, " (exit unproven: {u})")?; }
        Ok(())
    }
}
impl std::error::Error for WorkerCallError {}

/// Complete execution payload for a Strassen Option B gang job (`world_size >= 1`).
pub(crate) struct GangInvokePayload {
    pub(crate) construction: String,
    pub(crate) start_template: Start,
    pub(crate) load_template: Option<Load>,
    /// Normalized CAS digests required while `construction` stays loaded on a worker incarnation.
    pub(crate) load_lease_digests: BTreeSet<String>,
    /// Extra invocation-only CAS digests (e.g. `plan.sources`) not covered by `load_lease_digests`.
    pub(crate) invoke_extra_digests: BTreeSet<String>,
    pub(crate) prepare: PrepareRequest,
    pub(crate) invoke_template: Invoke,
    pub(crate) slab_lease: Option<SharedSlabLease>,
    pub(crate) load_only: bool,
    /// Cozy's workers, to tell other programs on a GPU from them.
    pub(crate) tenants: crate::memory::Tenants,
    pub(crate) on_progress: Option<ProgressFn>,
    pub(crate) on_request: Option<RequestFn>,
    pub(crate) on_liveness: Option<LivenessFn>,
    /// Optional `(sample_interval, liveness_floor, busy_without_progress_kill_after)` override
    /// (used in unit tests; `None` in production uses `platform::liveness::*` defaults).
    pub(crate) liveness_override: Option<(Duration, Duration, Duration)>,
}

/// Shared reference-counted tracker of active standalone GPU worker processes per GPU.
///
/// Held by both the scheduler reactor and every live [`GpuLease`] / [`GangGrant`] backed by a
/// standalone worker process. Releasing the guard on completion or drop ensures that even if the
/// GPU's idle permanent worker exits mid-run, live `ShrinkVram` continues to refuse confirmation
/// on that GPU until the standalone process actually exits and releases its grant/lease.
#[derive(Clone, Default)]
struct ActiveStandaloneGpus {
    counts: Arc<Mutex<BTreeMap<PhysicalGpuId, usize>>>,
}

impl ActiveStandaloneGpus {
    fn acquire(&self, gpus: &[PhysicalGpuId]) -> StandaloneGpuGuard {
        let mut counts = self.counts.lock().unwrap_or_else(|e| e.into_inner());
        for gpu in gpus {
            *counts.entry(gpu.clone()).or_insert(0) += 1;
        }
        StandaloneGpuGuard {
            counts: Arc::clone(&self.counts),
            gpus: gpus.to_vec(),
        }
    }

    fn is_active_on(&self, gpu: &PhysicalGpuId) -> bool {
        self.counts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(gpu)
            .copied()
            .unwrap_or(0)
            > 0
    }
}

struct StandaloneGpuGuard {
    counts: Arc<Mutex<BTreeMap<PhysicalGpuId, usize>>>,
    gpus: Vec<PhysicalGpuId>,
}

impl Drop for StandaloneGpuGuard {
    fn drop(&mut self) {
        let mut counts = self.counts.lock().unwrap_or_else(|e| e.into_inner());
        for gpu in &self.gpus {
            if let Some(n) = counts.get_mut(gpu) {
                *n = n.saturating_sub(1);
                if *n == 0 {
                    counts.remove(gpu);
                }
            }
        }
    }
}

/// Exclusive 1-GPU + `HostRamBudget` lease granted by [`NodeScheduler`] (used for isolated
/// `.wasm` GPU workers and background warm-set tasks).
#[allow(dead_code)]
pub(crate) struct GpuLease {
    pub(crate) job_id: JobId,
    pub(crate) gpu: PhysicalGpuId,
    pub(crate) ordinal: u32,
    pub(crate) host_ram_credit_bytes: u64,
    pub(crate) yield_flag: Arc<AtomicBool>,
    inbox: mpsc::Sender<InboxMsg>,
    standalone_guard: Option<StandaloneGpuGuard>,
    finished: bool,
}

#[allow(dead_code)]
impl GpuLease {
    pub(crate) fn finish(mut self, ok: bool, detail: impl Into<String>) {
        if !self.finished {
            self.finished = true;
            self.standalone_guard.take();
            let _ = self.inbox.send(InboxMsg::CoreEvent(CoreEvent::JobFinished {
                job_id: self.job_id,
                ok,
                detail: detail.into(),
            }));
        }
    }
}

impl Drop for GpuLease {
    fn drop(&mut self) {
        if !self.finished {
            self.finished = true;
            self.standalone_guard.take();
            let _ = self.inbox.send(InboxMsg::CoreEvent(CoreEvent::JobFinished {
                job_id: self.job_id,
                ok: true,
                detail: String::new(),
            }));
        }
    }
}

/// Outcome of executing one permanent-worker gang attempt via [`GangGrant::execute_gang_with_stderr_end`].
pub(crate) enum GangExecOutcome {
    /// Attempt settled with rank-0 reply frame and primary `stderr.log` end byte offset.
    Settled(Frame, u64),
    /// Attempt yielded cleanly at a step boundary (`terminal == "paused"`). Block on `resume_rx`
    /// to receive the resumed [`GangGrant`] (possibly with a resized GPU width) or terminal error.
    Paused {
        next_step: u32,
        total_steps: u32,
        resume_rx: mpsc::Receiver<Resume>,
    },
}

/// What a paused job hears.
pub(crate) enum Resume {
    /// Others have its GPUs. Not said to one that goes on at once, as one that changes its number of GPUs does.
    Waits,
    Goes(Result<GangGrant, String>),
}

/// Active dispatch grant delivered by [`NodeScheduler`] when `Core` emits `DispatchGangRank`
/// for all `W` ranks of a job (after lazy NCCL comm init and shared-slab attachment complete).
///
/// Works identically for both Option B permanent-worker Strassen gangs (`execute_gang`) and
/// exclusive 1-GPU leases (isolated `.wasm` workers). Dropping without
/// calling [`Self::finish`] or [`Self::execute_gang`] releases the GPUs & host-RAM reservation.
pub(crate) struct GangGrant {
    pub(crate) job_id: JobId,
    pub(crate) gang_gpus: Vec<PhysicalGpuId>,
    pub(crate) ordered_physical_ranks: Vec<u32>,
    pub(crate) host_ram_credit_bytes: u64,
    #[allow(dead_code)]
    pub(crate) vram_budget_bytes: u64,
    /// Hard VRAM ceiling granted by an external GPU lease arbiter (`cr-721`), when active.
    pub(crate) external_vram_cap_bytes: Option<u64>,
    pub(crate) yield_flag: Arc<AtomicBool>,
    parent_paused: Arc<AtomicBool>,
    ranks: Vec<DispatchedRank>,
    inbox: mpsc::Sender<InboxMsg>,
    leases: Arc<WorkerLeaseTable>,
    standalone_gpus: ActiveStandaloneGpus,
    standalone_guard: Mutex<Option<StandaloneGpuGuard>>,
    finished: bool,
}

impl GangGrant {
    pub(crate) fn width(&self) -> u32 {
        self.gang_gpus.len().max(1) as u32
    }

    pub(crate) fn has_permanent_workers(&self) -> bool {
        !self.ranks.is_empty() && self.ranks.len() == self.gang_gpus.len()
    }

    /// Record that this grant is running inside a standalone worker process outside the permanent
    /// worker pool so live `ShrinkVram` refuses confirmation on its GPU(s) until this job exits
    /// (even if the idle permanent worker on the same GPU crashes and restarts).
    pub(crate) fn mark_standalone_worker_active(&self) {
        {
            let mut guard = self
                .standalone_guard
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                *guard = Some(self.standalone_gpus.acquire(&self.gang_gpus));
            }
        }
        let _ = self
            .inbox
            .send(InboxMsg::MarkStandaloneWorkerActive { job_id: self.job_id });
    }

    pub(crate) fn is_resumed(&self) -> bool {
        self.ranks.first().is_some_and(|r| r.resume_state.lock().unwrap_or_else(|e| e.into_inner()).is_some())
    }

    #[allow(dead_code)]
    pub(crate) fn primary_gpu(&self) -> Option<&PhysicalGpuId> {
        self.gang_gpus.first()
    }

    pub(crate) fn primary_ordinal(&self) -> u32 {
        self.ordered_physical_ranks.first().copied().unwrap_or(0)
    }

    pub(crate) fn primary_pid(&self) -> Option<u32> {
        self.ranks.first().and_then(|r| r.pid)
    }

    pub(crate) fn primary_root_path(&self) -> Option<&PathBuf> {
        self.ranks.first().map(|r| &r.root_path)
    }

    pub(crate) fn primary_hello(&self) -> Option<&Hello> {
        self.ranks.first().map(|r| &r.hello)
    }

    pub(crate) fn rank_identities(&self) -> Vec<(PhysicalGpuId, u64, Option<u32>)> {
        self.ranks.iter().map(|r| (r.client.gpu.clone(), r.client.incarnation, r.pid)).collect()
    }

    /// Per-GPU external arbiter VRAM cap (bytes) for `gpu`, falling back to the grant-wide cap
    /// only for single-GPU grants (where `ranks` may be empty for standalone execution) and
    /// returning `None` for multi-rank grants without a matching rank record so callers resolve
    /// the per-ordinal lease cap instead of smearing the gang-wide minimum across siblings.
    pub(crate) fn external_vram_cap_for_gpu(&self, gpu: &PhysicalGpuId) -> Option<u64> {
        if let Some(rank) = self.ranks.iter().find(|r| &r.client.gpu == gpu) {
            let live_cap = rank.client.live_external_vram_cap.load(Ordering::Acquire);
            if live_cap > 0 {
                return Some(live_cap);
            }
            return rank.external_vram_cap_bytes.filter(|&c| c > 0);
        }
        (self.gang_gpus.len() <= 1)
            .then_some(self.external_vram_cap_bytes)
            .flatten()
            .filter(|&c| c > 0)
    }

    /// Fan out `Start`/`Load`/`PrepareRequest`/`Invoke` across all `W` permanent gang workers.
    pub(crate) fn execute_gang(self, payload: GangInvokePayload) -> io::Result<Frame> {
        match self.execute_gang_with_stderr_end(payload)? {
            GangExecOutcome::Settled(frame, _) => Ok(frame),
            GangExecOutcome::Paused { .. } => {
                Err(io::Error::new(io::ErrorKind::Interrupted, "gang paused unexpectedly"))
            }
        }
    }

    /// Fan out across all `W` permanent workers, returning either settled `(frame, stderr_end)` or
    /// [`GangExecOutcome::Paused`] with a resume grant channel when cooperatively yielded (`cr-497`).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn execute_gang_with_stderr_end(self, payload: GangInvokePayload) -> io::Result<GangExecOutcome> {
        self.execute_gang_with_release_hook(payload, |_, _| {})
    }

    /// Like [`Self::execute_gang_with_stderr_end`], invoking `before_release(failed_or_canceled, ok)`
    /// synchronously AFTER all ranks finish and STRICTLY BEFORE sending `JobPaused` or `JobFinished`
    /// to the scheduler reactor (preventing any race with the next job dispatched onto these GPUs).
    pub(crate) fn execute_gang_with_release_hook(
        mut self,
        payload: GangInvokePayload,
        before_release: impl FnOnce(bool, bool),
    ) -> io::Result<GangExecOutcome> {
        self.finished = true;
        let ranks = std::mem::take(&mut self.ranks);
        let stderr_end = AtomicU64::new(0);
        match run_gang_ranks(
            &ranks,
            &payload,
            &self.parent_paused,
            &self.inbox,
            &self.leases,
            Some(&stderr_end),
        ) {
            GangRunResult::Paused { gpu, state, next_step, total_steps } => {
                before_release(false, true);
                let (resume_tx, resume_rx) = mpsc::channel();
                let waits = resume_tx.clone();
                let resume_action = JobAction::OnDispatch(Box::new(move |r| {
                    let _ = resume_tx.send(Resume::Goes(r));
                }));
                if self.inbox.send(InboxMsg::JobPaused {
                    job_id: self.job_id,
                    gpu,
                    state,
                    next_step,
                    total_steps,
                    resume_action,
                    waits: Some(waits),
                }).is_err() {
                    return Err(io::Error::new(
                        io::ErrorKind::BrokenPipe,
                        "node scheduler stopped while pausing job",
                    ));
                }
                Ok(GangExecOutcome::Paused { next_step, total_steps, resume_rx })
            }
            GangRunResult::Settled { ok, detail, result } => {
                let failed_or_canceled = result.as_ref().is_ok_and(|f| {
                    !f.poisoned.is_empty()
                        || f.outcome.as_ref().is_some_and(|o| matches!(o.terminal.as_str(), "failed" | "canceled"))
                });
                before_release(failed_or_canceled, result.is_ok());
                let _ = self.inbox.send(InboxMsg::CoreEvent(CoreEvent::JobFinished {
                    job_id: self.job_id,
                    ok,
                    detail,
                }));
                result.map(|frame| GangExecOutcome::Settled(frame, stderr_end.load(Ordering::Acquire)))
            }
        }
    }

    /// Release an exclusive-lease grant cleanly with explicit `(ok, detail)`.
    pub(crate) fn finish(mut self, ok: bool, detail: impl Into<String>) {
        if !self.finished {
            self.finished = true;
            self.standalone_guard
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take();
            let _ = self.inbox.send(InboxMsg::CoreEvent(CoreEvent::JobFinished {
                job_id: self.job_id,
                ok,
                detail: detail.into(),
            }));
        }
    }
}

impl Drop for GangGrant {
    fn drop(&mut self) {
        if !self.finished {
            self.finished = true;
            self.standalone_guard
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take();
            let _ = self.inbox.send(InboxMsg::CoreEvent(CoreEvent::JobFinished {
                job_id: self.job_id,
                ok: false,
                detail: "grant dropped before completion".into(),
            }));
        }
    }
}

/// Execution mode for a job submitted to [`NodeScheduler::submit_job`].
pub(crate) enum JobAction {
    GangInvoke {
        payload: Box<GangInvokePayload>,
        reply: mpsc::Sender<io::Result<Frame>>,
    },
    ExclusiveLease {
        reply: mpsc::Sender<io::Result<GpuLease>>,
    },
    /// Deferred callback invoked on the reactor's dispatch handoff once `Core` admits the job
    /// (`Ok(GangGrant)`) or fails/cancels it before dispatch (`Err(reason)`). MUST NOT block!
    OnDispatch(Box<dyn FnOnce(Result<GangGrant, String>) + Send>),
}

/// Handle returned immediately upon submitting a job to [`NodeScheduler`].
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) struct SubmittedJob {
    pub(crate) job_id: JobId,
    pub(crate) yield_flag: Arc<AtomicBool>,
}

/// Connected permanent 1-GPU worker returned by [`WorkerSpawner::spawn_worker`].
pub(crate) struct SpawnedWorker {
    pub(crate) hello: Hello, pub(crate) read_stream: LocalStream, pub(crate) writer: Arc<Mutex<LocalStream>>,
    pub(crate) pid: Option<u32>, pub(crate) birth: Option<platform::process::Birth>, pub(crate) root_path: PathBuf,
    pub(crate) executor: Option<DeviceExecutor>, pub(crate) exact: Option<platform::process::Exact>,
    #[cfg(test)] pub(crate) reap_hook: Option<Box<dyn FnOnce() -> bool + Send>>,
    #[cfg(test)] pub(crate) mock_exit_thread: Option<JoinHandle<()>>,
    #[cfg(test)] pub(crate) mock_exit_evidence: Option<Arc<Mutex<Option<WorkerExitEvidence>>>>,
}

impl SpawnedWorker {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        hello: Hello, read_stream: LocalStream, writer: Arc<Mutex<LocalStream>>,
        pid: Option<u32>, birth: Option<platform::process::Birth>, root_path: PathBuf,
        executor: Option<DeviceExecutor>, exact: Option<platform::process::Exact>,
    ) -> Self {
        Self { hello, read_stream, writer, pid, birth, root_path, executor, exact, #[cfg(test)] reap_hook: None, #[cfg(test)] mock_exit_thread: None, #[cfg(test)] mock_exit_evidence: None }
    }
}

/// Pluggable worker spawner separating real OS `gpu-worker` spawns from deterministic mock tests.
pub(crate) trait WorkerSpawner: Send + Sync + 'static {
    /// Whether an embedded/configured Strassen runtime binary is available to spawn permanent
    /// workers. Returns `false` in unit tests without `gpu-worker` so GPUs register immediately
    /// without mutating `worker-incarnations.json`.
    fn has_runtime(&self) -> bool {
        true
    }
    /// Allocate a persisted strictly monotonic incarnation `>= min_incarnation`.
    fn next_incarnation(&self, gpu: &PhysicalGpuId, min_incarnation: u64) -> io::Result<u64>;
    /// Spawn one permanent 1-GPU worker sealed to `gpu` (`CUDA_VISIBLE_DEVICES=<gpu_uuid>`,
    /// `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `NCCL_*=0`, `--worker-incarnation <incarnation>`).
    /// Return `Ok(None)` ONLY when no Strassen runtime binary is available (unit tests without
    /// embedded `gpu-worker`), keeping the GPU available for exclusive-lease jobs.
    fn spawn_worker(
        &self,
        gpu: &PhysicalGpuId,
        ordinal: u32,
        incarnation: u64,
        multi_gpu: bool,
    ) -> io::Result<Option<SpawnedWorker>>;
    /// Optional hook called when a worker reports `Hello` (for sidecar/capability caching).
    fn on_worker_hello(&self, _gpu: &PhysicalGpuId, _hello: &Hello) {}
    /// Whether `gpu`'s free memory is still to be read for the first time: no job goes to it before.
    fn unread(&self, gpu: &PhysicalGpuId) -> bool {
        platform::gpu::first_pass_pending(gpu.as_str())
    }
}

struct PendingReply {
    expected_reply: &'static str,
    request_id: Option<String>,
    tx: mpsc::Sender<io::Result<Frame>>,
    wake: Option<Arc<platform::signal::Signal>>,
}

struct RankCallbacks {
    rank: u32,
    job_id: JobId,
    on_progress: Option<ProgressFn>,
    on_request: Option<RequestFn>,
    gang_progress: Option<Arc<AtomicU64>>,
    /// Gates async `AnswerPush` frames to this invoke's lifetime (`cl-1495`).
    active: Arc<AtomicBool>,
    /// Deferred `in_flight_requests` guards owned by this invoke so early exit/error/forget
    /// always releases `client.in_flight_requests` back to 0 immediately (`cl-1495`).
    in_flight_guards: Arc<Mutex<Vec<Arc<Mutex<Option<InFlightRequestGuard>>>>>>,
    /// Gets the state of a call that pauses.
    paused_state: Arc<Mutex<Option<SharedSlabRo>>>,
}

/// Shared rendezvous for captured exit status & stderr tail populated when a worker exits/reaps.
struct WorkerExitSlot {
    has_executor: bool, root_path: PathBuf, stderr_from: Arc<AtomicU64>,
    state: Mutex<Option<WorkerExitEvidence>>, cv: Condvar,
    #[cfg(test)] mock_exit_evidence: Option<Arc<Mutex<Option<WorkerExitEvidence>>>>,
}

impl WorkerExitSlot {
    fn new(
        has_executor: bool, root_path: PathBuf, stderr_from: Arc<AtomicU64>,
        #[cfg(test)] mock_exit_evidence: Option<Arc<Mutex<Option<WorkerExitEvidence>>>>,
    ) -> Self {
        Self {
            has_executor, root_path, stderr_from, state: Mutex::new(None), cv: Condvar::new(),
            #[cfg(test)] mock_exit_evidence,
        }
    }
    fn resolve(&self, evidence: WorkerExitEvidence) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() { *guard = Some(evidence); self.cv.notify_all(); }
    }
    fn resolve_fallback(&self, reason: &str) {
        #[cfg(test)]
        if let Some(ev) = self.mock_exit_evidence.as_ref().and_then(|m| m.lock().unwrap_or_else(|e| e.into_inner()).take()) {
            self.resolve(ev);
            return;
        }
        let stderr_tail = read_worker_stderr_tail(&self.root_path, self.stderr_from.load(Ordering::Acquire));
        self.resolve(WorkerExitEvidence { ended: None, stderr_tail, exit_unproven: None, reason: reason.to_owned() });
    }
    fn is_resolved(&self) -> bool {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).is_some()
    }
    fn wait_snapshot(&self) -> (Option<device_executor::Ended>, String, Option<String>, String) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while guard.is_none() { guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner()); }
        let ev = guard.as_ref().expect("resolved");
        (
            ev.ended.as_ref().map(|e| device_executor::Ended { status: e.status, stragglers: e.stragglers, oom_killed: e.oom_killed }),
            ev.stderr_tail.clone(), ev.exit_unproven.clone(), ev.reason.clone(),
        )
    }
}

struct RpcLivenessCtx<'a> {
    on_liveness: Option<&'a LivenessFn>, parent_paused: Option<&'a AtomicBool>,
    gang_progress: Option<&'a AtomicU64>,
    sample_interval: Duration, liveness_floor: Duration, busy_without_progress_kill_after: Duration,
}

struct InFlightRequestGuard(Arc<AtomicUsize>);
impl InFlightRequestGuard {
    fn enter(counter: &Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(Arc::clone(counter))
    }
}
impl Drop for InFlightRequestGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Cloneable full-duplex client handle for one live permanent 1-GPU worker.
#[derive(Clone)]
struct WorkerClient {
    gpu: PhysicalGpuId, incarnation: u64, birth: Option<platform::process::Birth>,
    writer: Arc<Mutex<LocalStream>>,
    /// Lock-free cloned socket handle used by `shutdown_with_reason` so the reactor thread
    /// NEVER blocks on `self.writer.lock()` while an `AnswerPush` is writing to a stalled worker.
    shutdown_stream: Option<Arc<LocalStream>>,
    pending_replies: Arc<Mutex<Vec<PendingReply>>>,
    callbacks: Arc<Mutex<BTreeMap<String, RankCallbacks>>>,
    /// Serializes cold `Start` + `Load` idempotency checks ONLY (released before `PrepareRequest`
    /// and `Invoke`) so concurrent shared-LLM jobs on one worker never duplicate `Start`/`Load`.
    setup_lock: Arc<Mutex<()>>,
    /// Last accepted `Command::Start` context on this worker incarnation (`P1-2`).
    started_context: Arc<Mutex<Option<Start>>>,
    /// True once at least one call has begun on this worker incarnation (`P1-1`).
    reused: Arc<AtomicBool>,
    /// Native constructions currently loaded in `gpu-worker` (`constructions`/`weightless_constructions`; preserved across `Start`).
    loaded: Arc<Mutex<BTreeSet<String>>>,
    /// `.wasm` constructions currently loaded in `gpu-worker` (`wasm_constructions`; preserved
    /// across `Start` switches and pruned on `Release` or worker-reported cache eviction).
    wasm_loaded: Arc<Mutex<BTreeSet<String>>>,
    /// Constructions with an in-flight or unconfirmed `Release`; cleared once a FIFO `Hello`
    /// confirms absence so `EvictIdle` can retry ignored releases without keeping `loaded` stale.
    unconfirmed_unloads: Arc<Mutex<BTreeSet<String>>>,
    /// The models it holds, as it last said: what a run that's canceled before it's computed is answered with.
    resident: Arc<Mutex<Vec<executor_api::ResidentModel>>>,
    alive: Arc<AtomicBool>,
    stderr_from: Arc<AtomicU64>, progress_counter: Arc<AtomicU64>,
    /// Count of active `Event::Request` callbacks (e.g. `ModelNeed` fetches) handled by Engine on behalf of this worker.
    in_flight_requests: Arc<AtomicUsize>,
    /// Latest authoritative external arbiter VRAM cap (bytes, `0` = unset) pushed via
    /// `ExternalLeaseGranted` / `SetVramCap`, read under `setup_lock` before sending `Command::Start`
    /// so an in-flight `Start` never clobbers a tighter live cap.
    live_external_vram_cap: Arc<AtomicU64>,
    /// Last `gpu_memory_limit` actually written on the wire via `WireCommand::SetVramCap` (`0` =
    /// never pushed on this worker incarnation). Checked on subsequent `ExternalLeaseGranted` so a
    /// warm worker that previously shrank on an earlier lease cleanly widens back via `SetVramCap`
    /// instead of remaining clamped at the prior lease's cap.
    pushed_vram_cap: Arc<AtomicU64>,
    exit_evidence: Arc<WorkerExitSlot>,
}

impl WorkerClient {
    fn has_blocking_rpc(&self) -> bool {
        self.pending_replies.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|p| p.expected_reply != "hello")
            || !self.callbacks.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }
    fn clear_loaded_constructions(&self, constructions: &[String]) {
        for set in [&self.loaded, &self.wasm_loaded] {
            let mut g = set.lock().unwrap_or_else(|e| e.into_inner());
            for name in constructions { g.remove(name); }
        }
    }
    fn cmd_request_id(cmd: &WireCommand) -> Option<String> {
        match cmd {
            WireCommand::PrepareRequest(p) => Some(p.request_id.clone()),
            WireCommand::Invoke(i) => Some(i.request_id.clone()),
            _ => None,
        }
    }
    fn send_wire(&self, cmd: &WireCommand) -> io::Result<()> {
        let bytes = device_executor::encode_command(cmd)?;
        let mut guard = self.writer.lock().unwrap_or_else(|e| e.into_inner());
        seam::write_body(&mut guard, &bytes)
    }
    /// Atomically latch `canceled` and write `Command::Cancel` under `self.writer` so any
    /// concurrent `PrepareRequest` either precedes `Cancel` on the FIFO stream (guaranteeing the
    /// worker registers `request_id` before seeing `Cancel`) or observes `canceled == true` and
    /// aborts without sending `PrepareRequest`/`Invoke` (`cl-1599`).
    fn send_cancel(&self, canceled: &AtomicBool, job_id: JobId) -> io::Result<()> {
        let bytes = device_executor::encode_command(&WireCommand::Cancel(Cancel {
            request_id: job_id.to_string(),
        }));
        let mut guard = self.writer.lock().unwrap_or_else(|e| e.into_inner());
        canceled.store(true, Ordering::Release);
        seam::write_body(&mut guard, &bytes?)
    }
    fn send_wire_gated(&self, cmd: &WireCommand, cancel_gate: Option<&AtomicBool>) -> io::Result<bool> {
        let bytes = device_executor::encode_command(cmd)?;
        let mut guard = self.writer.lock().unwrap_or_else(|e| e.into_inner());
        if cancel_gate.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Ok(false);
        }
        seam::write_body(&mut guard, &bytes)?;
        Ok(true)
    }
    fn send_with_slab_fd(&self, cmd: &WireCommand, slab: &SharedSlabRo) -> io::Result<()> {
        let bytes = device_executor::encode_command(cmd)?;
        let mut guard = self.writer.lock().unwrap_or_else(|e| e.into_inner());
        seam::write_body(&mut guard, &bytes)?;
        platform::shm::send_slab_fd(&guard, slab).map_err(io::Error::from)
    }
    fn note_progress(&self) {
        self.progress_counter.fetch_add(1, Ordering::AcqRel);
        for p in self.pending_replies.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            if let Some(wake) = &p.wake { wake.set(); }
        }
    }
    fn start_rpc(
        &self, cmd: &WireCommand, slab: Option<&SharedSlabRo>, callbacks: Option<RankCallbacks>, with_wake: bool,
    ) -> io::Result<(Option<String>, &'static str, mpsc::Receiver<io::Result<Frame>>, Option<Arc<platform::signal::Signal>>)> {
        self.start_rpc_gated(cmd, slab, callbacks, with_wake, None)
            .map(|opt| opt.expect("ungated start_rpc never cancels before send"))
    }
    fn start_rpc_gated(
        &self, cmd: &WireCommand, slab: Option<&SharedSlabRo>, callbacks: Option<RankCallbacks>,
        with_wake: bool, cancel_gate: Option<&AtomicBool>,
    ) -> io::Result<Option<(Option<String>, &'static str, mpsc::Receiver<io::Result<Frame>>, Option<Arc<platform::signal::Signal>>)>> {
        if !self.alive.load(Ordering::Acquire) {
            return Err(io::Error::new(io::ErrorKind::BrokenPipe, format!("worker {} (incarnation {}) exited", self.gpu, self.incarnation)));
        }
        let wake = with_wake.then(|| platform::signal::Signal::new().ok().map(Arc::new)).flatten();
        let (req_id, expected_reply, (tx, rx)) = (Self::cmd_request_id(cmd), cmd.name(), mpsc::channel());
        if let (Some(id), Some(cb)) = (&req_id, callbacks) { self.callbacks.lock().unwrap_or_else(|e| e.into_inner()).insert(id.clone(), cb); }
        self.pending_replies.lock().unwrap_or_else(|e| e.into_inner()).push(PendingReply { expected_reply, request_id: req_id.clone(), tx, wake: wake.clone() });
        let sent = match slab {
            Some(slab) => self.send_with_slab_fd(cmd, slab).map(|()| true),
            None => self.send_wire_gated(cmd, cancel_gate),
        };
        match sent {
            Ok(true) => Ok(Some((req_id, expected_reply, rx, wake))),
            Ok(false) => {
                let mut list = self.pending_replies.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(pos) = list.iter().rposition(|p| p.expected_reply == expected_reply && p.request_id == req_id) { list.remove(pos); }
                if let Some(id) = &req_id { self.callbacks.lock().unwrap_or_else(|e| e.into_inner()).remove(id); }
                Ok(None)
            }
            Err(err) => {
                let mut list = self.pending_replies.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(pos) = list.iter().rposition(|p| p.expected_reply == expected_reply && p.request_id == req_id) { list.remove(pos); }
                if let Some(id) = &req_id { self.callbacks.lock().unwrap_or_else(|e| e.into_inner()).remove(id); }
                Err(err)
            }
        }
    }

    fn wait_rpc_observed(
        &self, expected_reply: &'static str, is_invoke: bool,
        rx: &mpsc::Receiver<io::Result<Frame>>, wake: Option<&platform::signal::Signal>,
        liveness: &RpcLivenessCtx<'_>, inbox: &mpsc::Sender<InboxMsg>,
    ) -> io::Result<Frame> {
        let eof = || Err(io::Error::new(io::ErrorKind::UnexpectedEof, format!("worker {} closed before replying to `{}`", self.gpu, expected_reply)));
        if liveness.on_liveness.is_none() {
            match rx.try_recv() {
                Ok(r) => return r,
                Err(mpsc::TryRecvError::Disconnected) => return eof(),
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }
        match (self.birth.as_ref(), wake) {
            (Some(birth), Some(wake)) => {
                let gpu_entries = [self.gpu.as_str().to_owned()];
                let mut sampler = platform::liveness::ProcessSampler::with_gpus(birth.clone(), &gpu_entries);
                let mut tracker = platform::liveness::Tracker::with_floor(Instant::now(), liveness.liveness_floor);
                if is_invoke {
                    // Owner decision (2026-12-18, cl-1435): auto-kill invokes sustaining busy_without_progress past ceiling.
                    tracker = tracker.with_busy_without_progress_kill_after(liveness.busy_without_progress_kill_after);
                }
                let base_progress = self.progress_counter.load(Ordering::Acquire);
                let base_gang_progress = liveness.gang_progress.map_or(0, |g| g.load(Ordering::Acquire));
                let mut last_progress = 0u64;
                let init_rep = tracker.observe(&sampler.sample(0), Instant::now());
                if let Some(cb) = liveness.on_liveness { cb(&init_rep); }
                loop {
                    match rx.try_recv() { Ok(r) => break r, Err(mpsc::TryRecvError::Disconnected) => break eof(), Err(mpsc::TryRecvError::Empty) => {} }
                    let _ = platform::signal::wait_any_for(&[wake.waitable()], Some(liveness.sample_interval));
                    let _ = wake.clear();
                    match rx.try_recv() { Ok(r) => break r, Err(mpsc::TryRecvError::Disconnected) => break eof(), Err(mpsc::TryRecvError::Empty) => {} }
                    let cur_prog = self.progress_counter.load(Ordering::Acquire).saturating_sub(base_progress)
                        .saturating_add(liveness.gang_progress.map_or(0, |g| g.load(Ordering::Acquire).saturating_sub(base_gang_progress)));
                    let obs = if self.in_flight_requests.load(Ordering::Acquire) > 0 {
                        last_progress = cur_prog;
                        platform::liveness::Observation { progress: cur_prog, waits_on: Some("engine request".into()), ..Default::default() }
                    } else if cur_prog > last_progress {
                        last_progress = cur_prog;
                        platform::liveness::Observation { progress: cur_prog, ..Default::default() }
                    } else if liveness.parent_paused.is_some_and(|f| f.load(Ordering::Acquire)) {
                        last_progress = cur_prog;
                        platform::liveness::Observation { progress: cur_prog, waits_on: Some("parent child wait".into()), ..Default::default() }
                    } else {
                        last_progress = cur_prog;
                        sampler.sample(cur_prog)
                    };
                    let report = tracker.observe(&obs, Instant::now());
                    if let Some(cb) = liveness.on_liveness { cb(&report); }
                    if report.is_stalled() {
                        if report.evidence == Some(platform::liveness::Evidence::Exited) { break eof(); }
                        let stalled = device_executor::ExecutorStalled { pid: birth.pid, report };
                        let reason = stalled.to_string();
                        tracing::warn!(gpu = %self.gpu, incarnation = self.incarnation, pid = birth.pid, command = expected_reply, "{reason}; sending KillWorker");
                        self.alive.store(false, Ordering::Release);
                        let _ = inbox.send(InboxMsg::KillWorker { gpu: self.gpu.clone(), incarnation: self.incarnation, reason });
                        break Err(io::Error::new(io::ErrorKind::TimedOut, stalled));
                    }
                }
            }
            _ => rx.recv().unwrap_or_else(|_| eof()),
        }
    }

    fn rpc_observed(
        &self, cmd: &WireCommand, slab: Option<SharedSlabRo>, callbacks: Option<RankCallbacks>,
        liveness: &RpcLivenessCtx<'_>, inbox: &mpsc::Sender<InboxMsg>,
    ) -> io::Result<Frame> {
        self.rpc_observed_gated(cmd, slab, callbacks, liveness, inbox, None)
            .map(|opt| opt.expect("ungated rpc_observed never cancels before send"))
    }

    fn rpc_observed_gated(
        &self, cmd: &WireCommand, slab: Option<SharedSlabRo>, callbacks: Option<RankCallbacks>,
        liveness: &RpcLivenessCtx<'_>, inbox: &mpsc::Sender<InboxMsg>, cancel_gate: Option<&AtomicBool>,
    ) -> io::Result<Option<Frame>> {
        let Some((req_id, expected_reply, rx, wake)) =
            self.start_rpc_gated(cmd, slab.as_ref(), callbacks, self.birth.is_some(), cancel_gate)?
        else {
            return Ok(None);
        };
        drop(slab);
        let res = self.wait_rpc_observed(expected_reply, matches!(cmd, WireCommand::Invoke(_)), &rx, wake.as_deref(), liveness, inbox);
        if let Some(id) = &req_id {
            if let Some(cb) = self.callbacks.lock().unwrap_or_else(|e| e.into_inner()).remove(id) {
                cb.active.store(false, Ordering::Release);
                // Release every deferred request guard owned by this invoke immediately so a
                // forgotten/abandoned child call never leaks `in_flight_requests` into the next invoke.
                let guards = std::mem::take(
                    &mut *cb.in_flight_guards.lock().unwrap_or_else(|e| e.into_inner()),
                );
                for g in guards {
                    g.lock().unwrap_or_else(|e| e.into_inner()).take();
                }
                // Only drain `self.writer` when the worker is still healthy and will be reused;
                // never block teardown waiting on a stalled/killed worker socket.
                if self.alive.load(Ordering::Acquire) {
                    let _drain = self.writer.lock().unwrap_or_else(|e| e.into_inner());
                }
            }
        }
        res.map(Some)
    }

    fn shutdown_with_reason(&self, reason: &str) {
        self.alive.store(false, Ordering::Release);
        // Before the stream closes: the thread that reads it would give that as the reason.
        if !self.exit_evidence.has_executor { self.exit_evidence.resolve_fallback(reason); }
        // Never block the reactor thread on `self.writer.lock()`: shutting down the lock-free
        // cloned handle immediately unblocks any `AnswerPush` stuck in `write_all` with EPIPE.
        if let Some(ref handle) = self.shutdown_stream {
            let _ = handle.shutdown(std::net::Shutdown::Both);
        } else if let Ok(writer) = self.writer.try_lock() {
            let _ = writer.shutdown(std::net::Shutdown::Both);
        }
        for (_, cb) in std::mem::take(&mut *self.callbacks.lock().unwrap_or_else(|e| e.into_inner())) {
            cb.active.store(false, Ordering::Release);
            let guards = std::mem::take(
                &mut *cb.in_flight_guards.lock().unwrap_or_else(|e| e.into_inner()),
            );
            for g in guards {
                g.lock().unwrap_or_else(|e| e.into_inner()).take();
            }
        }
        for p in std::mem::take(&mut *self.pending_replies.lock().unwrap_or_else(|e| e.into_inner())) {
            let _ = p.tx.send(Err(io::Error::new(io::ErrorKind::UnexpectedEof, reason)));
            if let Some(wake) = &p.wake { wake.set(); }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PendingNcclOp { comm_id: u64, comm_generation: u64, gang_gpus: Vec<PhysicalGpuId>, initializing: bool }

fn is_nccl_cuda_error(detail: &str) -> bool {
    if executor_api::is_sticky_cuda_fault(detail) { return true; }
    let lower = detail.to_ascii_lowercase();
    lower.contains("unhandled cuda error") || lower.contains("cuda_context_poisoned") || lower.contains("cuda_error_") || lower.contains("ncclunhandledcudaerror")
}

/// Why a worker is ended for want of the computer's RAM, and the code of what it ran: Calcifer sends that again.
const RAM_TAKEN: &str = "ram_taken";
/// Bounded grace period for a retiring GPU worker to exit cleanly after IPC EOF before escalating
/// to `SIGKILL`.
const WORKER_GRACEFUL_EXIT_TIMEOUT: Duration = Duration::from_secs(2);

struct LeaseReleaseRetirement {
    workers: Vec<(WorkerHandle, String)>,
    rejected_executors: Vec<DeviceExecutor>,
    in_flight_spawns: Vec<JoinHandle<()>>,
    in_flight_reaps: Vec<JoinHandle<bool>>,
}

struct WorkerHandle {
    ordinal: u32,
    incarnation: u64,
    pid: Option<u32>,
    root_path: PathBuf,
    hello: Hello,
    client: Option<WorkerClient>,
    executor: Option<DeviceExecutor>,
    reader_thread: Option<JoinHandle<()>>,
    exit_thread: Option<JoinHandle<()>>,
    pending_nccl: Option<PendingNcclOp>,
    /// The models whose release gives the computer RAM back, by its last report.
    holds_ram: Vec<String>,
    /// What saved chats of models that aren't on its GPU take of the computer's RAM, by that report.
    saved_chats: u64,
    #[cfg(test)]
    reap_hook: Option<Box<dyn FnOnce() -> bool + Send>>,
}

const SPAWN_RETRY_BASE_MS: u64 = 250;
const SPAWN_RETRY_MAX_MS: u64 = 8_000;
/// Maximum consecutive retryable spawn attempts while queued jobs wait on backoff before failing them.
const MAX_QUEUED_SPAWN_RETRIES: u32 = 2;
struct SpawnFailureState {
    reason: String,
    next_incarnation: u64,
    consecutive_failures: u32,
    last_failed_at: Tick,
    retryable: bool,
    init_error: bool,
    stderr_tail: Option<String>,
}
impl SpawnFailureState {
    fn backoff_ms(&self) -> u64 { (SPAWN_RETRY_BASE_MS << self.consecutive_failures.saturating_sub(1).min(5)).min(SPAWN_RETRY_MAX_MS) }
}

struct CommMeta {
    unique_id_b64: String,
    ordered_physical_ranks: Vec<u32>,
}

/// Jobs by their runs, None where it's no run's: those that wait because the computer's RAM is short beside runs' files
/// (`Core::kept_off_idle_gpus`), and those that have a GPU or wait for a call without it.
#[derive(Default)]
pub(crate) struct ShortOfRam {
    pub(crate) waiting: BTreeMap<JobId, Option<RunKey>>,
    pub(crate) running: Vec<Option<RunKey>>,
}

struct PendingJob {
    min_width: u32,
    meta: JobMeta,
    action: JobAction,
    paused: Option<PausedAt>,
}

/// Where a job paused. Its state is only here, in memory without a name, and goes with the job.
struct PausedAt {
    state: SharedSlabRo,
    next_step: u32,
    total_steps: u32,
}

struct ActiveJob {
    min_width: u32,
    meta: JobMeta,
    gang_gpus: Vec<PhysicalGpuId>,
    comm: Option<(u64, u64)>,
    yielded: Arc<AtomicBool>,
    canceled: Arc<AtomicBool>,
    parent_paused: Arc<AtomicBool>,
    /// True when this active job executes inside a standalone worker process (not reachable via
    /// the permanent worker's `SetVramCap` IPC channel).
    uses_standalone_worker: bool,
}

struct IdleTracker {
    active_or_waiting: usize,
    idle_since: Option<Instant>,
    idle_episode: u64,
}

#[derive(Clone, Copy, Debug, Default)]
struct ExternalYieldDrainStatus {
    active_matched: bool,
    any_paused: bool,
}

struct PendingExternalYield {
    lease_id: String,
    any_paused: bool,
    reply: mpsc::Sender<ExternalYieldDrainStatus>,
}

struct PendingIdleLeaseRelease {
    lease_id: Option<String>,
    reply: mpsc::Sender<Option<Option<String>>>,
}

#[derive(Clone, Debug, Default)]
struct ExternalPartialYieldDrainStatus {
    active_matched: bool,
    full_release: bool,
    any_paused: bool,
    released_gpu_indices: Vec<u32>,
    released_gpu_uuids: Vec<String>,
}

struct PendingExternalPartialYield {
    lease_id: String,
    draining_ordinals: Vec<u32>,
    any_paused: bool,
    reply: mpsc::Sender<ExternalPartialYieldDrainStatus>,
}

#[derive(Clone, Debug)]
struct OrdinalShrinkState {
    old_cap: u64,
    awaiting: bool,
    /// True once `WireCommand::SetVramCap(target)` was written to this GPU's live permanent worker,
    /// so rollback on mid-shrink failure/standalone takeover restores `old_cap` on the worker.
    sent_to_worker: bool,
    actual_vram_bytes: Option<u64>,
    failed: bool,
}

struct PendingExternalVramShrink {
    conn_gen: u64,
    lease_id: String,
    cap_seq: u64,
    target_vram_cap_bytes: u64,
    /// Per-ordinal shrink tracking so sibling GPUs never clobber each other.
    ordinals: BTreeMap<u32, OrdinalShrinkState>,
    all_gpus: bool,
}

struct SchedulerArbiterHooks {
    scheduler: Weak<NodeScheduler>,
    on_park_now: Option<Arc<dyn Fn(&str) -> bool + Send + Sync>>,
    unused_for: Option<Arc<dyn Fn() -> Option<Duration> + Send + Sync>>,
}

impl ArbiterHooks for SchedulerArbiterHooks {
    fn runtime_status(&self) -> ArbiterRuntimeStatus {
        let Some(sched) = self.scheduler.upgrade() else {
            return ArbiterRuntimeStatus::default();
        };
        let (has_active_or_waiting_work, idle_duration, idle_episode) = sched.idle_snapshot();
        ArbiterRuntimeStatus {
            active_lease_id: sched.active_external_lease().map(|l| l.lease_id),
            idle_duration,
            idle_episode,
            vram_bytes_used: sched.reported_vram_used_bytes(),
            has_active_or_waiting_work,
        }
    }

    fn on_lease_granted(&self, grant: &LeaseGrant) {
        if let Some(sched) = self.scheduler.upgrade() {
            let _ = sched
                .inbox
                .send(InboxMsg::ExternalLeaseGranted(grant.clone().into()));
        }
    }

    fn on_yield(&self, lease_id: &str, deadline_ms: u64, reason: &str) -> YieldReleaseOutcome {
        let Some(sched) = self.scheduler.upgrade() else {
            return YieldReleaseOutcome::default();
        };
        sched.handle_external_yield(lease_id, deadline_ms, reason)
    }

    fn on_partial_yield(
        &self,
        lease_id: &str,
        deadline_ms: u64,
        reason: &str,
        gpu_indices: &[u32],
        gpu_uuids: &[String],
    ) -> PartialYieldOutcome {
        let Some(sched) = self.scheduler.upgrade() else {
            return PartialYieldOutcome::default();
        };
        sched.handle_external_partial_yield(lease_id, deadline_ms, reason, gpu_indices, gpu_uuids)
    }

    fn after_lease_released(&self) {
        if let Some(sched) = self.scheduler.upgrade() {
            let _ = sched.inbox.send(InboxMsg::ExternalLeaseNotified);
        }
    }

    fn after_partial_yield_released(&self) {
        if let Some(sched) = self.scheduler.upgrade() {
            let _ = sched.inbox.send(InboxMsg::ExternalPartialYieldNotified);
        }
    }

    fn on_expand_available(
        &self,
        lease_id: &str,
        gpu_indices: &[u32],
        gpu_uuids: &[String],
        vram_cap_bytes: u64,
    ) {
        if let Some(sched) = self.scheduler.upgrade() {
            let _ = sched.inbox.send(InboxMsg::ExternalLeaseExpanded {
                lease_id: lease_id.to_owned(),
                gpu_indices: gpu_indices.to_vec(),
                gpu_uuids: gpu_uuids.to_vec(),
                vram_cap_bytes,
            });
        }
    }

    fn on_shrink_vram(
        &self,
        conn_gen: u64,
        lease_id: &str,
        target_vram_cap_bytes: u64,
        deadline_ms: u64,
        reason: &str,
        gpu_indices: &[u32],
        gpu_uuids: &[String],
    ) {
        if let Some(sched) = self.scheduler.upgrade() {
            let _ = sched.inbox.send(InboxMsg::ExternalShrinkVram {
                conn_gen,
                lease_id: lease_id.to_owned(),
                target_vram_cap_bytes,
                deadline_ms,
                reason: reason.to_owned(),
                gpu_indices: gpu_indices.to_vec(),
                gpu_uuids: gpu_uuids.to_vec(),
            });
        }
    }

    fn on_expand_vram(
        &self,
        lease_id: &str,
        new_vram_cap_bytes: u64,
        gpu_indices: &[u32],
        gpu_uuids: &[String],
    ) {
        if let Some(sched) = self.scheduler.upgrade() {
            let _ = sched.inbox.send(InboxMsg::ExternalExpandVram {
                lease_id: lease_id.to_owned(),
                new_vram_cap_bytes,
                gpu_indices: gpu_indices.to_vec(),
                gpu_uuids: gpu_uuids.to_vec(),
            });
        }
    }

    fn on_idle_vram_release(&self) -> Option<(Option<String>, u64)> {
        let sched = self.scheduler.upgrade()?;
        sched.release_external_lease_if_idle()
    }

    fn on_idle_vram_release_outcome(&self) -> Option<IdleReleaseOutcome> {
        let sched = self.scheduler.upgrade()?;
        sched.release_external_lease_if_idle_outcome()
    }

    fn try_complete_pending_release(&self, lease_id: &str) -> PendingReleaseCompletion {
        let Some(sched) = self.scheduler.upgrade() else {
            return PendingReleaseCompletion::Superseded;
        };
        sched.try_complete_pending_release(lease_id)
    }

    fn try_complete_pending_partial_release(
        &self,
        lease_id: &str,
        released_gpu_indices: &[u32],
    ) -> PendingReleaseCompletion {
        let Some(sched) = self.scheduler.upgrade() else {
            return PendingReleaseCompletion::Superseded;
        };
        sched.try_complete_pending_partial_release(lease_id, released_gpu_indices)
    }

    fn unused_for(&self) -> Option<Duration> {
        self.unused_for.as_ref().map_or(Some(Duration::MAX), |unused_for| unused_for())
    }

    fn on_park_now(&self, reason: &str) -> bool {
        self.on_park_now
            .as_ref()
            .is_none_or(|cb| cb(reason))
    }

    fn on_idle_exit_deferred(&self) {
        if let Some(sched) = self.scheduler.upgrade() {
            let _ = sched.inbox.send(InboxMsg::RetryExternalLease);
        }
    }

    fn on_disconnected(&self, reason: &str) {
        if let Some(sched) = self.scheduler.upgrade() {
            sched.handle_arbiter_disconnected(reason);
        }
    }

    fn on_reconnected(&self) {
        if let Some(sched) = self.scheduler.upgrade() {
            let _ = sched.inbox.send(InboxMsg::ArbiterReconnected);
        }
    }
}

enum InboxMsg {
    CoreEvent(CoreEvent),
    Submit {
        spec: JobSpec,
        meta: JobMeta,
        action: JobAction,
        yield_flag: Arc<AtomicBool>,
    },
    JobPaused {
        job_id: JobId,
        gpu: PhysicalGpuId,
        state: SharedSlabRo,
        next_step: u32,
        total_steps: u32,
        resume_action: JobAction,
        waits: Option<mpsc::Sender<Resume>>,
    },
    WorkerSpawned {
        gpu: PhysicalGpuId,
        ordinal: u32,
        incarnation: u64,
        result: io::Result<Option<SpawnedWorker>>,
    },
    WorkerClosed {
        gpu: PhysicalGpuId,
        incarnation: u64,
        reason: String,
    },
    KillWorker {
        gpu: PhysicalGpuId,
        incarnation: u64,
        reason: String,
    },
    NcclInitFailed { comm_id: u64, comm_generation: u64, gang_gpus: Vec<PhysicalGpuId>, gpu: PhysicalGpuId, worker_incarnation: u64, detail: String, poisoned: bool },
    NcclRefused {
        gpu: PhysicalGpuId,
        incarnation: u64,
        detail: String,
        poisoned: bool,
    },
    ForgetProject(String),
    ReleaseConstructions {
        pid: u32,
        constructions: Vec<String>,
        why: &'static str,
        reply: mpsc::Sender<Option<Vec<PendingUnloadConfirm>>>,
    },
    EvictIdle {
        why: &'static str,
        keep: BTreeSet<String>,
        reply: mpsc::Sender<Vec<PendingUnloadConfirm>>,
    },
    ReleaseHostRam {
        files: Option<Vec<u64>>,
        only_for_runs: bool,
        reply: mpsc::Sender<Option<PendingUnloadConfirm>>,
    },
    GiveBackHostRam { ram: GiveBackRam, reply: mpsc::Sender<bool> },
    StopForHostRam { wait: bool, reply: mpsc::Sender<Option<&'static str>> },
    HoldFiles { job_id: JobId, bytes: u64, reply: mpsc::Sender<bool> },
    ShortOfRam { reply: mpsc::Sender<ShortOfRam> },
    /// Released constructions the worker's `Hello` no longer lists.
    UnloadsAnswered {
        client: WorkerClient,
        gone: BTreeSet<String>,
    },
    FreeMemoryRead(Vec<(PhysicalGpuId, FreeMemory)>),
    RefreshIdleNvmlFree {
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        nvml_free_bytes: Option<u64>,
        clear_reclaimable: bool,
    },
    RetireIdleWorkers {
        reply: mpsc::Sender<()>,
    },
    ReleaseParentGpu {
        run_key: RunKey,
        grant_token: String,
        reply: mpsc::Sender<Result<(), String>>,
    },
    ReacquireParentGpu {
        run_key: RunKey,
        grant_token: String,
        reply: mpsc::Sender<Result<(), String>>,
    },
    TryRespawnFailed {
        reply: mpsc::Sender<bool>,
    },
    SpawnRetryDue {
        gpu: PhysicalGpuId,
    },
    KillAllNonblocking { reply: mpsc::Sender<usize> },
    Replay { from_seq: Option<u64>, reply: mpsc::Sender<io::Result<ReplayReport>> },
    AttachArbiter(Arc<ArbiterClient>),
    ExternalLeaseGranted(ExternalGpuLease),
    ExternalLeaseAcquireDone {
        acquire_seq: u64,
        job_id: JobId,
        result: Result<(), ArbiterError>,
    },
    BeginExternalYield {
        lease_id: String,
        reason: String,
        reply: mpsc::Sender<ExternalYieldDrainStatus>,
    },
    FinishExternalYield { lease_id: String },
    RetireWorkersForLeaseRelease {
        reason: String,
        reply: mpsc::Sender<LeaseReleaseRetirement>,
    },
    DrainReapsForLeaseRelease {
        reply: mpsc::Sender<Vec<JoinHandle<bool>>>,
    },
    BeginExternalPartialYield {
        lease_id: String,
        reason: String,
        gpu_indices: Vec<u32>,
        gpu_uuids: Vec<String>,
        reply: mpsc::Sender<ExternalPartialYieldDrainStatus>,
    },
    FinishExternalPartialYield {
        lease_id: String,
        released_gpu_indices: Vec<u32>,
    },
    ExternalPartialYieldNotified,
    ExternalLeaseExpanded {
        lease_id: String,
        gpu_indices: Vec<u32>,
        gpu_uuids: Vec<String>,
        vram_cap_bytes: u64,
    },
    ExternalShrinkVram {
        conn_gen: u64,
        lease_id: String,
        target_vram_cap_bytes: u64,
        deadline_ms: u64,
        reason: String,
        gpu_indices: Vec<u32>,
        gpu_uuids: Vec<String>,
    },
    ExternalExpandVram {
        lease_id: String,
        new_vram_cap_bytes: u64,
        gpu_indices: Vec<u32>,
        gpu_uuids: Vec<String>,
    },
    WorkerVramCapApplied {
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        vram_cap_bytes: u64,
        actual_vram_bytes: u64,
        cap_seq: u64,
    },
    MarkStandaloneWorkerActive {
        job_id: JobId,
    },
    #[cfg(test)]
    PendingVramShrinkCount {
        reply: mpsc::Sender<usize>,
    },
    TryBeginIdleLeaseRelease { reply: mpsc::Sender<Option<Option<String>>> },
    FinishIdleLeaseRelease { lease_id: Option<String> },
    ExternalLeaseNotified,
    RetryExternalLease,
    ArbiterDisconnected { reason: String },
    ArbiterReconnected,
    #[cfg(test)]
    BeforeEachEvent(BeforeEachEvent),
    Shutdown { reply: mpsc::Sender<()> },
}

#[cfg(test)]
type BeforeEachEvent = Box<dyn FnMut(&CoreEvent) + Send>;

/// Verify Option B worker `Hello` identity strictly fail-closed (`cl-1444`).
pub(crate) fn verify_worker_hello(
    expected_gpu: &PhysicalGpuId,
    expected_incarnation: u64,
    hello: &Hello,
) -> Result<(), String> {
    if expected_incarnation == 0 {
        return Err("expected worker_incarnation must be >= 1".into());
    }
    if hello.gpu_uuid != expected_gpu.as_str() {
        return Err(format!(
            "worker Hello.gpu_uuid mismatch: expected {:?}, got {:?}",
            expected_gpu.as_str(),
            hello.gpu_uuid
        ));
    }
    if hello.worker_incarnation != expected_incarnation {
        return Err(format!(
            "worker Hello.worker_incarnation mismatch: expected {expected_incarnation}, got {}",
            hello.worker_incarnation
        ));
    }
    Ok(())
}

struct WorkerLivenessEntry {
    gpu: PhysicalGpuId,
    incarnation: u64,
    birth: Option<platform::process::Birth>,
    alive: Arc<AtomicBool>,
}

/// Imperative single-threaded `Engine::NodeScheduler` reactor handle (`cl-1443`, `cl-1444`).
pub(crate) struct NodeScheduler {
    inbox: mpsc::Sender<InboxMsg>,
    overlays: Arc<RwLock<BTreeMap<PhysicalGpuId, GpuStatusOverlay>>>,
    occupancy: Arc<RwLock<Vec<GpuOccupancy>>>,
    worker_liveness: Arc<RwLock<Vec<WorkerLivenessEntry>>>,
    short_of_memory: Arc<RwLock<BTreeMap<JobId, (PhysicalGpuId, u64, u64)>>>,
    pauses: Arc<RwLock<BTreeSet<(JobId, JobId)>>>,
    short_of_ram: Arc<RwLock<BTreeSet<JobId>>>,
    #[allow(dead_code)]
    host_budget: Arc<HostRamBudget>,
    #[allow(dead_code)]
    shared_pool: SharedHostWeightPool,
    leases: Arc<WorkerLeaseTable>,
    wake: Arc<RwLock<Option<Arc<dyn Fn() + Send + Sync>>>>,
    preemption_hook: Arc<RwLock<Option<PreemptionEventHook>>>,
    active_external_lease: Arc<RwLock<Option<ExternalGpuLease>>>,
    /// True once an external GPU lease arbiter (`--gpu-arbiter-socket`) has been attached.
    arbiter_attached: Arc<AtomicBool>,
    /// Latest per-GPU VRAM share (bytes) from `Welcome.vram_share_bytes` (0 = unset).
    arbiter_vram_share_bytes: Arc<AtomicU64>,
    /// The lease is being given back, and nothing new starts under it.
    lease_asked_back: Arc<AtomicBool>,
    idle_tracker: Arc<Mutex<IdleTracker>>,
    arbiter_client: Arc<Mutex<Option<Arc<ArbiterClient>>>>,
    /// Persistent or standalone GPU worker births whose termination failed to prove exit;
    /// pruned fail-closed via `birth.state() == Ok(State::Gone)`.
    unproven_worker_births: Arc<Mutex<Vec<platform::process::Birth>>>,
    /// PIDs of GPU worker processes currently reported stuck via `Pool::lose`, intersected with
    /// `platform::contain::stuck()` so unrelated non-GPU helper processes never stall GPU leases.
    stuck_gpu_pids: Arc<Mutex<BTreeSet<u32>>>,
    /// True while a lease release is held back waiting for one or more stuck GPU worker processes
    /// to exit.
    pending_worker_teardown: Arc<AtomicBool>,
    #[cfg(test)]
    stuck_probe: Arc<Mutex<Option<Arc<dyn Fn() -> Vec<platform::contain::Stuck> + Send + Sync>>>>,
    #[cfg(test)]
    birth_state_probe: Arc<
        Mutex<
            Option<
                Arc<
                    dyn Fn(&platform::process::Birth) -> io::Result<platform::process::State>
                        + Send
                        + Sync,
                >,
            >,
        >,
    >,
    stopped: Arc<AtomicBool>,
    reactor_thread: Mutex<Option<JoinHandle<()>>>,
}

/// See [`NodeScheduler::hold`].
pub(crate) struct Hold {
    scheduler: Arc<NodeScheduler>,
    hold: u64,
}

impl Drop for Hold {
    fn drop(&mut self) {
        let _ = self.scheduler.inbox.send(InboxMsg::CoreEvent(CoreEvent::HoldClosed { hold: self.hold }));
    }
}

impl NodeScheduler {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn boot(gpus: Vec<GpuDeviceInfo>, topology: PairwiseTopology, host_budget: Arc<HostRamBudget>, spawner: Arc<dyn WorkerSpawner>) -> io::Result<Arc<Self>> {
        Self::boot_with_wal(gpus, topology, host_budget, spawner, None, true)
    }

    #[cfg(test)]
    pub(crate) fn boot_arbiter_managed(
        gpus: Vec<GpuDeviceInfo>,
        topology: PairwiseTopology,
        host_budget: Arc<HostRamBudget>,
        spawner: Arc<dyn WorkerSpawner>,
    ) -> io::Result<Arc<Self>> {
        Self::boot_with_leases(
            gpus,
            topology,
            host_budget,
            spawner,
            None,
            true,
            Arc::new(WorkerLeaseTable::default()),
            true,
        )
    }

    /// Boot `NodeScheduler` with an exclusive atomic WAL (SQLite when `!zero_trace`, RAM-only ring when `zero_trace`).
    pub(crate) fn boot_with_wal(
        gpus: Vec<GpuDeviceInfo>, topology: PairwiseTopology, host_budget: Arc<HostRamBudget>,
        spawner: Arc<dyn WorkerSpawner>, wal_path: Option<PathBuf>, zero_trace: bool,
    ) -> io::Result<Arc<Self>> {
        Self::boot_with_leases(
            gpus,
            topology,
            host_budget,
            spawner,
            wal_path,
            zero_trace,
            Arc::new(WorkerLeaseTable::default()),
            false,
        )
    }

    /// Boot `NodeScheduler` sharing a daemon-wide [`WorkerLeaseTable`] with [`crate::gpu_service::Pool`].
    /// When `arbiter_managed` is true (`--gpu-arbiter-socket`), GPUs boot unleased with zero
    /// permanent workers spawned until `ExternalLeaseGranted`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn boot_with_leases(
        gpus: Vec<GpuDeviceInfo>, topology: PairwiseTopology, host_budget: Arc<HostRamBudget>,
        spawner: Arc<dyn WorkerSpawner>, wal_path: Option<PathBuf>, zero_trace: bool,
        leases: Arc<WorkerLeaseTable>, arbiter_managed: bool,
    ) -> io::Result<Arc<Self>> {
        let wal = SchedulerEventLog::open(wal_path.as_deref(), zero_trace);
        let limit = host_budget.total_budget_bytes();
        let shared_pool = SharedHostWeightPool::with_host_ram_budget(limit, Arc::clone(&host_budget));
        let (tx, rx) = mpsc::channel();
        let overlays = Arc::new(RwLock::new(BTreeMap::new()));
        let occupancy = Arc::new(RwLock::new(Vec::new()));
        let worker_liveness = Arc::new(RwLock::new(Vec::new()));
        let short_of_memory = Arc::new(RwLock::new(BTreeMap::new()));
        let pauses = Arc::new(RwLock::new(BTreeSet::new()));
        let short_of_ram = Arc::new(RwLock::new(BTreeSet::new()));
        let wake: Arc<RwLock<Option<Arc<dyn Fn() + Send + Sync>>>> = Arc::new(RwLock::new(None));
        let preemption_hook: Arc<RwLock<Option<PreemptionEventHook>>> =
            Arc::new(RwLock::new(None));
        let active_external_lease: Arc<RwLock<Option<ExternalGpuLease>>> =
            Arc::new(RwLock::new(None));
        let arbiter_attached = Arc::new(AtomicBool::new(false));
        let arbiter_vram_share_bytes = Arc::new(AtomicU64::new(0));
        let lease_asked_back = Arc::new(AtomicBool::new(false));
        let idle_tracker = Arc::new(Mutex::new(IdleTracker {
            active_or_waiting: 0,
            idle_since: Some(Instant::now()),
            idle_episode: 1,
        }));
        let stopped = Arc::new(AtomicBool::new(false));
        let arbiter_client: Arc<Mutex<Option<Arc<ArbiterClient>>>> = Arc::new(Mutex::new(None));
        let unproven_worker_births = Arc::new(Mutex::new(Vec::new()));
        let stuck_gpu_pids = Arc::new(Mutex::new(BTreeSet::new()));
        let pending_worker_teardown = Arc::new(AtomicBool::new(false));
        #[cfg(test)]
        let stuck_probe: Arc<
            Mutex<Option<Arc<dyn Fn() -> Vec<platform::contain::Stuck> + Send + Sync>>>,
        > = Arc::new(Mutex::new(None));
        #[cfg(test)]
        let birth_state_probe: Arc<
            Mutex<
                Option<
                    Arc<
                        dyn Fn(&platform::process::Birth) -> io::Result<platform::process::State>
                            + Send
                            + Sync,
                    >,
                >,
            >,
        > = Arc::new(Mutex::new(None));
        remove_checkpoint_files(wal_path.as_deref().and_then(Path::parent));

        let mut reactor = Reactor {
            boot_at: Instant::now(),
            core: Core::new(),
            wal,
            #[cfg(test)]
            before_each_event: None,
            gpu_info: gpus.iter().map(|g| (g.gpu.clone(), g.clone())).collect(),
            multi_gpu: gpus.len() > 1,
            spawner,
            inbox_tx: tx.clone(),
            workers: BTreeMap::new(),
            pending_jobs: BTreeMap::new(),
            paused_jobs: BTreeMap::new(),
            active_jobs: BTreeMap::new(),
            yield_flags: BTreeMap::new(),
            suspended_parent_jobs: BTreeMap::new(),
            parent_release_waiters: BTreeMap::new(),
            parent_reacquire_waiters: BTreeMap::new(),
            comm_meta: BTreeMap::new(),
            slab_leases: BTreeMap::new(),
            leases: Arc::clone(&leases),
            overlays: Arc::clone(&overlays),
            occupancy: Arc::clone(&occupancy),
            worker_liveness: Arc::clone(&worker_liveness),
            short_of_memory: Arc::clone(&short_of_memory),
            pauses: Arc::clone(&pauses),
            short_of_ram: Arc::clone(&short_of_ram),
            wake: Arc::clone(&wake),
            preemption_hook: Arc::clone(&preemption_hook),
            active_external_lease: Arc::clone(&active_external_lease),
            arbiter_vram_share_bytes: Arc::clone(&arbiter_vram_share_bytes),
            lease_asked_back: Arc::clone(&lease_asked_back),
            idle_tracker: Arc::clone(&idle_tracker),
            arbiter: None,
            next_acquire_seq: 1,
            lease_acquire_in_flight: None,
            pending_external_yield: None,
            pending_idle_lease_release: None,
            external_yield_reply_pending: false,
            pending_external_partial_yield: None,
            external_partial_yield_reply_pending: false,
            next_vram_cap_seq: 1,
            pending_vram_shrinks: Vec::new(),
            active_standalone_gpus: ActiveStandaloneGpus::default(),
            arbiter_gpu_uuids: BTreeMap::new(),
            upgrade_in_flight: false,
            lease_asked_for: None,
            last_requested_ideal_gpus: 0,
            arbiter_disconnected_reason: None,
            stopped: Arc::clone(&stopped),
            spawning_gpus: BTreeSet::new(),
            readings: BTreeMap::new(),
            known: BTreeMap::new(),
            unread: Vec::new(),
            spawn_failures: BTreeMap::new(),
            hardware_faulted: BTreeSet::new(),
            pending_spawn_retries: BTreeSet::new(),
            stop_signal: platform::signal::Signal::new().ok().map(Arc::new),
            spawn_threads: Vec::new(),
            worker_spawn_threads: Vec::new(),
            job_threads: Vec::new(),
            reap_threads: Vec::new(),
            arbiter_client: Arc::clone(&arbiter_client),
            unproven_worker_births: Arc::clone(&unproven_worker_births),
            stuck_gpu_pids: Arc::clone(&stuck_gpu_pids),
            #[cfg(test)]
            stuck_probe: Arc::clone(&stuck_probe),
            #[cfg(test)]
            birth_state_probe: Arc::clone(&birth_state_probe),
            pending_worker_teardown: Arc::clone(&pending_worker_teardown),
            ended_for_ram: None,
        };
        let tick = reactor.now_tick();
        let boot_cmds = reactor.wal.apply_and_record(
            &mut reactor.core,
            tick,
            CoreEvent::BootTopology {
                gpus,
                topology,
                host_budget_limit_bytes: limit,
                external_lease_required: arbiter_managed,
            },
        );
        reactor.execute_commands(boot_cmds);
        reactor.publish_snapshots();

        let handle = std::thread::Builder::new()
            .name("node-scheduler".into())
            .spawn(move || reactor.run(rx))?;

        Ok(Arc::new(Self {
            inbox: tx,
            overlays,
            occupancy,
            worker_liveness,
            short_of_memory,
            pauses,
            short_of_ram,
            host_budget,
            shared_pool,
            leases,
            wake,
            preemption_hook,
            active_external_lease,
            arbiter_attached,
            arbiter_vram_share_bytes,
            lease_asked_back,
            idle_tracker,
            arbiter_client,
            unproven_worker_births,
            stuck_gpu_pids,
            pending_worker_teardown,
            #[cfg(test)]
            stuck_probe,
            #[cfg(test)]
            birth_state_probe,
            stopped,
            reactor_thread: Mutex::new(Some(handle)),
        }))
    }

    /// Record a GPU worker (persistent or standalone) whose termination did not prove OS exit.
    /// Spawns an event-driven OS exit watcher when a process handle can be opened, and checks the
    /// birth fail-closed at lease-release time until OS state proves `State::Gone`.
    pub(crate) fn record_unproven_worker_exit(&self, birth: platform::process::Birth) {
        record_unproven_birth(&self.unproven_worker_births, &self.arbiter_client, birth);
    }

    /// Track a GPU worker PID observed stuck in the kernel so lease releases wait for it without
    /// letting unrelated non-GPU helper processes stall GPU leases.
    pub(crate) fn record_stuck_gpu_pid(&self, pid: u32) {
        self.stuck_gpu_pids
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(pid);
    }

    /// Clear a GPU worker PID previously recorded via [`Self::record_stuck_gpu_pid`].
    pub(crate) fn clear_stuck_gpu_pid(&self, pid: u32) {
        self.stuck_gpu_pids
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&pid);
    }

    /// Wake the external arbiter client immediately when a previously stuck worker process exits
    /// so any withheld lease release completes without waiting for the next heartbeat tick.
    pub(crate) fn notify_stuck_worker_exited(&self) {
        if let Some(arbiter) = self
            .arbiter_client
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .cloned()
        {
            arbiter.notify_idle_changed();
        }
    }

    #[cfg(test)]
    pub(crate) fn set_stuck_probe_for_test(
        &self,
        probe: Option<Arc<dyn Fn() -> Vec<platform::contain::Stuck> + Send + Sync>>,
    ) {
        *self.stuck_probe.lock().unwrap_or_else(|e| e.into_inner()) = probe;
        self.notify_stuck_worker_exited();
    }

    #[cfg(test)]
    pub(crate) fn set_birth_state_probe_for_test(
        &self,
        probe: Option<
            Arc<
                dyn Fn(&platform::process::Birth) -> io::Result<platform::process::State>
                    + Send
                    + Sync,
            >,
        >,
    ) {
        *self
            .birth_state_probe
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = probe;
        self.notify_stuck_worker_exited();
    }

    fn probe_birth_state(
        &self,
        birth: &platform::process::Birth,
    ) -> io::Result<platform::process::State> {
        #[cfg(test)]
        if let Some(probe) = self
            .birth_state_probe
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .cloned()
        {
            return probe(birth);
        }
        birth.state().map_err(io::Error::from)
    }

    fn stuck_processes(&self) -> Vec<platform::contain::Stuck> {
        #[cfg(test)]
        if let Some(probe) = self
            .stuck_probe
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .cloned()
        {
            return probe();
        }
        platform::contain::stuck()
    }

    /// Returns `true` if any tracked GPU worker process (persistent or standalone) has not yet
    /// proven OS exit — failing closed on unreadable OS process state — or remains reported stuck
    /// by `platform::contain::stuck()`. Unrelated non-GPU helper processes do not stall GPU lease
    /// release. Automatically forgets entries once their OS processes exit.
    fn has_stuck_or_unproven_workers(&self) -> bool {
        {
            let mut births = self
                .unproven_worker_births
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            // Fail closed: keep any entry unless probing OS state explicitly confirms `State::Gone`.
            births.retain(|birth| match self.probe_birth_state(birth) {
                Ok(platform::process::State::Gone) => false,
                Ok(_) => true,
                Err(err) => {
                    tracing::warn!(
                        pid = birth.pid,
                        error = %err,
                        "GPU worker OS process state unreadable; failing closed and withholding lease release"
                    );
                    true
                }
            });
            if !births.is_empty() {
                return true;
            }
        }
        if self
            .stuck_gpu_pids
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty()
        {
            return false;
        }
        let stuck = self.stuck_processes();
        let mut gpu_pids = self
            .stuck_gpu_pids
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        gpu_pids.retain(|pid| stuck.iter().any(|s| s.pid == *pid));
        !gpu_pids.is_empty()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn set_store_writer(&self, writer: SharedStoreWriter) { self.leases.set_store_writer(writer); }
    #[cfg(test)]
    pub(crate) fn worker_leases(&self) -> &Arc<WorkerLeaseTable> { &self.leases }

    pub(crate) fn set_wake_callback(&self, cb: Arc<dyn Fn() + Send + Sync>) {
        *self.wake.write().unwrap_or_else(|e| e.into_inner()) = Some(cb);
    }

    #[cfg(test)]
    pub(crate) fn set_preemption_event_hook(&self, hook: PreemptionEventHook) {
        *self.preemption_hook.write().unwrap_or_else(|e| e.into_inner()) = Some(hook);
    }

    #[cfg(test)]
    pub(crate) fn pending_vram_shrink_count(&self) -> usize {
        let (reply, rx) = mpsc::channel();
        if self.inbox.send(InboxMsg::PendingVramShrinkCount { reply }).is_err() {
            return 0;
        }
        rx.recv().unwrap_or(0)
    }

    /// Connect to an external `cozy-arbiter/1` GPU lease arbiter and gate scheduler dispatches on
    /// active external leases (`cr-721`).
    pub(crate) fn attach_arbiter(
        self: &Arc<Self>,
        config: ArbiterClientConfig,
        on_park_now: Option<Arc<dyn Fn(&str) -> bool + Send + Sync>>,
        unused_for: Option<Arc<dyn Fn() -> Option<Duration> + Send + Sync>>,
    ) -> io::Result<Arc<ArbiterClient>> {
        let hooks = Arc::new(SchedulerArbiterHooks {
            scheduler: Arc::downgrade(self),
            on_park_now,
            unused_for,
        });
        let client = ArbiterClient::connect(config, hooks)?;
        self.arbiter_attached.store(true, Ordering::Release);
        self.arbiter_vram_share_bytes
            .store(client.vram_share_bytes().unwrap_or(0), Ordering::Release);
        *self.arbiter_client.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::clone(&client));
        let _ = self.inbox.send(InboxMsg::AttachArbiter(Arc::clone(&client)));
        self.caught_up();
        Ok(client)
    }

    pub(crate) fn has_arbiter(&self) -> bool {
        self.arbiter_attached.load(Ordering::Acquire)
    }

    /// Stable per-GPU VRAM share (bytes) advertised in `ServerMsg::Welcome.vram_share_bytes`
    /// (`None` when no arbiter is attached or the arbiter omits the field).
    pub(crate) fn arbiter_vram_share_bytes(&self) -> Option<u64> {
        let bytes = self.arbiter_vram_share_bytes.load(Ordering::Acquire);
        (bytes > 0).then_some(bytes)
    }

    #[cfg(test)]
    pub(crate) fn set_arbiter_vram_share_for_test(&self, share: Option<u64>) {
        self.arbiter_vram_share_bytes
            .store(share.unwrap_or(0), Ordering::Release);
    }

    #[cfg(test)]
    pub(crate) fn set_external_lease_for_test(&self, lease: Option<ExternalGpuLease>) {
        match lease {
            Some(lease) => {
                let _ = self.inbox.send(InboxMsg::CoreEvent(
                    CoreEvent::ExternalArbiterConfigured { required: true },
                ));
                let _ = self.inbox.send(InboxMsg::CoreEvent(
                    CoreEvent::ExternalLeaseGranted(lease),
                ));
            }
            None => {
                if let Some(active) = self.active_external_lease() {
                    let _ = self.inbox.send(InboxMsg::CoreEvent(
                        CoreEvent::ExternalLeaseReleased {
                            lease_id: active.lease_id,
                        },
                    ));
                }
            }
        }
        self.caught_up();
    }

    pub(crate) fn active_external_lease(&self) -> Option<ExternalGpuLease> {
        self.active_external_lease
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub(crate) fn idle_snapshot(&self) -> (bool, Duration, u64) {
        let guard = self.idle_tracker.lock().unwrap_or_else(|e| e.into_inner());
        let has_work = guard.active_or_waiting > 0;
        let idle = match (has_work, guard.idle_since) {
            (false, Some(since)) => since.elapsed(),
            _ => Duration::ZERO,
        };
        (has_work, idle, guard.idle_episode)
    }

    /// Sum of reported resident/pinned/communicator VRAM bytes across all GPUs.
    pub(crate) fn reported_vram_used_bytes(&self) -> u64 {
        self.overlays
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|ov| {
                ov.varena_pinned_bytes
                    .saturating_add(ov.varena_reclaimable_bytes)
                    .saturating_add(ov.nccl_comm_bytes)
            })
            .fold(0u64, u64::saturating_add)
    }

    /// Sum of reported VRAM bytes across GPUs matching `ordinals`.
    fn reported_vram_used_bytes_on_ordinals(&self, ordinals: &[u32]) -> u64 {
        let target: BTreeSet<u32> = ordinals.iter().copied().collect();
        let gpus: BTreeSet<PhysicalGpuId> = self
            .gpu_occupancy()
            .into_iter()
            .filter(|o| target.contains(&o.ordinal))
            .map(|o| o.gpu)
            .collect();
        self.overlays
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|(g, _)| gpus.contains(*g))
            .map(|(_, ov)| {
                ov.varena_pinned_bytes
                    .saturating_add(ov.varena_reclaimable_bytes)
                    .saturating_add(ov.nccl_comm_bytes)
            })
            .fold(0u64, u64::saturating_add)
    }

    /// Cleanly terminate and reap every live, buffered, or in-flight-spawning GPU worker whose
    /// GPU is no longer actively leased, returning those GPUs to unleased strictly BEFORE
    /// `ClientMsg::Released` / `ClientMsg::Release` / `ClientMsg::PartialReleased` is sent to the
    /// external arbiter.
    ///
    /// Returns `true` ONLY when every retired worker process proved OS exit AND no persistent or
    /// standalone GPU worker process remains reported by `platform::contain::stuck()`. When
    /// `false`, the caller withholds `Released` / `Release` / `PartialReleased` without blocking
    /// the arbiter loop and finishes the release automatically once the last stuck process exits.
    fn retire_workers_for_external_release(&self, reason: &str) -> bool {
        let (reply, rx) = mpsc::channel();
        if self
            .inbox
            .send(InboxMsg::RetireWorkersForLeaseRelease {
                reason: reason.to_owned(),
                reply,
            })
            .is_err()
        {
            return false;
        }
        let Ok(retirement) = rx.recv() else {
            return false;
        };
        let LeaseReleaseRetirement {
            workers,
            rejected_executors,
            in_flight_spawns,
            in_flight_reaps,
        } = retirement;
        let reapers_ok = AtomicBool::new(true);
        let unproven_births = &self.unproven_worker_births;
        let arbiter_client = &self.arbiter_client;
        if !workers.is_empty()
            || !rejected_executors.is_empty()
            || !in_flight_spawns.is_empty()
            || !in_flight_reaps.is_empty()
        {
            std::thread::scope(|scope| {
                for (w, why) in workers {
                    let ok = &reapers_ok;
                    scope.spawn(move || {
                        if !finish_reaping_worker(w, why, true, unproven_births, arbiter_client) {
                            ok.store(false, Ordering::Release);
                        }
                    });
                }
                for ex in rejected_executors {
                    let ok = &reapers_ok;
                    scope.spawn(move || {
                        let birth = ex.birth.clone();
                        if let Err(err) = ex.terminate_gracefully(WORKER_GRACEFUL_EXIT_TIMEOUT) {
                            tracing::error!(
                                "rejected GPU worker OS exit not proven during lease release: {err}"
                            );
                            record_unproven_birth(unproven_births, arbiter_client, birth);
                            ok.store(false, Ordering::Release);
                        }
                    });
                }
                for h in in_flight_reaps {
                    let ok = &reapers_ok;
                    scope.spawn(move || {
                        if h.thread().id() != std::thread::current().id() {
                            if !matches!(h.join(), Ok(true)) {
                                ok.store(false, Ordering::Release);
                            }
                        }
                    });
                }
                for h in in_flight_spawns {
                    scope.spawn(move || {
                        if h.thread().id() != std::thread::current().id() {
                            let _ = h.join();
                        }
                    });
                }
            });
        }
        // Unconditionally drain any `reap_threads` spawned while handling concurrent
        // `WorkerClosed` or late `WorkerSpawned` messages queued behind `RetireWorkersForLeaseRelease`
        // (even if the spawn thread already exited before retirement ran) so zero worker processes
        // survive past `ClientMsg::Released` / `ClientMsg::Release`.
        let (drain_reply, drain_rx) = mpsc::channel();
        if self
            .inbox
            .send(InboxMsg::DrainReapsForLeaseRelease { reply: drain_reply })
            .is_err()
        {
            return false;
        }
        match drain_rx.recv() {
            Ok(reaps) => {
                for h in reaps {
                    if h.thread().id() != std::thread::current().id()
                        && !matches!(h.join(), Ok(true))
                    {
                        reapers_ok.store(false, Ordering::Release);
                    }
                }
            }
            Err(_) => return false,
        }
        reapers_ok.load(Ordering::Acquire) && !self.has_stuck_or_unproven_workers()
    }

    fn try_complete_pending_release(&self, lease_id: &str) -> PendingReleaseCompletion {
        if !self
            .active_external_lease()
            .is_some_and(|l| l.lease_id == lease_id)
        {
            return PendingReleaseCompletion::Superseded;
        }
        let (drain_reply, drain_rx) = mpsc::channel();
        if self
            .inbox
            .send(InboxMsg::DrainReapsForLeaseRelease { reply: drain_reply })
            .is_err()
        {
            return PendingReleaseCompletion::StillBlocked;
        }
        if let Ok(reaps) = drain_rx.recv() {
            for h in reaps {
                if h.thread().id() != std::thread::current().id() {
                    let _ = h.join();
                }
            }
        }
        if !self
            .active_external_lease()
            .is_some_and(|l| l.lease_id == lease_id)
        {
            return PendingReleaseCompletion::Superseded;
        }
        if self.has_stuck_or_unproven_workers() {
            return PendingReleaseCompletion::StillBlocked;
        }
        self.pending_worker_teardown.store(false, Ordering::Release);
        let vram_bytes_remaining = self.reported_vram_used_bytes();
        let _ = self.inbox.send(InboxMsg::FinishExternalYield {
            lease_id: lease_id.to_owned(),
        });
        self.caught_up();
        tracing::info!(
            lease_id,
            "all previously stuck GPU worker processes exited; completing deferred lease release"
        );
        PendingReleaseCompletion::Ready {
            vram_bytes_remaining,
        }
    }

    fn try_complete_pending_partial_release(
        &self,
        lease_id: &str,
        released_gpu_indices: &[u32],
    ) -> PendingReleaseCompletion {
        if !self
            .active_external_lease()
            .is_some_and(|l| l.lease_id == lease_id)
        {
            return PendingReleaseCompletion::Superseded;
        }
        let (drain_reply, drain_rx) = mpsc::channel();
        if self
            .inbox
            .send(InboxMsg::DrainReapsForLeaseRelease { reply: drain_reply })
            .is_err()
        {
            return PendingReleaseCompletion::StillBlocked;
        }
        if let Ok(reaps) = drain_rx.recv() {
            for h in reaps {
                if h.thread().id() != std::thread::current().id() {
                    let _ = h.join();
                }
            }
        }
        if !self
            .active_external_lease()
            .is_some_and(|l| l.lease_id == lease_id)
        {
            return PendingReleaseCompletion::Superseded;
        }
        if self.has_stuck_or_unproven_workers() {
            return PendingReleaseCompletion::StillBlocked;
        }
        self.pending_worker_teardown.store(false, Ordering::Release);
        let vram_bytes_remaining = self.reported_vram_used_bytes_on_ordinals(released_gpu_indices);
        let _ = self.inbox.send(InboxMsg::FinishExternalPartialYield {
            lease_id: lease_id.to_owned(),
            released_gpu_indices: released_gpu_indices.to_vec(),
        });
        self.caught_up();
        tracing::info!(
            lease_id,
            released_gpu_indices = ?released_gpu_indices,
            "all previously stuck GPU worker processes exited; completing deferred partial lease release"
        );
        PendingReleaseCompletion::Ready {
            vram_bytes_remaining,
        }
    }

    fn handle_external_yield(
        &self,
        lease_id: &str,
        _deadline_ms: u64,
        reason: &str,
    ) -> YieldReleaseOutcome {
        let (reply, rx) = mpsc::channel();
        if self
            .inbox
            .send(InboxMsg::BeginExternalYield {
                lease_id: lease_id.to_owned(),
                reason: reason.to_owned(),
                reply,
            })
            .is_err()
        {
            return YieldReleaseOutcome::default();
        }
        // Cooperative step-boundary pause ONLY: never force-cancel progressing GPU work on an
        // elapsed-time timer. Wakes immediately either when running work pauses/completes at its
        // step boundary or when `NodeScheduler::stop()` shuts down the reactor and drops `reply`.
        let Ok(status) = rx.recv() else {
            return YieldReleaseOutcome::default();
        };
        if !status.active_matched {
            return YieldReleaseOutcome::default();
        }
        let all_workers_exited = self.retire_workers_for_external_release("external_arbiter_yield");
        self.caught_up();
        let any_busy = self.gpu_occupancy().iter().any(|o| o.busy);
        let vram_bytes_remaining = self.reported_vram_used_bytes();
        self.pending_worker_teardown
            .store(!all_workers_exited, Ordering::Release);
        if all_workers_exited {
            let _ = self.inbox.send(InboxMsg::FinishExternalYield {
                lease_id: lease_id.to_owned(),
            });
            self.caught_up();
        } else {
            tracing::error!(
                lease_id,
                reason,
                "holding back GPU lease release until stuck GPU worker process(es) exit"
            );
        }
        YieldReleaseOutcome {
            active_matched: true,
            resumable: status.any_paused && !any_busy,
            vram_bytes_remaining,
            all_workers_exited,
        }
    }

    fn handle_external_partial_yield(
        &self,
        lease_id: &str,
        deadline_ms: u64,
        reason: &str,
        gpu_indices: &[u32],
        gpu_uuids: &[String],
    ) -> PartialYieldOutcome {
        let (reply, rx) = mpsc::channel();
        if self
            .inbox
            .send(InboxMsg::BeginExternalPartialYield {
                lease_id: lease_id.to_owned(),
                reason: reason.to_owned(),
                gpu_indices: gpu_indices.to_vec(),
                gpu_uuids: gpu_uuids.to_vec(),
                reply,
            })
            .is_err()
        {
            return PartialYieldOutcome::default();
        }
        let Ok(status) = rx.recv() else {
            return PartialYieldOutcome::default();
        };
        if !status.active_matched {
            return PartialYieldOutcome::default();
        }
        if status.full_release {
            let full = self.handle_external_yield(lease_id, deadline_ms, reason);
            return PartialYieldOutcome {
                active_matched: full.active_matched,
                full_release: true,
                resumable: full.resumable,
                released_gpu_indices: Vec::new(),
                released_gpu_uuids: Vec::new(),
                vram_bytes_remaining: full.vram_bytes_remaining,
                all_workers_exited: full.all_workers_exited,
            };
        }
        // Retire & reap GPU worker processes ONLY on the draining/unleased GPU(s) strictly BEFORE
        // sending `ClientMsg::PartialReleased`, keeping surviving GPUs' workers alive and running.
        // Because `BeginExternalPartialYield` added `released_gpu_indices` to
        // `Core::external_lease_yielding_gpus`, `Core::gpu_actively_leased(ord)` is `false` for
        // released GPUs and `true` for surviving GPUs.
        let all_workers_exited =
            self.retire_workers_for_external_release("external_arbiter_partial_yield");
        self.caught_up();
        let vram_bytes_remaining =
            self.reported_vram_used_bytes_on_ordinals(&status.released_gpu_indices);
        self.pending_worker_teardown
            .store(!all_workers_exited, Ordering::Release);
        if all_workers_exited {
            let _ = self.inbox.send(InboxMsg::FinishExternalPartialYield {
                lease_id: lease_id.to_owned(),
                released_gpu_indices: status.released_gpu_indices.clone(),
            });
            self.caught_up();
        } else {
            tracing::error!(
                lease_id,
                reason,
                released_gpu_indices = ?status.released_gpu_indices,
                "holding back partial GPU lease release until stuck GPU worker process(es) exit"
            );
        }
        PartialYieldOutcome {
            active_matched: true,
            full_release: false,
            resumable: status.any_paused,
            released_gpu_indices: status.released_gpu_indices,
            released_gpu_uuids: status.released_gpu_uuids,
            vram_bytes_remaining,
            all_workers_exited,
        }
    }

    fn handle_arbiter_disconnected(&self, reason: &str) {
        // Flush any just-enqueued `ExternalLeaseGranted` before inspecting the active lease.
        self.caught_up();
        if let Some(lease) = self.active_external_lease() {
            // Gracefully pause active GPU work back into the waiting/paused queue (without killing
            // progressing steps or failing waiting jobs) while `ArbiterClient` reconnects.
            let _ = self.handle_external_yield(&lease.lease_id, 0, reason);
        }
        let _ = self.inbox.send(InboxMsg::ArbiterDisconnected {
            reason: reason.to_owned(),
        });
        if !self.retire_workers_for_external_release("arbiter_disconnected") {
            tracing::error!(
                reason,
                "one or more GPU worker processes did not prove OS exit after arbiter disconnect"
            );
        }
        self.caught_up();
    }

    /// Voluntarily retire idle GPU workers and release any held external lease when idle.
    /// Returns `Some((released_lease_id, vram_bytes_remaining))` if workers, weights, or a lease were freed.
    pub(crate) fn release_external_lease_if_idle(&self) -> Option<(Option<String>, u64)> {
        let outcome = self.release_external_lease_if_idle_outcome()?;
        outcome
            .all_workers_exited
            .then_some((outcome.lease_id, outcome.vram_bytes_remaining))
    }

    fn release_external_lease_if_idle_outcome(&self) -> Option<IdleReleaseOutcome> {
        let (reply, rx) = mpsc::channel();
        if self
            .inbox
            .send(InboxMsg::TryBeginIdleLeaseRelease { reply })
            .is_err()
        {
            return None;
        }
        let lease_id = rx.recv().ok()??;
        let all_workers_exited = self.retire_workers_for_external_release("idle_vram_release");
        self.caught_up();
        let vram_rem = self.reported_vram_used_bytes();
        if lease_id.is_some() {
            self.pending_worker_teardown
                .store(!all_workers_exited, Ordering::Release);
        }
        if !all_workers_exited {
            tracing::error!(
                lease_id = ?lease_id,
                "holding back voluntary idle GPU lease Release until stuck GPU worker process(es) exit"
            );
            return Some(IdleReleaseOutcome {
                lease_id,
                vram_bytes_remaining: vram_rem,
                all_workers_exited: false,
            });
        }
        let _ = self.inbox.send(InboxMsg::FinishIdleLeaseRelease {
            lease_id: lease_id.clone(),
        });
        self.caught_up();
        Some(IdleReleaseOutcome {
            lease_id,
            vram_bytes_remaining: vram_rem,
            all_workers_exited: true,
        })
    }

    #[allow(dead_code)]
    pub(crate) fn host_budget(&self) -> &Arc<HostRamBudget> {
        &self.host_budget
    }

    #[allow(dead_code)]
    pub(crate) fn shared_pool(&self) -> &SharedHostWeightPool {
        &self.shared_pool
    }

    /// Lock-free read of per-GPU live residency & preemption overlays (zero `Core` cloning!).
    pub(crate) fn gpu_status_overlays(&self) -> BTreeMap<PhysicalGpuId, GpuStatusOverlay> {
        self.overlays.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Lock-free read of physical per-GPU occupancy ordered by ordinal `0..N`.
    pub(crate) fn gpu_occupancy(&self) -> Vec<GpuOccupancy> {
        self.occupancy.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub(crate) fn is_worker_alive(&self, gpu: &PhysicalGpuId, incarnation: u64) -> bool {
        self.worker_liveness.read().unwrap_or_else(|e| e.into_inner()).iter()
            .any(|e| e.gpu == *gpu && e.incarnation == incarnation && e.alive.load(Ordering::Acquire))
    }

    pub(crate) fn is_live_worker_birth(&self, birth: &platform::process::Birth) -> bool {
        self.worker_liveness.read().unwrap_or_else(|e| e.into_inner()).iter()
            .any(|e| e.birth.as_ref() == Some(birth) && e.alive.load(Ordering::Acquire))
    }

    #[cfg(all(test, unix))]
    pub(crate) fn mark_worker_dead_for_test(&self, birth: &platform::process::Birth) {
        for e in self.worker_liveness.read().unwrap_or_else(|e| e.into_inner()).iter() {
            if e.birth.as_ref() == Some(birth) { e.alive.store(false, Ordering::Release); }
        }
    }
    pub(crate) fn try_respawn_failed_workers(&self) -> bool {
        let (reply, rx) = mpsc::channel();
        self.inbox.send(InboxMsg::TryRespawnFailed { reply }).is_ok() && rx.recv().unwrap_or(false)
    }

    /// Submit a job into `NodeScheduler` (`Core::apply(Event::SubmitJob)`). Non-blocking.
    pub(crate) fn submit_job(&self, spec: JobSpec, meta: JobMeta, action: JobAction) -> SubmittedJob {
        let job_id = spec.id;
        let yield_flag = Arc::new(AtomicBool::new(false));
        let _ = self.inbox.send(InboxMsg::Submit {
            spec,
            meta,
            action,
            yield_flag: Arc::clone(&yield_flag),
        });
        SubmittedJob { job_id, yield_flag }
    }

    pub(crate) fn cancel_job(&self, job_id: JobId, reason: impl Into<String>) {
        let _ = self.inbox.send(InboxMsg::CoreEvent(CoreEvent::CancelJob {
            job_id,
            reason: reason.into(),
        }));
    }

    pub(crate) fn plan_failed(&self, job_id: JobId, reason: impl Into<String>) {
        let _ = self.inbox.send(InboxMsg::CoreEvent(CoreEvent::PlanFailed {
            job_id,
            reason: reason.into(),
        }));
    }

    pub(crate) fn gpu_fault(&self, gpu: PhysicalGpuId, reason: impl Into<String>) {
        let _ = self.inbox.send(InboxMsg::CoreEvent(CoreEvent::GpuFault {
            gpu,
            reason: reason.into(),
        }));
    }

    pub(crate) fn gpu_recovered(&self, gpu: PhysicalGpuId) {
        let _ = self
            .inbox
            .send(InboxMsg::CoreEvent(CoreEvent::GpuRecovered { gpu }));
    }

    pub(crate) fn residency_report(
        &self,
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        residency: GpuResidency,
    ) {
        let _ = self
            .inbox
            .send(InboxMsg::CoreEvent(CoreEvent::ResidencyReport {
                gpu,
                worker_incarnation,
                residency,
            }));
    }

    pub(crate) fn update_nvml_free(
        &self,
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        nvml_free_bytes: u64,
    ) {
        let _ = self.inbox.send(InboxMsg::CoreEvent(CoreEvent::NvmlFreeUpdated {
            gpu,
            worker_incarnation,
            nvml_free_bytes: Some(nvml_free_bytes),
            others_bytes: None,
            clear_reclaimable: false,
        }));
    }

    /// Jobs are placed by each GPU's latest reading.
    pub(crate) fn free_memory_read(&self, readings: Vec<(PhysicalGpuId, FreeMemory)>) {
        let _ = self.inbox.send(InboxMsg::FreeMemoryRead(readings));
    }

    /// The idle GPU that `job` waits for memory of, what that has for it, and what it asks.
    pub(crate) fn short_of_memory(&self, job: JobId) -> Option<(PhysicalGpuId, u64, u64)> {
        self.short_of_memory.read().unwrap_or_else(|e| e.into_inner()).get(&job).cloned()
    }

    /// Whether `waiting` gets a GPU of `running` before that ends (`Core::pauses`).
    pub(crate) fn pauses(&self, waiting: JobId, running: JobId) -> bool {
        self.pauses.read().unwrap_or_else(|e| e.into_inner()).contains(&(waiting, running))
    }
    /// What every GPU run here waits for while another program hasn't given this engine the GPU (`--gpu-arbiter-socket`).
    pub(crate) fn waits_for_lease(&self) -> Option<&'static str> {
        let client = self.arbiter_client.lock().unwrap_or_else(|e| e.into_inner()).clone()?;
        if client.is_disconnected() {
            return Some("waiting for the program that hands out this computer's GPU: it doesn't answer");
        }
        if self.pending_worker_teardown.load(Ordering::Acquire) {
            return Some("waiting for a stuck GPU worker process to exit before returning this computer's GPU");
        }
        let leased = self.active_external_lease.read().unwrap_or_else(|e| e.into_inner()).is_some();
        (!leased || self.lease_asked_back.load(Ordering::Acquire)).then_some("waiting for another program to hand out this computer's GPU")
    }
    /// Whether this job waits only for the computer's RAM: a GPU would have it.
    pub(crate) fn waits_for_ram(&self, job: JobId) -> bool {
        self.short_of_ram.read().unwrap_or_else(|e| e.into_inner()).contains(&job)
    }

    pub(crate) fn refresh_idle_nvml_free(
        &self,
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        nvml_free_bytes: Option<u64>,
        clear_reclaimable: bool,
    ) {
        let _ = self.inbox.send(InboxMsg::RefreshIdleNvmlFree {
            gpu,
            worker_incarnation,
            nvml_free_bytes,
            clear_reclaimable,
        });
    }

    pub(crate) fn update_warm_models(&self, gpu: PhysicalGpuId, worker_incarnation: u64, warm_models: Vec<String>) {
        let _ = self.inbox.send(InboxMsg::CoreEvent(CoreEvent::WarmModelsUpdated { gpu, worker_incarnation, warm_models }));
    }

    /// `does` runs on the scheduler's thread before it takes up an event.
    #[cfg(test)]
    pub(crate) fn before_each_event(&self, does: impl FnMut(&CoreEvent) + Send + 'static) {
        let _ = self.inbox.send(InboxMsg::BeforeEachEvent(Box::new(does)));
    }

    pub(crate) fn forget_project(&self, project: &str) {
        let _ = self.inbox.send(InboxMsg::ForgetProject(project.to_owned()));
    }

    fn confirm_unloads_with_liveness(
        &self,
        pending: Vec<PendingUnloadConfirm>,
        liveness: &RpcLivenessCtx<'_>,
    ) -> BTreeMap<PhysicalGpuId, Vec<String>> {
        let mut confirmed: BTreeMap<PhysicalGpuId, Vec<String>> = BTreeMap::new();
        for item in pending {
            let Some((rx, wake)) = item.waiter else { continue; };
            let ok = match item.client.wait_rpc_observed("hello", false, &rx, wake.as_deref(), liveness, &self.inbox) {
                Ok(frame) if frame.ok => {
                    let _ = self.leases.reconcile_unloading_from_hello(&item.owner, &frame.hello.active_leases);
                    hello_confirms_unload(&frame, &item.constructions, &item.lease_ids)
                }
                _ => false,
            };
            if ok {
                confirmed.entry(item.gpu).or_default().extend(item.constructions);
            }
        }
        confirmed
    }

    fn confirm_unloads(&self, pending: Vec<PendingUnloadConfirm>) -> BTreeMap<PhysicalGpuId, Vec<String>> {
        let liveness = RpcLivenessCtx {
            on_liveness: None,
            parent_paused: None,
            gang_progress: None,
            sample_interval: platform::liveness::SAMPLE_INTERVAL,
            liveness_floor: platform::liveness::DEFAULT_FLOOR,
            busy_without_progress_kill_after: platform::liveness::DEFAULT_BUSY_WITHOUT_PROGRESS_KILL_AFTER,
        };
        self.confirm_unloads_with_liveness(pending, &liveness)
    }

    #[cfg(all(test, target_os = "linux"))]
    fn evict_idle_workers_with_liveness(&self, sample_interval: Duration, liveness_floor: Duration) -> u32 {
        let (reply, rx) = mpsc::channel();
        if self.inbox.send(InboxMsg::EvictIdle { why: "test", keep: BTreeSet::new(), reply }).is_err() { return 0; }
        let liveness = RpcLivenessCtx {
            on_liveness: None,
            parent_paused: None,
            gang_progress: None,
            sample_interval,
            liveness_floor,
            busy_without_progress_kill_after: platform::liveness::DEFAULT_BUSY_WITHOUT_PROGRESS_KILL_AFTER,
        };
        rx.recv().map_or(0, |pending| self.confirm_unloads_with_liveness(pending, &liveness).len() as u32)
    }

    pub(crate) fn release_constructions_outcome(&self, pid: u32, constructions: &[String], why: &'static str) -> SchedulerReleaseOutcome {
        let (reply, rx) = mpsc::channel();
        if self.inbox.send(InboxMsg::ReleaseConstructions { pid, constructions: constructions.to_vec(), why, reply }).is_err() {
            return SchedulerReleaseOutcome::Unconfirmed;
        }
        match rx.recv() {
            Ok(None) => SchedulerReleaseOutcome::NotManaged,
            Ok(Some(pending)) => {
                if !pending.is_empty() && !self.confirm_unloads(pending).is_empty() {
                    SchedulerReleaseOutcome::Confirmed
                } else {
                    SchedulerReleaseOutcome::Unconfirmed
                }
            }
            Err(_) => SchedulerReleaseOutcome::Unconfirmed,
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn release_constructions(&self, pid: u32, constructions: &[String]) -> bool {
        matches!(self.release_constructions_outcome(pid, constructions, "test"), SchedulerReleaseOutcome::Confirmed)
    }

    /// Has each idle worker let go of its models but those in `keep`, and waits for its answer.
    pub(crate) fn evict_idle_workers_confirmed(&self, why: &'static str, keep: &BTreeSet<String>) -> BTreeMap<PhysicalGpuId, Vec<String>> {
        let (reply, rx) = mpsc::channel();
        if self.inbox.send(InboxMsg::EvictIdle { why, keep: keep.clone(), reply }).is_err() { return BTreeMap::new(); }
        rx.recv().map_or_else(|_| BTreeMap::new(), |pending| self.confirm_unloads(pending))
    }

    #[cfg(test)]
    pub(crate) fn evict_idle_workers(&self) -> u32 {
        self.evict_idle_workers_confirmed("test", &BTreeSet::new()).len() as u32
    }

    /// Has the worker idle the longest let go of the models that hold the computer's RAM, and waits for its answer. None
    /// when no idle worker has any, or `only_for_runs` and no card runs anything.
    pub(crate) fn release_host_ram(&self, only_for_runs: bool) -> Option<(PhysicalGpuId, Vec<String>)> {
        self.release_ram(None, only_for_runs)
    }

    /// Has the workers that run something give back `ram` of the computer's between them, each before its next step. False when
    /// none runs.
    pub(crate) fn give_back_host_ram(&self, ram: GiveBackRam) -> bool {
        let (reply, rx) = mpsc::channel();
        self.inbox.send(InboxMsg::GiveBackHostRam { ram, reply }).is_ok() && rx.recv().unwrap_or(false)
    }

    /// If anything runs, nothing else starts until `ram_is_back`, and it pauses at its next step (`paused`). If nothing can, or
    /// without `wait`, the worker that holds the most RAM ends with what it runs (`running`). None: nothing new was done.
    pub(crate) fn stop_for_host_ram(&self, wait: bool) -> Option<&'static str> {
        let (reply, rx) = mpsc::channel();
        self.inbox.send(InboxMsg::StopForHostRam { wait, reply }).ok()?;
        rx.recv().ok().flatten()
    }

    pub(crate) fn ram_is_back(&self) {
        let _ = self.inbox.send(InboxMsg::CoreEvent(CoreEvent::HostRam { gone: false }));
    }

    /// `release_host_ram`, but only of a worker that makes room by it (`Core::idle_that_make_room`).
    pub(crate) fn make_room(&self, files: Vec<u64>) -> bool {
        self.release_ram(Some(files), false).is_some()
    }

    fn release_ram(&self, files: Option<Vec<u64>>, only_for_runs: bool) -> Option<(PhysicalGpuId, Vec<String>)> {
        let (reply, rx) = mpsc::channel();
        self.inbox.send(InboxMsg::ReleaseHostRam { files, only_for_runs, reply }).ok()?;
        let pending = rx.recv().ok().flatten()?;
        let gone = (pending.gpu.clone(), pending.constructions.clone());
        self.confirm_unloads(vec![pending]);
        Some(gone)
    }

    /// Between `scope`'s interactive jobs their GPU stays free of less urgent work, as long as what this gives is held.
    pub(crate) fn hold(self: &Arc<Self>, hold: u64, scope: ScopeId) -> Hold {
        let _ = self.inbox.send(InboxMsg::CoreEvent(CoreEvent::HoldOpened { hold, scope }));
        Hold { scheduler: Arc::clone(self), hold }
    }

    /// The folder in memory that runs' files are kept in has room for `bytes`.
    pub(crate) fn files_room(&self, bytes: u64) {
        let _ = self.inbox.send(InboxMsg::CoreEvent(CoreEvent::FilesRoom { bytes }));
    }

    /// Counts the files of a run without a GPU in the computer's RAM, until `files_gone`. False: they don't fit now.
    pub(crate) fn hold_files(&self, job_id: JobId, bytes: u64) -> bool {
        let (reply, rx) = mpsc::channel();
        self.inbox.send(InboxMsg::HoldFiles { job_id, bytes, reply }).is_ok() && rx.recv().unwrap_or(false)
    }

    pub(crate) fn files_gone(&self, job_id: JobId) {
        let _ = self.inbox.send(InboxMsg::CoreEvent(CoreEvent::FilesGone { job_id }));
    }

    pub(crate) fn short_of_ram(&self) -> ShortOfRam {
        let (reply, rx) = mpsc::channel();
        let _ = self.inbox.send(InboxMsg::ShortOfRam { reply });
        rx.recv().unwrap_or_default()
    }

    /// Returns once it has taken in what the workers said before now, or as it ends.
    pub(crate) fn caught_up(&self) { drop(self.short_of_ram()); }

    /// Terminates all currently idle permanent workers and triggers clean `Core` respawns at
    /// incremented worker incarnations (used after Strassen/sidecar hot-swap or self-healing).
    pub(crate) fn retire_idle_workers(&self) {
        let (reply, rx) = mpsc::channel();
        if self
            .inbox
            .send(InboxMsg::RetireIdleWorkers { reply })
            .is_ok()
        {
            let _ = rx.recv();
        }
    }

    /// Release a single-GPU parent's active scheduler lane while it parks awaiting child run(s),
    /// transitioning its GPU to `Healthy` so child runs can execute immediately (`cr-434` Item 5).
    pub(crate) fn release_parent_gpu_for_child_wait(
        &self,
        run_key: RunKey,
        grant_token: String,
    ) -> Result<(), String> {
        let (reply, rx) = mpsc::channel();
        self.inbox
            .send(InboxMsg::ReleaseParentGpu {
                run_key,
                grant_token,
                reply,
            })
            .map_err(|_| "node scheduler stopped".to_owned())?;
        rx.recv()
            .map_err(|_| "node scheduler closed before acknowledging GPU release".to_owned())?
    }

    /// Reacquire a single-GPU parent's scheduler lane after its awaited child run(s) settle.
    /// Blocks until the parent's GPU returns to `Healthy`, or fails loudly if the GPU faulted,
    /// its worker restarted, or the parent was canceled (`cr-434` Item 5).
    pub(crate) fn reacquire_parent_gpu_after_child_wait(
        &self,
        run_key: RunKey,
        grant_token: String,
    ) -> Result<(), String> {
        let (reply, rx) = mpsc::channel();
        self.inbox
            .send(InboxMsg::ReacquireParentGpu {
                run_key,
                grant_token,
                reply,
            })
            .map_err(|_| "node scheduler stopped".to_owned())?;
        rx.recv()
            .map_err(|_| "node scheduler closed before acknowledging GPU reacquire".to_owned())?
    }

    pub(crate) fn kill_all_workers_nonblocking(&self) -> usize {
        let (reply, rx) = mpsc::channel();
        if self
            .inbox
            .send(InboxMsg::KillAllNonblocking { reply })
            .is_err()
        {
            return 0;
        }
        rx.recv().unwrap_or(0)
    }

    pub(crate) fn replay(&self, from_seq: Option<u64>) -> io::Result<ReplayReport> {
        let (reply, rx) = mpsc::channel();
        self.inbox.send(InboxMsg::Replay { from_seq, reply }).map_err(|_| io::Error::new(io::ErrorKind::BrokenPipe, "node scheduler stopped"))?;
        rx.recv().map_err(|_| io::Error::new(io::ErrorKind::BrokenPipe, "node scheduler stopped"))?
    }

    pub(crate) fn is_joined(&self) -> bool {
        self.reactor_thread
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_none()
    }

    pub(crate) fn stop(&self) {
        self.stopped.store(true, Ordering::Release);
        // Signal the arbiter client to stop initiating new work (non-blocking) FIRST, then shut
        // down the reactor so any `handle_external_yield` blocked on `arbiter-ops` wakes
        // immediately before we join the arbiter threads.
        let arbiter_client = self
            .arbiter_client
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(ref client) = arbiter_client {
            client.signal_stop();
        }
        let (reply, rx) = mpsc::channel();
        let _ = self.inbox.send(InboxMsg::Shutdown { reply });
        let _ = rx.recv();
        if let Some(handle) = self
            .reactor_thread
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            if handle.thread().id() != std::thread::current().id() {
                let _ = handle.join();
            }
        }
        if let Some(client) = arbiter_client {
            client.stop();
        }
    }
}

impl Drop for NodeScheduler {
    fn drop(&mut self) {
        self.stop();
    }
}

struct Reactor {
    boot_at: Instant,
    core: Core,
    wal: SchedulerEventLog,
    #[cfg(test)]
    before_each_event: Option<BeforeEachEvent>,
    gpu_info: BTreeMap<PhysicalGpuId, GpuDeviceInfo>,
    multi_gpu: bool,
    spawner: Arc<dyn WorkerSpawner>,
    inbox_tx: mpsc::Sender<InboxMsg>,
    workers: BTreeMap<PhysicalGpuId, WorkerHandle>,
    pending_jobs: BTreeMap<JobId, PendingJob>,
    paused_jobs: BTreeMap<JobId, PendingJob>,
    active_jobs: BTreeMap<JobId, ActiveJob>,
    yield_flags: BTreeMap<JobId, Arc<AtomicBool>>,
    suspended_parent_jobs: BTreeMap<RunKey, JobId>,
    parent_release_waiters: BTreeMap<JobId, mpsc::Sender<Result<(), String>>>,
    parent_reacquire_waiters: BTreeMap<JobId, mpsc::Sender<Result<(), String>>>,
    comm_meta: BTreeMap<(u64, u64), CommMeta>,
    slab_leases: BTreeMap<String, SharedSlabLease>,
    leases: Arc<WorkerLeaseTable>,
    overlays: Arc<RwLock<BTreeMap<PhysicalGpuId, GpuStatusOverlay>>>,
    occupancy: Arc<RwLock<Vec<GpuOccupancy>>>,
    worker_liveness: Arc<RwLock<Vec<WorkerLivenessEntry>>>,
    short_of_memory: Arc<RwLock<BTreeMap<JobId, (PhysicalGpuId, u64, u64)>>>,
    pauses: Arc<RwLock<BTreeSet<(JobId, JobId)>>>,
    short_of_ram: Arc<RwLock<BTreeSet<JobId>>>,
    wake: Arc<RwLock<Option<Arc<dyn Fn() + Send + Sync>>>>,
    preemption_hook: Arc<RwLock<Option<PreemptionEventHook>>>,
    active_external_lease: Arc<RwLock<Option<ExternalGpuLease>>>,
    arbiter_vram_share_bytes: Arc<AtomicU64>,
    /// The lease is being given back, and nothing new starts under it.
    lease_asked_back: Arc<AtomicBool>,
    idle_tracker: Arc<Mutex<IdleTracker>>,
    arbiter: Option<Arc<ArbiterClient>>,
    next_acquire_seq: u64,
    lease_acquire_in_flight: Option<(u64, JobId, CancelHandle)>,
    pending_external_yield: Option<PendingExternalYield>,
    pending_idle_lease_release: Option<PendingIdleLeaseRelease>,
    external_yield_reply_pending: bool,
    pending_external_partial_yield: Option<PendingExternalPartialYield>,
    external_partial_yield_reply_pending: bool,
    next_vram_cap_seq: u64,
    pending_vram_shrinks: Vec<PendingExternalVramShrink>,
    /// RAII-backed counts of live standalone workers currently occupying each GPU.
    active_standalone_gpus: ActiveStandaloneGpus,
    /// Last physical GPU UUIDs advertised by the external arbiter per container-local ordinal.
    arbiter_gpu_uuids: BTreeMap<u32, String>,
    upgrade_in_flight: bool,
    /// The job that the last lease was asked for.
    lease_asked_for: Option<JobId>,
    /// The `ideal_gpus` requested in the last `AcquireLease`, stamped onto the resulting
    /// `ExternalGpuLease` to drive one-shot narrow-lease upgrades without thrashing.
    last_requested_ideal_gpus: u32,
    arbiter_disconnected_reason: Option<String>,
    stopped: Arc<AtomicBool>,
    spawning_gpus: BTreeSet<PhysicalGpuId>,
    /// Each GPU's latest reading.
    readings: BTreeMap<PhysicalGpuId, FreeMemory>,
    /// When the core last learned what each GPU has free.
    known: BTreeMap<PhysicalGpuId, Instant>,
    /// Workers that are up before their GPU's memory was read.
    unread: Vec<(PhysicalGpuId, u32, u64, io::Result<Option<SpawnedWorker>>)>,
    spawn_failures: BTreeMap<PhysicalGpuId, SpawnFailureState>,
    /// GPUs currently faulted by external hardware/NVML `GpuFault` events (never cleared by worker respawn).
    hardware_faulted: BTreeSet<PhysicalGpuId>,
    /// GPUs with an armed bounded-backoff spawn retry for queued jobs.
    pending_spawn_retries: BTreeSet<PhysicalGpuId>,
    stop_signal: Option<Arc<platform::signal::Signal>>,
    spawn_threads: Vec<JoinHandle<()>>,
    /// Dedicated join handles for in-flight `spawn-worker-*` threads (distinct from backoff timer
    /// threads in `spawn_threads`) so external lease release can wait for racing spawns cleanly.
    worker_spawn_threads: Vec<(PhysicalGpuId, u64, JoinHandle<()>)>,
    job_threads: Vec<JoinHandle<()>>,
    reap_threads: Vec<JoinHandle<bool>>,
    /// Shared arbiter client slot used by background unproven-exit watchers to wake pending releases.
    arbiter_client: Arc<Mutex<Option<Arc<ArbiterClient>>>>,
    /// Persistent or standalone GPU worker births whose termination did not yet prove OS exit.
    unproven_worker_births: Arc<Mutex<Vec<platform::process::Birth>>>,
    /// PIDs of GPU worker processes currently reported stuck via `Pool::lose`.
    stuck_gpu_pids: Arc<Mutex<BTreeSet<u32>>>,
    #[cfg(test)]
    stuck_probe: Arc<Mutex<Option<Arc<dyn Fn() -> Vec<platform::contain::Stuck> + Send + Sync>>>>,
    #[cfg(test)]
    birth_state_probe: Arc<
        Mutex<
            Option<
                Arc<
                    dyn Fn(&platform::process::Birth) -> io::Result<platform::process::State>
                        + Send
                        + Sync,
                >,
            >,
        >,
    >,
    /// Mirrors `NodeScheduler::pending_worker_teardown` for reactor disconnect/logging paths.
    pending_worker_teardown: Arc<AtomicBool>,
    /// The worker ended last for want of the computer's RAM. It took 3 s until 16 GB were free, so no other one ends before it's
    /// reaped.
    ended_for_ram: Option<Arc<WorkerExitSlot>>,
}

fn record_unproven_birth(
    births: &Mutex<Vec<platform::process::Birth>>,
    arbiter_client: &Arc<Mutex<Option<Arc<ArbiterClient>>>>,
    birth: platform::process::Birth,
) {
    let inserted = {
        let mut guard = births.lock().unwrap_or_else(|e| e.into_inner());
        if !guard.contains(&birth) {
            guard.push(birth.clone());
            true
        } else {
            false
        }
    };
    if !inserted {
        return;
    }
    match platform::process::Exact::open(&birth) {
        Ok(Some(exact)) => {
            let arbiter_client = Arc::clone(arbiter_client);
            let pid = birth.pid;
            let _ = std::thread::Builder::new()
                .name(format!("watch-unproven-{pid}"))
                .spawn(move || {
                    let _ = exact.wait();
                    if let Some(arbiter) = arbiter_client
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .as_ref()
                        .cloned()
                    {
                        arbiter.notify_idle_changed();
                    }
                });
        }
        Ok(None) => {
            if let Some(arbiter) = arbiter_client
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .cloned()
            {
                arbiter.notify_idle_changed();
            }
        }
        Err(_) => {}
    }
}

struct ExitEvidenceGuard(Option<(Arc<WorkerExitSlot>, String)>);
impl Drop for ExitEvidenceGuard {
    fn drop(&mut self) {
        if let Some((slot, reason)) = self.0.take() {
            slot.resolve_fallback(&reason);
        }
    }
}

/// Tear down `w` off-reactor. Returns `true` ONLY when OS exit is proven (or when the worker had
/// no live OS executor / mock hook reporting failure).
///
/// When OS exit is unproven (e.g. a process stuck in uninterruptible kernel D-state), `exit_thread`
/// is intentionally detached instead of joined so teardown never hangs waiting in `exact.wait()`.
fn finish_reaping_worker(
    mut w: WorkerHandle,
    reason: String,
    graceful: bool,
    unproven_births: &Mutex<Vec<platform::process::Birth>>,
    arbiter_client: &Arc<Mutex<Option<Arc<ArbiterClient>>>>,
) -> bool {
    let (client, executor, reader_thread, exit_thread) = (
        w.client.take(),
        w.executor.take(),
        w.reader_thread.take(),
        w.exit_thread.take(),
    );
    #[cfg(test)]
    let reap_hook = w.reap_hook.take();
    let mut guard = ExitEvidenceGuard(
        client
            .as_ref()
            .map(|c| (Arc::clone(&c.exit_evidence), reason.clone())),
    );
    if let Some(c) = &client {
        c.shutdown_with_reason(&reason);
    }
    let mut exit_proven = true;
    #[cfg(test)]
    if let Some(hook) = reap_hook {
        if !hook() {
            exit_proven = false;
        }
    }
    if let Some(ex) = executor {
        let birth = ex.birth.clone();
        let from = client
            .as_ref()
            .map_or(0, |c| c.stderr_from.load(Ordering::Acquire));
        let (ended_res, stderr_tail) = if graceful {
            ex.terminate_gracefully_with_stderr(from, WORKER_GRACEFUL_EXIT_TIMEOUT)
        } else {
            ex.terminate_with_stderr(from)
        };
        if let Err(err) = &ended_res {
            exit_proven = false;
            record_unproven_birth(unproven_births, arbiter_client, birth);
            tracing::error!(
                ordinal = w.ordinal,
                incarnation = w.incarnation,
                reason = %reason,
                "GPU worker OS exit not proven during teardown: {err}"
            );
        }
        if let Some((slot, rsn)) = guard.0.take() {
            let (ended, exit_unproven) = match ended_res {
                Ok(e) => (Some(e), None),
                Err(err) => (None, Some(err.to_string())),
            };
            slot.resolve(WorkerExitEvidence {
                ended,
                stderr_tail,
                exit_unproven,
                reason: rsn,
            });
        }
    } else {
        drop(guard);
    }
    if let Some(t) = reader_thread {
        if t.thread().id() != std::thread::current().id() {
            let _ = t.join();
        }
    }
    // Only join `exit_thread` once process exit is proven; when a worker is stuck in the kernel,
    // `exit_thread` is blocked in `exact.wait()` and must detach to clean up asynchronously.
    if exit_proven {
        if let Some(t) = exit_thread {
            if t.thread().id() != std::thread::current().id() {
                let _ = t.join();
            }
        }
    }
    exit_proven
}

impl Reactor {
    fn now_tick(&self) -> Tick {
        Tick(self.boot_at.elapsed().as_millis().min(u128::from(u64::MAX)) as u64)
    }

    /// Kill immediately on the reactor, then reap process + join threads off-reactor (`P1-13`).
    fn reap_worker_async(&mut self, mut w: WorkerHandle, reason: String) {
        // Kill the worker process FIRST so the kernel closes the peer socket immediately and
        // unblocks any thread writing to `client.writer`, then non-blockingly shut down client.
        if let Some(ex) = &w.executor { let _ = ex.kill(); }
        if let Some(c) = &w.client { c.shutdown_with_reason(&reason); }
        #[cfg(test)] let has_hook = w.reap_hook.is_some();
        #[cfg(not(test))] let has_hook = false;
        if w.executor.is_none() && w.reader_thread.is_none() && w.exit_thread.is_none() && !has_hook {
            if let Some(c) = w.client.take() { c.exit_evidence.resolve_fallback(&reason); }
            return;
        }
        let (ordinal, inc) = (w.ordinal, w.incarnation);
        let birth = w
            .executor
            .as_ref()
            .map(|ex| ex.birth.clone())
            .or_else(|| w.client.as_ref().and_then(|c| c.birth.clone()));
        let unproven_births = Arc::clone(&self.unproven_worker_births);
        let arbiter_client = Arc::clone(&self.arbiter_client);
        match std::thread::Builder::new()
            .name(format!("reap-worker-{ordinal}-{inc}"))
            .spawn(move || finish_reaping_worker(w, reason, false, &unproven_births, &arbiter_client))
        {
            Ok(h) => self.reap_threads.push(h),
            Err(err) => {
                tracing::error!(ordinal, inc, "failed to spawn worker reaper: {err}");
                if let Some(b) = birth {
                    record_unproven_birth(&self.unproven_worker_births, &self.arbiter_client, b);
                }
            }
        }
    }

    fn reap_rejected_executor_async(&mut self, ordinal: u32, inc: u64, ex: DeviceExecutor) {
        let _ = ex.kill();
        let birth = ex.birth.clone();
        let birth_fallback = birth.clone();
        let unproven_births = Arc::clone(&self.unproven_worker_births);
        let arbiter_client = Arc::clone(&self.arbiter_client);
        match std::thread::Builder::new()
            .name(format!("reap-rejected-{ordinal}-{inc}"))
            .spawn(move || match ex.terminate() {
                Ok(_) => true,
                Err(err) => {
                    tracing::error!(
                        ordinal,
                        inc,
                        "rejected GPU worker OS exit not proven during teardown: {err}"
                    );
                    record_unproven_birth(&unproven_births, &arbiter_client, birth);
                    false
                }
            }) {
            Ok(h) => self.reap_threads.push(h),
            Err(err) => {
                tracing::error!(ordinal, inc, "failed to spawn rejected worker reaper: {err}");
                record_unproven_birth(
                    &self.unproven_worker_births,
                    &self.arbiter_client,
                    birth_fallback,
                );
            }
        }
    }

    fn schedule_spawn_backoff_retry(&mut self, gpu: &PhysicalGpuId, delay_ms: u64) -> bool {
        if self.stopped.load(Ordering::Acquire) { return false; }
        if self.pending_spawn_retries.contains(gpu) { return true; }
        let (tx, stopped, stop_sig, g_thr) = (
            self.inbox_tx.clone(),
            Arc::clone(&self.stopped),
            self.stop_signal.clone(),
            gpu.clone(),
        );
        let ordinal = self.gpu_info.get(gpu).map_or(0, |i| i.ordinal);
        match std::thread::Builder::new().name(format!("spawn-backoff-{ordinal}")).spawn(move || {
            let wait = Duration::from_millis(delay_ms);
            match stop_sig {
                Some(sig) => { let _ = platform::signal::wait_any_for(&[sig.waitable()], Some(wait)); }
                None => std::thread::sleep(wait),
            }
            if !stopped.load(Ordering::Acquire) {
                let _ = tx.send(InboxMsg::SpawnRetryDue { gpu: g_thr });
            }
        }) {
            Ok(h) => {
                self.pending_spawn_retries.insert(gpu.clone());
                self.spawn_threads.push(h);
                true
            }
            Err(err) => {
                tracing::warn!(%gpu, "failed to spawn backoff retry waiter: {err}");
                false
            }
        }
    }

    /// Fail queued or paused jobs whose minimum width exceeds all live/spawning/backoff-retrying GPUs after spawn failure (`P1-7`).
    fn fail_unservable_queued_jobs(&mut self) {
        if self.spawn_failures.is_empty() || (self.pending_jobs.is_empty() && self.paused_jobs.is_empty()) {
            return;
        }
        let gpu_servable_now = |g: &PhysicalGpuId| {
            !self.hardware_faulted.contains(g)
                && (self.spawning_gpus.contains(g)
                    || self.pending_spawn_retries.contains(g)
                    || self.core.is_gpu_unleased(g)
                    || (!self.spawn_failures.contains_key(g)
                        && !matches!(self.core.gpu_state(g), Some(GpuState::Out { .. }) | None)))
        };
        let active_lease_indices = self
            .core
            .external_lease
            .as_ref()
            .filter(|_| {
                self.core.external_lease_required
                    && self.core.external_lease_yielding.is_none()
                    && !self.upgrade_in_flight
            })
            .map(|l| &l.gpu_indices);
        // Under an external arbiter, jobs wider than the currently held lease are awaiting a lease
        // upgrade / re-acquire (which clears transient retryable spawn failures on release); judge
        // them against full node capacity (`node_servable`) rather than the smaller active lease!
        let node_servable = self
            .gpu_info
            .keys()
            .filter(|g| {
                gpu_servable_now(g)
                    || (self.core.external_lease_required
                        && !self.hardware_faulted.contains(*g)
                        && self.spawn_failures.get(*g).is_some_and(|sf| sf.retryable))
            })
            .count();
        let lease_servable = active_lease_indices.map(|indices| {
            self.gpu_info
                .iter()
                .filter(|(g, info)| indices.contains(&info.ordinal) && gpu_servable_now(g))
                .count()
        });
        let doomed: Vec<_> = self
            .pending_jobs
            .iter()
            .chain(self.paused_jobs.iter())
            .filter(|(_, p)| {
                let min_w = p.min_width as usize;
                let cap = match (active_lease_indices, lease_servable) {
                    (Some(indices), Some(ls)) if min_w <= indices.len() => ls,
                    _ => node_servable,
                };
                min_w > cap
            })
            .map(|(id, p)| (*id, p.min_width))
            .collect();
        if doomed.is_empty() { return; }
        let detail: String = self.spawn_failures.iter().map(|(g, s)| format!("{g}: {}", s.reason)).collect::<Vec<_>>().join("; ");
        let all_init_errors = !self.spawn_failures.is_empty()
            && self.spawn_failures.values().all(|s| s.init_error);
        for (job_id, min_w) in doomed {
            let reason = if all_init_errors {
                format!("worker initialization failed: {detail}")
            } else {
                format!("no live GPU can serve width {min_w} (worker spawn failed: {detail})")
            };
            self.apply_event(CoreEvent::PlanFailed { job_id, reason });
        }
        self.maybe_request_external_lease();
    }

    /// Retry spawn-failed GPUs when retryable and either explicitly recovered or backoff elapsed (`P1-7`).
    fn try_respawn_failed_workers(&mut self, force_gpu: Option<&PhysicalGpuId>) -> bool {
        if self.stopped.load(Ordering::Acquire) || self.spawn_failures.is_empty() { return false; }
        let now = self.now_tick();
        let ready: Vec<_> = self.spawn_failures.iter()
            .filter(|(g, s)| {
                let ordinal = self.gpu_info.get(*g).map_or(0, |i| i.ordinal);
                s.retryable
                    && !self.spawning_gpus.contains(*g)
                    && !self.hardware_faulted.contains(*g)
                    && self.core.gpu_actively_leased(ordinal)
                    && (force_gpu == Some(*g) || now.elapsed_since(s.last_failed_at) >= s.backoff_ms())
            })
            .map(|(g, s)| (g.clone(), s.next_incarnation)).collect();
        if ready.is_empty() { return false; }
        for (gpu, next_inc) in ready {
            self.pending_spawn_retries.remove(&gpu);
            self.spawn_worker_async(gpu, next_inc);
        }
        self.publish_snapshots();
        true
    }

    fn kill_worker_now(&mut self, gpu: PhysicalGpuId, incarnation: u64, reason: String) {
        if self.workers.get(&gpu).is_some_and(|w| w.incarnation == incarnation) {
            if let Some(w) = self.workers.remove(&gpu) { self.reap_worker_async(w, reason.clone()); }
            self.leases.release_owner(&WorkerLeaseOwner::Permanent { gpu: gpu.clone(), incarnation });
            self.fail_pending_vram_shrinks_for_gpu(&gpu);
            self.apply_event(CoreEvent::WorkerExited { gpu, worker_incarnation: incarnation, reason });
            if self.core.has_waiting_work() {
                self.maybe_request_external_lease();
            }
        } else if self.workers.get(&gpu).is_none_or(|w| w.incarnation > incarnation) {
            self.leases.release_owner(&WorkerLeaseOwner::Permanent { gpu, incarnation });
        }
    }

    fn clear_pending_nccl(&mut self, gpu: &PhysicalGpuId, comm_id: u64, comm_generation: u64) {
        if let Some(w) = self.workers.get_mut(gpu) {
            if w.pending_nccl.as_ref().is_some_and(|p| p.comm_id == comm_id && p.comm_generation == comm_generation) {
                w.pending_nccl = None;
            }
        }
    }

    /// The GPUs whose workers run something, and what each worker holds of the computer's RAM.
    fn running_with_ram(&self) -> Vec<(PhysicalGpuId, u64)> {
        let idle: BTreeSet<_> = self.idle_gpus().into_iter().map(|(_, gpu)| gpu).collect();
        let held = |w: &WorkerHandle| platform::contain::host_memory::resident(w.pid?).ok().map(|now| now.anon);
        self.workers.iter().filter(|(gpu, _)| !idle.contains(gpu)).map(|(gpu, w)| (gpu.clone(), held(w).unwrap_or(0).max(1))).collect()
    }

    /// The GPUs no job holds, the longest idle first.
    fn idle_gpus(&self) -> Vec<(Tick, PhysicalGpuId)> {
        let mut idle: Vec<_> = self.workers.keys()
            .filter(|g| !self.core.has_suspended_parent_on_gpu(g))
            .filter_map(|g| match self.core.gpu_state(g) {
                Some(GpuState::Healthy { idle_since }) => Some((*idle_since, g.clone())),
                _ => None,
            })
            .collect();
        idle.sort();
        idle
    }

    fn begin_worker_unload(&self, gpu: &PhysicalGpuId, w: &WorkerHandle, constructions: &[String], wait_confirm: bool, why: &str) -> Option<PendingUnloadConfirm> {
        let c = w.client.as_ref()?;
        if constructions.is_empty() { return None; }
        let seen = self.core.gpu_status_overlays().remove(gpu).unwrap_or_default();
        tracing::info!(%gpu, ?constructions, why, gpu_free_mib = seen.nvml_free_bytes >> 20, reclaimable_mib = seen.varena_reclaimable_bytes >> 20,
            host_ram_mib = seen.host_ram_used_bytes >> 20, "a worker lets go of loaded models");
        c.clear_loaded_constructions(constructions);
        if c.send_wire(&WireCommand::Release(Release { constructions: constructions.to_vec() })).is_err() { return None; }
        let owner = WorkerLeaseOwner::Permanent { gpu: gpu.clone(), incarnation: w.incarnation };
        let lease_ids = self.leases.begin_unload(&owner, constructions);
        c.unconfirmed_unloads.lock().unwrap_or_else(|e| e.into_inner()).extend(constructions.iter().cloned());
        let (_, _, rx, wake) = c.start_rpc(&WireCommand::Hello, None, None, wait_confirm && c.birth.is_some()).ok()?;
        Some(PendingUnloadConfirm { gpu: gpu.clone(), owner, constructions: constructions.to_vec(), lease_ids, client: c.clone(), waiter: wait_confirm.then(|| (rx, wake)) })
    }

    /// Has a worker drop its saved chats of models that aren't on its GPU. One that is idle answers once they're gone.
    fn begin_chats_drop(&self, gpu: &PhysicalGpuId, idle: bool) -> Option<PendingUnloadConfirm> {
        let w = self.workers.get(gpu)?;
        let c = w.client.as_ref()?;
        tracing::info!(%gpu, saved_chats_mib = w.saved_chats >> 20, "a worker drops saved chats: the computer is short of RAM");
        c.send_wire(&WireCommand::GiveBackRam(GiveBackRam { bytes: w.saved_chats, needed: 0 })).ok()?;
        let waiter = if idle { c.start_rpc(&WireCommand::Hello, None, None, c.birth.is_some()).ok().map(|(_, _, rx, wake)| (rx, wake)) } else { None };
        let owner = WorkerLeaseOwner::Permanent { gpu: gpu.clone(), incarnation: w.incarnation };
        Some(PendingUnloadConfirm { gpu: gpu.clone(), owner, constructions: vec![], lease_ids: vec![], client: c.clone(), waiter })
    }

    fn record_arbiter_gpu_uuids(&mut self, gpu_indices: &[u32], gpu_uuids: &[String]) {
        if gpu_indices.len() == gpu_uuids.len() {
            for (&ord, uuid) in gpu_indices.iter().zip(gpu_uuids.iter()) {
                if !uuid.is_empty() {
                    self.arbiter_gpu_uuids.insert(ord, uuid.clone());
                }
            }
        }
    }

    fn resolve_arbiter_ordinals(&self, gpu_indices: &[u32], gpu_uuids: &[String]) -> Vec<u32> {
        let mut out = BTreeSet::new();
        for &ord in gpu_indices {
            out.insert(ord);
        }
        for uuid in gpu_uuids {
            if let Some(info) = self.gpu_info.get(&PhysicalGpuId::new(uuid.clone())) {
                out.insert(info.ordinal);
            } else if let Some((&ord, _)) = self
                .arbiter_gpu_uuids
                .iter()
                .find(|(_, u)| u.as_str() == uuid.as_str())
            {
                out.insert(ord);
            }
        }
        out.into_iter().collect()
    }

    fn uuids_for_ordinals(&self, ordinals: &[u32]) -> Vec<String> {
        let mut out = Vec::with_capacity(ordinals.len());
        for &ord in ordinals {
            let uuid = self.arbiter_gpu_uuids.get(&ord).cloned().or_else(|| {
                self.gpu_info
                    .values()
                    .find(|i| i.ordinal == ord)
                    .map(|i| i.gpu.as_str().to_owned())
                    .filter(|u| u.starts_with("GPU-") || u.starts_with("MIG-"))
            });
            match uuid {
                Some(u) => out.push(u),
                // Omit `*_gpu_uuids` if any ordinal lacks a hardware GPU-/MIG- UUID so the
                // arbiter resolves `*_gpu_indices` cleanly from its assigned GPU table.
                None => return Vec::new(),
            }
        }
        out
    }

    fn gpu_for_ordinal(&self, ordinal: u32) -> Option<PhysicalGpuId> {
        self.gpu_info
            .values()
            .find(|i| i.ordinal == ordinal)
            .map(|i| i.gpu.clone())
    }

    /// True when any live standalone worker process (`execute_standalone_worker` /
    /// `ExclusiveLease` / child under parked parent) currently holds `gpu` and therefore cannot be
    /// live-shrunk through the permanent worker's `SetVramCap` channel.
    fn has_active_standalone_worker_on_gpu(&self, gpu: &PhysicalGpuId) -> bool {
        self.active_standalone_gpus.is_active_on(gpu)
            || self.active_jobs.iter().any(|(jid, active)| {
                active.uses_standalone_worker
                    && self.core.running.contains_key(jid)
                    && active.gang_gpus.contains(gpu)
            })
    }

    /// Mark any open pending VRAM shrink on `gpu` as failed and evaluate ready shrinks so worker
    /// death, retirement, standalone takeover, or a new worker spawning/registering mid-shrink
    /// never leaves a pending shrink hanging or falsely confirms `VramShrunk`.
    fn fail_pending_vram_shrinks_for_gpu(&mut self, gpu: &PhysicalGpuId) {
        let Some(ord) = self.gpu_info.get(gpu).map(|i| i.ordinal) else {
            return;
        };
        let mut changed = false;
        for pending in &mut self.pending_vram_shrinks {
            if let Some(st) = pending.ordinals.get_mut(&ord) {
                if !st.failed {
                    st.awaiting = false;
                    st.failed = true;
                    changed = true;
                }
            }
        }
        if changed {
            self.check_pending_vram_shrinks();
        }
    }

    /// Prune only `ordinals` from any in-flight `pending_vram_shrinks` entries, preserving
    /// sibling GPUs' pending shrink tracking untouched.
    fn prune_pending_vram_shrink_ordinals(&mut self, ordinals: &BTreeSet<u32>) {
        if ordinals.is_empty() || self.pending_vram_shrinks.is_empty() {
            return;
        }
        for pending in &mut self.pending_vram_shrinks {
            let before = pending.ordinals.len();
            pending.ordinals.retain(|ord, _| !ordinals.contains(ord));
            if pending.ordinals.len() < before {
                pending.all_gpus = false;
            }
        }
        self.pending_vram_shrinks
            .retain(|p| !p.ordinals.is_empty());
    }

    fn set_worker_live_external_vram_cap(&self, ordinals: &[u32], gpu_memory_limit: u64) {
        for &ord in ordinals {
            if let Some(gpu) = self.gpu_for_ordinal(ord) {
                if let Some(client) = self.workers.get(&gpu).and_then(|w| w.client.as_ref()) {
                    client
                        .live_external_vram_cap
                        .store(gpu_memory_limit, Ordering::Release);
                }
            }
        }
    }

    /// Dispatch `WireCommand::SetVramCap` to `ordinals`, returning
    /// `(cap_seq, awaiting_ordinals, failed_ordinals)`.
    ///
    /// When `for_shrink` is true, any GPU currently occupied by an active standalone worker
    /// (`execute_standalone_worker` / `ExclusiveLease`) is marked `failed` immediately rather
    /// than querying the idle permanent worker, preventing false `VramShrunk` confirmation while
    /// the standalone process still holds VRAM. Ordinals with a spawning/retrying worker or a
    /// failed `send_wire` also go into `failed`. Ordinals with no worker, no standalone worker,
    /// and not spawning are immediately idle at `0` bytes.
    /// True when any retired/crashed GPU worker process is still being reaped in `reap_threads`
    /// or has not yet proven OS exit in `unproven_worker_births` (failing closed so `ShrinkVram`
    /// never confirms `actual = 0` while a dying worker process may still hold GPU VRAM).
    fn has_pending_or_unproven_worker_reaps(&mut self) -> bool {
        let mut k = 0;
        while k < self.reap_threads.len() {
            if self.reap_threads[k].is_finished() {
                let _ = self.reap_threads.swap_remove(k).join();
            } else {
                k += 1;
            }
        }
        if !self.reap_threads.is_empty() {
            return true;
        }
        let mut births = self
            .unproven_worker_births
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        #[cfg(test)]
        let probe = self
            .birth_state_probe
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        births.retain(|birth| {
            #[cfg(test)]
            if let Some(ref p) = probe {
                return !matches!(p(birth), Ok(platform::process::State::Gone));
            }
            !matches!(birth.state(), Ok(platform::process::State::Gone))
        });
        if !births.is_empty() {
            return true;
        }
        drop(births);
        if self
            .stuck_gpu_pids
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty()
        {
            return false;
        }
        #[cfg(test)]
        let stuck = self
            .stuck_probe
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|p| p())
            .unwrap_or_else(platform::contain::stuck);
        #[cfg(not(test))]
        let stuck = platform::contain::stuck();
        let mut gpu_pids = self
            .stuck_gpu_pids
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        gpu_pids.retain(|pid| stuck.iter().any(|s| s.pid == *pid));
        !gpu_pids.is_empty()
    }

    fn send_set_vram_cap_to_ordinals(
        &mut self,
        ordinals: &[u32],
        gpu_memory_limit: u64,
        for_shrink: bool,
    ) -> (u64, BTreeSet<u32>, BTreeSet<u32>) {
        let cap_seq = self.next_vram_cap_seq;
        self.next_vram_cap_seq = self.next_vram_cap_seq.saturating_add(1).max(1);
        let cmd = WireCommand::SetVramCap(SetVramCap {
            gpu_memory_limit,
            cap_seq,
        });
        let mut awaiting = BTreeSet::new();
        let mut failed = BTreeSet::new();
        for &ord in ordinals {
            let Some(gpu) = self.gpu_for_ordinal(ord) else {
                failed.insert(ord);
                continue;
            };
            if for_shrink && self.has_active_standalone_worker_on_gpu(&gpu) {
                tracing::info!(
                    target: crate::config::MACHINE,
                    %gpu,
                    ordinal = ord,
                    target_mib = gpu_memory_limit >> 20,
                    "refusing live ShrinkVram on GPU occupied by an active standalone worker"
                );
                failed.insert(ord);
                continue;
            }
            if let Some(client) = self.workers.get(&gpu).and_then(|w| w.client.as_ref()) {
                client
                    .live_external_vram_cap
                    .store(gpu_memory_limit, Ordering::Release);
                if client.send_wire(&cmd).is_ok() {
                    client.pushed_vram_cap.store(
                        if gpu_memory_limit == 0 {
                            u64::MAX
                        } else {
                            gpu_memory_limit
                        },
                        Ordering::Release,
                    );
                    awaiting.insert(ord);
                } else {
                    failed.insert(ord);
                }
            } else if self.spawning_gpus.contains(&gpu)
                || self.pending_spawn_retries.contains(&gpu)
                || self.workers.contains_key(&gpu)
                || self.unread.iter().any(|(g, _, _, _)| g == &gpu)
                || self.core.gpus.get(&gpu).is_some_and(|r| r.spawning)
                || (for_shrink && self.has_pending_or_unproven_worker_reaps())
            {
                failed.insert(ord);
            }
        }
        (cap_seq, awaiting, failed)
    }

    fn check_pending_vram_shrinks(&mut self) {
        let Some(arbiter) = self.arbiter.clone() else {
            self.pending_vram_shrinks.clear();
            return;
        };
        let mut remaining = Vec::with_capacity(self.pending_vram_shrinks.len());
        let mut ready = Vec::new();
        for pending in std::mem::take(&mut self.pending_vram_shrinks) {
            if pending.ordinals.values().any(|st| st.awaiting) {
                remaining.push(pending);
            } else {
                ready.push(pending);
            }
        }
        self.pending_vram_shrinks = remaining;

        for pending in ready {
            let lease_matches = self
                .core
                .external_lease
                .as_ref()
                .is_some_and(|l| l.lease_id == pending.lease_id)
                && self.core.external_lease_yielding.is_none()
                && !self.external_yield_reply_pending;
            if !lease_matches {
                continue;
            }
            let lease_gpu_count = self
                .core
                .external_lease
                .as_ref()
                .map_or(0, |l| l.gpu_indices.len());
            // Evaluate each ordinal honestly against its own `old_cap`, `failed` flag, active
            // non-yielding lease membership, and any standalone worker active on that GPU.
            let mut by_committed_cap: BTreeMap<u64, Vec<u32>> = BTreeMap::new();
            let mut failed_or_unshrunk = Vec::new();
            let mut skipped_inactive = false;
            for (&ord, st) in &pending.ordinals {
                let ordinal_actively_leased = self
                    .core
                    .external_lease
                    .as_ref()
                    .is_some_and(|l| l.lease_id == pending.lease_id && l.gpu_indices.contains(&ord))
                    && !self.core.external_lease_yielding_gpus.contains(&ord);
                if !ordinal_actively_leased {
                    // Never confirm `VramShrunk` or restore caps on GPUs that are currently
                    // yielding or no longer actively leased.
                    skipped_inactive = true;
                    continue;
                }
                let standalone_active = self
                    .gpu_for_ordinal(ord)
                    .is_some_and(|g| self.has_active_standalone_worker_on_gpu(&g));
                if st.failed || standalone_active {
                    failed_or_unshrunk.push((ord, st.old_cap, None, st.sent_to_worker));
                    continue;
                }
                let actual = st.actual_vram_bytes.unwrap_or(0);
                if actual <= pending.target_vram_cap_bytes {
                    by_committed_cap
                        .entry(pending.target_vram_cap_bytes)
                        .or_default()
                        .push(ord);
                } else if actual < st.old_cap {
                    tracing::info!(
                        target: crate::config::MACHINE,
                        lease_id = %pending.lease_id,
                        ordinal = ord,
                        target_mib = pending.target_vram_cap_bytes >> 20,
                        actual_mib = actual >> 20,
                        old_cap_mib = st.old_cap >> 20,
                        "live ShrinkVram achieved partial reduction on GPU; committing actual cap"
                    );
                    by_committed_cap.entry(actual).or_default().push(ord);
                } else {
                    failed_or_unshrunk.push((ord, st.old_cap, Some(actual), st.sent_to_worker));
                }
            }
            for (ord, old_cap, actual, sent_to_worker) in &failed_or_unshrunk {
                // Restore both the scheduler's cached cap and (when a live worker received the
                // rejected tight target) the worker's own runtime/varena cap back to `old_cap`,
                // and omit the GPU from `VramShrunk` so the external arbiter escalates cleanly to
                // `Yield` without leaving the worker clamped to the unachievable target.
                let has_live_worker = self
                    .gpu_for_ordinal(*ord)
                    .and_then(|g| self.workers.get(&g))
                    .is_some_and(|w| w.client.is_some());
                if has_live_worker
                    && (*sent_to_worker || actual.is_some())
                    && *old_cap != u64::MAX
                    && *old_cap != pending.target_vram_cap_bytes
                {
                    let _ = self.send_set_vram_cap_to_ordinals(&[*ord], *old_cap, false);
                } else {
                    self.set_worker_live_external_vram_cap(&[*ord], *old_cap);
                }
                tracing::warn!(
                    target: crate::config::MACHINE,
                    lease_id = %pending.lease_id,
                    ordinal = *ord,
                    target_mib = pending.target_vram_cap_bytes >> 20,
                    actual_mib = actual.map(|a| a >> 20),
                    old_cap_mib = *old_cap >> 20,
                    "live ShrinkVram could not commit reduction on GPU; letting arbiter escalate to Yield"
                );
            }
            let single_full_group = pending.all_gpus
                && !skipped_inactive
                && failed_or_unshrunk.is_empty()
                && by_committed_cap.len() == 1
                && self.core.external_lease_yielding_gpus.is_empty()
                && by_committed_cap
                    .values()
                    .next()
                    .is_some_and(|ords| ords.len() == lease_gpu_count);
            for (cap, ords) in by_committed_cap {
                if cap > pending.target_vram_cap_bytes {
                    // Partial reduction: widen the worker's runtime/varena cap from the unachieved
                    // tight target back to the honestly committed `cap`.
                    let _ = self.send_set_vram_cap_to_ordinals(&ords, cap, false);
                } else {
                    self.set_worker_live_external_vram_cap(&ords, cap);
                }
                self.apply_event(CoreEvent::ExternalLeaseVramCapUpdated {
                    lease_id: pending.lease_id.clone(),
                    gpu_indices: ords.clone(),
                    vram_cap_bytes: cap,
                });
                let (out_indices, out_uuids) = if single_full_group {
                    (Vec::new(), Vec::new())
                } else {
                    let uuids = self.uuids_for_ordinals(&ords);
                    (ords, uuids)
                };
                let _ = arbiter.send_vram_shrunk(
                    pending.conn_gen,
                    pending.lease_id.clone(),
                    cap,
                    out_indices,
                    out_uuids,
                );
            }
        }
    }

    fn check_pending_external_yield(&mut self) {
        let full_drained = self.core.is_drained_for_full_external_release();
        let ready = self
            .pending_external_yield
            .as_ref()
            .is_some_and(|_| full_drained);
        if ready {
            if let Some(py) = self.pending_external_yield.take() {
                let _ = py.reply.send(ExternalYieldDrainStatus {
                    active_matched: true,
                    any_paused: py.any_paused || !self.core.paused.is_empty(),
                });
            }
        }
        if let Some(pending) = self.pending_idle_lease_release.as_ref() {
            if pending.lease_id.is_none() && self.core.has_active_or_waiting_work() {
                if let Some(pending) = self.pending_idle_lease_release.take() {
                    let _ = pending.reply.send(None);
                }
            } else if full_drained {
                if let Some(pending) = self.pending_idle_lease_release.take() {
                    let _ = pending.reply.send(Some(pending.lease_id));
                }
            }
        }
        let partial_ready = self
            .pending_external_partial_yield
            .as_ref()
            .is_some_and(|py| {
                self.core
                    .are_ordinals_drained_for_partial_release(&py.draining_ordinals)
            });
        if partial_ready {
            if let Some(py) = self.pending_external_partial_yield.take() {
                let released_gpu_uuids = self.uuids_for_ordinals(&py.draining_ordinals);
                let _ = py.reply.send(ExternalPartialYieldDrainStatus {
                    active_matched: true,
                    full_release: false,
                    any_paused: py.any_paused,
                    released_gpu_indices: py.draining_ordinals,
                    released_gpu_uuids,
                });
            }
        }
    }

    fn fail_waiting_job(&mut self, job_id: JobId, detail: &str) {
        if self.core.queued.contains_key(&job_id) || self.core.paused.contains_key(&job_id) {
            self.apply_event(CoreEvent::PlanFailed {
                job_id,
                reason: detail.to_owned(),
            });
        }
    }

    fn retrying_or_spawning_gpus(&self) -> BTreeSet<PhysicalGpuId> {
        self.spawning_gpus
            .iter()
            .chain(self.pending_spawn_retries.iter())
            .cloned()
            .collect()
    }

    fn maybe_request_external_lease(&mut self) {
        let Some(arbiter) = self.arbiter.clone() else {
            return;
        };
        if self.stopped.load(Ordering::Acquire) || arbiter.is_parked() {
            return;
        }
        // While the arbiter socket is disconnected, leave paused/queued work waiting cleanly so
        // `InboxMsg::ArbiterReconnected` automatically re-acquires leases once reconnected.
        if self.arbiter_disconnected_reason.is_some() || arbiter.is_disconnected() {
            return;
        }
        // A lease that's too small for everybody who waits (or narrower than a waiting multi-GPU
        // job's ideal width when the lease was previously requested for a narrower job) is given
        // back so we can re-acquire a properly sized lease. If an insufficient lease was already
        // asked for that very job, a larger one can't be had, and the job ends.
        let insufficient = self.core.held_external_lease_insufficient_for_waiting();
        let wants_width_upgrade =
            !insufficient && self.core.held_external_lease_wants_width_upgrade_for_waiting();
        if (insufficient || wants_width_upgrade)
            && !self.external_yield_reply_pending
            && !self.external_partial_yield_reply_pending
            && !self.upgrade_in_flight
            && self.lease_acquire_in_flight.is_none()
        {
            let (Some(lease), Some(spec)) = (
                self.core.external_lease.as_ref(),
                self.core.external_lease_request_spec(),
            ) else {
                return;
            };
            if wants_width_upgrade || self.lease_asked_for != Some(spec.job_id) {
                self.upgrade_in_flight = true;
                arbiter.request_lease_upgrade(lease.lease_id.clone());
            } else {
                self.fail_waiting_job(spec.job_id, "the GPU lease that was granted for it is too small for it");
                self.maybe_request_external_lease();
            }
            return;
        }
        // If the held lease names permanently faulted/unknown GPU(s) (excluding GPUs with a
        // transient worker spawn retry planned or underway) leaving too few healthy GPUs for any
        // waiting job, immediately release the lease back to the arbiter and fail the waiting run
        // with a clear reason rather than waiting forever.
        let retrying_or_spawning = self.retrying_or_spawning_gpus();
        if let Some(reason) = self
            .core
            .held_external_lease_faulted_for_waiting(&retrying_or_spawning)
        {
            if !self.external_yield_reply_pending
                && !self.external_partial_yield_reply_pending
                && !self.upgrade_in_flight
                && self.lease_acquire_in_flight.is_none()
            {
                if let Some(lease_id) = self.core.external_lease.as_ref().map(|l| l.lease_id.clone())
                {
                    if let Some(target) = self
                        .lease_asked_for
                        .filter(|id| {
                            self.core.queued.contains_key(id) || self.core.paused.contains_key(id)
                        })
                        .or_else(|| {
                            self.core
                                .external_lease_request_spec()
                                .map(|s| s.job_id)
                        })
                    {
                        self.fail_waiting_job(target, &reason);
                    }
                    self.upgrade_in_flight = true;
                    arbiter.request_lease_upgrade(lease_id);
                }
            }
            return;
        }
        if self.core.external_lease.is_some()
            || self.core.external_lease_yielding.is_some()
            || !self.core.external_lease_yielding_gpus.is_empty()
            || self.external_yield_reply_pending
            || self.external_partial_yield_reply_pending
            || self.upgrade_in_flight
            || self.lease_acquire_in_flight.is_some()
        {
            return;
        }
        let Some(spec) = self.core.external_lease_request_spec() else {
            return;
        };
        let target_job_id = spec.job_id;
        let acquire_seq = self.next_acquire_seq;
        self.next_acquire_seq = self.next_acquire_seq.saturating_add(1);
        let cancel = CancelHandle::new();
        self.lease_acquire_in_flight = Some((acquire_seq, target_job_id, cancel.clone()));
        self.lease_asked_for = Some(target_job_id);
        self.last_requested_ideal_gpus = spec.ideal_gpus.max(1);
        let tx = self.inbox_tx.clone();
        let req = LeaseRequest {
            min_vram_bytes: spec.min_vram_bytes,
            ideal_vram_bytes: spec.ideal_vram_bytes,
            gpu_count: spec.ideal_gpus,
            min_gpus: Some(spec.min_gpus),
            ideal_gpus: Some(spec.ideal_gpus),
            priority: spec.priority.into(),
        };
        match std::thread::Builder::new()
            .name("arbiter-acquire".into())
            .spawn(move || {
                let result = arbiter.acquire_lease(req, &cancel).map(|_| ());
                let _ = tx.send(InboxMsg::ExternalLeaseAcquireDone {
                    acquire_seq,
                    job_id: target_job_id,
                    result,
                });
            }) {
            Ok(handle) => self.job_threads.push(handle),
            Err(err) => {
                self.lease_acquire_in_flight = None;
                tracing::warn!("failed to spawn external lease acquire thread: {err}");
            }
        }
    }

    fn has_any_resident_weights_or_vram(&self) -> bool {
        if self
            .overlays
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .any(|ov| {
                ov.varena_pinned_bytes > 0
                    || ov.varena_reclaimable_bytes > 0
                    || ov.nccl_comm_bytes > 0
                    || !ov.warm_models.is_empty()
            })
        {
            return true;
        }
        for (gpu, w) in &self.workers {
            let owner = WorkerLeaseOwner::Permanent {
                gpu: gpu.clone(),
                incarnation: w.incarnation,
            };
            if !self.leases.resident_constructions(&owner).is_empty()
                || !self.leases.unloading_constructions(&owner).is_empty()
            {
                return true;
            }
            if let Some(c) = &w.client {
                if !c.loaded.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
                    || !c
                        .wasm_loaded
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .is_empty()
                {
                    return true;
                }
            }
        }
        false
    }

    fn run(mut self, rx: mpsc::Receiver<InboxMsg>) {
        while let Ok(msg) = rx.recv() {
            match msg {
                InboxMsg::CoreEvent(ev) => {
                    if let CoreEvent::ResidencyReport {
                        ref gpu,
                        worker_incarnation,
                        ref residency,
                    } = ev
                    {
                        if residency.varena_poisoned {
                            self.kill_worker_now(
                                gpu.clone(),
                                worker_incarnation,
                                "varena_poisoned in residency_report".into(),
                            );
                            continue;
                        }
                        if let Some(w) = self.workers.get_mut(gpu).filter(|w| w.incarnation == worker_incarnation) {
                            w.holds_ram = residency.resident_models.iter().filter(|m| m.holds_ram).map(|m| m.construction.clone()).collect();
                            w.saved_chats = residency.saved_chats_bytes;
                        }
                    }
                    if let CoreEvent::NcclUniqueIdMinted {
                        comm_id,
                        comm_generation,
                        ref gang_gpus,
                        ref unique_id_b64,
                        ..
                    } = ev
                    {
                        if let Some(r0) = gang_gpus.first().cloned() {
                            self.clear_pending_nccl(&r0, comm_id, comm_generation);
                        }
                        let ordered_physical_ranks = gang_gpus
                            .iter()
                            .filter_map(|g| self.gpu_info.get(g).map(|i| i.ordinal))
                            .collect();
                        self.comm_meta.insert(
                            (comm_id, comm_generation),
                            CommMeta {
                                unique_id_b64: unique_id_b64.clone(),
                                ordered_physical_ranks,
                            },
                        );
                    }
                    if let CoreEvent::NcclCommReady { ref gpu, comm_id, comm_generation, .. }
                    | CoreEvent::NcclInitFailed { ref gpu, comm_id, comm_generation, .. } = ev
                    {
                        self.clear_pending_nccl(gpu, comm_id, comm_generation);
                    }
                    let mut hardware_fault_arrived = false;
                    let recovered_gpu = match &ev {
                        CoreEvent::GpuFault { gpu, .. } => {
                            self.hardware_faulted.insert(gpu.clone());
                            self.pending_spawn_retries.remove(gpu);
                            hardware_fault_arrived = true;
                            None
                        }
                        CoreEvent::GpuRecovered { gpu } => {
                            self.hardware_faulted.remove(gpu);
                            self.spawn_failures.remove(gpu);
                            self.pending_spawn_retries.remove(gpu);
                            Some(gpu.clone())
                        }
                        _ => None,
                    };
                    self.apply_event(ev);
                    if let Some((_, target_id, cancel)) = self.lease_acquire_in_flight.as_ref() {
                        if !self.core.queued.contains_key(target_id)
                            && !self.core.paused.contains_key(target_id)
                        {
                            cancel.cancel();
                        }
                    }
                    if self.core.has_waiting_work() {
                        self.maybe_request_external_lease();
                    }
                    if hardware_fault_arrived {
                        self.fail_unservable_queued_jobs();
                    }
                    if let Some(gpu) = recovered_gpu {
                        let _ = self.try_respawn_failed_workers(Some(&gpu));
                    }
                }
                InboxMsg::Submit {
                    mut spec,
                    meta,
                    mut action,
                    yield_flag,
                } => {
                    if meta.uses_standalone_worker
                        || matches!(action, JobAction::ExclusiveLease { .. })
                    {
                        spec.uses_standalone_worker = true;
                    }
                    // Resolve the live attempt on the reactor thread (walking closest parent ->
                    // outermost ancestor so intermediate CPU workflows still link to a parked GPU
                    // ancestor, `GEMINI-NEXT-11` §4 #5 Hang 1). Only the job ID belongs in the
                    // replayable event, never the scoped run key.
                    let mut ancestor_candidates: Vec<&RunKey> = Vec::new();
                    if let Some(parent) = &meta.parent_run_key {
                        ancestor_candidates.push(parent);
                    }
                    for anc in &meta.ancestor_run_keys {
                        if !ancestor_candidates.contains(&anc) {
                            ancestor_candidates.push(anc);
                        }
                    }
                    if !ancestor_candidates.is_empty() {
                        spec.caller_id = ancestor_candidates.into_iter().find_map(|anc| {
                            self.active_jobs.iter().find_map(|(&jid, a)| {
                                (a.meta.run_key.as_ref() == Some(anc)).then_some(jid)
                            })
                        });
                    }
                    let job_id = spec.id;
                    let min_width = spec.allowed_widths.iter().copied().min().unwrap_or(1).max(1);
                    if !self.spawn_failures.is_empty() {
                        let _ = self.try_respawn_failed_workers(None);
                    }
                    if let JobAction::GangInvoke { ref mut payload, .. } = action {
                        if let Some(lease) = payload.slab_lease.take() {
                            let key = spec
                                .shared_slab_key
                                .clone()
                                .unwrap_or_else(|| lease.key().to_owned());
                            self.slab_leases.insert(key, lease);
                        }
                    }
                    self.yield_flags.insert(job_id, yield_flag);
                    self.pending_jobs.insert(
                        job_id,
                        PendingJob { min_width, meta, action, paused: None },
                    );
                    self.apply_event(CoreEvent::SubmitJob(spec));
                    if self.pending_worker_teardown.load(Ordering::Acquire) {
                        tracing::info!(
                            target: crate::config::MACHINE,
                            job_id = job_id.0,
                            "GPU run waiting for pending worker teardown before GPU lease release completes"
                        );
                    }
                    self.fail_unservable_queued_jobs();
                    self.maybe_request_external_lease();
                }
                InboxMsg::JobPaused {
                    job_id,
                    gpu,
                    state,
                    next_step,
                    total_steps,
                    resume_action,
                    waits,
                } => {
                    let (min_width, meta) = self
                        .active_jobs
                        .remove(&job_id)
                        .map_or((1, JobMeta::default()), |a| (a.min_width, a.meta));
                    let state_bytes = state.len() as u64;
                    self.emit_preemption_record(
                        job_id,
                        &meta,
                        "job_paused",
                        gpu.clone(),
                        next_step,
                        total_steps,
                    );
                    self.emit_preemption_record(
                        job_id,
                        &meta,
                        "job_released",
                        gpu,
                        next_step,
                        total_steps,
                    );
                    self.paused_jobs.insert(
                        job_id,
                        PendingJob {
                            min_width,
                            meta,
                            action: resume_action,
                            paused: Some(PausedAt { state, next_step, total_steps }),
                        },
                    );
                    let will_pause = self
                        .core
                        .running
                        .get(&job_id)
                        .is_some_and(|r| r.canceling.is_none());
                    if will_pause {
                        if let Some(py) = self.pending_external_yield.as_mut() {
                            py.any_paused = true;
                        }
                        if let Some(py) = self.pending_external_partial_yield.as_mut() {
                            py.any_paused = true;
                        }
                    }
                    self.apply_event(CoreEvent::JobPaused {
                        job_id,
                        state_bytes,
                        next_step,
                        total_steps,
                    });
                    self.fail_unservable_queued_jobs();
                    self.maybe_request_external_lease();
                    if let Some(waits) = waits.filter(|_| self.core.paused_without_gpus(job_id)) {
                        let _ = waits.send(Resume::Waits);
                    }
                }
                InboxMsg::WorkerSpawned {
                    gpu,
                    ordinal,
                    incarnation,
                    result,
                } => self.on_worker_spawned(gpu, ordinal, incarnation, result),
                InboxMsg::WorkerClosed {
                    gpu,
                    incarnation,
                    reason,
                } => {
                    self.kill_worker_now(gpu, incarnation, reason);
                    if let Some(arbiter) = &self.arbiter {
                        arbiter.notify_idle_changed();
                    }
                }
                InboxMsg::KillWorker {
                    gpu,
                    incarnation,
                    reason,
                } => self.kill_worker_now(gpu, incarnation, reason),
                InboxMsg::NcclInitFailed { comm_id, comm_generation, gang_gpus, gpu, worker_incarnation, detail, poisoned } => {
                    if self.workers.get(&gpu).is_some_and(|w| w.incarnation == worker_incarnation) {
                        self.clear_pending_nccl(&gpu, comm_id, comm_generation);
                    }
                    if poisoned || is_nccl_cuda_error(&detail) {
                        self.kill_worker_now(gpu, worker_incarnation, format!("nccl_init_failed (CUDA error): {detail}"));
                    } else {
                        self.apply_event(CoreEvent::NcclInitFailed { comm_id, comm_generation, gang_gpus, gpu, worker_incarnation, detail });
                    }
                }
                InboxMsg::NcclRefused { gpu, incarnation, detail, poisoned } => {
                    let pending = self.workers.get_mut(&gpu).filter(|w| w.incarnation == incarnation).and_then(|w| w.pending_nccl.take());
                    if poisoned || is_nccl_cuda_error(&detail) {
                        self.kill_worker_now(gpu, incarnation, format!("nccl refused (CUDA error): {detail}"));
                    } else if let Some(p) = pending {
                        self.apply_event(CoreEvent::NcclInitFailed { comm_id: p.comm_id, comm_generation: p.comm_generation, gang_gpus: p.gang_gpus, gpu, worker_incarnation: incarnation, detail });
                    }
                }
                InboxMsg::ForgetProject(project) => {
                    let cmd = WireCommand::ForgetProject(ForgetProject { project });
                    for w in self.workers.values() {
                        if let Some(c) = &w.client {
                            let _ = c.send_wire(&cmd);
                        }
                    }
                }
                InboxMsg::ReleaseConstructions { pid, constructions, why, reply } => {
                    let matched: Vec<_> = self.workers.iter().filter(|(_, w)| w.pid == Some(pid)).collect();
                    let out = (!matched.is_empty()).then(|| matched.into_iter().filter_map(|(gpu, w)| {
                        let wait_confirm = w.client.as_ref().is_some_and(|c| !c.has_blocking_rpc())
                            && !self.core.has_suspended_parent_on_gpu(gpu);
                        self.begin_worker_unload(gpu, w, &constructions, wait_confirm, why)
                    }).collect());
                    let _ = reply.send(out);
                }
                InboxMsg::RetireIdleWorkers { reply } => {
                    let idle: Vec<(PhysicalGpuId, u64)> = self
                        .workers
                        .iter()
                        .filter(|(g, w)| {
                            w.client.is_some()
                                && !self.core.has_suspended_parent_on_gpu(g)
                                && matches!(self.core.gpu_state(g), Some(GpuState::Healthy { .. }))
                        })
                        .map(|(g, w)| (g.clone(), w.incarnation))
                        .collect();
                    for (gpu, inc) in idle {
                        if let Some(w) = self.workers.remove(&gpu) {
                            self.reap_worker_async(w, "retired for native update".into());
                        }
                        self.leases.release_owner(&WorkerLeaseOwner::Permanent {
                            gpu: gpu.clone(),
                            incarnation: inc,
                        });
                        self.fail_pending_vram_shrinks_for_gpu(&gpu);
                        self.apply_event(CoreEvent::WorkerExited {
                            gpu,
                            worker_incarnation: inc,
                            reason: "retired for native update".into(),
                        });
                    }
                    let _ = reply.send(());
                }
                InboxMsg::ReleaseParentGpu {
                    run_key,
                    grant_token,
                    reply,
                } => {
                    let job_id = self
                        .active_jobs
                        .iter()
                        .find_map(|(&jid, a)| (a.meta.run_key.as_ref() == Some(&run_key)).then_some(jid));
                    let Some(job_id) = job_id else {
                        let _ = reply.send(Err(
                            "parent run has no active GPU job in NodeScheduler".into(),
                        ));
                        continue;
                    };
                    self.suspended_parent_jobs.insert(run_key, job_id);
                    self.parent_release_waiters.insert(job_id, reply);
                    self.apply_event(CoreEvent::ParentGpuReleased {
                        job_id,
                        grant_token,
                    });
                }
                InboxMsg::ReacquireParentGpu {
                    run_key,
                    grant_token,
                    reply,
                } => {
                    let job_id = self
                        .suspended_parent_jobs
                        .get(&run_key)
                        .copied()
                        .or_else(|| {
                            self.active_jobs.iter().find_map(|(&jid, a)| {
                                (a.meta.run_key.as_ref() == Some(&run_key)).then_some(jid)
                            })
                        });
                    let Some(job_id) = job_id else {
                        let _ = reply.send(Err(
                            "parent run has no suspended GPU grant in NodeScheduler".into(),
                        ));
                        continue;
                    };
                    self.parent_reacquire_waiters.insert(job_id, reply);
                    self.apply_event(CoreEvent::ParentGpuReacquireRequested {
                        job_id,
                        grant_token,
                    });
                }
                InboxMsg::TryRespawnFailed { reply } => {
                    let started = self.try_respawn_failed_workers(None);
                    let _ = reply.send(started);
                }
                InboxMsg::SpawnRetryDue { gpu } => {
                    if self.pending_spawn_retries.remove(&gpu) && !self.try_respawn_failed_workers(Some(&gpu)) {
                        self.maybe_request_external_lease();
                        self.fail_unservable_queued_jobs();
                    }
                }
                InboxMsg::ReleaseHostRam { files, only_for_runs, reply } => {
                    if only_for_runs && !self.core.gpus.values().any(|gpu| matches!(gpu.state, GpuState::Busy { .. })) {
                        let _ = reply.send(None);
                        continue;
                    }
                    let from = files.map(|files| self.core.idle_that_make_room(&files));
                    let idle: Vec<_> = self.idle_gpus().into_iter().map(|(_, gpu)| gpu).collect();
                    let idle = || idle.iter().filter(|gpu| from.as_ref().is_none_or(|from| from.contains(gpu)));
                    // Saved chats are read again more easily than anything else. A worker that runs something has them to give too.
                    let has_chats = |gpu: &&PhysicalGpuId| self.workers.get(*gpu).is_some_and(|w| w.saved_chats > 0);
                    let busy = || self.workers.keys().filter(|gpu| from.is_none() && !idle().any(|idle| idle == *gpu));
                    let chats = idle().find(has_chats).map(|gpu| (gpu, true)).or_else(|| busy().find(has_chats).map(|gpu| (gpu, false)));
                    if let Some((gpu, waits)) = chats.map(|(gpu, waits)| (gpu.clone(), waits)) {
                        let step = self.begin_chats_drop(&gpu, waits);
                        if let Some(w) = self.workers.get_mut(&gpu) {
                            w.saved_chats = 0;
                        }
                        let _ = reply.send(step);
                    } else {
                        let step = idle().cloned().find_map(|gpu| {
                            let w = self.workers.get(&gpu)?;
                            let asked = w.client.as_ref()?.unconfirmed_unloads.lock().unwrap_or_else(|e| e.into_inner()).clone();
                            let holds: Vec<String> = w.holds_ram.iter().filter(|&model| !asked.contains(model)).cloned().collect();
                            self.begin_worker_unload(&gpu, w, &holds, true, "the computer is short of RAM")
                        });
                        let _ = reply.send(step);
                    }
                }
                InboxMsg::GiveBackHostRam { ram, reply } => {
                    let run = self.running_with_ram();
                    let all = run.iter().map(|(_, held)| held).sum::<u64>().max(1);
                    let asked = run.iter().filter(|(gpu, held)| {
                        let share = |bytes: u64| (u128::from(bytes) * u128::from(*held)).div_ceil(all.into()) as u64;
                        let share = WireCommand::GiveBackRam(GiveBackRam { bytes: share(ram.bytes), needed: share(ram.needed) });
                        self.workers[gpu].client.as_ref().is_some_and(|c| c.send_wire(&share).is_ok())
                    });
                    let _ = reply.send(asked.count() > 0);
                }
                InboxMsg::StopForHostRam { wait, reply } => {
                    if self.ended_for_ram.as_ref().is_some_and(|slot| !slot.is_resolved()) {
                        let _ = reply.send(None);
                        continue;
                    }
                    let most = self.running_with_ram().into_iter().max_by_key(|(_, held)| *held).map(|(gpu, _)| gpu);
                    let new = most.is_some() && !self.core.ram_is_gone;
                    if new {
                        self.apply_event(CoreEvent::HostRam { gone: true });
                    }
                    if wait && self.core.gpus.values().any(|r| matches!(r.state, GpuState::Busy { yielding: true, .. })) {
                        let _ = reply.send(new.then_some("paused"));
                        continue;
                    }
                    let _ = reply.send(most.is_some().then_some("running"));
                    if let Some(gpu) = most {
                        self.ended_for_ram = self.workers[&gpu].client.as_ref().map(|client| Arc::clone(&client.exit_evidence));
                        self.kill_worker_now(gpu.clone(), self.workers[&gpu].incarnation, RAM_TAKEN.into());
                    }
                }
                InboxMsg::HoldFiles { job_id, bytes, reply } => {
                    let fits = self.core.files_fit(bytes, &[]);
                    if fits {
                        self.apply_event(CoreEvent::FilesHeld { job_id, bytes });
                    }
                    let _ = reply.send(fits);
                }
                InboxMsg::ShortOfRam { reply } => {
                    let running = self.core.running.keys().map(|job| self.active_jobs.get(job)?.meta.run_key.clone()).collect();
                    let waits = |job: &JobId| self.pending_jobs.get(job).or_else(|| self.paused_jobs.get(job))?.meta.run_key.clone();
                    let waiting = self.core.kept_off_idle_gpus().into_iter().map(|job| (job, waits(&job))).collect();
                    let _ = reply.send(ShortOfRam { waiting, running });
                }
                InboxMsg::EvictIdle { why, keep, reply } => {
                    let mut pending = Vec::new();
                    for (_, g) in self.idle_gpus() {
                        let Some(w) = self.workers.get(&g) else { continue };
                        let Some(c) = &w.client else { continue };
                        let owner = WorkerLeaseOwner::Permanent { gpu: g.clone(), incarnation: w.incarnation };
                        let mut set: BTreeSet<String> = c.loaded.lock().unwrap_or_else(|e| e.into_inner()).iter().cloned().collect();
                        set.extend(c.wasm_loaded.lock().unwrap_or_else(|e| e.into_inner()).iter().cloned());
                        set.extend(self.leases.resident_constructions(&owner));
                        set.extend(self.leases.unloading_constructions(&owner));
                        set.extend(c.unconfirmed_unloads.lock().unwrap_or_else(|e| e.into_inner()).iter().cloned());
                        let loaded: Vec<String> = set.into_iter().filter(|name| !keep.contains(name)).collect();
                        if let Some(confirm) = self.begin_worker_unload(&g, w, &loaded, true, why) {
                            pending.push(confirm);
                        }
                    }
                    let _ = reply.send(pending);
                }
                InboxMsg::UnloadsAnswered { client, gone } => {
                    client.unconfirmed_unloads.lock().unwrap_or_else(|e| e.into_inner()).retain(|c| !gone.contains(c));
                }
                InboxMsg::FreeMemoryRead(readings) => {
                    self.readings.extend(readings);
                    for (gpu, ordinal, incarnation, result) in std::mem::take(&mut self.unread) {
                        self.on_worker_spawned(gpu, ordinal, incarnation, result);
                    }
                    if !self.core.short_of_memory().is_empty() {
                        self.take_readings();
                    }
                }
                InboxMsg::RefreshIdleNvmlFree {
                    gpu,
                    worker_incarnation,
                    nvml_free_bytes,
                    clear_reclaimable,
                } => {
                    if matches!(self.core.gpu_state(&gpu), Some(GpuState::Healthy { .. })) {
                        let clear_reclaimable = clear_reclaimable || self.releasing(&gpu);
                        self.apply_event(CoreEvent::NvmlFreeUpdated { gpu, worker_incarnation, nvml_free_bytes, others_bytes: None, clear_reclaimable });
                    }
                }
                InboxMsg::KillAllNonblocking { reply } => {
                    let mut killed = 0usize;
                    for w in self.workers.values() {
                        if let Some(ex) = &w.executor {
                            if ex.kill().is_ok() {
                                killed += 1;
                            }
                        } else if let Some(c) = &w.client {
                            c.shutdown_with_reason("killed nonblocking");
                            killed += 1;
                        }
                    }
                    let _ = reply.send(killed);
                }
                InboxMsg::AttachArbiter(client) => {
                    self.arbiter_vram_share_bytes
                        .store(client.vram_share_bytes().unwrap_or(0), Ordering::Release);
                    self.arbiter = Some(client);
                    self.arbiter_disconnected_reason = None;
                    self.apply_event(CoreEvent::ExternalArbiterConfigured { required: true });
                    self.maybe_request_external_lease();
                }
                InboxMsg::ExternalLeaseGranted(mut lease) => {
                    self.upgrade_in_flight = false;
                    self.lease_acquire_in_flight = None;
                    self.pending_vram_shrinks.clear();
                    if lease.requested_ideal_gpus == 0 {
                        lease.requested_ideal_gpus = self
                            .last_requested_ideal_gpus
                            .max(lease.gpu_indices.len() as u32);
                    }
                    let mut to_sync_by_cap: BTreeMap<u64, Vec<u32>> = BTreeMap::new();
                    for &ord in &lease.gpu_indices {
                        let cap = lease.vram_cap_for_gpu(ord);
                        self.set_worker_live_external_vram_cap(&[ord], cap);
                        // If a warm worker previously received a `WireCommand::SetVramCap` on an
                        // earlier lease (e.g. `ShrinkVram(24 GiB)`) and the new lease grants a
                        // different cap (e.g. `94 GiB`), push `SetVramCap(cap)` so the worker's
                        // `vram_cap_controller.live_cap_override()` widens before `Command::Start`.
                        // Fresh workers (`pushed == 0`) send zero extra frames.
                        let pushed = self
                            .gpu_for_ordinal(ord)
                            .and_then(|g| self.workers.get(&g))
                            .and_then(|w| w.client.as_ref())
                            .map_or(0, |c| c.pushed_vram_cap.load(Ordering::Acquire));
                        let expected_pushed = if cap == 0 { u64::MAX } else { cap };
                        if pushed != 0 && pushed != expected_pushed {
                            to_sync_by_cap.entry(cap).or_default().push(ord);
                        }
                    }
                    for (cap, ords) in to_sync_by_cap {
                        let _ = self.send_set_vram_cap_to_ordinals(&ords, cap, false);
                    }
                    self.apply_event(CoreEvent::ExternalLeaseGranted(lease));
                    self.maybe_request_external_lease();
                }
                InboxMsg::ExternalLeaseAcquireDone {
                    acquire_seq,
                    job_id,
                    result,
                } => {
                    let matches_active = self
                        .lease_acquire_in_flight
                        .as_ref()
                        .is_some_and(|(seq, _, _)| *seq == acquire_seq);
                    if !matches_active {
                        continue;
                    }
                    self.lease_acquire_in_flight = None;
                    match result {
                        Ok(()) => self.maybe_request_external_lease(),
                        Err(ArbiterError::Denied { reason }) => {
                            // Fail ONLY the denied job so unrelated waiting jobs with smaller
                            // requirements can immediately acquire their own lease.
                            self.fail_waiting_job(
                                job_id,
                                &format!("external GPU arbiter denied lease: {reason}"),
                            );
                            self.maybe_request_external_lease();
                        }
                        Err(ArbiterError::Canceled) => self.maybe_request_external_lease(),
                        Err(ArbiterError::Parked { .. }) => {}
                        Err(ArbiterError::Io(err)) => {
                            // Keep waiting/paused jobs intact across transient arbiter disconnect;
                            // `InboxMsg::ArbiterReconnected` will re-acquire once reconnected.
                            if !self.stopped.load(Ordering::Acquire) {
                                tracing::warn!(
                                    error = %err,
                                    "external GPU lease acquire interrupted by arbiter disconnect; waiting for reconnect"
                                );
                            }
                        }
                    }
                }
                InboxMsg::BeginExternalYield {
                    lease_id,
                    reason,
                    reply,
                } => {
                    // Serialize `Yield` vs idle-release/`ParkNow` so a concurrent release never
                    // clobbers `pending_external_yield` or emits duplicate `Release` + `Released` (`P0-4`).
                    let active_matched = self
                        .core
                        .external_lease
                        .as_ref()
                        .is_some_and(|l| l.lease_id == lease_id)
                        && self.core.external_lease_yielding.is_none()
                        && !self.external_yield_reply_pending;
                    if !active_matched {
                        let _ = reply.send(ExternalYieldDrainStatus {
                            active_matched: false,
                            any_paused: false,
                        });
                    } else {
                        self.external_yield_reply_pending = true;
                        self.pending_vram_shrinks.clear();
                        self.pending_external_partial_yield = None;
                        self.external_partial_yield_reply_pending = false;
                        self.apply_event(CoreEvent::ExternalLeaseYieldRequested {
                            lease_id: lease_id.clone(),
                            reason,
                        });
                        if self.core.is_drained_for_full_external_release() {
                            let _ = reply.send(ExternalYieldDrainStatus {
                                active_matched: true,
                                any_paused: !self.core.paused.is_empty(),
                            });
                        } else {
                            let runs: Vec<String> = self.core.running.keys()
                                .filter_map(|id| self.active_jobs.get(id)?.meta.run_key.as_ref().map(|key| key.id.clone())).collect();
                            tracing::info!(target: crate::config::MACHINE, ?runs, "the GPU was asked back: it's returned once these have paused or ended");
                            self.pending_external_yield = Some(PendingExternalYield {
                                lease_id,
                                any_paused: false,
                                reply,
                            });
                        }
                    }
                }
                InboxMsg::FinishExternalYield { lease_id } => {
                    self.upgrade_in_flight = false;
                    self.pending_vram_shrinks.clear();
                    if self
                        .pending_external_yield
                        .as_ref()
                        .is_some_and(|py| py.lease_id == lease_id)
                    {
                        self.pending_external_yield = None;
                    }
                    self.apply_event(CoreEvent::ExternalLeaseReleased { lease_id });
                }
                InboxMsg::RetireWorkersForLeaseRelease { reason, reply } => {
                    let retirement = self.take_workers_for_external_release(reason);
                    let _ = reply.send(retirement);
                }
                InboxMsg::DrainReapsForLeaseRelease { reply } => {
                    let reaps = std::mem::take(&mut self.reap_threads);
                    let _ = reply.send(reaps);
                }
                InboxMsg::BeginExternalPartialYield {
                    lease_id,
                    reason,
                    gpu_indices,
                    gpu_uuids,
                    reply,
                } => {
                    self.record_arbiter_gpu_uuids(&gpu_indices, &gpu_uuids);
                    if self.external_yield_reply_pending
                        || self.pending_external_partial_yield.is_some()
                    {
                        let _ = reply.send(ExternalPartialYieldDrainStatus::default());
                        continue;
                    }
                    let requested = self.resolve_arbiter_ordinals(&gpu_indices, &gpu_uuids);
                    match self.core.plan_partial_yield(&lease_id, &requested) {
                        PartialYieldPlan::NotActive => {
                            let _ = reply.send(ExternalPartialYieldDrainStatus::default());
                        }
                        PartialYieldPlan::FullRelease => {
                            let _ = reply.send(ExternalPartialYieldDrainStatus {
                                active_matched: true,
                                full_release: true,
                                any_paused: false,
                                released_gpu_indices: Vec::new(),
                                released_gpu_uuids: Vec::new(),
                            });
                        }
                        PartialYieldPlan::Partial { draining_ordinals } => {
                            self.external_partial_yield_reply_pending = true;
                            self.apply_event(CoreEvent::ExternalLeasePartialYieldRequested {
                                lease_id: lease_id.clone(),
                                gpu_indices: draining_ordinals.clone(),
                                reason,
                            });
                            let drain_set: BTreeSet<u32> = draining_ordinals.iter().copied().collect();
                            self.prune_pending_vram_shrink_ordinals(&drain_set);
                            self.check_pending_vram_shrinks();
                            if self
                                .core
                                .are_ordinals_drained_for_partial_release(&draining_ordinals)
                            {
                                let released_gpu_uuids =
                                    self.uuids_for_ordinals(&draining_ordinals);
                                let _ = reply.send(ExternalPartialYieldDrainStatus {
                                    active_matched: true,
                                    full_release: false,
                                    any_paused: false,
                                    released_gpu_indices: draining_ordinals,
                                    released_gpu_uuids,
                                });
                            } else {
                                self.pending_external_partial_yield =
                                    Some(PendingExternalPartialYield {
                                        lease_id,
                                        draining_ordinals,
                                        any_paused: false,
                                        reply,
                                    });
                            }
                        }
                    }
                }
                InboxMsg::FinishExternalPartialYield {
                    lease_id,
                    released_gpu_indices,
                } => {
                    if self
                        .pending_external_partial_yield
                        .as_ref()
                        .is_some_and(|py| py.lease_id == lease_id)
                    {
                        self.pending_external_partial_yield = None;
                    }
                    self.apply_event(CoreEvent::ExternalLeasePartialReleased {
                        lease_id,
                        released_gpu_indices,
                    });
                }
                InboxMsg::ExternalPartialYieldNotified => {
                    self.external_partial_yield_reply_pending = false;
                    self.maybe_request_external_lease();
                }
                InboxMsg::ExternalLeaseExpanded {
                    lease_id,
                    gpu_indices,
                    gpu_uuids,
                    vram_cap_bytes,
                } => {
                    let can_expand = self.core.external_lease.as_ref().is_some_and(|l| {
                        l.lease_id == lease_id && self.core.external_lease_yielding.is_none()
                    }) && !self.external_yield_reply_pending
                        && !self.external_partial_yield_reply_pending
                        && self.core.external_lease_yielding_gpus.is_empty();
                    if !can_expand {
                        continue;
                    }
                    self.record_arbiter_gpu_uuids(&gpu_indices, &gpu_uuids);
                    let existing_ordinals: BTreeSet<u32> = self
                        .core
                        .external_lease
                        .as_ref()
                        .map(|l| l.gpu_indices.iter().copied().collect())
                        .unwrap_or_default();
                    let added: Vec<u32> = self
                        .resolve_arbiter_ordinals(&gpu_indices, &gpu_uuids)
                        .into_iter()
                        .filter(|ord| !existing_ordinals.contains(ord))
                        .collect();
                    if !added.is_empty() {
                        let added_set: BTreeSet<u32> = added.iter().copied().collect();
                        self.prune_pending_vram_shrink_ordinals(&added_set);
                        if vram_cap_bytes > 0 {
                            let _ =
                                self.send_set_vram_cap_to_ordinals(&added, vram_cap_bytes, false);
                        }
                        self.apply_event(CoreEvent::ExternalLeaseExpanded {
                            lease_id,
                            gpu_indices: added,
                            vram_cap_bytes,
                        });
                        self.maybe_request_external_lease();
                    }
                }
                InboxMsg::ExternalShrinkVram {
                    conn_gen,
                    lease_id,
                    target_vram_cap_bytes,
                    deadline_ms,
                    reason,
                    gpu_indices,
                    gpu_uuids,
                } => {
                    self.record_arbiter_gpu_uuids(&gpu_indices, &gpu_uuids);
                    let Some(lease) = self.core.external_lease.as_ref().filter(|l| {
                        l.lease_id == lease_id
                            && self.core.external_lease_yielding.is_none()
                            && !self.external_yield_reply_pending
                    }) else {
                        continue;
                    };
                    let requested_all = gpu_indices.is_empty() && gpu_uuids.is_empty();
                    let target_ordinals: Vec<u32> = if requested_all {
                        lease
                            .gpu_indices
                            .iter()
                            .copied()
                            .filter(|ord| !self.core.external_lease_yielding_gpus.contains(ord))
                            .collect()
                    } else {
                        self.resolve_arbiter_ordinals(&gpu_indices, &gpu_uuids)
                            .into_iter()
                            .filter(|ord| {
                                lease.gpu_indices.contains(ord)
                                    && !self.core.external_lease_yielding_gpus.contains(ord)
                            })
                            .collect()
                    };
                    let all_gpus = requested_all
                        && target_ordinals.len() == lease.gpu_indices.len()
                        && self.core.external_lease_yielding_gpus.is_empty();
                    if target_ordinals.is_empty() || target_vram_cap_bytes == 0 {
                        continue;
                    }
                    let old_caps: BTreeMap<u32, u64> = target_ordinals
                        .iter()
                        .map(|&ord| (ord, lease.vram_cap_for_gpu(ord)))
                        .collect();
                    let target_set: BTreeSet<u32> = target_ordinals.iter().copied().collect();
                    self.prune_pending_vram_shrink_ordinals(&target_set);
                    tracing::info!(
                        target: crate::config::MACHINE,
                        lease_id = %lease_id,
                        target_mib = target_vram_cap_bytes >> 20,
                        deadline_ms,
                        gpus = ?target_ordinals,
                        reason = %reason,
                        "applying live external arbiter ShrinkVram without pausing active jobs"
                    );
                    let (cap_seq, awaiting, failed) = self.send_set_vram_cap_to_ordinals(
                        &target_ordinals,
                        target_vram_cap_bytes,
                        true,
                    );
                    let mut ordinals_state = BTreeMap::new();
                    for &ord in &target_ordinals {
                        let old_cap = old_caps.get(&ord).copied().unwrap_or(u64::MAX);
                        let is_awaiting = awaiting.contains(&ord);
                        let is_failed = failed.contains(&ord);
                        ordinals_state.insert(
                            ord,
                            OrdinalShrinkState {
                                old_cap,
                                awaiting: is_awaiting,
                                sent_to_worker: is_awaiting,
                                actual_vram_bytes: if !is_awaiting && !is_failed {
                                    Some(0)
                                } else {
                                    None
                                },
                                failed: is_failed,
                            },
                        );
                    }
                    self.pending_vram_shrinks.push(PendingExternalVramShrink {
                        conn_gen,
                        lease_id,
                        cap_seq,
                        target_vram_cap_bytes,
                        ordinals: ordinals_state,
                        all_gpus,
                    });
                    self.check_pending_vram_shrinks();
                }
                InboxMsg::ExternalExpandVram {
                    lease_id,
                    new_vram_cap_bytes,
                    gpu_indices,
                    gpu_uuids,
                } => {
                    self.record_arbiter_gpu_uuids(&gpu_indices, &gpu_uuids);
                    let Some(lease) = self.core.external_lease.as_ref().filter(|l| {
                        l.lease_id == lease_id
                            && self.core.external_lease_yielding.is_none()
                            && !self.external_yield_reply_pending
                    }) else {
                        continue;
                    };
                    let target_ordinals: Vec<u32> =
                        if gpu_indices.is_empty() && gpu_uuids.is_empty() {
                            lease
                                .gpu_indices
                                .iter()
                                .copied()
                                .filter(|ord| !self.core.external_lease_yielding_gpus.contains(ord))
                                .collect()
                        } else {
                            self.resolve_arbiter_ordinals(&gpu_indices, &gpu_uuids)
                                .into_iter()
                                .filter(|ord| {
                                    lease.gpu_indices.contains(ord)
                                        && !self.core.external_lease_yielding_gpus.contains(ord)
                                })
                                .collect()
                        };
                    if target_ordinals.is_empty() || new_vram_cap_bytes == 0 {
                        continue;
                    }
                    let target_set: BTreeSet<u32> = target_ordinals.iter().copied().collect();
                    self.prune_pending_vram_shrink_ordinals(&target_set);
                    self.check_pending_vram_shrinks();
                    tracing::info!(
                        target: crate::config::MACHINE,
                        lease_id = %lease_id,
                        new_cap_mib = new_vram_cap_bytes >> 20,
                        gpus = ?target_ordinals,
                        "applying live external arbiter ExpandVram"
                    );
                    self.apply_event(CoreEvent::ExternalLeaseVramCapUpdated {
                        lease_id,
                        gpu_indices: target_ordinals.clone(),
                        vram_cap_bytes: new_vram_cap_bytes,
                    });
                    let _ = self.send_set_vram_cap_to_ordinals(
                        &target_ordinals,
                        new_vram_cap_bytes,
                        false,
                    );
                }
                InboxMsg::WorkerVramCapApplied {
                    gpu,
                    worker_incarnation,
                    vram_cap_bytes,
                    actual_vram_bytes,
                    cap_seq,
                } => {
                    if !self
                        .workers
                        .get(&gpu)
                        .is_some_and(|w| w.incarnation == worker_incarnation)
                    {
                        continue;
                    }
                    let Some(ord) = self.gpu_info.get(&gpu).map(|i| i.ordinal) else {
                        continue;
                    };
                    tracing::debug!(
                        target: crate::config::MACHINE,
                        %gpu,
                        ordinal = ord,
                        cap_seq,
                        vram_cap_mib = vram_cap_bytes >> 20,
                        actual_vram_mib = actual_vram_bytes >> 20,
                        "worker committed live VRAM cap update"
                    );
                    for pending in &mut self.pending_vram_shrinks {
                        if cap_seq == 0 || cap_seq >= pending.cap_seq {
                            if let Some(st) = pending.ordinals.get_mut(&ord) {
                                if st.awaiting {
                                    st.awaiting = false;
                                    st.actual_vram_bytes = Some(actual_vram_bytes);
                                }
                            }
                        }
                    }
                    self.check_pending_vram_shrinks();
                }
                InboxMsg::MarkStandaloneWorkerActive { job_id } => {
                    let gpus = if let Some(active) = self.active_jobs.get_mut(&job_id) {
                        active.uses_standalone_worker = true;
                        active.gang_gpus.clone()
                    } else {
                        Vec::new()
                    };
                    for gpu in gpus {
                        self.fail_pending_vram_shrinks_for_gpu(&gpu);
                    }
                }
                #[cfg(test)]
                InboxMsg::PendingVramShrinkCount { reply } => {
                    let _ = reply.send(self.pending_vram_shrinks.len());
                }
                InboxMsg::TryBeginIdleLeaseRelease { reply } => {
                    let has_aborting_comm = self
                        .core
                        .comms
                        .values()
                        .any(|st| matches!(st, super::types::CommState::Aborting { .. }));
                    let busy = self.core.has_active_or_waiting_work()
                        || self.core.external_lease_yielding.is_some()
                        || !self.core.external_lease_yielding_gpus.is_empty()
                        || self.external_yield_reply_pending
                        || self.external_partial_yield_reply_pending
                        || self.pending_idle_lease_release.is_some()
                        || (self.core.external_lease.is_none() && has_aborting_comm);
                    if busy {
                        let _ = reply.send(None);
                    } else {
                        let lease_id = self.core.external_lease.as_ref().map(|l| l.lease_id.clone());
                        if lease_id.is_none()
                            && !self.has_any_resident_weights_or_vram()
                            && self.workers.is_empty()
                            && self.core.comms.is_empty()
                        {
                            let _ = reply.send(None);
                        } else {
                            if let Some(id) = &lease_id {
                                // Only fence `external_yield_reply_pending` when an actual lease is
                                // being released, and transition through the WAL.
                                self.external_yield_reply_pending = true;
                                self.pending_vram_shrinks.clear();
                                self.apply_event(CoreEvent::ExternalLeaseYieldRequested {
                                    lease_id: id.clone(),
                                    reason: "idle_vram_release".into(),
                                });
                            }
                            if self.core.is_drained_for_full_external_release() || lease_id.is_none() {
                                let _ = reply.send(Some(lease_id));
                            } else {
                                // Wait for in-flight `AbortNcclComm` acks to free communicator VRAM
                                // before returning to `release_external_lease_if_idle`.
                                self.pending_idle_lease_release =
                                    Some(PendingIdleLeaseRelease { lease_id, reply });
                            }
                        }
                    }
                }
                InboxMsg::FinishIdleLeaseRelease { lease_id } => {
                    self.pending_idle_lease_release = None;
                    if let Some(id) = lease_id {
                        self.apply_event(CoreEvent::ExternalLeaseReleased { lease_id: id });
                    }
                }
                InboxMsg::ExternalLeaseNotified => {
                    self.external_yield_reply_pending = false;
                    self.upgrade_in_flight = false;
                    self.maybe_request_external_lease();
                }
                InboxMsg::RetryExternalLease => {
                    self.maybe_request_external_lease();
                }
                InboxMsg::ArbiterDisconnected { reason } => {
                    // Transient disconnect: drop stale lease and cancel any in-flight acquire,
                    // keeping paused and queued jobs intact until `ArbiterReconnected`.
                    self.arbiter_disconnected_reason = Some(reason);
                    self.external_yield_reply_pending = false;
                    self.external_partial_yield_reply_pending = false;
                    self.upgrade_in_flight = false;
                    self.pending_external_yield = None;
                    self.pending_idle_lease_release = None;
                    self.pending_external_partial_yield = None;
                    self.pending_worker_teardown.store(false, Ordering::Release);
                    self.pending_vram_shrinks.clear();
                    if let Some((_, _, cancel)) = self.lease_acquire_in_flight.take() {
                        cancel.cancel();
                    }
                    if let Some(lease_id) =
                        self.core.external_lease.as_ref().map(|l| l.lease_id.clone())
                    {
                        self.apply_event(CoreEvent::ExternalLeaseReleased { lease_id });
                    }
                }
                InboxMsg::ArbiterReconnected => {
                    self.arbiter_disconnected_reason = None;
                    if let Some(a) = &self.arbiter {
                        self.arbiter_vram_share_bytes
                            .store(a.vram_share_bytes().unwrap_or(0), Ordering::Release);
                    }
                    self.maybe_request_external_lease();
                }
                InboxMsg::Replay { from_seq, reply } => drop(reply.send(self.wal.replay(from_seq))),
                #[cfg(test)]
                InboxMsg::BeforeEachEvent(does) => self.before_each_event = Some(does),
                InboxMsg::Shutdown { reply } => {
                    self.shutdown_all();
                    let _ = reply.send(());
                    return;
                }
            }
            self.prune_finished_threads();
        }
        self.shutdown_all();
    }

    /// Until the worker answers a release, a reading may already hold what it still lists as reclaimable.
    fn releasing(&self, gpu: &PhysicalGpuId) -> bool {
        self.workers.get(gpu).and_then(|w| w.client.as_ref())
            .is_some_and(|c| !c.unconfirmed_unloads.lock().unwrap_or_else(|e| e.into_inner()).is_empty())
    }

    /// Detach all live, buffered, or in-flight-spawning workers on GPUs that are not actively
    /// leased under `--gpu-arbiter-socket`, transition those GPUs cleanly to unleased in `Core`
    /// (zero auto-respawn, zero fault taint), and hand all teardown/reap handles back to the caller
    /// so child processes are guaranteed dead & reaped strictly BEFORE `ClientMsg::Released`.
    fn take_workers_for_external_release(&mut self, reason: String) -> LeaseReleaseRetirement {
        let mut workers = Vec::new();
        let mut rejected_executors = Vec::new();
        let mut in_flight_spawns = Vec::new();
        if !self.core.external_lease_required {
            return LeaseReleaseRetirement {
                workers,
                rejected_executors,
                in_flight_spawns,
                in_flight_reaps: Vec::new(),
            };
        }

        // 1. Live workers on GPUs not actively leased.
        let retire_live: Vec<(PhysicalGpuId, u64)> = self
            .workers
            .iter()
            .filter(|(g, _)| {
                let ord = self.gpu_info.get(*g).map_or(0, |i| i.ordinal);
                !self.core.gpu_actively_leased(ord)
            })
            .map(|(g, w)| (g.clone(), w.incarnation))
            .collect();
        for (gpu, inc) in retire_live {
            self.pending_spawn_retries.remove(&gpu);
            if let Some(w) = self.workers.remove(&gpu) {
                if let Some(c) = &w.client {
                    c.shutdown_with_reason(&reason);
                }
                workers.push((w, reason.clone()));
            }
            self.leases
                .release_owner(&WorkerLeaseOwner::Permanent { gpu: gpu.clone(), incarnation: inc });
            self.fail_pending_vram_shrinks_for_gpu(&gpu);
            self.apply_event(CoreEvent::WorkerExited {
                gpu,
                worker_incarnation: inc,
                reason: reason.clone(),
            });
        }

        // 2. Buffered `unread` workers on GPUs not actively leased.
        let mut kept_unread = Vec::new();
        for (gpu, ordinal, inc, result) in std::mem::take(&mut self.unread) {
            if self.core.gpu_actively_leased(ordinal) {
                kept_unread.push((gpu, ordinal, inc, result));
                continue;
            }
            self.spawning_gpus.remove(&gpu);
            self.pending_spawn_retries.remove(&gpu);
            if let Ok(Some(mut spawned)) = result {
                if let Some(ex) = spawned.executor.take() {
                    rejected_executors.push(ex);
                } else {
                    let _ = spawned.read_stream.shutdown(std::net::Shutdown::Both);
                    #[cfg(test)]
                    if let Some(hook) = spawned.reap_hook.take() {
                        let _ = hook();
                    }
                }
            }
            self.leases
                .release_owner(&WorkerLeaseOwner::Permanent { gpu: gpu.clone(), incarnation: inc });
            self.fail_pending_vram_shrinks_for_gpu(&gpu);
            let core_inc = self.core.gpus.get(&gpu).map_or(inc, |r| r.incarnation);
            self.apply_event(CoreEvent::WorkerExited {
                gpu,
                worker_incarnation: core_inc,
                reason: reason.clone(),
            });
        }
        self.unread = kept_unread;

        // 3. In-flight `spawn-worker-*` threads and any non-unleased GPUs without a live worker
        //    on GPUs not actively leased: transition GPU to unleased so late `WorkerSpawned` is
        //    rejected & reaped, and return join handles to wait for completion.
        let mut kept_spawns = Vec::new();
        for (gpu, inc, handle) in std::mem::take(&mut self.worker_spawn_threads) {
            let ord = self.gpu_info.get(&gpu).map_or(0, |i| i.ordinal);
            if self.core.gpu_actively_leased(ord) {
                kept_spawns.push((gpu, inc, handle));
            } else {
                in_flight_spawns.push(handle);
            }
        }
        self.worker_spawn_threads = kept_spawns;

        let retiring_booting: Vec<(PhysicalGpuId, u64)> = self
            .core
            .gpus
            .iter()
            .filter(|(g, r)| {
                !r.is_unleased()
                    && !self.workers.contains_key(*g)
                    && !self.spawn_failures.contains_key(*g)
                    && !self.core.gpu_actively_leased(r.ordinal)
            })
            .map(|(g, r)| (g.clone(), r.incarnation))
            .collect();
        for (gpu, core_inc) in retiring_booting {
            self.spawning_gpus.remove(&gpu);
            self.pending_spawn_retries.remove(&gpu);
            self.fail_pending_vram_shrinks_for_gpu(&gpu);
            self.apply_event(CoreEvent::WorkerExited {
                gpu,
                worker_incarnation: core_inc,
                reason: reason.clone(),
            });
        }

        // 4. Clear transient (retryable) spawn failures on released GPUs that are NOT hardware-faulted
        //    so a stale failure from an earlier lease never blocks or taints a future grant.
        let clear_retryable: Vec<(PhysicalGpuId, u64)> = self
            .spawn_failures
            .iter()
            .filter(|(g, sf)| {
                let ord = self.gpu_info.get(*g).map_or(0, |i| i.ordinal);
                sf.retryable
                    && !self.hardware_faulted.contains(*g)
                    && !self.core.gpu_actively_leased(ord)
            })
            .filter_map(|(g, _)| {
                let r = self.core.gpus.get(g)?;
                Some((g.clone(), r.incarnation))
            })
            .collect();
        for (gpu, core_inc) in clear_retryable {
            self.spawn_failures.remove(&gpu);
            self.pending_spawn_retries.remove(&gpu);
            self.apply_event(CoreEvent::WorkerExited {
                gpu: gpu.clone(),
                worker_incarnation: core_inc,
                reason: reason.clone(),
            });
            self.apply_event(CoreEvent::GpuRecovered { gpu });
        }

        let in_flight_reaps = std::mem::take(&mut self.reap_threads);
        self.publish_snapshots();
        LeaseReleaseRetirement {
            workers,
            rejected_executors,
            in_flight_spawns,
            in_flight_reaps,
        }
    }

    /// Gives the core the latest reading of each GPU that no job is on, unless its worker reported since: what is free and what
    /// the worker can give back count together only as of one moment.
    fn take_readings(&mut self) {
        for (gpu, FreeMemory { asked, free, used, others }) in self.readings.clone() {
            let Some(r) = self
                .core
                .gpus
                .get(&gpu)
                .filter(|r| !r.is_unleased() && !matches!(r.state, GpuState::Busy { .. }))
            else {
                continue;
            };
            let clear_reclaimable = self.releasing(&gpu);
            // The driver lists a worker once it uses the GPU: until its first report it holds nothing. While it lets go of memory,
            // what it still holds isn't known.
            let others_bytes = others.or((!r.worker_reported).then_some(used)).filter(|_| !clear_reclaimable);
            let same = r.nvml_free == Some(free) && r.others == others_bytes;
            if same || r.nvml_free.is_some() && self.known.get(&gpu).is_some_and(|at| *at >= asked) {
                continue;
            }
            let worker_incarnation = r.incarnation;
            self.apply_event(CoreEvent::NvmlFreeUpdated { gpu, worker_incarnation, nvml_free_bytes: Some(free), others_bytes, clear_reclaimable });
        }
    }

    fn shutdown_all(&mut self) {
        self.stopped.store(true, Ordering::Release);
        if let Some((_, _, cancel)) = self.lease_acquire_in_flight.take() {
            cancel.cancel();
        }
        self.pending_external_yield = None;
        self.pending_idle_lease_release = None;
        self.pending_external_partial_yield = None;
        self.pending_vram_shrinks.clear();
        self.arbiter = None;
        for (gpu, ordinal, incarnation, result) in std::mem::take(&mut self.unread) {
            self.on_worker_spawned(gpu, ordinal, incarnation, result);
        }
        self.worker_liveness.write().unwrap_or_else(|e| e.into_inner()).clear();
        if let Some(sig) = &self.stop_signal { sig.set(); }
        for (_, pending) in std::mem::take(&mut self.pending_jobs)
            .into_iter()
            .chain(std::mem::take(&mut self.paused_jobs))
        {
            let err = io::Error::new(io::ErrorKind::Interrupted, "node scheduler stopped");
            match pending.action {
                JobAction::GangInvoke { reply, .. } => {
                    let _ = reply.send(Err(err));
                }
                JobAction::ExclusiveLease { reply } => {
                    let _ = reply.send(Err(err));
                }
                JobAction::OnDispatch(cb) => cb(Err("node scheduler stopped".into())),
            }
        }
        for (_, waiter) in std::mem::take(&mut self.parent_release_waiters) {
            let _ = waiter.send(Err("node scheduler stopped".into()));
        }
        for (_, waiter) in std::mem::take(&mut self.parent_reacquire_waiters) {
            let _ = waiter.send(Err("node scheduler stopped".into()));
        }
        self.suspended_parent_jobs.clear();
        let workers = std::mem::take(&mut self.workers);
        for (gpu, w) in workers {
            let inc = w.incarnation;
            self.reap_worker_async(w, "node scheduler stopped".into());
            self.leases.release_owner(&WorkerLeaseOwner::Permanent {
                gpu,
                incarnation: inc,
            });
        }
        for t in self.reap_threads.drain(..) {
            let _ = t.join();
        }
        for (_, _, t) in self.worker_spawn_threads.drain(..) {
            let _ = t.join();
        }
        for t in self.spawn_threads.drain(..) {
            let _ = t.join();
        }
        for t in self.job_threads.drain(..) {
            let _ = t.join();
        }
        self.leases.release_all();
    }

    fn prune_finished_threads(&mut self) {
        let mut i = 0;
        while i < self.spawn_threads.len() {
            if self.spawn_threads[i].is_finished() {
                let _ = self.spawn_threads.swap_remove(i).join();
            } else {
                i += 1;
            }
        }
        // Do NOT prune `self.worker_spawn_threads` here: each entry is consumed strictly when
        // `on_worker_spawned` processes its `(gpu, inc)` message (or when lease release/shutdown
        // detaches it), preventing a finished spawn thread from disappearing before its queued
        // `WorkerSpawned` message is drained.
        let mut j = 0;
        while j < self.job_threads.len() {
            if self.job_threads[j].is_finished() {
                let _ = self.job_threads.swap_remove(j).join();
            } else {
                j += 1;
            }
        }
        let mut k = 0;
        while k < self.reap_threads.len() {
            if self.reap_threads[k].is_finished() {
                let _ = self.reap_threads.swap_remove(k).join();
            } else {
                k += 1;
            }
        }
    }

    fn publish_snapshots(&self) {
        *self.short_of_memory.write().unwrap_or_else(|e| e.into_inner()) = self.core.short_of_memory();
        *self.pauses.write().unwrap_or_else(|e| e.into_inner()) = self.core.pauses();
        *self.short_of_ram.write().unwrap_or_else(|e| e.into_inner()) = self.core.short_of_ram(self.now_tick());
        let mut ov = self.core.gpu_status_overlays();
        for (gpu, overlay) in &mut ov {
            overlay.others_told = self.readings.get(gpu).is_some_and(|read| read.others.is_some());
        }
        *self.overlays.write().unwrap_or_else(|e| e.into_inner()) = ov;
        let mut liveness = Vec::with_capacity(self.gpu_info.len());
        let mut occ: Vec<GpuOccupancy> = self
            .gpu_info
            .values()
            .map(|info| {
                let st = self.core.gpu_state(&info.gpu);
                let unleased = self.core.is_gpu_unleased(&info.gpu);
                let (out_of_service, busy, job_id) = match st {
                    Some(GpuState::Out { .. }) if unleased => (false, false, None),
                    Some(GpuState::Out { .. }) | None => (true, false, None),
                    Some(GpuState::Busy { job_id, .. }) => (false, true, Some(*job_id)),
                    Some(GpuState::Healthy { .. } | GpuState::DrainingForGang { .. }) => {
                        (false, false, None)
                    }
                };
                let (spawn_fault_reason, spawn_retryable, spawn_init_error, spawn_stderr_tail) =
                    if self.spawning_gpus.contains(&info.gpu) {
                        (None, false, false, None)
                    } else {
                        self.spawn_failures.get(&info.gpu).map_or(
                            (None, false, false, None),
                            |sf| {
                                (
                                    Some(sf.reason.clone()),
                                    sf.retryable,
                                    sf.init_error,
                                    sf.stderr_tail.clone(),
                                )
                            },
                        )
                    };
                let meta = job_id
                    .and_then(|jid| self.active_jobs.get(&jid))
                    .map(|a| &a.meta);
                let w = self.workers.get(&info.gpu);
                if !out_of_service {
                    if let Some(w) = w {
                        if let Some(c) = w.client.as_ref() {
                            liveness.push(WorkerLivenessEntry {
                                gpu: info.gpu.clone(),
                                incarnation: w.incarnation,
                                birth: c.birth.clone(),
                                alive: Arc::clone(&c.alive),
                            });
                        }
                    }
                }
                GpuOccupancy {
                    gpu: info.gpu.clone(),
                    ordinal: info.ordinal,
                    out_of_service,
                    spawn_fault_reason,
                    spawn_retryable,
                    spawn_init_error,
                    spawn_stderr_tail,
                    busy,
                    job_id,
                    root_key: meta.and_then(|m| m.root_key.clone()),
                    run_key: meta.and_then(|m| m.run_key.clone()),
                    worker_pid: w.and_then(|w| w.pid),
                    birth: w.and_then(|w| w.client.as_ref()).and_then(|c| c.birth.clone()),
                    worker_incarnation: w.map_or(0, |w| w.incarnation),
                }
            })
            .collect();
        occ.sort_by_key(|o| o.ordinal);
        *self.occupancy.write().unwrap_or_else(|e| e.into_inner()) = occ;
        *self.worker_liveness.write().unwrap_or_else(|e| e.into_inner()) = liveness;
        *self
            .active_external_lease
            .write()
            .unwrap_or_else(|e| e.into_inner()) = self.core.external_lease.clone();
        self.lease_asked_back.store(self.core.external_lease_yielding.is_some(), Ordering::Release);
        let active_or_waiting =
            self.core.running.len() + self.core.queued.len() + self.core.paused.len();
        let became_idle = {
            let mut tracker = self.idle_tracker.lock().unwrap_or_else(|e| e.into_inner());
            let prev = tracker.active_or_waiting;
            tracker.active_or_waiting = active_or_waiting;
            if active_or_waiting > 0 {
                tracker.idle_since = None;
                false
            } else if prev > 0 || tracker.idle_since.is_none() {
                tracker.idle_since = Some(Instant::now());
                tracker.idle_episode = tracker.idle_episode.saturating_add(1);
                true
            } else {
                false
            }
        };
        if became_idle {
            if let Some(arbiter) = self.arbiter.as_ref() {
                arbiter.notify_idle_changed();
            }
        }
        if let Some(cb) = self.wake.read().unwrap_or_else(|e| e.into_inner()).as_ref() {
            cb();
        }
    }

    fn send_worker_wire(&self, gpu: &PhysicalGpuId, inc: u64, wire: &WireCommand) -> Result<(), String> {
        let c = self.workers.get(gpu).filter(|w| w.incarnation == inc).and_then(|w| w.client.as_ref())
            .ok_or_else(|| format!("worker {gpu} unavailable"))?;
        c.send_wire(wire).map_err(|e| e.to_string())
    }

    fn emit_preemption_record(
        &self,
        job_id: JobId,
        meta: &JobMeta,
        event: &'static str,
        gpu: PhysicalGpuId,
        next_step: u32,
        total_steps: u32,
    ) {
        let run_id = meta
            .run_key
            .as_ref()
            .map(|k| k.id.as_str())
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| job_id.to_string());
        let rec = PreemptionLogRecord {
            run_id,
            job_id,
            timestamp_utc: jiff::Timestamp::now().to_string(),
            event,
            gpu,
            next_step,
            total_steps,
        };
        tracing::info!(
            target: crate::config::MACHINE,
            run_id = %rec.run_id, job_id = rec.job_id.0, timestamp_utc = %rec.timestamp_utc,
            event = rec.event, gpu = %rec.gpu, next_step = rec.next_step,
            total_steps = rec.total_steps,
            "scheduler_yield run_id={} job_id={} timestamp_utc={} event={} gpu={} next_step={} total_steps={}",
            rec.run_id, rec.job_id.0, rec.timestamp_utc, rec.event, rec.gpu, rec.next_step, rec.total_steps,
        );
        if let Some(hook) = self.preemption_hook.read().unwrap_or_else(|e| e.into_inner()).as_ref() {
            hook(&rec);
        }
    }

    fn finish_applied_event(&mut self, cmds: Vec<CoreCommand>) {
        self.execute_commands(cmds);
        self.publish_snapshots();
        self.check_pending_external_yield();
    }

    fn apply_event(&mut self, ev: CoreEvent) {
        #[cfg(test)]
        if let Some(does) = &mut self.before_each_event { does(&ev); }
        match &ev {
            CoreEvent::ResidencyReport { gpu, .. } | CoreEvent::NvmlFreeUpdated { gpu, .. } => drop(self.known.insert(gpu.clone(), Instant::now())),
            CoreEvent::SubmitJob(_) | CoreEvent::WorkerRegistered { .. } | CoreEvent::GpuRecovered { .. } => self.take_readings(),
            _ => {}
        }
        let tick = self.now_tick();
        let cmds = self.wal.apply_and_record(&mut self.core, tick, ev);
        self.finish_applied_event(cmds);
    }

    fn execute_commands(&mut self, cmds: Vec<CoreCommand>) {
        let mut pending_dispatches: BTreeMap<JobId, Vec<CoreCommand>> = BTreeMap::new();
        let mut wedged_to_kill: Vec<(PhysicalGpuId, u64, String)> = Vec::new();
        for cmd in cmds {
            match cmd {
                CoreCommand::SpawnWorker {
                    gpu,
                    next_incarnation,
                } => self.spawn_worker_async(gpu, next_incarnation),
                CoreCommand::MintNcclUniqueId {
                    gpu,
                    worker_incarnation,
                    comm_id,
                    comm_generation,
                    gang_gpus,
                } => {
                    let wire = WireCommand::MintNcclUniqueId(MintNcclUniqueId {
                        comm_id,
                        gang_gpus: gang_gpus.clone(),
                        comm_generation,
                        worker_incarnation,
                    });
                    let send_err = match self
                        .workers
                        .get_mut(&gpu)
                        .filter(|w| w.incarnation == worker_incarnation)
                    {
                        Some(w) => {
                            let res = match &w.client {
                                Some(c) => c.send_wire(&wire).err().map(|e| e.to_string()),
                                None => Some("worker has no IPC channel".into()),
                            };
                            if res.is_none() { w.pending_nccl = Some(PendingNcclOp { comm_id, comm_generation, gang_gpus: gang_gpus.clone(), initializing: false }); }
                            res
                        }
                        None => Some("rank-0 worker missing or incarnation stale".into()),
                    };
                    if let Some(detail) = send_err {
                        let _ = self.inbox_tx.send(InboxMsg::CoreEvent(
                            CoreEvent::NcclInitFailed {
                                comm_id,
                                comm_generation,
                                gang_gpus,
                                gpu,
                                worker_incarnation,
                                detail,
                            },
                        ));
                    }
                }
                CoreCommand::InitNcclComm {
                    gpu,
                    worker_incarnation,
                    comm_id,
                    comm_generation,
                    gang_gpus,
                    rank,
                    world_size,
                    ordered_physical_ranks,
                    unique_id_b64,
                } => {
                    let wire = WireCommand::InitNcclComm(InitNcclComm {
                        comm_id,
                        gang_gpus: gang_gpus.clone(),
                        comm_generation,
                        rank,
                        world_size,
                        ordered_physical_ranks,
                        unique_id_b64,
                        worker_incarnation,
                    });
                    let send_err = match self
                        .workers
                        .get_mut(&gpu)
                        .filter(|w| w.incarnation == worker_incarnation)
                    {
                        Some(w) => {
                            let res = match &w.client {
                                Some(c) => c.send_wire(&wire).err().map(|e| e.to_string()),
                                None => Some("worker has no IPC channel".into()),
                            };
                            if res.is_none() { w.pending_nccl = Some(PendingNcclOp { comm_id, comm_generation, gang_gpus: gang_gpus.clone(), initializing: true }); }
                            res
                        }
                        None => Some("gang worker missing or incarnation stale".into()),
                    };
                    if let Some(detail) = send_err {
                        let _ = self.inbox_tx.send(InboxMsg::CoreEvent(
                            CoreEvent::NcclInitFailed {
                                comm_id,
                                comm_generation,
                                gang_gpus,
                                gpu,
                                worker_incarnation,
                                detail,
                            },
                        ));
                    }
                }
                CoreCommand::AbortNcclComm {
                    gpu,
                    worker_incarnation,
                    comm_id,
                    comm_generation,
                    gang_gpus,
                    reason,
                } => {
                    let wedged = self.workers.get(&gpu).filter(|w| w.incarnation == worker_incarnation).is_some_and(|w| {
                        w.pending_nccl.as_ref().is_some_and(|p| p.initializing && p.comm_id == comm_id && p.comm_generation == comm_generation)
                    });
                    if wedged {
                        let kill_reason = format!("killing worker {gpu} (incarnation {worker_incarnation}) wedged in in-flight ncclCommInitRank (comm_id={comm_id}, gen={comm_generation}): {reason}");
                        tracing::warn!(%gpu, worker_incarnation, comm_id, comm_generation, "{kill_reason}");
                        wedged_to_kill.push((gpu, worker_incarnation, kill_reason));
                    } else if let Some(w) = self
                        .workers
                        .get(&gpu)
                        .filter(|w| w.incarnation == worker_incarnation)
                    {
                        if let Some(c) = &w.client {
                            if let Err(err) = c.send_wire(&WireCommand::AbortNcclComm(AbortNcclComm {
                                comm_id,
                                gang_gpus,
                                comm_generation,
                                worker_incarnation,
                                reason,
                            })) {
                                wedged_to_kill.push((
                                    gpu,
                                    worker_incarnation,
                                    format!("AbortNcclComm send failed (comm_id={comm_id}, gen={comm_generation}): {err}"),
                                ));
                            }
                        } else {
                            wedged_to_kill.push((
                                gpu,
                                worker_incarnation,
                                format!("AbortNcclComm missing worker client (comm_id={comm_id}, gen={comm_generation})"),
                            ));
                        }
                    }
                }
                CoreCommand::AttachSharedSlab {
                    gpu,
                    worker_incarnation,
                    slab_id,
                    byte_len,
                } => {
                    if let (Some(w), Some(lease)) = (
                        self.workers
                            .get(&gpu)
                            .filter(|w| w.incarnation == worker_incarnation),
                        self.slab_leases.get(&slab_id),
                    ) {
                        if let Some(c) = &w.client {
                            let cmd = WireCommand::AttachSharedWeightSlab(AttachSharedWeightSlab {
                                slab_id,
                                digest: lease.digest().to_owned(),
                                byte_len,
                                worker_incarnation,
                            });
                            if let Err(err) = c.send_with_slab_fd(&cmd, lease.slab()) {
                                tracing::warn!(%gpu, "attach shared weight slab failed: {err}");
                            }
                        }
                    }
                }
                CoreCommand::DetachSharedSlab {
                    gpu,
                    worker_incarnation,
                    slab_id,
                } => {
                    if let Some(w) = self
                        .workers
                        .get(&gpu)
                        .filter(|w| w.incarnation == worker_incarnation)
                    {
                        if let Some(c) = &w.client {
                            let _ = c.send_wire(&WireCommand::DetachSharedWeightSlab(
                                DetachSharedWeightSlab {
                                    slab_id,
                                    worker_incarnation,
                                },
                            ));
                        }
                    }
                }
                cmd @ CoreCommand::DispatchGangRank { job_id, .. } => {
                    pending_dispatches.entry(job_id).or_default().push(cmd);
                }
                CoreCommand::CancelWorkerJob {
                    job_id,
                    gpu,
                    worker_incarnation,
                    reason,
                } => {
                    if let Some(flag) = self.yield_flags.get(&job_id) {
                        flag.store(true, Ordering::Release);
                    }
                    if let Some(a) = self.active_jobs.get(&job_id) {
                        a.parent_paused.store(false, Ordering::Release);
                    }
                    let mut marked = false;
                    if let Some(w) = self
                        .workers
                        .get(&gpu)
                        .filter(|w| w.incarnation == worker_incarnation)
                    {
                        if let Some(c) = &w.client {
                            if let Some(active) = self.active_jobs.get(&job_id) {
                                if let Some((comm_id, comm_generation)) = active.comm {
                                    let _ = c.send_wire(&WireCommand::AbortNcclComm(
                                        AbortNcclComm {
                                            comm_id,
                                            gang_gpus: active.gang_gpus.clone(),
                                            comm_generation,
                                            worker_incarnation,
                                            reason: reason.clone(),
                                        },
                                    ));
                                }
                                let _ = c.send_cancel(&active.canceled, job_id);
                                marked = true;
                            }
                        }
                    }
                    if !marked {
                        if let Some(a) = self.active_jobs.get(&job_id) {
                            a.canceled.store(true, Ordering::Release);
                        }
                    }
                }
                CoreCommand::YieldWorkerJob {
                    job_id,
                    attempt_id,
                    gpu,
                    worker_incarnation,
                    reason,
                } => {
                    if let Some(flag) = self.yield_flags.get(&job_id) {
                        flag.store(true, Ordering::Release);
                    }
                    if let Some(a) = self.active_jobs.get(&job_id) {
                        a.yielded.store(true, Ordering::Release);
                    }
                    let wire_attempt_id = (attempt_id.0 > 0).then_some(attempt_id);
                    tracing::debug!(
                        job_id = job_id.0,
                        attempt_id = attempt_id.0,
                        %gpu,
                        worker_incarnation,
                        %reason,
                        "requesting cooperative step-boundary yield on rank 0"
                    );
                    if let Err(err) = self.send_worker_wire(
                        &gpu,
                        worker_incarnation,
                        &WireCommand::Yield(WireYield {
                            request_id: job_id.to_string(),
                            attempt_id: wire_attempt_id,
                        }),
                    ) {
                        tracing::warn!(
                            job_id = job_id.0,
                            attempt_id = attempt_id.0,
                            %gpu,
                            worker_incarnation,
                            "failed to send Yield command: {err}"
                        );
                    }
                }
                CoreCommand::ParentGpuReleaseAck { job_id, ok, detail } => {
                    if ok {
                        if let Some(a) = self.active_jobs.get(&job_id) {
                            a.parent_paused.store(true, Ordering::Release);
                        }
                    } else {
                        self.suspended_parent_jobs.retain(|_, j| *j != job_id);
                    }
                    if let Some(waiter) = self.parent_release_waiters.remove(&job_id) {
                        let _ = waiter.send(if ok { Ok(()) } else { Err(detail) });
                    }
                }
                CoreCommand::ParentGpuReacquired { job_id, .. } => {
                    if let Some(a) = self.active_jobs.get(&job_id) {
                        a.parent_paused.store(false, Ordering::Release);
                    }
                    self.suspended_parent_jobs.retain(|_, j| *j != job_id);
                    if let Some(waiter) = self.parent_reacquire_waiters.remove(&job_id) {
                        let _ = waiter.send(Ok(()));
                    }
                }
                CoreCommand::ParentGpuReacquireFailed { job_id, reason, .. } => {
                    if let Some(a) = self.active_jobs.get(&job_id) {
                        a.parent_paused.store(false, Ordering::Release);
                    }
                    self.suspended_parent_jobs.retain(|_, j| *j != job_id);
                    if let Some(waiter) = self.parent_reacquire_waiters.remove(&job_id) {
                        let _ = waiter.send(Err(reason));
                    }
                }
                CoreCommand::FailJob { job_id, reason } => {
                    self.active_jobs.remove(&job_id);
                    self.yield_flags.remove(&job_id);
                    if let Some(waiter) = self.parent_release_waiters.remove(&job_id) {
                        let _ = waiter.send(Err(reason.clone()));
                    }
                    if let Some(waiter) = self.parent_reacquire_waiters.remove(&job_id) {
                        let _ = waiter.send(Err(reason.clone()));
                    }
                    if let Some(pending) = self
                        .pending_jobs
                        .remove(&job_id)
                        .or_else(|| self.paused_jobs.remove(&job_id))
                    {
                        match pending.action {
                            JobAction::GangInvoke { reply, .. } => {
                                let _ = reply.send(Err(io::Error::other(reason)));
                            }
                            JobAction::ExclusiveLease { reply } => {
                                let _ = reply.send(Err(io::Error::other(reason)));
                            }
                            JobAction::OnDispatch(cb) => cb(Err(reason)),
                        }
                    }
                }
                CoreCommand::CompleteJob { job_id } => {
                    self.active_jobs.remove(&job_id);
                    self.paused_jobs.remove(&job_id);
                    self.yield_flags.remove(&job_id);
                    self.suspended_parent_jobs.retain(|_, j| *j != job_id);
                }
            }
        }
        for (job_id, rank_cmds) in pending_dispatches {
            self.launch_dispatched_job(job_id, rank_cmds);
        }
        for (gpu, inc, reason) in wedged_to_kill {
            self.kill_worker_now(gpu, inc, reason);
        }
    }

    fn spawn_worker_async(&mut self, gpu: PhysicalGpuId, min_incarnation: u64) {
        let ordinal = self.gpu_info.get(&gpu).map_or(0, |i| i.ordinal);
        if self.stopped.load(Ordering::Acquire)
            || !self.core.gpu_actively_leased(ordinal)
            || self.spawning_gpus.contains(&gpu)
        {
            return;
        }
        if !self.spawner.has_runtime() {
            self.fail_pending_vram_shrinks_for_gpu(&gpu);
            self.on_worker_spawned(gpu, ordinal, min_incarnation, Ok(None));
            return;
        }
        self.spawning_gpus.insert(gpu.clone());
        self.fail_pending_vram_shrinks_for_gpu(&gpu);
        let inc = match self.spawner.next_incarnation(&gpu, min_incarnation) {
            Ok(n) => n.max(min_incarnation),
            Err(err) => {
                let _ = self.inbox_tx.send(InboxMsg::WorkerSpawned {
                    gpu,
                    ordinal,
                    incarnation: min_incarnation,
                    result: Err(err),
                });
                return;
            }
        };
        let (spawner, tx, multi_gpu, g_thr) = (Arc::clone(&self.spawner), self.inbox_tx.clone(), self.multi_gpu, gpu.clone());
        match std::thread::Builder::new().name(format!("spawn-worker-{ordinal}")).spawn(move || {
            let result = spawner.spawn_worker(&g_thr, ordinal, inc, multi_gpu);
            let _ = tx.send(InboxMsg::WorkerSpawned { gpu: g_thr, ordinal, incarnation: inc, result });
        }) {
            Ok(h) => self.worker_spawn_threads.push((gpu, inc, h)),
            Err(err) => self.on_worker_spawned(gpu, ordinal, inc, Err(err)),
        }
    }

    fn record_spawn_failure(
        &mut self,
        gpu: PhysicalGpuId,
        incarnation: u64,
        reason: String,
        retryable: bool,
        init_error: bool,
        stderr_tail: Option<String>,
    ) {
        let prev = self.spawn_failures.get(&gpu).map_or(0, |s| s.consecutive_failures);
        let consecutive_failures = prev.saturating_add(1);
        let state = SpawnFailureState {
            reason: reason.clone(),
            next_incarnation: incarnation.saturating_add(1).max(1),
            consecutive_failures,
            last_failed_at: self.now_tick(),
            retryable,
            init_error,
            stderr_tail,
        };
        let backoff_ms = state.backoff_ms();
        self.spawn_failures.insert(gpu.clone(), state);
        self.apply_event(CoreEvent::GpuFault { gpu: gpu.clone(), reason });
        let ordinal = self.gpu_info.get(&gpu).map_or(0, |i| i.ordinal);
        if retryable
            && (!self.pending_jobs.is_empty() || !self.paused_jobs.is_empty())
            && consecutive_failures < MAX_QUEUED_SPAWN_RETRIES
            && !self.hardware_faulted.contains(&gpu)
            && self.core.gpu_actively_leased(ordinal)
        {
            let _ = self.schedule_spawn_backoff_retry(&gpu, backoff_ms);
        }
        self.maybe_request_external_lease();
        self.fail_unservable_queued_jobs();
    }

    fn on_worker_spawned(
        &mut self,
        gpu: PhysicalGpuId,
        ordinal: u32,
        incarnation: u64,
        result: io::Result<Option<SpawnedWorker>>,
    ) {
        if let Some(pos) = self
            .worker_spawn_threads
            .iter()
            .position(|(g, inc, _)| *g == gpu && *inc == incarnation)
        {
            let (_, _, handle) = self.worker_spawn_threads.swap_remove(pos);
            if handle.thread().id() != std::thread::current().id() {
                let _ = handle.join();
            }
        }
        let core_rec = self.core.gpus.get(&gpu).map(|r| (r.is_unleased(), r.incarnation));
        let actively_leased = self.core.gpu_actively_leased(ordinal);
        let stale_incarnation = core_rec.is_some_and(|(_, cur_inc)| incarnation < cur_inc);
        let lease_rejected = self.core.external_lease_required
            && (!actively_leased || core_rec.is_none_or(|(unleased, _)| unleased) || stale_incarnation);
        if self.stopped.load(Ordering::Acquire) || lease_rejected || stale_incarnation {
            if let Ok(Some(mut spawned)) = result {
                if let Some(ex) = spawned.executor.take() {
                    self.reap_rejected_executor_async(ordinal, incarnation, ex);
                } else {
                    let _ = spawned.read_stream.shutdown(std::net::Shutdown::Both);
                    #[cfg(test)]
                    if let Some(hook) = spawned.reap_hook.take() {
                        if let Ok(h) = std::thread::Builder::new()
                            .name(format!("reap-rejected-mock-{ordinal}-{incarnation}"))
                            .spawn(hook)
                        {
                            self.reap_threads.push(h);
                        }
                    }
                }
            }
            self.leases.release_owner(&WorkerLeaseOwner::Permanent {
                gpu: gpu.clone(),
                incarnation,
            });
            // A strictly stale `incarnation < r.incarnation` arriving on an actively leased GPU
            // must ONLY reap the stale process and NEVER disturb a newer live/booting spawn.
            // If no newer spawn thread is running yet (e.g. `GpuFault -> GpuRecovered` bumped
            // `r.incarnation` while this older spawn thread held `spawning_gpus`), launch the
            // deferred spawn for `core_inc` now.
            if !self.stopped.load(Ordering::Acquire) {
                if !actively_leased || !stale_incarnation {
                    self.spawning_gpus.remove(&gpu);
                    self.pending_spawn_retries.remove(&gpu);
                    if let Some((false, core_inc)) = core_rec {
                        if !self.workers.contains_key(&gpu) {
                            self.apply_event(CoreEvent::WorkerExited {
                                gpu,
                                worker_incarnation: core_inc,
                                reason: "rejected unleased worker spawn".into(),
                            });
                            return;
                        }
                    }
                } else {
                    let min_live_inc = core_rec.map_or(u64::MAX, |(_, c)| c);
                    let has_current_spawn = self
                        .worker_spawn_threads
                        .iter()
                        .any(|(g, i, _)| *g == gpu && *i >= min_live_inc);
                    if !has_current_spawn {
                        self.spawning_gpus.remove(&gpu);
                        let mut launched = false;
                        if let Some((false, core_inc)) = core_rec {
                            if !self.workers.contains_key(&gpu)
                                && self
                                    .core
                                    .gpus
                                    .get(&gpu)
                                    .is_some_and(|r| r.spawning && !r.gpu_faulted && !r.registered)
                            {
                                self.spawn_worker_async(gpu, core_inc);
                                launched = true;
                            }
                        }
                        if !launched && self.core.has_waiting_work() {
                            self.maybe_request_external_lease();
                        }
                    }
                }
            }
            self.publish_snapshots();
            return;
        }
        if matches!(result, Ok(Some(_))) && self.spawner.unread(&gpu) {
            self.unread.push((gpu, ordinal, incarnation, result));
            return;
        }
        self.spawning_gpus.remove(&gpu);
        self.pending_spawn_retries.remove(&gpu);
        match result {
            Ok(None) => {
                self.fail_pending_vram_shrinks_for_gpu(&gpu);
                let was_spawn_fault = self.spawn_failures.remove(&gpu).is_some();
                // No embedded Strassen binary configured (e.g., pure-CPU/unit-test Pool): register
                // GPU capacity for exclusive-lease scheduling without a permanent Strassen worker.
                self.workers.insert(
                    gpu.clone(),
                    WorkerHandle {
                        ordinal,
                        incarnation,
                        pid: None,
                        root_path: PathBuf::new(),
                        hello: Hello::default(),
                        client: None,
                        executor: None,
                        reader_thread: None,
                        exit_thread: None,
                        pending_nccl: None,
                        holds_ram: vec![],
                        saved_chats: 0,
                        #[cfg(test)]
                        reap_hook: None,
                    },
                );
                self.apply_event(CoreEvent::WorkerRegistered {
                    gpu: gpu.clone(),
                    worker_incarnation: incarnation,
                    step_yield: false,
                    nccl_version: 0,
                });
                if was_spawn_fault && !self.hardware_faulted.contains(&gpu) {
                    self.apply_event(CoreEvent::GpuRecovered { gpu });
                }
                if self.core.has_waiting_work() {
                    self.maybe_request_external_lease();
                }
            }
            Ok(Some(spawned)) => {
                if let Err(reason) = verify_worker_hello(&gpu, incarnation, &spawned.hello) {
                    tracing::error!(%gpu, incarnation, "{reason}; refusing mismatched worker");
                    if let Some(ex) = spawned.executor {
                        self.reap_rejected_executor_async(ordinal, incarnation, ex);
                    }
                    self.leases.release_owner(&WorkerLeaseOwner::Permanent {
                        gpu: gpu.clone(),
                        incarnation,
                    });
                    self.record_spawn_failure(gpu, incarnation, reason, false, true, None);
                    return;
                }
                let was_spawn_fault = self.spawn_failures.remove(&gpu).is_some();
                self.fail_pending_vram_shrinks_for_gpu(&gpu);
                self.spawner.on_worker_hello(&gpu, &spawned.hello);
                let stderr_from = Arc::new(AtomicU64::new(0));
                let exit_evidence = Arc::new(WorkerExitSlot::new(
                    spawned.executor.is_some(), spawned.root_path.clone(), Arc::clone(&stderr_from),
                    #[cfg(test)] spawned.mock_exit_evidence,
                ));
                let shutdown_stream = {
                    let guard = spawned.writer.lock().unwrap_or_else(|e| e.into_inner());
                    let _ = guard.set_write_timeout(Some(device_executor::WORKER_WRITE_TIMEOUT));
                    guard.try_clone().ok().map(Arc::new)
                };
                let client = WorkerClient {
                    gpu: gpu.clone(), incarnation, birth: spawned.birth, writer: spawned.writer,
                    shutdown_stream,
                    pending_replies: Arc::new(Mutex::new(Vec::new())), callbacks: Arc::new(Mutex::new(BTreeMap::new())),
                    setup_lock: Arc::new(Mutex::new(())),
                    started_context: Arc::new(Mutex::new(None)), reused: Arc::new(AtomicBool::new(false)),
                    loaded: Arc::new(Mutex::new(BTreeSet::new())), wasm_loaded: Arc::new(Mutex::new(BTreeSet::new())),
                    unconfirmed_unloads: Arc::new(Mutex::new(BTreeSet::new())),
                    resident: Default::default(),
                    alive: Arc::new(AtomicBool::new(true)), stderr_from,
                    progress_counter: Arc::new(AtomicU64::new(0)), in_flight_requests: Arc::new(AtomicUsize::new(0)),
                    live_external_vram_cap: Arc::new(AtomicU64::new(
                        self.core
                            .external_lease
                            .as_ref()
                            .filter(|l| {
                                l.gpu_indices.contains(&ordinal)
                                    && self.core.external_lease_yielding.is_none()
                                    && !self.core.external_lease_yielding_gpus.contains(&ordinal)
                            })
                            .map_or(0, |l| l.vram_cap_for_gpu(ordinal)),
                    )),
                    pushed_vram_cap: Arc::new(AtomicU64::new(0)),
                    exit_evidence,
                };
                let reader_thread = spawn_worker_reader(
                    gpu.clone(),
                    incarnation,
                    spawned.read_stream,
                    client.clone(),
                    self.inbox_tx.clone(),
                    Arc::clone(&self.leases),
                );
                let exit_thread = spawned.exact.and_then(|exact| {
                    let (g, tx, c) = (gpu.clone(), self.inbox_tx.clone(), client.clone());
                    std::thread::Builder::new().name(format!("worker-exit-{ordinal}")).spawn(move || {
                        if exact.wait().is_ok() {
                            let reason = "worker process exited".to_owned();
                            let _ = tx.send(InboxMsg::WorkerClosed { gpu: g, incarnation, reason: reason.clone() });
                            c.shutdown_with_reason(&reason);
                        }
                    }).ok()
                });
                #[cfg(test)]
                let exit_thread = exit_thread.or(spawned.mock_exit_thread);
                let step_yield = spawned.hello.step_yield > 0;
                let concurrent_llm = spawned.hello.concurrent_llm > 0;
                let nccl_version = spawned.hello.nccl_version;
                let old = self.workers.insert(
                    gpu.clone(),
                    WorkerHandle {
                        ordinal,
                        incarnation,
                        pid: spawned.pid,
                        root_path: spawned.root_path,
                        hello: spawned.hello,
                        client: Some(client),
                        executor: spawned.executor,
                        reader_thread,
                        exit_thread,
                        pending_nccl: None,
                        holds_ram: vec![],
                        saved_chats: 0,
                        #[cfg(test)]
                        reap_hook: spawned.reap_hook,
                    },
                );
                if let Some(old) = old {
                    let old_inc = old.incarnation;
                    self.reap_worker_async(old, "replaced by new worker incarnation".into());
                    self.leases.release_owner(&WorkerLeaseOwner::Permanent {
                        gpu: gpu.clone(),
                        incarnation: old_inc,
                    });
                }
                self.leases.register_permanent_owner(&gpu, incarnation);
                self.apply_event(CoreEvent::WorkerRegistered {
                    gpu: gpu.clone(),
                    worker_incarnation: incarnation,
                    step_yield,
                    nccl_version,
                });
                if concurrent_llm {
                    self.apply_event(CoreEvent::WorkerLlmConcurrency {
                        gpu: gpu.clone(),
                        worker_incarnation: incarnation,
                        enabled: true,
                    });
                }
                if was_spawn_fault && !self.hardware_faulted.contains(&gpu) {
                    self.apply_event(CoreEvent::GpuRecovered { gpu });
                }
                if self.core.has_waiting_work() {
                    self.maybe_request_external_lease();
                }
            }
            Err(err) => {
                if let Some(ended) = err
                    .get_ref()
                    .and_then(|inner| inner.downcast_ref::<device_executor::EndedBeforeStart>())
                {
                    let deterministic = ended.is_deterministic_init_failure();
                    let reason = if deterministic {
                        format!("worker initialization failed: {ended}")
                    } else {
                        format!("permanent worker spawn failed: {ended}")
                    };
                    let stderr_tail = (!ended.stderr_tail.is_empty()).then(|| ended.stderr_tail.clone());
                    tracing::error!(%gpu, incarnation, deterministic, stderr = ?stderr_tail, "{reason}");
                    self.record_spawn_failure(gpu, incarnation, reason, !deterministic, deterministic, stderr_tail);
                } else {
                    let reason = format!("permanent worker spawn failed: {err}");
                    tracing::error!(%gpu, incarnation, "{reason}");
                    self.record_spawn_failure(gpu, incarnation, reason, true, false, None);
                }
            }
        }
    }

    fn build_dispatched_ranks(
        &self,
        job_id: JobId,
        gang_gpus: &[PhysicalGpuId],
        comm: Option<(u64, u64)>,
        rank_cmds: Vec<CoreCommand>,
        mut resume_state: Option<SharedSlabRo>,
        canceled: &Arc<AtomicBool>,
    ) -> (Vec<u32>, u64, u64, Vec<DispatchedRank>) {
        let comm_info = comm.and_then(|k| self.comm_meta.get(&k));
        let ordered_physical_ranks: Vec<u32> = comm_info
            .map(|m| m.ordered_physical_ranks.clone())
            .unwrap_or_else(|| {
                gang_gpus
                    .iter()
                    .filter_map(|g| self.gpu_info.get(g).map(|i| i.ordinal))
                    .collect()
            });
        let unique_id_b64 = comm_info
            .map(|m| m.unique_id_b64.clone())
            .unwrap_or_default();
        let (mut host_credit, mut vram_budget) = (0u64, 0u64);
        let mut ranks = Vec::with_capacity(rank_cmds.len());
        for cmd in rank_cmds {
            let CoreCommand::DispatchGangRank {
                attempt_id,
                scope_id,
                gpu,
                worker_incarnation,
                rank,
                world_size,
                gang_gpus: rank_gang,
                comm_id,
                comm_generation,
                host_ram_credit_bytes,
                vram_budget_bytes,
                resume_checkpoint,
                ..
            } = cmd
            else {
                continue;
            };
            host_credit = host_ram_credit_bytes;
            vram_budget = vram_budget_bytes;
            let gpu_ordinal = self.gpu_info.get(&gpu).map_or(0, |i| i.ordinal);
            let external_vram_cap_bytes = self
                .core
                .external_lease
                .as_ref()
                .map(|l| l.vram_cap_for_gpu(gpu_ordinal))
                .filter(|&c| c > 0);
            if !self.core.has_suspended_parent_on_gpu(&gpu) {
                if let Some(w) = self
                    .workers
                    .get(&gpu)
                    .filter(|w| w.incarnation == worker_incarnation)
                {
                    if let Some(client) = w.client.clone() {
                        let nccl_bootstrap = (world_size > 1).then(|| NcclBootstrap {
                            comm_id: comm_id.unwrap_or(0),
                            comm_generation: comm_generation.unwrap_or(0),
                            gang_gpus: rank_gang.clone(),
                            ordered_physical_ranks: ordered_physical_ranks.clone(),
                            rank,
                            world_size,
                            unique_id_b64: unique_id_b64.clone(),
                        });
                        ranks.push(DispatchedRank {
                            client,
                            pid: w.pid,
                            root_path: w.root_path.clone(),
                            hello: w.hello.clone(),
                            job_id,
                            attempt_id,
                            scope_id,
                            rank,
                            world_size,
                            gang_gpus: rank_gang,
                            ordered_physical_ranks: ordered_physical_ranks.clone(),
                            comm_id,
                            comm_generation,
                            nccl_bootstrap,
                            host_ram_credit_bytes,
                            host_ram_most_bytes: self.core.host_budget_limit_bytes / u64::from(world_size.max(1)),
                            vram_budget_bytes,
                            canceled: Arc::clone(canceled),
                            external_vram_cap_bytes,
                            resume_state: Mutex::new(if resume_checkpoint { resume_state.take() } else { None }),
                        });
                    }
                }
            }
        }
        (ordered_physical_ranks, host_credit, vram_budget, ranks)
    }

    fn require_all_ranks(&self, job_id: JobId, expected: usize, actual: usize) -> Result<(), String> {
        if actual == expected { return Ok(()); }
        let detail = format!("gang workers unavailable at dispatch (got {actual}/{expected})");
        let _ = self.inbox_tx.send(InboxMsg::CoreEvent(CoreEvent::JobFinished {
            job_id,
            ok: false,
            detail: detail.clone(),
        }));
        Err(detail)
    }

    fn launch_dispatched_job(&mut self, job_id: JobId, rank_cmds: Vec<CoreCommand>) {
        // Its lease was large enough. If it comes back asking for more, a larger one is asked for.
        self.lease_asked_for.take_if(|asked| *asked == job_id);
        let Some(pending) = self.pending_jobs.remove(&job_id).or_else(|| self.paused_jobs.remove(&job_id)) else { return };
        let Some(CoreCommand::DispatchGangRank {
            gang_gpus,
            comm_id,
            comm_generation,
            ..
        }) = rank_cmds.first().cloned()
        else {
            return;
        };
        let comm = comm_id.zip(comm_generation);
        let yielded = self
            .yield_flags
            .get(&job_id)
            .cloned()
            .unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
        yielded.store(false, Ordering::Release);
        let canceled = Arc::new(AtomicBool::new(false));
        let parent_paused = Arc::new(AtomicBool::new(false));
        if let Some(&PausedAt { next_step, total_steps, .. }) = pending.paused.as_ref() {
            if let Some(gpu0) = gang_gpus.first() {
                self.emit_preemption_record(
                    job_id,
                    &pending.meta,
                    "job_resumed",
                    gpu0.clone(),
                    next_step,
                    total_steps,
                );
            }
        }
        let initial_standalone = pending.meta.uses_standalone_worker
            || matches!(pending.action, JobAction::ExclusiveLease { .. });
        self.active_jobs.insert(
            job_id,
            ActiveJob {
                min_width: pending.min_width,
                meta: pending.meta.clone(),
                gang_gpus: gang_gpus.clone(),
                comm,
                yielded: Arc::clone(&yielded),
                canceled: Arc::clone(&canceled),
                parent_paused: Arc::clone(&parent_paused),
                uses_standalone_worker: initial_standalone,
            },
        );
        if initial_standalone {
            for gpu in &gang_gpus {
                self.fail_pending_vram_shrinks_for_gpu(gpu);
            }
        }
        let resume_state = pending.paused.map(|paused| paused.state);
        match pending.action {
            JobAction::ExclusiveLease { reply } => {
                let Some(CoreCommand::DispatchGangRank {
                    gpu,
                    host_ram_credit_bytes,
                    ..
                }) = rank_cmds.into_iter().next()
                else {
                    return;
                };
                let ordinal = self.gpu_info.get(&gpu).map_or(0, |i| i.ordinal);
                let standalone_guard =
                    Some(self.active_standalone_gpus.acquire(std::slice::from_ref(&gpu)));
                let lease = GpuLease {
                    job_id,
                    gpu,
                    ordinal,
                    host_ram_credit_bytes,
                    yield_flag: yielded,
                    inbox: self.inbox_tx.clone(),
                    standalone_guard,
                    finished: false,
                };
                if reply.send(Ok(lease)).is_err() {
                    let _ = self.inbox_tx.send(InboxMsg::CoreEvent(CoreEvent::JobFinished {
                        job_id,
                        ok: false,
                        detail: "lease caller dropped".into(),
                    }));
                }
            }
            JobAction::OnDispatch(cb) => {
                let (ordered_physical_ranks, host_credit, vram_budget, ranks) =
                    self.build_dispatched_ranks(job_id, &gang_gpus, comm, rank_cmds, resume_state, &canceled);
                // Only a single-rank grant may use a standalone executor.
                // Never hand a partial gang to the one-device fallback.
                let mut standalone_on_dispatch = initial_standalone;
                if gang_gpus.len() > 1 {
                    if let Err(detail) = self.require_all_ranks(job_id, gang_gpus.len(), ranks.len()) {
                        cb(Err(detail));
                        return;
                    }
                } else if ranks.is_empty() {
                    standalone_on_dispatch = true;
                    if let Some(active) = self.active_jobs.get_mut(&job_id) {
                        active.uses_standalone_worker = true;
                    }
                    for gpu in &gang_gpus {
                        self.fail_pending_vram_shrinks_for_gpu(gpu);
                    }
                }
                let standalone_guard = standalone_on_dispatch
                    .then(|| self.active_standalone_gpus.acquire(&gang_gpus));
                let external_vram_cap_bytes = self
                    .core
                    .external_lease
                    .as_ref()
                    .and_then(|l| {
                        gang_gpus
                            .iter()
                            .filter_map(|g| self.gpu_info.get(g).map(|i| l.vram_cap_for_gpu(i.ordinal)))
                            .min()
                            .or(Some(l.vram_cap_bytes))
                    })
                    .filter(|&c| c > 0);
                cb(Ok(GangGrant {
                    job_id,
                    gang_gpus,
                    ordered_physical_ranks,
                    host_ram_credit_bytes: host_credit,
                    vram_budget_bytes: vram_budget,
                    external_vram_cap_bytes,
                    yield_flag: yielded,
                    parent_paused,
                    ranks,
                    inbox: self.inbox_tx.clone(),
                    leases: Arc::clone(&self.leases),
                    standalone_gpus: self.active_standalone_gpus.clone(),
                    standalone_guard: Mutex::new(standalone_guard),
                    finished: false,
                }));
            }
            JobAction::GangInvoke { payload, reply } => {
                let expected = gang_gpus.len();
                let (_, _, _, ranks) =
                    self.build_dispatched_ranks(job_id, &gang_gpus, comm, rank_cmds, resume_state, &canceled);
                if let Err(msg) = self.require_all_ranks(job_id, expected, ranks.len()) {
                    let _ = reply.send(Err(io::Error::other(msg)));
                    return;
                }
                let inbox = self.inbox_tx.clone();
                let leases = Arc::clone(&self.leases);
                if let Ok(handle) = std::thread::Builder::new()
                    .name(format!("gang-job-{}", job_id.0))
                    .spawn(move || {
                        execute_gang_job_for_invoke(
                            job_id,
                            ranks,
                            *payload,
                            parent_paused,
                            reply,
                            inbox,
                            leases,
                        )
                    })
                {
                    self.job_threads.push(handle);
                }
            }
        }
    }
}

struct DispatchedRank {
    client: WorkerClient,
    pid: Option<u32>,
    root_path: PathBuf,
    hello: Hello,
    job_id: JobId,
    attempt_id: executor_api::AttemptId,
    scope_id: executor_api::ScopeId,
    rank: u32,
    world_size: u32,
    gang_gpus: Vec<PhysicalGpuId>,
    ordered_physical_ranks: Vec<u32>,
    comm_id: Option<u64>,
    comm_generation: Option<u64>,
    nccl_bootstrap: Option<NcclBootstrap>,
    host_ram_credit_bytes: u64,
    /// What Cozy has of the RAM for each rank.
    host_ram_most_bytes: u64,
    vram_budget_bytes: u64,
    canceled: Arc<AtomicBool>,
    external_vram_cap_bytes: Option<u64>,
    /// What rank 0 goes on from, until its worker has it.
    resume_state: Mutex<Option<SharedSlabRo>>,
}

fn cancel_gang_peers(ranks: &[DispatchedRank], failed_rank: u32) {
    for peer in ranks.iter().filter(|r| r.rank != failed_rank) {
        let _ = peer.client.send_cancel(&peer.canceled, peer.job_id);
    }
}

/// Removes the paused jobs' states that earlier builds left as files: beside the scheduler's log, and in the temporary folder where
/// the engine that made them is gone.
fn remove_checkpoint_files(log_dir: Option<&Path>) {
    let in_temp = std::fs::read_dir(std::env::temp_dir()).into_iter().flatten().flatten().map(|entry| entry.path());
    let in_temp = in_temp.filter(|dir| {
        let name = dir.file_name().unwrap_or_default().to_string_lossy();
        let pid = name.strip_prefix("cozy-sched-ckpt-").and_then(|rest| rest.split('-').next()?.parse().ok());
        // This engine makes none: one with its pid is from before a restart.
        pid.is_some_and(|pid| pid == std::process::id() || platform::process::Birth::of(pid).is_err())
    });
    for dir in log_dir.map(|dir| dir.join("step-checkpoints")).into_iter().chain(in_temp) {
        match std::fs::remove_dir_all(&dir) {
            Err(err) if err.kind() != io::ErrorKind::NotFound => {
                tracing::warn!("paused jobs' old files in {} stay: {err}", dir.display());
            }
            _ => {}
        }
    }
}

enum GangRunResult {
    Paused {
        gpu: PhysicalGpuId,
        state: SharedSlabRo,
        next_step: u32,
        total_steps: u32,
    },
    Settled {
        ok: bool,
        detail: String,
        result: io::Result<Frame>,
    },
}

fn execute_gang_job_for_invoke(
    job_id: JobId,
    ranks: Vec<DispatchedRank>,
    payload: GangInvokePayload,
    parent_paused: Arc<AtomicBool>,
    reply_tx: mpsc::Sender<io::Result<Frame>>,
    inbox: mpsc::Sender<InboxMsg>,
    leases: Arc<WorkerLeaseTable>,
) {
    match run_gang_ranks(
        &ranks,
        &payload,
        &parent_paused,
        &inbox,
        &leases,
        None,
    ) {
        GangRunResult::Paused { gpu, state, next_step, total_steps } => {
            let resume_action = JobAction::GangInvoke {
                payload: Box::new(payload),
                reply: reply_tx,
            };
            if let Err(send_err) = inbox.send(InboxMsg::JobPaused {
                job_id,
                gpu,
                state,
                next_step,
                total_steps,
                resume_action,
                waits: None,
            }) {
                if let InboxMsg::JobPaused {
                    resume_action: JobAction::GangInvoke { reply, .. },
                    ..
                } = send_err.0
                {
                    let _ = reply.send(Err(io::Error::new(
                        io::ErrorKind::BrokenPipe,
                        "node scheduler stopped while pausing job",
                    )));
                }
            }
        }
        GangRunResult::Settled { ok, detail, result } => {
            let _ = inbox.send(InboxMsg::CoreEvent(CoreEvent::JobFinished {
                job_id,
                ok,
                detail,
            }));
            let _ = reply_tx.send(result);
        }
    }
}

fn run_gang_ranks(
    ranks: &[DispatchedRank],
    payload: &GangInvokePayload,
    parent_paused: &Arc<AtomicBool>,
    inbox: &mpsc::Sender<InboxMsg>,
    leases: &Arc<WorkerLeaseTable>,
    stderr_end_out: Option<&AtomicU64>,
) -> GangRunResult {
    let aborted = AtomicBool::new(false);
    let paused_state = Arc::new(Mutex::new(None));
    let gang_progress = Arc::new(AtomicU64::new(0));
    let results: Vec<(u32, u64, io::Result<Frame>)> = std::thread::scope(|scope| {
        let handles: Vec<_> = ranks
            .iter()
            .map(|r| {
                let paused_ref = parent_paused.as_ref();
                let gang_progress_ref = &gang_progress;
                let paused_state = &paused_state;
                let aborted_ref = &aborted;
                scope.spawn(move || {
                    let stderr_from = (!r.root_path.as_os_str().is_empty())
                        .then(|| std::fs::metadata(r.root_path.join("stderr.log")).map_or(0, |m| m.len()))
                        .unwrap_or(0);
                    let mut res = run_single_rank(r, payload, paused_ref, gang_progress_ref, paused_state, inbox, leases, stderr_end_out);
                    if let Ok(Frame { short: Some(short), outcome, .. }) = &mut res {
                        short.gpu = r.ordered_physical_ranks.get(r.rank as usize).copied().filter(|_| r.world_size > 1);
                        short.tell_share(r.host_ram_credit_bytes, r.host_ram_most_bytes);
                        short.tell_others(payload.tenants.others_hold(r.client.gpu.as_str()));
                        crate::private_io::out_of_memory(r.job_id, Some(&r.client.gpu), short);
                        if let Some(outcome) = outcome {
                            outcome.message = short.in_words();
                        }
                    }
                    let failed = match &res {
                        Err(e) => Some(e.to_string()),
                        Ok(f) if !f.ok || !f.quiescent || !f.poisoned.is_empty() => Some(
                            if !f.detail.is_empty() {
                                f.detail.clone()
                            } else {
                                "rank invoke failed".into()
                            },
                        ),
                        Ok(f)
                            if f.outcome
                                .as_ref()
                                .is_none_or(|o| o.terminal != "succeeded" && o.terminal != "paused") =>
                        {
                            Some(
                                f.outcome
                                    .as_ref()
                                    .map(|o| o.message.clone())
                                    .unwrap_or_else(|| "rank did not succeed".into()),
                            )
                        }
                        Ok(_) => None,
                    };
                    if let Some(reason) = failed {
                        if !aborted_ref.swap(true, Ordering::AcqRel) && r.world_size > 1 {
                            if let (Some(comm_id), Some(comm_generation)) = (r.comm_id, r.comm_generation) {
                                let _ = inbox.send(InboxMsg::CoreEvent(
                                    CoreEvent::NcclCommInvalidated {
                                        comm_id,
                                        comm_generation,
                                        gang_gpus: r.gang_gpus.clone(),
                                        reason: reason.clone(),
                                    },
                                ));
                            }
                            cancel_gang_peers(ranks, r.rank);
                        }
                    }
                    (r.rank, stderr_from, res)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| (u32::MAX, 0, Err(io::Error::other("gang rank thread panicked"))))
            })
            .collect()
    });

    let clean_terminal = |f: &Frame, term: &str| {
        f.ok && f.quiescent && f.poisoned.is_empty()
            && !crate::gpu_service::is_reply_cuda_poisoned(f)
            && f.outcome.as_ref().is_some_and(|o| o.terminal == term)
    };
    let mut rank0: Option<io::Result<Frame>> = None;
    let mut followers: Vec<(u32, u64, io::Result<Frame>)> = Vec::with_capacity(results.len().saturating_sub(1));
    for (rank, stderr_from, res) in results {
        if rank == 0 {
            rank0 = Some(res);
        } else {
            followers.push((rank, stderr_from, res));
        }
    }
    let rank0_paused = rank0
        .as_ref()
        .is_some_and(|r| r.as_ref().is_ok_and(|f| clean_terminal(f, "paused")));
    let rank0_non_succeeded_frame = rank0
        .as_ref()
        .is_some_and(|r| r.as_ref().is_ok_and(|f| !clean_terminal(f, "succeeded") && !clean_terminal(f, "paused")));
    let rank0_yields = rank0.as_ref().is_some_and(|r| {
        r.as_ref().is_ok_and(|f| ["canceled", "refused", "failed"].iter().any(|term| clean_terminal(f, term)))
    });
    // The rank furthest short of memory answers for a gang that was stopped for it, before one that only heard of it.
    let lacked = |f: &Frame| (f.short.is_some_and(|short| short.at != executor_api::ShortAt::OtherGpu), f.needs_free_bytes);
    let mut short: Option<Frame> = None;
    let mut follower_err: Option<io::Error> = None;
    for (rank, stderr_from, res) in followers {
        match res {
            Ok(f)
                if rank0_yields
                    && (f.short.is_some() || f.needs_free_bytes.is_some())
                    && (clean_terminal(&f, "refused") || clean_terminal(&f, "failed")) =>
            {
                if short.as_ref().is_none_or(|s| lacked(s) < lacked(&f)) {
                    short = Some(f);
                }
            }
            Ok(f) if rank0_paused && clean_terminal(&f, "paused") => {
                // Cooperative step-boundary pause across all gang ranks; NCCL comm stays healthy.
            }
            Ok(f)
                if !rank0_paused
                    && (clean_terminal(&f, "succeeded")
                        || (rank0_non_succeeded_frame && clean_terminal(&f, "canceled"))) =>
            {
                // Follower ranks legitimately complete quiescent with NO result_ref/outputs
                // (or cooperatively cancel cleanly when rank 0 did not succeed).
            }
            Ok(f) => {
                follower_err.get_or_insert_with(|| {
                    let r = ranks.iter().find(|r| r.rank == rank);
                    let phase = if f.reply == "prepare_request" { WorkerRpcPhase::PrepareRequest } else { WorkerRpcPhase::Invoke };
                    let code = if !f.code.is_empty() { f.code.clone() }
                        else if let Some(c) = f.outcome.as_ref().map(|o| o.code.as_str()).filter(|c| !c.is_empty() && *c != "ok") { c.to_owned() }
                        else if !f.poisoned.is_empty() { "executor_poisoned".into() }
                        else { "follower_failed".into() };
                    let detail = if !f.detail.is_empty() { f.detail }
                        else if !f.poisoned.is_empty() { f.poisoned }
                        else { f.outcome.map(|o| o.message).unwrap_or_default() };
                    let stderr_tail = r.map_or_else(String::new, |r| read_worker_stderr_tail(&r.root_path, stderr_from));
                    io::Error::other(WorkerCallError {
                        pid: r.and_then(|r| r.pid), phase, reused_worker: false, channel_lost: false,
                        refusal_code: Some(code.clone()), ended: None, stderr_tail, exit_unproven: None,
                        stalled: None, message: format!("follower rank {rank} failed: {code} {detail}"),
                    })
                });
            }
            Err(e) => {
                follower_err.get_or_insert(e);
            }
        }
    }

    if rank0_paused && follower_err.is_none() {
        if let Some(Ok(frame)) = rank0 {
            let rank0_gpu = ranks
                .iter()
                .find(|r| r.rank == 0)
                .map(|r| r.client.gpu.clone())
                .unwrap_or_else(|| PhysicalGpuId::new("0"));
            let state = paused_state.lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some((at, state)) = frame.outcome.and_then(|o| o.paused_checkpoint).zip(state) {
                return GangRunResult::Paused { gpu: rank0_gpu, state, next_step: at.next_step, total_steps: at.total_steps };
            }
            let d = "rank 0 paused without its state".to_owned();
            return GangRunResult::Settled { ok: false, detail: d.clone(), result: Err(io::Error::other(d)) };
        }
        let d = "gang paused without rank 0".to_owned();
        return GangRunResult::Settled { ok: false, detail: d.clone(), result: Err(io::Error::other(d)) };
    }

    let (ok, detail, result) = match (rank0, follower_err) {
        (Some(Ok(frame)), None) => {
            let frame = match short.filter(|s| lacked(s) > lacked(&frame)) {
                Some(s) => Frame { resident_models: frame.resident_models, ..s },
                None => frame,
            };
            let ok = clean_terminal(&frame, "succeeded");
            let detail = if ok {
                String::new()
            } else {
                frame
                    .outcome
                    .as_ref()
                    .map(|o| o.message.clone())
                    .filter(|m| !m.is_empty())
                    .unwrap_or_else(|| frame.detail.clone())
            };
            (ok, detail, Ok(frame))
        }
        (Some(Err(err)), _) | (_, Some(err)) => {
            // Keep WAL `JobFinished.detail` concise without raw private stderr (`P1-15`).
            let d = err.get_ref().and_then(|i| i.downcast_ref::<WorkerCallError>())
                .map(|w| w.message.clone()).unwrap_or_else(|| err.to_string());
            (false, d, Err(err))
        }
        (None, None) => {
            let d = "gang completed without rank 0".to_owned();
            (false, d.clone(), Err(io::Error::other(d)))
        }
    };
    GangRunResult::Settled { ok, detail, result }
}

fn read_worker_stderr_tail(root_path: &PathBuf, from: u64) -> String {
    if root_path.as_os_str().is_empty() { return String::new(); }
    crate::process::tail_from(&root_path.join("stderr.log"), from, crate::triage::MAX_STDERR)
}

fn record_rank0_stderr_end(r: &DispatchedRank, stderr_end_out: Option<&AtomicU64>, advance: bool) {
    if r.root_path.as_os_str().is_empty() { return; }
    let len = std::fs::metadata(r.root_path.join("stderr.log")).map_or(0, |m| m.len());
    if advance { r.client.stderr_from.store(len, Ordering::Release); }
    if r.rank == 0 { if let Some(slot) = stderr_end_out { slot.store(len, Ordering::Release); } }
}

fn advance_worker_stderr_from(r: &DispatchedRank) {
    record_rank0_stderr_end(r, None, true);
}

fn build_worker_call_error(
    r: &DispatchedRank, phase: WorkerRpcPhase, reused_worker: bool, err: io::Error, inbox: &mpsc::Sender<InboxMsg>,
) -> io::Error {
    let (kind, from) = (err.kind(), r.client.stderr_from.load(Ordering::Acquire));
    if let Some(s) = err.get_ref().and_then(|i| i.downcast_ref::<device_executor::ExecutorStalled>()) {
        let stalled = device_executor::ExecutorStalled { pid: s.pid, report: s.report.clone() };
        let message = stalled.to_string();
        return io::Error::new(io::ErrorKind::TimedOut, WorkerCallError {
            pid: r.pid, phase, reused_worker, channel_lost: false, refusal_code: None, ended: None,
            stderr_tail: read_worker_stderr_tail(&r.root_path, from), exit_unproven: None,
            stalled: Some(stalled), message,
        });
    }
    let lost = device_executor::channel_lost(&err);
    let mut refusal_code = None;
    let (ended, stderr_tail, exit_unproven, message) = if lost {
        let reason = format!("rank {} worker {} (incarnation {}) closed during `{}`: {err}", r.rank, r.client.gpu, r.client.incarnation, phase.as_str());
        if inbox.send(InboxMsg::WorkerClosed { gpu: r.client.gpu.clone(), incarnation: r.client.incarnation, reason: reason.clone() }).is_err() {
            r.client.exit_evidence.resolve_fallback(&reason);
        }
        let (ended, stderr_tail, exit_unproven, why) = r.client.exit_evidence.wait_snapshot();
        refusal_code = (why == RAM_TAKEN).then_some(why);
        let said = || "Other programs needed this computer's RAM, so this was stopped.".to_owned();
        (ended, stderr_tail, exit_unproven, refusal_code.as_ref().map_or(reason, |_| said()))
    } else {
        (None, read_worker_stderr_tail(&r.root_path, from), None, format!("rank {} `{}` error: {err}", r.rank, phase.as_str()))
    };
    io::Error::new(kind, WorkerCallError {
        pid: r.pid, phase, reused_worker, channel_lost: lost, refusal_code, ended,
        stderr_tail, exit_unproven, stalled: None, message,
    })
}

fn refusal_call_error(r: &DispatchedRank, phase: WorkerRpcPhase, reused_worker: bool, reply: &Frame) -> io::Error {
    let stderr_tail = read_worker_stderr_tail(&r.root_path, r.client.stderr_from.load(Ordering::Acquire));
    let code = if !reply.code.is_empty() { reply.code.clone() } else if !reply.poisoned.is_empty() { "executor_poisoned".into() } else { format!("{}_failed", phase.as_str()) };
    let detail = if !reply.detail.is_empty() { reply.detail.clone() } else if !reply.poisoned.is_empty() { reply.poisoned.clone() } else { format!("rank {} {} failed", r.rank, phase.as_str()) };
    io::Error::other(WorkerCallError {
        pid: r.pid, phase, reused_worker, channel_lost: false, refusal_code: Some(code.clone()),
        ended: None, stderr_tail, exit_unproven: None, stalled: None,
        message: format!("rank {} {} failed: {code} {detail}", r.rank, phase.as_str()),
    })
}

#[allow(clippy::too_many_arguments)]
fn run_single_rank(
    r: &DispatchedRank,
    payload: &GangInvokePayload,
    parent_paused: &AtomicBool,
    gang_progress: &Arc<AtomicU64>,
    paused_state: &Arc<Mutex<Option<SharedSlabRo>>>,
    inbox: &mpsc::Sender<InboxMsg>,
    leases: &Arc<WorkerLeaseTable>,
    stderr_end_out: Option<&AtomicU64>,
) -> io::Result<Frame> {
    let canceled_reply = || {
        record_rank0_stderr_end(r, stderr_end_out, true);
        Frame {
            reply: "invoke".into(),
            ok: true,
            request_id: r.job_id.to_string(),
            quiescent: true,
            outcome: Some(executor_api::Outcome {
                terminal: "canceled".into(),
                origin: "request".into(),
                code: "canceled".into(),
                message: "canceled cleanly".into(),
                traceback: String::new(),
                paused_checkpoint: None,
            }),
            resident_models: Some(r.client.resident.lock().unwrap_or_else(|e| e.into_inner()).clone()),
            ..Default::default()
        }
    };
    if r.canceled.load(Ordering::Acquire) {
        return Ok(canceled_reply());
    }
    let owner = WorkerLeaseOwner::Permanent {
        gpu: r.client.gpu.clone(),
        incarnation: r.client.incarnation,
    };
    let reused_worker = r.client.reused.swap(true, Ordering::AcqRel);
    let stderr_from = (!r.root_path.as_os_str().is_empty())
        .then(|| std::fs::metadata(r.root_path.join("stderr.log")).map_or(0, |m| m.len())).unwrap_or(0);
    r.client.stderr_from.store(stderr_from, Ordering::Release);
    let (sample_interval, liveness_floor, busy_without_progress_kill_after) = payload.liveness_override.unwrap_or((
        platform::liveness::SAMPLE_INTERVAL, platform::liveness::DEFAULT_FLOOR, platform::liveness::DEFAULT_BUSY_WITHOUT_PROGRESS_KILL_AFTER,
    ));
    let liveness = RpcLivenessCtx {
        on_liveness: (r.rank == 0).then(|| payload.on_liveness.as_ref()).flatten(),
        parent_paused: Some(parent_paused), gang_progress: Some(gang_progress.as_ref()),
        sample_interval, liveness_floor, busy_without_progress_kill_after,
    };
    let mut last_reply = Frame {
        reply: "load".into(),
        ok: true,
        quiescent: true,
        outcome: Some(executor_api::Outcome {
            terminal: "succeeded".into(),
            origin: String::new(),
            code: String::new(),
            message: String::new(),
            traceback: String::new(),
            paused_checkpoint: None,
        }),
        ..Default::default()
    };
    // P1-2: Re-send `Command::Start` whenever package/application context changes on a reused worker.
    // Serialize `Start` + `Load` ONLY (dropped before `PrepareRequest` and `Invoke`) so concurrent
    // shared-LLM requests on one worker share the single cold `Load` without duplicating setup RPCs.
    let mut resident_lease_id: Option<String> = None;
    {
        let _setup_guard = r.client.setup_lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut start = payload.start_template.clone();
        start.devices = "0".into();
        let live_cap = r.client.live_external_vram_cap.load(Ordering::Acquire);
        let effective_ext_cap = if live_cap > 0 {
            Some(live_cap)
        } else {
            r.external_vram_cap_bytes.filter(|&c| c > 0)
        };
        if let Some(cap) = effective_ext_cap {
            start.external_vram_cap_bytes = Some(cap);
            start.gpu_memory_limit = Some(match start.gpu_memory_limit.filter(|&l| l > 0) {
                Some(existing) => existing.min(cap),
                None => cap,
            });
        }
        let is_wasm = start.wasm_module.is_some();
        if r.client.started_context.lock().unwrap_or_else(|e| e.into_inner()).as_ref() != Some(&start) {
            let Some(reply) = r
                .client
                .rpc_observed_gated(&WireCommand::Start(start.clone()), None, None, &liveness, inbox, Some(r.canceled.as_ref()))
                .map_err(|err| build_worker_call_error(r, WorkerRpcPhase::Start, reused_worker, err, inbox))?
            else {
                return Ok(canceled_reply());
            };
            if !reply.ok {
                *r.client.started_context.lock().unwrap_or_else(|e| e.into_inner()) = None;
                let err = refusal_call_error(r, WorkerRpcPhase::Start, reused_worker, &reply);
                advance_worker_stderr_from(r);
                return Err(err);
            }
            *r.client.started_context.lock().unwrap_or_else(|e| e.into_inner()) = Some(start);
            if let Some(evicted) = reply
                .fields
                .get("evicted_wasm_constructions")
                .and_then(serde_json::Value::as_array)
            {
                let mut g = r.client.wasm_loaded.lock().unwrap_or_else(|e| e.into_inner());
                for name in evicted.iter().filter_map(serde_json::Value::as_str) {
                    g.remove(name);
                }
            }
            last_reply = reply;
        }
        if let Some(ref load_tpl) = payload.load_template {
            let loaded_set = if is_wasm { &r.client.wasm_loaded } else { &r.client.loaded };
            let already = loaded_set
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .contains(&payload.construction);
            if already {
                if r.canceled.load(Ordering::Acquire) {
                    return Ok(canceled_reply());
                }
                resident_lease_id = leases.ensure_warm_lease(&owner, r.pid, &payload.construction, &payload.load_lease_digests)?;
            } else {
                if r.canceled.load(Ordering::Acquire) {
                    return Ok(canceled_reply());
                }
                let attempt = leases.prepare_load_lease(&owner, r.pid, &payload.construction, &payload.load_lease_digests)?;
                let mut load = load_tpl.clone();
                load.devices = "0".into();
                load.store_leases = attempt.lease_ids();
                let Some(reply) = r
                    .client
                    .rpc_observed_gated(&WireCommand::Load(Box::new(load)), None, None, &liveness, inbox, Some(r.canceled.as_ref()))
                    .map_err(|err| build_worker_call_error(r, WorkerRpcPhase::Load, reused_worker, err, inbox))?
                else {
                    return Ok(canceled_reply());
                };
                let load_poisoned = !reply.quiescent || !reply.poisoned.is_empty() || crate::gpu_service::is_reply_cuda_poisoned(&reply);
                if !reply.ok || load_poisoned {
                    if load_poisoned {
                        let reason = if !reply.poisoned.is_empty() { reply.poisoned.clone() } else { "worker unsettled or CUDA-poisoned on load".into() };
                        r.client.alive.store(false, Ordering::Release);
                        let _ = inbox.send(InboxMsg::KillWorker { gpu: r.client.gpu.clone(), incarnation: r.client.incarnation, reason });
                    }
                    let err = refusal_call_error(r, WorkerRpcPhase::Load, reused_worker, &reply);
                    if !load_poisoned {
                        advance_worker_stderr_from(r);
                    }
                    return Err(err);
                }
                {
                    let mut g = loaded_set.lock().unwrap_or_else(|e| e.into_inner());
                    if is_wasm {
                        if let Some(evicted) = reply
                            .fields
                            .get("evicted_wasm_constructions")
                            .and_then(serde_json::Value::as_array)
                        {
                            for name in evicted.iter().filter_map(serde_json::Value::as_str) {
                                g.remove(name);
                            }
                        }
                    }
                    g.insert(payload.construction.clone());
                }
                resident_lease_id = attempt.commit();
                last_reply = reply;
            }
        }
    }
    if payload.load_only {
        if last_reply.outcome.is_none() {
            last_reply.outcome = Some(executor_api::Outcome {
                terminal: "succeeded".into(),
                origin: String::new(),
                code: String::new(),
                message: String::new(),
                traceback: String::new(),
                paused_checkpoint: None,
            });
        }
        record_rank0_stderr_end(r, stderr_end_out, true);
        return Ok(last_reply);
    }
    let request_id = r.job_id.to_string();
    let prepare = PrepareRequest { request_id: request_id.clone(), ..payload.prepare.clone() };
    let Some(prep) = r
        .client
        .rpc_observed_gated(&WireCommand::PrepareRequest(prepare), None, None, &liveness, inbox, Some(r.canceled.as_ref()))
        .map_err(|err| build_worker_call_error(r, WorkerRpcPhase::PrepareRequest, reused_worker, err, inbox))?
    else {
        return Ok(canceled_reply());
    };
    if !prep.ok {
        let poisoned = crate::gpu_service::is_reply_cuda_poisoned(&prep);
        if poisoned {
            r.client.alive.store(false, Ordering::Release);
            let _ = inbox.send(InboxMsg::KillWorker {
                gpu: r.client.gpu.clone(),
                incarnation: r.client.incarnation,
                reason: "CUDA context poisoned on prepare_request".into(),
            });
        }
        record_rank0_stderr_end(r, stderr_end_out, !poisoned);
        return Ok(prep);
    }
    let extra_digests = leases.uncovered_digests(&owner, &payload.construction, &payload.invoke_extra_digests);
    let invoke_extra_guard = leases.acquire_scoped_lease(&owner, r.pid, &format!("invoke-{request_id}"), &extra_digests)?;
    let mut invoke = payload.invoke_template.clone();
    invoke.request_id = request_id;
    invoke.target_devices = vec![0];
    invoke.gpus = r.ordered_physical_ranks.clone();
    invoke.group_generation = r.comm_generation.unwrap_or(0);
    invoke.nccl_bootstrap = r.nccl_bootstrap.clone();
    invoke.attempt_id = Some(r.attempt_id);
    invoke.scope_id = Some(r.scope_id);
    invoke.worker_incarnation = r.client.incarnation;
    let live_cap = r.client.live_external_vram_cap.load(Ordering::Acquire);
    let effective_ext_cap = if live_cap > 0 {
        Some(live_cap)
    } else {
        r.external_vram_cap_bytes.filter(|&c| c > 0)
    };
    let existing_invoke_budget = invoke.vram_budget.filter(|&b| b > 0);
    let rank_budget = match (
        (r.vram_budget_bytes > 0).then_some(r.vram_budget_bytes),
        effective_ext_cap,
    ) {
        (Some(_), Some(c)) if r.external_vram_cap_bytes.is_some_and(|orig| orig != c) => Some(c),
        (Some(b), Some(c)) => Some(b.min(c)),
        (Some(b), None) => Some(b),
        (None, Some(c)) => Some(c),
        (None, None) => None,
    };
    invoke.vram_budget = match (existing_invoke_budget, rank_budget) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };
    invoke.host_ram_credit_bytes = Some(r.host_ram_credit_bytes);
    invoke.store_leases = resident_lease_id.into_iter().chain(invoke_extra_guard.lease_ids()).collect();
    let resume_state = r.resume_state.lock().unwrap_or_else(|e| e.into_inner()).take();
    invoke.resume_checkpoint = resume_state.is_some();

    let cbs = Some(RankCallbacks {
        rank: r.rank,
        job_id: r.job_id,
        on_progress: (r.rank == 0).then(|| payload.on_progress.clone()).flatten(),
        on_request: payload.on_request.clone(),
        gang_progress: Some(Arc::clone(gang_progress)),
        active: Arc::new(AtomicBool::new(true)),
        in_flight_guards: Arc::new(Mutex::new(Vec::new())),
        paused_state: Arc::clone(paused_state),
    });
    let reply = r
        .client
        .rpc_observed(&WireCommand::Invoke(Box::new(invoke)), resume_state, cbs, &liveness, inbox);
    drop(invoke_extra_guard);
    let reply = reply
        .map_err(|err| build_worker_call_error(r, WorkerRpcPhase::Invoke, reused_worker, err, inbox))?;
    let poisoned = !reply.quiescent
        || !reply.poisoned.is_empty()
        || crate::gpu_service::is_reply_cuda_poisoned(&reply);
    if poisoned {
        r.client.alive.store(false, Ordering::Release);
        let _ = inbox.send(InboxMsg::KillWorker {
            gpu: r.client.gpu.clone(),
            incarnation: r.client.incarnation,
            reason: if !reply.poisoned.is_empty() {
                reply.poisoned.clone()
            } else {
                "worker unsettled or CUDA-poisoned after invoke".into()
            },
        });
    }
    record_rank0_stderr_end(r, stderr_end_out, !poisoned);
    Ok(reply)
}

fn spawn_worker_reader(
    gpu: PhysicalGpuId,
    incarnation: u64,
    mut stream: LocalStream,
    client: WorkerClient,
    inbox: mpsc::Sender<InboxMsg>,
    leases: Arc<WorkerLeaseTable>,
) -> Option<JoinHandle<()>> {
    std::thread::Builder::new()
        .name(format!("worker-rx-{gpu}"))
        .spawn(move || {
            let mut reader = seam::FrameReader::default();
            let reason = loop {
                match reader.read_body(&mut stream) {
                    Ok(Some(bytes)) => {
                        let Ok(frame) = device_executor::decode_wire_frame(&bytes) else {
                            continue;
                        };
                        handle_worker_frame(&gpu, incarnation, &mut stream, &client, &inbox, &leases, frame);
                    }
                    Ok(None) => break "worker closed IPC stream (EOF)".to_owned(),
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err) => break format!("worker IPC read error: {err}"),
                }
            };
            let _ = inbox.send(InboxMsg::WorkerClosed {
                gpu,
                incarnation,
                reason: reason.clone(),
            });
            client.shutdown_with_reason(&reason);
        })
        .ok()
}

fn handle_worker_frame(
    gpu: &PhysicalGpuId,
    incarnation: u64,
    stream: &mut LocalStream,
    client: &WorkerClient,
    inbox: &mpsc::Sender<InboxMsg>,
    leases: &WorkerLeaseTable,
    frame: Frame,
) {
    match frame.event {
        Some(WireEvent::ResidencyReport) => {
            for residency in frame.gpu_residency {
                let rep_gpu = if residency.gpu.is_empty() {
                    gpu.clone()
                } else {
                    residency.gpu.clone()
                };
                let inc = if residency.worker_incarnation > 0 {
                    residency.worker_incarnation
                } else {
                    incarnation
                };
                if residency.varena_poisoned {
                    client.alive.store(false, Ordering::Release);
                    let _ = inbox.send(InboxMsg::KillWorker {
                        gpu: rep_gpu,
                        incarnation: inc,
                        reason: "varena_poisoned in residency_report".into(),
                    });
                    continue;
                }
                if rep_gpu == *gpu {
                    *client.resident.lock().unwrap_or_else(|e| e.into_inner()) = residency.resident_models.clone();
                }
                let _ = inbox.send(InboxMsg::CoreEvent(CoreEvent::ResidencyReport {
                    gpu: rep_gpu,
                    worker_incarnation: inc,
                    residency,
                }));
            }
            return;
        }
        Some(WireEvent::NcclUniqueIdMinted) => {
            let inc = if frame.hello.worker_incarnation > 0 {
                frame.hello.worker_incarnation
            } else {
                incarnation
            };
            let _ = inbox.send(InboxMsg::CoreEvent(CoreEvent::NcclUniqueIdMinted {
                comm_id: frame.comm_id,
                comm_generation: frame.comm_generation,
                gang_gpus: frame.gang_gpus,
                unique_id_b64: frame.nccl_unique_id_b64,
                worker_incarnation: inc,
            }));
            return;
        }
        Some(WireEvent::NcclCommReady) => {
            let inc = if frame.hello.worker_incarnation > 0 {
                frame.hello.worker_incarnation
            } else {
                incarnation
            };
            let _ = inbox.send(InboxMsg::CoreEvent(CoreEvent::NcclCommReady {
                comm_id: frame.comm_id,
                comm_generation: frame.comm_generation,
                gang_gpus: frame.gang_gpus,
                gpu: gpu.clone(),
                worker_incarnation: inc,
                comm_vram_bytes: frame.nccl_comm_bytes,
            }));
            return;
        }
        Some(WireEvent::NcclInitFailed) => {
            let inc = if frame.hello.worker_incarnation > 0 {
                frame.hello.worker_incarnation
            } else {
                incarnation
            };
            let poisoned = !frame.quiescent || !frame.poisoned.is_empty() || crate::gpu_service::is_reply_cuda_poisoned(&frame) || is_nccl_cuda_error(&frame.detail);
            if poisoned {
                client.alive.store(false, Ordering::Release);
            }
            let _ = inbox.send(InboxMsg::NcclInitFailed {
                comm_id: frame.comm_id,
                comm_generation: frame.comm_generation,
                gang_gpus: frame.gang_gpus,
                gpu: gpu.clone(),
                worker_incarnation: inc,
                detail: frame.detail,
                poisoned,
            });
            return;
        }
        Some(WireEvent::NcclCommAborted) => {
            let inc = if frame.hello.worker_incarnation > 0 {
                frame.hello.worker_incarnation
            } else {
                incarnation
            };
            // Do NOT inspect `!frame.quiescent`: pre-#5236 OOB `NcclCommAborted` frames omit `quiescent` (default false).
            let poison_reason = (!frame.poisoned.is_empty() || crate::gpu_service::is_reply_cuda_poisoned(&frame)).then(|| {
                if !frame.poisoned.is_empty() { frame.poisoned.clone() } else { "CUDA-poisoned after abort_nccl_comm".into() }
            });
            let _ = inbox.send(InboxMsg::CoreEvent(CoreEvent::NcclCommAborted {
                comm_id: frame.comm_id,
                comm_generation: frame.comm_generation,
                gang_gpus: frame.gang_gpus,
                gpu: gpu.clone(),
                worker_incarnation: inc,
            }));
            if let Some(reason) = poison_reason {
                client.alive.store(false, Ordering::Release);
                let _ = inbox.send(InboxMsg::KillWorker { gpu: gpu.clone(), incarnation: inc, reason });
            }
            return;
        }
        Some(WireEvent::VramCapApplied) => {
            let inc = if frame.hello.worker_incarnation > 0 {
                frame.hello.worker_incarnation
            } else {
                incarnation
            };
            let _ = inbox.send(InboxMsg::WorkerVramCapApplied {
                gpu: gpu.clone(),
                worker_incarnation: inc,
                vram_cap_bytes: frame.vram_cap_bytes,
                actual_vram_bytes: frame.actual_vram_bytes,
                cap_seq: frame.cap_seq,
            });
            return;
        }
        Some(WireEvent::Progress) => {
            client.note_progress();
            let cb_info = {
                let guard = client.callbacks.lock().unwrap_or_else(|e| e.into_inner());
                guard.get(&frame.request_id).map(|cb| {
                    if let Some(gp) = &cb.gang_progress {
                        gp.fetch_add(1, Ordering::AcqRel);
                    }
                    (cb.rank, cb.job_id, cb.on_progress.clone())
                })
            };
            if let Some((rank, job_id, on_progress)) = cb_info {
                if let Some(phase) = frame.phase {
                    let step_ms = frame
                        .step_ms
                        .filter(|m| m.is_finite() && *m > 0.0)
                        .map(|m| (m.round() as u64).max(1));
                    let remaining_ms = match (frame.position, frame.total, step_ms) {
                        (Some(pos), Some(tot), Some(ms)) if tot > pos => {
                            Some((tot - pos).saturating_mul(ms))
                        }
                        _ => None,
                    };
                    let _ = inbox.send(InboxMsg::CoreEvent(CoreEvent::JobProgress {
                        job_id,
                        gpu: gpu.clone(),
                        phase,
                        step_ms,
                        remaining_ms,
                    }));
                }
                if let Some(f) = on_progress {
                    f(rank, &frame);
                }
            }
            return;
        }
        Some(WireEvent::Request) => {
            client.note_progress();
            let descriptor = if frame.descriptor {
                platform::handles::recv_fd(stream).ok().map(File::from)
            } else {
                None
            };
            let handle_request = move |client: &WorkerClient, frame: Frame, descriptor: Option<File>| {
                let in_flight = Arc::new(Mutex::new(Some(InFlightRequestGuard::enter(
                    &client.in_flight_requests,
                ))));
                let seq = frame.seq;
                let disposition = if !frame.malformed.is_empty() {
                    device_executor::SeamReply::Immediate(
                        device_executor::refused(seq, "malformed_request", frame.malformed.clone()),
                        device_executor::SeamAttachments::none(),
                    )
                } else {
                    let cb = {
                        let guard = client.callbacks.lock().unwrap_or_else(|e| e.into_inner());
                        guard.get(&frame.request_id).and_then(|c| {
                            c.on_request.clone().map(|f| {
                                (
                                    c.rank,
                                    f,
                                    Arc::clone(&c.active),
                                    Arc::clone(&c.in_flight_guards),
                                )
                            })
                        })
                    };
                    match cb {
                        Some((rank, f, active, in_flight_guards)) => {
                            {
                                let mut guards =
                                    in_flight_guards.lock().unwrap_or_else(|e| e.into_inner());
                                if active.load(Ordering::Acquire) {
                                    guards.push(Arc::clone(&in_flight));
                                } else {
                                    in_flight.lock().unwrap_or_else(|e| e.into_inner()).take();
                                }
                            }
                            let push: device_executor::AnswerPush = {
                                let client_push = client.clone();
                                let in_flight_push = Arc::clone(&in_flight);
                                Arc::new(
                                    move |mut answer: Answer,
                                          attachments: device_executor::SeamAttachments| {
                                        let is_progress =
                                            answer.ok && answer.state == "progress";
                                        if active.load(Ordering::Acquire)
                                            && client_push.alive.load(Ordering::Acquire)
                                        {
                                            answer.event = "answer".into();
                                            answer.seq = seq;
                                            answer.descriptor = attachments.fd.is_some();
                                            if let Ok(bytes) = serde_json::to_vec(&answer) {
                                                let mut writer = client_push
                                                    .writer
                                                    .lock()
                                                    .unwrap_or_else(|e| e.into_inner());
                                                if active.load(Ordering::Acquire)
                                                    && client_push.alive.load(Ordering::Acquire)
                                                    && seam::write_body(&mut writer, &bytes).is_ok()
                                                {
                                                    if let Some(fd) = attachments.fd {
                                                        let _ = platform::handles::send_fd(
                                                            &writer, &fd,
                                                        );
                                                    }
                                                    for slab in &attachments.slabs {
                                                        if platform::shm::send_slab_fd(
                                                            &writer, slab,
                                                        )
                                                        .is_err()
                                                        {
                                                            break;
                                                        }
                                                    }
                                                }
                                            }
                                            client_push.note_progress();
                                        }
                                        if !is_progress {
                                            in_flight_push
                                                .lock()
                                                .unwrap_or_else(|e| e.into_inner())
                                                .take();
                                        }
                                    },
                                )
                            };
                            f(rank, &frame, descriptor, Some(&push)).unwrap_or_else(|e| {
                                device_executor::SeamReply::Immediate(
                                    device_executor::refused(seq, "request_failed", e.to_string()),
                                    device_executor::SeamAttachments::none(),
                                )
                            })
                        }
                        None => device_executor::SeamReply::Immediate(
                            Answer::unavailable(seq),
                            device_executor::SeamAttachments::none(),
                        ),
                    }
                };
                if let device_executor::SeamReply::Immediate(mut answer, attachments) = disposition
                {
                    answer.event = "answer".into();
                    answer.seq = seq;
                    answer.descriptor = attachments.fd.is_some();
                    if let Ok(bytes) = serde_json::to_vec(&answer) {
                        let mut writer = client.writer.lock().unwrap_or_else(|e| e.into_inner());
                        if seam::write_body(&mut writer, &bytes).is_ok() {
                            if let Some(fd) = attachments.fd {
                                let _ = platform::handles::send_fd(&writer, &fd);
                            }
                            for slab in &attachments.slabs {
                                if platform::shm::send_slab_fd(&writer, slab).is_err() {
                                    break;
                                }
                            }
                        }
                    }
                    in_flight.lock().unwrap_or_else(|e| e.into_inner()).take();
                    client.note_progress();
                }
            };
            if matches!(frame.request, Some(executor_api::Request::GpuReacquire(_))) {
                let seq = frame.seq;
                let client_bg = client.clone();
                if let Err(err) = std::thread::Builder::new()
                    .name("worker-gpu-reacquire".into())
                    .spawn(move || handle_request(&client_bg, frame, descriptor))
                {
                    let mut answer = device_executor::refused(
                        seq,
                        "gpu_reacquire_refused",
                        format!("failed to spawn reacquire handler thread: {err}"),
                    );
                    answer.event = "answer".into();
                    answer.seq = seq;
                    if let Ok(bytes) = serde_json::to_vec(&answer) {
                        let mut writer = client.writer.lock().unwrap_or_else(|e| e.into_inner());
                        let _ = seam::write_body(&mut writer, &bytes);
                    }
                }
                return;
            }
            handle_request(client, frame, descriptor);
            return;
        }
        Some(WireEvent::Unknown) => return,
        None => {}
    }

    // Command reply frames (`event: None`).
    if frame.outcome.as_ref().is_some_and(|outcome| outcome.paused_checkpoint.is_some()) {
        match platform::shm::recv_slab_fd(stream) {
            Ok(state) => {
                if let Some(call) = client.callbacks.lock().unwrap_or_else(|e| e.into_inner()).get(&frame.request_id) {
                    *call.paused_state.lock().unwrap_or_else(|e| e.into_inner()) = Some(state);
                }
            }
            // Where the next frame begins is lost with it.
            Err(err) => {
                tracing::warn!(%gpu, "a paused call's state didn't arrive: {err}");
                let _ = stream.shutdown(std::net::Shutdown::Both);
            }
        }
    }
    // Classify poison from explicit poison signals only (not default `quiescent: false` on healthy `refusal(...)` replies).
    if !frame.ok && (frame.reply == "mint_nccl_unique_id" || frame.reply == "init_nccl_comm") {
        let detail = if !frame.detail.is_empty() { frame.detail.clone() } else { frame.code.clone() };
        let poisoned = !frame.poisoned.is_empty() || crate::gpu_service::is_reply_cuda_poisoned(&frame) || is_nccl_cuda_error(&detail);
        if poisoned {
            client.alive.store(false, Ordering::Release);
        }
        let _ = inbox.send(InboxMsg::NcclRefused { gpu: gpu.clone(), incarnation, detail, poisoned });
        return;
    }
    let pending = {
        let mut list = client.pending_replies.lock().unwrap_or_else(|e| e.into_inner());
        let matched = list.iter().position(|p| p.expected_reply == frame.reply && p.request_id.as_deref().unwrap_or_default() == frame.request_id);
        matched.map(|idx| list.remove(idx))
    };
    if frame.ok && frame.reply == "hello" {
        let owner = WorkerLeaseOwner::Permanent { gpu: gpu.clone(), incarnation };
        let _ = leases.reconcile_unloading_from_hello(&owner, &frame.hello.active_leases);
        let still_leased: BTreeSet<String> = leases.unloading_constructions(&owner).into_iter().collect();
        let mut gone = client.unconfirmed_unloads.lock().unwrap_or_else(|e| e.into_inner()).clone();
        gone.retain(|c| {
            !still_leased.contains(c)
                && !frame.resident_models.as_deref().is_some_and(|models| {
                    models.iter().any(|m| m.tier != executor_api::ResidencyTier::Cold && m.construction == *c)
                })
        });
        // Queued behind the worker's report: a release counts as unanswered until that report is applied.
        if !gone.is_empty() {
            let _ = inbox.send(InboxMsg::UnloadsAnswered { client: client.clone(), gone });
        }
    }
    if let Some(ref models) = frame.resident_models {
        *client.resident.lock().unwrap_or_else(|e| e.into_inner()) = models.clone();
        let warm_models: Vec<String> = models
            .iter()
            .filter(|m| m.tier == executor_api::ResidencyTier::Gpu && !m.construction.is_empty())
            .map(|m| m.construction.clone())
            .collect();
        let _ = inbox.send(InboxMsg::CoreEvent(CoreEvent::WarmModelsUpdated {
            gpu: gpu.clone(),
            worker_incarnation: incarnation,
            warm_models,
        }));
    }
    if let Some(pending) = pending {
        let _ = pending.tx.send(Ok(frame));
        if let Some(wake) = pending.wake { wake.set(); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scheduler::types::Priority;
    use executor_api::{Memory, Outcome, ResidencyTier, ResidentModel, ResultRef, ShortAt, Shortage};
    use std::collections::VecDeque;
    use std::sync::atomic::AtomicU64;
    use std::sync::Condvar;
    use std::time::Duration;

    const GIB: u64 = 1 << 30;

    fn gpu_id(n: u32) -> PhysicalGpuId {
        PhysicalGpuId::new(format!("GPU-00000000-0000-0000-0000-{n:012}"))
    }

    fn wait_until(timeout: Duration, mut pred: impl FnMut() -> bool) -> bool {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if pred() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        pred()
    }

    #[derive(Default)]
    struct MockWorkerBehavior {
        override_uuid: Option<String>,
        override_incarnation: Option<u64>,
        kill_rank1_on_invoke: bool,
        hold_before_reply_ms: u64,
        /// When `Some((step, total))`, first attempt of `bg-*`/`run-bg-*` emits `Denoise` progress
        /// at `step/total` (`step_ms = 500ms`) and waits for `WireCommand::Yield` or `Cancel`.
        /// On `Yield`, rank 0 returns `terminal == "paused"` with `PausedCheckpoint` and `mock-step-<step>` as its state;
        /// followers return `terminal == "paused"` cleanly. On resume, completes with `terminal == "succeeded"`.
        yield_at_step: Option<(u32, u32)>,
        /// Per-width yield points `(world_size, step, total, step_ms)` keyed by `(request_id, attempt_id)`
        /// so multi-resize elastic tests (`4 -> 2 -> 4`) can yield cleanly on multiple attempts.
        yield_on_widths: Vec<(u32, u32, u32, f64)>,
        /// When true, `WireCommand::Yield` is recorded in `yield_cmds_seen` without immediately
        /// unblocking the active step, modeling a step still in flight until canceled or closed.
        defer_yield_until_cancel_or_close: bool,
        enforce_two_comm_limit: bool,
        invoke_resident_models: Option<Vec<ResidentModel>>,
    }

    #[derive(Debug)]
    struct RecordedSpawn {
        gpu: PhysicalGpuId,
        incarnation: u64,
        multi_gpu: bool,
        sealed_env: BTreeMap<String, String>,
    }

    /// Shared per-request gate modeling rank-0 NCCL broadcast of `Yield` / `Cancel` to followers.
    #[derive(Default)]
    struct RequestGateState {
        yielded: bool,
        canceled: bool,
        closed: bool,
    }

    struct MockSpawner {
        incarnations: Mutex<BTreeMap<PhysicalGpuId, u64>>,
        spawns: Arc<Mutex<Vec<RecordedSpawn>>>,
        aborts: Arc<Mutex<Vec<(PhysicalGpuId, u64, u64)>>>,
        inits_seen: Arc<Mutex<BTreeMap<PhysicalGpuId, usize>>>,
        starts_seen: Arc<Mutex<Vec<(PhysicalGpuId, u64, String, PathBuf)>>>,
        start_vram_limits_seen: Arc<Mutex<Vec<(PhysicalGpuId, Option<u64>)>>>,
        start_external_vram_caps_seen: Arc<Mutex<Vec<(PhysicalGpuId, u64, Option<u64>)>>>,
        invokes_seen: Arc<Mutex<Vec<(PhysicalGpuId, u32, u32, Option<NcclBootstrap>)>>>,
        invoke_vram_budgets_seen: Arc<Mutex<Vec<(PhysicalGpuId, Option<u64>)>>>,
        releases_seen: Arc<Mutex<Vec<(PhysicalGpuId, Vec<String>)>>>,
        loads_seen: Arc<Mutex<Vec<(PhysicalGpuId, u64, String, Vec<String>)>>>,
        invoke_leases_seen: Arc<Mutex<Vec<(PhysicalGpuId, String, Vec<String>)>>>,
        yield_cmds_seen: Arc<Mutex<Vec<(PhysicalGpuId, String, Option<executor_api::AttemptId>)>>>,
        vram_cap_cmds_seen: Arc<Mutex<Vec<(PhysicalGpuId, u64, u64)>>>,
        /// Optional override for `actual_vram_bytes` reported in mock `WireEvent::VramCapApplied`.
        vram_cap_actual_override: Arc<Mutex<BTreeMap<PhysicalGpuId, u64>>>,
        /// GPUs for which `WireCommand::SetVramCap` holds off emitting `VramCapApplied` until
        /// either `Cancel` arrives on that worker or the test releases/drops the worker.
        defer_vram_cap_reply: Arc<Mutex<BTreeSet<PhysicalGpuId>>>,
        /// Deferred `SetVramCap` commands waiting on a GPU in `defer_vram_cap_reply`.
        deferred_vram_caps: Arc<Mutex<BTreeMap<PhysicalGpuId, Vec<(u64, u64)>>>>,
        /// `(gpu, request, width, state)`.
        resumed_with: Arc<Mutex<Vec<(PhysicalGpuId, String, u32, Vec<u8>)>>>,
        request_gates: Arc<Mutex<BTreeMap<String, Arc<(Mutex<RequestGateState>, Condvar)>>>>,
        behaviors: Mutex<BTreeMap<PhysicalGpuId, MockWorkerBehavior>>,
        fail_spawns: Arc<Mutex<BTreeMap<PhysicalGpuId, VecDeque<String>>>>,
        fail_spawns_nonretryable: Arc<Mutex<BTreeMap<PhysicalGpuId, VecDeque<String>>>>,
        spawn_hooks: Arc<Mutex<BTreeMap<(PhysicalGpuId, u64), Box<dyn FnOnce() + Send>>>>,
        drop_eof_next_load: Arc<Mutex<BTreeSet<PhysicalGpuId>>>,
        reap_hooks: Arc<Mutex<BTreeMap<(PhysicalGpuId, u64), Box<dyn FnOnce() -> bool + Send>>>>,
        exit_threads: Arc<Mutex<BTreeMap<(PhysicalGpuId, u64), JoinHandle<()>>>>,
        births: Arc<Mutex<BTreeMap<(PhysicalGpuId, u64), platform::process::Birth>>>,
        hang_next_invoke: Arc<Mutex<BTreeSet<PhysicalGpuId>>>,
        hang_next_hello: Arc<Mutex<BTreeSet<PhysicalGpuId>>>,
        request_on_next_invoke: Arc<Mutex<BTreeSet<PhysicalGpuId>>>,
        refuse_next_load: Arc<Mutex<BTreeSet<PhysicalGpuId>>>,
        refuse_next_prepare: Arc<Mutex<BTreeSet<PhysicalGpuId>>>,
        fail_next_invoke_quiescent: Arc<Mutex<BTreeSet<PhysicalGpuId>>>,
        cancel_next_invoke_quiescent: Arc<Mutex<BTreeSet<PhysicalGpuId>>>,
        /// The GPUs of a run answer a load or an invoke once each has its own, as real ones meet in their exchange. Without it one that
        /// ends the run at once has the call to the others never sent (cl-1599), and what they were to answer stays for the next run.
        answer_together: Arc<Mutex<Option<Arc<std::sync::Barrier>>>>,
        /// How its next invoke ends for want of memory.
        short_on_next_invoke: Arc<Mutex<BTreeMap<PhysicalGpuId, Frame>>>,
        before_first_reading: AtomicBool,
        fail_next_invoke_poisoned: Arc<Mutex<BTreeSet<PhysicalGpuId>>>,
        ignore_release: Arc<Mutex<BTreeSet<PhysicalGpuId>>>,
        hello_hooks: Arc<Mutex<BTreeMap<PhysicalGpuId, Box<dyn FnOnce() + Send>>>>,
        init_nccl_hooks: Arc<Mutex<BTreeMap<PhysicalGpuId, Box<dyn FnOnce() + Send>>>>,
        abort_nccl_hooks: Arc<Mutex<BTreeMap<PhysicalGpuId, Box<dyn FnOnce() + Send>>>>,
        fail_next_init_nccl: Arc<Mutex<BTreeMap<PhysicalGpuId, (Option<bool>, String)>>>,
        hang_next_init_nccl: Arc<Mutex<BTreeSet<PhysicalGpuId>>>,
        progress_steps_on_next_invoke: Arc<Mutex<BTreeMap<PhysicalGpuId, (usize, u64)>>>,
        sleep_ms_on_next_invoke: Arc<Mutex<BTreeMap<PhysicalGpuId, u64>>>,
        enforce_loaded_on_prepare: Arc<Mutex<BTreeSet<PhysicalGpuId>>>,
        peer_streams: Arc<Mutex<BTreeMap<(PhysicalGpuId, u64), Arc<Mutex<LocalStream>>>>>,
    }

    impl MockSpawner {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                incarnations: Mutex::new(BTreeMap::new()),
                spawns: Arc::new(Mutex::new(Vec::new())),
                aborts: Arc::new(Mutex::new(Vec::new())),
                inits_seen: Arc::new(Mutex::new(BTreeMap::new())),
                starts_seen: Arc::new(Mutex::new(Vec::new())),
                start_vram_limits_seen: Arc::new(Mutex::new(Vec::new())),
                start_external_vram_caps_seen: Arc::new(Mutex::new(Vec::new())),
                invokes_seen: Arc::new(Mutex::new(Vec::new())),
                invoke_vram_budgets_seen: Arc::new(Mutex::new(Vec::new())),
                releases_seen: Arc::new(Mutex::new(Vec::new())),
                loads_seen: Arc::new(Mutex::new(Vec::new())),
                invoke_leases_seen: Arc::new(Mutex::new(Vec::new())),
                yield_cmds_seen: Arc::new(Mutex::new(Vec::new())),
                vram_cap_cmds_seen: Arc::new(Mutex::new(Vec::new())),
                vram_cap_actual_override: Arc::new(Mutex::new(BTreeMap::new())),
                defer_vram_cap_reply: Arc::new(Mutex::new(BTreeSet::new())),
                deferred_vram_caps: Arc::new(Mutex::new(BTreeMap::new())),
                resumed_with: Arc::new(Mutex::new(Vec::new())),
                request_gates: Arc::new(Mutex::new(BTreeMap::new())),
                behaviors: Mutex::new(BTreeMap::new()),
                fail_spawns: Arc::new(Mutex::new(BTreeMap::new())),
                fail_spawns_nonretryable: Arc::new(Mutex::new(BTreeMap::new())),
                spawn_hooks: Arc::new(Mutex::new(BTreeMap::new())),
                drop_eof_next_load: Arc::new(Mutex::new(BTreeSet::new())),
                reap_hooks: Arc::new(Mutex::new(BTreeMap::new())),
                exit_threads: Arc::new(Mutex::new(BTreeMap::new())),
                births: Arc::new(Mutex::new(BTreeMap::new())),
                hang_next_invoke: Arc::new(Mutex::new(BTreeSet::new())),
                hang_next_hello: Arc::new(Mutex::new(BTreeSet::new())),
                request_on_next_invoke: Arc::new(Mutex::new(BTreeSet::new())),
                refuse_next_load: Arc::new(Mutex::new(BTreeSet::new())),
                refuse_next_prepare: Arc::new(Mutex::new(BTreeSet::new())),
                fail_next_invoke_quiescent: Arc::new(Mutex::new(BTreeSet::new())),
                cancel_next_invoke_quiescent: Arc::new(Mutex::new(BTreeSet::new())),
                answer_together: Arc::default(),
                short_on_next_invoke: Arc::default(),
                before_first_reading: AtomicBool::new(false),
                fail_next_invoke_poisoned: Arc::new(Mutex::new(BTreeSet::new())),
                ignore_release: Arc::new(Mutex::new(BTreeSet::new())),
                hello_hooks: Arc::new(Mutex::new(BTreeMap::new())),
                init_nccl_hooks: Arc::new(Mutex::new(BTreeMap::new())),
                abort_nccl_hooks: Arc::new(Mutex::new(BTreeMap::new())),
                fail_next_init_nccl: Arc::new(Mutex::new(BTreeMap::new())),
                hang_next_init_nccl: Arc::new(Mutex::new(BTreeSet::new())),
                progress_steps_on_next_invoke: Arc::new(Mutex::new(BTreeMap::new())),
                sleep_ms_on_next_invoke: Arc::new(Mutex::new(BTreeMap::new())),
                enforce_loaded_on_prepare: Arc::new(Mutex::new(BTreeSet::new())),
                peer_streams: Arc::new(Mutex::new(BTreeMap::new())),
            })
        }

        fn push_unsolicited_residency(&self, gpu: &PhysicalGpuId, inc: u64, residency: GpuResidency) {
            let guard = self.peer_streams.lock().unwrap();
            let stream = guard.get(&(gpu.clone(), inc)).expect("peer stream");
            let frame = Frame {
                event: Some(WireEvent::ResidencyReport),
                gpu_residency: vec![residency],
                ..Frame::default()
            };
            let bytes = serde_json::to_vec(&frame).unwrap();
            seam::write_body(&mut stream.lock().unwrap(), &bytes).unwrap();
        }

        #[cfg(unix)]
        fn drop_worker_stream(&self, gpu: &PhysicalGpuId, inc: u64) {
            let guard = self.peer_streams.lock().unwrap();
            if let Some(stream) = guard.get(&(gpu.clone(), inc)) {
                let _ = stream.lock().unwrap().shutdown(std::net::Shutdown::Both);
            }
        }
    }

    impl WorkerSpawner for MockSpawner {
        fn unread(&self, _: &PhysicalGpuId) -> bool {
            self.before_first_reading.load(Ordering::Acquire)
        }

        fn next_incarnation(&self, gpu: &PhysicalGpuId, min_incarnation: u64) -> io::Result<u64> {
            let mut map = self.incarnations.lock().unwrap();
            let cur = map.get(gpu).copied().unwrap_or(0);
            let next = cur.saturating_add(1).max(min_incarnation).max(1);
            map.insert(gpu.clone(), next);
            Ok(next)
        }

        fn spawn_worker(
            &self,
            gpu: &PhysicalGpuId,
            ordinal: u32,
            incarnation: u64,
            multi_gpu: bool,
        ) -> io::Result<Option<SpawnedWorker>> {
            let hook = self.spawn_hooks.lock().unwrap().remove(&(gpu.clone(), incarnation));
            if let Some(hook) = hook {
                hook();
            }
            #[cfg(unix)]
            if let Some(stderr_tail) = self
                .fail_spawns_nonretryable
                .lock()
                .unwrap()
                .get_mut(gpu)
                .and_then(VecDeque::pop_front)
            {
                use std::os::unix::process::ExitStatusExt as _;
                return Err(io::Error::other(device_executor::EndedBeforeStart {
                    status: std::process::ExitStatus::from_raw(1 << 8),
                    stderr_tail,
                }));
            }
            if let Some(err_msg) = self
                .fail_spawns
                .lock()
                .unwrap()
                .get_mut(gpu)
                .and_then(VecDeque::pop_front)
            {
                return Err(io::Error::other(err_msg));
            }
            let mut seal = crate::launch_identity::Seal {
                devices: gpu.as_str().to_owned(),
                tensorfs_home: None,
                group: false,
                multi_gpu,
                home: PathBuf::from("/tmp/mock-home"),
                jit: PathBuf::from("/tmp/mock-jit"),
                kernels: PathBuf::from("/tmp/mock-kernels"),
                kernel_hold: None,
                ephemeral_tmp: None,
            };
            seal.multi_gpu = multi_gpu;
            let imposed = seal.imposed();
            self.spawns.lock().unwrap().push(RecordedSpawn {
                gpu: gpu.clone(),
                incarnation,
                multi_gpu,
                sealed_env: imposed.clone(),
            });

            let (engine_stream, peer_stream) = platform::ipc::pair()?;
            let writer = Arc::new(Mutex::new(engine_stream.try_clone()?));
            let peer_write = Arc::new(Mutex::new(peer_stream.try_clone()?));
            self.peer_streams
                .lock()
                .unwrap()
                .insert((gpu.clone(), incarnation), Arc::clone(&peer_write));

            let (override_uuid, override_inc, kill_rank1, hold_ms, yield_at_step, yield_on_widths, defer_yield, enforce_two_comm_limit, invoke_resident_models) = {
                let map = self.behaviors.lock().unwrap();
                map.get(gpu).map_or((None, None, false, 0, None, Vec::new(), false, false, None), |b| {
                    (b.override_uuid.clone(), b.override_incarnation, b.kill_rank1_on_invoke, b.hold_before_reply_ms, b.yield_at_step, b.yield_on_widths.clone(), b.defer_yield_until_cancel_or_close, b.enforce_two_comm_limit, b.invoke_resident_models.clone())
                })
            };

            let hello = Hello {
                runtime_version: "gpu-worker/0.29.0-mock".into(),
                sealed: imposed,
                option_b_worker: 1,
                gpu_uuid: override_uuid.unwrap_or_else(|| gpu.as_str().to_owned()),
                worker_incarnation: override_inc.unwrap_or(incarnation),
                nccl_version: 23203,
                step_yield: 1,
                previews: 1,
                releases: 1,
                ..Hello::default()
            };

            let (
                g_clone,
                aborts,
                abort_nccl_hooks,
                inits_seen,
                invokes_seen,
                yield_cmds_seen,
                vram_cap_cmds_seen,
                vram_cap_actual_override,
                defer_vram_cap_reply,
                deferred_vram_caps,
                request_gates,
                resumed_with,
            ) = (
                gpu.clone(),
                Arc::clone(&self.aborts),
                Arc::clone(&self.abort_nccl_hooks),
                Arc::clone(&self.inits_seen),
                Arc::clone(&self.invokes_seen),
                Arc::clone(&self.yield_cmds_seen),
                Arc::clone(&self.vram_cap_cmds_seen),
                Arc::clone(&self.vram_cap_actual_override),
                Arc::clone(&self.defer_vram_cap_reply),
                Arc::clone(&self.deferred_vram_caps),
                Arc::clone(&self.request_gates),
                Arc::clone(&self.resumed_with),
            );
            let mut peer_read = peer_stream;
            // `(resumed, canceled, closed)`: wedged mocks ignore `Cancel` and only exit on `closed`.
            let gate = Arc::new((Mutex::new((false, false, false)), Condvar::new()));
            let (cmd_tx, cmd_rx) = mpsc::channel::<WireCommand>();
            let (ans_tx, ans_rx) = mpsc::channel::<Answer>();
            let live_comms = Arc::new(Mutex::new(BTreeSet::<u64>::new()));

            // Serial worker command thread (models `gpu-worker/server.rs`).
            let (g_cmd, pw_cmd, inits_cmd, invokes_cmd, gate_cmd, live_cmd, req_gates_cmd) = (
                g_clone.clone(), Arc::clone(&peer_write), Arc::clone(&inits_seen),
                Arc::clone(&invokes_seen), Arc::clone(&gate), Arc::clone(&live_comms),
                Arc::clone(&request_gates),
            );
            let (short_inv_cmd, together_cmd) = (Arc::clone(&self.short_on_next_invoke), Arc::clone(&self.answer_together));
            let (start_vram_cmd, start_ext_vram_cmd, invoke_vram_cmd, releases_cmd) = (
                Arc::clone(&self.start_vram_limits_seen),
                Arc::clone(&self.start_external_vram_caps_seen),
                Arc::clone(&self.invoke_vram_budgets_seen),
                Arc::clone(&self.releases_seen),
            );
            let (starts_cmd, loads_cmd, inv_leases_cmd, drop_load_cmd, hang_inv_cmd, hang_hello_cmd, req_inv_cmd, refuse_load_cmd, refuse_cmd, fail_inv_q_cmd, cancel_inv_q_cmd, fail_inv_p_cmd, ignore_rel_cmd) = (
                Arc::clone(&self.starts_seen), Arc::clone(&self.loads_seen), Arc::clone(&self.invoke_leases_seen), Arc::clone(&self.drop_eof_next_load), Arc::clone(&self.hang_next_invoke), Arc::clone(&self.hang_next_hello), Arc::clone(&self.request_on_next_invoke), Arc::clone(&self.refuse_next_load),
                Arc::clone(&self.refuse_next_prepare), Arc::clone(&self.fail_next_invoke_quiescent),
                Arc::clone(&self.cancel_next_invoke_quiescent), Arc::clone(&self.fail_next_invoke_poisoned), Arc::clone(&self.ignore_release),
            );
            let (hello_hooks_cmd, init_nccl_hooks_cmd, fail_init_cmd, hang_init_cmd, prog_inv_cmd, sleep_inv_cmd, enforce_loaded_cmd) = (
                Arc::clone(&self.hello_hooks),
                Arc::clone(&self.init_nccl_hooks),
                Arc::clone(&self.fail_next_init_nccl),
                Arc::clone(&self.hang_next_init_nccl),
                Arc::clone(&self.progress_steps_on_next_invoke),
                Arc::clone(&self.sleep_ms_on_next_invoke),
                Arc::clone(&self.enforce_loaded_on_prepare),
            );
            std::thread::spawn(move || {
                let send_frame = |f: &Frame| serde_json::to_vec(f).ok().is_some_and(|b| seam::write_body(&mut pw_cmd.lock().unwrap(), &b).is_ok());
                let mut worker_leases: BTreeMap<String, Vec<String>> = BTreeMap::new();
                let together = || {
                    let others = together_cmd.lock().unwrap().clone();
                    if let Some(others) = others {
                        others.wait();
                    }
                };
                while let Ok(cmd) = cmd_rx.recv() {
                    let mut operation = String::new();
                    let reply: Option<Frame> = match cmd {
                        WireCommand::Hello => {
                            if hang_hello_cmd.lock().unwrap().remove(&g_cmd) {
                                let mut st = gate_cmd.0.lock().unwrap();
                                while !st.2 { st = gate_cmd.1.wait(st).unwrap(); }
                                break;
                            }
                            let hook = hello_hooks_cmd.lock().unwrap().remove(&g_cmd);
                            if let Some(hook) = hook { hook(); }
                            let active_leases: Vec<String> = worker_leases.values().flatten().cloned().collect::<BTreeSet<_>>().into_iter().collect();
                            Some(Frame { reply: "hello".into(), ok: true, quiescent: true, hello: Hello { gpu_uuid: g_cmd.0.clone(), worker_incarnation: incarnation, active_leases, ..Hello::default() }, ..Frame::default() })
                        }
                        WireCommand::Start(start) => {
                            start_vram_cmd.lock().unwrap().push((g_cmd.clone(), start.gpu_memory_limit));
                            start_ext_vram_cmd.lock().unwrap().push((g_cmd.clone(), incarnation, start.external_vram_cap_bytes));
                            starts_cmd.lock().unwrap().push((g_cmd.clone(), incarnation, start.application, start.package_interface));
                            Some(Frame { reply: "start".into(), ok: true, quiescent: true, ..Frame::default() })
                        }
                        WireCommand::Load(load) => {
                            loads_cmd.lock().unwrap().push((g_cmd.clone(), incarnation, load.construction.clone(), load.store_leases.clone()));
                            if drop_load_cmd.lock().unwrap().remove(&g_cmd) {
                                let _ = pw_cmd.lock().unwrap().shutdown(std::net::Shutdown::Both);
                                break;
                            }
                            together();
                            if refuse_load_cmd.lock().unwrap().remove(&g_cmd) {
                                Some(Frame { reply: "load".into(), ok: false, quiescent: true, code: "load_refused".into(), detail: "injected_load_refusal".into(), ..Frame::default() })
                            } else {
                                worker_leases.entry(load.construction).or_default().extend(load.store_leases);
                                Some(Frame { reply: "load".into(), ok: true, quiescent: true, resident_models: invoke_resident_models.clone(), ..Frame::default() })
                            }
                        }
                        WireCommand::Release(rel) => {
                            releases_cmd.lock().unwrap().push((g_cmd.clone(), rel.constructions.clone()));
                            if !ignore_rel_cmd.lock().unwrap().contains(&g_cmd) {
                                for name in &rel.constructions { worker_leases.remove(name); }
                            }
                            None
                        }
                        WireCommand::PrepareRequest(p) => {
                            if enforce_loaded_cmd.lock().unwrap().contains(&g_cmd) && !worker_leases.contains_key(&p.construction) {
                                Some(Frame { reply: "prepare_request".into(), request_id: p.request_id, ok: false, quiescent: true, code: "unknown_construction".into(), detail: format!("construction {:?} is not loaded", p.construction), ..Frame::default() })
                            } else if refuse_cmd.lock().unwrap().remove(&g_cmd) {
                                Some(Frame { reply: "prepare_request".into(), request_id: p.request_id, ok: false, quiescent: true, code: "prepare_refused".into(), detail: "injected_rank_prepare_refusal".into(), ..Frame::default() })
                            } else {
                                Some(Frame { reply: "prepare_request".into(), request_id: p.request_id, ok: true, quiescent: true, ..Frame::default() })
                            }
                        }
                        WireCommand::MintNcclUniqueId(m) => Some(Frame {
                            event: Some(WireEvent::NcclUniqueIdMinted), reply: "mint_nccl_unique_id".into(), ok: true, quiescent: true,
                            comm_id: m.comm_id, comm_generation: m.comm_generation, gang_gpus: m.gang_gpus,
                            nccl_unique_id_b64: format!("UID-{}-{}", m.comm_id, m.comm_generation),
                            hello: Hello { gpu_uuid: g_cmd.0.clone(), worker_incarnation: incarnation, ..Hello::default() }, ..Frame::default()
                        }),
                        WireCommand::InitNcclComm(i) => {
                            let hook = init_nccl_hooks_cmd.lock().unwrap().remove(&g_cmd);
                            if let Some(hook) = hook { hook(); }
                            if hang_init_cmd.lock().unwrap().remove(&g_cmd) {
                                let mut st = gate_cmd.0.lock().unwrap();
                                while !st.2 { st = gate_cmd.1.wait(st).unwrap(); }
                                break;
                            }
                            let mut set = live_cmd.lock().unwrap();
                            let h = Hello { gpu_uuid: g_cmd.0.clone(), worker_incarnation: incarnation, ..Hello::default() };
                            if let Some((mode, detail)) = fail_init_cmd.lock().unwrap().remove(&g_cmd) {
                                Some(match mode {
                                    None => Frame { reply: "init_nccl_comm".into(), ok: false, quiescent: false, code: "stale_worker_incarnation".into(), detail, ..Frame::default() },
                                    Some(poisoned) => Frame { event: Some(WireEvent::NcclInitFailed), reply: "init_nccl_comm".into(), ok: false, quiescent: !poisoned, code: if poisoned { executor_api::CUDA_CONTEXT_POISONED_CODE } else { "nccl_init_failed" }.into(), poisoned: if poisoned { detail.clone() } else { String::new() }, comm_id: i.comm_id, comm_generation: i.comm_generation, gang_gpus: i.gang_gpus, detail, hello: h, ..Frame::default() },
                                })
                            } else if enforce_two_comm_limit && !set.contains(&i.comm_id) && set.len() >= 2 {
                                Some(Frame { event: Some(WireEvent::NcclInitFailed), reply: "init_nccl_comm".into(), ok: false, quiescent: true, comm_id: i.comm_id, comm_generation: i.comm_generation, gang_gpus: i.gang_gpus, detail: "exceeded 2-communicator per-GPU limit".into(), hello: h, ..Frame::default() })
                            } else {
                                set.insert(i.comm_id);
                                *inits_cmd.lock().unwrap().entry(g_cmd.clone()).or_insert(0) += 1;
                                Some(Frame { event: Some(WireEvent::NcclCommReady), reply: "init_nccl_comm".into(), ok: true, quiescent: true, comm_id: i.comm_id, comm_generation: i.comm_generation, gang_gpus: i.gang_gpus, nccl_comm_bytes: 64 << 20, hello: h, ..Frame::default() })
                            }
                        }
                        WireCommand::Invoke(inv) => {
                            operation.clone_from(&inv.operation);
                            invoke_vram_cmd.lock().unwrap().push((g_cmd.clone(), inv.vram_budget));
                            let (rank, ws) = inv.nccl_bootstrap.as_ref().map_or((0, 1), |b| (b.rank, b.world_size));
                            invokes_cmd.lock().unwrap().push((g_cmd.clone(), rank, ws, inv.nccl_bootstrap.clone()));
                            inv_leases_cmd.lock().unwrap().push((g_cmd.clone(), inv.request_id.clone(), inv.store_leases.clone()));
                            if kill_rank1 && rank == 1 { let _ = pw_cmd.lock().unwrap().shutdown(std::net::Shutdown::Both); break; }
                            if hang_inv_cmd.lock().unwrap().remove(&g_cmd) {
                                // Simulate a truly wedged worker (e.g. stuck in NCCL) that ignores Cancel until killed/closed.
                                let mut st = gate_cmd.0.lock().unwrap();
                                while !st.2 { st = gate_cmd.1.wait(st).unwrap(); }
                                break;
                            }
                            if req_inv_cmd.lock().unwrap().remove(&g_cmd) {
                                let req = serde_json::json!({
                                    "event": "request",
                                    "kind": "model_need",
                                    "seq": 1,
                                    "request_id": inv.request_id,
                                    "manifest": "sha256:model-need-test",
                                });
                                let sent = serde_json::to_vec(&req)
                                    .ok()
                                    .is_some_and(|b| seam::write_body(&mut pw_cmd.lock().unwrap(), &b).is_ok());
                                if !sent {
                                    break;
                                }
                                match ans_rx.recv() {
                                    Ok(ans) if ans.seq == 1 && ans.ok => {}
                                    _ => break,
                                }
                            }
                            together();
                            let short = short_inv_cmd.lock().unwrap().remove(&g_cmd);
                            if fail_inv_p_cmd.lock().unwrap().remove(&g_cmd) {
                                Some(Frame { reply: "invoke".into(), request_id: inv.request_id, ok: false, quiescent: false, poisoned: "injected_cuda_poison".into(), code: "cuda_context_poisoned".into(), detail: "injected_cuda_poison".into(), ..Frame::default() })
                            } else if fail_inv_q_cmd.lock().unwrap().remove(&g_cmd) {
                                Some(Frame { reply: "invoke".into(), request_id: inv.request_id, ok: true, quiescent: true, outcome: Some(Outcome { terminal: "failed".into(), origin: "runtime".into(), code: "runtime_error".into(), message: "injected_invoke_failure".into(), traceback: String::new(), paused_checkpoint: None }), ..Frame::default() })
                            } else if let Some(short) = short {
                                Some(Frame { reply: "invoke".into(), request_id: inv.request_id, ok: true, quiescent: true, ..short })
                            } else if cancel_inv_q_cmd.lock().unwrap().remove(&g_cmd) {
                                Some(Frame { reply: "invoke".into(), request_id: inv.request_id, ok: true, quiescent: true, outcome: Some(Outcome { terminal: "canceled".into(), origin: "request".into(), code: "canceled".into(), message: "canceled cleanly".into(), traceback: String::new(), paused_checkpoint: None }), ..Frame::default() })
                            } else {
                                let width_yield = yield_on_widths
                                    .iter()
                                    .copied()
                                    .find(|&(w, ..)| w == ws);
                                let (ok, term, paused_checkpoint) = if let Some((_, step, total, step_ms_val)) = width_yield {
                                    let gate_key = format!(
                                        "{}#{}",
                                        inv.request_id,
                                        inv.attempt_id.map_or(0, |a| a.0)
                                    );
                                    let rg = req_gates_cmd.lock().unwrap()
                                        .entry(gate_key)
                                        .or_insert_with(|| Arc::new((Mutex::new(RequestGateState::default()), Condvar::new())))
                                        .clone();
                                    let _ = send_frame(&Frame {
                                        event: Some(WireEvent::Progress),
                                        request_id: inv.request_id.clone(),
                                        phase: Some(executor_api::StagePhase::Denoise),
                                        step_ms: Some(step_ms_val),
                                        position: Some(u64::from(step)),
                                        total: Some(u64::from(total)),
                                        ..Frame::default()
                                    });
                                    let mut st = rg.0.lock().unwrap();
                                    while (!st.yielded || defer_yield) && !st.canceled && !st.closed {
                                        st = rg.1.wait(st).unwrap();
                                    }
                                    if st.yielded && !defer_yield {
                                        (true, "paused", (rank == 0).then_some(executor_api::PausedCheckpoint { next_step: step, total_steps: total }))
                                    } else {
                                        (false, "canceled", None)
                                    }
                                } else if let Some((step, total)) = yield_at_step.filter(|_| !inv.resume_checkpoint && (inv.operation.starts_with("run-bg-") || inv.operation.starts_with("bg-"))) {
                                    let rg = req_gates_cmd.lock().unwrap()
                                        .entry(inv.request_id.clone())
                                        .or_insert_with(|| Arc::new((Mutex::new(RequestGateState::default()), Condvar::new())))
                                        .clone();
                                    let _ = send_frame(&Frame {
                                        event: Some(WireEvent::Progress),
                                        request_id: inv.request_id.clone(),
                                        phase: Some(executor_api::StagePhase::Denoise),
                                        step_ms: Some(500.0),
                                        position: Some(u64::from(step)),
                                        total: Some(u64::from(total)),
                                        ..Frame::default()
                                    });
                                    let mut st = rg.0.lock().unwrap();
                                    while !st.yielded && !st.canceled && !st.closed {
                                        st = rg.1.wait(st).unwrap();
                                    }
                                    if st.yielded {
                                        (true, "paused", (rank == 0).then_some(executor_api::PausedCheckpoint { next_step: step, total_steps: total }))
                                    } else {
                                        (false, "canceled", None)
                                    }
                                } else {
                                    let prog_steps = prog_inv_cmd.lock().unwrap().remove(&g_cmd);
                                    let sleep_ms = sleep_inv_cmd.lock().unwrap().remove(&g_cmd);
                                    if let Some((steps, interval_ms)) = prog_steps {
                                        for step in 1..=steps as u64 {
                                            if !send_frame(&Frame {
                                                event: Some(WireEvent::Progress), request_id: inv.request_id.clone(),
                                                // A count that isn't steps keeps a run alive too.
                                                unit: "slices".into(), position: Some(step), total: Some(steps as u64),
                                                ..Frame::default()
                                            }) { break; }
                                            if step < steps as u64 {
                                                std::thread::sleep(Duration::from_millis(interval_ms));
                                            }
                                        }
                                    } else if let Some(ms) = sleep_ms {
                                        std::thread::sleep(Duration::from_millis(ms));
                                    } else if hold_ms > 0 { std::thread::sleep(Duration::from_millis(hold_ms)); }
                                    (true, "succeeded", None)
                                };
                                let result_ref = (ok && term == "succeeded" && rank == 0).then(|| ResultRef { digest: format!("sha256:rank0-{}", inv.operation), length: 42, inline_json: None });
                                Some(Frame { reply: "invoke".into(), request_id: inv.request_id, ok, quiescent: true, outcome: Some(Outcome { terminal: term.into(), origin: String::new(), code: String::new(), message: String::new(), traceback: String::new(), paused_checkpoint }), result_ref, resident_models: invoke_resident_models.clone(), ..Frame::default() })
                            }
                        }
                        _ => None,
                    };
                    if let Some(frame) = reply {
                        if let Some(at) = frame.outcome.as_ref().and_then(|o| o.paused_checkpoint) {
                            let state = format!("mock-step-{}", at.next_step);
                            let mut slab = platform::shm::SharedSlab::create(&format!("state-of-{operation}"), state.len()).unwrap();
                            slab.as_mut_slice().copy_from_slice(state.as_bytes());
                            let mut writer = pw_cmd.lock().unwrap();
                            seam::write_body(&mut writer, &serde_json::to_vec(&frame).unwrap()).unwrap();
                            platform::shm::send_slab_fd(&writer, &slab.seal().unwrap()).unwrap();
                        } else if !send_frame(&frame) {
                            break;
                        }
                    }
                }
            });

            // Out-of-band IPC reader thread (models `gpu-worker/server.rs`).
            std::thread::spawn(move || {
                let mut reader = seam::FrameReader::default();
                let send_frame = |f: &Frame| serde_json::to_vec(f).ok().is_some_and(|b| seam::write_body(&mut peer_write.lock().unwrap(), &b).is_ok());
                while let Ok(Some(raw)) = reader.read_body(&mut peer_read) {
                    let is_answer = serde_json::from_slice::<serde_json::Value>(&raw)
                        .ok()
                        .and_then(|v| v.get("event").and_then(|e| e.as_str()).map(|s| s == "answer"))
                        .unwrap_or(false);
                    if is_answer {
                        if let Ok(ans) = serde_json::from_slice::<Answer>(&raw) {
                            let _ = ans_tx.send(ans);
                            continue;
                        }
                    }
                    let Ok(cmd) = WireCommand::decode(&raw) else { continue };
                    let oob_reply: Option<Frame> = match cmd {
                        WireCommand::AbortNcclComm(a) => {
                            let hook = abort_nccl_hooks.lock().unwrap().remove(&g_clone);
                            if let Some(hook) = hook {
                                hook();
                            }
                            live_comms.lock().unwrap().remove(&a.comm_id);
                            aborts.lock().unwrap().push((g_clone.clone(), a.comm_id, a.comm_generation));
                            Some(Frame { event: Some(WireEvent::NcclCommAborted), reply: "abort_nccl_comm".into(), ok: true, quiescent: true, comm_id: a.comm_id, comm_generation: a.comm_generation, gang_gpus: a.gang_gpus, hello: Hello { gpu_uuid: g_clone.0.clone(), worker_incarnation: incarnation, ..Hello::default() }, ..Frame::default() })
                        }
                        WireCommand::Yield(y) => {
                            yield_cmds_seen.lock().unwrap().push((g_clone.clone(), y.request_id.clone(), y.attempt_id));
                            let mut keys = vec![y.request_id.clone()];
                            if let Some(aid) = y.attempt_id {
                                keys.push(format!("{}#{}", y.request_id, aid.0));
                            }
                            for key in keys {
                                let rg = request_gates.lock().unwrap()
                                    .entry(key)
                                    .or_insert_with(|| Arc::new((Mutex::new(RequestGateState::default()), Condvar::new())))
                                    .clone();
                                rg.0.lock().unwrap().yielded = true;
                                rg.1.notify_all();
                            }
                            None
                        }
                        WireCommand::SetVramCap(svc) => {
                            vram_cap_cmds_seen.lock().unwrap().push((
                                g_clone.clone(),
                                svc.gpu_memory_limit,
                                svc.cap_seq,
                            ));
                            if defer_vram_cap_reply.lock().unwrap().contains(&g_clone) {
                                deferred_vram_caps
                                    .lock()
                                    .unwrap()
                                    .entry(g_clone.clone())
                                    .or_default()
                                    .push((svc.gpu_memory_limit, svc.cap_seq));
                                None
                            } else {
                                let actual = vram_cap_actual_override
                                    .lock()
                                    .unwrap()
                                    .get(&g_clone)
                                    .copied()
                                    .unwrap_or(svc.gpu_memory_limit);
                                Some(Frame {
                                    event: Some(WireEvent::VramCapApplied),
                                    ok: true,
                                    vram_cap_bytes: svc.gpu_memory_limit,
                                    actual_vram_bytes: actual,
                                    cap_seq: svc.cap_seq,
                                    hello: Hello {
                                        gpu_uuid: g_clone.0.clone(),
                                        worker_incarnation: incarnation,
                                        ..Hello::default()
                                    },
                                    ..Frame::default()
                                })
                            }
                        }
                        WireCommand::Cancel(c) => {
                            gate.0.lock().unwrap().1 = true;
                            gate.1.notify_all();
                            let prefix = format!("{}#", c.request_id);
                            let gates: Vec<_> = request_gates
                                .lock()
                                .unwrap()
                                .iter()
                                .filter(|(k, _)| *k == &c.request_id || k.starts_with(&prefix))
                                .map(|(_, rg)| Arc::clone(rg))
                                .collect();
                            for rg in gates {
                                rg.0.lock().unwrap().canceled = true;
                                rg.1.notify_all();
                            }
                            if let Some(pending) =
                                deferred_vram_caps.lock().unwrap().remove(&g_clone)
                            {
                                let actual_override =
                                    vram_cap_actual_override.lock().unwrap().get(&g_clone).copied();
                                for (limit, seq) in pending {
                                    let _ = send_frame(&Frame {
                                        event: Some(WireEvent::VramCapApplied),
                                        ok: true,
                                        vram_cap_bytes: limit,
                                        actual_vram_bytes: actual_override.unwrap_or(limit),
                                        cap_seq: seq,
                                        hello: Hello {
                                            gpu_uuid: g_clone.0.clone(),
                                            worker_incarnation: incarnation,
                                            ..Hello::default()
                                        },
                                        ..Frame::default()
                                    });
                                }
                            }
                            None
                        }
                        other => {
                            if let Some(inv) = match &other { WireCommand::Invoke(inv) if inv.resume_checkpoint => Some(inv), _ => None } {
                                let state = platform::shm::recv_slab_fd(&peer_read).expect("a resumed call's state comes with it");
                                let width = inv.nccl_bootstrap.as_ref().map_or(1, |b| b.world_size);
                                resumed_with.lock().unwrap().push((g_clone.clone(), inv.request_id.clone(), width, state.as_slice().to_vec()));
                            }
                            if cmd_tx.send(other).is_err() { break; }
                            None
                        }
                    };
                    if let Some(frame) = oob_reply {
                        if !send_frame(&frame) { break; }
                    }
                }
                gate.0.lock().unwrap().2 = true;
                gate.1.notify_all();
                for rg in request_gates.lock().unwrap().values() {
                    rg.0.lock().unwrap().closed = true;
                    rg.1.notify_all();
                }
            });

            let reap_hook = self.reap_hooks.lock().unwrap().remove(&(gpu.clone(), incarnation));
            let mock_exit_thread = self.exit_threads.lock().unwrap().remove(&(gpu.clone(), incarnation));
            let birth = self.births.lock().unwrap().remove(&(gpu.clone(), incarnation));
            Ok(Some(SpawnedWorker {
                hello, read_stream: engine_stream, writer,
                pid: birth.as_ref().map(|b| b.pid).or(Some(10_000 + ordinal * 100 + incarnation as u32)),
                birth, root_path: PathBuf::new(), executor: None, exact: None, reap_hook, mock_exit_thread, mock_exit_evidence: None,
            }))
        }
    }

    /// `name` is what the fake worker knows the job by (`Invoke::operation`).
    fn make_gang_payload(name: &str, model: &str) -> Box<GangInvokePayload> {
        Box::new(GangInvokePayload {
            construction: model.into(),
            start_template: Start::default(),
            load_template: Some(Load {
                construction: model.into(),
                tensorfs: None,
                actor: String::new(),
                devices: "0".into(),
                models: vec![],
                attention_pin: String::new(),
                store_leases: vec![],
            }),
            load_lease_digests: BTreeSet::new(),
            invoke_extra_digests: BTreeSet::new(),
            tenants: Default::default(),
            load_only: false,
            prepare: PrepareRequest {
                request_id: String::new(),
                construction: model.into(),
                entrypoint: "generate".into(),
                payload: executor_api::Json(serde_json::json!({})),
                attention_kernel: String::new(),
                bits: 0,
                input_metadata: BTreeMap::new(),
                project_scope: None,
            },
            invoke_template: Invoke {
                tensorfs: None,
                max_output_bytes: 1 << 20,
                request_id: String::new(),
                construction: model.into(),
                entrypoint: "generate".into(),
                spool: PathBuf::from("/tmp/mock-spool"),
                deadline_s: None,
                attention_kernel: String::new(),
                attention_capture: String::new(),
                bits: 0,
                inputs: BTreeMap::new(),
                trees: BTreeMap::new(),
                sources: BTreeMap::new(),
                strengths: BTreeMap::new(),
                unbound: BTreeMap::new(),
                weights: BTreeMap::new(),
                destination: String::new(),
                actor: String::new(),
                operation: name.into(),
                family: String::new(),
                display_limit: vec![],
                scratch: None,
                store: None,
                target_devices: vec![],
                project_scope: None,
                attempt_id: None,
                scope_id: None,
                worker_incarnation: 0,
                gpus: vec![],
                group_generation: 0,
                vram_budget: None,
                host_ram_credit_bytes: None,
                nccl_bootstrap: None,
                store_leases: vec![],
                resume_checkpoint: false,
            },
            slab_lease: None,
            on_progress: None,
            on_request: None,
            on_liveness: None,
            liveness_override: None,
        })
    }

    #[test]
    fn permanent_workers_boot_with_uuid_seal_and_fail_closed_on_hello_mismatch() {
        let spawner = MockSpawner::new();
        // GPU 1 returns mismatched UUID; GPU 2 returns stale worker_incarnation (99 != 1).
        spawner.behaviors.lock().unwrap().insert(gpu_id(1), MockWorkerBehavior { override_uuid: Some("GPU-WRONG-UUID".into()), ..Default::default() });
        spawner.behaviors.lock().unwrap().insert(gpu_id(2), MockWorkerBehavior { override_incarnation: Some(99), ..Default::default() });
        let gpus: Vec<GpuDeviceInfo> = (0..3)
            .map(|i| GpuDeviceInfo {
                gpu: gpu_id(i),
                ordinal: i,
                total_vram_bytes: 80 * GIB,
            })
            .collect();
        let budget = Arc::new(HostRamBudget::new(128 * GIB));
        let sched = NodeScheduler::boot(gpus, PairwiseTopology::NvSwitchFull, budget, spawner.clone())
            .expect("boot scheduler");

        assert!(wait_until(Duration::from_secs(3), || {
            spawner.spawns.lock().unwrap().len() == 3
                && sched
                    .gpu_occupancy()
                    .first()
                    .is_some_and(|o| !o.out_of_service && o.worker_incarnation == 1)
        }));

        // Verify all 3 spawns imposed canonical GPU UUID + multi-GPU NCCL_NVLS_ENABLE=0 + NCCL_*=0.
        let spawns = spawner.spawns.lock().unwrap();
        for s in spawns.iter() {
            assert!(s.multi_gpu);
            assert_eq!(s.incarnation, 1);
            assert_eq!(
                s.sealed_env.get("CUDA_VISIBLE_DEVICES").map(String::as_str),
                Some(s.gpu.as_str())
            );
            assert_eq!(
                s.sealed_env.get("CUDA_DEVICE_ORDER").map(String::as_str),
                Some("PCI_BUS_ID")
            );
            assert_eq!(
                s.sealed_env.get("NCCL_GRAPH_REGISTER").map(String::as_str),
                Some("0")
            );
            assert_eq!(
                s.sealed_env.get("NCCL_LOCAL_REGISTER").map(String::as_str),
                Some("0")
            );
            assert_eq!(
                s.sealed_env.get("NCCL_RUNTIME_CONNECT").map(String::as_str),
                Some("0")
            );
            assert_eq!(
                s.sealed_env.get("NCCL_NVLS_ENABLE").map(String::as_str),
                Some("0")
            );
        }
        drop(spawns);

        // GPU 0 passed Hello verification (in service); GPUs 1 & 2 failed closed (out of service!).
        assert!(wait_until(Duration::from_secs(2), || {
            let occ = sched.gpu_occupancy();
            !occ[0].out_of_service && occ[1].out_of_service && occ[2].out_of_service
        }));
        sched.stop();
        assert!(sched.is_joined());
    }

    #[test]
    fn concurrent_gang_init_dispatch_follower_quiescence_and_nonzero_rank_fault_isolation() {
        let spawner = MockSpawner::new();
        let gpus: Vec<GpuDeviceInfo> = (0..4)
            .map(|i| GpuDeviceInfo {
                gpu: gpu_id(i),
                ordinal: i,
                total_vram_bytes: 80 * GIB,
            })
            .collect();
        let budget = Arc::new(HostRamBudget::new(256 * GIB));
        let sched = NodeScheduler::boot(gpus, PairwiseTopology::NvSwitchFull, budget, spawner.clone())
            .expect("boot 4-gpu scheduler");

        assert!(wait_until(Duration::from_secs(3), || {
            sched.gpu_occupancy().iter().all(|o| !o.out_of_service)
        }));

        // 1. Happy-path 2-GPU gang on GPUs [0, 1]: MintNcclUniqueId -> concurrent InitNcclComm ->
        //    concurrent DispatchGangRank -> rank 0 returns result_ref, rank 1 returns quiescent None.
        let (tx1, rx1) = mpsc::channel();
        let spec1 = JobSpec {
            id: JobId(1),
            priority: Priority::Normal,
            model_key: "minimax-h3".into(),
            allowed_widths: vec![2],
            is_gang_capable: true,
            preferred_gpus: vec![gpu_id(0), gpu_id(1)],
            per_rank_vram_bytes: 8 * GIB,
            per_rank_host_ram_bytes: 4 * GIB,
            ..JobSpec::default()
        };
        sched.submit_job(
            spec1,
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: make_gang_payload("req-gang-ok", "minimax-h3"),
                reply: tx1,
            },
        );
        let rank0_reply = rx1
            .recv_timeout(Duration::from_secs(5))
            .expect("gang 1 reply")
            .expect("gang 1 succeeded");
        assert!(rank0_reply.ok);
        assert_eq!(
            rank0_reply.result_ref.as_ref().map(|r| r.digest.as_str()),
            Some("sha256:rank0-req-gang-ok")
        );
        // Both GPUs 0 and 1 initialized NCCL comm and executed Invoke with distinct ranks 0 and 1.
        assert_eq!(spawner.inits_seen.lock().unwrap().get(&gpu_id(0)), Some(&1));
        assert_eq!(spawner.inits_seen.lock().unwrap().get(&gpu_id(1)), Some(&1));
        let invokes = spawner.invokes_seen.lock().unwrap().clone();
        assert_eq!(invokes.len(), 2);
        assert!(invokes.iter().any(|(g, r, ws, b)| {
            *g == gpu_id(0) && *r == 0 && *ws == 2 && b.as_ref().is_some_and(|b| b.rank == 0 && b.ordered_physical_ranks == vec![0, 1])
        }));
        assert!(invokes.iter().any(|(g, r, ws, b)| {
            *g == gpu_id(1) && *r == 1 && *ws == 2 && b.as_ref().is_some_and(|b| b.rank == 1 && b.ordered_physical_ranks == vec![0, 1])
        }));

        // 2. Nonzero-rank death on gang [0, 1] while disjoint gang [2, 3] runs concurrently:
        //    rank 1 (GPU-1) EOFs mid-invoke -> AbortNcclComm sent to surviving GPU-0, GPU-1 respawns
        //    at incarnation 2, and disjoint gang [2, 3] completes cleanly!
        spawner.behaviors.lock().unwrap().insert(gpu_id(0), MockWorkerBehavior { hold_before_reply_ms: 80, ..Default::default() });
        spawner.behaviors.lock().unwrap().insert(gpu_id(1), MockWorkerBehavior { kill_rank1_on_invoke: true, ..Default::default() });
        // Note: GPU-1 already ran its live worker with `kill_rank1_on_invoke = false`, so drop its
        // peer stream to simulate sudden death on the next gang after respawning with the fault flag!
        // Instead, trigger death cleanly by configuring GPU-3 healthy and injecting fault on GPU-1
        // via a fresh respawn, OR shutting down GPU-1's stream while gang [0, 1] is in flight:
        let (tx_healthy, rx_healthy) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(2),
                priority: Priority::Normal,
                model_key: "minimax-h3".into(),
                allowed_widths: vec![2],
                is_gang_capable: true,
                preferred_gpus: vec![gpu_id(2), gpu_id(3)],
                per_rank_vram_bytes: 8 * GIB,
                per_rank_host_ram_bytes: 4 * GIB,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: make_gang_payload("req-disjoint-ok", "minimax-h3"),
                reply: tx_healthy,
            },
        );
        // Kill GPU-1 mid-flight right after submitting a gang on [0, 1] (or kill GPU-1 right now to
        // verify peer AbortNcclComm on GPU-0 + respawn at incarnation 2 while [2, 3] completes!).
        let _ = spawner
            .peer_streams
            .lock()
            .unwrap()
            .get(&(gpu_id(1), 1))
            .unwrap()
            .lock()
            .unwrap()
            .shutdown(std::net::Shutdown::Both);

        // Disjoint healthy gang on GPUs [2, 3] MUST complete cleanly!
        let healthy_reply = rx_healthy
            .recv_timeout(Duration::from_secs(5))
            .expect("disjoint gang reply")
            .expect("disjoint gang succeeded");
        assert!(healthy_reply.ok);
        assert_eq!(
            healthy_reply.result_ref.as_ref().map(|r| r.digest.as_str()),
            Some("sha256:rank0-req-disjoint-ok")
        );

        // Surviving peer GPU-0 MUST have received AbortNcclComm for comm 1, and GPU-1 MUST respawn
        // with monotonic incarnation == 2!
        assert!(wait_until(Duration::from_secs(3), || {
            spawner
                .aborts
                .lock()
                .unwrap()
                .iter()
                .any(|(g, cid, _)| *g == gpu_id(0) && *cid == 1)
                && sched
                    .gpu_occupancy()
                    .get(1)
                    .is_some_and(|o| !o.out_of_service && o.worker_incarnation == 2)
        }));

        // 3. Mid-invoke nonzero-rank death on gang [0, 1] (GPU-1 incarnation 2 kills itself during
        //    Invoke!) while disjoint gang [2, 3] runs concurrently: gang [0, 1] fails cleanly with
        //    AbortNcclComm sent to surviving GPU-0, GPU-1 respawns at incarnation 3, and gang [2, 3]
        //    completes with rank-0 result!
        let (tx_die, rx_die) = mpsc::channel();
        let (tx_ok3, rx_ok3) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(3),
                priority: Priority::Normal,
                model_key: "minimax-h3".into(),
                allowed_widths: vec![2],
                is_gang_capable: true,
                preferred_gpus: vec![gpu_id(0), gpu_id(1)],
                per_rank_vram_bytes: 8 * GIB,
                per_rank_host_ram_bytes: 4 * GIB,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: make_gang_payload("req-mid-invoke-die", "minimax-h3"),
                reply: tx_die,
            },
        );
        sched.submit_job(
            JobSpec {
                id: JobId(4),
                priority: Priority::Normal,
                model_key: "minimax-h3".into(),
                allowed_widths: vec![2],
                is_gang_capable: true,
                preferred_gpus: vec![gpu_id(2), gpu_id(3)],
                per_rank_vram_bytes: 8 * GIB,
                per_rank_host_ram_bytes: 4 * GIB,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: make_gang_payload("req-disjoint-ok-2", "minimax-h3"),
                reply: tx_ok3,
            },
        );
        let die_res = rx_die
            .recv_timeout(Duration::from_secs(5))
            .expect("dying gang reply");
        assert!(die_res.is_err(), "mid-invoke nonzero-rank death must fail the affected gang");
        let ok3_res = rx_ok3
            .recv_timeout(Duration::from_secs(5))
            .expect("disjoint gang 2 reply")
            .expect("disjoint gang 2 succeeded");
        assert!(ok3_res.ok);
        assert_eq!(
            ok3_res.result_ref.as_ref().map(|r| r.digest.as_str()),
            Some("sha256:rank0-req-disjoint-ok-2")
        );
        assert!(wait_until(Duration::from_secs(3), || {
            sched
                .gpu_occupancy()
                .get(1)
                .is_some_and(|o| !o.out_of_service && o.worker_incarnation == 3)
        }));
        sched.stop();
    }

    #[test]
    fn unsolicited_residency_report_updates_live_gpu_status_overlays() {
        let spawner = MockSpawner::new();
        let gpus = vec![
            GpuDeviceInfo {
                gpu: gpu_id(0),
                ordinal: 0,
                total_vram_bytes: 80 * GIB,
            },
            GpuDeviceInfo {
                gpu: gpu_id(1),
                ordinal: 1,
                total_vram_bytes: 80 * GIB,
            },
        ];
        let budget = Arc::new(HostRamBudget::new(128 * GIB));
        let sched = NodeScheduler::boot(gpus, PairwiseTopology::NvSwitchFull, budget, spawner.clone())
            .expect("boot scheduler");
        assert!(wait_until(Duration::from_secs(3), || {
            sched.gpu_occupancy().iter().all(|o| !o.out_of_service)
        }));

        // Push unsolicited ResidencyReport straight over GPU-0's permanent worker socket.
        spawner.push_unsolicited_residency(
            &gpu_id(0),
            1,
            GpuResidency {
                gpu: gpu_id(0),
                local_ordinal: 0,
                worker_incarnation: 1,
                nvml_free_bytes: 42 * GIB,
                varena_reclaimable_bytes: 14 * GIB,
                varena_pinned_bytes: 20 * GIB,
                nccl_comm_bytes: 64 << 20,
                host_ram_used_bytes: 8 * GIB,
                resident_models: vec![ResidentModel {
                    construction: "gpu-flux2".into(),
                    gpu: 0,
                    tier: ResidencyTier::Gpu,
                    ..Default::default()
                }],
                ..Default::default()
            },
        );

        // Lock-free gpu_status_overlays() must reflect the live ResidencyReport immediately!
        assert!(wait_until(Duration::from_secs(2), || {
            sched
                .gpu_status_overlays()
                .get(&gpu_id(0))
                .is_some_and(|o| {
                    o.nvml_free_bytes == 42 * GIB
                        && o.varena_reclaimable_bytes == 14 * GIB
                        && o.varena_pinned_bytes == 20 * GIB
                        && o.nccl_comm_bytes == (64 << 20)
                        && o.warm_models == vec!["gpu-flux2".to_owned()]
                })
        }));

        // Verify exclusive lease marks GPU busy and releases back to healthy on Drop!
        let (tx, rx) = mpsc::channel();
        static NEXT_ID: AtomicU64 = AtomicU64::new(100);
        let jid = JobId(NEXT_ID.fetch_add(1, Ordering::Relaxed));
        sched.submit_job(
            JobSpec {
                id: jid,
                priority: Priority::Interactive,
                model_key: "qwen4".into(),
                allowed_widths: vec![1],
                preferred_gpus: vec![gpu_id(1)],
                per_rank_vram_bytes: 16 * GIB,
                per_rank_host_ram_bytes: 8 * GIB,
                ..JobSpec::default()
            },
            JobMeta {
                root_key: Some(RootKey::unscoped(7)),
                run_key: Some(RunKey::unscoped("run-7")),
                parent_run_key: None,
                ..Default::default()
            },
            JobAction::ExclusiveLease { reply: tx },
        );
        let lease = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("lease recv")
            .expect("lease ok");
        assert_eq!(lease.gpu, gpu_id(1));
        assert_eq!(lease.ordinal, 1);
        assert!(wait_until(Duration::from_secs(2), || {
            sched
                .gpu_occupancy()
                .get(1)
                .is_some_and(|o| o.busy && o.root_key == Some(RootKey::unscoped(7)))
        }));
        drop(lease);
        assert!(wait_until(Duration::from_secs(2), || {
            sched.gpu_occupancy().get(1).is_some_and(|o| !o.busy)
        }));
        sched.stop();
    }

    #[test]
    fn unified_yield_pause_resume_on_same_permanent_worker_and_2gpu_gang_shrink_e2e() {
        // Owner decision (2026-12-23, cr-497): unified step-boundary yield exits Invoke cleanly,
        // freeing the permanent worker for Interactive work on the SAME worker (zero standalone
        // borrower needed), and supports shrinking/pausing multi-GPU gangs seamlessly.
        let spool_dir = tempfile::tempdir().expect("spool tempdir");

        // Part A: 1-GPU Normal pauses ([0] -> []) for Interactive on the SAME permanent worker -> resumes ([] -> [0]).
        let spawner = MockSpawner::new();
        spawner.behaviors.lock().unwrap().insert(gpu_id(0), MockWorkerBehavior { yield_at_step: Some((3, 20)), ..Default::default() });
        let gpus = vec![GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 48 * GIB }];
        let sched = NodeScheduler::boot(gpus, PairwiseTopology::SingleGpu, Arc::new(HostRamBudget::new(64 * GIB)), spawner.clone()).expect("boot");
        assert!(wait_until(Duration::from_secs(3), || sched.gpu_occupancy().iter().all(|o| !o.out_of_service)));

        let records: Arc<Mutex<Vec<PreemptionLogRecord>>> = Arc::new(Mutex::new(Vec::new()));
        let rec_hook = Arc::clone(&records);
        sched.set_preemption_event_hook(Arc::new(move |r| rec_hook.lock().unwrap().push(r.clone())));

        let (tx_bg, rx_bg) = mpsc::channel();
        let mut bg_payload = make_gang_payload("run-bg-video", "minimax-h3");
        bg_payload.invoke_template.spool = spool_dir.path().to_path_buf();
        let bg = sched.submit_job(
            JobSpec {
                id: JobId(1), priority: Priority::Normal, model_key: "minimax-h3".into(),
                allowed_widths: vec![1], is_gang_capable: false, total_steps: Some(20),
                per_rank_vram_bytes: 16 * GIB, per_rank_host_ram_bytes: 32 * GIB, per_rank_host_ram_credit_bytes: 64 * GIB,
                ..JobSpec::default()
            },
            JobMeta { run_key: Some(RunKey::unscoped("run-bg-video")), ..Default::default() },
            JobAction::GangInvoke { payload: bg_payload, reply: tx_bg },
        );
        assert!(wait_until(Duration::from_secs(3), || sched.gpu_status_overlays().get(&gpu_id(0)).is_some_and(|o| o.tier2_yield_eta_ms.is_some())));

        // Interactive GangInvoke executes directly on GPU 0's permanent worker after Normal yields!
        let (tx_int, rx_int) = mpsc::channel();
        sched.submit_job(
            JobSpec { id: JobId(2), priority: Priority::Interactive, model_key: "qwen4".into(), allowed_widths: vec![1], per_rank_vram_bytes: 12 * GIB, per_rank_host_ram_bytes: 16 * GIB, ..JobSpec::default() },
            JobMeta { run_key: Some(RunKey::unscoped("run-int-1")), ..Default::default() },
            JobAction::GangInvoke { payload: make_gang_payload("run-int-1", "qwen4"), reply: tx_int },
        );
        let int_frame = rx_int.recv_timeout(Duration::from_secs(5)).expect("high reply").expect("high ok");
        assert_eq!(int_frame.result_ref.as_ref().map(|r| r.digest.as_str()), Some("sha256:rank0-run-int-1"));
        let bg_frame = rx_bg.recv_timeout(Duration::from_secs(5)).expect("bg reply").expect("bg ok");
        assert_eq!(bg_frame.result_ref.as_ref().map(|r| r.digest.as_str()), Some("sha256:rank0-run-bg-video"));
        assert!(wait_until(Duration::from_secs(3), || !bg.yield_flag.load(Ordering::Acquire) && records.lock().unwrap().len() >= 3));

        // Verify Yield command was sent to GPU 0 with fenced `attempt_id`, and the job went on from the state it paused with.
        assert_eq!(
            spawner.yield_cmds_seen.lock().unwrap().as_slice(),
            &[(gpu_id(0), "job-1".to_owned(), Some(executor_api::AttemptId(1)))]
        );
        // The resumed job is asked for by the id it was paused by.
        assert_eq!(spawner.invoke_leases_seen.lock().unwrap().iter().map(|(_, id, _)| id.clone()).collect::<Vec<_>>(), ["job-1", "job-2", "job-1"]);
        assert_eq!(*spawner.resumed_with.lock().unwrap(), [(gpu_id(0), "job-1".to_owned(), 1, b"mock-step-3".to_vec())]);

        let log = records.lock().unwrap().clone();
        let kinds: Vec<&str> = log.iter().map(|r| r.event).collect();
        assert_eq!(kinds, vec!["job_paused", "job_released", "job_resumed"]);
        let ts: Vec<jiff::Timestamp> = log.iter().map(|r| {
            assert_eq!((r.run_id.as_str(), r.job_id, &r.gpu, r.next_step, r.total_steps), ("run-bg-video", JobId(1), &gpu_id(0), 3, 20));
            r.timestamp_utc.parse::<jiff::Timestamp>().expect("valid UTC timestamp")
        }).collect();
        assert!(ts[0] <= ts[1] && ts[1] <= ts[2]);
        sched.stop();

        // Part B: 2-GPU Normal gang ([0, 1]) yields for 1-GPU Interactive -> shrinks to 1 GPU ([0]) with checkpoint while Interactive runs on GPU 1!
        let sp2 = MockSpawner::new();
        for i in 0..2 { sp2.behaviors.lock().unwrap().insert(gpu_id(i), MockWorkerBehavior { yield_at_step: Some((4, 20)), ..Default::default() }); }
        let g2 = (0..2).map(|i| GpuDeviceInfo { gpu: gpu_id(i), ordinal: i, total_vram_bytes: 48 * GIB }).collect();
        let sched2 = NodeScheduler::boot(g2, PairwiseTopology::NvSwitchFull, Arc::new(HostRamBudget::new(128 * GIB)), sp2.clone()).expect("boot 2-gpu");
        assert!(wait_until(Duration::from_secs(3), || sched2.gpu_occupancy().iter().all(|o| !o.out_of_service)));
        let (tx_g2, rx_g2) = mpsc::channel();
        let mut g2_payload = make_gang_payload("bg-2gpu", "minimax-h3");
        g2_payload.invoke_template.spool = spool_dir.path().to_path_buf();
        sched2.submit_job(
            JobSpec {
                id: JobId(10), priority: Priority::Normal, model_key: "minimax-h3".into(),
                allowed_widths: vec![1, 2], is_gang_capable: true, total_steps: Some(20),
                per_rank_vram_bytes: 16 * GIB, per_rank_host_ram_bytes: 8 * GIB, per_rank_host_ram_credit_bytes: 32 * GIB,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::GangInvoke { payload: g2_payload, reply: tx_g2 },
        );
        assert!(wait_until(Duration::from_secs(3), || {
            let ov = sched2.gpu_status_overlays();
            ov.get(&gpu_id(0)).is_some_and(|o| o.tier2_yield_eta_ms.is_some())
                && ov.get(&gpu_id(1)).is_some_and(|o| o.tier2_yield_eta_ms.is_some())
        }));

        // Hold Interactive on GPU 1 via ExclusiveLease so Normal shrinks to 1 GPU on GPU 0 and completes concurrently!
        let (tx_i2, rx_i2) = mpsc::channel();
        sched2.submit_job(
            JobSpec { id: JobId(20), priority: Priority::Interactive, model_key: "qwen4".into(), allowed_widths: vec![1], per_rank_vram_bytes: 8 * GIB, per_rank_host_ram_bytes: 4 * GIB, ..JobSpec::default() },
            JobMeta::default(),
            JobAction::ExclusiveLease { reply: tx_i2 },
        );
        let l2 = rx_i2.recv_timeout(Duration::from_secs(5)).expect("high lease").expect("lease ok");
        assert_eq!(l2.gpu, gpu_id(1), "Interactive should reclaim non-rank-0 GPU 1 while Normal keeps rank 0");
        let bg2_frame = rx_g2.recv_timeout(Duration::from_secs(5)).expect("shrunk gang finished").expect("bg2 ok");
        assert_eq!(bg2_frame.result_ref.as_ref().map(|r| r.digest.as_str()), Some("sha256:rank0-bg-2gpu"));
        // Yield was sent ONLY to rank 0 (GPU 0) with fenced `attempt_id`, and it went on from its state with width 1 on GPU 0.
        assert_eq!(
            sp2.yield_cmds_seen.lock().unwrap().as_slice(),
            &[(gpu_id(0), "job-10".to_owned(), Some(executor_api::AttemptId(1)))]
        );
        assert_eq!(*sp2.resumed_with.lock().unwrap(), [(gpu_id(0), "job-10".to_owned(), 1, b"mock-step-4".to_vec())]);
        l2.finish(true, "");
        sched2.stop();
    }

    /// A worker may go right after it said that its call paused, and its end is heard first.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_pause_heard_after_its_workers_end_tells_its_caller_and_keeps_no_state() {
        let spawner = MockSpawner::new();
        spawner.behaviors.lock().unwrap().insert(gpu_id(0), MockWorkerBehavior { yield_at_step: Some((2, 20)), ..Default::default() });
        let gpus = vec![GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 48 * GIB }];
        let sched = NodeScheduler::boot(gpus, PairwiseTopology::SingleGpu, Arc::new(HostRamBudget::new(64 * GIB)), spawner.clone()).expect("boot");
        assert!(wait_until(Duration::from_secs(3), || sched.gpu_occupancy().iter().all(|o| !o.out_of_service)));
        let (tx, ended) = mpsc::channel();
        sched.submit_job(
            JobSpec { id: JobId(1), priority: Priority::Normal, model_key: "minimax-h3".into(), allowed_widths: vec![1], total_steps: Some(20), per_rank_vram_bytes: 8 * GIB, per_rank_host_ram_bytes: 4 * GIB, ..JobSpec::default() },
            JobMeta::default(),
            JobAction::GangInvoke { payload: make_gang_payload("bg-paused-late", "minimax-h3"), reply: tx },
        );
        assert!(wait_until(Duration::from_secs(3), || sched.gpu_status_overlays().get(&gpu_id(0)).is_some_and(|o| o.tier2_yield_eta_ms.is_some())));
        let incarnation = spawner.incarnations.lock().unwrap()[&gpu_id(0)];
        sched.inbox.send(InboxMsg::WorkerClosed { gpu: gpu_id(0), incarnation, reason: "gone".into() }).unwrap();
        ended.recv_timeout(Duration::from_secs(5)).expect("its worker's end is told").expect_err("it ended with its worker");
        let states = || std::fs::read_dir("/proc/self/fd").unwrap().flatten().filter(|fd| {
            std::fs::read_link(fd.path()).is_ok_and(|to| to.to_string_lossy().contains("state-of-bg-paused-late"))
        }).count();
        let state = platform::shm::SharedSlab::create("state-of-bg-paused-late", 4096).unwrap().seal().unwrap();
        assert_eq!(states(), 1);
        let (tx, goes_on) = mpsc::channel();
        let resume_action = JobAction::GangInvoke { payload: make_gang_payload("bg-paused-late", "minimax-h3"), reply: tx };
        sched.inbox.send(InboxMsg::JobPaused { job_id: JobId(1), gpu: gpu_id(0), state, next_step: 2, total_steps: 20, resume_action, waits: None }).unwrap();
        let told = goes_on.recv_timeout(Duration::from_secs(5)).expect("its caller waits for nothing").expect_err("nothing goes on");
        assert!(told.to_string().contains("its GPU worker ended as it paused"), "{told}");
        assert!(wait_until(Duration::from_secs(2), || states() == 0), "its state is freed");
        sched.stop();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_paused_jobs_state_goes_once_its_worker_has_it() {
        let spawner = MockSpawner::new();
        spawner.behaviors.lock().unwrap().insert(gpu_id(0), MockWorkerBehavior { yield_at_step: Some((2, 20)), ..Default::default() });
        let gpus = vec![GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 48 * GIB }];
        let sched = NodeScheduler::boot(gpus, PairwiseTopology::SingleGpu, Arc::new(HostRamBudget::new(64 * GIB)), spawner.clone()).expect("boot");
        let job = |id, priority| JobSpec { id: JobId(id), priority, model_key: "minimax-h3".into(), allowed_widths: vec![1], total_steps: Some(20), per_rank_vram_bytes: 8 * GIB, per_rank_host_ram_bytes: 4 * GIB, ..JobSpec::default() };
        let (tx, ended) = mpsc::channel();
        sched.submit_job(job(1, Priority::Normal), JobMeta::default(), JobAction::GangInvoke { payload: make_gang_payload("bg-goes-on", "minimax-h3"), reply: tx });
        assert!(wait_until(Duration::from_secs(3), || sched.gpu_status_overlays().get(&gpu_id(0)).is_some_and(|o| o.tier2_yield_eta_ms.is_some())));
        let (tx, urgent) = mpsc::channel();
        sched.submit_job(job(2, Priority::Interactive), JobMeta::default(), JobAction::ExclusiveLease { reply: tx });
        let urgent = urgent.recv_timeout(Duration::from_secs(5)).expect("urgent lease").expect("lease ok");
        let states = || std::fs::read_dir("/proc/self/fd").unwrap().flatten().filter(|fd| {
            std::fs::read_link(fd.path()).is_ok_and(|to| to.to_string_lossy().contains("state-of-bg-goes-on"))
        }).count();
        assert!(wait_until(Duration::from_secs(2), || states() == 1), "the engine alone holds it");

        // Its worker can't end the call while this is held.
        let going = spawner.progress_steps_on_next_invoke.lock().unwrap();
        urgent.finish(true, "");
        assert!(wait_until(Duration::from_secs(3), || !spawner.resumed_with.lock().unwrap().is_empty()));
        assert!(wait_until(Duration::from_secs(2), || states() == 0), "the engine keeps it while the job goes on");
        assert!(ended.try_recv().is_err());
        drop(going);
        assert!(ended.recv_timeout(Duration::from_secs(5)).expect("it ends").expect("well").ok);
        sched.stop();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_paused_jobs_state_is_never_a_file_and_goes_with_the_job() {
        let dir = tempfile::tempdir().expect("tempdir");
        let left_behind = dir.path().join("step-checkpoints");
        std::fs::create_dir(&left_behind).unwrap();
        std::fs::write(left_behind.join("job-7.bin"), "an earlier build's").unwrap();
        let in_temp = std::env::temp_dir().join(format!("cozy-sched-ckpt-{}-1", std::process::id()));
        std::fs::create_dir_all(&in_temp).unwrap();
        let wal = dir.path().join(crate::scheduler::SCHEDULER_WAL_FILE);
        let spawner = MockSpawner::new();
        spawner.behaviors.lock().unwrap().insert(gpu_id(0), MockWorkerBehavior { yield_at_step: Some((2, 20)), ..Default::default() });
        let gpus = vec![GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 48 * GIB }];
        let sched = NodeScheduler::boot_with_wal(gpus, PairwiseTopology::SingleGpu, Arc::new(HostRamBudget::new(64 * GIB)), spawner.clone(), Some(wal), false).expect("boot");
        assert!(wait_until(Duration::from_secs(3), || sched.gpu_occupancy().iter().all(|o| !o.out_of_service)));

        let (tx_bg, rx_bg) = mpsc::channel();
        let mut bg_payload = make_gang_payload("bg-cancel-paused", "minimax-h3");
        bg_payload.invoke_template.spool = dir.path().join("spool");
        sched.submit_job(
            JobSpec { id: JobId(1), priority: Priority::Normal, model_key: "minimax-h3".into(), allowed_widths: vec![1], total_steps: Some(20), per_rank_vram_bytes: 8 * GIB, per_rank_host_ram_bytes: 4 * GIB, ..JobSpec::default() },
            JobMeta::default(),
            JobAction::GangInvoke { payload: bg_payload, reply: tx_bg },
        );
        assert!(wait_until(Duration::from_secs(3), || sched.gpu_status_overlays().get(&gpu_id(0)).is_some_and(|o| o.tier2_yield_eta_ms.is_some())));

        // Hold GPU 0 with a Interactive ExclusiveLease so Normal stays Paused while we cancel it!
        let (tx_hi, rx_hi) = mpsc::channel();
        sched.submit_job(
            JobSpec { id: JobId(2), priority: Priority::Interactive, model_key: "qwen4".into(), allowed_widths: vec![1], per_rank_vram_bytes: 8 * GIB, per_rank_host_ram_bytes: 4 * GIB, ..JobSpec::default() },
            JobMeta::default(),
            JobAction::ExclusiveLease { reply: tx_hi },
        );
        let hi_lease = rx_hi.recv_timeout(Duration::from_secs(5)).expect("high lease").expect("high ok");
        assert!(!left_behind.exists() && !in_temp.exists(), "what earlier builds left is removed at the start");
        let states = || std::fs::read_dir("/proc/self/fd").unwrap().flatten().filter(|fd| {
            std::fs::read_link(fd.path()).is_ok_and(|to| to.to_string_lossy().contains("state-of-bg-cancel-paused"))
        }).count();
        assert!(wait_until(Duration::from_secs(2), || states() == 1), "the engine alone holds it");
        for file in std::fs::read_dir(dir.path()).unwrap().flatten() {
            let held = std::fs::read(file.path()).unwrap();
            assert!(!held.windows(11).any(|part| part == b"mock-step-2"), "{:?} holds a paused job's state", file.path());
        }

        // Cancel Normal while Paused -> wakes caller immediately AND frees its state.
        sched.cancel_job(JobId(1), "user canceled while paused");
        let err = rx_bg.recv_timeout(Duration::from_secs(3)).expect("canceled paused job reply").expect_err("must error on cancel");
        assert!(err.to_string().contains("user canceled while paused"), "got: {err}");
        assert!(wait_until(Duration::from_secs(2), || states() == 0), "a canceled job's state is freed");

        hi_lease.finish(true, "");
        assert!(wait_until(Duration::from_secs(2), || sched.gpu_occupancy().first().is_some_and(|o| !o.busy)));
        let replay = sched.replay(None).expect("WAL replay");
        assert!(replay.hash_matches && replay.mismatches.is_empty(), "replay={replay:?}");
        sched.stop();
    }

    #[test]
    fn b3_rank1_prepare_refusal_invalidates_generation_and_two_comm_limit_evicts_cleanly() {
        let spawner = MockSpawner::new();
        for i in 0..4 { spawner.behaviors.lock().unwrap().insert(gpu_id(i), MockWorkerBehavior { enforce_two_comm_limit: true, ..Default::default() }); }
        let gpus: Vec<_> = (0..4).map(|i| GpuDeviceInfo { gpu: gpu_id(i), ordinal: i, total_vram_bytes: 80 * GIB }).collect();
        let sched = NodeScheduler::boot(gpus, PairwiseTopology::NvSwitchFull, Arc::new(HostRamBudget::new(256 * GIB)), spawner.clone()).expect("boot");
        assert!(wait_until(Duration::from_secs(3), || sched.gpu_occupancy().iter().all(|o| !o.out_of_service)));

        let run_gang = |id: u64, req: &str, pref: Vec<PhysicalGpuId>| {
            let (tx, rx) = mpsc::channel();
            sched.submit_job(
                JobSpec { id: JobId(id), priority: Priority::Normal, model_key: "h3".into(), allowed_widths: vec![2], is_gang_capable: true, preferred_gpus: pref, per_rank_vram_bytes: 8 * GIB, per_rank_host_ram_bytes: 2 * GIB, ..JobSpec::default() },
                JobMeta::default(),
                JobAction::GangInvoke { payload: make_gang_payload(req, "h3"), reply: tx },
            );
            rx.recv_timeout(Duration::from_secs(5)).expect("gang reply")
        };

        // Warm [0, 1] -> gen 1 on live incarnation 1.
        assert!(run_gang(1, "g01-warm", vec![gpu_id(0), gpu_id(1)]).expect("ok").ok);
        let gen1 = spawner.invokes_seen.lock().unwrap().iter().find(|(g, _, _, _)| *g == gpu_id(0)).unwrap().3.as_ref().unwrap().comm_generation;

        // Exact B3 reproducer: on the SAME warmed incarnation, rank 1 refuses PrepareRequest before Invoke!
        spawner.refuse_next_prepare.lock().unwrap().insert(gpu_id(1));
        assert!(run_gang(2, "g01-prep-refused", vec![gpu_id(0), gpu_id(1)]).is_err(), "rank 1 PrepareRequest refusal must fail gang");
        // Core must invalidate gen1 on BOTH ranks (including the refuser!) before any retry.
        assert!(wait_until(Duration::from_secs(2), || {
            let ab = spawner.aborts.lock().unwrap();
            ab.iter().any(|(g, _, gen)| *g == gpu_id(0) && *gen == gen1)
                && ab.iter().any(|(g, _, gen)| *g == gpu_id(1) && *gen == gen1)
        }));
        // Retry MUST mint a strictly newer comm_generation on ALL ranks and succeed!
        assert!(run_gang(3, "g01-retry", vec![gpu_id(0), gpu_id(1)]).expect("retry ok").ok);
        let gens: Vec<u64> = spawner.invokes_seen.lock().unwrap().iter().rev().take(2).map(|(_, _, _, b)| b.as_ref().unwrap().comm_generation).collect();
        assert_eq!(gens.len(), 2);
        assert!(gens[0] == gens[1] && gens[0] > gen1, "retry must mint strictly newer comm_generation on all ranks: {gens:?} vs {gen1}");

        // 3 overlapping groups on GPU-0 under strict 2-communicator limit: [0, 1] already live -> [0, 2] -> [0, 3] evicts [0, 1] first!
        assert!(run_gang(4, "g02", vec![gpu_id(0), gpu_id(2)]).expect("g02 ok").ok);
        assert!(run_gang(5, "g03", vec![gpu_id(0), gpu_id(3)]).expect("g03 ok").ok);
        assert!(spawner.aborts.lock().unwrap().iter().any(|(g, _, _)| *g == gpu_id(0)));
        sched.stop();
    }

    #[test]
    fn b4b_reply_resident_models_preserves_real_zero_free_vram_and_host_used() {
        let spawner = MockSpawner::new();
        spawner.behaviors.lock().unwrap().insert(gpu_id(0), MockWorkerBehavior {
            invoke_resident_models: Some(vec![ResidentModel { construction: "gpu-qwen4".into(), gpu: 0, tier: ResidencyTier::Gpu, ..Default::default() }]),
            ..Default::default()
        });
        let sched = NodeScheduler::boot(vec![GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 80 * GIB }], PairwiseTopology::SingleGpu, Arc::new(HostRamBudget::new(64 * GIB)), spawner.clone()).expect("boot");
        assert!(wait_until(Duration::from_secs(3), || sched.gpu_occupancy().first().is_some_and(|o| !o.out_of_service)));

        // Push real report of 0 free VRAM, 0 reclaimable, 8 GiB host use, then run an invoke returning resident_models.
        spawner.push_unsolicited_residency(&gpu_id(0), 1, GpuResidency { gpu: gpu_id(0), local_ordinal: 0, worker_incarnation: 1, nvml_free_bytes: 0, varena_reclaimable_bytes: 0, host_ram_used_bytes: 8 * GIB, ..Default::default() });
        assert!(wait_until(Duration::from_secs(2), || sched.gpu_status_overlays().get(&gpu_id(0)).is_some_and(|o| o.telemetry_reported && o.host_ram_used_bytes == 8 * GIB)));
        let (tx, rx) = mpsc::channel();
        sched.submit_job(
            JobSpec { id: JobId(1), priority: Priority::Normal, model_key: "gpu-qwen4".into(), allowed_widths: vec![1], per_rank_vram_bytes: 0, per_rank_host_ram_bytes: 2 * GIB, ..JobSpec::default() },
            JobMeta::default(),
            JobAction::GangInvoke { payload: make_gang_payload("b4b-1", "gpu-qwen4"), reply: tx },
        );
        assert!(rx.recv_timeout(Duration::from_secs(5)).expect("reply").expect("ok").ok);
        assert!(wait_until(Duration::from_secs(2), || sched.gpu_status_overlays().get(&gpu_id(0)).is_some_and(|o| o.warm_models == vec!["gpu-qwen4".to_owned()])));
        let ov = sched.gpu_status_overlays().remove(&gpu_id(0)).unwrap();
        assert_eq!((ov.telemetry_reported, ov.nvml_free_bytes, ov.varena_reclaimable_bytes, ov.host_ram_used_bytes, ov.tier1_capable), (true, 0, 0, 8 * GIB, false));
        sched.stop();
    }

    /// Runs before and after the log at `dir` can't be written any more, one that spans that moment, a worker that dies, and a start
    /// in that state.
    fn runs_go_on_without_a_log(dir: &Path, unwritable: impl FnOnce(&Path)) {
        let wal = dir.join(crate::scheduler::SCHEDULER_WAL_FILE);
        let start = |spawner: &Arc<MockSpawner>| {
            let gpus = vec![GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 24 * GIB }];
            let sched = NodeScheduler::boot_with_wal(gpus, PairwiseTopology::SingleGpu, Arc::new(HostRamBudget::new(64 * GIB)), spawner.clone(), Some(wal.clone()), false).expect("boot");
            assert!(wait_until(Duration::from_secs(2), || sched.gpu_occupancy().first().is_some_and(|o| !o.out_of_service)));
            sched
        };
        let submit = |sched: &NodeScheduler, id: u64| {
            let (tx, rx) = mpsc::channel();
            let spec = JobSpec { id: JobId(id), priority: Priority::Normal, model_key: "q".into(), allowed_widths: vec![1], per_rank_vram_bytes: 4 * GIB, per_rank_host_ram_bytes: 2 * GIB, ..JobSpec::default() };
            sched.submit_job(spec, JobMeta::default(), JobAction::ExclusiveLease { reply: tx });
            rx
        };
        let runs = |rx: mpsc::Receiver<io::Result<_>>| rx.recv_timeout(Duration::from_secs(5)).expect("an answer").expect("it runs");
        let replays = |sched: &NodeScheduler| {
            assert!(wait_until(Duration::from_secs(2), || sched.gpu_occupancy().first().is_some_and(|o| !o.busy)));
            let replay = sched.replay(None).expect("replay");
            assert!(replay.hash_matches && replay.events_replayed > 0, "{replay:?}");
            replay
        };

        let spawner = MockSpawner::new();
        let sched = start(&spawner);
        let spans = runs(submit(&sched, 1));
        let (second, third) = (submit(&sched, 2), submit(&sched, 3));
        unwritable(&wal);
        spans.finish(true, "");
        runs(second).finish(true, "");
        runs(third).finish(true, "");
        runs(submit(&sched, 4)).finish(true, "");
        replays(&sched);
        let _ = spawner.peer_streams.lock().unwrap().get(&(gpu_id(0), 1)).unwrap().lock().unwrap().shutdown(std::net::Shutdown::Both);
        assert!(wait_until(Duration::from_secs(3), || sched.gpu_occupancy().first().is_some_and(|o| !o.out_of_service && o.worker_incarnation == 2)));
        runs(submit(&sched, 5)).finish(true, "");
        replays(&sched);
        sched.stop();

        let sched = start(&MockSpawner::new());
        runs(submit(&sched, 1)).finish(true, "");
        replays(&sched);
        sched.stop();
    }

    #[test]
    fn a_log_that_cant_be_written_stops_no_run() {
        let dir = tempfile::tempdir().unwrap();
        runs_go_on_without_a_log(dir.path(), |wal| {
            let refuses = "CREATE TRIGGER full BEFORE INSERT ON events BEGIN SELECT RAISE(FAIL, 'database or disk is full'); END";
            rusqlite::Connection::open(wal).unwrap().execute_batch(refuses).unwrap();
        });
    }

    /// The same on a disk that is full.
    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "needs a disk of its own, e.g. `sudo mount -t tmpfs -o size=4m,mode=777 none /mnt/small`, named by COZY_TEST_SMALL_DISK"]
    fn a_full_disk_stops_no_run() {
        use std::io::Write as _;
        let disk = PathBuf::from(std::env::var_os("COZY_TEST_SMALL_DISK").expect("COZY_TEST_SMALL_DISK"));
        let dir = tempfile::tempdir_in(&disk).unwrap();
        let mut rest = std::fs::File::create(dir.path().join("rest")).unwrap();
        let full = |error: io::Error| assert_eq!(error.kind(), io::ErrorKind::StorageFull);
        runs_go_on_without_a_log(dir.path(), |_| (0..1 << 14).try_for_each(|_| rest.write_all(&[7; 4096])).map_or_else(full, |()| panic!("{} is too large", disk.display())));
        full(std::fs::write(dir.path().join("more"), [7; 4096]).unwrap_err());
    }

    #[test]
    fn node_scheduler_wal_replay_matches_live_state_and_zero_trace_is_diskless() {
        let dir = tempfile::tempdir().unwrap();
        let wal = dir.path().join(crate::scheduler::SCHEDULER_WAL_FILE);
        let spawner = MockSpawner::new();
        let gpus = vec![GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 24 * GIB }];
        let sched = NodeScheduler::boot_with_wal(gpus.clone(), PairwiseTopology::SingleGpu, Arc::new(HostRamBudget::new(64 * GIB)), spawner.clone(), Some(wal.clone()), false).expect("boot");
        assert!(wait_until(Duration::from_secs(2), || sched.gpu_occupancy().first().is_some_and(|o| !o.out_of_service)));
        let (tx, rx) = mpsc::channel();
        sched.submit_job(
            JobSpec { id: JobId(41), priority: Priority::Normal, model_key: "qwen4".into(), allowed_widths: vec![1], per_rank_vram_bytes: 8 * GIB, per_rank_host_ram_bytes: 2 * GIB, ..JobSpec::default() },
            JobMeta::default(),
            JobAction::ExclusiveLease { reply: tx },
        );
        let lease = rx.recv_timeout(Duration::from_secs(2)).expect("lease recv").expect("lease ok");
        lease.finish(true, "");
        assert!(wait_until(Duration::from_secs(2), || sched.gpu_occupancy().first().is_some_and(|o| !o.busy)));
        let report = sched.replay(None).expect("replay");
        assert_eq!(report.boot_id, 1);
        assert!(report.hash_matches && report.events_replayed > 0, "report={report:?}");
        assert!(wal.exists());
        sched.stop();

        let zt_dir = tempfile::tempdir().unwrap();
        let zt_sched = NodeScheduler::boot_with_wal(gpus, PairwiseTopology::SingleGpu, Arc::new(HostRamBudget::new(64 * GIB)), spawner, Some(zt_dir.path().join(crate::scheduler::SCHEDULER_WAL_FILE)), true).expect("zt boot");
        assert!(wait_until(Duration::from_secs(2), || zt_sched.gpu_occupancy().first().is_some_and(|o| !o.out_of_service)));
        let zt_rep = zt_sched.replay(None).expect("zt replay");
        assert!(zt_rep.hash_matches && zt_rep.events_replayed > 0);
        assert!(std::fs::read_dir(zt_dir.path()).unwrap().next().is_none(), "zero_trace must create zero files");
        zt_sched.stop();
    }

    fn make_leased_payload(
        req_id: &str, model: &str, load_digests: BTreeSet<String>, invoke_extra: BTreeSet<String>, load_only: bool,
    ) -> Box<GangInvokePayload> {
        let mut p = make_gang_payload(req_id, model);
        p.load_lease_digests = load_digests;
        p.invoke_extra_digests = invoke_extra;
        p.load_only = load_only;
        p
    }

    fn submit_c2_job(
        sched: &NodeScheduler, id: u64, width: u32, pref: Vec<PhysicalGpuId>,
        payload: Box<GangInvokePayload>, via_grant: bool,
    ) -> io::Result<Frame> {
        let spec = JobSpec {
            id: JobId(id), priority: Priority::Normal, model_key: payload.construction.clone(),
            allowed_widths: vec![width], is_gang_capable: width > 1, preferred_gpus: pref,
            per_rank_vram_bytes: 4 * GIB, per_rank_host_ram_bytes: 2 * GIB, ..JobSpec::default()
        };
        let meta = JobMeta::default();
        if via_grant {
            let (tx, rx) = mpsc::channel();
            sched.submit_job(spec, meta, JobAction::OnDispatch(Box::new(move |r| { let _ = tx.send(r); })));
            rx.recv_timeout(Duration::from_secs(30)).expect("dispatch").expect("grant").execute_gang(*payload)
        } else {
            let (tx, rx) = mpsc::channel();
            sched.submit_job(spec, meta, JobAction::GangInvoke { payload, reply: tx });
            rx.recv_timeout(Duration::from_secs(30)).expect("reply")
        }
    }

    #[test]
    fn c2_prewarm_success_refusal_and_100_warm_hits_stay_bounded_at_one_lease() {
        use super::super::leases::test_helpers::{lease_counts, lease_snapshot, open_active_writer};
        let dir = tempfile::tempdir().expect("tempdir");
        let writer = open_active_writer(dir.path());
        let handle = writer.lock().unwrap().handle();
        let blob_a = handle.put_bytes(&vec![0xA1u8; 4096]).expect("put a");
        let blob_b = handle.put_bytes(&vec![0xB2u8; 8192]).expect("put b");
        let blob_extra = handle.put_bytes(&vec![0xE3u8; 2048]).expect("put extra");
        let model_digests = BTreeSet::from([blob_a.sha256.clone(), blob_b.sha256.clone()]);
        let expected_bytes = 4096 + 8192;

        let spawner = MockSpawner::new();
        let sched = NodeScheduler::boot(vec![GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 80 * GIB }], PairwiseTopology::SingleGpu, Arc::new(HostRamBudget::new(64 * GIB)), spawner.clone()).expect("boot");
        sched.set_store_writer(Arc::clone(&writer));
        assert!(wait_until(Duration::from_secs(3), || sched.gpu_occupancy().first().is_some_and(|o| !o.out_of_service)));

        // 1. Prewarm refusal -> 0 stranded lease IDs, 0 protected bytes.
        spawner.refuse_next_load.lock().unwrap().insert(gpu_id(0));
        assert!(submit_c2_job(&sched, 1, 1, vec![], make_leased_payload("prewarm-refuse", "c-flux", model_digests.clone(), BTreeSet::new(), true), true).is_err());
        assert_eq!(lease_counts(&writer), (0, 0));

        // 2. Prewarm success -> 1 bounded lease covering exact digests & bytes; repeat prewarm skips Load.
        assert!(submit_c2_job(&sched, 2, 1, vec![], make_leased_payload("prewarm-ok", "c-flux", model_digests.clone(), BTreeSet::new(), true), true).expect("prewarm ok").ok);
        let (ids, bytes) = lease_snapshot(&writer);
        assert_eq!((ids.len(), bytes), (1, expected_bytes));
        let prewarm_id = ids.iter().next().unwrap().clone();
        assert_eq!(writer.lock().unwrap().leased_digests(), model_digests);
        assert!(submit_c2_job(&sched, 3, 1, vec![], make_leased_payload("prewarm-warm", "c-flux", model_digests.clone(), BTreeSet::new(), true), true).expect("repeat ok").ok);
        assert_eq!(lease_snapshot(&writer), (BTreeSet::from([prewarm_id.clone()]), expected_bytes));
        assert_eq!(spawner.loads_seen.lock().unwrap().len(), 2);

        // 3. 100 consecutive warm hits reuse exact same single lease ID (0 new Loads, 0 new leases).
        for i in 0..100u64 {
            assert!(submit_c2_job(&sched, 10 + i, 1, vec![], make_leased_payload(&format!("warm-{i}"), "c-flux", model_digests.clone(), BTreeSet::new(), false), true).expect("warm ok").ok);
            assert_eq!(lease_snapshot(&writer), (BTreeSet::from([prewarm_id.clone()]), expected_bytes), "hit {i} leaked lease");
        }
        assert_eq!(spawner.loads_seen.lock().unwrap().len(), 2);
        let inv_leases = spawner.invoke_leases_seen.lock().unwrap().clone();
        assert_eq!(inv_leases.len(), 100);
        assert!(inv_leases.iter().all(|(_, _, v)| v == &vec![prewarm_id.clone()]));

        // Extra invoke-only source blob is leased during Invoke only and dropped immediately after.
        assert!(submit_c2_job(&sched, 200, 1, vec![], make_leased_payload("warm-extra", "c-flux", model_digests.clone(), BTreeSet::from([blob_extra.sha256.clone()]), false), true).expect("extra ok").ok);
        assert_eq!(spawner.invoke_leases_seen.lock().unwrap().last().unwrap().2.len(), 2);
        assert_eq!(lease_snapshot(&writer), (BTreeSet::from([prewarm_id]), expected_bytes));
        assert_eq!(writer.lock().unwrap().gc(u64::MAX, Duration::ZERO).expect("gc").bytes, 2048);
        assert_eq!(writer.lock().unwrap().disk_budget().expect("budget").model_bytes, expected_bytes);
        sched.stop();
        assert_eq!(lease_counts(&writer), (0, 0));
    }

    #[test]
    fn c2_distinguishes_failed_load_from_failed_invocation_and_refusal() {
        use super::super::leases::test_helpers::{lease_counts, lease_snapshot, open_active_writer};
        let dir = tempfile::tempdir().expect("tempdir");
        let writer = open_active_writer(dir.path());
        let handle = writer.lock().unwrap().handle();
        let blob_a = handle.put_bytes(&vec![0x33u8; 4096]).expect("put a");
        let blob_extra = handle.put_bytes(&vec![0x44u8; 1024]).expect("put extra");
        let digests = BTreeSet::from([blob_a.sha256.clone()]);

        let spawner = MockSpawner::new();
        let sched = NodeScheduler::boot(vec![GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 80 * GIB }], PairwiseTopology::SingleGpu, Arc::new(HostRamBudget::new(64 * GIB)), spawner.clone()).expect("boot");
        sched.set_store_writer(Arc::clone(&writer));
        assert!(wait_until(Duration::from_secs(3), || sched.gpu_occupancy().first().is_some_and(|o| !o.out_of_service)));

        // A: Load refusal -> 0 leases, 0 protected bytes.
        spawner.refuse_next_load.lock().unwrap().insert(gpu_id(0));
        assert!(submit_c2_job(&sched, 1, 1, vec![], make_leased_payload("load-ref", "c-qwen", digests.clone(), BTreeSet::new(), false), false).is_err());
        assert_eq!(lease_counts(&writer), (0, 0));

        // B: Load succeeds, PrepareRequest refuses (worker live & quiescent) -> keeps 1 bounded lease reused on next hit.
        spawner.refuse_next_prepare.lock().unwrap().insert(gpu_id(0));
        let prep = submit_c2_job(&sched, 2, 1, vec![], make_leased_payload("prep-ref", "c-qwen", digests.clone(), BTreeSet::new(), false), false).expect("prep frame");
        assert!(!prep.ok && prep.reply == "prepare_request");
        let (ids_prep, bytes_prep) = lease_snapshot(&writer);
        assert_eq!((ids_prep.len(), bytes_prep), (1, 4096));
        assert!(submit_c2_job(&sched, 3, 1, vec![], make_leased_payload("warm-ok", "c-qwen", digests.clone(), BTreeSet::new(), false), false).expect("warm ok").ok);
        assert_eq!(lease_snapshot(&writer), (ids_prep, 4096));

        // C: Evict -> cold Load succeeds, quiescent Invoke fails -> scoped extra drops, resident lease stays 1.
        assert_eq!(sched.evict_idle_workers(), 1);
        assert_eq!(lease_counts(&writer), (0, 0));
        spawner.fail_next_invoke_quiescent.lock().unwrap().insert(gpu_id(0));
        let inv_fail = submit_c2_job(&sched, 4, 1, vec![], make_leased_payload("inv-fail", "c-qwen", digests.clone(), BTreeSet::from([blob_extra.sha256.clone()]), false), false).expect("fail frame");
        assert_eq!(inv_fail.outcome.as_ref().map(|o| o.terminal.as_str()), Some("failed"));
        assert_eq!(lease_counts(&writer), (1, 4096));

        // D: Unsettled/CUDA-poisoned Invoke kills worker -> respawn at inc 2 with 0 leases & 0 protected bytes.
        spawner.fail_next_invoke_poisoned.lock().unwrap().insert(gpu_id(0));
        let poison = submit_c2_job(&sched, 5, 1, vec![], make_leased_payload("inv-poison", "c-qwen", digests, BTreeSet::new(), false), false).expect("poison frame");
        assert!(!poison.quiescent);
        assert!(wait_until(Duration::from_secs(3), || sched.gpu_occupancy().first().is_some_and(|o| !o.out_of_service && o.worker_incarnation == 2)));
        assert_eq!(lease_counts(&writer), (0, 0));
        sched.stop();
    }

    /// cr-514: a computer short of RAM gets back what idle workers say they hold of it, one per look, the longest idle
    /// first, whatever the last one gave back. A model that holds none stays.
    #[test]
    fn a_computer_short_of_ram_lets_go_only_of_models_that_hold_it() {
        use super::super::leases::test_helpers::{lease_counts, open_active_writer};
        let dir = tempfile::tempdir().expect("tempdir");
        let writer = open_active_writer(dir.path());
        let blob = |byte: u8| writer.lock().unwrap().handle().put_bytes(&vec![byte; 4096]).expect("put").sha256;
        let (a, b) = (blob(0x77), blob(0x78));
        let gpus = (0..2).map(|n| GpuDeviceInfo { gpu: gpu_id(n), ordinal: n, total_vram_bytes: 80 * GIB }).collect();
        let spawner = MockSpawner::new();
        let sched = NodeScheduler::boot(gpus, PairwiseTopology::NvSwitchFull, Arc::new(HostRamBudget::new(128 * GIB)), spawner.clone()).expect("boot");
        sched.set_store_writer(Arc::clone(&writer));
        assert!(wait_until(Duration::from_secs(3), || sched.gpu_occupancy().iter().all(|o| !o.out_of_service)));
        let run = |id: u64, gpu: u32, model: &str, sha: &String| {
            assert!(submit_c2_job(&sched, id, 1, vec![gpu_id(gpu)], make_leased_payload("run", model, BTreeSet::from([sha.clone()]), BTreeSet::new(), true), false).expect("run").ok);
            assert!(wait_until(Duration::from_secs(2), || sched.gpu_occupancy().iter().all(|o| !o.busy)));
        };
        let report = |gpu: u32, model: &str, holds_ram: bool| sched.residency_report(gpu_id(gpu), 1, GpuResidency {
            gpu: gpu_id(gpu), local_ordinal: gpu, worker_incarnation: 1, nvml_free_bytes: 70 * GIB,
            resident_models: vec![ResidentModel { construction: model.into(), gpu, holds_ram, ..Default::default() }], ..Default::default()
        });
        let went = |gpu: u32, model: &str| Some((gpu_id(gpu), vec![model.to_owned()]));

        (run(1, 0, "model-a", &a), run(2, 1, "model-b", &b));
        (report(0, "model-a", false), report(1, "model-b", false));
        assert_eq!((sched.release_host_ram(false), lease_counts(&writer)), (None, (2, 8192)), "neither holds any");
        report(1, "model-b", true);
        assert_eq!((sched.release_host_ram(false), lease_counts(&writer)), (went(1, "model-b"), (1, 4096)));

        run(3, 1, "model-b", &b);
        (report(0, "model-a", true), report(1, "model-b", true));
        spawner.ignore_release.lock().unwrap().insert(gpu_id(0));
        assert_eq!((sched.release_host_ram(false), lease_counts(&writer)), (went(0, "model-a"), (2, 8192)), "gives nothing back");
        assert_eq!((sched.release_host_ram(false), lease_counts(&writer)), (went(1, "model-b"), (1, 4096)), "so the next one goes");
        (report(0, "model-a", true), report(1, "model-b", false));
        assert_eq!(sched.release_host_ram(false), None, "it was asked already");

        // Saved chats go before a model that's loaded (cr-663).
        run(4, 1, "model-b", &b);
        sched.residency_report(gpu_id(1), 1, GpuResidency {
            gpu: gpu_id(1), local_ordinal: 1, worker_incarnation: 1, nvml_free_bytes: 70 * GIB, saved_chats_bytes: GIB,
            resident_models: vec![ResidentModel { construction: "model-b".into(), gpu: 1, holds_ram: true, ..Default::default() }], ..Default::default()
        });
        assert_eq!(sched.release_host_ram(false), Some((gpu_id(1), vec![])));
        assert_eq!(sched.release_host_ram(false), went(1, "model-b"));
        sched.stop();
    }

    #[test]
    fn c2_partial_gang_failure_eviction_unconfirmed_unload_and_restart_incarnation_bump() {
        use super::super::leases::test_helpers::{lease_counts, lease_snapshot, open_active_writer};
        let dir = tempfile::tempdir().expect("tempdir");
        let writer = open_active_writer(dir.path());
        let handle = writer.lock().unwrap().handle();
        let blob_a = handle.put_bytes(&vec![0x55u8; 4096]).expect("put a");
        let blob_b = handle.put_bytes(&vec![0x66u8; 8192]).expect("put b");
        let digests_a = BTreeSet::from([blob_a.sha256.clone()]);
        let digests_b = BTreeSet::from([blob_b.sha256.clone()]);
        let digests_ab = BTreeSet::from([blob_a.sha256.clone(), blob_b.sha256.clone()]);

        let spawner = MockSpawner::new();
        let gpus = vec![
            GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 80 * GIB },
            GpuDeviceInfo { gpu: gpu_id(1), ordinal: 1, total_vram_bytes: 80 * GIB },
        ];
        let sched = NodeScheduler::boot(gpus, PairwiseTopology::NvSwitchFull, Arc::new(HostRamBudget::new(128 * GIB)), spawner.clone()).expect("boot");
        sched.set_store_writer(Arc::clone(&writer));
        assert!(wait_until(Duration::from_secs(3), || sched.gpu_occupancy().iter().all(|o| !o.out_of_service)));
        let gang = vec![gpu_id(0), gpu_id(1)];

        // 1. Partial gang failure: rank 0 succeeds Load, rank 1 fails Load -> rank 1 released immediately, rank 0 keeps 1 bounded lease.
        // Rank 0 has its call by then: one that's told before that rank 1 refused loads nothing, and holds no lease.
        *spawner.answer_together.lock().unwrap() = Some(Arc::new(std::sync::Barrier::new(2)));
        spawner.refuse_next_load.lock().unwrap().insert(gpu_id(1));
        assert!(submit_c2_job(&sched, 1, 2, gang.clone(), make_leased_payload("partial", "h3", digests_ab.clone(), BTreeSet::new(), true), false).is_err());
        *spawner.answer_together.lock().unwrap() = None;
        let o0 = WorkerLeaseOwner::Permanent { gpu: gpu_id(0), incarnation: 1 };
        let o1 = WorkerLeaseOwner::Permanent { gpu: gpu_id(1), incarnation: 1 };
        assert_eq!((sched.worker_leases().owner_lease_ids(&o0).len(), sched.worker_leases().owner_lease_ids(&o1).len()), (1, 0));
        let r0_id = sched.worker_leases().owner_lease_ids(&o0).into_iter().next().unwrap();
        assert_eq!(lease_snapshot(&writer), (BTreeSet::from([r0_id.clone()]), 12288));

        // 2. Retry succeeds -> rank 0 reuses r0_id, rank 1 binds 1 lease (total 2); 10 warm gang hits stay exact.
        assert!(submit_c2_job(&sched, 2, 2, gang.clone(), make_leased_payload("retry", "h3", digests_ab.clone(), BTreeSet::new(), false), false).expect("retry ok").ok);
        let (both_ids, _) = lease_snapshot(&writer);
        assert_eq!(both_ids.len(), 2);
        assert!(both_ids.contains(&r0_id));
        let loads_before = spawner.loads_seen.lock().unwrap().len();
        for i in 0..10u64 {
            assert!(submit_c2_job(&sched, 10 + i, 2, gang.clone(), make_leased_payload(&format!("gw-{i}"), "h3", digests_ab.clone(), BTreeSet::new(), false), false).expect("warm").ok);
            assert_eq!(lease_snapshot(&writer), (both_ids.clone(), 12288));
        }
        assert_eq!(spawner.loads_seen.lock().unwrap().len(), loads_before);

        // 3. Confirmed eviction unloads both ranks -> 0 IDs, 0 protected bytes.
        assert!(wait_until(Duration::from_secs(2), || sched.gpu_occupancy().iter().all(|o| !o.busy)));
        assert_eq!(sched.evict_idle_workers(), 2);
        assert_eq!(lease_counts(&writer), (0, 0));

        // 4. Selective `release_constructions`, unconfirmed unload safety, crash EOF, and `retire_idle_workers` restart!
        assert!(submit_c2_job(&sched, 30, 1, vec![gpu_id(0)], make_leased_payload("l-a0", "model-a", digests_a.clone(), BTreeSet::new(), true), false).expect("a0").ok);
        assert!(submit_c2_job(&sched, 31, 1, vec![gpu_id(0)], make_leased_payload("l-b0", "model-b", digests_b.clone(), BTreeSet::new(), true), false).expect("b0").ok);
        assert!(submit_c2_job(&sched, 32, 1, vec![gpu_id(1)], make_leased_payload("l-a1", "model-a", digests_a.clone(), BTreeSet::new(), true), false).expect("a1").ok);
        assert!(wait_until(Duration::from_secs(2), || sched.gpu_occupancy().iter().all(|o| !o.busy)));
        assert_eq!(lease_counts(&writer), (3, 12288));

        let gpu0_pid = sched.gpu_occupancy()[0].worker_pid.expect("gpu0 pid");
        assert!(sched.release_constructions(gpu0_pid, &["model-b".into()]));
        assert_eq!(lease_counts(&writer), (2, 4096));
        assert_eq!(writer.lock().unwrap().gc(u64::MAX, Duration::ZERO).expect("gc b").bytes, 8192);

        // Worker ignoring Release keeps its lease protected until worker exits/restarts.
        spawner.ignore_release.lock().unwrap().insert(gpu_id(0));
        assert!(!sched.release_constructions(gpu0_pid, &["model-a".into()]));
        assert_eq!(lease_counts(&writer), (2, 4096));
        spawner.ignore_release.lock().unwrap().remove(&gpu_id(0));

        // Busy worker (active Invoke in flight): release_constructions MUST return false while
        // enqueued and keep pending bytes charged until Invoke finishes and FIFO Hello acks (#5158).
        let gpu1_pid = sched.gpu_occupancy()[1].worker_pid.expect("gpu1 pid");
        let ((in_tx, in_rx), (go_tx, go_rx)) = (mpsc::channel(), mpsc::channel::<()>());
        let (in_tx, go_rx) = (Mutex::new(in_tx), Mutex::new(go_rx));
        spawner.request_on_next_invoke.lock().unwrap().insert(gpu_id(1));
        let mut busy_payload = make_leased_payload("busy-inv", "model-busy", digests_a.clone(), BTreeSet::new(), false);
        busy_payload.on_request = Some(Arc::new(move |_, frame, _, _| {
            let _ = in_tx.lock().unwrap().send(());
            let _ = go_rx.lock().unwrap().recv();
            Ok(device_executor::SeamReply::Immediate(Answer::ok(frame.seq), device_executor::SeamAttachments::none()))
        }));
        let sched_bg = Arc::clone(&sched);
        let busy_thr = std::thread::spawn(move || submit_c2_job(&sched_bg, 33, 1, vec![gpu_id(1)], busy_payload, false));
        in_rx.recv_timeout(Duration::from_secs(3)).expect("gpu1 entered Invoke");
        assert!(!sched.release_constructions(gpu1_pid, &["model-a".into()]));
        assert_eq!(lease_counts(&writer), (3, 4096));
        let _ = go_tx.send(());
        assert!(busy_thr.join().expect("busy join").expect("busy ok").ok);
        assert!(wait_until(Duration::from_secs(3), || lease_counts(&writer) == (2, 4096)));
        assert!(wait_until(Duration::from_secs(2), || sched.gpu_occupancy().iter().all(|o| !o.busy)));
        assert!(sched.release_constructions(gpu1_pid, &["model-busy".into()]));
        assert_eq!(lease_counts(&writer), (1, 4096));
        assert!(submit_c2_job(&sched, 34, 1, vec![gpu_id(1)], make_leased_payload("l-a1-back", "model-a", digests_a.clone(), BTreeSet::new(), true), false).expect("a1 back").ok);
        assert_eq!(lease_counts(&writer), (2, 4096));

        // Crash GPU-0 (inc 1) via EOF -> respawns inc 2, releases ONLY GPU-0's lease (GPU-1 stays).
        let _ = spawner.peer_streams.lock().unwrap().get(&(gpu_id(0), 1)).unwrap().lock().unwrap().shutdown(std::net::Shutdown::Both);
        assert!(wait_until(Duration::from_secs(3), || sched.gpu_occupancy().first().is_some_and(|o| !o.out_of_service && o.worker_incarnation == 2)));
        assert_eq!(lease_counts(&writer), (1, 4096));

        // Retire idle workers -> GPU-1 restarts at inc 2 -> 0 IDs, 0 protected bytes, GC reclaims 100%!
        sched.retire_idle_workers();
        assert!(wait_until(Duration::from_secs(3), || sched.gpu_occupancy().get(1).is_some_and(|o| !o.out_of_service && o.worker_incarnation == 2)));
        assert_eq!(lease_counts(&writer), (0, 0));
        assert_eq!(writer.lock().unwrap().gc(u64::MAX, Duration::ZERO).expect("gc a").bytes, 4096);
        assert_eq!(writer.lock().unwrap().disk_budget().expect("budget").model_bytes, 0);
        sched.stop();
    }

    #[test]
    fn p0_per_package_start_spawn_failure_off_reactor_reap_and_cl1435_liveness() {
        // 1. P1-2: switching package A (qwen-image-2) -> package B (minimax-h3) on the SAME worker re-sends Start.
        let sp = MockSpawner::new();
        let g0 = vec![GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 80 * GIB }];
        let sched = NodeScheduler::boot(g0.clone(), PairwiseTopology::SingleGpu, Arc::new(HostRamBudget::new(64 * GIB)), sp.clone()).expect("boot");
        assert!(wait_until(Duration::from_secs(3), || sched.gpu_occupancy().first().is_some_and(|o| !o.out_of_service)));
        let mk = |req, app: &str, iface: &str, model| {
            let mut p = make_gang_payload(req, model);
            (p.start_template.application, p.start_template.package_interface) = (app.into(), PathBuf::from(iface));
            p
        };
        assert!(submit_c2_job(&sched, 1, 1, vec![], mk("r1", "qwen:app", "/pkg/qwen-image-2.json", "qwen-image-2"), false).expect("qwen1").ok);
        assert!(submit_c2_job(&sched, 2, 1, vec![], mk("r2", "qwen:app", "/pkg/qwen-image-2.json", "qwen-image-2"), false).expect("qwen2").ok);
        assert!(submit_c2_job(&sched, 3, 1, vec![], mk("r3", "h3:app", "/pkg/minimax-h3.json", "minimax-h3"), false).expect("h3").ok);
        let starts = sp.starts_seen.lock().unwrap().clone();
        assert_eq!(starts.len(), 2, "expected Start for qwen-image-2 + re-Start on switch to minimax-h3: {starts:?}");
        assert_eq!((starts[0].1, starts[0].2.as_str(), starts[0].3.to_str()), (1, "qwen:app", Some("/pkg/qwen-image-2.json")));
        assert_eq!((starts[1].1, starts[1].2.as_str(), starts[1].3.to_str()), (1, "h3:app", Some("/pkg/minimax-h3.json")));
        sched.stop();

        // 2. P1-7: failed spawn surfaces spawn_fault_reason, fails queued jobs instead of hanging, and recovers cleanly.
        let sp_fail = MockSpawner::new();
        sp_fail.fail_spawns.lock().unwrap().insert(gpu_id(0), VecDeque::from(["ETXTBSY: text file busy".to_owned()]));
        let sf = NodeScheduler::boot(g0.clone(), PairwiseTopology::SingleGpu, Arc::new(HostRamBudget::new(64 * GIB)), sp_fail).expect("boot");
        assert!(wait_until(Duration::from_secs(3), || sf.gpu_occupancy().first().is_some_and(|o| o.out_of_service && o.spawn_retryable && o.spawn_fault_reason.as_deref().is_some_and(|r| r.contains("ETXTBSY")))));
        assert!(submit_c2_job(&sf, 10, 1, vec![], make_gang_payload("fail-queued", "h3"), false).expect_err("must fail immediately").to_string().contains("ETXTBSY"));
        sf.gpu_recovered(gpu_id(0));
        assert!(wait_until(Duration::from_secs(3), || sf.gpu_occupancy().first().is_some_and(|o| !o.out_of_service && o.worker_incarnation == 2 && o.spawn_fault_reason.is_none())));
        assert!(submit_c2_job(&sf, 11, 1, vec![], make_gang_payload("after-recover", "h3"), false).expect("recovered ok").ok);
        sf.stop();

        // 3. P1-13: blocking worker reap runs off-reactor so GPU-1 serves jobs while GPU-0's reaper is blocked.
        let sp_reap = MockSpawner::new();
        let ((reap_tx, reap_rx), (rel_tx, rel_rx)) = (mpsc::channel(), mpsc::channel::<()>());
        sp_reap.reap_hooks.lock().unwrap().insert((gpu_id(0), 1), Box::new(move || { let _ = reap_tx.send(()); let _ = rel_rx.recv(); true }));
        let g2 = vec![GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 80 * GIB }, GpuDeviceInfo { gpu: gpu_id(1), ordinal: 1, total_vram_bytes: 80 * GIB }];
        let sr = NodeScheduler::boot(g2, PairwiseTopology::NvSwitchFull, Arc::new(HostRamBudget::new(128 * GIB)), sp_reap.clone()).expect("boot");
        assert!(wait_until(Duration::from_secs(3), || sr.gpu_occupancy().iter().all(|o| !o.out_of_service)));
        let _ = sp_reap.peer_streams.lock().unwrap().get(&(gpu_id(0), 1)).unwrap().lock().unwrap().shutdown(std::net::Shutdown::Both);
        reap_rx.recv_timeout(Duration::from_secs(2)).expect("GPU-0 reaper entered off-thread hook");
        assert!(submit_c2_job(&sr, 20, 1, vec![gpu_id(1)], make_gang_payload("gpu1-while-reaping", "h3"), false).expect("gpu1 ok").ok);
        let _ = rel_tx.send(());
        sr.stop();

        // 4. P1-12: cl-1435 evidence-based hang detection catches a SIGSTOPped worker, sends KillWorker & respawns.
        #[cfg(target_os = "linux")]
        {
            let mut child = std::process::Command::new("sleep").arg("30").spawn().expect("spawn sleep");
            let _ = rustix::process::kill_process(rustix::process::Pid::from_raw(child.id() as i32).unwrap(), rustix::process::Signal::STOP);
            let sp_hang = MockSpawner::new();
            sp_hang.births.lock().unwrap().insert((gpu_id(0), 1), platform::process::Birth::of(child.id()).expect("birth"));
            sp_hang.hang_next_invoke.lock().unwrap().insert(gpu_id(0));
            let sh = NodeScheduler::boot(g0, PairwiseTopology::SingleGpu, Arc::new(HostRamBudget::new(64 * GIB)), sp_hang).expect("boot");
            assert!(wait_until(Duration::from_secs(3), || sh.gpu_occupancy().first().is_some_and(|o| !o.out_of_service)));
            let saw_stalled = Arc::new(AtomicBool::new(false));
            let ss = Arc::clone(&saw_stalled);
            let mut payload = make_gang_payload("hang-req", "h3");
            payload.liveness_override = Some((Duration::from_millis(15), Duration::from_secs(60), Duration::from_secs(240)));
            payload.on_liveness = Some(Arc::new(move |rep| { if rep.is_stalled() && rep.evidence == Some(platform::liveness::Evidence::Hung) { ss.store(true, Ordering::Release); } }));
            let res = submit_c2_job(&sh, 30, 1, vec![], payload, false);
            let _ = child.kill();
            let _ = child.wait();
            let err = res.expect_err("hung worker RPC must fail with ExecutorStalled");
            let werr = err.get_ref().and_then(|i| i.downcast_ref::<WorkerCallError>()).expect("WorkerCallError");
            assert!(saw_stalled.load(Ordering::Acquire) && werr.stalled.as_ref().is_some_and(|s| s.report.evidence == Some(platform::liveness::Evidence::Hung)));
            assert!(wait_until(Duration::from_secs(3), || sh.gpu_occupancy().first().is_some_and(|o| !o.out_of_service && o.worker_incarnation == 2)));
            sh.stop();
        }
    }

    #[cfg(unix)]
    #[test]
    fn p1_liveness_engine_request_wait_does_not_kill_worker() {
        let mut child = std::process::Command::new("sleep").arg("30").spawn().expect("spawn sleep");
        let g0 = vec![GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 80 * GIB }];
        let sp = MockSpawner::new();
        sp.births.lock().unwrap().insert((gpu_id(0), 1), platform::process::Birth::of(child.id()).expect("birth"));
        sp.request_on_next_invoke.lock().unwrap().insert(gpu_id(0));
        let sched = NodeScheduler::boot(g0, PairwiseTopology::SingleGpu, Arc::new(HostRamBudget::new(64 * GIB)), sp).expect("boot");
        assert!(wait_until(Duration::from_secs(3), || sched.gpu_occupancy().first().is_some_and(|o| !o.out_of_service)));

        let saw_waiting = Arc::new(AtomicBool::new(false));
        let saw_stalled = Arc::new(AtomicBool::new(false));
        let (sw, ss) = (Arc::clone(&saw_waiting), Arc::clone(&saw_stalled));
        let mut payload = make_gang_payload("req-model-need", "h3");
        // Block on_request 4x longer than liveness_floor (80ms) while worker is idle awaiting Engine's Answer.
        payload.liveness_override = Some((Duration::from_millis(15), Duration::from_millis(80), Duration::from_secs(240)));
        payload.on_request = Some(Arc::new(|_rank, frame, _fd, _| {
            std::thread::sleep(Duration::from_millis(320));
            Ok(device_executor::SeamReply::Immediate(Answer::ok(frame.seq), device_executor::SeamAttachments::none()))
        }));
        payload.on_liveness = Some(Arc::new(move |rep| {
            if rep.state == platform::liveness::State::Waiting && rep.waits_on.as_deref() == Some("engine request") {
                sw.store(true, Ordering::Release);
            }
            if rep.is_stalled() {
                ss.store(true, Ordering::Release);
            }
        }));
        let res = submit_c2_job(&sched, 1, 1, vec![], payload, false);
        let _ = child.kill();
        let _ = child.wait();
        let frame = res.expect("worker waiting on Engine Event::Request must NOT be killed");
        assert!(frame.ok, "invoke must succeed after slow Event::Request: {frame:?}");
        assert!(saw_waiting.load(Ordering::Acquire), "liveness must report Waiting(engine request)");
        assert!(!saw_stalled.load(Ordering::Acquire), "liveness must never report stalled during Engine request");
        assert!(sched.gpu_occupancy().first().is_some_and(|o| !o.out_of_service && o.worker_incarnation == 1));
        sched.stop();
    }

    #[test]
    fn p2_restart_wasm_loaded_clear_queued_backoff_xid_guard_and_unload_liveness() {
        let g0 = vec![GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 80 * GIB }];

        // 1. Re-Start keeps both native constructions and cached wasm_loaded resident across package switches.
        let sp = MockSpawner::new();
        let sched = NodeScheduler::boot(g0.clone(), PairwiseTopology::SingleGpu, Arc::new(HostRamBudget::new(64 * GIB)), sp.clone()).expect("boot");
        assert!(wait_until(Duration::from_secs(3), || sched.gpu_occupancy().first().is_some_and(|o| !o.out_of_service)));
        let mk = |req, app: &str, wasm: Option<&str>, model| {
            let mut p = make_gang_payload(req, model);
            p.start_template.application = app.into();
            p.start_template.wasm_module = wasm.map(PathBuf::from);
            p
        };
        assert!(submit_c2_job(&sched, 1, 1, vec![], mk("n1", "qwen:app", None, "c-qwen"), false).expect("n1").ok);
        assert!(submit_c2_job(&sched, 2, 1, vec![], mk("n2", "h3:app", None, "c-h3"), false).expect("n2").ok);
        assert!(submit_c2_job(&sched, 3, 1, vec![], mk("n3", "qwen:app", None, "c-qwen"), false).expect("n3").ok);
        assert!(submit_c2_job(&sched, 4, 1, vec![], mk("w1", "w1:app", Some("/pkg/a.wasm"), "c-wasm-1"), false).expect("w1").ok);
        assert!(submit_c2_job(&sched, 5, 1, vec![], mk("w2", "w2:app", Some("/pkg/b.wasm"), "c-wasm-2"), false).expect("w2").ok);
        assert!(submit_c2_job(&sched, 6, 1, vec![], mk("w3", "w1:app", Some("/pkg/a.wasm"), "c-wasm-1"), false).expect("w3").ok);
        assert!(submit_c2_job(&sched, 7, 1, vec![], mk("n4", "h3:app", None, "c-h3"), false).expect("n4").ok);
        assert!(submit_c2_job(&sched, 8, 1, vec![], mk("w4", "w2:app", Some("/pkg/b.wasm"), "c-wasm-2"), false).expect("w4").ok);
        let loaded_names: Vec<String> = sp.loads_seen.lock().unwrap().iter().map(|(_, _, c, _)| c.clone()).collect();
        assert_eq!(loaded_names, vec!["c-qwen", "c-h3", "c-wasm-1", "c-wasm-2"]);
        sched.stop();

        // 2. Retryable spawn failure while a job is queued recovers via backoff instead of failing immediately,
        //    and fails cleanly once bounded retries are exhausted.
        for (errs, expect_ok) in [(vec!["ETXTBSY: transient"], true), (vec!["ETXTBSY #1", "ETXTBSY #2"], false)] {
            let sp_bo = MockSpawner::new();
            let ((enter_tx, enter_rx), (rel_tx, rel_rx)) = (mpsc::channel(), mpsc::channel::<()>());
            sp_bo.fail_spawns.lock().unwrap().insert(gpu_id(0), errs.into_iter().map(str::to_owned).collect());
            sp_bo.spawn_hooks.lock().unwrap().insert((gpu_id(0), 1), Box::new(move || { let _ = enter_tx.send(()); let _ = rel_rx.recv(); }));
            let sbo = NodeScheduler::boot(g0.clone(), PairwiseTopology::SingleGpu, Arc::new(HostRamBudget::new(64 * GIB)), sp_bo).expect("boot");
            enter_rx.recv_timeout(Duration::from_secs(2)).expect("inc 1 spawning");
            let (tx, rx) = mpsc::channel();
            sbo.submit_job(
                JobSpec { id: JobId(1), priority: Priority::Normal, model_key: "h3".into(), allowed_widths: vec![1], per_rank_vram_bytes: 4 * GIB, per_rank_host_ram_bytes: 2 * GIB, ..JobSpec::default() },
                JobMeta::default(),
                JobAction::GangInvoke { payload: make_gang_payload("bo-req", "h3"), reply: tx },
            );
            let _ = sbo.try_respawn_failed_workers();
            let _ = rel_tx.send(());
            let res = rx.recv_timeout(Duration::from_secs(5)).expect("backoff job reply");
            if expect_ok {
                assert!(res.expect("transient ETXTBSY must recover via backoff").ok);
                assert!(sbo.gpu_occupancy().first().is_some_and(|o| !o.out_of_service && o.worker_incarnation == 2));
            } else {
                assert!(res.expect_err("exhausted retries must fail cleanly").to_string().contains("ETXTBSY #2"));
            }
            sbo.stop();
        }

        // 3. Respawn recovery must NEVER clear a concurrent hardware Xid fault.
        let sp_xid = MockSpawner::new();
        let ((enter_tx, enter_rx), (rel_tx, rel_rx)) = (mpsc::channel(), mpsc::channel::<()>());
        sp_xid.fail_spawns.lock().unwrap().insert(gpu_id(0), VecDeque::from(["ETXTBSY: transient".to_owned()]));
        sp_xid.spawn_hooks.lock().unwrap().insert((gpu_id(0), 2), Box::new(move || { let _ = enter_tx.send(()); let _ = rel_rx.recv(); }));
        let sx = NodeScheduler::boot(g0.clone(), PairwiseTopology::SingleGpu, Arc::new(HostRamBudget::new(64 * GIB)), sp_xid).expect("boot");
        assert!(wait_until(Duration::from_secs(3), || sx.gpu_occupancy().first().is_some_and(|o| o.out_of_service && o.spawn_retryable)));
        sx.gpu_recovered(gpu_id(0));
        enter_rx.recv_timeout(Duration::from_secs(2)).expect("inc 2 respawning");
        sx.gpu_fault(gpu_id(0), "NVML Xid 79: GPU has fallen off the bus");
        let _ = sx.try_respawn_failed_workers();
        let _ = rel_tx.send(());
        assert!(wait_until(Duration::from_secs(3), || sx.gpu_occupancy().first().is_some_and(|o| o.worker_incarnation == 2)));
        let occ = sx.gpu_occupancy();
        assert!(occ[0].out_of_service && occ[0].spawn_fault_reason.is_none(), "concurrent hardware Xid must remain out_of_service after respawn: {:?}", occ[0]);
        let (tx_x, rx_x) = mpsc::channel();
        sx.submit_job(
            JobSpec { id: JobId(2), priority: Priority::Normal, model_key: "h3".into(), allowed_widths: vec![1], per_rank_vram_bytes: 4 * GIB, per_rank_host_ram_bytes: 2 * GIB, ..JobSpec::default() },
            JobMeta::default(),
            JobAction::GangInvoke { payload: make_gang_payload("after-xid", "h3"), reply: tx_x },
        );
        let _ = sx.try_respawn_failed_workers();
        assert!(rx_x.try_recv().is_err(), "job must not dispatch onto hardware-faulted GPU");
        sx.gpu_recovered(gpu_id(0));
        assert!(rx_x.recv_timeout(Duration::from_secs(5)).expect("reply after recovery").expect("ok").ok);
        sx.stop();

        // 4. Unload confirmation waits use cl-1435 liveness rather than unbounded rx.recv().
        #[cfg(target_os = "linux")]
        {
            use super::super::leases::test_helpers::{lease_counts, open_active_writer};
            let dir = tempfile::tempdir().expect("tempdir");
            let writer = open_active_writer(dir.path());
            let blob = writer.lock().unwrap().handle().put_bytes(&vec![0x77u8; 4096]).expect("put blob");
            let digests = BTreeSet::from([blob.sha256]);
            let mut child = std::process::Command::new("sleep").arg("30").spawn().expect("spawn sleep");
            let sp_ev = MockSpawner::new();
            sp_ev.births.lock().unwrap().insert((gpu_id(0), 1), platform::process::Birth::of(child.id()).expect("birth"));
            let sev = NodeScheduler::boot(g0, PairwiseTopology::SingleGpu, Arc::new(HostRamBudget::new(64 * GIB)), sp_ev.clone()).expect("boot");
            sev.set_store_writer(Arc::clone(&writer));
            assert!(wait_until(Duration::from_secs(3), || sev.gpu_occupancy().first().is_some_and(|o| !o.out_of_service)));
            assert!(submit_c2_job(&sev, 1, 1, vec![], make_leased_payload("warm-ev", "c-hang-unload", digests, BTreeSet::new(), true), false).expect("warm ok").ok);
            assert_eq!(lease_counts(&writer), (1, 4096));
            assert!(wait_until(Duration::from_secs(2), || sev.gpu_occupancy().first().is_some_and(|o| !o.busy)));
            let _ = rustix::process::kill_process(rustix::process::Pid::from_raw(child.id() as i32).unwrap(), rustix::process::Signal::STOP);
            sp_ev.hang_next_hello.lock().unwrap().insert(gpu_id(0));
            let evicted = sev.evict_idle_workers_with_liveness(Duration::from_millis(15), Duration::from_secs(60));
            let _ = child.kill();
            let _ = child.wait();
            assert_eq!(evicted, 0, "hung worker unload must unblock with 0 confirmed");
            assert!(wait_until(Duration::from_secs(3), || sev.gpu_occupancy().first().is_some_and(|o| !o.out_of_service && o.worker_incarnation == 2)));
            assert_eq!(lease_counts(&writer), (0, 0), "KillWorker on hung unload must release unloading lease");
            sev.stop();
        }
    }

    #[test]
    fn b2_stderr_slicing_never_rewinds_and_worker_call_error_display_omits_stderr() {
        use std::io::Write as _;
        const CANARY: &str = "PROJECT_ALPHA_SECRET_CANARY_LINE_12345";
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().to_path_buf();
        let stderr_path = root.join("stderr.log");
        std::fs::write(&stderr_path, format!("{CANARY}\n")).unwrap();
        let after_alpha = std::fs::metadata(&stderr_path).unwrap().len();
        assert_eq!(read_worker_stderr_tail(&root, 0), CANARY);
        assert_eq!(read_worker_stderr_tail(&root, after_alpha), "");
        assert_eq!(read_worker_stderr_tail(&root, after_alpha + 512), "");
        writeln!(std::fs::OpenOptions::new().append(true).open(&stderr_path).unwrap(), "PROJECT_BETA_OWN_LINE").unwrap();
        assert_eq!(read_worker_stderr_tail(&root, after_alpha), "PROJECT_BETA_OWN_LINE");

        let werr = WorkerCallError {
            pid: Some(1234), phase: WorkerRpcPhase::Load, reused_worker: true, channel_lost: false,
            refusal_code: Some("load_refused".into()), ended: None,
            stderr_tail: format!("{CANARY}\nPROJECT_BETA_OWN_LINE"), exit_unproven: Some("timed out".into()),
            stalled: None, message: "rank 0 load failed: load_refused project_b_structured_error".into(),
        };
        let rendered = werr.to_string();
        assert!(rendered.contains("project_b_structured_error") && rendered.contains("exit unproven: timed out"));
        assert!(!rendered.contains(CANARY) && !rendered.contains("PROJECT_BETA_OWN_LINE"));

        struct StderrSpawner { inc: AtomicU64, root: PathBuf }
        impl WorkerSpawner for StderrSpawner {
            fn next_incarnation(&self, _: &PhysicalGpuId, min: u64) -> io::Result<u64> {
                Ok(self.inc.fetch_add(1, Ordering::AcqRel).saturating_add(1).max(min))
            }
            fn spawn_worker(&self, gpu: &PhysicalGpuId, _: u32, inc: u64, _: bool) -> io::Result<Option<SpawnedWorker>> {
                let (engine_stream, mut peer_read) = platform::ipc::pair()?;
                let (writer, mut peer_write) = (Arc::new(Mutex::new(engine_stream.try_clone()?)), peer_read.try_clone()?);
                let worker_root = self.root.join(format!("w-{inc}"));
                std::fs::create_dir_all(&worker_root)?;
                let stderr_file = worker_root.join("stderr.log");
                std::fs::write(&stderr_file, b"")?;
                std::thread::spawn(move || {
                    let mut reader = seam::FrameReader::default();
                    let mut send = |f: &Frame| serde_json::to_vec(f).ok().is_some_and(|b| seam::write_body(&mut peer_write, &b).is_ok());
                    let append = |line: &str| { if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&stderr_file) { let _ = writeln!(f, "{line}"); } };
                    while let Ok(Some(raw)) = reader.read_body(&mut peer_read) {
                        let Ok(cmd) = WireCommand::decode(&raw) else { continue };
                        match cmd {
                            WireCommand::Hello => { let _ = send(&Frame { reply: "hello".into(), ok: true, quiescent: true, ..Frame::default() }); }
                            WireCommand::Start(_) => { let _ = send(&Frame { reply: "start".into(), ok: true, quiescent: true, ..Frame::default() }); }
                            WireCommand::Load(l) => match l.construction.as_str() {
                                "c-alpha" => { append(CANARY); let _ = send(&Frame { reply: "load".into(), ok: true, quiescent: true, ..Frame::default() }); }
                                "c-beta-silent" => { let _ = send(&Frame { reply: "load".into(), ok: false, quiescent: true, code: "load_refused".into(), detail: "beta_silent_load_refused".into(), ..Frame::default() }); }
                                "c-beta-noisy" => { append("PROJECT_BETA_LOAD_STDERR"); let _ = send(&Frame { reply: "load".into(), ok: false, quiescent: true, code: "load_refused".into(), detail: "beta_noisy_load_refused".into(), ..Frame::default() }); }
                                "c-beta-eof" => { let _ = peer_write.shutdown(std::net::Shutdown::Both); break; }
                                _ => { let _ = send(&Frame { reply: "load".into(), ok: true, quiescent: true, ..Frame::default() }); }
                            },
                            WireCommand::PrepareRequest(p) => { let _ = send(&Frame { reply: "prepare_request".into(), request_id: p.request_id, ok: true, quiescent: true, ..Frame::default() }); }
                            WireCommand::Invoke(inv) => { let _ = send(&Frame { reply: "invoke".into(), request_id: inv.request_id, ok: true, quiescent: true, outcome: Some(Outcome { terminal: "succeeded".into(), origin: String::new(), code: String::new(), message: String::new(), traceback: String::new(), paused_checkpoint: None }), ..Frame::default() }); }
                            _ => {}
                        }
                    }
                });
                Ok(Some(SpawnedWorker::new(
                    Hello { option_b_worker: 1, gpu_uuid: gpu.0.clone(), worker_incarnation: inc, ..Hello::default() },
                    engine_stream, writer, Some(22_000 + inc as u32), None, worker_root, None, None,
                )))
            }
        }

        let g0 = vec![GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 80 * GIB }];
        let sched = NodeScheduler::boot(g0, PairwiseTopology::SingleGpu, Arc::new(HostRamBudget::new(64 * GIB)), Arc::new(StderrSpawner { inc: AtomicU64::new(0), root: dir.path().join("workers") }) as Arc<dyn WorkerSpawner>).expect("boot");
        assert!(wait_until(Duration::from_secs(3), || sched.gpu_occupancy().first().is_some_and(|o| !o.out_of_service)));
        assert!(submit_c2_job(&sched, 1, 1, vec![], make_gang_payload("req-alpha", "c-alpha"), false).expect("alpha").ok);
        let run_err = |id, req, c| submit_c2_job(&sched, id, 1, vec![], make_gang_payload(req, c), false).expect_err("must fail");
        let e1 = run_err(2, "req-b1", "c-beta-silent");
        let w1 = e1.get_ref().and_then(|i| i.downcast_ref::<WorkerCallError>()).expect("werr1");
        assert!(w1.stderr_tail.is_empty() && !w1.to_string().contains(CANARY) && w1.message.contains("beta_silent_load_refused"));
        let e2 = run_err(3, "req-b2", "c-beta-noisy");
        let w2 = e2.get_ref().and_then(|i| i.downcast_ref::<WorkerCallError>()).expect("werr2");
        assert_eq!(w2.stderr_tail, "PROJECT_BETA_LOAD_STDERR");
        assert!(!w2.to_string().contains("PROJECT_BETA_LOAD_STDERR") && !w2.to_string().contains(CANARY));
        let e3 = run_err(4, "req-b3", "c-beta-eof");
        let w3 = e3.get_ref().and_then(|i| i.downcast_ref::<WorkerCallError>()).expect("werr3");
        assert!(w3.stderr_tail.is_empty() && !w3.to_string().contains(CANARY) && !w3.to_string().contains("PROJECT_BETA_LOAD_STDERR"));
        sched.stop();
    }

    #[test]
    fn oversized_host_ram_job_fails_immediately_through_scheduler_shell() {
        let spawner = MockSpawner::new();
        let gpus = vec![GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 6 * GIB }];
        let sched = NodeScheduler::boot(gpus, PairwiseTopology::SingleGpu, Arc::new(HostRamBudget::new(24 * GIB)), spawner).expect("boot");
        assert!(wait_until(Duration::from_secs(3), || sched.gpu_occupancy().iter().all(|o| !o.out_of_service)));
        let (tx, rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(900),
                priority: Priority::Interactive,
                model_key: "qwen-32b-q8".into(),
                allowed_widths: vec![1],
                per_rank_vram_bytes: 4 * GIB,
                per_rank_host_ram_bytes: 37 * GIB,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::OnDispatch(Box::new(move |res| {
                let _ = tx.send(res);
            })),
        );
        let err = rx
            .recv_timeout(Duration::from_secs(3))
            .expect("immediate failure reply")
            .err()
            .expect("must fail upfront");
        assert!(err.contains("insufficient host RAM"), "unexpected error: {err}");
        sched.stop();
    }

    #[test]
    fn p1_3_async_release_clears_loaded_before_hello_while_keeping_leases_pending() {
        use super::super::leases::test_helpers::{lease_counts, open_active_writer};
        let dir = tempfile::tempdir().expect("tempdir");
        let writer = open_active_writer(dir.path());
        let handle = writer.lock().unwrap().handle();
        let digests_y = BTreeSet::from([handle.put_bytes(&vec![0xA5u8; 4096]).expect("put y").sha256]);
        let digests_busy = BTreeSet::from([handle.put_bytes(&vec![0x5Au8; 8192]).expect("put busy").sha256]);
        let spawner = MockSpawner::new();
        spawner.enforce_loaded_on_prepare.lock().unwrap().insert(gpu_id(0));
        let sched = NodeScheduler::boot(vec![GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 80 * GIB }], PairwiseTopology::SingleGpu, Arc::new(HostRamBudget::new(64 * GIB)), spawner.clone()).expect("boot");
        sched.set_store_writer(Arc::clone(&writer));
        assert!(wait_until(Duration::from_secs(3), || sched.gpu_occupancy().first().is_some_and(|o| !o.out_of_service)));
        let pid0 = sched.gpu_occupancy()[0].worker_pid.expect("gpu0 pid");
        let y_loads = || spawner.loads_seen.lock().unwrap().iter().filter(|(_, _, c, _)| c == "model-y").count();
        let wait_idle = || assert!(wait_until(Duration::from_secs(2), || !sched.gpu_occupancy()[0].busy));

        // 1. Load model-y, enter busy Invoke on model-busy, and send async Release(model-y) with Hello paused.
        assert!(submit_c2_job(&sched, 1, 1, vec![gpu_id(0)], make_leased_payload("y-1", "model-y", digests_y.clone(), BTreeSet::new(), false), false).expect("y-1").ok);
        assert_eq!(lease_counts(&writer), (1, 4096));
        wait_idle();
        let ((in_tx, in_rx), (go_tx, go_rx)) = (mpsc::channel(), mpsc::channel::<()>());
        let (in_tx, go_rx) = (Mutex::new(in_tx), Mutex::new(go_rx));
        spawner.request_on_next_invoke.lock().unwrap().insert(gpu_id(0));
        let mut busy_payload = make_leased_payload("busy-1", "model-busy", digests_busy, BTreeSet::new(), false);
        busy_payload.on_request = Some(Arc::new(move |_, frame, _, _| { let _ = in_tx.lock().unwrap().send(()); let _ = go_rx.lock().unwrap().recv(); Ok(device_executor::SeamReply::Immediate(Answer::ok(frame.seq), device_executor::SeamAttachments::none())) }));
        let sched_bg = Arc::clone(&sched);
        let busy_thr = std::thread::spawn(move || submit_c2_job(&sched_bg, 2, 1, vec![gpu_id(0)], busy_payload, false));
        in_rx.recv_timeout(Duration::from_secs(3)).expect("gpu0 entered Invoke");
        let ((hello_hit_tx, hello_hit_rx), (hello_go_tx, hello_go_rx)) = (mpsc::channel(), mpsc::channel::<()>());
        spawner.hello_hooks.lock().unwrap().insert(gpu_id(0), Box::new(move || { let _ = hello_hit_tx.send(()); let _ = hello_go_rx.recv(); }));
        assert!(!sched.release_constructions(pid0, &["model-y".into()]));
        assert_eq!(lease_counts(&writer), (2, 4096 + 8192));
        let _ = go_tx.send(());
        assert!(busy_thr.join().expect("busy join").expect("busy ok").ok);
        hello_hit_rx.recv_timeout(Duration::from_secs(3)).expect("worker reached Hello behind Release");
        wait_idle();
        assert_eq!(lease_counts(&writer), (2, 4096 + 8192));

        // 2. Dispatch next model-y job BEFORE Hello arrives: must issue Load(model-y) while old lease stays pending.
        let sched_y2 = Arc::clone(&sched);
        let y2_payload = make_leased_payload("y-2", "model-y", digests_y.clone(), BTreeSet::new(), false);
        let y2_thr = std::thread::spawn(move || submit_c2_job(&sched_y2, 3, 1, vec![gpu_id(0)], y2_payload, false));
        assert!(wait_until(Duration::from_secs(3), || lease_counts(&writer) == (3, 4096 + 8192)));
        let _ = hello_go_tx.send(());
        let y2 = y2_thr.join().expect("y2 join").expect("y2 rpc ok");
        assert!(y2.ok, "y-2 must reload behind Release instead of failing PrepareRequest: {y2:?}");
        assert_eq!(y_loads(), 2);
        assert!(wait_until(Duration::from_secs(3), || lease_counts(&writer) == (2, 4096 + 8192)));
        wait_idle();

        // 3. Ignored Release keeps lease/bytes protected, allows idempotent reload, and later evict_idle_workers reclaims all.
        spawner.ignore_release.lock().unwrap().insert(gpu_id(0));
        assert!(!sched.release_constructions(pid0, &["model-y".into()]));
        assert_eq!(lease_counts(&writer), (2, 4096 + 8192));
        assert!(submit_c2_job(&sched, 4, 1, vec![gpu_id(0)], make_leased_payload("y-3", "model-y", digests_y.clone(), BTreeSet::new(), false), false).expect("y3").ok);
        assert_eq!(y_loads(), 3);
        wait_idle();
        spawner.ignore_release.lock().unwrap().remove(&gpu_id(0));
        assert_eq!((sched.evict_idle_workers(), lease_counts(&writer)), (1, (0, 0)));

        // 4. Ignored Release followed directly by evict_idle_workers still re-releases the unconfirmed construction.
        assert!(submit_c2_job(&sched, 5, 1, vec![gpu_id(0)], make_leased_payload("y-4", "model-y", digests_y, BTreeSet::new(), true), false).expect("y4").ok);
        wait_idle();
        spawner.ignore_release.lock().unwrap().insert(gpu_id(0));
        assert!(!sched.release_constructions(pid0, &["model-y".into()]));
        assert_eq!(lease_counts(&writer), (1, 4096));
        spawner.ignore_release.lock().unwrap().remove(&gpu_id(0));
        assert_eq!((sched.evict_idle_workers(), lease_counts(&writer)), (1, (0, 0)));

        // 5. `wasm_loaded` is also cleared on Release so the next wasm job re-sends Load.
        let mk_wasm = |req| { let mut p = make_gang_payload(req, "wasm-y"); (p.start_template.application, p.start_template.wasm_module) = ("wasm:app".into(), Some(PathBuf::from("/pkg/y.wasm"))); p };
        assert!(submit_c2_job(&sched, 6, 1, vec![gpu_id(0)], mk_wasm("wy-1"), false).expect("wy1").ok);
        wait_idle();
        assert!(sched.release_constructions(pid0, &["wasm-y".into()]));
        assert!(submit_c2_job(&sched, 7, 1, vec![gpu_id(0)], mk_wasm("wy-2"), false).expect("wy2").ok);
        assert_eq!(spawner.loads_seen.lock().unwrap().iter().filter(|(_, _, c, _)| c == "wasm-y").count(), 2);
        sched.stop();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cr422_nonzero_rank_shared_gang_progress_avoids_false_kill_while_deadlock_kills() {
        struct ChildKillGuard(std::process::Child);
        impl Drop for ChildKillGuard {
            fn drop(&mut self) { let _ = self.0.kill(); let _ = self.0.wait(); }
        }
        let spawn_spinner = || ChildKillGuard(
            std::process::Command::new("sh").args(["-c", "while :; do :; done"]).spawn().expect("spawn cpu spinner"),
        );
        let c0 = spawn_spinner();
        let c1 = spawn_spinner();
        let sp = MockSpawner::new();
        sp.births.lock().unwrap().insert((gpu_id(0), 1), platform::process::Birth::of(c0.0.id()).expect("b0"));
        sp.births.lock().unwrap().insert((gpu_id(1), 1), platform::process::Birth::of(c1.0.id()).expect("b1"));
        let g2 = vec![GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 24 * GIB }, GpuDeviceInfo { gpu: gpu_id(1), ordinal: 1, total_vram_bytes: 24 * GIB }];
        let sched = NodeScheduler::boot(g2, PairwiseTopology::NvSwitchFull, Arc::new(HostRamBudget::new(128 * GIB)), sp.clone()).expect("boot");
        assert!(wait_until(Duration::from_secs(3), || sched.gpu_occupancy().iter().all(|o| !o.out_of_service)));

        // 1. Healthy 2-rank gang: rank 0 emits step 1 immediately and then every 50ms for 1200ms
        //    while rank 1 spins CPU silently for 900ms (> 500ms busy_without_progress_kill_after)
        //    -> completes cleanly, zero kills even under 2-vCPU CI scheduling jitter!
        sp.progress_steps_on_next_invoke.lock().unwrap().insert(gpu_id(0), (25, 50));
        sp.sleep_ms_on_next_invoke.lock().unwrap().insert(gpu_id(1), 900);
        let progress_seen = Arc::new(AtomicU64::new(0));
        let ps = Arc::clone(&progress_seen);
        let mut ok_payload = make_gang_payload("cr422-gang-progress-ok", "minimax-h3");
        ok_payload.liveness_override = Some((Duration::from_millis(50), Duration::from_secs(60), Duration::from_millis(500)));
        ok_payload.on_progress = Some(Arc::new(move |_, _| { ps.fetch_add(1, Ordering::AcqRel); }));
        let frame = submit_c2_job(&sched, 1, 2, vec![gpu_id(0), gpu_id(1)], ok_payload, false).expect("healthy 2-rank gang must NOT kill silent nonzero rank while rank 0 progresses");
        assert!(frame.ok && progress_seen.load(Ordering::Acquire) >= 8);
        assert!(sched.gpu_occupancy().iter().all(|o| !o.out_of_service && o.worker_incarnation == 1));

        // 2. Deadlocked 2-rank gang: NEITHER rank emits progress while both spin CPU -> watchdog kills!
        sp.hang_next_invoke.lock().unwrap().insert(gpu_id(0));
        sp.hang_next_invoke.lock().unwrap().insert(gpu_id(1));
        let mut stuck_payload = make_gang_payload("cr422-gang-deadlock", "minimax-h3");
        stuck_payload.liveness_override = Some((Duration::from_millis(50), Duration::from_secs(60), Duration::from_millis(250)));
        let err = submit_c2_job(&sched, 2, 2, vec![gpu_id(0), gpu_id(1)], stuck_payload, false).expect_err("deadlocked 2-rank gang with zero progress must be killed");
        let werr = err.get_ref().and_then(|i| i.downcast_ref::<WorkerCallError>()).expect("WorkerCallError");
        assert!(werr.stalled.as_ref().is_some_and(|s| s.report.evidence == Some(platform::liveness::Evidence::BusyWithoutProgress)), "expected BusyWithoutProgress stall, got {werr:?}");
        assert!(wait_until(Duration::from_secs(3), || sched.gpu_occupancy().iter().all(|o| !o.out_of_service && o.worker_incarnation == 2)), "both deadlocked ranks must be killed and respawned cleanly despite CancelWorkerJob");
        sched.stop();
        drop((c0, c1));
    }

    #[test]
    fn cr422_asymmetric_nccl_init_failure_kills_wedged_peer_and_recovers() {
        let sp = MockSpawner::new();
        let g2 = vec![GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 24 * GIB }, GpuDeviceInfo { gpu: gpu_id(1), ordinal: 1, total_vram_bytes: 24 * GIB }];
        let sched = NodeScheduler::boot(g2, PairwiseTopology::NvSwitchFull, Arc::new(HostRamBudget::new(128 * GIB)), sp.clone()).expect("boot");
        assert!(wait_until(Duration::from_secs(3), || sched.gpu_occupancy().iter().all(|o| !o.out_of_service)));

        // 1. Rank 0 fails InitNcclComm with unhandled CUDA error while rank 1 is blocked inside InitNcclComm:
        //    BOTH poisoned rank 0 AND wedged rank 1 respawn (incarnation 2), and GPU 1 serves follow-up job!
        let (entered_tx, entered_rx) = mpsc::channel();
        sp.init_nccl_hooks.lock().unwrap().insert(gpu_id(1), Box::new(move || { let _ = entered_tx.send(()); }));
        sp.init_nccl_hooks.lock().unwrap().insert(gpu_id(0), Box::new(move || { let _ = entered_rx.recv_timeout(Duration::from_secs(3)); }));
        sp.hang_next_init_nccl.lock().unwrap().insert(gpu_id(1));
        sp.fail_next_init_nccl.lock().unwrap().insert(gpu_id(0), (Some(true), "ncclCommInitRank(rank=0, world=2) failed: ncclResult 1: unhandled cuda error".into()));
        let err1 = submit_c2_job(&sched, 1, 2, vec![gpu_id(0), gpu_id(1)], make_gang_payload("cr422-asym-cuda", "minimax-h3"), false).expect_err("asymmetric CUDA NCCL init failure must fail gang");
        assert!(err1.to_string().contains("unhandled cuda error"), "unexpected err1: {err1}");
        assert!(wait_until(Duration::from_secs(3), || { let occ = sched.gpu_occupancy(); occ.len() == 2 && occ.iter().all(|o| !o.out_of_service && o.worker_incarnation == 2) }));
        assert!(submit_c2_job(&sched, 2, 1, vec![gpu_id(1)], make_gang_payload("cr422-birefnet-1", "birefnet"), false).expect("follow-up 1-GPU job on recovered GPU 1 must complete instead of hanging").ok);

        // 2. Non-CUDA refusal(...) on rank 0 (`event: None`, default `quiescent: false`) while rank 1 is blocked:
        //    wedged rank 1 respawns (incarnation 3) while healthy rank 0 is NOT falsely killed (stays inc 2)!
        let (e2_tx, e2_rx) = mpsc::channel();
        sp.init_nccl_hooks.lock().unwrap().insert(gpu_id(1), Box::new(move || { let _ = e2_tx.send(()); }));
        sp.init_nccl_hooks.lock().unwrap().insert(gpu_id(0), Box::new(move || { let _ = e2_rx.recv_timeout(Duration::from_secs(3)); }));
        sp.hang_next_init_nccl.lock().unwrap().insert(gpu_id(1));
        sp.fail_next_init_nccl.lock().unwrap().insert(gpu_id(0), (None, "expected incarnation 2, got 1".into()));
        let err2 = submit_c2_job(&sched, 3, 2, vec![gpu_id(0), gpu_id(1)], make_gang_payload("cr422-asym-refusal", "minimax-h3"), false).expect_err("refusal must fail gang");
        assert!(err2.to_string().contains("expected incarnation 2"), "unexpected err2: {err2}");
        assert!(wait_until(Duration::from_secs(3), || { let occ = sched.gpu_occupancy(); occ.len() == 2 && !occ[0].out_of_service && occ[0].worker_incarnation == 2 && !occ[1].out_of_service && occ[1].worker_incarnation == 3 }));
        assert!(submit_c2_job(&sched, 4, 1, vec![gpu_id(1)], make_gang_payload("cr422-birefnet-2", "birefnet"), false).expect("follow-up 1-GPU job on respawned GPU 1 must complete cleanly").ok);
        sched.stop();
    }

    #[test]
    fn cr422_canceled_2gpu_gang_returns_rank0_canceled_frame_and_recovers() {
        let sp = MockSpawner::new();
        let g2 = vec![GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 24 * GIB }, GpuDeviceInfo { gpu: gpu_id(1), ordinal: 1, total_vram_bytes: 24 * GIB }];
        let sched = NodeScheduler::boot(g2, PairwiseTopology::NvSwitchFull, Arc::new(HostRamBudget::new(128 * GIB)), sp.clone()).expect("boot");
        assert!(wait_until(Duration::from_secs(3), || sched.gpu_occupancy().iter().all(|o| !o.out_of_service)));
        let gang = vec![gpu_id(0), gpu_id(1)];
        *sp.answer_together.lock().unwrap() = Some(Arc::new(std::sync::Barrier::new(2)));

        sp.cancel_next_invoke_quiescent.lock().unwrap().insert(gpu_id(0));
        sp.cancel_next_invoke_quiescent.lock().unwrap().insert(gpu_id(1));
        let frame = submit_c2_job(&sched, 1, 2, gang.clone(), make_gang_payload("cr422-cancel-2gpu", "minimax-h3"), true)
            .expect("cooperative 2-GPU cancel must return rank 0 canceled frame");
        assert!(frame.ok && frame.quiescent && frame.poisoned.is_empty());
        assert_eq!(frame.outcome.as_ref().map(|o| o.terminal.as_str()), Some("canceled"));
        assert!(wait_until(Duration::from_secs(3), || { let occ = sched.gpu_occupancy(); occ.len() == 2 && occ.iter().all(|o| !o.out_of_service && !o.busy && o.worker_incarnation == 1) }));

        let ok = submit_c2_job(&sched, 2, 2, gang.clone(), make_gang_payload("cr422-followup-2gpu", "minimax-h3"), true)
            .expect("follow-up 2-GPU gang must succeed on the same live workers");
        assert!(ok.ok && ok.outcome.as_ref().map(|o| o.terminal.as_str()) == Some("succeeded"));
        assert!(sched.gpu_occupancy().iter().all(|o| !o.out_of_service && o.worker_incarnation == 1));

        // Rank 0 quiescent failure + follower clean peer-cancel preserves rank 0's error frame.
        sp.fail_next_invoke_quiescent.lock().unwrap().insert(gpu_id(0));
        sp.cancel_next_invoke_quiescent.lock().unwrap().insert(gpu_id(1));
        let failed = submit_c2_job(&sched, 3, 2, gang.clone(), make_gang_payload("cr422-r0-fail-r1-cancel", "minimax-h3"), true)
            .expect("follower peer-cancel must preserve rank 0 failure frame");
        assert_eq!(failed.outcome.as_ref().map(|o| (o.terminal.as_str(), o.message.as_str())), Some(("failed", "injected_invoke_failure")));
        assert!(wait_until(Duration::from_secs(3), || { let occ = sched.gpu_occupancy(); occ.len() == 2 && occ.iter().all(|o| !o.out_of_service && !o.busy && o.worker_incarnation == 1) }));

        // A follower short of memory, for which rank 0 was canceled, answers for the gang.
        sp.cancel_next_invoke_quiescent.lock().unwrap().insert(gpu_id(0));
        let ends = |terminal: &str, short: Shortage, needs_free_bytes: Option<u64>| {
            let outcome = Outcome { terminal: terminal.into(), origin: "runtime".into(), code: short.code().into(), message: short.in_words(), traceback: format!("what {} lacked", short.at), paused_checkpoint: None };
            Frame { short: Some(short), needs_free_bytes, outcome: Some(outcome), ..Frame::default() }
        };
        sp.short_on_next_invoke.lock().unwrap().insert(gpu_id(1), ends("refused", Shortage::of(Memory::Gpu, ShortAt::Admission), Some(5 * GIB)));
        let short = submit_c2_job(&sched, 5, 2, gang.clone(), make_gang_payload("r0-cancel-r1-short", "minimax-h3"), true).expect("a refusal is an answer");
        assert_eq!((short.outcome.as_ref().map(|o| o.terminal.as_str()), short.needs_free_bytes), (Some("refused"), Some(5 * GIB)));

        // So does one that ran out of it in a step, with all it said, before a rank 0 that only ended with it. That other programs
        // have the memory isn't said, as nobody measured it.
        sp.short_on_next_invoke.lock().unwrap().insert(gpu_id(0), ends("failed", Shortage::of(Memory::Gpu, ShortAt::OtherGpu), None));
        sp.short_on_next_invoke.lock().unwrap().insert(gpu_id(1), ends("failed", Shortage { others: true, ..Shortage::of(Memory::Gpu, ShortAt::Step) }, None));
        let short = submit_c2_job(&sched, 6, 2, gang.clone(), make_gang_payload("r1-short-in-a-step", "minimax-h3"), true).expect("so is a failure");
        let told = Shortage { gpu: Some(1), ..Shortage::of(Memory::Gpu, ShortAt::Step) };
        assert_eq!(short.short, Some(told));
        assert_eq!(short.outcome.map(|o| (o.code, o.message, o.traceback)), Some(("device_out_of_memory".into(), told.in_words(), "what step lacked".into())));

        // Each rank was given 2 GiB of the 64 GiB of RAM that Cozy has for it. The machine may have had less by then.
        for (id, limit, shared) in [(7, 2 * GIB, true), (8, GIB, false)] {
            sp.short_on_next_invoke.lock().unwrap().insert(gpu_id(0), ends("failed", Shortage { limit: Some(limit), ..Shortage::of(Memory::Ram, ShortAt::GpuFull) }, None));
            sp.cancel_next_invoke_quiescent.lock().unwrap().insert(gpu_id(1));
            let short = submit_c2_job(&sched, id, 2, gang.clone(), make_gang_payload("r0-short-of-ram", "minimax-h3"), true).unwrap().short.unwrap();
            assert_eq!((short.share, short.limit), if shared { (Some(limit), None) } else { (None, Some(limit)) });
        }
        assert!(wait_until(Duration::from_secs(3), || { let occ = sched.gpu_occupancy(); occ.len() == 2 && occ.iter().all(|o| !o.out_of_service && !o.busy && o.worker_incarnation == 1) }));

        // Rank 0 clean cancel + follower poisoned still surfaces the follower error and clears liveness synchronously.
        sp.cancel_next_invoke_quiescent.lock().unwrap().insert(gpu_id(0));
        sp.fail_next_invoke_poisoned.lock().unwrap().insert(gpu_id(1));
        let err = submit_c2_job(&sched, 4, 2, gang, make_gang_payload("cr422-r0-cancel-r1-poison", "minimax-h3"), true)
            .expect_err("poisoned follower during cancel must surface follower error");
        let werr = err.get_ref().and_then(|i| i.downcast_ref::<WorkerCallError>()).expect("WorkerCallError");
        assert_eq!(werr.refusal_code.as_deref(), Some("cuda_context_poisoned"));
        assert!(!sched.is_worker_alive(&gpu_id(1), 1));
        assert!(wait_until(Duration::from_secs(3), || { let occ = sched.gpu_occupancy(); occ.len() == 2 && occ[0].worker_incarnation == 1 && !occ[1].out_of_service && occ[1].worker_incarnation == 2 }));
        sched.stop();
    }

    #[test]
    fn a_queued_job_starts_once_another_program_frees_the_gpu() {
        let sp = MockSpawner::new();
        let gpus = vec![GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 12 * GIB }];
        let sched = NodeScheduler::boot(gpus, PairwiseTopology::SingleGpu, Arc::new(HostRamBudget::new(64 * GIB)), sp.clone()).expect("boot");
        assert!(wait_until(Duration::from_secs(3), || sched.gpu_occupancy().first().is_some_and(|o| !o.out_of_service && o.worker_incarnation == 1)));
        let held = GpuResidency { gpu: gpu_id(0), worker_incarnation: 1, nvml_free_bytes: GIB, varena_reclaimable_bytes: 2 * GIB, quiescent: true, ..Default::default() };
        sp.push_unsolicited_residency(&gpu_id(0), 1, held);
        assert!(wait_until(Duration::from_secs(2), || sched.gpu_status_overlays().get(&gpu_id(0)).is_some_and(|o| o.nvml_free_bytes == GIB)));

        let (reply, rx) = mpsc::channel();
        let spec = JobSpec { id: JobId(1), model_key: "qwen4".into(), allowed_widths: vec![1], per_rank_vram_bytes: 9 * GIB, needs_vram_bytes: Some(9 * GIB), ..JobSpec::default() };
        let meta = JobMeta::default();
        sched.submit_job(spec, meta, JobAction::GangInvoke { payload: make_gang_payload("held", "qwen4"), reply });
        assert!(wait_until(Duration::from_secs(2), || !sched.short_of_memory.read().unwrap().is_empty()), "nothing waits for memory");

        sched.free_memory_read(vec![(gpu_id(0), FreeMemory { asked: Instant::now(), free: 6 * GIB, used: 6 * GIB, others: None })]);
        assert!(rx.recv_timeout(Duration::from_millis(100)).is_err(), "it started without the memory it needs");
        assert_eq!(sched.short_of_memory(JobId(1)), Some((gpu_id(0), 8 * GIB, 9 * GIB)));
        sched.free_memory_read(vec![(gpu_id(0), FreeMemory { asked: Instant::now(), free: 7 * GIB, used: 5 * GIB, others: None })]);
        assert!(rx.recv_timeout(Duration::from_secs(5)).expect("the queued job never started").expect("the queued job failed").ok);
        sched.stop();
    }

    /// A 24 GiB GPU whose first reading is still to come when `before_first`, and how a job that needs 9 GiB is sent there.
    fn one_gpu(before_first: bool) -> (Arc<MockSpawner>, Arc<NodeScheduler>, impl Fn() -> mpsc::Receiver<io::Result<Frame>>) {
        let sp = MockSpawner::new();
        sp.before_first_reading.store(before_first, Ordering::Release);
        let gpus = vec![GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 24 * GIB }];
        let sched = NodeScheduler::boot(gpus, PairwiseTopology::SingleGpu, Arc::new(HostRamBudget::new(64 * GIB)), sp.clone()).expect("boot");
        let sends = Arc::clone(&sched);
        let send = move || {
            let (reply, rx) = mpsc::channel();
            let spec = JobSpec { id: JobId(1), model_key: "m".into(), allowed_widths: vec![1], per_rank_vram_bytes: 9 * GIB, needs_vram_bytes: Some(9 * GIB), ..JobSpec::default() };
            sends.submit_job(spec, JobMeta::default(), JobAction::GangInvoke { payload: make_gang_payload("r1", "m"), reply });
            rx
        };
        (sp, sched, send)
    }

    /// cr-506: another program took the memory since the worker's last report, while no job waited.
    #[test]
    fn a_job_is_placed_by_the_latest_reading() {
        let (sp, sched, send) = one_gpu(false);
        assert!(wait_until(Duration::from_secs(3), || sched.gpu_occupancy().first().is_some_and(|o| !o.out_of_service)));
        sp.push_unsolicited_residency(&gpu_id(0), 1, GpuResidency { gpu: gpu_id(0), worker_incarnation: 1, nvml_free_bytes: 20 * GIB, quiescent: true, ..Default::default() });
        assert!(wait_until(Duration::from_secs(2), || sched.gpu_status_overlays().get(&gpu_id(0)).is_some_and(|o| o.nvml_free_bytes == 20 * GIB)));
        sched.free_memory_read(vec![(gpu_id(0), FreeMemory { asked: Instant::now(), free: 2 * GIB, used: 22 * GIB, others: None })]);
        let rx = send();
        assert!(rx.recv_timeout(Duration::from_millis(300)).is_err(), "sent to a GPU another program holds");
        assert_eq!(sched.short_of_memory(JobId(1)), Some((gpu_id(0), 2 * GIB, 9 * GIB)));
        sched.free_memory_read(vec![(gpu_id(0), FreeMemory { asked: Instant::now(), free: 20 * GIB, used: 4 * GIB, others: None })]);
        assert!(rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap().ok);
        sched.stop();
    }

    /// What the worker let go of since a reading is in its report alone: counted with that reading, it would count twice.
    #[test]
    fn a_reading_from_before_the_workers_report_is_not_used() {
        let (sp, sched, send) = one_gpu(false);
        assert!(wait_until(Duration::from_secs(3), || sched.gpu_occupancy().first().is_some_and(|o| !o.out_of_service)));
        let asked = Instant::now();
        sp.push_unsolicited_residency(&gpu_id(0), 1, GpuResidency { gpu: gpu_id(0), worker_incarnation: 1, nvml_free_bytes: GIB, varena_reclaimable_bytes: 7 * GIB, quiescent: true, ..Default::default() });
        assert!(wait_until(Duration::from_secs(2), || sched.gpu_status_overlays().get(&gpu_id(0)).is_some_and(|o| o.nvml_free_bytes == GIB)));
        sched.free_memory_read(vec![(gpu_id(0), FreeMemory { asked: asked, free: 8 * GIB, used: 16 * GIB, others: None })]);
        let rx = send();
        assert!(rx.recv_timeout(Duration::from_millis(300)).is_err(), "sent with 8 GiB, and it needs 9");
        sched.free_memory_read(vec![(gpu_id(0), FreeMemory { asked: Instant::now(), free: 2 * GIB, used: 22 * GIB, others: None })]);
        assert!(rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap().ok);
        sched.stop();
    }

    /// cr-506: a worker is up before its GPU was ever read.
    #[test]
    fn no_job_is_sent_before_the_first_reading() {
        let (sp, sched, send) = one_gpu(true);
        let rx = send();
        assert!(wait_until(Duration::from_secs(3), || !sp.spawns.lock().unwrap().is_empty()));
        sched.free_memory_read(vec![]);
        assert!(rx.recv_timeout(Duration::from_millis(300)).is_err(), "sent before anyone knew what is free");
        sp.before_first_reading.store(false, Ordering::Release);
        sched.free_memory_read(vec![(gpu_id(0), FreeMemory { asked: Instant::now(), free: 2 * GIB, used: 22 * GIB, others: None })]);
        assert!(wait_until(Duration::from_secs(3), || sched.short_of_memory(JobId(1)) == Some((gpu_id(0), 2 * GIB, 9 * GIB))));
        assert!(rx.recv_timeout(Duration::from_millis(100)).is_err(), "sent to a GPU another program holds");
        sched.free_memory_read(vec![(gpu_id(0), FreeMemory { asked: Instant::now(), free: 20 * GIB, used: 4 * GIB, others: None })]);
        assert!(rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap().ok);
        sched.stop();
    }

    /// The driver doesn't list a worker that hasn't used its GPU: what a run may need there is known all the same.
    #[test]
    fn a_job_no_card_can_hold_ends_before_any_job_ran() {
        let (_sp, sched, _) = one_gpu(false);
        let (reply, rx) = mpsc::channel();
        let spec = JobSpec { id: JobId(1), model_key: "m".into(), allowed_widths: vec![1], needs_vram_bytes: Some(23 * GIB), ..JobSpec::default() };
        sched.free_memory_read(vec![(gpu_id(0), FreeMemory { asked: Instant::now(), free: 20 * GIB, used: 2 * GIB, others: None })]);
        sched.submit_job(spec, JobMeta::default(), JobAction::GangInvoke { payload: make_gang_payload("r1", "m"), reply });
        let ended = rx.recv_timeout(Duration::from_secs(3)).expect("it waits for what no card has").unwrap_err().to_string();
        assert!(ended.contains("it needs 23.00 GiB free, and 22.00 GiB is the most"), "{ended}");
        sched.stop();
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum LetsGo { Evicted, OneModel, AfterItsRun }

    /// Another program holds 15 of 24 GiB, Cozy's idle models 7, and a run waits for 10. While the worker lets go of the 7, a reading
    /// that already holds them arrives before the worker's report; with `behind`, the scheduler handles it only after the worker's answer.
    fn a_run_waits_while_a_worker_lets_go(how: LetsGo, behind: bool) {
        let sp = MockSpawner::new();
        let gpus = vec![GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 24 * GIB }];
        let sched = NodeScheduler::boot(gpus, PairwiseTopology::SingleGpu, Arc::new(HostRamBudget::new(64 * GIB)), sp.clone()).expect("boot");
        assert!(wait_until(Duration::from_secs(3), || sched.gpu_occupancy().first().is_some_and(|o| !o.out_of_service && o.worker_incarnation == 1)));
        let send = |id: u64, need: u64, payload: Box<GangInvokePayload>| {
            let (reply, rx) = mpsc::channel();
            let spec = JobSpec { id: JobId(id), model_key: "m".into(), allowed_widths: vec![1], per_rank_vram_bytes: need, needs_vram_bytes: Some(need), ..JobSpec::default() };
            let meta = JobMeta::default();
            sched.submit_job(spec, meta, JobAction::GangInvoke { payload, reply });
            rx
        };
        let report = |free: u64, reclaimable: u64| GpuResidency {
            gpu: gpu_id(0), worker_incarnation: 1, nvml_free_bytes: free * GIB, varena_reclaimable_bytes: reclaimable * GIB, quiescent: true, ..Default::default()
        };
        let pid = sched.gpu_occupancy()[0].worker_pid.expect("pid");
        assert!(send(1, GIB, make_gang_payload("r1", "m")).recv_timeout(Duration::from_secs(5)).unwrap().unwrap().ok);
        sp.push_unsolicited_residency(&gpu_id(0), 1, report(2, 7));
        assert!(wait_until(Duration::from_secs(2), || sched.gpu_status_overlays().get(&gpu_id(0)).is_some_and(|o| o.nvml_free_bytes == 2 * GIB)));

        // 1: the scheduler stops after its next event; 2: it has stopped; 3: it goes on.
        let stall = Arc::new(AtomicU64::new(0));
        let at = Arc::clone(&stall);
        sched.set_wake_callback(Arc::new(move || {
            if at.compare_exchange(1, 2, Ordering::AcqRel, Ordering::Acquire).is_ok() {
                wait_until(Duration::from_secs(10), || at.load(Ordering::Acquire) == 3);
            }
        }));
        let (sampler, worker, at, emptied) = (Arc::clone(&sched), sp.clone(), Arc::clone(&stall), report(9, 0));
        let let_go = Box::new(move || {
            assert!(wait_until(Duration::from_secs(2), || !sampler.short_of_memory.read().unwrap().is_empty()), "nothing waits for memory");
            if behind {
                at.store(1, Ordering::Release);
                sampler.update_warm_models(gpu_id(0), 1, vec![]);
                assert!(wait_until(Duration::from_secs(2), || at.load(Ordering::Acquire) == 2), "the scheduler didn't stop");
            }
            sampler.free_memory_read(vec![(gpu_id(0), FreeMemory { asked: Instant::now(), free: 9 * GIB, used: 15 * GIB, others: None })]);
            if !behind {
                std::thread::sleep(Duration::from_millis(200));
            }
            worker.push_unsolicited_residency(&gpu_id(0), 1, emptied);
        });
        let busy = (how == LetsGo::AfterItsRun).then(|| {
            let ((in_tx, in_rx), (go_tx, go_rx)) = (mpsc::channel(), mpsc::channel::<()>());
            let (in_tx, go_rx) = (Mutex::new(in_tx), Mutex::new(go_rx));
            sp.request_on_next_invoke.lock().unwrap().insert(gpu_id(0));
            let mut payload = make_gang_payload("r2", "m");
            payload.on_request = Some(Arc::new(move |_, frame, _, _| {
                let _ = in_tx.lock().unwrap().send(());
                let _ = go_rx.lock().unwrap().recv();
                Ok(device_executor::SeamReply::Immediate(Answer::ok(frame.seq), device_executor::SeamAttachments::none()))
            }));
            let run = send(2, GIB, payload);
            in_rx.recv_timeout(Duration::from_secs(3)).expect("entered Invoke");
            (run, go_tx)
        });
        let rx = send(3, 10 * GIB, make_gang_payload("r3", "m"));
        sp.hello_hooks.lock().unwrap().insert(gpu_id(0), let_go);
        match how {
            LetsGo::Evicted => assert_eq!(sched.evict_idle_workers(), 1),
            LetsGo::OneModel => assert!(sched.release_constructions(pid, &["idle".into()])),
            LetsGo::AfterItsRun => assert!(!sched.release_constructions(pid, &["idle".into()])),
        }
        stall.store(3, Ordering::Release);
        if let Some((run, go_tx)) = busy {
            let _ = go_tx.send(());
            assert!(run.recv_timeout(Duration::from_secs(5)).unwrap().unwrap().ok);
        }
        assert!(rx.recv_timeout(Duration::from_millis(700)).is_err(), "{how:?}, behind={behind}: sent with 9 GiB free, and it needs 10");
        assert!(sp.hello_hooks.lock().unwrap().is_empty(), "the worker let go of nothing");
        // The other program ends.
        assert!(wait_until(Duration::from_secs(2), || {
            sched.free_memory_read(vec![(gpu_id(0), FreeMemory { asked: Instant::now(), free: 20 * GIB, used: 4 * GIB, others: None })]);
            sched.short_of_memory.read().unwrap().is_empty()
        }), "{how:?}, behind={behind}: never started");
        assert!(rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap().ok);
        sched.stop();
    }

    #[test]
    fn memory_an_idle_worker_lets_go_of_is_counted_once() {
        a_run_waits_while_a_worker_lets_go(LetsGo::Evicted, false);
        a_run_waits_while_a_worker_lets_go(LetsGo::OneModel, false);
    }

    #[test]
    fn a_model_a_busy_worker_lets_go_of_is_counted_once() {
        a_run_waits_while_a_worker_lets_go(LetsGo::AfterItsRun, false);
    }

    #[test]
    fn a_reading_handled_after_an_evicted_worker_answered_counts_once() {
        a_run_waits_while_a_worker_lets_go(LetsGo::Evicted, true);
    }

    #[test]
    fn a_reading_handled_after_a_model_was_let_go_counts_once() {
        a_run_waits_while_a_worker_lets_go(LetsGo::OneModel, true);
    }

    #[test]
    fn poisoned_varena_residency_report_kills_and_respawns_worker_unblocking_queue() {
        let sp = MockSpawner::new();
        let gpus = vec![GpuDeviceInfo {
            gpu: gpu_id(0),
            ordinal: 0,
            total_vram_bytes: 12 * GIB,
        }];
        let sched = NodeScheduler::boot(
            gpus,
            PairwiseTopology::SingleGpu,
            Arc::new(HostRamBudget::new(64 * GIB)),
            sp.clone(),
        )
        .expect("boot");
        assert!(wait_until(Duration::from_secs(3), || {
            sched
                .gpu_occupancy()
                .first()
                .is_some_and(|o| !o.out_of_service && o.worker_incarnation == 1)
        }));

        // Idle GPU reports low free VRAM + 0 reclaimable so a 10 GiB job queues.
        sp.push_unsolicited_residency(
            &gpu_id(0),
            1,
            GpuResidency {
                gpu: gpu_id(0),
                local_ordinal: 0,
                worker_incarnation: 1,
                nvml_free_bytes: 1 * GIB,
                varena_reclaimable_bytes: 0,
                quiescent: true,
                ..Default::default()
            },
        );
        assert!(wait_until(Duration::from_secs(2), || {
            sched
                .gpu_status_overlays()
                .get(&gpu_id(0))
                .is_some_and(|o| o.telemetry_reported && o.nvml_free_bytes == 1 * GIB)
        }));

        let (tx, rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(1),
                priority: Priority::Normal,
                model_key: "flux3-klein".into(),
                allowed_widths: vec![1],
                per_rank_vram_bytes: 10 * GIB,
                needs_vram_bytes: Some(10 * GIB),
                per_rank_host_ram_bytes: 2 * GIB,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: make_gang_payload("poison-unblock", "flux3-klein"),
                reply: tx,
            },
        );
        std::thread::sleep(Duration::from_millis(40));
        assert!(
            rx.try_recv().is_err(),
            "10 GiB job must remain queued while GPU 0 reports 1 GiB free + 0 reclaimable"
        );

        // Worker emits `ResidencyReport` with `varena_poisoned: true` (e.g. CUDA fence failure
        // during `Release`). Even with high `nvml_free_bytes`, NodeScheduler MUST kill incarnation 1
        // WITHOUT dispatching onto it, respawn healthy incarnation 2, and serve the queued job on 2.
        sp.push_unsolicited_residency(
            &gpu_id(0),
            1,
            GpuResidency {
                gpu: gpu_id(0),
                local_ordinal: 0,
                worker_incarnation: 1,
                nvml_free_bytes: 11 * GIB,
                varena_reclaimable_bytes: 0,
                quiescent: true,
                varena_poisoned: true,
                ..Default::default()
            },
        );
        assert!(
            wait_until(Duration::from_secs(3), || {
                sched
                    .gpu_occupancy()
                    .first()
                    .is_some_and(|o| !o.out_of_service && o.worker_incarnation == 2)
            }),
            "poisoned varena ResidencyReport must kill inc 1 and respawn inc 2"
        );
        let reply = rx
            .recv_timeout(Duration::from_secs(5))
            .expect("queued job must unblock after poisoned worker respawns")
            .expect("queued job must succeed on fresh incarnation 2");
        assert!(reply.ok);
        let loads = sp.loads_seen.lock().unwrap();
        assert!(
            !loads.iter().any(|(_, inc, _, _)| *inc == 1),
            "poisoned incarnation 1 must NEVER receive a queued job dispatch: {loads:?}"
        );
        assert!(
            loads
                .iter()
                .any(|(g, inc, c, _)| *g == gpu_id(0) && *inc == 2 && c == "flux3-klein"),
            "queued job must execute on fresh incarnation 2: {loads:?}"
        );
        sched.stop();
    }

    #[test]
    fn parked_rank_child_refusal_preserves_other_scopes_and_replays() {
        let gpus = (0..2).map(|i| GpuDeviceInfo {
            gpu: gpu_id(i),
            ordinal: i,
            total_vram_bytes: 24 * GIB,
        }).collect();
        let sched = NodeScheduler::boot(
            gpus, PairwiseTopology::NvSwitchFull, Arc::new(HostRamBudget::new(64 * GIB)), MockSpawner::new(),
        ).unwrap();
        assert!(wait_until(Duration::from_secs(3), || {
            let occupancy = sched.gpu_occupancy();
            occupancy.len() == 2 && occupancy.iter().all(|o| !o.out_of_service)
        }));
        let submit = |id: u64, run_key: RunKey, parent_run_key: Option<RunKey>| {
            let child = parent_run_key.is_some();
            let (tx, rx) = mpsc::channel();
            sched.submit_job(JobSpec {
                id: JobId(id),
                priority: Priority::Normal,
                allowed_widths: vec![if child { 2 } else { 1 }],
                is_gang_capable: child,
                per_rank_vram_bytes: 4 * GIB,
                ..JobSpec::default()
            }, JobMeta {
                run_key: Some(run_key),
                parent_run_key,
                ..Default::default()
            }, JobAction::OnDispatch(Box::new(move |r| { let _ = tx.send(r); })));
            rx
        };
        let parent_key = RunKey::new(Some("one".into()), "parent");
        let parent = submit(1, parent_key.clone(), None).recv_timeout(Duration::from_secs(3)).unwrap().unwrap();
        let own = submit(2, RunKey::new(Some("one".into()), "child"), Some(parent_key.clone()));
        let other = submit(3, RunKey::new(Some("two".into()), "child"), Some(RunKey::new(Some("two".into()), "parent")));
        sched.release_parent_gpu_for_child_wait(parent_key.clone(), "t".into()).unwrap();
        assert!(matches!(own.recv_timeout(Duration::from_secs(3)), Ok(Err(reason)) if reason.contains("parked parent")));
        assert!(matches!(other.try_recv(), Err(mpsc::TryRecvError::Empty)));
        sched.reacquire_parent_gpu_after_child_wait(parent_key, "t".into()).unwrap();
        parent.finish(true, "");
        let grant = other.recv_timeout(Duration::from_secs(3)).unwrap().unwrap();
        assert!(grant.has_permanent_workers());
        assert_eq!(grant.width(), 2);
        grant.finish(true, "");
        let replay = sched.replay(None).unwrap();
        assert!(replay.mismatches.is_empty() && replay.hash_matches);
        sched.stop();
    }

    #[test]
    fn single_gpu_parent_release_runs_concurrent_join_children_cancels_cleanly_and_propagates_poison() {
        let sp = MockSpawner::new();
        let budget = Arc::new(HostRamBudget::new(64 * GIB));
        let sched = NodeScheduler::boot(
            vec![GpuDeviceInfo {
                gpu: gpu_id(0),
                ordinal: 0,
                total_vram_bytes: 24 * GIB,
            }],
            PairwiseTopology::SingleGpu,
            budget,
            sp.clone(),
        )
        .unwrap();
        assert!(wait_until(Duration::from_secs(3), || {
            sched
                .gpu_occupancy()
                .first()
                .is_some_and(|o| !o.out_of_service && o.worker_incarnation == 1)
        }));

        // 1. Parent holds GPU-0 -> releases GPU -> two concurrent `join(c1, c2)` children execute
        //    on GPU-0 (with `has_permanent_workers() == false` so parked worker-0 never deadlocks!)
        //    -> parent reacquires cleanly while c2 finishes, and WAL replay matches!
        let parent_key = RunKey::new(None, "run-parent-1");
        let (ptx, prx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(100),
                priority: Priority::Normal,
                model_key: "parent-model".into(),
                allowed_widths: vec![1],
                per_rank_vram_bytes: 6 * GIB,
                per_rank_host_ram_bytes: 4 * GIB,
                ..JobSpec::default()
            },
            JobMeta {
                run_key: Some(parent_key.clone()),
                ..Default::default()
            },
            JobAction::OnDispatch(Box::new(move |r| {
                let _ = ptx.send(r);
            })),
        );
        let parent_grant = prx
            .recv_timeout(Duration::from_secs(3))
            .expect("parent grant")
            .expect("parent ok");
        assert!(parent_grant.has_permanent_workers());

        // Release parent's GPU lane for child wait.
        sched
            .release_parent_gpu_for_child_wait(parent_key.clone(), "tok-join".into())
            .expect("parent GPU release must succeed");

        // Submit two concurrent children (modeling `join(c1, c2)`).
        let (c1_tx, c1_rx) = mpsc::channel();
        let (c2_tx, c2_rx) = mpsc::channel();
        for (cid, tx) in [(JobId(101), c1_tx), (JobId(102), c2_tx)] {
            sched.submit_job(
                JobSpec {
                    id: cid,
                    priority: Priority::Normal,
                    model_key: "child-model".into(),
                    allowed_widths: vec![1],
                    per_rank_vram_bytes: 6 * GIB,
                    per_rank_host_ram_bytes: 4 * GIB,
                    ..JobSpec::default()
                },
                JobMeta {
                    run_key: Some(RunKey::new(None, format!("run-child-{}", cid.0))),
                    parent_run_key: Some(parent_key.clone()),
                    ..Default::default()
                },
                JobAction::OnDispatch(Box::new(move |r| {
                    let _ = tx.send(r);
                })),
            );
        }

        // Child 1 dispatches immediately onto GPU-0 as standalone (not parked permanent worker).
        let g1 = c1_rx
            .recv_timeout(Duration::from_secs(3))
            .expect("child 1 grant")
            .expect("child 1 ok");
        assert_eq!(g1.gang_gpus, vec![gpu_id(0)]);
        assert!(
            !g1.has_permanent_workers(),
            "child on suspended parent GPU must not target parked permanent worker"
        );
        g1.finish(true, "");

        // Child 2 dispatches next on GPU-0.
        let g2 = c2_rx
            .recv_timeout(Duration::from_secs(3))
            .expect("child 2 grant")
            .expect("child 2 ok");
        assert_eq!(g2.gang_gpus, vec![gpu_id(0)]);
        assert!(!g2.has_permanent_workers());

        // Start parent reacquire in background while child 2 still runs: must block until g2 finishes!
        let sched_reacq = Arc::clone(&sched);
        let pk_reacq = parent_key.clone();
        let reacq_thr = std::thread::spawn(move || {
            sched_reacq.reacquire_parent_gpu_after_child_wait(pk_reacq, "tok-join".into())
        });
        std::thread::sleep(Duration::from_millis(30));
        assert!(
            !reacq_thr.is_finished(),
            "parent reacquire must wait until child 2 finishes on GPU-0"
        );
        g2.finish(true, "");
        reacq_thr
            .join()
            .unwrap()
            .expect("parent reacquire must succeed once child 2 finishes");

        // 2. Child cancel leaves parent healthy and able to reacquire cleanly.
        sched
            .release_parent_gpu_for_child_wait(parent_key.clone(), "tok-cancel".into())
            .expect("second release succeeds");
        let (c3_tx, c3_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(103),
                priority: Priority::Normal,
                model_key: "child-cancel".into(),
                allowed_widths: vec![1],
                per_rank_vram_bytes: 4 * GIB,
                per_rank_host_ram_bytes: 2 * GIB,
                ..JobSpec::default()
            },
            JobMeta {
                run_key: Some(RunKey::new(None, "run-child-103")),
                parent_run_key: Some(parent_key.clone()),
                ..Default::default()
            },
            JobAction::OnDispatch(Box::new(move |r| {
                let _ = c3_tx.send(r);
            })),
        );
        let g3 = c3_rx
            .recv_timeout(Duration::from_secs(3))
            .expect("child 3 grant")
            .expect("child 3 ok");
        sched.cancel_job(JobId(103), "user canceled child");
        g3.finish(false, "canceled");
        sched
            .reacquire_parent_gpu_after_child_wait(parent_key.clone(), "tok-cancel".into())
            .expect("parent must reacquire cleanly after child cancel");

        // 3. Poisoned GPU fault while parent is suspended -> reacquire fails loudly!
        sched
            .release_parent_gpu_for_child_wait(parent_key.clone(), "tok-poison".into())
            .expect("third release succeeds");
        sched.gpu_fault(gpu_id(0), "xid 79 hardware fault");
        let err = sched
            .reacquire_parent_gpu_after_child_wait(parent_key, "tok-poison".into())
            .expect_err("poisoned GPU fault must fail reacquire loudly");
        assert!(
            err.contains("gpu_hardware_fault") || err.contains("xid 79"),
            "reacquire error must propagate GPU fault reason, got: {err}"
        );
        parent_grant.finish(false, "gpu faulted");

        let replay = sched.replay(None).expect("WAL replay must succeed");
        assert!(
            replay.mismatches.is_empty() && replay.hash_matches,
            "WAL replay must be 100% deterministic: {replay:?}"
        );
        sched.stop();
    }

    #[test]
    fn shell_resolves_grandchild_caller_through_ancestor_run_keys_and_replays_wal() {
        // GEMINI-NEXT-11 §4 #5 Hang 1 end-to-end in Reactor/WAL:
        // GPU parent -> intermediate CPU workflow (absent from NodeScheduler active_jobs) ->
        // Normal-priority GPU grandchild linked via `ancestor_run_keys`.
        let sp = MockSpawner::new();
        let budget = Arc::new(HostRamBudget::new(64 * GIB));
        let sched = NodeScheduler::boot(
            vec![GpuDeviceInfo {
                gpu: gpu_id(0),
                ordinal: 0,
                total_vram_bytes: 24 * GIB,
            }],
            PairwiseTopology::SingleGpu,
            budget,
            sp,
        )
        .unwrap();
        assert!(wait_until(Duration::from_secs(3), || {
            sched
                .gpu_occupancy()
                .first()
                .is_some_and(|o| !o.out_of_service && o.worker_incarnation == 1)
        }));

        let parent_key = RunKey::new(None, "run-gpu-parent");
        let cpu_wf_key = RunKey::new(None, "run-cpu-workflow");
        let (ptx, prx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(200),
                priority: Priority::Normal,
                model_key: "parent-model".into(),
                allowed_widths: vec![1],
                per_rank_vram_bytes: 6 * GIB,
                per_rank_host_ram_bytes: 4 * GIB,
                ..JobSpec::default()
            },
            JobMeta {
                run_key: Some(parent_key.clone()),
                ..Default::default()
            },
            JobAction::OnDispatch(Box::new(move |r| {
                let _ = ptx.send(r);
            })),
        );
        let parent_grant = prx
            .recv_timeout(Duration::from_secs(3))
            .expect("parent grant")
            .expect("parent ok");

        // Report 6 GiB free VRAM + 12 GiB reclaimable on parked permanent worker.
        sched.residency_report(
            gpu_id(0),
            1,
            executor_api::GpuResidency {
                gpu: gpu_id(0),
                local_ordinal: 0,
                worker_incarnation: 1,
                nvml_free_bytes: 6 * GIB,
                varena_pinned_bytes: 6 * GIB,
                varena_reclaimable_bytes: 12 * GIB,
                ..Default::default()
            },
        );
        sched
            .release_parent_gpu_for_child_wait(parent_key.clone(), "tok-h1".into())
            .expect("parent GPU release must succeed");

        // Oversized grandchild (10 GiB > 6 GiB free) whose immediate parent is the deviceless CPU
        // workflow MUST still link to `parent_key` via `ancestor_run_keys` and fail cleanly!
        let (big_tx, big_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(201),
                priority: Priority::Normal,
                model_key: "oversized-grandchild".into(),
                allowed_widths: vec![1],
                per_rank_vram_bytes: 10 * GIB,
                needs_vram_bytes: Some(10 * GIB),
                per_rank_host_ram_bytes: 2 * GIB,
                ..JobSpec::default()
            },
            JobMeta {
                run_key: Some(RunKey::new(None, "run-grandchild-big")),
                parent_run_key: Some(cpu_wf_key.clone()),
                ancestor_run_keys: vec![cpu_wf_key.clone(), parent_key.clone()],
                ..Default::default()
            },
            JobAction::OnDispatch(Box::new(move |r| {
                let _ = big_tx.send(r);
            })),
        );
        let big_err = match big_rx
            .recv_timeout(Duration::from_secs(3))
            .expect("oversized grandchild must fail promptly without deadlocking")
        {
            Err(err) => err,
            Ok(grant) => {
                grant.finish(false, "unexpected grant");
                panic!("oversized grandchild must be refused");
            }
        };
        assert!(
            big_err.contains("insufficient GPU memory"),
            "expected insufficient GPU memory refusal, got: {big_err}"
        );

        // Smaller grandchild (4 GiB <= 6 GiB free) with Background priority runs cleanly as
        // standalone on GPU-0, then parent reacquires cleanly and WAL replay matches!
        let (ok_tx, ok_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(202),
                priority: Priority::Batch,
                model_key: "small-grandchild".into(),
                allowed_widths: vec![1],
                per_rank_vram_bytes: 4 * GIB,
                per_rank_host_ram_bytes: 2 * GIB,
                ..JobSpec::default()
            },
            JobMeta {
                run_key: Some(RunKey::new(None, "run-grandchild-ok")),
                parent_run_key: Some(cpu_wf_key.clone()),
                ancestor_run_keys: vec![cpu_wf_key, parent_key.clone()],
                ..Default::default()
            },
            JobAction::OnDispatch(Box::new(move |r| {
                let _ = ok_tx.send(r);
            })),
        );
        let gc_grant = ok_rx
            .recv_timeout(Duration::from_secs(3))
            .expect("small grandchild grant")
            .expect("small grandchild ok");
        assert!(!gc_grant.has_permanent_workers());
        gc_grant.finish(true, "");

        sched
            .reacquire_parent_gpu_after_child_wait(parent_key, "tok-h1".into())
            .expect("parent must reacquire cleanly");
        parent_grant.finish(true, "");

        let replay = sched.replay(None).expect("WAL replay must succeed");
        assert!(
            replay.mismatches.is_empty() && replay.hash_matches,
            "WAL replay must be 100% deterministic: {replay:?}"
        );
        sched.stop();
    }

    #[test]
    fn cl1495_shutdown_with_reason_never_deadlocks_while_writer_locked_and_clears_in_flight() {
        let (tx, _rx) = platform::ipc::pair().expect("ipc pair");
        let shutdown_stream = tx.try_clone().ok().map(Arc::new);
        let stderr_from = Arc::new(AtomicU64::new(0));
        let in_flight_counter = Arc::new(AtomicUsize::new(0));
        let client = WorkerClient {
            gpu: gpu_id(0),
            incarnation: 1,
            birth: None,
            writer: Arc::new(Mutex::new(tx)),
            shutdown_stream,
            pending_replies: Arc::new(Mutex::new(Vec::new())),
            callbacks: Arc::new(Mutex::new(BTreeMap::new())),
            setup_lock: Arc::new(Mutex::new(())),
            started_context: Arc::new(Mutex::new(None)),
            reused: Arc::new(AtomicBool::new(false)),
            loaded: Arc::new(Mutex::new(BTreeSet::new())),
            wasm_loaded: Arc::new(Mutex::new(BTreeSet::new())),
            unconfirmed_unloads: Arc::new(Mutex::new(BTreeSet::new())),
            resident: Default::default(),
            alive: Arc::new(AtomicBool::new(true)),
            stderr_from: Arc::clone(&stderr_from),
            progress_counter: Arc::new(AtomicU64::new(0)),
            in_flight_requests: Arc::clone(&in_flight_counter),
            live_external_vram_cap: Arc::new(AtomicU64::new(0)),
            pushed_vram_cap: Arc::new(AtomicU64::new(0)),
            exit_evidence: Arc::new(WorkerExitSlot::new(
                false,
                PathBuf::new(),
                stderr_from,
                None,
            )),
        };

        // Simulate a pending deferred child request holding an `InFlightRequestGuard` and a
        // stalled `AnswerPush` thread holding `client.writer.lock()` indefinitely.
        let guard = Arc::new(Mutex::new(Some(InFlightRequestGuard::enter(&in_flight_counter))));
        assert_eq!(in_flight_counter.load(Ordering::Acquire), 1);
        let (rep_tx, rep_rx) = mpsc::channel();
        client.pending_replies.lock().unwrap().push(PendingReply {
            expected_reply: "invoke",
            request_id: Some("req-stall".into()),
            tx: rep_tx,
            wake: None,
        });
        client.callbacks.lock().unwrap().insert(
            "req-stall".into(),
            RankCallbacks {
                rank: 0,
                job_id: JobId(1),
                on_progress: None,
                on_request: None,
                gang_progress: None,
                active: Arc::new(AtomicBool::new(true)),
                in_flight_guards: Arc::new(Mutex::new(vec![guard])),
                paused_state: Arc::new(Mutex::new(None)),
            },
        );

        let (locked_tx, locked_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let writer_holder = Arc::clone(&client.writer);
        let holder_thr = std::thread::spawn(move || {
            let _held = writer_holder.lock().unwrap();
            let _ = locked_tx.send(());
            let _ = release_rx.recv();
        });
        locked_rx.recv_timeout(Duration::from_secs(2)).expect("writer locked");

        // Reactor calls `shutdown_with_reason` WHILE `writer` mutex is held: MUST NOT deadlock!
        let t0 = Instant::now();
        client.shutdown_with_reason("worker stalled");
        assert!(
            t0.elapsed() < Duration::from_millis(500),
            "shutdown_with_reason blocked on writer mutex ({:?})",
            t0.elapsed()
        );
        assert!(rep_rx.try_recv().is_ok(), "pending reply must wake immediately");
        assert_eq!(
            in_flight_counter.load(Ordering::Acquire),
            0,
            "shutdown must clear leaked in_flight_requests back to 0"
        );

        let _ = release_tx.send(());
        holder_thr.join().unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn arbiter_full_lifecycle_grant_yield_resize_zero_evict_reacquire_complete_and_idle_release() {
        use crate::arbiter_client::{
            ClientMsg, LeasePriority, ServerMsg, read_frame, write_frame,
        };
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-full.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let spawner = MockSpawner::new();
        spawner.behaviors.lock().unwrap().insert(
            gpu_id(1),
            MockWorkerBehavior {
                yield_at_step: Some((4, 20)),
                ..Default::default()
            },
        );
        spawner.behaviors.lock().unwrap().insert(
            gpu_id(0),
            MockWorkerBehavior {
                yield_at_step: Some((4, 20)),
                ..Default::default()
            },
        );

        let (yield_ready_tx, yield_ready_rx) = mpsc::channel::<()>();
        let (events_tx, events_rx) = mpsc::channel::<String>();
        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            assert!(matches!(hello, ClientMsg::Hello { protocol_version: 1, .. }));
            let _ = events_tx.send("hello".into());
            write_frame(
                &mut stream,
                &ServerMsg::Welcome {
                    protocol_version: 1,
                    server_version: "mock-arbiter/1".into(),
                    heartbeat_interval_ms: 40,
                    vram_share_bytes: None,
                    gpus: vec![],
                },
            )
            .unwrap();

            let mut lease_seq = 0u32;
            let mut saw_heartbeat = false;
            let mut saw_released = false;
            let mut saw_final_release = false;
            while let Ok(Some(msg)) = read_frame::<_, ClientMsg>(&mut stream) {
                match msg {
                    ClientMsg::Heartbeat { .. } => {
                        saw_heartbeat = true;
                    }
                    ClientMsg::AcquireLease {
                        request_id,
                        priority,
                        ..
                    } => {
                        lease_seq += 1;
                        assert_eq!(priority, LeasePriority::Regular);
                        let _ = events_tx.send(format!("acquire-{lease_seq}"));
                        if lease_seq == 1 {
                            // Grant GPU ordinal 1 with a 6 GiB VRAM cap first!
                            write_frame(
                                &mut stream,
                                &ServerMsg::Grant {
                                    request_id,
                                    lease_id: "lease-1".into(),
                                    gpu_indices: vec![1],
                                    vram_cap_bytes: 6 * GIB,
                                    time_slice_ms: 10_000,
                                },
                            )
                            .unwrap();
                            // Wait until the job is actively denoising on GPU 1, then send Yield.
                            yield_ready_rx
                                .recv_timeout(Duration::from_secs(5))
                                .expect("job should start running on GPU 1");
                            write_frame(
                                &mut stream,
                                &ServerMsg::Yield {
                                    lease_id: "lease-1".into(),
                                    deadline_ms: 5_000,
                                    reason: "peer_turn".into(),
                                    gpu_indices: vec![],
                                    gpu_uuids: vec![],
                                },
                            )
                            .unwrap();
                        } else if lease_seq == 2 {
                            assert!(saw_released, "re-acquire must arrive strictly AFTER Released");
                            // Grant GPU ordinal 0 with a 10 GiB VRAM cap for resume!
                            write_frame(
                                &mut stream,
                                &ServerMsg::Grant {
                                    request_id,
                                    lease_id: "lease-2".into(),
                                    gpu_indices: vec![0],
                                    vram_cap_bytes: 10 * GIB,
                                    time_slice_ms: 10_000,
                                },
                            )
                            .unwrap();
                        }
                    }
                    ClientMsg::Released {
                        lease_id,
                        resumable,
                        vram_bytes_remaining,
                    } => {
                        assert_eq!(lease_id, "lease-1");
                        assert!(resumable, "checkpointed yield must report resumable=true");
                        assert_eq!(vram_bytes_remaining, 0);
                        saw_released = true;
                        let _ = events_tx.send("released-1".into());
                    }
                    ClientMsg::Release {
                        lease_id,
                        vram_bytes_remaining,
                    } => {
                        assert_eq!(lease_id, "lease-2");
                        assert_eq!(vram_bytes_remaining, 0);
                        saw_final_release = true;
                        let _ = events_tx.send("release-2".into());
                        break;
                    }
                    ClientMsg::Hello { .. }
                    | ClientMsg::PartialReleased { .. }
                    | ClientMsg::VramShrunk { .. } => {}
                }
            }
            (saw_heartbeat, saw_released, saw_final_release)
        });

        let gpus = vec![
            GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 24 * GIB },
            GpuDeviceInfo { gpu: gpu_id(1), ordinal: 1, total_vram_bytes: 24 * GIB },
        ];
        let sched = NodeScheduler::boot(
            gpus,
            PairwiseTopology::NvSwitchFull,
            Arc::new(HostRamBudget::new(128 * GIB)),
            spawner.clone(),
        )
        .expect("boot");
        assert!(wait_until(Duration::from_secs(3), || {
            sched.gpu_occupancy().iter().filter(|o| !o.out_of_service).count() == 2
        }));

        let mut cfg = ArbiterClientConfig::new(&sock);
        cfg.idle_vram_release = Some(Duration::from_millis(40));
        let _arbiter = sched.attach_arbiter(cfg, None, None).expect("attach arbiter");

        // Report non-zero resident VRAM on GPU 1 so we verify eviction zeroes it.
        spawner.push_unsolicited_residency(
            &gpu_id(1),
            1,
            GpuResidency {
                gpu: gpu_id(1),
                local_ordinal: 1,
                worker_incarnation: 1,
                nvml_free_bytes: 18 * GIB,
                varena_reclaimable_bytes: 4 * GIB,
                varena_pinned_bytes: 2 * GIB,
                ..Default::default()
            },
        );

        let (reply_tx, reply_rx) = mpsc::channel();
        let mut spec = JobSpec {
            id: JobId(42),
            priority: Priority::Normal,
            model_key: "model-h3".into(),
            allowed_widths: vec![1],
            per_rank_vram_bytes: 8 * GIB,
            concurrent_vram_bytes: 14 * GIB,
            per_rank_host_ram_bytes: 2 * GIB,
            total_steps: Some(20),
            yieldable: true,
            ..JobSpec::default()
        };
        spec.is_gang_capable = false;
        let payload = make_gang_payload("run-bg-arbiter", "model-h3");
        sched.submit_job(
            spec,
            JobMeta::default(),
            JobAction::GangInvoke {
                payload,
                reply: reply_tx,
            },
        );

        // Wait until the job is running on GPU 1, then release the server to send Yield.
        assert!(wait_until(Duration::from_secs(3), || {
            spawner
                .invokes_seen
                .lock()
                .unwrap()
                .iter()
                .any(|(g, _, _, _)| *g == gpu_id(1))
        }));
        yield_ready_tx.send(()).unwrap();

        // Job yields on GPU 1, drops weights, sends Released, re-acquires lease-2 on GPU 0, resumes, and completes!
        let frame = reply_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("job reply")
            .expect("job succeeded after yield + re-acquire");
        assert_eq!(frame.outcome.as_ref().map(|o| o.terminal.as_str()), Some("succeeded"));

        // Verify Start.gpu_memory_limit and Invoke.vram_budget received the exact granted caps!
        let start_caps = spawner.start_vram_limits_seen.lock().unwrap().clone();
        assert!(
            start_caps.contains(&(gpu_id(1), Some(6 * GIB))),
            "GPU 1 Start must receive 6 GiB arbiter cap: {start_caps:?}"
        );
        assert!(
            start_caps.contains(&(gpu_id(0), Some(10 * GIB))),
            "GPU 0 Start must receive 10 GiB arbiter cap: {start_caps:?}"
        );
        let invoke_caps = spawner.invoke_vram_budgets_seen.lock().unwrap().clone();
        assert!(
            invoke_caps.contains(&(gpu_id(1), Some(6 * GIB))),
            "GPU 1 Invoke must receive 6 GiB arbiter cap: {invoke_caps:?}"
        );
        assert!(
            invoke_caps.contains(&(gpu_id(0), Some(10 * GIB))),
            "GPU 0 Invoke must receive 10 GiB arbiter cap: {invoke_caps:?}"
        );

        // Verify Yield command (Resize W -> 0) and checkpoint resume bytes!
        assert!(
            spawner
                .yield_cmds_seen
                .lock()
                .unwrap()
                .iter()
                .any(|(g, req, _)| *g == gpu_id(1) && req == "job-42"),
            "expected Yield command on GPU 1"
        );
        let resumed = spawner.resumed_with.lock().unwrap().clone();
        assert_eq!(resumed.len(), 1);
        assert_eq!(resumed[0].0, gpu_id(0));
        assert_eq!(resumed[0].3, b"mock-step-4");

        // Wait for voluntary idle Release of lease-2 after completion.
        let mut trace = Vec::new();
        for _ in 0..5 {
            trace.push(events_rx.recv_timeout(Duration::from_secs(3)).expect("trace event"));
        }
        assert_eq!(
            trace,
            vec!["hello", "acquire-1", "released-1", "acquire-2", "release-2"]
        );

        // Verify both GPU 1 (on Yield) and GPU 0 (on idle VRAM release) retired their workers
        // cleanly back to unleased with zero remaining VRAM.
        assert!(
            sched
                .gpu_occupancy()
                .iter()
                .all(|o| !o.out_of_service && o.worker_incarnation == 0),
            "expected all GPUs unleased after Yield + idle release: {:?}",
            sched.gpu_occupancy()
        );
        assert_eq!(sched.reported_vram_used_bytes(), 0);
        assert!(sched.active_external_lease().is_none());

        sched.stop();
        let (saw_hb, saw_rel, saw_final) = srv.join().unwrap();
        assert!(saw_hb, "expected periodic Heartbeat frames");
        assert!(saw_rel);
        assert!(saw_final);
    }

    #[cfg(unix)]
    #[test]
    fn arbiter_scheduler_denied_retry_cancel_and_park_now_drain_cleanly() {
        use crate::arbiter_client::{ClientMsg, ServerMsg, read_frame, write_frame};
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-deny-park.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let spawner = MockSpawner::new();
        spawner.behaviors.lock().unwrap().insert(
            gpu_id(0),
            MockWorkerBehavior {
                yield_at_step: Some((3, 10)),
                ..Default::default()
            },
        );

        let (park_ready_tx, park_ready_rx) = mpsc::channel::<()>();
        let (park_release_tx, park_release_rx) = mpsc::channel::<ClientMsg>();
        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::Welcome {
                    protocol_version: 1,
                    server_version: "mock-arbiter/1".into(),
                    heartbeat_interval_ms: 60_000,
                    vram_share_bytes: None,
                    gpus: vec![],
                },
            )
            .unwrap();

            let mut acquires = 0u32;
            while let Ok(Some(msg)) = read_frame::<_, ClientMsg>(&mut stream) {
                match msg {
                    ClientMsg::AcquireLease { request_id, .. } => {
                        acquires += 1;
                        match acquires {
                            // 1st job: Denied with long retry_after_ms -> canceled by scheduler!
                            1 => {
                                write_frame(
                                    &mut stream,
                                    &ServerMsg::Denied {
                                        request_id,
                                        reason: "busy_long".into(),
                                        retry_after_ms: Some(60_000),
                                    },
                                )
                                .unwrap();
                            }
                            // 2nd job: transient Denied(15ms), then Grant -> then ParkNow while active!
                            2 => {
                                write_frame(
                                    &mut stream,
                                    &ServerMsg::Denied {
                                        request_id,
                                        reason: "busy_brief".into(),
                                        retry_after_ms: Some(15),
                                    },
                                )
                                .unwrap();
                            }
                            3 => {
                                write_frame(
                                    &mut stream,
                                    &ServerMsg::Grant {
                                        request_id,
                                        lease_id: "lease-park".into(),
                                        gpu_indices: vec![0],
                                        vram_cap_bytes: 8 * GIB,
                                        time_slice_ms: 10_000,
                                    },
                                )
                                .unwrap();
                                park_ready_rx
                                    .recv_timeout(Duration::from_secs(5))
                                    .expect("job 2 running");
                                write_frame(
                                    &mut stream,
                                    &ServerMsg::ParkNow {
                                        reason: "coordinator_shutdown".into(),
                                    },
                                )
                                .unwrap();
                            }
                            _ => {}
                        }
                    }
                    ClientMsg::Release { .. } => {
                        let _ = park_release_tx.send(msg);
                        break;
                    }
                    _ => {}
                }
            }
            acquires
        });

        let gpus = vec![GpuDeviceInfo {
            gpu: gpu_id(0),
            ordinal: 0,
            total_vram_bytes: 24 * GIB,
        }];
        let sched = NodeScheduler::boot(
            gpus,
            PairwiseTopology::SingleGpu,
            Arc::new(HostRamBudget::new(64 * GIB)),
            spawner.clone(),
        )
        .expect("boot");
        assert!(wait_until(Duration::from_secs(3), || {
            sched.gpu_occupancy().iter().filter(|o| !o.out_of_service).count() == 1
        }));

        let (park_cb_tx, park_cb_rx) = mpsc::channel::<String>();
        let park_cb_tx = Mutex::new(Some(park_cb_tx));
        let on_park: Arc<dyn Fn(&str) -> bool + Send + Sync> = Arc::new(move |reason| {
            if let Some(tx) = park_cb_tx.lock().unwrap().take() {
                let _ = tx.send(reason.to_owned());
            }
            true
        });
        let mut cfg = ArbiterClientConfig::new(&sock);
        cfg.max_backoff = Duration::from_secs(60);
        let arbiter = sched.attach_arbiter(cfg, Some(on_park), None).expect("attach arbiter");

        // 1. Job 1 hits Denied(60s), then scheduler cancels Job 1 -> backoff interrupts immediately.
        let (r1_tx, r1_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(101),
                priority: Priority::Normal,
                model_key: "m1".into(),
                allowed_widths: vec![1],
                per_rank_vram_bytes: 4 * GIB,
                per_rank_host_ram_bytes: GIB,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: make_gang_payload("run-fast-1", "m1"),
                reply: r1_tx,
            },
        );
        std::thread::sleep(Duration::from_millis(40));
        let t_cancel = Instant::now();
        sched.cancel_job(JobId(101), "user_canceled");
        let err1 = r1_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("canceled job must settle promptly")
            .unwrap_err();
        assert!(err1.to_string().contains("user_canceled"));
        assert!(t_cancel.elapsed() < Duration::from_secs(2));

        // 2. Job 2 retries past transient Denied(15ms) -> Grant("lease-park") -> starts running -> ParkNow!
        let (r2_tx, _r2_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(102),
                priority: Priority::Normal,
                model_key: "m2".into(),
                allowed_widths: vec![1],
                per_rank_vram_bytes: 4 * GIB,
                per_rank_host_ram_bytes: GIB,
                total_steps: Some(10),
                yieldable: true,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: make_gang_payload("run-bg-park", "m2"),
                reply: r2_tx,
            },
        );
        assert!(wait_until(Duration::from_secs(3), || {
            !spawner.invokes_seen.lock().unwrap().is_empty()
        }));
        park_ready_tx.send(()).unwrap();

        // ParkNow cooperatively pauses the active job, evicts weights, sends Release, and invokes on_park!
        let rel = park_release_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("ParkNow must drain and send Release");
        assert_eq!(
            rel,
            ClientMsg::Release {
                lease_id: "lease-park".into(),
                vram_bytes_remaining: 0,
            }
        );
        let park_reason = park_cb_rx
            .recv_timeout(Duration::from_secs(3))
            .expect("on_park callback must fire");
        assert_eq!(park_reason, "coordinator_shutdown");
        assert!(arbiter.is_parked());

        sched.stop();
        assert_eq!(srv.join().unwrap(), 3);
    }

    #[cfg(unix)]
    #[test]
    fn arbiter_wal_replay_parity_idle_none_no_wedge_vram_min_and_lease_upgrade() {
        use crate::arbiter_client::{ClientMsg, ServerMsg, read_frame, write_frame};
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-p0-p1.sock");
        let wal_path = dir.path().join("scheduler-wal.sqlite3");
        let listener = UnixListener::bind(&sock).unwrap();

        let spawner = MockSpawner::new();
        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::Welcome {
                    protocol_version: 1,
                    server_version: "mock/1".into(),
                    heartbeat_interval_ms: 60_000,
                    vram_share_bytes: None,
                    gpus: vec![],
                },
            )
            .unwrap();

            let mut lease_seq = 0u32;
            let mut released_ids = Vec::new();
            while let Ok(Some(msg)) = read_frame::<_, ClientMsg>(&mut stream) {
                match msg {
                    ClientMsg::AcquireLease {
                        request_id,
                        gpu_count,
                        ..
                    } => {
                        lease_seq += 1;
                        if lease_seq == 1 {
                            // Grant 1 GPU with a 16 GiB cap (larger than local 6 GiB limit!).
                            assert_eq!(gpu_count, 1);
                            write_frame(
                                &mut stream,
                                &ServerMsg::Grant {
                                    request_id,
                                    lease_id: "lease-1gpu-16g".into(),
                                    gpu_indices: vec![0],
                                    vram_cap_bytes: 16 * GIB,
                                    time_slice_ms: 30_000,
                                },
                            )
                            .unwrap();
                        } else if lease_seq == 2 {
                            // Upgrade request for 2-GPU gang!
                            assert_eq!(gpu_count, 2, "upgrade must request 2 GPUs");
                            write_frame(
                                &mut stream,
                                &ServerMsg::Grant {
                                    request_id,
                                    lease_id: "lease-2gpu-16g".into(),
                                    gpu_indices: vec![0, 1],
                                    vram_cap_bytes: 16 * GIB,
                                    time_slice_ms: 30_000,
                                },
                            )
                            .unwrap();
                        }
                    }
                    ClientMsg::Release { lease_id, .. } => {
                        released_ids.push(lease_id);
                    }
                    _ => {}
                }
            }
            released_ids
        });

        let gpus = vec![
            GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 24 * GIB },
            GpuDeviceInfo { gpu: gpu_id(1), ordinal: 1, total_vram_bytes: 24 * GIB },
        ];
        let sched = NodeScheduler::boot_with_wal(
            gpus,
            PairwiseTopology::NvSwitchFull,
            Arc::new(HostRamBudget::new(128 * GIB)),
            spawner.clone(),
            Some(wal_path),
            false,
        )
        .expect("boot with wal");
        assert!(wait_until(Duration::from_secs(3), || {
            sched.gpu_occupancy().iter().filter(|o| !o.out_of_service).count() == 2
        }));

        // Idle weight eviction while holding NO lease (`lease_id == None`) must NOT wedge future jobs (`P0-4`)!
        spawner.push_unsolicited_residency(
            &gpu_id(0),
            1,
            GpuResidency {
                gpu: gpu_id(0),
                local_ordinal: 0,
                worker_incarnation: 1,
                nvml_free_bytes: 20 * GIB,
                varena_reclaimable_bytes: 2 * GIB,
                ..Default::default()
            },
        );
        sched.caught_up();

        let mut cfg = ArbiterClientConfig::new(&sock);
        cfg.idle_vram_release = Some(Duration::from_secs(60));
        let _arbiter = sched.attach_arbiter(cfg, None, None).expect("attach arbiter");
        assert!(sched.release_external_lease_if_idle().is_some());

        // 1. Submit 1-GPU job with tighter local 6 GiB cap while arbiter grants 16 GiB (`P1-9`).
        let (r1_tx, r1_rx) = mpsc::channel();
        let mut p1 = make_gang_payload("run-cap-6g", "m-cap");
        p1.start_template.gpu_memory_limit = Some(6 * GIB);
        p1.invoke_template.vram_budget = Some(6 * GIB);
        sched.submit_job(
            JobSpec {
                id: JobId(201),
                priority: Priority::Normal,
                model_key: "m-cap".into(),
                allowed_widths: vec![1],
                per_rank_vram_bytes: 4 * GIB,
                per_rank_host_ram_bytes: GIB,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: p1,
                reply: r1_tx,
            },
        );
        let f1 = r1_rx.recv_timeout(Duration::from_secs(5)).expect("job 201").unwrap();
        assert_eq!(f1.outcome.as_ref().map(|o| o.terminal.as_str()), Some("succeeded"));
        // Verify tighter 6 GiB local limit was NOT clobbered by 16 GiB arbiter grant!
        assert!(
            spawner
                .start_vram_limits_seen
                .lock()
                .unwrap()
                .contains(&(gpu_id(0), Some(6 * GIB)))
        );
        assert!(
            spawner
                .invoke_vram_budgets_seen
                .lock()
                .unwrap()
                .contains(&(gpu_id(0), Some(6 * GIB)))
        );

        // 2. Engine still holds idle 1-GPU lease-1gpu-16g; submit 2-GPU gang job -> triggers
        //    voluntary upgrade Release(lease-1gpu-16g) + re-acquire Grant(lease-2gpu-16g) (`P1-9`)!
        let (r2_tx, r2_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(202),
                priority: Priority::Normal,
                model_key: "m-gang".into(),
                allowed_widths: vec![2],
                is_gang_capable: true,
                explicit_width: true,
                per_rank_vram_bytes: 4 * GIB,
                per_rank_host_ram_bytes: GIB,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: make_gang_payload("run-2gpu", "m-gang"),
                reply: r2_tx,
            },
        );
        let f2 = r2_rx.recv_timeout(Duration::from_secs(5)).expect("job 202").unwrap();
        assert_eq!(f2.outcome.as_ref().map(|o| o.terminal.as_str()), Some("succeeded"));

        // 3. Trigger voluntary idle lease release (WAL transition `P0-1`) and verify WAL replay parity!
        let idle_rel = sched.release_external_lease_if_idle();
        assert!(matches!(idle_rel, Some((Some(ref id), _)) if id == "lease-2gpu-16g"));
        let report = sched.replay(None).expect("WAL replay");
        assert!(
            report.hash_matches && report.mismatches.is_empty(),
            "WAL replay must match post_state_hash bit-for-bit after idle lease release: {report:?}"
        );

        sched.stop();
        let released = srv.join().unwrap();
        assert!(
            released.iter().any(|id| id == "lease-1gpu-16g"),
            "expected upgrade Release for lease-1gpu-16g: {released:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn arbiter_disconnect_fails_closed_and_park_now_concurrent_with_stop_never_deadlocks() {
        use crate::arbiter_client::{ClientMsg, ServerMsg, read_frame, write_frame};
        use std::os::unix::net::UnixListener;

        // Part A: Transient arbiter disconnect pauses the active GPU job cleanly (WITHOUT failing
        // paused or queued jobs), reconnects via bounded backoff, re-acquires a lease, and resumes
        // the paused job to completion (`#6231` Fix #1).
        {
            let dir = tempfile::tempdir().unwrap();
            let sock = dir.path().join("arbiter-reconnect-resume.sock");
            let listener = UnixListener::bind(&sock).unwrap();
            let spawner = MockSpawner::new();
            spawner.behaviors.lock().unwrap().insert(
                gpu_id(0),
                MockWorkerBehavior {
                    yield_at_step: Some((4, 20)),
                    ..Default::default()
                },
            );

            let (drop_tx, drop_rx) = mpsc::channel::<()>();
            let srv = std::thread::spawn(move || {
                // Connection 1: grant lease-1, then abruptly close socket while job is running!
                {
                    let (mut stream, _) = listener.accept().unwrap();
                    let _hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
                    write_frame(
                        &mut stream,
                        &ServerMsg::Welcome {
                            protocol_version: 1,
                            server_version: "mock/1".into(),
                            heartbeat_interval_ms: 60_000,
                            vram_share_bytes: None,
                            gpus: vec![],
                        },
                    )
                    .unwrap();
                    if let Ok(Some(ClientMsg::AcquireLease { request_id, .. })) =
                        read_frame::<_, ClientMsg>(&mut stream)
                    {
                        write_frame(
                            &mut stream,
                            &ServerMsg::Grant {
                                request_id,
                                lease_id: "lease-before-eof".into(),
                                gpu_indices: vec![0],
                                vram_cap_bytes: 8 * GIB,
                                time_slice_ms: 10_000,
                            },
                        )
                        .unwrap();
                    }
                    let _ = drop_rx.recv_timeout(Duration::from_secs(3));
                    let _ = stream.shutdown(std::net::Shutdown::Both);
                    drop(stream); // Abrupt EOF!
                }

                // Connection 2: accept automatic reconnect and grant fresh lease-2 so paused job resumes!
                let (mut stream, _) = listener.accept().unwrap();
                let _hello2: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
                write_frame(
                    &mut stream,
                    &ServerMsg::Welcome {
                        protocol_version: 1,
                        server_version: "mock/2".into(),
                        heartbeat_interval_ms: 60_000,
                        vram_share_bytes: None,
                        gpus: vec![],
                    },
                )
                .unwrap();
                while let Ok(Some(msg)) = read_frame::<_, ClientMsg>(&mut stream) {
                    if let ClientMsg::AcquireLease { request_id, .. } = msg {
                        write_frame(
                            &mut stream,
                            &ServerMsg::Grant {
                                request_id,
                                lease_id: "lease-after-eof".into(),
                                gpu_indices: vec![0],
                                vram_cap_bytes: 8 * GIB,
                                time_slice_ms: 10_000,
                            },
                        )
                        .unwrap();
                    }
                }
            });

            let sched = NodeScheduler::boot(
                vec![GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 24 * GIB }],
                PairwiseTopology::SingleGpu,
                Arc::new(HostRamBudget::new(64 * GIB)),
                spawner.clone(),
            )
            .expect("boot");
            assert!(wait_until(Duration::from_secs(3), || {
                sched.gpu_occupancy().iter().filter(|o| !o.out_of_service).count() == 1
            }));
            let _arbiter = sched
                .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
                .expect("attach");

            // Submit a yieldable job; once running, drop the arbiter socket mid-step.
            let (r1_tx, r1_rx) = mpsc::channel();
            let mut spec = JobSpec {
                id: JobId(301),
                priority: Priority::Normal,
                model_key: "m-reconnect".into(),
                allowed_widths: vec![1],
                per_rank_vram_bytes: 4 * GIB,
                per_rank_host_ram_bytes: GIB,
                total_steps: Some(20),
                yieldable: true,
                ..JobSpec::default()
            };
            spec.is_gang_capable = false;
            sched.submit_job(
                spec,
                JobMeta::default(),
                JobAction::GangInvoke {
                    payload: make_gang_payload("run-bg-reconnect", "m-reconnect"),
                    reply: r1_tx,
                },
            );
            assert!(wait_until(Duration::from_secs(3), || {
                !spawner.invokes_seen.lock().unwrap().is_empty()
            }));

            // Drop socket #1 while job 301 is running -> pauses at step boundary, reconnects,
            // re-acquires lease-after-eof, resumes from checkpoint, and completes succeeded!
            drop_tx.send(()).unwrap();
            let frame = r1_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("paused job must resume and finish after arbiter reconnects")
                .expect("job 301 must not fail on transient arbiter disconnect");
            assert_eq!(
                frame.outcome.as_ref().map(|o| o.terminal.as_str()),
                Some("succeeded")
            );
            assert!(
                spawner
                    .resumed_with
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|(_, _, _, bytes)| bytes == b"mock-step-4"),
                "job 301 must have paused and resumed from checkpoint after disconnect"
            );

            sched.stop();
            srv.join().unwrap();
        }

        // Part B: ParkNow calling `sched.stop()` concurrently with external `sched.stop()` never deadlocks (`P0-5`).
        {
            let dir = tempfile::tempdir().unwrap();
            let sock = dir.path().join("arbiter-park-stop.sock");
            let listener = UnixListener::bind(&sock).unwrap();
            let spawner = MockSpawner::new();

            let srv = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let _hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
                write_frame(
                    &mut stream,
                    &ServerMsg::Welcome {
                        protocol_version: 1,
                        server_version: "mock/1".into(),
                        heartbeat_interval_ms: 60_000,
                        vram_share_bytes: None,
                        gpus: vec![],
                    },
                )
                .unwrap();
                write_frame(
                    &mut stream,
                    &ServerMsg::ParkNow {
                        reason: "concurrent_stop_test".into(),
                    },
                )
                .unwrap();
                while let Ok(Some(_)) = read_frame::<_, ClientMsg>(&mut stream) {}
            });

            let sched = NodeScheduler::boot(
                vec![GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 24 * GIB }],
                PairwiseTopology::SingleGpu,
                Arc::new(HostRamBudget::new(64 * GIB)),
                spawner,
            )
            .expect("boot");
            let (done_tx, done_rx) = mpsc::channel();
            let sched_for_park = Arc::clone(&sched);
            let on_park: Arc<dyn Fn(&str) -> bool + Send + Sync> = Arc::new(move |_| {
                sched_for_park.stop();
                let _ = done_tx.send(());
                true
            });
            let _arbiter = sched
                .attach_arbiter(ArbiterClientConfig::new(&sock), Some(on_park), None)
                .expect("attach");
            done_rx
                .recv_timeout(Duration::from_secs(3))
                .expect("detached park shutdown calling sched.stop() must complete without deadlock");
            sched.stop();
            srv.join().unwrap();
        }

        // Part C1: External `Yield` with short `deadline_ms` NEVER force-cancels a progressing run
        // on elapsed time (`#6231` Fix #2) — it waits for the active step to finish cleanly before
        // emitting `Released`.
        {
            let dir = tempfile::tempdir().unwrap();
            let sock = dir.path().join("arbiter-no-elapsed-kill.sock");
            let listener = UnixListener::bind(&sock).unwrap();
            let spawner = MockSpawner::new();
            spawner.behaviors.lock().unwrap().insert(
                gpu_id(0),
                MockWorkerBehavior {
                    hold_before_reply_ms: 150,
                    ..Default::default()
                },
            );
            let (yield_tx, yield_rx) = mpsc::channel::<()>();

            let srv = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let _hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
                write_frame(
                    &mut stream,
                    &ServerMsg::Welcome {
                        protocol_version: 1,
                        server_version: "mock/1".into(),
                        heartbeat_interval_ms: 60_000,
                        vram_share_bytes: None,
                        gpus: vec![],
                    },
                )
                .unwrap();
                if let Ok(Some(ClientMsg::AcquireLease { request_id, .. })) =
                    read_frame::<_, ClientMsg>(&mut stream)
                {
                    write_frame(
                        &mut stream,
                        &ServerMsg::Grant {
                            request_id,
                            lease_id: "lease-progress".into(),
                            gpu_indices: vec![0],
                            vram_cap_bytes: 8 * GIB,
                            time_slice_ms: 10_000,
                        },
                    )
                    .unwrap();
                }
                let _ = yield_rx.recv_timeout(Duration::from_secs(3));
                write_frame(
                    &mut stream,
                    &ServerMsg::Yield {
                        lease_id: "lease-progress".into(),
                        deadline_ms: 25,
                        reason: "preempt".into(),
                        gpu_indices: vec![],
                        gpu_uuids: vec![],
                    },
                )
                .unwrap();
                loop {
                    match read_frame::<_, ClientMsg>(&mut stream) {
                        Ok(Some(ClientMsg::Released {
                            lease_id,
                            vram_bytes_remaining,
                            ..
                        })) => return (lease_id, vram_bytes_remaining),
                        Ok(Some(_)) => continue,
                        _ => panic!("expected ClientMsg::Released"),
                    }
                }
            });

            let sched = NodeScheduler::boot(
                vec![GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 24 * GIB }],
                PairwiseTopology::SingleGpu,
                Arc::new(HostRamBudget::new(64 * GIB)),
                spawner.clone(),
            )
            .expect("boot");
            assert!(wait_until(Duration::from_secs(3), || {
                sched.gpu_occupancy().iter().filter(|o| !o.out_of_service).count() == 1
            }));
            let _arbiter = sched
                .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
                .expect("attach");

            let (r_tx, r_rx) = mpsc::channel();
            sched.submit_job(
                JobSpec {
                    id: JobId(303),
                    priority: Priority::Normal,
                    model_key: "m-progress".into(),
                    allowed_widths: vec![1],
                    per_rank_vram_bytes: 4 * GIB,
                    per_rank_host_ram_bytes: GIB,
                    ..JobSpec::default()
                },
                JobMeta::default(),
                JobAction::GangInvoke {
                    payload: make_gang_payload("run-progress", "m-progress"),
                    reply: r_tx,
                },
            );
            assert!(wait_until(Duration::from_secs(3), || {
                !spawner.invokes_seen.lock().unwrap().is_empty()
            }));

            // Send Yield with deadline_ms=25ms while the active 150ms step is progressing.
            yield_tx.send(()).unwrap();
            let frame = r_rx
                .recv_timeout(Duration::from_secs(3))
                .expect("progressing step must finish without elapsed-time kill")
                .expect("progressing step ok");
            assert_eq!(
                frame.outcome.as_ref().map(|o| o.terminal.as_str()),
                Some("succeeded")
            );
            let (rel_lease, vram_rem) = srv.join().unwrap();
            assert_eq!(rel_lease, "lease-progress");
            assert_eq!(vram_rem, 0);
            sched.stop();
        }

        // Part C2: `NodeScheduler::stop()` during an active yield wakes `handle_external_yield` on
        // `arbiter-ops` and completes promptly without hanging (`#6231` Fix #5).
        {
            let dir = tempfile::tempdir().unwrap();
            let sock = dir.path().join("arbiter-fast-stop.sock");
            let listener = UnixListener::bind(&sock).unwrap();
            let spawner = MockSpawner::new();
            let (yield_tx, yield_rx) = mpsc::channel::<()>();

            let srv = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let _hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
                write_frame(
                    &mut stream,
                    &ServerMsg::Welcome {
                        protocol_version: 1,
                        server_version: "mock/1".into(),
                        heartbeat_interval_ms: 60_000,
                        vram_share_bytes: None,
                        gpus: vec![],
                    },
                )
                .unwrap();
                if let Ok(Some(ClientMsg::AcquireLease { request_id, .. })) =
                    read_frame::<_, ClientMsg>(&mut stream)
                {
                    write_frame(
                        &mut stream,
                        &ServerMsg::Grant {
                            request_id,
                            lease_id: "lease-stop-yield".into(),
                            gpu_indices: vec![0],
                            vram_cap_bytes: 8 * GIB,
                            time_slice_ms: 10_000,
                        },
                    )
                    .unwrap();
                }
                let _ = yield_rx.recv_timeout(Duration::from_secs(3));
                let _ = write_frame(
                    &mut stream,
                    &ServerMsg::Yield {
                        lease_id: "lease-stop-yield".into(),
                        deadline_ms: 60_000,
                        reason: "preempt".into(),
                        gpu_indices: vec![],
                        gpu_uuids: vec![],
                    },
                );
                while let Ok(Some(_)) = read_frame::<_, ClientMsg>(&mut stream) {}
            });

            let sched = NodeScheduler::boot(
                vec![GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 24 * GIB }],
                PairwiseTopology::SingleGpu,
                Arc::new(HostRamBudget::new(64 * GIB)),
                spawner,
            )
            .expect("boot");
            assert!(wait_until(Duration::from_secs(3), || {
                sched.gpu_occupancy().iter().filter(|o| !o.out_of_service).count() == 1
            }));
            let _arbiter = sched
                .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
                .expect("attach");

            let (grant_tx, grant_rx) = mpsc::channel();
            sched.submit_job(
                JobSpec {
                    id: JobId(305),
                    priority: Priority::Normal,
                    model_key: "held-grant".into(),
                    allowed_widths: vec![1],
                    per_rank_vram_bytes: 4 * GIB,
                    per_rank_host_ram_bytes: GIB,
                    ..JobSpec::default()
                },
                JobMeta::default(),
                JobAction::OnDispatch(Box::new(move |res| {
                    let _ = grant_tx.send(res);
                })),
            );
            let grant = grant_rx
                .recv_timeout(Duration::from_secs(3))
                .expect("grant dispatch")
                .expect("grant ok");

            // Send Yield so `arbiter-ops` enters `handle_external_yield` and waits for `grant`.
            yield_tx.send(()).unwrap();
            std::thread::sleep(Duration::from_millis(40));

            let t0 = Instant::now();
            sched.stop();
            assert!(
                t0.elapsed() < Duration::from_secs(2),
                "NodeScheduler::stop() must wake active yield and finish promptly, took {:?}",
                t0.elapsed()
            );
            drop(grant);
            srv.join().unwrap();
        }

        // Part D: Deferred `idle_exit_timeout` clears the client's park fence and wakes
        // `NodeScheduler` via `InboxMsg::RetryExternalLease` so a GPU job submitted during the
        // deferral window dispatches immediately instead of stranding in `queued` (`P1-2`).
        {
            let dir = tempfile::tempdir().unwrap();
            let sock = dir.path().join("arbiter-p1-2-defer.sock");
            let listener = UnixListener::bind(&sock).unwrap();
            let spawner = MockSpawner::new();

            let srv = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let _hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
                write_frame(
                    &mut stream,
                    &ServerMsg::Welcome {
                        protocol_version: 1,
                        server_version: "mock/1".into(),
                        heartbeat_interval_ms: 60_000,
                        vram_share_bytes: None,
                        gpus: vec![],
                    },
                )
                .unwrap();
                while let Ok(Some(msg)) = read_frame::<_, ClientMsg>(&mut stream) {
                    if let ClientMsg::AcquireLease { request_id, .. } = msg {
                        write_frame(
                            &mut stream,
                            &ServerMsg::Grant {
                                request_id,
                                lease_id: "lease-after-defer".into(),
                                gpu_indices: vec![0],
                                vram_cap_bytes: 8 * GIB,
                                time_slice_ms: 10_000,
                            },
                        )
                        .unwrap();
                    }
                }
            });

            let sched = NodeScheduler::boot(
                vec![GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 24 * GIB }],
                PairwiseTopology::SingleGpu,
                Arc::new(HostRamBudget::new(64 * GIB)),
                spawner,
            )
            .expect("boot");
            assert!(wait_until(Duration::from_secs(3), || {
                sched.gpu_occupancy().iter().filter(|o| !o.out_of_service).count() == 1
            }));

            let (job_res_tx, job_res_rx) = mpsc::channel();
            let job_res_tx = Mutex::new(Some(job_res_tx));
            let sched_for_defer = Arc::clone(&sched);
            let deferred_once = AtomicBool::new(false);
            let on_park: Arc<dyn Fn(&str) -> bool + Send + Sync> = Arc::new(move |reason| {
                if reason == "idle_exit_timeout" && !deferred_once.swap(true, Ordering::AcqRel) {
                    // Submit a GPU job WHILE the client is still marked parked for idle_exit,
                    // flush the reactor inbox so it definitely lands in `queued` under the park
                    // fence, then return `false` to defer idle_exit (`P1-2`).
                    if let Some(reply) = job_res_tx.lock().unwrap().take() {
                        sched_for_defer.submit_job(
                            JobSpec {
                                id: JobId(304),
                                priority: Priority::Normal,
                                model_key: "m-after-defer".into(),
                                allowed_widths: vec![1],
                                per_rank_vram_bytes: 4 * GIB,
                                per_rank_host_ram_bytes: GIB,
                                ..JobSpec::default()
                            },
                            JobMeta::default(),
                            JobAction::GangInvoke {
                                payload: make_gang_payload("run-after-defer", "m-after-defer"),
                                reply,
                            },
                        );
                        sched_for_defer.caught_up();
                    }
                    return false;
                }
                true
            });

            let mut cfg = ArbiterClientConfig::new(&sock);
            cfg.idle_exit = Some(Duration::from_millis(20));
            let _arbiter = sched
                .attach_arbiter(cfg, Some(on_park), None)
                .expect("attach");

            let frame = job_res_rx
                .recv_timeout(Duration::from_secs(3))
                .expect("GPU job submitted during idle_exit deferral must wake and run, not strand")
                .expect("job 304 ok");
            assert_eq!(
                frame.outcome.as_ref().map(|o| o.terminal.as_str()),
                Some("succeeded")
            );

            sched.stop();
            srv.join().unwrap();
        }

        // Part E: Permanent lease denial for oversized Job A fails ONLY Job A and leaves smaller
        // waiting Job B intact to acquire its own lease and succeed (`#6231` Fix #3).
        {
            let dir = tempfile::tempdir().unwrap();
            let sock = dir.path().join("arbiter-single-deny.sock");
            let listener = UnixListener::bind(&sock).unwrap();
            let spawner = MockSpawner::new();

            let (release_deny_tx, release_deny_rx) = mpsc::channel::<()>();
            let srv = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let _hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
                write_frame(
                    &mut stream,
                    &ServerMsg::Welcome {
                        protocol_version: 1,
                        server_version: "mock/1".into(),
                        heartbeat_interval_ms: 60_000,
                        vram_share_bytes: None,
                        gpus: vec![],
                    },
                )
                .unwrap();
                while let Ok(Some(msg)) = read_frame::<_, ClientMsg>(&mut stream) {
                    if let ClientMsg::AcquireLease {
                        request_id,
                        min_vram_bytes,
                        ..
                    } = msg
                    {
                        if min_vram_bytes > 16 * GIB {
                            // Wait until Job B is definitely queued behind Job A before denying A.
                            let _ = release_deny_rx.recv_timeout(Duration::from_secs(3));
                            write_frame(
                                &mut stream,
                                &ServerMsg::Denied {
                                    request_id,
                                    reason: "exceeds_node_vram".into(),
                                    retry_after_ms: None,
                                },
                            )
                            .unwrap();
                        } else {
                            write_frame(
                                &mut stream,
                                &ServerMsg::Grant {
                                    request_id,
                                    lease_id: "lease-job-b".into(),
                                    gpu_indices: vec![0],
                                    vram_cap_bytes: 12 * GIB,
                                    time_slice_ms: 10_000,
                                },
                            )
                            .unwrap();
                        }
                    }
                }
            });

            let sched = NodeScheduler::boot(
                vec![GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 24 * GIB }],
                PairwiseTopology::SingleGpu,
                Arc::new(HostRamBudget::new(64 * GIB)),
                spawner,
            )
            .expect("boot");
            assert!(wait_until(Duration::from_secs(3), || {
                sched.gpu_occupancy().iter().filter(|o| !o.out_of_service).count() == 1
            }));
            let _arbiter = sched
                .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
                .expect("attach");

            // Queue oversized Job A (20 GiB min) first, then smaller Job B (6 GiB min) behind it.
            let (ra_tx, ra_rx) = mpsc::channel();
            let (rb_tx, rb_rx) = mpsc::channel();
            sched.submit_job(
                JobSpec {
                    id: JobId(306),
                    priority: Priority::Interactive,
                    model_key: "m-huge".into(),
                    allowed_widths: vec![1],
                    per_rank_vram_bytes: 20 * GIB,
                    needs_vram_bytes: Some(20 * GIB),
                    per_rank_host_ram_bytes: GIB,
                    ..JobSpec::default()
                },
                JobMeta::default(),
                JobAction::GangInvoke {
                    payload: make_gang_payload("run-huge", "m-huge"),
                    reply: ra_tx,
                },
            );
            sched.submit_job(
                JobSpec {
                    id: JobId(307),
                    priority: Priority::Normal,
                    model_key: "m-small".into(),
                    allowed_widths: vec![1],
                    per_rank_vram_bytes: 6 * GIB,
                    needs_vram_bytes: Some(6 * GIB),
                    per_rank_host_ram_bytes: GIB,
                    ..JobSpec::default()
                },
                JobMeta::default(),
                JobAction::GangInvoke {
                    payload: make_gang_payload("run-small", "m-small"),
                    reply: rb_tx,
                },
            );
            sched.caught_up();
            release_deny_tx.send(()).unwrap();

            // Job A fails with arbiter denial reason; Job B succeeds cleanly!
            let err_a = ra_rx
                .recv_timeout(Duration::from_secs(3))
                .expect("Job A must receive denial failure")
                .unwrap_err();
            assert!(
                err_a.to_string().contains("exceeds_node_vram"),
                "unexpected Job A error: {err_a}"
            );
            let frame_b = rb_rx
                .recv_timeout(Duration::from_secs(3))
                .expect("Job B must not be failed by Job A's denial")
                .expect("Job B ok");
            assert_eq!(
                frame_b.outcome.as_ref().map(|o| o.terminal.as_str()),
                Some("succeeded")
            );

            sched.stop();
            srv.join().unwrap();
        }
    }

    #[cfg(unix)]
    #[test]
    fn arbiter_stale_acquire_done_ignored_and_canceling_target_job_unblocks_smaller_job() {
        use crate::arbiter_client::{ArbiterError, ClientMsg, ServerMsg, read_frame, write_frame};
        use std::os::unix::net::UnixListener;

        // Part 1: Stale `ExternalLeaseAcquireDone` with an old `acquire_seq` does NOT clobber
        // an active newer in-flight acquire or fail the waiting job (`P1`).
        {
            let dir = tempfile::tempdir().unwrap();
            let sock = dir.path().join("arbiter-stale-seq.sock");
            let listener = UnixListener::bind(&sock).unwrap();
            let spawner = MockSpawner::new();

            let (acq_seen_tx, acq_seen_rx) = mpsc::channel::<()>();
            let (allow_grant_tx, allow_grant_rx) = mpsc::channel::<()>();
            let srv = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let _hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
                write_frame(
                    &mut stream,
                    &ServerMsg::Welcome {
                        protocol_version: 1,
                        server_version: "mock/1".into(),
                        heartbeat_interval_ms: 60_000,
                        vram_share_bytes: None,
                        gpus: vec![],
                    },
                )
                .unwrap();
                let mut acq_count = 0usize;
                while let Ok(Some(msg)) = read_frame::<_, ClientMsg>(&mut stream) {
                    if let ClientMsg::AcquireLease { request_id, .. } = msg {
                        acq_count += 1;
                        let _ = acq_seen_tx.send(());
                        let _ = allow_grant_rx.recv_timeout(Duration::from_secs(3));
                        write_frame(
                            &mut stream,
                            &ServerMsg::Grant {
                                request_id,
                                lease_id: format!("lease-seq-{acq_count}"),
                                gpu_indices: vec![0],
                                vram_cap_bytes: 8 * GIB,
                                time_slice_ms: 10_000,
                            },
                        )
                        .unwrap();
                    }
                }
                acq_count
            });

            let sched = NodeScheduler::boot(
                vec![GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 24 * GIB }],
                PairwiseTopology::SingleGpu,
                Arc::new(HostRamBudget::new(64 * GIB)),
                spawner,
            )
            .expect("boot");
            assert!(wait_until(Duration::from_secs(3), || {
                sched.gpu_occupancy().iter().filter(|o| !o.out_of_service).count() == 1
            }));
            let _arbiter = sched
                .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
                .expect("attach");

            let (r_tx, r_rx) = mpsc::channel();
            sched.submit_job(
                JobSpec {
                    id: JobId(401),
                    priority: Priority::Normal,
                    model_key: "m-seq".into(),
                    allowed_widths: vec![1],
                    per_rank_vram_bytes: 4 * GIB,
                    per_rank_host_ram_bytes: GIB,
                    ..JobSpec::default()
                },
                JobMeta::default(),
                JobAction::GangInvoke {
                    payload: make_gang_payload("run-seq", "m-seq"),
                    reply: r_tx,
                },
            );
            acq_seen_rx
                .recv_timeout(Duration::from_secs(3))
                .expect("in-flight acquire_seq=1 must reach mock arbiter");

            // Inject a stale `ExternalLeaseAcquireDone` with mismatched acquire_seq=0 (and a
            // Denied error!) while acquire_seq=1 is active: MUST be ignored completely!
            sched
                .inbox
                .send(InboxMsg::ExternalLeaseAcquireDone {
                    acquire_seq: 0,
                    job_id: JobId(401),
                    result: Err(ArbiterError::Denied {
                        reason: "stale_prior_gen_denial".into(),
                    }),
                })
                .unwrap();
            sched.caught_up();

            // Release the genuine grant for acquire_seq=1: job 401 succeeds and only 1 AcquireLease
            // was ever issued (proving `lease_acquire_in_flight` was NOT clobbered!).
            allow_grant_tx.send(()).unwrap();
            let frame = r_rx
                .recv_timeout(Duration::from_secs(3))
                .expect("job 401 must succeed despite stale ExternalLeaseAcquireDone")
                .expect("job 401 ok");
            assert_eq!(
                frame.outcome.as_ref().map(|o| o.terminal.as_str()),
                Some("succeeded")
            );
            sched.stop();
            assert_eq!(srv.join().unwrap(), 1, "stale completion must not spawn a duplicate AcquireLease");
        }

        // Part 2: Canceling an oversized target Job A while smaller Job B waits immediately
        // cancels Job A's in-flight acquire backoff and unblocks Job B (`P2`).
        {
            let dir = tempfile::tempdir().unwrap();
            let sock = dir.path().join("arbiter-cancel-target.sock");
            let listener = UnixListener::bind(&sock).unwrap();
            let spawner = MockSpawner::new();

            let (huge_denied_tx, huge_denied_rx) = mpsc::channel::<()>();
            let srv = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let _hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
                write_frame(
                    &mut stream,
                    &ServerMsg::Welcome {
                        protocol_version: 1,
                        server_version: "mock/1".into(),
                        heartbeat_interval_ms: 60_000,
                        vram_share_bytes: None,
                        gpus: vec![],
                    },
                )
                .unwrap();
                while let Ok(Some(msg)) = read_frame::<_, ClientMsg>(&mut stream) {
                    if let ClientMsg::AcquireLease {
                        request_id,
                        min_vram_bytes,
                        ..
                    } = msg
                    {
                        if min_vram_bytes > 10 * GIB {
                            // Long 60s retry backoff on oversized Job A!
                            write_frame(
                                &mut stream,
                                &ServerMsg::Denied {
                                    request_id,
                                    reason: "oversized_busy".into(),
                                    retry_after_ms: Some(60_000),
                                },
                            )
                            .unwrap();
                            let _ = huge_denied_tx.send(());
                        } else {
                            write_frame(
                                &mut stream,
                                &ServerMsg::Grant {
                                    request_id,
                                    lease_id: "lease-small-b".into(),
                                    gpu_indices: vec![0],
                                    vram_cap_bytes: 8 * GIB,
                                    time_slice_ms: 10_000,
                                },
                            )
                            .unwrap();
                        }
                    }
                }
            });

            let sched = NodeScheduler::boot(
                vec![GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 24 * GIB }],
                PairwiseTopology::SingleGpu,
                Arc::new(HostRamBudget::new(64 * GIB)),
                spawner,
            )
            .expect("boot");
            assert!(wait_until(Duration::from_secs(3), || {
                sched.gpu_occupancy().iter().filter(|o| !o.out_of_service).count() == 1
            }));
            let mut cfg = ArbiterClientConfig::new(&sock);
            cfg.max_backoff = Duration::from_secs(60);
            let _arbiter = sched.attach_arbiter(cfg, None, None).expect("attach");

            // Submit oversized Job A (20 GiB) first, then smaller Job B (6 GiB) behind it.
            let (ra_tx, ra_rx) = mpsc::channel();
            let (rb_tx, rb_rx) = mpsc::channel();
            sched.submit_job(
                JobSpec {
                    id: JobId(402),
                    priority: Priority::Interactive,
                    model_key: "m-huge-cancel".into(),
                    allowed_widths: vec![1],
                    per_rank_vram_bytes: 20 * GIB,
                    needs_vram_bytes: Some(20 * GIB),
                    per_rank_host_ram_bytes: GIB,
                    ..JobSpec::default()
                },
                JobMeta::default(),
                JobAction::GangInvoke {
                    payload: make_gang_payload("run-huge-cancel", "m-huge-cancel"),
                    reply: ra_tx,
                },
            );
            sched.submit_job(
                JobSpec {
                    id: JobId(403),
                    priority: Priority::Normal,
                    model_key: "m-small-b".into(),
                    allowed_widths: vec![1],
                    per_rank_vram_bytes: 6 * GIB,
                    needs_vram_bytes: Some(6 * GIB),
                    per_rank_host_ram_bytes: GIB,
                    ..JobSpec::default()
                },
                JobMeta::default(),
                JobAction::GangInvoke {
                    payload: make_gang_payload("run-small-b", "m-small-b"),
                    reply: rb_tx,
                },
            );

            // Wait until Job A's acquire is parked inside its 60s retry_after_ms backoff.
            huge_denied_rx
                .recv_timeout(Duration::from_secs(3))
                .expect("Job A should enter 60s Denied backoff");

            // Cancel Job A -> MUST cancel Job A's in-flight 60s acquire immediately so Job B
            // requests its 6 GiB lease and completes within < 2s (not 60s)!
            let t0 = Instant::now();
            sched.cancel_job(JobId(402), "user_canceled");
            let _ = ra_rx.recv_timeout(Duration::from_secs(2));
            let frame_b = rb_rx
                .recv_timeout(Duration::from_secs(3))
                .expect("Job B must not wait 60s behind canceled Job A's acquire")
                .expect("Job B ok");
            assert_eq!(
                frame_b.outcome.as_ref().map(|o| o.terminal.as_str()),
                Some("succeeded")
            );
            assert!(
                t0.elapsed() < Duration::from_secs(3),
                "Job B must unblock promptly after Job A cancel, took {:?}",
                t0.elapsed()
            );

            sched.stop();
            srv.join().unwrap();
        }
    }

    /// Another program that hands out one GPU: it grants each request just what it asks for at least, and tells `heard` what it was sent.
    /// `say` sends a message to the engine; none closes the connection, and it takes the next one.
    #[cfg(unix)]
    fn hands_out(dir: &Path) -> (PathBuf, mpsc::Sender<Option<crate::arbiter_client::ServerMsg>>, mpsc::Receiver<crate::arbiter_client::ClientMsg>) {
        use crate::arbiter_client::{ClientMsg, ServerMsg, read_frame, write_frame};
        let sock = dir.join("arbiter.sock");
        let listener = std::os::unix::net::UnixListener::bind(&sock).unwrap();
        let (say, said) = mpsc::channel::<Option<ServerMsg>>();
        let (tell, heard) = mpsc::channel();
        std::thread::spawn(move || {
            let (now, mut leases) = (Arc::new(Mutex::new(None::<std::os::unix::net::UnixStream>)), 0);
            let writer = Arc::clone(&now);
            std::thread::spawn(move || {
                while let Ok(msg) = said.recv() {
                    let mut writer = writer.lock().unwrap();
                    match msg {
                        Some(msg) => write_frame(writer.as_mut().unwrap(), &msg).unwrap(),
                        None => drop(writer.take().unwrap().shutdown(std::net::Shutdown::Both)),
                    }
                }
            });
            while let Ok((mut stream, _)) = listener.accept() {
                while let Ok(Some(msg)) = read_frame::<_, ClientMsg>(&mut stream) {
                    let _ = tell.send(msg.clone());
                    match &msg {
                        ClientMsg::Hello { .. } => {
                            write_frame(&mut stream, &ServerMsg::Welcome { protocol_version: 1, server_version: "mock/1".into(), heartbeat_interval_ms: 60_000, vram_share_bytes: None, gpus: vec![] }).unwrap();
                            *now.lock().unwrap() = Some(stream.try_clone().unwrap());
                        }
                        ClientMsg::AcquireLease { request_id, min_vram_bytes, .. } => {
                            leases += 1;
                            let grant = ServerMsg::Grant { request_id: request_id.clone(), lease_id: format!("lease-{leases}"), gpu_indices: vec![0], vram_cap_bytes: *min_vram_bytes, time_slice_ms: 0 };
                            write_frame(&mut stream, &grant).unwrap();
                        }
                        _ => {}
                    }
                }
            }
        });
        (sock, say, heard)
    }
    #[cfg(unix)]
    fn one_gpu_handed_out(sock: &Path) -> (Arc<NodeScheduler>, Arc<MockSpawner>) {
        let spawner = MockSpawner::new();
        let gpus = vec![GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 24 * GIB }];
        let sched = NodeScheduler::boot(gpus, PairwiseTopology::SingleGpu, Arc::new(HostRamBudget::new(64 * GIB)), spawner.clone()).unwrap();
        assert!(wait_until(Duration::from_secs(3), || sched.gpu_occupancy().first().is_some_and(|o| !o.out_of_service && o.worker_incarnation == 1)));
        sched.attach_arbiter(ArbiterClientConfig::new(sock), None, None).unwrap();
        (sched, spawner)
    }
    /// Job `id` of `gib`, called by run `caller`: what it's given once it may run.
    #[cfg(unix)]
    fn submits(sched: &NodeScheduler, id: u64, gib: u64, caller: Option<&RunKey>) -> (RunKey, mpsc::Receiver<Result<GangGrant, String>>) {
        let (key, (tx, rx)) = (RunKey::new(None, format!("run-{id}")), mpsc::channel());
        let spec = JobSpec { id: JobId(id), model_key: format!("m-{id}"), allowed_widths: vec![1], per_rank_vram_bytes: gib * GIB, needs_vram_bytes: Some(gib * GIB), per_rank_host_ram_bytes: GIB, ..JobSpec::default() };
        let meta = JobMeta { run_key: Some(key.clone()), parent_run_key: caller.cloned(), ..Default::default() };
        sched.submit_job(spec, meta, JobAction::OnDispatch(Box::new(move |grant| drop(tx.send(grant)))));
        (key, rx)
    }

    /// The GPU is asked back, or the connection is lost, while a run waits for the one it called: both end, then the GPU goes back.
    #[cfg(unix)]
    #[test]
    fn a_gpu_asked_back_goes_back_once_a_run_has_ended_with_what_it_called() {
        use crate::arbiter_client::{ClientMsg, ServerMsg};
        const SOON: Duration = Duration::from_secs(5);
        for lost in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let (sock, say, heard) = hands_out(dir.path());
            let (sched, _) = one_gpu_handed_out(&sock);
            let hears = |what: fn(&ClientMsg) -> bool| { let until = Instant::now() + SOON; while !what(&heard.recv_timeout(until.saturating_duration_since(Instant::now())).expect("it says so")) {} };
            let (parent, given) = submits(&sched, 1, 20, None);
            let parent_grant = given.recv_timeout(SOON).unwrap().unwrap();
            assert!(wait_until(SOON, || sched.waits_for_lease().is_none()));
            sched.release_parent_gpu_for_child_wait(parent.clone(), "t".into()).unwrap();
            let (_, first) = submits(&sched, 2, 6, Some(&parent));
            let first = first.recv_timeout(SOON).unwrap().unwrap();
            let (_, second) = submits(&sched, 3, 6, Some(&parent));
            let (_, stranger) = submits(&sched, 4, 6, None);

            say.send((!lost).then(|| ServerMsg::Yield { lease_id: "lease-1".into(), deadline_ms: 10, reason: "turn".into(), gpu_indices: vec![], gpu_uuids: vec![] })).unwrap();
            assert!(wait_until(SOON, || sched.waits_for_lease().is_some()));
            first.finish(true, "");
            second.recv_timeout(SOON).expect("the called run that waited starts").unwrap().finish(true, "");
            sched.reacquire_parent_gpu_after_child_wait(parent, "t".into()).expect("its caller gets the GPU back");
            assert!(stranger.try_recv().is_err(), "nothing else starts");
            parent_grant.finish(true, "");
            match lost {
                false => hears(|msg| matches!(msg, ClientMsg::Released { lease_id, .. } if lease_id == "lease-1")),
                true => { hears(|msg| matches!(msg, ClientMsg::Hello { .. })); hears(|msg| matches!(msg, ClientMsg::Hello { .. })) }
            }
            stranger.recv_timeout(SOON).expect("then it asks again, for the one that waited").unwrap().finish(true, "");
            assert!(wait_until(SOON, || sched.waits_for_lease().is_none()));
            sched.stop();
        }
    }

    /// Each of two waiting jobs that a lease is too small for gets one of its own, and one that a lease for itself is too small for ends.
    #[cfg(unix)]
    #[test]
    fn a_lease_is_asked_for_each_job_that_needs_a_larger_one() {
        use crate::arbiter_client::ClientMsg;
        let dir = tempfile::tempdir().unwrap();
        let (sock, _say, heard) = hands_out(dir.path());
        let (sched, _) = one_gpu_handed_out(&sock);
        let soon = |given: mpsc::Receiver<Result<GangGrant, String>>| given.recv_timeout(Duration::from_secs(5)).unwrap();
        let (_, c) = submits(&sched, 1, 4, None);
        let c = soon(c).unwrap();
        let ((_, a), (_, b)) = (submits(&sched, 2, 8, None), submits(&sched, 3, 20, None));
        c.finish(true, "");
        soon(a).unwrap().finish(true, "");
        soon(b).unwrap().finish(true, "");
        let asked: Vec<u64> = heard.try_iter().filter_map(|msg| if let ClientMsg::AcquireLease { min_vram_bytes, .. } = msg { Some(min_vram_bytes / GIB) } else { None }).collect();
        assert_eq!(asked, [4, 8, 20]);
        sched.stop();
    }

    /// A GPU's worker ends while two runs wait behind the one it computed: both run once the new worker is there.
    #[cfg(unix)]
    #[test]
    fn runs_behind_a_worker_that_ends_keep_waiting_under_a_lease() {
        let dir = tempfile::tempdir().unwrap();
        let (sock, _say, _heard) = hands_out(dir.path());
        let (sched, spawner) = one_gpu_handed_out(&sock);
        let soon = |given: mpsc::Receiver<Result<GangGrant, String>>| given.recv_timeout(Duration::from_secs(10)).unwrap();
        let (_, first) = submits(&sched, 1, 4, None);
        let first = soon(first).unwrap();
        let ((_, a), (_, b)) = (submits(&sched, 2, 4, None), submits(&sched, 3, 4, None));
        spawner.push_unsolicited_residency(&gpu_id(0), 1, GpuResidency { gpu: gpu_id(0), worker_incarnation: 1, varena_poisoned: true, ..Default::default() });
        assert!(wait_until(Duration::from_secs(5), || sched.gpu_occupancy()[0].worker_incarnation != 1));
        first.finish(false, "its worker ended");
        soon(a).expect("the first one that waited").finish(true, "");
        soon(b).expect("and the second").finish(true, "");
        sched.stop();
    }

    #[cfg(unix)]
    fn boot_arbiter_sched(n: u32, spawner: Arc<MockSpawner>) -> Arc<NodeScheduler> {
        let gpus = (0..n).map(|i| GpuDeviceInfo { gpu: gpu_id(i), ordinal: i, total_vram_bytes: 24 * GIB }).collect();
        let topo = if n == 1 { PairwiseTopology::SingleGpu } else { PairwiseTopology::NvSwitchFull };
        NodeScheduler::boot_arbiter_managed(gpus, topo, Arc::new(HostRamBudget::new(256 * GIB)), spawner).expect("boot arbiter")
    }

    #[cfg(unix)]
    fn mock_welcome(hb_ms: u64) -> crate::arbiter_client::ServerMsg {
        crate::arbiter_client::ServerMsg::Welcome {
            protocol_version: 1, server_version: "mock-arbiter/1".into(), heartbeat_interval_ms: hb_ms,
            vram_share_bytes: None, gpus: vec![],
        }
    }

    #[cfg(unix)]
    fn mock_grant(request_id: String, lease_id: &str, gpu_indices: Vec<u32>) -> crate::arbiter_client::ServerMsg {
        crate::arbiter_client::ServerMsg::Grant {
            request_id, lease_id: lease_id.into(), gpu_indices, vram_cap_bytes: 16 * GIB, time_slice_ms: 10_000,
        }
    }

    #[cfg(unix)]
    fn submit_arbiter_gang(
        sched: &NodeScheduler, id: u64, width: u32, op: &str, model: &str, yieldable: bool,
    ) -> mpsc::Receiver<io::Result<Frame>> {
        let (tx, rx) = mpsc::channel();
        let mut spec = JobSpec {
            id: JobId(id), priority: Priority::Normal, model_key: model.into(),
            allowed_widths: vec![width], per_rank_vram_bytes: 4 * GIB, per_rank_host_ram_bytes: GIB,
            total_steps: yieldable.then_some(20), yieldable, explicit_width: width > 1,
            ..JobSpec::default()
        };
        spec.is_gang_capable = width > 1;
        sched.submit_job(spec, JobMeta::default(), JobAction::GangInvoke { payload: make_gang_payload(op, model), reply: tx });
        rx
    }

    #[cfg(unix)]
    fn all_unleased(sched: &NodeScheduler) -> bool {
        sched.gpu_occupancy().iter().all(|o| !o.out_of_service && o.worker_pid.is_none() && o.worker_incarnation == 0)
    }

    /// 8-GPU fluid-hop lifecycle under `arbiter_managed = true`:
    /// 0 workers at boot -> Grant `[3]` spawns ONLY GPU 3 -> `Yield` reaps GPU 3 strictly BEFORE
    /// `Released` with zero respawn -> Grant `[5]` spawns ONLY GPU 5 and resumes from checkpoint ->
    /// GPUs `0, 1, 2, 4, 6, 7` never spawn.
    #[cfg(unix)]
    #[test]
    fn arbiter_lease_scoped_workers_fluid_hop_8gpu_lifecycle() {
        use crate::arbiter_client::{ClientMsg, ServerMsg, read_frame, write_frame};
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-fluid-hop-8gpu.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let spawner = MockSpawner::new();
        for ord in [3u32, 5u32] {
            spawner.behaviors.lock().unwrap().insert(gpu_id(ord), MockWorkerBehavior { yield_at_step: Some((4, 20)), ..Default::default() });
        }
        let trace = Arc::new(Mutex::new(Vec::<String>::new()));
        let trace_reap3 = Arc::clone(&trace);
        spawner.reap_hooks.lock().unwrap().insert((gpu_id(3), 1), Box::new(move || {
            trace_reap3.lock().unwrap().push("reaped-gpu-3".into());
            true
        }));

        let ((yield_ready_tx, yield_ready_rx), (allow_grant5_tx, allow_grant5_rx), (released_tx, released_rx)) =
            (mpsc::channel(), mpsc::channel(), mpsc::channel());
        let trace_srv = Arc::clone(&trace);
        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            write_frame(&mut stream, &mock_welcome(60_000)).unwrap();
            let mut seq = 0u32;
            while let Ok(Some(msg)) = read_frame::<_, ClientMsg>(&mut stream) {
                match msg {
                    ClientMsg::AcquireLease { request_id, .. } => {
                        seq += 1;
                        if seq == 1 {
                            write_frame(&mut stream, &mock_grant(request_id, "lease-gpu3", vec![3])).unwrap();
                            yield_ready_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                            write_frame(&mut stream, &ServerMsg::Yield { lease_id: "lease-gpu3".into(), deadline_ms: 5_000, reason: "hop_to_gpu5".into(), gpu_indices: vec![], gpu_uuids: vec![] }).unwrap();
                        } else if seq == 2 {
                            allow_grant5_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                            write_frame(&mut stream, &mock_grant(request_id, "lease-gpu5", vec![5])).unwrap();
                        }
                    }
                    ClientMsg::Released { lease_id, resumable, vram_bytes_remaining } => {
                        assert_eq!((lease_id.as_str(), resumable, vram_bytes_remaining), ("lease-gpu3", true, 0));
                        trace_srv.lock().unwrap().push("released-gpu-3".into());
                        let _ = released_tx.send(());
                    }
                    _ => {}
                }
            }
        });

        let sched = boot_arbiter_sched(8, spawner.clone());
        sched.caught_up();
        assert!(spawner.spawns.lock().unwrap().is_empty());
        assert_eq!(sched.gpu_occupancy().len(), 8);
        assert!(all_unleased(&sched), "all 8 GPUs must boot unleased: {:?}", sched.gpu_occupancy());

        let _arbiter = sched.attach_arbiter(ArbiterClientConfig::new(&sock), None, None).expect("attach");
        assert!(spawner.spawns.lock().unwrap().is_empty());

        let reply_rx = submit_arbiter_gang(&sched, 801, 1, "run-bg-hop-8gpu", "model-hop", true);
        assert!(wait_until(Duration::from_secs(5), || spawner.invokes_seen.lock().unwrap().iter().any(|(g, ..)| *g == gpu_id(3))));
        assert_eq!(spawner.spawns.lock().unwrap().iter().map(|s| s.gpu.clone()).collect::<Vec<_>>(), vec![gpu_id(3)]);

        yield_ready_tx.send(()).unwrap();
        released_rx.recv_timeout(Duration::from_secs(5)).expect("Released");
        sched.caught_up();
        assert_eq!(*trace.lock().unwrap(), vec!["reaped-gpu-3", "released-gpu-3"]);

        std::thread::sleep(Duration::from_millis(60));
        sched.caught_up();
        assert!(all_unleased(&sched), "GPUs must stay unleased after Yield: {:?}", sched.gpu_occupancy());
        assert_eq!(spawner.spawns.lock().unwrap().len(), 1);

        allow_grant5_tx.send(()).unwrap();
        let frame = reply_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        assert_eq!(frame.outcome.as_ref().map(|o| o.terminal.as_str()), Some("succeeded"));
        let resumed = spawner.resumed_with.lock().unwrap().clone();
        assert_eq!((resumed.len(), &resumed[0].0, resumed[0].3.as_slice()), (1, &gpu_id(5), b"mock-step-4".as_slice()));
        assert_eq!(spawner.spawns.lock().unwrap().iter().map(|s| s.gpu.clone()).collect::<Vec<_>>(), vec![gpu_id(3), gpu_id(5)]);

        sched.stop();
        srv.join().unwrap();
    }

    /// Voluntary `idle_vram_release` retires active workers strictly BEFORE `ClientMsg::Release`,
    /// does not respawn while idle, and spawns a fresh worker on the next job + `Grant`.
    #[cfg(unix)]
    #[test]
    fn arbiter_idle_vram_release_retires_worker_before_release_and_respawns_on_next_grant() {
        use crate::arbiter_client::{ClientMsg, read_frame, write_frame};
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-idle-retire.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let spawner = MockSpawner::new();
        let trace = Arc::new(Mutex::new(Vec::<String>::new()));
        let trace_reap = Arc::clone(&trace);
        spawner.reap_hooks.lock().unwrap().insert((gpu_id(1), 1), Box::new(move || {
            trace_reap.lock().unwrap().push("reaped-gpu-1-inc1".into());
            true
        }));

        let (idle_rel_tx, idle_rel_rx) = mpsc::channel();
        let trace_srv = Arc::clone(&trace);
        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            write_frame(&mut stream, &mock_welcome(30)).unwrap();
            let mut seq = 0u32;
            while let Ok(Some(msg)) = read_frame::<_, ClientMsg>(&mut stream) {
                match msg {
                    ClientMsg::AcquireLease { request_id, .. } => {
                        seq += 1;
                        write_frame(&mut stream, &mock_grant(request_id, &format!("lease-idle-{seq}"), vec![1])).unwrap();
                    }
                    ClientMsg::Release { lease_id, vram_bytes_remaining } => {
                        assert_eq!(vram_bytes_remaining, 0);
                        trace_srv.lock().unwrap().push(format!("release-{lease_id}"));
                        if lease_id == "lease-idle-1" { let _ = idle_rel_tx.send(()); }
                    }
                    _ => {}
                }
            }
        });

        let sched = boot_arbiter_sched(2, spawner.clone());
        let mut cfg = ArbiterClientConfig::new(&sock);
        cfg.idle_vram_release = Some(Duration::from_millis(40));
        let _arbiter = sched.attach_arbiter(cfg, None, None).expect("attach");

        let f1 = submit_arbiter_gang(&sched, 811, 1, "run-idle-1", "m-idle", false).recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        assert_eq!(f1.outcome.as_ref().map(|o| o.terminal.as_str()), Some("succeeded"));

        idle_rel_rx.recv_timeout(Duration::from_secs(5)).expect("idle_vram_release");
        sched.caught_up();
        assert_eq!(*trace.lock().unwrap(), vec!["reaped-gpu-1-inc1", "release-lease-idle-1"]);
        std::thread::sleep(Duration::from_millis(60));
        sched.caught_up();
        assert!(all_unleased(&sched));
        assert_eq!(spawner.spawns.lock().unwrap().len(), 1);

        let f2 = submit_arbiter_gang(&sched, 812, 1, "run-idle-2", "m-idle", false).recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        assert_eq!(f2.outcome.as_ref().map(|o| o.terminal.as_str()), Some("succeeded"));
        assert_eq!(spawner.spawns.lock().unwrap().iter().map(|s| (s.gpu.clone(), s.incarnation)).collect::<Vec<_>>(), vec![(gpu_id(1), 1), (gpu_id(1), 2)]);

        sched.stop();
        srv.join().unwrap();
    }

    /// Abrupt arbiter disconnect retires active workers without respawn while disconnected,
    /// then spawns fresh workers ONLY for newly granted GPUs on reconnect so paused work resumes.
    #[cfg(unix)]
    #[test]
    fn arbiter_disconnect_retires_worker_without_respawn_and_respawns_on_reconnect() {
        use crate::arbiter_client::{ClientMsg, read_frame, write_frame};
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-disc-retire.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let spawner = MockSpawner::new();
        for ord in [0u32, 2u32] {
            spawner.behaviors.lock().unwrap().insert(gpu_id(ord), MockWorkerBehavior { yield_at_step: Some((4, 20)), ..Default::default() });
        }
        let gpu0_reaped = Arc::new(AtomicBool::new(false));
        let gpu0_reaped_hook = Arc::clone(&gpu0_reaped);
        spawner.reap_hooks.lock().unwrap().insert((gpu_id(0), 1), Box::new(move || {
            gpu0_reaped_hook.store(true, Ordering::Release);
            true
        }));

        let ((drop_tx, drop_rx), (allow_reconn_tx, allow_reconn_rx)) = (mpsc::channel(), mpsc::channel());
        let srv = std::thread::spawn(move || {
            {
                let (mut stream, _) = listener.accept().unwrap();
                let _: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
                write_frame(&mut stream, &mock_welcome(60_000)).unwrap();
                if let Ok(Some(ClientMsg::AcquireLease { request_id, .. })) = read_frame::<_, ClientMsg>(&mut stream) {
                    write_frame(&mut stream, &mock_grant(request_id, "lease-disc-0", vec![0])).unwrap();
                }
                drop_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                let _ = stream.shutdown(std::net::Shutdown::Both);
            }
            allow_reconn_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            let (mut stream, _) = listener.accept().unwrap();
            let _: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            write_frame(&mut stream, &mock_welcome(60_000)).unwrap();
            while let Ok(Some(msg)) = read_frame::<_, ClientMsg>(&mut stream) {
                if let ClientMsg::AcquireLease { request_id, .. } = msg {
                    write_frame(&mut stream, &mock_grant(request_id, "lease-reconn-2", vec![2])).unwrap();
                }
            }
        });

        let sched = boot_arbiter_sched(4, spawner.clone());
        let _arbiter = sched.attach_arbiter(ArbiterClientConfig::new(&sock), None, None).expect("attach");
        let reply_rx = submit_arbiter_gang(&sched, 821, 1, "run-bg-disc", "m-disc", true);
        assert!(wait_until(Duration::from_secs(5), || spawner.invokes_seen.lock().unwrap().iter().any(|(g, ..)| *g == gpu_id(0))));

        drop_tx.send(()).unwrap();
        assert!(wait_until(Duration::from_secs(5), || gpu0_reaped.load(Ordering::Acquire) && sched.active_external_lease().is_none()));
        std::thread::sleep(Duration::from_millis(60));
        sched.caught_up();
        assert!(all_unleased(&sched));
        assert_eq!(spawner.spawns.lock().unwrap().len(), 1);

        allow_reconn_tx.send(()).unwrap();
        let frame = reply_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        assert_eq!(frame.outcome.as_ref().map(|o| o.terminal.as_str()), Some("succeeded"));
        assert_eq!(spawner.spawns.lock().unwrap().iter().map(|s| s.gpu.clone()).collect::<Vec<_>>(), vec![gpu_id(0), gpu_id(2)]);

        sched.stop();
        srv.join().unwrap();
    }

    /// Under `arbiter_managed = true`: a worker crash on an actively leased (non-yielding) GPU
    /// auto-respawns, whereas a worker crash while yielding/unleased returns unleased with zero respawn.
    #[cfg(unix)]
    #[test]
    fn arbiter_worker_crash_respawns_only_when_actively_leased_not_yielding() {
        use crate::arbiter_client::{ClientMsg, ServerMsg};

        let dir = tempfile::tempdir().unwrap();
        let (sock, say, heard) = hands_out(dir.path());
        let spawner = MockSpawner::new();
        let sched = boot_arbiter_sched(2, spawner.clone());
        let _arbiter = sched.attach_arbiter(ArbiterClientConfig::new(&sock), None, None).expect("attach");

        // 1. Actively leased crash -> auto-respawns (inc 2).
        let (_, j1_rx) = submits(&sched, 831, 4, None);
        let j1 = j1_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        sched.caught_up();
        assert_eq!(sched.gpu_occupancy()[0].worker_incarnation, 1);
        spawner.push_unsolicited_residency(&gpu_id(0), 1, GpuResidency { gpu: gpu_id(0), worker_incarnation: 1, varena_poisoned: true, ..Default::default() });
        assert!(wait_until(Duration::from_secs(5), || sched.gpu_occupancy()[0].worker_incarnation == 2 && !sched.gpu_occupancy()[0].out_of_service));
        j1.finish(false, "worker crashed while actively leased");

        // 2. Yielding crash -> NO auto-respawn, returns unleased, sends Released.
        let (_, j2_rx) = submits(&sched, 832, 4, None);
        let j2 = j2_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        say.send(Some(ServerMsg::Yield { lease_id: "lease-1".into(), deadline_ms: 5_000, reason: "preempt".into(), gpu_indices: vec![], gpu_uuids: vec![] })).unwrap();
        assert!(wait_until(Duration::from_secs(5), || sched.waits_for_lease().is_some()));
        spawner.push_unsolicited_residency(&gpu_id(0), 2, GpuResidency { gpu: gpu_id(0), worker_incarnation: 2, varena_poisoned: true, ..Default::default() });
        j2.finish(false, "worker crashed while yielding");

        let deadline = Instant::now() + Duration::from_secs(5);
        let mut saw_released = false;
        while Instant::now() < deadline {
            if let Ok(ClientMsg::Released { lease_id, .. }) = heard.recv_timeout(Duration::from_millis(50)) {
                assert_eq!(lease_id, "lease-1");
                saw_released = true;
                break;
            }
        }
        assert!(saw_released);
        std::thread::sleep(Duration::from_millis(60));
        sched.caught_up();
        assert_eq!(spawner.spawns.lock().unwrap().iter().map(|s| (s.gpu.clone(), s.incarnation)).collect::<Vec<_>>(), vec![(gpu_id(0), 1), (gpu_id(0), 2)]);
        assert!(all_unleased(&sched));
        sched.stop();
    }

    /// If `Yield` arrives while a granted GPU worker is still mid-spawn, `handle_external_yield`
    /// waits for the racing spawn, rejects & reaps it strictly BEFORE `ClientMsg::Released`, and
    /// runs the waiting job on the next `Grant`.
    #[cfg(unix)]
    #[test]
    fn arbiter_yield_during_inflight_spawn_reaps_late_worker_before_released() {
        use crate::arbiter_client::{ClientMsg, ServerMsg, read_frame, write_frame};
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-spawn-race.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let spawner = MockSpawner::new();
        let ((spawn_started_tx, spawn_started_rx), (unblock_spawn_tx, unblock_spawn_rx), (yield_sent_tx, yield_sent_rx)) =
            (mpsc::channel(), mpsc::channel(), mpsc::channel());
        spawner.spawn_hooks.lock().unwrap().insert((gpu_id(3), 1), Box::new(move || {
            let _ = spawn_started_tx.send(());
            let _ = unblock_spawn_rx.recv_timeout(Duration::from_secs(5));
        }));
        let trace = Arc::new(Mutex::new(Vec::<String>::new()));
        let trace_reap = Arc::clone(&trace);
        spawner.reap_hooks.lock().unwrap().insert((gpu_id(3), 1), Box::new(move || {
            trace_reap.lock().unwrap().push("reaped-late-gpu-3".into());
            true
        }));

        let trace_srv = Arc::clone(&trace);
        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            write_frame(&mut stream, &mock_welcome(60_000)).unwrap();
            let mut seq = 0u32;
            while let Ok(Some(msg)) = read_frame::<_, ClientMsg>(&mut stream) {
                match msg {
                    ClientMsg::AcquireLease { request_id, .. } => {
                        seq += 1;
                        if seq == 1 {
                            write_frame(&mut stream, &mock_grant(request_id, "lease-race-3", vec![3])).unwrap();
                            spawn_started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                            write_frame(&mut stream, &ServerMsg::Yield { lease_id: "lease-race-3".into(), deadline_ms: 5_000, reason: "preempt_mid_spawn".into(), gpu_indices: vec![], gpu_uuids: vec![] }).unwrap();
                            let _ = yield_sent_tx.send(());
                        } else if seq == 2 {
                            write_frame(&mut stream, &mock_grant(request_id, "lease-after-race-1", vec![1])).unwrap();
                        }
                    }
                    ClientMsg::Released { lease_id, vram_bytes_remaining, .. } => {
                        assert_eq!((lease_id.as_str(), vram_bytes_remaining), ("lease-race-3", 0));
                        trace_srv.lock().unwrap().push("released-lease-race-3".into());
                    }
                    _ => {}
                }
            }
        });

        let sched = boot_arbiter_sched(4, spawner.clone());
        let _arbiter = sched.attach_arbiter(ArbiterClientConfig::new(&sock), None, None).expect("attach");
        let reply_rx = submit_arbiter_gang(&sched, 841, 1, "run-race", "m-race", false);

        yield_sent_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(wait_until(Duration::from_secs(5), || sched.waits_for_lease().is_some()));
        unblock_spawn_tx.send(()).unwrap();

        let frame = reply_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        assert_eq!(frame.outcome.as_ref().map(|o| o.terminal.as_str()), Some("succeeded"));
        assert_eq!(*trace.lock().unwrap(), vec!["reaped-late-gpu-3", "released-lease-race-3"]);
        assert!(!spawner.invokes_seen.lock().unwrap().iter().any(|(g, ..)| *g == gpu_id(3)));
        let occ3 = &sched.gpu_occupancy()[3];
        assert!(!occ3.out_of_service && occ3.worker_incarnation == 0);

        sched.stop();
        srv.join().unwrap();
    }

    /// Even when a `WorkerSpawned` arrives queued behind `RetireWorkersForLeaseRelease` with no
    /// `worker_spawn_threads` entry left, `retire_workers_for_external_release` unconditionally
    /// drains and joins `reap_threads` BEFORE returning.
    #[cfg(unix)]
    #[test]
    fn arbiter_retire_drains_reaps_even_when_worker_spawned_queued_after_retire() {
        let sched = boot_arbiter_sched(1, MockSpawner::new());
        sched.caught_up();

        let reaped = Arc::new(AtomicBool::new(false));
        let reaped_flag = Arc::clone(&reaped);
        let (engine_stream, _peer) = platform::ipc::pair().unwrap();
        let writer = Arc::new(Mutex::new(engine_stream.try_clone().unwrap()));
        let mut late_spawned = SpawnedWorker::new(
            Hello { gpu_uuid: gpu_id(0).0, worker_incarnation: 1, option_b_worker: 1, ..Hello::default() },
            engine_stream, writer, Some(99_999), None, PathBuf::new(), None, None,
        );
        late_spawned.reap_hook = Some(Box::new(move || {
            std::thread::sleep(Duration::from_millis(60));
            reaped_flag.store(true, Ordering::Release);
            true
        }));

        sched.inbox.send(InboxMsg::WorkerSpawned { gpu: gpu_id(0), ordinal: 0, incarnation: 1, result: Ok(Some(late_spawned)) }).unwrap();
        assert!(sched.retire_workers_for_external_release("late_spawn_drain_test"));
        assert!(reaped.load(Ordering::Acquire));
        sched.stop();
    }

    /// On a 4-GPU arbiter-managed node holding a 1-GPU lease `[3]` whose spawn hits retryable
    /// failures, a waiting width-4 gang job MUST NOT be killed by `fail_unservable_queued_jobs` —
    /// it stays queued, upgrades to `[0, 1, 2, 3]`, and succeeds.
    #[cfg(unix)]
    #[test]
    fn arbiter_small_lease_retryable_spawn_failure_does_not_kill_wider_waiting_gang() {
        use crate::arbiter_client::{ClientMsg, read_frame, write_frame};
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-small-lease-upgrade.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let spawner = MockSpawner::new();
        spawner.fail_spawns.lock().unwrap().insert(gpu_id(3), VecDeque::from(vec!["transient 1".into(), "transient 2".into()]));

        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            write_frame(&mut stream, &mock_welcome(60_000)).unwrap();
            let mut seq = 0u32;
            while let Ok(Some(msg)) = read_frame::<_, ClientMsg>(&mut stream) {
                if let ClientMsg::AcquireLease { request_id, gpu_count, .. } = msg {
                    seq += 1;
                    if seq == 1 {
                        write_frame(&mut stream, &mock_grant(request_id, "lease-1gpu-3", vec![3])).unwrap();
                    } else {
                        assert_eq!(gpu_count, 4);
                        write_frame(&mut stream, &mock_grant(request_id, "lease-4gpu", vec![0, 1, 2, 3])).unwrap();
                    }
                }
            }
        });

        let sched = boot_arbiter_sched(4, spawner);
        let _arbiter = sched.attach_arbiter(ArbiterClientConfig::new(&sock), None, None).expect("attach");

        let r1_rx = submit_arbiter_gang(&sched, 901, 1, "run-w1", "m-w1", false);
        assert!(wait_until(Duration::from_secs(5), || sched.active_external_lease().is_some_and(|l| l.lease_id == "lease-1gpu-3")));
        let r4_rx = submit_arbiter_gang(&sched, 902, 4, "run-w4", "m-w4", false);

        assert!(r1_rx.recv_timeout(Duration::from_secs(10)).unwrap().is_err());
        let f4 = r4_rx.recv_timeout(Duration::from_secs(10)).unwrap().expect("width-4 job must succeed");
        assert_eq!(f4.outcome.as_ref().map(|o| o.terminal.as_str()), Some("succeeded"));

        sched.stop();
        srv.join().unwrap();
    }

    /// A strictly stale `WorkerSpawned(inc = 1)` arriving while `inc = 2` is booting on an
    /// actively leased GPU only reaps `inc = 1` without disturbing `inc = 2` or cascading spawns.
    #[cfg(unix)]
    #[test]
    fn arbiter_stale_worker_spawned_on_actively_leased_gpu_does_not_cascade() {
        let dir = tempfile::tempdir().unwrap();
        let (sock, _say, _heard) = hands_out(dir.path());
        let spawner = MockSpawner::new();
        let ((inc2_started_tx, inc2_started_rx), (unblock_inc2_tx, unblock_inc2_rx)) = (mpsc::channel(), mpsc::channel());
        spawner.spawn_hooks.lock().unwrap().insert((gpu_id(0), 2), Box::new(move || {
            let _ = inc2_started_tx.send(());
            let _ = unblock_inc2_rx.recv_timeout(Duration::from_secs(5));
        }));

        let sched = boot_arbiter_sched(1, spawner.clone());
        let _arbiter = sched.attach_arbiter(ArbiterClientConfig::new(&sock), None, None).expect("attach");
        let (_, j1_rx) = submits(&sched, 911, 4, None);
        let j1 = j1_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        sched.caught_up();
        assert_eq!(sched.gpu_occupancy()[0].worker_incarnation, 1);

        spawner.push_unsolicited_residency(&gpu_id(0), 1, GpuResidency { gpu: gpu_id(0), worker_incarnation: 1, varena_poisoned: true, ..Default::default() });
        inc2_started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        j1.finish(false, "inc1 crashed");

        let stale_reaped = Arc::new(AtomicBool::new(false));
        let stale_flag = Arc::clone(&stale_reaped);
        let (engine_stream, _peer) = platform::ipc::pair().unwrap();
        let writer = Arc::new(Mutex::new(engine_stream.try_clone().unwrap()));
        let mut stale = SpawnedWorker::new(
            Hello { gpu_uuid: gpu_id(0).0, worker_incarnation: 1, option_b_worker: 1, ..Hello::default() },
            engine_stream, writer, Some(88_888), None, PathBuf::new(), None, None,
        );
        stale.reap_hook = Some(Box::new(move || { stale_flag.store(true, Ordering::Release); true }));
        sched.inbox.send(InboxMsg::WorkerSpawned { gpu: gpu_id(0), ordinal: 0, incarnation: 1, result: Ok(Some(stale)) }).unwrap();
        sched.caught_up();

        assert!(wait_until(Duration::from_secs(3), || stale_reaped.load(Ordering::Acquire)));
        assert_eq!(spawner.spawns.lock().unwrap().len(), 1);

        unblock_inc2_tx.send(()).unwrap();
        assert!(wait_until(Duration::from_secs(5), || sched.gpu_occupancy()[0].worker_incarnation == 2 && !sched.gpu_occupancy()[0].out_of_service));
        std::thread::sleep(Duration::from_millis(50));
        sched.caught_up();
        assert_eq!(spawner.spawns.lock().unwrap().iter().map(|s| s.incarnation).collect::<Vec<_>>(), vec![1, 2]);
        sched.stop();
    }

    /// A stuck persistent GPU worker MUST NOT hang `Yield` in `exit_thread.join()`, MUST hold
    /// back `ClientMsg::Released` while `platform::contain::stuck()` reports the process, and
    /// MUST finish sending `ClientMsg::Released` automatically once `stuck()` clears so later
    /// runs proceed cleanly.
    #[cfg(unix)]
    #[test]
    fn arbiter_stuck_persistent_worker_nonblocking_yield_and_auto_release() {
        use crate::arbiter_client::{ClientMsg, ServerMsg};

        let dir = tempfile::tempdir().unwrap();
        let (sock, say, heard) = hands_out(dir.path());
        let spawner = MockSpawner::new();
        let reap_called = Arc::new(AtomicBool::new(false));
        let reap_flag = Arc::clone(&reap_called);
        let stuck_list: Arc<Mutex<Vec<platform::contain::Stuck>>> = Arc::new(Mutex::new(Vec::new()));
        let stuck_for_reap = Arc::clone(&stuck_list);
        spawner.reap_hooks.lock().unwrap().insert(
            (gpu_id(0), 1),
            Box::new(move || {
                stuck_for_reap.lock().unwrap().push(platform::contain::Stuck {
                    pid: 42_001,
                    command: "cozy-worker".into(),
                    wchan: "nvidia_ioctl".into(),
                    since_unix_ms: 1,
                    resident_bytes: 0,
                });
                reap_flag.store(true, Ordering::Release);
                false
            }),
        );
        // Simulate a live `exit_thread` blocked in `exact.wait()` until the stuck process exits.
        let (unblock_exit_tx, unblock_exit_rx) = mpsc::channel::<()>();
        let blocking_exit = std::thread::spawn(move || {
            let _ = unblock_exit_rx.recv();
        });
        spawner
            .exit_threads
            .lock()
            .unwrap()
            .insert((gpu_id(0), 1), blocking_exit);

        let sched = boot_arbiter_sched(1, spawner);
        let stuck_for_probe = Arc::clone(&stuck_list);
        sched.set_stuck_probe_for_test(Some(Arc::new(move || {
            stuck_for_probe.lock().unwrap().clone()
        })));
        let _arb = sched
            .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
            .expect("attach");
        let (_, j1_rx) = submits(&sched, 931, 4, None);
        j1_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap().finish(true, "");
        sched.caught_up();

        // Register the GPU worker PID (as `Pool::lose` does when a GPU worker gets stuck).
        sched.record_stuck_gpu_pid(42_001);
        // Trigger Yield while `exit_thread` is still blocked; teardown must return promptly
        // without joining `exit_thread`, and withhold `Released` while stuck() is non-empty.
        say.send(Some(ServerMsg::Yield {
            lease_id: "lease-1".into(),
            deadline_ms: 5_000,
            reason: "preempt_stuck_worker".into(),
            gpu_indices: vec![],
            gpu_uuids: vec![],
        }))
        .unwrap();
        assert!(wait_until(Duration::from_secs(3), || {
            reap_called.load(Ordering::Acquire)
        }));
        assert!(wait_until(Duration::from_secs(3), || {
            sched
                .waits_for_lease()
                .is_some_and(|w| w.contains("stuck GPU worker"))
        }));
        let deadline = Instant::now() + Duration::from_millis(250);
        while Instant::now() < deadline {
            if let Ok(msg) = heard.recv_timeout(Duration::from_millis(30)) {
                assert!(
                    !matches!(msg, ClientMsg::Released { .. } | ClientMsg::Release { .. }),
                    "stuck persistent worker must withhold Released: {msg:?}"
                );
            }
        }

        // Once the stuck process exits (`stuck()` clears), `ClientMsg::Released` MUST be sent
        // automatically and a subsequent job MUST acquire a fresh lease and run cleanly.
        stuck_list.lock().unwrap().clear();
        let _ = unblock_exit_tx.send(());
        sched.notify_stuck_worker_exited();
        let mut saw_released = false;
        let wait_end = Instant::now() + Duration::from_secs(5);
        while Instant::now() < wait_end {
            if let Ok(ClientMsg::Released { lease_id, .. }) =
                heard.recv_timeout(Duration::from_millis(50))
            {
                if lease_id == "lease-1" {
                    saw_released = true;
                    break;
                }
            }
        }
        assert!(saw_released, "deferred ClientMsg::Released must send automatically once stuck() clears");

        let (_, j2_rx) = submits(&sched, 932, 4, None);
        j2_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("follow-up run must acquire fresh lease after stuck clears")
            .unwrap()
            .finish(true, "");
        sched.stop();
    }

    /// A stuck standalone single-run worker tracked via `platform::contain::stuck()` /
    /// `record_unproven_worker_exit` MUST withhold `ClientMsg::Released` on yield and
    /// `ClientMsg::Release` on voluntary idle release until the stuck process exits, then
    /// complete release automatically.
    #[cfg(unix)]
    #[test]
    fn arbiter_stuck_standalone_worker_withholds_release_until_cleared() {
        use crate::arbiter_client::{ClientMsg, ServerMsg};

        // 1. Yield path with a stuck standalone worker (even though persistent worker exited cleanly).
        let dir1 = tempfile::tempdir().unwrap();
        let (sock1, say1, heard1) = hands_out(dir1.path());
        let spawner1 = MockSpawner::new();
        let stuck1: Arc<Mutex<Vec<platform::contain::Stuck>>> = Arc::new(Mutex::new(Vec::new()));
        let sched1 = boot_arbiter_sched(1, spawner1);
        let stuck1_probe = Arc::clone(&stuck1);
        sched1.set_stuck_probe_for_test(Some(Arc::new(move || {
            stuck1_probe.lock().unwrap().clone()
        })));
        let _arb1 = sched1
            .attach_arbiter(ArbiterClientConfig::new(&sock1), None, None)
            .expect("attach");
        let (_, j1_rx) = submits(&sched1, 933, 4, None);
        j1_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap().finish(true, "");
        sched1.caught_up();

        // Simulate a standalone single-run worker failing teardown and entering `stuck()`.
        sched1.record_stuck_gpu_pid(42_002);
        stuck1.lock().unwrap().push(platform::contain::Stuck {
            pid: 42_002,
            command: "cozy-standalone".into(),
            wchan: "nvidia_ioctl".into(),
            since_unix_ms: 2,
            resident_bytes: 0,
        });
        say1.send(Some(ServerMsg::Yield {
            lease_id: "lease-1".into(),
            deadline_ms: 5_000,
            reason: "preempt_with_stuck_standalone".into(),
            gpu_indices: vec![],
            gpu_uuids: vec![],
        }))
        .unwrap();
        let deadline = Instant::now() + Duration::from_millis(250);
        while Instant::now() < deadline {
            if let Ok(msg) = heard1.recv_timeout(Duration::from_millis(30)) {
                assert!(
                    !matches!(msg, ClientMsg::Released { .. } | ClientMsg::Release { .. }),
                    "stuck standalone worker must withhold Released: {msg:?}"
                );
            }
        }
        // Clear stuck standalone worker -> `ClientMsg::Released` completes automatically.
        stuck1.lock().unwrap().clear();
        sched1.notify_stuck_worker_exited();
        let mut saw_released = false;
        let wait_end = Instant::now() + Duration::from_secs(5);
        while Instant::now() < wait_end {
            if let Ok(ClientMsg::Released { lease_id, .. }) =
                heard1.recv_timeout(Duration::from_millis(50))
            {
                if lease_id == "lease-1" {
                    saw_released = true;
                    break;
                }
            }
        }
        assert!(saw_released, "deferred Released must complete once stuck standalone worker clears");
        sched1.stop();

        // 1b. Real OS standalone worker `Birth` recorded via `record_unproven_worker_exit`:
        //     holds back `Released` while the OS process is alive, and completes automatically via
        //     the event-driven OS exit watcher once that process exits (zero polling, 60 s HB!).
        let dir1b = tempfile::tempdir().unwrap();
        let (sock1b, say1b, heard1b) = hands_out(dir1b.path());
        let sched1b = boot_arbiter_sched(1, MockSpawner::new());
        let _arb1b = sched1b
            .attach_arbiter(ArbiterClientConfig::new(&sock1b), None, None)
            .expect("attach");
        let (_, j1b_rx) = submits(&sched1b, 935, 4, None);
        j1b_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap().finish(true, "");
        sched1b.caught_up();

        let mut standalone_child = std::process::Command::new("/bin/sleep")
            .arg("30")
            .spawn()
            .expect("spawn dummy standalone child");
        let child_birth = platform::process::Birth::of(standalone_child.id()).expect("child birth");
        sched1b.record_unproven_worker_exit(child_birth);
        say1b
            .send(Some(ServerMsg::Yield {
                lease_id: "lease-1".into(),
                deadline_ms: 5_000,
                reason: "preempt_with_live_standalone_birth".into(),
                gpu_indices: vec![],
                gpu_uuids: vec![],
            }))
            .unwrap();
        let deadline = Instant::now() + Duration::from_millis(250);
        while Instant::now() < deadline {
            if let Ok(msg) = heard1b.recv_timeout(Duration::from_millis(30)) {
                assert!(
                    !matches!(msg, ClientMsg::Released { .. } | ClientMsg::Release { .. }),
                    "live unproven standalone birth must withhold Released: {msg:?}"
                );
            }
        }
        let _ = standalone_child.kill();
        let _ = standalone_child.wait();
        let mut saw_released_1b = false;
        let wait_end = Instant::now() + Duration::from_secs(5);
        while Instant::now() < wait_end {
            if let Ok(ClientMsg::Released { lease_id, .. }) =
                heard1b.recv_timeout(Duration::from_millis(50))
            {
                if lease_id == "lease-1" {
                    saw_released_1b = true;
                    break;
                }
            }
        }
        assert!(
            saw_released_1b,
            "deferred Released must wake via OS exit watcher once standalone child exits"
        );
        sched1b.stop();

        // 2. Voluntary idle release path with a stuck worker: holds back `Release`, then finishes.
        let dir2 = tempfile::tempdir().unwrap();
        let (sock2, _say2, heard2) = hands_out(dir2.path());
        let spawner2 = MockSpawner::new();
        let stuck2: Arc<Mutex<Vec<platform::contain::Stuck>>> = Arc::new(Mutex::new(vec![
            platform::contain::Stuck {
                pid: 42_003,
                command: "cozy-standalone".into(),
                wchan: "nvidia_ioctl".into(),
                since_unix_ms: 3,
                resident_bytes: 0,
            },
        ]));
        let sched2 = boot_arbiter_sched(1, spawner2);
        sched2.record_stuck_gpu_pid(42_003);
        let stuck2_probe = Arc::clone(&stuck2);
        sched2.set_stuck_probe_for_test(Some(Arc::new(move || {
            stuck2_probe.lock().unwrap().clone()
        })));
        let mut cfg2 = ArbiterClientConfig::new(&sock2);
        cfg2.idle_vram_release = Some(Duration::from_millis(40));
        let _arb2 = sched2.attach_arbiter(cfg2, None, None).expect("attach");
        let (_, j2_rx) = submits(&sched2, 934, 4, None);
        j2_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap().finish(true, "");
        sched2.caught_up();

        let deadline = Instant::now() + Duration::from_millis(250);
        while Instant::now() < deadline {
            if let Ok(msg) = heard2.recv_timeout(Duration::from_millis(30)) {
                assert!(
                    !matches!(msg, ClientMsg::Released { .. } | ClientMsg::Release { .. }),
                    "stuck standalone worker must withhold idle Release: {msg:?}"
                );
            }
        }
        stuck2.lock().unwrap().clear();
        sched2.notify_stuck_worker_exited();
        let mut saw_idle_release = false;
        let wait_end = Instant::now() + Duration::from_secs(5);
        while Instant::now() < wait_end {
            if let Ok(ClientMsg::Release { lease_id, .. }) =
                heard2.recv_timeout(Duration::from_millis(50))
            {
                if lease_id == "lease-1" {
                    saw_idle_release = true;
                    break;
                }
            }
        }
        assert!(saw_idle_release, "deferred idle Release must complete once stuck standalone worker clears");
        sched2.stop();
    }

    /// A transient first worker spawn failure under an active arbiter lease MUST NOT treat the GPU
    /// as permanently broken when another job arrives during the 250 ms retry backoff: the lease
    /// stays held, the backoff retry succeeds on incarnation 2, and both jobs complete cleanly.
    #[cfg(unix)]
    #[test]
    fn arbiter_first_spawn_failure_retries_cleanly_under_active_lease() {
        use crate::arbiter_client::ClientMsg;

        let dir = tempfile::tempdir().unwrap();
        let (sock, _say, heard) = hands_out(dir.path());
        let spawner = MockSpawner::new();
        spawner
            .fail_spawns
            .lock()
            .unwrap()
            .insert(gpu_id(0), VecDeque::from(["ETXTBSY: transient startup hiccup".to_owned()]));

        let sched = boot_arbiter_sched(1, spawner.clone());
        let _arb = sched
            .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
            .expect("attach");

        // Job 1 triggers lease grant + incarnation 1 spawn, which fails transiently and schedules
        // a 250 ms backoff retry.
        let (_, j1_rx) = submits(&sched, 936, 4, None);
        assert!(
            wait_until(Duration::from_secs(3), || {
                sched
                    .gpu_occupancy()
                    .first()
                    .is_some_and(|o| o.out_of_service && o.spawn_retryable)
            }),
            "expected GPU 0 to enter retryable spawn-failure backoff"
        );
        assert_eq!(
            sched.active_external_lease().as_ref().map(|l| l.lease_id.as_str()),
            Some("lease-1")
        );

        // Submit Job 2 while GPU 0 is still in its 250 ms backoff window — this exercises
        // `maybe_request_external_lease` -> `held_external_lease_faulted_for_waiting`!
        let (_, j2_rx) = submits(&sched, 937, 4, None);
        sched.caught_up();

        // Both Job 1 and Job 2 MUST succeed under the original `lease-1` once incarnation 2 spawns.
        let g1 = j1_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("job 1 must dispatch after 250 ms spawn retry")
            .expect("job 1 must NOT fail on transient first spawn failure");
        assert_eq!(
            sched.active_external_lease().as_ref().map(|l| l.lease_id.as_str()),
            Some("lease-1"),
            "lease-1 must remain held across transient first spawn retry"
        );
        g1.finish(true, "");

        let g2 = j2_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("job 2 must dispatch after job 1 finishes")
            .expect("job 2 must succeed under lease-1");
        g2.finish(true, "");

        // Verify lease-1 was never prematurely released during the transient spawn retry.
        let mut msgs = Vec::new();
        while let Ok(msg) = heard.try_recv() {
            msgs.push(msg);
        }
        assert!(
            !msgs.iter().any(|m| matches!(m, ClientMsg::Release { .. } | ClientMsg::Released { .. })),
            "transient spawn retry must not release active lease: {msgs:?}"
        );
        assert_eq!(
            spawner
                .spawns
                .lock()
                .unwrap()
                .iter()
                .map(|s| s.incarnation)
                .collect::<Vec<_>>(),
            vec![2],
            "incarnation 2 should succeed on retry after incarnation 1 failed"
        );
        sched.stop();
    }

    /// When probing an unproven worker's OS process state returns `Err(_)` (e.g. `EMFILE` or an
    /// unreadable `/proc` entry), `has_stuck_or_unproven_workers` MUST fail closed — keeping the
    /// entry and holding back `ClientMsg::Released` until a later probe returns `Ok(State::Gone)`.
    #[cfg(unix)]
    #[test]
    fn arbiter_unreadable_worker_process_state_fails_closed_and_holds_release() {
        use crate::arbiter_client::{ClientMsg, ServerMsg};

        let dir = tempfile::tempdir().unwrap();
        let (sock, say, heard) = hands_out(dir.path());
        let sched = boot_arbiter_sched(1, MockSpawner::new());
        let probe_gone = Arc::new(AtomicBool::new(false));
        let probe_flag = Arc::clone(&probe_gone);
        sched.set_birth_state_probe_for_test(Some(Arc::new(move |_| {
            if probe_flag.load(Ordering::Acquire) {
                Ok(platform::process::State::Gone)
            } else {
                Err(io::Error::from_raw_os_error(libc::EMFILE))
            }
        })));
        let _arb = sched
            .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
            .expect("attach");
        let (_, j1_rx) = submits(&sched, 938, 4, None);
        j1_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap().finish(true, "");
        sched.caught_up();

        // Record an unproven GPU worker birth whose OS state probe currently errors with `EMFILE`.
        sched.record_unproven_worker_exit(platform::process::Birth {
            pid: 99_123,
            boot_id: "test-boot".into(),
            start_ticks: 42,
        });
        say.send(Some(ServerMsg::Yield {
            lease_id: "lease-1".into(),
            deadline_ms: 5_000,
            reason: "preempt_with_unreadable_proc".into(),
            gpu_indices: vec![],
            gpu_uuids: vec![],
        }))
        .unwrap();
        assert!(wait_until(Duration::from_secs(3), || {
            sched
                .waits_for_lease()
                .is_some_and(|w| w.contains("stuck GPU worker"))
        }));
        let deadline = Instant::now() + Duration::from_millis(250);
        while Instant::now() < deadline {
            if let Ok(msg) = heard.recv_timeout(Duration::from_millis(30)) {
                assert!(
                    !matches!(msg, ClientMsg::Released { .. } | ClientMsg::Release { .. }),
                    "unreadable process state (EMFILE) MUST fail closed and withhold Released: {msg:?}"
                );
            }
        }

        // Once the OS probe succeeds with `State::Gone`, the withheld release completes cleanly.
        probe_gone.store(true, Ordering::Release);
        sched.notify_stuck_worker_exited();
        let mut saw_released = false;
        let wait_end = Instant::now() + Duration::from_secs(5);
        while Instant::now() < wait_end {
            if let Ok(ClientMsg::Released { lease_id, .. }) =
                heard.recv_timeout(Duration::from_millis(50))
            {
                if lease_id == "lease-1" {
                    saw_released = true;
                    break;
                }
            }
        }
        assert!(
            saw_released,
            "deferred Released must complete once process state probe confirms State::Gone"
        );
        sched.stop();
    }

    /// An unrelated non-GPU helper process reported by `platform::contain::stuck()` (not tracked
    /// as a GPU worker) MUST NOT indefinitely stall GPU lease releases.
    #[cfg(unix)]
    #[test]
    fn arbiter_non_gpu_stuck_process_does_not_block_gpu_lease_release() {
        use crate::arbiter_client::{ClientMsg, ServerMsg};

        let dir = tempfile::tempdir().unwrap();
        let (sock, say, heard) = hands_out(dir.path());
        let sched = boot_arbiter_sched(1, MockSpawner::new());
        sched.set_stuck_probe_for_test(Some(Arc::new(|| {
            vec![platform::contain::Stuck {
                pid: 77_777,
                command: "ffmpeg-helper".into(),
                wchan: "nfs_wait".into(),
                since_unix_ms: 1,
                resident_bytes: 0,
            }]
        })));
        let _arb = sched
            .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
            .expect("attach");
        let (_, j1_rx) = submits(&sched, 939, 4, None);
        j1_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap().finish(true, "");
        sched.caught_up();

        say.send(Some(ServerMsg::Yield {
            lease_id: "lease-1".into(),
            deadline_ms: 5_000,
            reason: "preempt_with_non_gpu_stuck".into(),
            gpu_indices: vec![],
            gpu_uuids: vec![],
        }))
        .unwrap();
        let mut saw_released = false;
        let wait_end = Instant::now() + Duration::from_secs(5);
        while Instant::now() < wait_end {
            if let Ok(ClientMsg::Released { lease_id, .. }) =
                heard.recv_timeout(Duration::from_millis(50))
            {
                if lease_id == "lease-1" {
                    saw_released = true;
                    break;
                }
            }
        }
        assert!(
            saw_released,
            "non-GPU stuck process must NOT block GPU lease Released"
        );
        sched.stop();
    }

    /// When an arbiter lease grant names a GPU marked faulted/broken by the engine (leaving too
    /// few healthy GPUs to serve any waiting run), the scheduler MUST immediately release the
    /// lease back to the arbiter and fail the waiting run with a clear reason rather than hanging.
    #[cfg(unix)]
    #[test]
    fn arbiter_lease_naming_faulted_gpu_releases_immediately_and_fails_run() {
        use crate::arbiter_client::{ClientMsg, read_frame, write_frame};
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-faulted-grant.sock");
        let listener = UnixListener::bind(&sock).unwrap();
        let (released_tx, released_rx) = mpsc::channel::<String>();

        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            write_frame(&mut stream, &mock_welcome(60_000)).unwrap();
            while let Ok(Some(msg)) = read_frame::<_, ClientMsg>(&mut stream) {
                match msg {
                    ClientMsg::AcquireLease { request_id, .. } => {
                        write_frame(
                            &mut stream,
                            &mock_grant(request_id, "lease-broken-gpu0", vec![0]),
                        )
                        .unwrap();
                    }
                    ClientMsg::Release { lease_id, .. } | ClientMsg::Released { lease_id, .. } => {
                        let _ = released_tx.send(lease_id);
                    }
                    _ => {}
                }
            }
        });

        let spawner = MockSpawner::new();
        let sched = boot_arbiter_sched(2, spawner.clone());
        sched.gpu_fault(gpu_id(0), "xid 79");
        sched.caught_up();
        let _arbiter = sched
            .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
            .expect("attach");

        let (_, rx) = submits(&sched, 941, 4, None);
        let err = match rx
            .recv_timeout(Duration::from_secs(5))
            .expect("waiting run must not hang forever")
        {
            Ok(_) => panic!("run must fail when granted only a faulted GPU"),
            Err(err) => err,
        };
        let msg = err.to_string();
        assert!(
            msg.contains("GPU 0") && (msg.contains("gpu_hardware_fault") || msg.contains("xid 79")),
            "{msg}"
        );

        let returned = released_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("unusable lease must be immediately released back to arbiter");
        assert_eq!(returned, "lease-broken-gpu0");
        assert!(spawner.spawns.lock().unwrap().is_empty(), "must not spawn worker on faulted GPU");

        sched.stop();
        srv.join().unwrap();
    }

    /// Two runs, one after the other, on a GPU whose worker fails startup with a non-retryable
    /// error: Run 1 is granted GPU 0, startup fails deterministically (setting `gpu_faulted`,
    /// failing Run 1, and releasing lease 1 back to the arbiter). Run 2 is then submitted and the
    /// arbiter grants GPU 0 again. Run 2 MUST NOT hang — it must immediately release the second
    /// lease back to the arbiter and fail cleanly with GPU 0's fault reason without attempting a
    /// new spawn.
    #[cfg(unix)]
    #[test]
    fn arbiter_nonretryable_spawn_failure_does_not_hang_subsequent_run_on_regranted_gpu() {
        use crate::arbiter_client::{ClientMsg, read_frame, write_frame};
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-nonretryable-regrant.sock");
        let listener = UnixListener::bind(&sock).unwrap();
        let (released_tx, released_rx) = mpsc::channel::<String>();

        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            write_frame(&mut stream, &mock_welcome(60_000)).unwrap();
            let mut grant_seq = 0u32;
            while let Ok(Some(msg)) = read_frame::<_, ClientMsg>(&mut stream) {
                match msg {
                    ClientMsg::AcquireLease { request_id, .. } => {
                        grant_seq += 1;
                        write_frame(
                            &mut stream,
                            &mock_grant(request_id, &format!("lease-broken-run-{grant_seq}"), vec![0]),
                        )
                        .unwrap();
                    }
                    ClientMsg::Release { lease_id, .. } | ClientMsg::Released { lease_id, .. } => {
                        let _ = released_tx.send(lease_id);
                    }
                    _ => {}
                }
            }
        });

        let spawner = MockSpawner::new();
        spawner.fail_spawns_nonretryable.lock().unwrap().insert(
            gpu_id(0),
            VecDeque::from(["CUDA error: broken GPU init".to_owned()]),
        );
        // 2-GPU host so GPU 1 remains healthy unleased and Run 2 genuinely requests a fresh lease.
        let sched = boot_arbiter_sched(2, spawner.clone());
        let _arbiter = sched
            .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
            .expect("attach");

        // Run 1: granted GPU 0, worker startup fails non-retryably -> Run 1 fails and lease 1 is
        // released back to the arbiter.
        let (_, rx1) = submits(&sched, 942, 4, None);
        let err1 = match rx1
            .recv_timeout(Duration::from_secs(5))
            .expect("run 1 must not hang on non-retryable spawn failure")
        {
            Ok(_) => panic!("run 1 must fail when GPU 0 startup fails non-retryably"),
            Err(err) => err,
        };
        let msg1 = err1.to_string();
        assert!(
            msg1.contains("GPU 0")
                && (msg1.contains("worker_exited") || msg1.contains("broken GPU init")),
            "run 1 failure must surface GPU 0 startup fault: {msg1}"
        );
        let rel1 = released_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("lease 1 must be released back to arbiter after non-retryable spawn failure");
        assert_eq!(rel1, "lease-broken-run-1");
        assert!(wait_until(Duration::from_secs(3), || {
            sched.active_external_lease().is_none()
                && sched.gpu_occupancy().first().is_some_and(|o| {
                    o.out_of_service
                        && !o.spawn_retryable
                        && o.spawn_fault_reason
                            .as_deref()
                            .is_some_and(|r| r.contains("broken GPU init"))
                })
        }));

        // Run 2: submitted after lease 1 released; arbiter grants GPU 0 a second time. Must NOT
        // hang — must immediately release lease 2 and fail cleanly with GPU 0's fault reason.
        let (_, rx2) = submits(&sched, 943, 4, None);
        let err2 = match rx2
            .recv_timeout(Duration::from_secs(5))
            .expect("run 2 must not hang when arbiter re-grants non-retryably faulted GPU 0")
        {
            Ok(_) => panic!("run 2 must fail when re-granted faulted GPU 0"),
            Err(err) => err,
        };
        let msg2 = err2.to_string();
        assert!(
            msg2.contains("GPU 0")
                && (msg2.contains("worker_exited") || msg2.contains("broken GPU init")),
            "run 2 failure must surface GPU 0 startup fault: {msg2}"
        );
        let rel2 = released_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("lease 2 must be immediately released back to arbiter");
        assert_eq!(rel2, "lease-broken-run-2");
        assert!(
            spawner.spawns.lock().unwrap().is_empty(),
            "no worker should succeed/start on non-retryably faulted GPU 0"
        );
        assert!(wait_until(Duration::from_secs(3), || {
            sched.active_external_lease().is_none()
        }));

        sched.stop();
        srv.join().unwrap();
    }

    /// A multi-width job (`allowed_widths = [1, 2, 4, 8]`) on an 8-GPU arbiter-managed host MUST
    /// send both `min_gpus = Some(1)` and `gpu_count = 8` (`ideal_gpus = Some(8)`) so an arbiter
    /// capping the rental at 1 GPU grants 1 GPU instead of rejecting with `exceeds_rented_gpu_count`.
    #[cfg(unix)]
    #[test]
    fn arbiter_multi_width_job_sends_min_and_max_gpus_and_runs_on_smaller_grant() {
        use crate::arbiter_client::{ClientMsg, ServerMsg, read_frame, write_frame};
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-multi-width.sock");
        let listener = UnixListener::bind(&sock).unwrap();
        let observed = Arc::new(Mutex::new(Vec::<(u32, Option<u32>, Option<u32>)>::new()));
        let observed_srv = Arc::clone(&observed);

        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            write_frame(&mut stream, &mock_welcome(60_000)).unwrap();
            while let Ok(Some(msg)) = read_frame::<_, ClientMsg>(&mut stream) {
                if let ClientMsg::AcquireLease {
                    request_id,
                    gpu_count,
                    min_gpus,
                    ideal_gpus,
                    ..
                } = msg
                {
                    observed_srv
                        .lock()
                        .unwrap()
                        .push((gpu_count, min_gpus, ideal_gpus));
                    let effective_min = min_gpus.unwrap_or(gpu_count);
                    if effective_min > 1 {
                        write_frame(
                            &mut stream,
                            &ServerMsg::Denied {
                                request_id,
                                reason: "exceeds_rented_gpu_count".into(),
                                retry_after_ms: None,
                            },
                        )
                        .unwrap();
                    } else {
                        write_frame(
                            &mut stream,
                            &mock_grant(request_id, "lease-1gpu-of-8", vec![0]),
                        )
                        .unwrap();
                    }
                }
            }
        });

        let spawner = MockSpawner::new();
        let sched = boot_arbiter_sched(8, spawner);
        let _arbiter = sched
            .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
            .expect("attach");

        let (reply_tx, reply_rx) = mpsc::channel();
        let mut spec = JobSpec {
            id: JobId(951),
            priority: Priority::Normal,
            model_key: "h3-flex".into(),
            allowed_widths: vec![1, 2, 4, 8],
            is_gang_capable: true,
            per_rank_vram_bytes: 4 * GIB,
            per_rank_host_ram_bytes: 4 * GIB,
            ..JobSpec::default()
        };
        spec.concurrent_vram_bytes = 8 * GIB;
        sched.submit_job(
            spec,
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: make_gang_payload("run-flex", "h3-flex"),
                reply: reply_tx,
            },
        );
        let frame = reply_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("multi-width job must not hang")
            .expect("multi-width job must succeed on 1-GPU grant");
        assert_eq!(frame.outcome.as_ref().map(|o| o.terminal.as_str()), Some("succeeded"));
        assert_eq!(*observed.lock().unwrap(), vec![(8, Some(1), Some(8))]);

        sched.stop();
        srv.join().unwrap();
    }

    /// `GpuRecovered` arriving while a worker is already spawning for an actively leased GPU MUST
    /// NOT spawn a second concurrent worker or replace the active incarnation.
    #[cfg(unix)]
    #[test]
    fn arbiter_gpu_recovered_while_spawning_does_not_double_spawn() {
        let dir = tempfile::tempdir().unwrap();
        let (sock, _say, _heard) = hands_out(dir.path());
        let spawner = MockSpawner::new();
        let ((spawn_started_tx, spawn_started_rx), (unblock_spawn_tx, unblock_spawn_rx)) =
            (mpsc::channel(), mpsc::channel());
        spawner.spawn_hooks.lock().unwrap().insert(
            (gpu_id(0), 1),
            Box::new(move || {
                let _ = spawn_started_tx.send(());
                let _ = unblock_spawn_rx.recv_timeout(Duration::from_secs(5));
            }),
        );

        let sched = boot_arbiter_sched(1, spawner.clone());
        let _arbiter = sched
            .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
            .expect("attach");
        let (_, j1_rx) = submits(&sched, 961, 4, None);
        spawn_started_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("incarnation 1 spawn must begin");

        // Send repeated spurious GpuRecovered while inc 1 is booting: must NOT double-spawn.
        sched.gpu_recovered(gpu_id(0));
        sched.gpu_recovered(gpu_id(0));
        sched.caught_up();

        unblock_spawn_tx.send(()).unwrap();
        j1_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("job must dispatch on incarnation 1")
            .unwrap()
            .finish(true, "");
        sched.caught_up();

        let incarnations: Vec<u64> = spawner
            .spawns
            .lock()
            .unwrap()
            .iter()
            .map(|s| s.incarnation)
            .collect();
        assert_eq!(incarnations, vec![1], "must spawn exactly one worker for GPU 0");
        sched.stop();
    }

    /// Multi-GPU elastic job (`allowed_widths = [1, 2, 4]`) starts on `[0, 1, 2, 3]` -> partial
    /// `Yield([3])` shrinks cleanly to valid width `2` (`[0, 1]`) and emits
    /// `PartialReleased([2, 3])` -> `ExpandAvailable([2, 3])` expands back to `[0, 1, 2, 3]`.
    #[cfg(unix)]
    #[test]
    fn uds_multi_gpu_4_to_2_partial_yield_and_expand_back_to_4() {
        use std::os::unix::net::UnixListener;
        use crate::arbiter_client::{ClientMsg, ServerMsg, read_frame, write_frame};

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-width-4-2-4.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let spawner = MockSpawner::new();
        {
            let mut b = spawner.behaviors.lock().unwrap();
            for ord in 0..4u32 {
                b.insert(
                    gpu_id(ord),
                    MockWorkerBehavior {
                        yield_on_widths: vec![(4, 4, 20, 2_500.0), (2, 6, 20, 2_500.0)],
                        ..MockWorkerBehavior::default()
                    },
                );
            }
        }
        let spawner_for_check = Arc::clone(&spawner);

        let (started4_tx, started4_rx) = mpsc::channel::<()>();
        let (started2_tx, started2_rx) = mpsc::channel::<()>();
        let (expanded4_tx, expanded4_rx) = mpsc::channel::<()>();

        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            assert!(matches!(
                hello,
                ClientMsg::Hello {
                    protocol_version: 1,
                    lease_scoped_workers: true,
                    supports_expand: true,
                    supports_partial_yield: true,
                    ..
                }
            ));
            write_frame(
                &mut stream,
                &ServerMsg::Welcome {
                    protocol_version: 1,
                    server_version: "mock-arbiter/width".into(),
                    heartbeat_interval_ms: 60_000,
                    vram_share_bytes: Some(24 * GIB),
                    gpus: vec![],
                },
            )
            .unwrap();

            let req_id = match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                ClientMsg::AcquireLease {
                    request_id,
                    gpu_count: 4,
                    min_gpus: Some(1),
                    ideal_gpus: Some(4),
                    ..
                } => request_id,
                other => panic!("expected AcquireLease min_gpus=1 ideal_gpus=4, got {other:?}"),
            };
            write_frame(
                &mut stream,
                &ServerMsg::Grant {
                    request_id: req_id,
                    lease_id: "lease-4gpu".into(),
                    gpu_indices: vec![0, 1, 2, 3],
                    vram_cap_bytes: 94 * GIB,
                    time_slice_ms: 15_000,
                },
            )
            .unwrap();

            started4_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("4-GPU job should start");
            write_frame(
                &mut stream,
                &ServerMsg::Yield {
                    lease_id: "lease-4gpu".into(),
                    deadline_ms: 5_000,
                    reason: "peer_arrived".into(),
                    gpu_indices: vec![3],
                    gpu_uuids: vec![gpu_id(3).as_str().to_owned()],
                },
            )
            .unwrap();

            let partial = loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    other => break other,
                }
            };
            assert_eq!(
                partial,
                ClientMsg::PartialReleased {
                    lease_id: "lease-4gpu".into(),
                    released_gpu_uuids: vec![
                        gpu_id(2).as_str().to_owned(),
                        gpu_id(3).as_str().to_owned(),
                    ],
                    released_gpu_indices: vec![2, 3],
                    vram_bytes_remaining: 0,
                }
            );

            started2_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("job must resume on 2 GPUs");
            write_frame(
                &mut stream,
                &ServerMsg::ExpandAvailable {
                    lease_id: "lease-4gpu".into(),
                    gpu_uuids: vec![
                        gpu_id(2).as_str().to_owned(),
                        gpu_id(3).as_str().to_owned(),
                    ],
                    gpu_indices: vec![2, 3],
                    vram_cap_bytes: 94 * GIB,
                },
            )
            .unwrap();

            let _ = expanded4_rx.recv_timeout(Duration::from_secs(5));
        });

        let gpus: Vec<GpuDeviceInfo> = (0..4u32)
            .map(|ord| GpuDeviceInfo {
                gpu: gpu_id(ord),
                ordinal: ord,
                total_vram_bytes: 96 * GIB,
            })
            .collect();
        let sched = NodeScheduler::boot(
            gpus,
            PairwiseTopology::NvSwitchFull,
            Arc::new(HostRamBudget::new(256 * GIB)),
            Arc::clone(&spawner) as Arc<dyn WorkerSpawner>,
        )
        .expect("boot 4-GPU scheduler");
        assert!(wait_until(Duration::from_secs(5), || {
            sched
                .gpu_occupancy()
                .iter()
                .filter(|o| !o.out_of_service)
                .count()
                == 4
        }));
        let _arbiter = sched
            .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
            .expect("attach arbiter");

        let (r_tx, r_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(721),
                priority: Priority::Normal,
                model_key: "minimax-h3".into(),
                allowed_widths: vec![1, 2, 4],
                is_gang_capable: true,
                workload_tokens: 60_000,
                estimated_one_gpu_ms: Some(120_000),
                total_steps: Some(20),
                per_rank_vram_bytes: 6 * GIB,
                concurrent_vram_bytes: 40 * GIB,
                per_rank_host_ram_bytes: 2 * GIB,
                yieldable: true,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: make_gang_payload("run-h3-elastic", "minimax-h3"),
                reply: r_tx,
            },
        );

        // 1. Wait for initial 4-GPU gang launch (`world_size == 4` across all 4 GPUs).
        assert!(wait_until(Duration::from_secs(5), || {
            spawner
                .invokes_seen
                .lock()
                .unwrap()
                .iter()
                .filter(|(_, _, ws, _)| *ws == 4)
                .count()
                == 4
        }));
        started4_tx.send(()).unwrap();

        // 2. Wait for 2-GPU shrunk resume (`world_size == 2` on GPU-0 & GPU-1) and active lease `[0, 1]`.
        assert!(wait_until(Duration::from_secs(5), || {
            spawner
                .invokes_seen
                .lock()
                .unwrap()
                .iter()
                .filter(|(_, _, ws, _)| *ws == 2)
                .count()
                == 2
                && sched
                    .active_external_lease()
                    .is_some_and(|l| l.gpu_indices == vec![0, 1])
        }));
        assert!(wait_until(Duration::from_secs(5), || {
            spawner
                .resumed_with
                .lock()
                .unwrap()
                .iter()
                .any(|(_, _, w, _)| *w == 2)
        }));
        started2_tx.send(()).unwrap();

        // 3. Wait for 4-GPU re-expansion (`world_size == 4` count == 8) and lease == `[0, 1, 2, 3]`.
        assert!(
            wait_until(Duration::from_secs(5), || {
                spawner
                    .invokes_seen
                    .lock()
                    .unwrap()
                    .iter()
                    .filter(|(_, _, ws, _)| *ws == 4)
                    .count()
                    == 8
                    && sched
                        .active_external_lease()
                        .is_some_and(|l| l.gpu_indices == vec![0, 1, 2, 3])
            }),
            "expected 4-GPU re-expansion after ExpandAvailable([2, 3]); invokes={:?}, lease={:?}",
            *spawner.invokes_seen.lock().unwrap(),
            sched.active_external_lease()
        );
        assert!(
            spawner_for_check
                .resumed_with
                .lock()
                .unwrap()
                .iter()
                .any(|(_, _, w, _)| *w == 4),
            "4-GPU re-expansion must carry checkpoint state (`resume_checkpoint = true`)"
        );
        expanded4_tx.send(()).unwrap();
        let _ = r_rx.try_recv();
        sched.stop();
        srv.join().unwrap();
    }

    /// Both `idle_vram_release` (`ClientMsg::Release`) and full `ServerMsg::Yield`
    /// (`ClientMsg::Released`) must abort all cached multi-GPU NCCL communicators on every rank
    /// before sending `Release`/`Released` so `vram_bytes_remaining == 0`.
    #[cfg(unix)]
    #[test]
    fn idle_vram_release_and_full_yield_abort_cached_nccl_comms_before_sending_release() {
        use std::os::unix::net::UnixListener;
        use crate::arbiter_client::{ClientMsg, ServerMsg, read_frame, write_frame};

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-nccl-abort.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let spawner = MockSpawner::new();
        let aborts_for_srv = Arc::clone(&spawner.aborts);
        let (job2_done_tx, job2_done_rx) = mpsc::channel::<()>();
        let (yield_done_tx, yield_done_rx) = mpsc::channel::<()>();
        let (done_tx, done_rx) = mpsc::channel::<()>();

        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::Welcome {
                    protocol_version: 1,
                    server_version: "mock-arbiter/nccl".into(),
                    heartbeat_interval_ms: 50,
                    vram_share_bytes: Some(48 * GIB),
                    gpus: vec![],
                },
            )
            .unwrap();

            // Lease #1: 2-GPU grant -> 2-GPU job caches NCCL comm -> idle_vram_release fires.
            let req1 = loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    ClientMsg::AcquireLease { request_id, .. } => break request_id,
                    other => panic!("expected AcquireLease #1, got {other:?}"),
                }
            };
            write_frame(
                &mut stream,
                &ServerMsg::Grant {
                    request_id: req1,
                    lease_id: "lease-idle-nccl".into(),
                    gpu_indices: vec![0, 1],
                    vram_cap_bytes: 94 * GIB,
                    time_slice_ms: 15_000,
                },
            )
            .unwrap();

            loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    ClientMsg::Release {
                        lease_id,
                        vram_bytes_remaining,
                    } => {
                        assert_eq!(lease_id, "lease-idle-nccl");
                        assert_eq!(
                            vram_bytes_remaining, 0,
                            "idle_vram_release must report 0 remaining VRAM after aborting NCCL comms"
                        );
                        let aborted: BTreeSet<PhysicalGpuId> = aborts_for_srv
                            .lock()
                            .unwrap()
                            .iter()
                            .map(|(g, _, _)| g.clone())
                            .collect();
                        assert_eq!(
                            aborted,
                            BTreeSet::from([gpu_id(0), gpu_id(1)]),
                            "both NCCL ranks must abort before idle ClientMsg::Release"
                        );
                        break;
                    }
                    other => panic!("expected idle Release, got {other:?}"),
                }
            }
            aborts_for_srv.lock().unwrap().clear();

            // Lease #2: 2-GPU job caches a fresh NCCL comm -> full ServerMsg::Yield arrives.
            let req2 = loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    ClientMsg::AcquireLease { request_id, .. } => break request_id,
                    other => panic!("expected AcquireLease #2, got {other:?}"),
                }
            };
            write_frame(
                &mut stream,
                &ServerMsg::Grant {
                    request_id: req2,
                    lease_id: "lease-yield-nccl".into(),
                    gpu_indices: vec![0, 1],
                    vram_cap_bytes: 94 * GIB,
                    time_slice_ms: 15_000,
                },
            )
            .unwrap();
            job2_done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::Yield {
                    lease_id: "lease-yield-nccl".into(),
                    deadline_ms: 2_000,
                    reason: "reclaim_full_with_cached_comm".into(),
                    gpu_indices: Vec::new(),
                    gpu_uuids: Vec::new(),
                },
            )
            .unwrap();
            loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    ClientMsg::Released {
                        lease_id,
                        vram_bytes_remaining,
                        ..
                    } => {
                        assert_eq!(lease_id, "lease-yield-nccl");
                        assert_eq!(
                            vram_bytes_remaining, 0,
                            "full Yield must report 0 remaining VRAM after aborting NCCL comms"
                        );
                        let aborted: BTreeSet<PhysicalGpuId> = aborts_for_srv
                            .lock()
                            .unwrap()
                            .iter()
                            .map(|(g, _, _)| g.clone())
                            .collect();
                        assert_eq!(
                            aborted,
                            BTreeSet::from([gpu_id(0), gpu_id(1)]),
                            "both NCCL ranks must abort before full ClientMsg::Released"
                        );
                        break;
                    }
                    other => panic!("expected full Released, got {other:?}"),
                }
            }
            yield_done_tx.send(()).unwrap();
            let _ = done_rx.recv_timeout(Duration::from_secs(5));
        });

        let sched = NodeScheduler::boot(
            vec![
                GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 96 * GIB },
                GpuDeviceInfo { gpu: gpu_id(1), ordinal: 1, total_vram_bytes: 96 * GIB },
            ],
            PairwiseTopology::NvSwitchFull,
            Arc::new(HostRamBudget::new(256 * GIB)),
            Arc::clone(&spawner) as Arc<dyn WorkerSpawner>,
        )
        .expect("boot 2-GPU scheduler");
        assert!(wait_until(Duration::from_secs(5), || {
            sched.gpu_occupancy().iter().filter(|o| !o.out_of_service).count() == 2
        }));

        let mut cfg = ArbiterClientConfig::new(&sock);
        cfg.idle_vram_release = Some(Duration::from_millis(120));
        let _arbiter = sched.attach_arbiter(cfg, None, None).expect("attach arbiter");

        let (r1_tx, r1_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(801),
                priority: Priority::Normal,
                model_key: "minimax-h3".into(),
                allowed_widths: vec![2],
                is_gang_capable: true,
                explicit_width: true,
                per_rank_vram_bytes: 6 * GIB,
                per_rank_host_ram_bytes: 2 * GIB,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: make_gang_payload("run-idle-nccl", "minimax-h3"),
                reply: r1_tx,
            },
        );
        let f1 = r1_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        assert_eq!(f1.outcome.as_ref().map(|o| o.terminal.as_str()), Some("succeeded"));

        assert!(wait_until(Duration::from_secs(5), || {
            sched.active_external_lease().is_none()
        }));
        assert_eq!(sched.reported_vram_used_bytes(), 0);

        let (r2_tx, r2_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(802),
                priority: Priority::Normal,
                model_key: "minimax-h3".into(),
                allowed_widths: vec![2],
                is_gang_capable: true,
                explicit_width: true,
                per_rank_vram_bytes: 6 * GIB,
                per_rank_host_ram_bytes: 2 * GIB,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: make_gang_payload("run-yield-nccl", "minimax-h3"),
                reply: r2_tx,
            },
        );
        let f2 = r2_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        assert_eq!(f2.outcome.as_ref().map(|o| o.terminal.as_str()), Some("succeeded"));
        job2_done_tx.send(()).unwrap();
        yield_done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(wait_until(Duration::from_secs(5), || {
            sched.active_external_lease().is_none()
        }));
        assert_eq!(sched.reported_vram_used_bytes(), 0);

        done_tx.send(()).unwrap();
        sched.stop();
        srv.join().unwrap();
    }

    /// On a 2-GPU container, after a 1-GPU job acquires and retains a narrow `[0]` lease:
    /// 1. When a 2-GPU elastic job arrives (`allowed_widths = [1, 2, 4]`), the engine upgrades
    ///    the narrow lease `[0] -> [0, 1]` and executes at `world_size == 2`.
    /// 2. When a busy arbiter only grants `[0]` for the upgraded `ideal_gpus = 2` request, the
    ///    engine immediately runs at `world_size == 1` on `[0]` with zero release/re-acquire thrash.
    #[cfg(unix)]
    #[test]
    fn narrow_lease_upgrades_for_multi_gpu_job_and_no_thrash_on_partial_grant() {
        use std::os::unix::net::UnixListener;
        use crate::arbiter_client::{ClientMsg, ServerMsg, read_frame, write_frame};

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-narrow-upgrade.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let spawner = MockSpawner::new();
        let (part1_done_tx, part1_done_rx) = mpsc::channel::<()>();
        let (part2_done_tx, part2_done_rx) = mpsc::channel::<()>();

        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::Welcome {
                    protocol_version: 1,
                    server_version: "mock-arbiter/upgrade".into(),
                    heartbeat_interval_ms: 60_000,
                    vram_share_bytes: Some(48 * GIB),
                    gpus: vec![],
                },
            )
            .unwrap();

            // Part 1: 1-GPU job -> narrow lease-1 [0] -> upgrade to lease-2 [0, 1].
            let req1 = loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    ClientMsg::AcquireLease {
                        request_id,
                        gpu_count,
                        min_gpus,
                        ideal_gpus,
                        ..
                    } => {
                        assert_eq!(gpu_count, 1);
                        assert_eq!(min_gpus, Some(1));
                        assert_eq!(ideal_gpus, Some(1));
                        break request_id;
                    }
                    other => panic!("expected AcquireLease #1 for 1-GPU job, got {other:?}"),
                }
            };
            write_frame(
                &mut stream,
                &ServerMsg::Grant {
                    request_id: req1,
                    lease_id: "lease-1".into(),
                    gpu_indices: vec![0],
                    vram_cap_bytes: 94 * GIB,
                    time_slice_ms: 15_000,
                },
            )
            .unwrap();

            loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    ClientMsg::Release { lease_id, .. } => {
                        assert_eq!(lease_id, "lease-1");
                        break;
                    }
                    other => panic!("expected upgrade Release(lease-1), got {other:?}"),
                }
            }
            let req2 = loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    ClientMsg::AcquireLease {
                        request_id,
                        gpu_count,
                        min_gpus,
                        ideal_gpus,
                        ..
                    } => {
                        assert_eq!(gpu_count, 2);
                        assert_eq!(min_gpus, Some(1));
                        assert_eq!(ideal_gpus, Some(2));
                        break request_id;
                    }
                    other => panic!("expected upgraded AcquireLease #2, got {other:?}"),
                }
            };
            write_frame(
                &mut stream,
                &ServerMsg::Grant {
                    request_id: req2,
                    lease_id: "lease-2".into(),
                    gpu_indices: vec![0, 1],
                    vram_cap_bytes: 94 * GIB,
                    time_slice_ms: 15_000,
                },
            )
            .unwrap();

            part1_done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::Yield {
                    lease_id: "lease-2".into(),
                    deadline_ms: 2_000,
                    reason: "reset_for_part_2".into(),
                    gpu_indices: Vec::new(),
                    gpu_uuids: Vec::new(),
                },
            )
            .unwrap();
            loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    ClientMsg::Released { lease_id, .. } => {
                        assert_eq!(lease_id, "lease-2");
                        break;
                    }
                    other => panic!("expected Released(lease-2), got {other:?}"),
                }
            }

            // Part 2: Busy host returns partial [0] for ideal_gpus=2 -> zero thrash.
            let req3 = loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    ClientMsg::AcquireLease {
                        request_id,
                        ideal_gpus,
                        ..
                    } => {
                        assert_eq!(ideal_gpus, Some(1));
                        break request_id;
                    }
                    other => panic!("expected AcquireLease #3, got {other:?}"),
                }
            };
            write_frame(
                &mut stream,
                &ServerMsg::Grant {
                    request_id: req3,
                    lease_id: "lease-3".into(),
                    gpu_indices: vec![0],
                    vram_cap_bytes: 94 * GIB,
                    time_slice_ms: 15_000,
                },
            )
            .unwrap();

            loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    ClientMsg::Release { lease_id, .. } => {
                        assert_eq!(lease_id, "lease-3");
                        break;
                    }
                    other => panic!("expected upgrade Release(lease-3), got {other:?}"),
                }
            }
            let req4 = loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    ClientMsg::AcquireLease {
                        request_id,
                        min_gpus,
                        ideal_gpus,
                        ..
                    } => {
                        assert_eq!(min_gpus, Some(1));
                        assert_eq!(ideal_gpus, Some(2));
                        break request_id;
                    }
                    other => panic!("expected upgraded AcquireLease #4, got {other:?}"),
                }
            };
            write_frame(
                &mut stream,
                &ServerMsg::Grant {
                    request_id: req4,
                    lease_id: "lease-4-partial".into(),
                    gpu_indices: vec![0],
                    vram_cap_bytes: 94 * GIB,
                    time_slice_ms: 15_000,
                },
            )
            .unwrap();

            stream
                .set_read_timeout(Some(Duration::from_millis(50)))
                .unwrap();
            loop {
                if part2_done_rx.try_recv().is_ok() {
                    break;
                }
                match read_frame::<_, ClientMsg>(&mut stream) {
                    Ok(Some(ClientMsg::Heartbeat { .. })) => continue,
                    Ok(Some(unexpected)) => {
                        panic!("anti-thrash violated: unexpected arbiter message after partial grant: {unexpected:?}")
                    }
                    Ok(None) => break,
                    Err(e)
                        if matches!(
                            e.kind(),
                            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                        ) =>
                    {
                        continue;
                    }
                    Err(e) => panic!("unexpected read error: {e}"),
                }
            }
        });

        let sched = NodeScheduler::boot(
            vec![
                GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 96 * GIB },
                GpuDeviceInfo { gpu: gpu_id(1), ordinal: 1, total_vram_bytes: 96 * GIB },
            ],
            PairwiseTopology::NvSwitchFull,
            Arc::new(HostRamBudget::new(256 * GIB)),
            Arc::clone(&spawner) as Arc<dyn WorkerSpawner>,
        )
        .expect("boot 2-GPU scheduler");
        assert!(wait_until(Duration::from_secs(5), || {
            sched.gpu_occupancy().iter().filter(|o| !o.out_of_service).count() == 2
        }));
        let _arbiter = sched
            .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
            .expect("attach arbiter");

        let submit_1gpu = |id: u64, run: &str| {
            let (tx, rx) = mpsc::channel();
            sched.submit_job(
                JobSpec {
                    id: JobId(id),
                    priority: Priority::Interactive,
                    model_key: "qwen4".into(),
                    allowed_widths: vec![1],
                    per_rank_vram_bytes: 6 * GIB,
                    per_rank_host_ram_bytes: 2 * GIB,
                    ..JobSpec::default()
                },
                JobMeta::default(),
                JobAction::GangInvoke {
                    payload: make_gang_payload(run, "qwen4"),
                    reply: tx,
                },
            );
            let f = rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
            assert_eq!(f.outcome.as_ref().map(|o| o.terminal.as_str()), Some("succeeded"));
        };
        let submit_2gpu = |id: u64, run: &str| {
            let (tx, rx) = mpsc::channel();
            sched.submit_job(
                JobSpec {
                    id: JobId(id),
                    priority: Priority::Normal,
                    model_key: "minimax-h3".into(),
                    allowed_widths: vec![1, 2, 4],
                    is_gang_capable: true,
                    per_rank_vram_bytes: 6 * GIB,
                    per_rank_host_ram_bytes: 2 * GIB,
                    ..JobSpec::default()
                },
                JobMeta::default(),
                JobAction::GangInvoke {
                    payload: make_gang_payload(run, "minimax-h3"),
                    reply: tx,
                },
            );
            let f = rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
            assert_eq!(f.outcome.as_ref().map(|o| o.terminal.as_str()), Some("succeeded"));
        };

        submit_1gpu(810, "run-q4-a");
        assert_eq!(sched.active_external_lease().unwrap().gpu_indices, vec![0]);
        spawner.invokes_seen.lock().unwrap().clear();
        submit_2gpu(811, "run-h3-a");
        let h3_a_worlds: Vec<u32> = spawner
            .invokes_seen
            .lock()
            .unwrap()
            .iter()
            .map(|(_, _, ws, _)| *ws)
            .collect();
        assert_eq!(
            h3_a_worlds,
            vec![2, 2],
            "multi-GPU job must upgrade narrow lease [0] -> [0, 1] and execute at world_size == 2"
        );
        assert_eq!(sched.active_external_lease().unwrap().gpu_indices, vec![0, 1]);

        part1_done_tx.send(()).unwrap();
        assert!(wait_until(Duration::from_secs(5), || {
            sched.active_external_lease().is_none()
        }));

        submit_1gpu(812, "run-q4-b");
        spawner.invokes_seen.lock().unwrap().clear();
        submit_2gpu(813, "run-h3-b1");
        submit_2gpu(814, "run-h3-b2");
        let h3_b_worlds: Vec<u32> = spawner
            .invokes_seen
            .lock()
            .unwrap()
            .iter()
            .map(|(_, _, ws, _)| *ws)
            .collect();
        assert_eq!(
            h3_b_worlds,
            vec![1, 1],
            "partial grant [0] must execute immediately at world_size == 1 without thrash"
        );
        assert_eq!(sched.active_external_lease().unwrap().lease_id, "lease-4-partial");

        part2_done_tx.send(()).unwrap();
        sched.stop();
        srv.join().unwrap();
    }

    /// Heterogeneous 4-GPU gang (`[63 GiB, 63 GiB, 63 GiB, 24 GiB]` after `ExpandAvailable`)
    /// passes each rank its own GPU's `external_vram_cap_bytes` in both
    /// `Command::Start.gpu_memory_limit` and `Command::Invoke.vram_budget`, and ignores stale
    /// `ExpandAvailable` messages targeting a lease that is not held.
    #[cfg(unix)]
    #[test]
    fn heterogeneous_4gpu_expand_preserves_per_rank_vram_caps_and_ignores_stale_lease() {
        use std::os::unix::net::UnixListener;
        use crate::arbiter_client::{ClientMsg, ServerMsg, read_frame, write_frame};

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-hetero-caps.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let spawner = MockSpawner::new();
        let (expand_tx, expand_rx) = mpsc::channel::<()>();
        let (done_tx, done_rx) = mpsc::channel::<()>();

        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::Welcome {
                    protocol_version: 1,
                    server_version: "mock-arbiter/hetero".into(),
                    heartbeat_interval_ms: 60_000,
                    vram_share_bytes: Some(24 * GIB),
                    gpus: vec![],
                },
            )
            .unwrap();

            let req = loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    ClientMsg::AcquireLease { request_id, .. } => break request_id,
                    other => panic!("expected AcquireLease, got {other:?}"),
                }
            };
            write_frame(
                &mut stream,
                &ServerMsg::Grant {
                    request_id: req,
                    lease_id: "lease-hetero".into(),
                    gpu_indices: vec![0, 1],
                    vram_cap_bytes: 63 * GIB,
                    time_slice_ms: 15_000,
                },
            )
            .unwrap();

            expand_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            // Stale ExpandAvailable for a different lease_id must be ignored before taking effect.
            write_frame(
                &mut stream,
                &ServerMsg::ExpandAvailable {
                    lease_id: "lease-stale-other".into(),
                    gpu_uuids: vec![gpu_id(2).as_str().to_owned()],
                    gpu_indices: vec![2],
                    vram_cap_bytes: 12 * GIB,
                },
            )
            .unwrap();
            // ExpandAvailable adds GPU 2 at 63 GiB and GPU 3 at 24 GiB -> heterogeneous 4-GPU lease.
            write_frame(
                &mut stream,
                &ServerMsg::ExpandAvailable {
                    lease_id: "lease-hetero".into(),
                    gpu_uuids: vec![gpu_id(2).as_str().to_owned()],
                    gpu_indices: vec![2],
                    vram_cap_bytes: 63 * GIB,
                },
            )
            .unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::ExpandAvailable {
                    lease_id: "lease-hetero".into(),
                    gpu_uuids: vec![gpu_id(3).as_str().to_owned()],
                    gpu_indices: vec![3],
                    vram_cap_bytes: 24 * GIB,
                },
            )
            .unwrap();
            let _ = done_rx.recv_timeout(Duration::from_secs(5));
        });

        let sched = NodeScheduler::boot(
            (0..4)
                .map(|i| GpuDeviceInfo {
                    gpu: gpu_id(i),
                    ordinal: i,
                    total_vram_bytes: 96 * GIB,
                })
                .collect(),
            PairwiseTopology::NvSwitchFull,
            Arc::new(HostRamBudget::new(512 * GIB)),
            Arc::clone(&spawner) as Arc<dyn WorkerSpawner>,
        )
        .expect("boot 4-GPU scheduler");
        assert!(wait_until(Duration::from_secs(5), || {
            sched.gpu_occupancy().iter().filter(|o| !o.out_of_service).count() == 4
        }));
        let _arbiter = sched
            .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
            .expect("attach arbiter");

        let (r0_tx, r0_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(900),
                priority: Priority::Normal,
                model_key: "minimax-h3".into(),
                allowed_widths: vec![1, 2, 4],
                is_gang_capable: true,
                per_rank_vram_bytes: 6 * GIB,
                per_rank_host_ram_bytes: 2 * GIB,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: make_gang_payload("run-hetero-warm", "minimax-h3"),
                reply: r0_tx,
            },
        );
        assert!(r0_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap().ok);

        expand_tx.send(()).unwrap();
        assert!(wait_until(Duration::from_secs(5), || {
            sched.active_external_lease().is_some_and(|l| {
                l.gpu_indices == vec![0, 1, 2, 3]
                    && l.vram_cap_for_gpu(2) == 63 * GIB
                    && l.vram_cap_for_gpu(3) == 24 * GIB
            })
        }));
        spawner.start_vram_limits_seen.lock().unwrap().clear();
        spawner.invoke_vram_budgets_seen.lock().unwrap().clear();

        let (grant_tx, grant_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(901),
                priority: Priority::Normal,
                model_key: "minimax-h3-4x".into(),
                allowed_widths: vec![4],
                is_gang_capable: true,
                explicit_width: true,
                per_rank_vram_bytes: 6 * GIB,
                per_rank_host_ram_bytes: 2 * GIB,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::OnDispatch(Box::new(move |res| {
                let _ = grant_tx.send(res);
            })),
        );
        let grant = grant_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        assert_eq!(grant.gang_gpus.len(), 4);
        assert_eq!(grant.external_vram_cap_for_gpu(&gpu_id(0)), Some(63 * GIB));
        assert_eq!(grant.external_vram_cap_for_gpu(&gpu_id(1)), Some(63 * GIB));
        assert_eq!(grant.external_vram_cap_for_gpu(&gpu_id(2)), Some(63 * GIB));
        assert_eq!(grant.external_vram_cap_for_gpu(&gpu_id(3)), Some(24 * GIB));
        let mut payload = make_gang_payload("run-hetero-4x", "minimax-h3-4x");
        payload.start_template.application = "minimax_h3:hetero_app".into();
        payload.start_template.gpu_memory_limit = None;
        payload.invoke_template.vram_budget = None;
        let reply = grant.execute_gang(*payload).unwrap();
        assert!(reply.ok);

        let start_by_gpu: BTreeMap<PhysicalGpuId, Option<u64>> = spawner
            .start_vram_limits_seen
            .lock()
            .unwrap()
            .iter()
            .cloned()
            .collect();
        assert_eq!(start_by_gpu.get(&gpu_id(0)), Some(&Some(63 * GIB)));
        assert_eq!(start_by_gpu.get(&gpu_id(1)), Some(&Some(63 * GIB)));
        assert_eq!(start_by_gpu.get(&gpu_id(2)), Some(&Some(63 * GIB)));
        assert_eq!(start_by_gpu.get(&gpu_id(3)), Some(&Some(24 * GIB)));

        let invoke_by_gpu: BTreeMap<PhysicalGpuId, Option<u64>> = spawner
            .invoke_vram_budgets_seen
            .lock()
            .unwrap()
            .iter()
            .cloned()
            .collect();
        assert_eq!(invoke_by_gpu.get(&gpu_id(0)), Some(&Some(63 * GIB)));
        assert_eq!(invoke_by_gpu.get(&gpu_id(1)), Some(&Some(63 * GIB)));
        assert_eq!(invoke_by_gpu.get(&gpu_id(2)), Some(&Some(63 * GIB)));
        assert_eq!(invoke_by_gpu.get(&gpu_id(3)), Some(&Some(24 * GIB)));

        // Node-wide `--gpu-memory-limit = 48 GiB` caps ranks 0-2 at 48 GiB while preserving rank 3's 24 GiB cap.
        spawner.start_vram_limits_seen.lock().unwrap().clear();
        spawner.invoke_vram_budgets_seen.lock().unwrap().clear();
        let (grant2_tx, grant2_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(902),
                priority: Priority::Normal,
                model_key: "minimax-h3-4x".into(),
                allowed_widths: vec![4],
                is_gang_capable: true,
                explicit_width: true,
                per_rank_vram_bytes: 6 * GIB,
                per_rank_host_ram_bytes: 2 * GIB,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::OnDispatch(Box::new(move |res| {
                let _ = grant2_tx.send(res);
            })),
        );
        let grant2 = grant2_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        let mut payload2 = make_gang_payload("run-hetero-4x-capped", "minimax-h3-4x");
        payload2.start_template.application = "minimax_h3:hetero_capped".into();
        payload2.start_template.gpu_memory_limit = Some(48 * GIB);
        payload2.invoke_template.vram_budget = Some(48 * GIB);
        let reply2 = grant2.execute_gang(*payload2).unwrap();
        assert!(reply2.ok);

        let start2_by_gpu: BTreeMap<PhysicalGpuId, Option<u64>> = spawner
            .start_vram_limits_seen
            .lock()
            .unwrap()
            .iter()
            .cloned()
            .collect();
        assert_eq!(start2_by_gpu.get(&gpu_id(0)), Some(&Some(48 * GIB)));
        assert_eq!(start2_by_gpu.get(&gpu_id(1)), Some(&Some(48 * GIB)));
        assert_eq!(start2_by_gpu.get(&gpu_id(2)), Some(&Some(48 * GIB)));
        assert_eq!(start2_by_gpu.get(&gpu_id(3)), Some(&Some(24 * GIB)));

        done_tx.send(()).unwrap();
        sched.stop();
        srv.join().unwrap();
    }

    /// UDS E2E: Canceling a 4-GPU elastic job while a partial yield (`[2, 3]`) is in flight
    /// cancels cleanly without resuming on `[0, 1]`, aborts all 4 NCCL communicator ranks before
    /// sending `PartialReleased([2, 3])`, narrows the active lease to `[0, 1]`, and leaves `[0, 1]`
    /// healthy for subsequent work.
    #[cfg(unix)]
    #[test]
    fn uds_job_canceled_during_partial_yield_releases_cleanly_without_hanging() {
        use std::os::unix::net::UnixListener;
        use crate::arbiter_client::{ClientMsg, ServerMsg, read_frame, write_frame};

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-cancel-partial-yield.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let spawner = MockSpawner::new();
        {
            let mut b = spawner.behaviors.lock().unwrap();
            for ord in 0..4u32 {
                b.insert(
                    gpu_id(ord),
                    MockWorkerBehavior {
                        yield_on_widths: vec![(4, 4, 20, 2_500.0)],
                        defer_yield_until_cancel_or_close: true,
                        ..MockWorkerBehavior::default()
                    },
                );
            }
        }
        let aborts_for_srv = Arc::clone(&spawner.aborts);
        let (started4_tx, started4_rx) = mpsc::channel::<()>();
        let (partial_done_tx, partial_done_rx) = mpsc::channel::<()>();
        let (done_tx, done_rx) = mpsc::channel::<()>();

        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::Welcome {
                    protocol_version: 1,
                    server_version: "mock-arbiter/cancel-py".into(),
                    heartbeat_interval_ms: 60_000,
                    vram_share_bytes: Some(24 * GIB),
                    gpus: vec![],
                },
            )
            .unwrap();
            let req_id = match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                ClientMsg::AcquireLease { request_id, .. } => request_id,
                other => panic!("expected AcquireLease, got {other:?}"),
            };
            write_frame(
                &mut stream,
                &ServerMsg::Grant {
                    request_id: req_id,
                    lease_id: "lease-cancel-py".into(),
                    gpu_indices: vec![0, 1, 2, 3],
                    vram_cap_bytes: 94 * GIB,
                    time_slice_ms: 15_000,
                },
            )
            .unwrap();

            started4_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::Yield {
                    lease_id: "lease-cancel-py".into(),
                    deadline_ms: 5_000,
                    reason: "peer_arrived".into(),
                    gpu_indices: vec![3],
                    gpu_uuids: vec![gpu_id(3).as_str().to_owned()],
                },
            )
            .unwrap();

            let partial = loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    other => break other,
                }
            };
            assert_eq!(
                partial,
                ClientMsg::PartialReleased {
                    lease_id: "lease-cancel-py".into(),
                    released_gpu_uuids: vec![
                        gpu_id(2).as_str().to_owned(),
                        gpu_id(3).as_str().to_owned(),
                    ],
                    released_gpu_indices: vec![2, 3],
                    vram_bytes_remaining: 0,
                }
            );
            let aborted: BTreeSet<PhysicalGpuId> = aborts_for_srv
                .lock()
                .unwrap()
                .iter()
                .map(|(g, _, _)| g.clone())
                .collect();
            assert_eq!(
                aborted,
                BTreeSet::from([gpu_id(0), gpu_id(1), gpu_id(2), gpu_id(3)]),
                "all 4 NCCL ranks must abort before PartialReleased after mid-yield cancel"
            );
            partial_done_tx.send(()).unwrap();
            let _ = done_rx.recv_timeout(Duration::from_secs(5));
        });

        let sched = NodeScheduler::boot(
            (0..4u32)
                .map(|ord| GpuDeviceInfo {
                    gpu: gpu_id(ord),
                    ordinal: ord,
                    total_vram_bytes: 96 * GIB,
                })
                .collect(),
            PairwiseTopology::NvSwitchFull,
            Arc::new(HostRamBudget::new(256 * GIB)),
            Arc::clone(&spawner) as Arc<dyn WorkerSpawner>,
        )
        .expect("boot 4-GPU scheduler");
        assert!(wait_until(Duration::from_secs(5), || {
            sched.gpu_occupancy().iter().filter(|o| !o.out_of_service).count() == 4
        }));
        let _arbiter = sched
            .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
            .expect("attach arbiter");

        let (r_tx, r_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(910),
                priority: Priority::Normal,
                model_key: "minimax-h3".into(),
                allowed_widths: vec![1, 2, 4],
                is_gang_capable: true,
                workload_tokens: 60_000,
                estimated_one_gpu_ms: Some(120_000),
                total_steps: Some(20),
                per_rank_vram_bytes: 6 * GIB,
                concurrent_vram_bytes: 40 * GIB,
                per_rank_host_ram_bytes: 2 * GIB,
                yieldable: true,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: make_gang_payload("run-cancel-py", "minimax-h3"),
                reply: r_tx,
            },
        );

        assert!(wait_until(Duration::from_secs(5), || {
            spawner.invokes_seen.lock().unwrap().iter().filter(|(_, _, ws, _)| *ws == 4).count() == 4
        }));
        started4_tx.send(()).unwrap();

        // Wait until rank 0 receives WireCommand::Yield so partial yield is confirmed in flight.
        assert!(wait_until(Duration::from_secs(5), || {
            !spawner.yield_cmds_seen.lock().unwrap().is_empty()
        }));

        // Cancel the job while the partial yield is still waiting on step boundary.
        sched.cancel_job(JobId(910), "user_canceled");

        let reply = r_rx.recv_timeout(Duration::from_secs(5)).expect("canceled job reply");
        match reply {
            Ok(frame) => assert_eq!(
                frame.outcome.as_ref().map(|o| o.terminal.as_str()),
                Some("canceled")
            ),
            Err(_) => {}
        }
        partial_done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("PartialReleased([2, 3]) must complete after mid-yield cancel");
        assert!(wait_until(Duration::from_secs(5), || {
            sched.active_external_lease().is_some_and(|l| l.gpu_indices == vec![0, 1])
        }));
        assert!(
            spawner.resumed_with.lock().unwrap().is_empty(),
            "canceled job must never resume on [0, 1]"
        );

        // Follow-up job runs cleanly on surviving [0, 1].
        let (f_tx, f_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(911),
                priority: Priority::Normal,
                model_key: "klein".into(),
                allowed_widths: vec![1],
                per_rank_vram_bytes: 6 * GIB,
                per_rank_host_ram_bytes: 2 * GIB,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: make_gang_payload("run-after-cancel-py", "klein"),
                reply: f_tx,
            },
        );
        let follow = f_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        assert_eq!(follow.outcome.as_ref().map(|o| o.terminal.as_str()), Some("succeeded"));

        done_tx.send(()).unwrap();
        sched.stop();
        srv.join().unwrap();
    }

    /// UDS E2E: A worker dying mid-step during an active partial yield (`[2, 3]`) fails the
    /// affected 4-GPU job cleanly, aborts surviving NCCL ranks `[0, 1, 2]` before sending
    /// `PartialReleased([2, 3])`, narrows the lease to `[0, 1]`, respawns the dead worker, and
    /// leaves `[0, 1]` healthy for subsequent work.
    #[cfg(unix)]
    #[test]
    fn uds_worker_dies_during_partial_yield_recovers_and_releases_cleanly() {
        use std::os::unix::net::UnixListener;
        use crate::arbiter_client::{ClientMsg, ServerMsg, read_frame, write_frame};

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-worker-die-partial-yield.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let spawner = MockSpawner::new();
        {
            let mut b = spawner.behaviors.lock().unwrap();
            for ord in 0..4u32 {
                b.insert(
                    gpu_id(ord),
                    MockWorkerBehavior {
                        yield_on_widths: vec![(4, 4, 20, 2_500.0)],
                        defer_yield_until_cancel_or_close: true,
                        ..MockWorkerBehavior::default()
                    },
                );
            }
        }
        let aborts_for_srv = Arc::clone(&spawner.aborts);
        let (started4_tx, started4_rx) = mpsc::channel::<()>();
        let (partial_done_tx, partial_done_rx) = mpsc::channel::<()>();
        let (done_tx, done_rx) = mpsc::channel::<()>();

        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::Welcome {
                    protocol_version: 1,
                    server_version: "mock-arbiter/worker-die-py".into(),
                    heartbeat_interval_ms: 60_000,
                    vram_share_bytes: Some(24 * GIB),
                    gpus: vec![],
                },
            )
            .unwrap();
            let req_id = match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                ClientMsg::AcquireLease { request_id, .. } => request_id,
                other => panic!("expected AcquireLease, got {other:?}"),
            };
            write_frame(
                &mut stream,
                &ServerMsg::Grant {
                    request_id: req_id,
                    lease_id: "lease-die-py".into(),
                    gpu_indices: vec![0, 1, 2, 3],
                    vram_cap_bytes: 94 * GIB,
                    time_slice_ms: 15_000,
                },
            )
            .unwrap();

            started4_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::Yield {
                    lease_id: "lease-die-py".into(),
                    deadline_ms: 5_000,
                    reason: "peer_arrived".into(),
                    gpu_indices: vec![3],
                    gpu_uuids: vec![gpu_id(3).as_str().to_owned()],
                },
            )
            .unwrap();

            let partial = loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    other => break other,
                }
            };
            assert_eq!(
                partial,
                ClientMsg::PartialReleased {
                    lease_id: "lease-die-py".into(),
                    released_gpu_uuids: vec![
                        gpu_id(2).as_str().to_owned(),
                        gpu_id(3).as_str().to_owned(),
                    ],
                    released_gpu_indices: vec![2, 3],
                    vram_bytes_remaining: 0,
                }
            );
            let aborted: BTreeSet<PhysicalGpuId> = aborts_for_srv
                .lock()
                .unwrap()
                .iter()
                .map(|(g, _, _)| g.clone())
                .collect();
            assert!(
                [gpu_id(0), gpu_id(1), gpu_id(2)].iter().all(|g| aborted.contains(g)),
                "surviving ranks [0, 1, 2] must abort NCCL comm before PartialReleased: {aborted:?}"
            );
            partial_done_tx.send(()).unwrap();
            let _ = done_rx.recv_timeout(Duration::from_secs(5));
        });

        let sched = NodeScheduler::boot(
            (0..4u32)
                .map(|ord| GpuDeviceInfo {
                    gpu: gpu_id(ord),
                    ordinal: ord,
                    total_vram_bytes: 96 * GIB,
                })
                .collect(),
            PairwiseTopology::NvSwitchFull,
            Arc::new(HostRamBudget::new(256 * GIB)),
            Arc::clone(&spawner) as Arc<dyn WorkerSpawner>,
        )
        .expect("boot 4-GPU scheduler");
        assert!(wait_until(Duration::from_secs(5), || {
            sched.gpu_occupancy().iter().filter(|o| !o.out_of_service).count() == 4
        }));
        let _arbiter = sched
            .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
            .expect("attach arbiter");

        let (r_tx, r_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(920),
                priority: Priority::Normal,
                model_key: "minimax-h3".into(),
                allowed_widths: vec![1, 2, 4],
                is_gang_capable: true,
                workload_tokens: 60_000,
                estimated_one_gpu_ms: Some(120_000),
                total_steps: Some(20),
                per_rank_vram_bytes: 6 * GIB,
                concurrent_vram_bytes: 40 * GIB,
                per_rank_host_ram_bytes: 2 * GIB,
                yieldable: true,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: make_gang_payload("run-die-py", "minimax-h3"),
                reply: r_tx,
            },
        );

        assert!(wait_until(Duration::from_secs(5), || {
            spawner.invokes_seen.lock().unwrap().iter().filter(|(_, _, ws, _)| *ws == 4).count() == 4
        }));
        started4_tx.send(()).unwrap();

        // Wait until rank 0 receives WireCommand::Yield so partial yield is confirmed in flight.
        assert!(wait_until(Duration::from_secs(5), || {
            !spawner.yield_cmds_seen.lock().unwrap().is_empty()
        }));

        // Drop GPU 3's worker IPC stream mid-partial-yield.
        spawner.drop_worker_stream(&gpu_id(3), 1);

        let reply = r_rx.recv_timeout(Duration::from_secs(5)).expect("failed job reply");
        assert!(
            reply.is_err() || reply.as_ref().is_ok_and(|f| !f.ok),
            "job must fail cleanly after worker death mid-partial-yield: {reply:?}"
        );
        partial_done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("PartialReleased([2, 3]) must complete after worker death mid-yield");
        assert!(wait_until(Duration::from_secs(5), || {
            sched.active_external_lease().is_some_and(|l| l.gpu_indices == vec![0, 1])
                && sched.gpu_occupancy().iter().any(|o| {
                    o.gpu == gpu_id(3) && !o.out_of_service && o.worker_pid.is_none() && o.worker_incarnation == 0
                })
                && sched.gpu_occupancy().iter().any(|o| {
                    o.gpu == gpu_id(2) && !o.out_of_service && o.worker_pid.is_none() && o.worker_incarnation == 0
                })
        }));

        // Follow-up job runs cleanly on surviving [0, 1].
        let (f_tx, f_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(921),
                priority: Priority::Normal,
                model_key: "klein".into(),
                allowed_widths: vec![1],
                per_rank_vram_bytes: 6 * GIB,
                per_rank_host_ram_bytes: 2 * GIB,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: make_gang_payload("run-after-die-py", "klein"),
                reply: f_tx,
            },
        );
        let follow = f_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        assert_eq!(follow.outcome.as_ref().map(|o| o.terminal.as_str()), Some("succeeded"));

        done_tx.send(()).unwrap();
        sched.stop();
        srv.join().unwrap();
    }


    /// When no external lease is held (`lease_id == None`) and a communicator is in
    /// `CommState::Aborting`, `release_external_lease_if_idle()` must return `None` immediately
    /// instead of parking on `pending_idle_lease_release` (which would wedge the heartbeat thread
    /// if new work arrives before the abort acks finish).
    #[cfg(unix)]
    #[test]
    fn idle_lease_release_returns_none_without_wedging_when_unleased_comm_is_aborting() {
        let spawner = MockSpawner::new();
        let sched = NodeScheduler::boot(
            vec![
                GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 96 * GIB },
                GpuDeviceInfo { gpu: gpu_id(1), ordinal: 1, total_vram_bytes: 96 * GIB },
            ],
            PairwiseTopology::NvSwitchFull,
            Arc::new(HostRamBudget::new(256 * GIB)),
            Arc::clone(&spawner) as Arc<dyn WorkerSpawner>,
        )
        .expect("boot 2-GPU scheduler");
        assert!(wait_until(Duration::from_secs(5), || {
            sched.gpu_occupancy().iter().filter(|o| !o.out_of_service).count() == 2
        }));

        // Run a 2-GPU gang job to create a cached Ready NCCL communicator on [0, 1].
        let (r_tx, r_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(930),
                priority: Priority::Normal,
                model_key: "minimax-h3".into(),
                allowed_widths: vec![2],
                is_gang_capable: true,
                explicit_width: true,
                per_rank_vram_bytes: 6 * GIB,
                per_rank_host_ram_bytes: 2 * GIB,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: make_gang_payload("run-aborting-idle", "minimax-h3"),
                reply: r_tx,
            },
        );
        let reply = r_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        assert!(reply.ok);
        let (comm_id, comm_generation) = {
            let inv = spawner.invokes_seen.lock().unwrap();
            let bs = inv[0].3.as_ref().expect("nccl bootstrap");
            (bs.comm_id, bs.comm_generation)
        };

        // Hold AbortNcclComm on GPU 1 so the communicator stays in CommState::Aborting.
        let (abort_entered_tx, abort_entered_rx) = mpsc::channel::<()>();
        let (abort_release_tx, abort_release_rx) = mpsc::channel::<()>();
        spawner.abort_nccl_hooks.lock().unwrap().insert(
            gpu_id(1),
            Box::new(move || {
                let _ = abort_entered_tx.send(());
                let _ = abort_release_rx.recv_timeout(Duration::from_secs(5));
            }),
        );

        // Invalidate the cached communicator while unleased (`external_lease == None`).
        sched
            .inbox
            .send(InboxMsg::CoreEvent(CoreEvent::NcclCommInvalidated {
                comm_id,
                comm_generation,
                gang_gpus: vec![gpu_id(0), gpu_id(1)],
                reason: "test_abort_in_flight".into(),
            }))
            .unwrap();
        abort_entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("GPU 1 should enter AbortNcclComm");

        // Call release_external_lease_if_idle on a background thread with a tight timeout: it
        // must return `None` promptly instead of blocking until the abort completes!
        let sched_probe = Arc::clone(&sched);
        let (probe_tx, probe_rx) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = probe_tx.send(sched_probe.release_external_lease_if_idle());
        });
        let probe = probe_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("release_external_lease_if_idle must not wedge while unleased comm is aborting");
        assert_eq!(probe, None);

        // Release GPU 1's abort hook so teardown finishes cleanly before stop.
        let _ = abort_release_tx.send(());
        assert!(wait_until(Duration::from_secs(5), || {
            sched.reported_vram_used_bytes() == 0
        }));
        sched.stop();
    }

    /// Under `arbiter_managed = true` (lease-scoped GPU workers):
    /// 1. Boot spawns zero workers; `Grant([0, 1, 2, 3])` spawns all 4 workers (incarnation 1).
    /// 2. Partial `Yield([3])` shrinks `4 -> 2` and retires & reaps ONLY the released GPUs'
    ///    workers (`[2, 3]`) strictly BEFORE `ClientMsg::PartialReleased`, while surviving GPUs'
    ///    workers (`[0, 1]`) stay alive and running uninterrupted at incarnation 1.
    /// 3. `ServerMsg::ExpandAvailable([2, 3])` lazily spawns fresh workers on `[2, 3]`
    ///    (incarnation 2) without restarting `[0, 1]` and expands the running job back to width 4.
    #[cfg(unix)]
    #[test]
    fn arbiter_lease_scoped_partial_yield_retires_only_released_workers_and_expand_spawns_lazily() {
        use std::os::unix::net::UnixListener;
        use crate::arbiter_client::{ClientMsg, ServerMsg, read_frame, write_frame};

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-lease-scoped-partial-expand.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let spawner = MockSpawner::new();
        {
            let mut b = spawner.behaviors.lock().unwrap();
            for ord in 0..4u32 {
                b.insert(
                    gpu_id(ord),
                    MockWorkerBehavior {
                        yield_on_widths: vec![(4, 4, 20, 2_500.0), (2, 6, 20, 2_500.0)],
                        ..MockWorkerBehavior::default()
                    },
                );
            }
        }
        let trace = Arc::new(Mutex::new(Vec::<String>::new()));
        let stopping = Arc::new(AtomicBool::new(false));
        let surviving_reaped_early = Arc::new(AtomicBool::new(false));
        for ord in [0u32, 1u32] {
            let stopping_hook = Arc::clone(&stopping);
            let early_hook = Arc::clone(&surviving_reaped_early);
            spawner.reap_hooks.lock().unwrap().insert(
                (gpu_id(ord), 1),
                Box::new(move || {
                    if !stopping_hook.load(Ordering::Acquire) {
                        early_hook.store(true, Ordering::Release);
                    }
                    true
                }),
            );
        }
        for ord in [2u32, 3u32] {
            let trace_hook = Arc::clone(&trace);
            spawner.reap_hooks.lock().unwrap().insert(
                (gpu_id(ord), 1),
                Box::new(move || {
                    trace_hook.lock().unwrap().push(format!("reaped-gpu-{ord}"));
                    true
                }),
            );
        }

        let (started4_tx, started4_rx) = mpsc::channel::<()>();
        let (partial_done_tx, partial_done_rx) = mpsc::channel::<()>();
        let (started2_tx, started2_rx) = mpsc::channel::<()>();
        let (expanded4_tx, expanded4_rx) = mpsc::channel::<()>();
        let trace_srv = Arc::clone(&trace);

        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            assert!(
                matches!(
                    hello,
                    ClientMsg::Hello {
                        protocol_version: 1,
                        lease_scoped_workers: true,
                        supports_expand: true,
                        supports_partial_yield: true,
                        ..
                    }
                ),
                "unexpected Hello: {hello:?}"
            );
            write_frame(&mut stream, &mock_welcome(60_000)).unwrap();

            let req_id = match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                ClientMsg::AcquireLease {
                    request_id,
                    gpu_count: 4,
                    min_gpus: Some(1),
                    ideal_gpus: Some(4),
                    ..
                } => request_id,
                other => panic!("expected AcquireLease 1..=4, got {other:?}"),
            };
            write_frame(
                &mut stream,
                &ServerMsg::Grant {
                    request_id: req_id,
                    lease_id: "lease-scoped-4".into(),
                    gpu_indices: vec![0, 1, 2, 3],
                    vram_cap_bytes: 24 * GIB,
                    time_slice_ms: 15_000,
                },
            )
            .unwrap();

            started4_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("4-GPU job should start");
            write_frame(
                &mut stream,
                &ServerMsg::Yield {
                    lease_id: "lease-scoped-4".into(),
                    deadline_ms: 5_000,
                    reason: "peer_arrived".into(),
                    gpu_indices: vec![3],
                    gpu_uuids: vec![gpu_id(3).as_str().to_owned()],
                },
            )
            .unwrap();

            let partial = loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    other => break other,
                }
            };
            assert_eq!(
                partial,
                ClientMsg::PartialReleased {
                    lease_id: "lease-scoped-4".into(),
                    released_gpu_uuids: vec![
                        gpu_id(2).as_str().to_owned(),
                        gpu_id(3).as_str().to_owned(),
                    ],
                    released_gpu_indices: vec![2, 3],
                    vram_bytes_remaining: 0,
                }
            );
            trace_srv.lock().unwrap().push("partial-released".into());
            let _ = partial_done_tx.send(());

            started2_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("job must resume on surviving [0, 1]");
            write_frame(
                &mut stream,
                &ServerMsg::ExpandAvailable {
                    lease_id: "lease-scoped-4".into(),
                    gpu_uuids: vec![
                        gpu_id(2).as_str().to_owned(),
                        gpu_id(3).as_str().to_owned(),
                    ],
                    gpu_indices: vec![2, 3],
                    vram_cap_bytes: 24 * GIB,
                },
            )
            .unwrap();
            let _ = expanded4_rx.recv_timeout(Duration::from_secs(5));
        });

        let sched = boot_arbiter_sched(4, spawner.clone());
        sched.caught_up();
        assert!(spawner.spawns.lock().unwrap().is_empty(), "0 workers at arbiter-managed boot");
        assert!(all_unleased(&sched));

        let _arbiter = sched
            .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
            .expect("attach");
        let (r_tx, r_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(971),
                priority: Priority::Normal,
                model_key: "minimax-h3".into(),
                allowed_widths: vec![1, 2, 4],
                is_gang_capable: true,
                workload_tokens: 60_000,
                estimated_one_gpu_ms: Some(120_000),
                total_steps: Some(20),
                per_rank_vram_bytes: 4 * GIB,
                concurrent_vram_bytes: 12 * GIB,
                per_rank_host_ram_bytes: 2 * GIB,
                yieldable: true,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: make_gang_payload("run-scoped-elastic", "minimax-h3"),
                reply: r_tx,
            },
        );

        assert!(wait_until(Duration::from_secs(5), || {
            spawner
                .invokes_seen
                .lock()
                .unwrap()
                .iter()
                .filter(|(_, _, ws, _)| *ws == 4)
                .count()
                == 4
        }));
        started4_tx.send(()).unwrap();

        partial_done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("PartialReleased([2, 3])");
        assert!(wait_until(Duration::from_secs(5), || {
            spawner
                .invokes_seen
                .lock()
                .unwrap()
                .iter()
                .filter(|(_, _, ws, _)| *ws == 2)
                .count()
                == 2
                && sched
                    .active_external_lease()
                    .is_some_and(|l| l.gpu_indices == vec![0, 1])
        }));
        sched.caught_up();

        // Both released GPUs' workers MUST be reaped strictly BEFORE PartialReleased, while
        // surviving GPUs 0 and 1 stay alive at incarnation 1 and GPUs 2 and 3 stay unleased.
        {
            let t = trace.lock().unwrap();
            let pos_rel = t
                .iter()
                .position(|e| e == "partial-released")
                .expect("partial-released recorded");
            let pos_2 = t
                .iter()
                .position(|e| e == "reaped-gpu-2")
                .expect("reaped-gpu-2 recorded");
            let pos_3 = t
                .iter()
                .position(|e| e == "reaped-gpu-3")
                .expect("reaped-gpu-3 recorded");
            assert!(
                pos_2 < pos_rel && pos_3 < pos_rel,
                "released GPU workers MUST be reaped strictly BEFORE PartialReleased: {t:?}"
            );
        }
        assert!(
            !surviving_reaped_early.load(Ordering::Acquire),
            "surviving GPUs [0, 1] workers MUST NOT be retired during partial yield"
        );
        let occ = sched.gpu_occupancy();
        for ord in [0usize, 1usize] {
            assert!(
                !occ[ord].out_of_service && occ[ord].worker_incarnation == 1,
                "surviving GPU {ord} must stay live at incarnation 1: {:?}",
                occ[ord]
            );
        }
        for ord in [2usize, 3usize] {
            assert!(
                !occ[ord].out_of_service
                    && occ[ord].worker_pid.is_none()
                    && occ[ord].worker_incarnation == 0,
                "released GPU {ord} must be cleanly unleased: {:?}",
                occ[ord]
            );
        }
        assert_eq!(spawner.spawns.lock().unwrap().len(), 4);

        // Now send ExpandAvailable([2, 3]) -> GPUs [2, 3] lazily spawn fresh workers (inc 2),
        // surviving GPUs [0, 1] stay at inc 1, and job expands back to width 4.
        started2_tx.send(()).unwrap();
        assert!(
            wait_until(Duration::from_secs(5), || {
                spawner
                    .invokes_seen
                    .lock()
                    .unwrap()
                    .iter()
                    .filter(|(_, _, ws, _)| *ws == 4)
                    .count()
                    == 8
                    && sched
                        .active_external_lease()
                        .is_some_and(|l| l.gpu_indices == vec![0, 1, 2, 3])
            }),
            "expected lazy worker spawn on [2, 3] and 4-GPU expansion; spawns={:?}, lease={:?}",
            *spawner.spawns.lock().unwrap(),
            sched.active_external_lease()
        );
        assert!(
            !surviving_reaped_early.load(Ordering::Acquire),
            "surviving GPUs [0, 1] must never restart across ExpandAvailable"
        );
        let spawned_inc2: BTreeSet<(PhysicalGpuId, u64)> = spawner
            .spawns
            .lock()
            .unwrap()
            .iter()
            .filter(|s| s.incarnation == 2)
            .map(|s| (s.gpu.clone(), s.incarnation))
            .collect();
        assert_eq!(
            spawned_inc2,
            BTreeSet::from([(gpu_id(2), 2), (gpu_id(3), 2)]),
            "ExpandAvailable must lazily spawn workers ONLY for newly expanded GPUs [2, 3]"
        );
        let occ_after = sched.gpu_occupancy();
        assert_eq!(occ_after[0].worker_incarnation, 1);
        assert_eq!(occ_after[1].worker_incarnation, 1);
        assert_eq!(occ_after[2].worker_incarnation, 2);
        assert_eq!(occ_after[3].worker_incarnation, 2);

        expanded4_tx.send(()).unwrap();
        let _ = r_rx.try_recv();
        stopping.store(true, Ordering::Release);
        sched.stop();
        srv.join().unwrap();
    }

    /// If a released GPU's worker has not yet proven OS exit during a partial `Yield`,
    /// `ArbiterClient` MUST withhold `ClientMsg::PartialReleased` in `PendingLeaseRelease`
    /// without blocking surviving GPU(s), and send `ClientMsg::PartialReleased` automatically
    /// once the stuck worker exits.
    #[cfg(unix)]
    #[test]
    fn arbiter_stuck_worker_withholds_partial_released_and_completes_on_exit() {
        use std::os::unix::net::UnixListener;
        use crate::arbiter_client::{ClientMsg, ServerMsg, read_frame, write_frame};

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-stuck-partial-release.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let spawner = MockSpawner::new();
        let stopping = Arc::new(AtomicBool::new(false));
        let gpu0_reaped_early = Arc::new(AtomicBool::new(false));
        let stopping_0 = Arc::clone(&stopping);
        let early_0 = Arc::clone(&gpu0_reaped_early);
        spawner.reap_hooks.lock().unwrap().insert(
            (gpu_id(0), 1),
            Box::new(move || {
                if !stopping_0.load(Ordering::Acquire) {
                    early_0.store(true, Ordering::Release);
                }
                true
            }),
        );

        let reap1_called = Arc::new(AtomicBool::new(false));
        let reap1_flag = Arc::clone(&reap1_called);
        let stuck_list: Arc<Mutex<Vec<platform::contain::Stuck>>> = Arc::new(Mutex::new(Vec::new()));
        let stuck_for_reap = Arc::clone(&stuck_list);
        spawner.reap_hooks.lock().unwrap().insert(
            (gpu_id(1), 1),
            Box::new(move || {
                stuck_for_reap.lock().unwrap().push(platform::contain::Stuck {
                    pid: 42_011,
                    command: "gpu-worker".into(),
                    wchan: "nvidia_ioctl".into(),
                    since_unix_ms: 1,
                    resident_bytes: 0,
                });
                reap1_flag.store(true, Ordering::Release);
                false
            }),
        );
        let (unblock_exit_tx, unblock_exit_rx) = mpsc::channel::<()>();
        let blocking_exit = std::thread::spawn(move || {
            let _ = unblock_exit_rx.recv();
        });
        spawner
            .exit_threads
            .lock()
            .unwrap()
            .insert((gpu_id(1), 1), blocking_exit);

        let (yield_tx, yield_rx) = mpsc::channel::<()>();
        let (heard_tx, heard_rx) = mpsc::channel::<ClientMsg>();
        let (done_tx, done_rx) = mpsc::channel::<()>();
        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            write_frame(&mut stream, &mock_welcome(60_000)).unwrap();
            let req_id = match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                ClientMsg::AcquireLease { request_id, .. } => request_id,
                other => panic!("expected AcquireLease, got {other:?}"),
            };
            write_frame(
                &mut stream,
                &mock_grant(req_id, "lease-partial-stuck", vec![0, 1]),
            )
            .unwrap();
            yield_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::Yield {
                    lease_id: "lease-partial-stuck".into(),
                    deadline_ms: 5_000,
                    reason: "partial_yield_stuck_gpu1".into(),
                    gpu_indices: vec![1],
                    gpu_uuids: vec![gpu_id(1).as_str().to_owned()],
                },
            )
            .unwrap();
            stream
                .set_read_timeout(Some(Duration::from_millis(50)))
                .unwrap();
            loop {
                if done_rx.try_recv().is_ok() {
                    break;
                }
                match read_frame::<_, ClientMsg>(&mut stream) {
                    Ok(Some(ClientMsg::Heartbeat { .. })) => continue,
                    Ok(Some(msg)) => {
                        let _ = heard_tx.send(msg);
                    }
                    Ok(None) => break,
                    Err(e)
                        if matches!(
                            e.kind(),
                            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                        ) =>
                    {
                        continue;
                    }
                    Err(_) => break,
                }
            }
        });

        let sched = boot_arbiter_sched(2, spawner.clone());
        let stuck_for_probe = Arc::clone(&stuck_list);
        sched.set_stuck_probe_for_test(Some(Arc::new(move || {
            stuck_for_probe.lock().unwrap().clone()
        })));
        let _arb = sched
            .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
            .expect("attach");

        // Run a 2-GPU job so both workers 0 and 1 are spawned and registered at incarnation 1.
        let f1 = submit_arbiter_gang(&sched, 981, 2, "run-warm-2", "m-2", false)
            .recv_timeout(Duration::from_secs(5))
            .unwrap()
            .unwrap();
        assert_eq!(f1.outcome.as_ref().map(|o| o.terminal.as_str()), Some("succeeded"));
        sched.caught_up();

        // Mark GPU 1's worker PID tracked for stuck detection and trigger partial Yield([1]).
        sched.record_stuck_gpu_pid(42_011);
        yield_tx.send(()).unwrap();
        assert!(wait_until(Duration::from_secs(3), || {
            reap1_called.load(Ordering::Acquire)
        }));
        assert!(
            !gpu0_reaped_early.load(Ordering::Acquire),
            "surviving GPU 0 worker must stay alive while GPU 1 partial release is pending"
        );

        // PartialReleased MUST be withheld while GPU 1's worker remains stuck.
        let deadline = Instant::now() + Duration::from_millis(250);
        while Instant::now() < deadline {
            if let Ok(msg) = heard_rx.recv_timeout(Duration::from_millis(30)) {
                assert!(
                    !matches!(
                        msg,
                        ClientMsg::PartialReleased { .. }
                            | ClientMsg::Released { .. }
                            | ClientMsg::Release { .. }
                    ),
                    "stuck released GPU worker must withhold PartialReleased: {msg:?}"
                );
            }
        }

        // Surviving GPU 0 still runs a 1-GPU job cleanly while GPU 1's exit is pending!
        let f2 = submit_arbiter_gang(&sched, 982, 1, "run-on-surviving-gpu0", "m-1", false)
            .recv_timeout(Duration::from_secs(5))
            .expect("surviving GPU 0 must remain usable while GPU 1 partial release is withheld")
            .unwrap();
        assert_eq!(f2.outcome.as_ref().map(|o| o.terminal.as_str()), Some("succeeded"));

        // Clear the stuck worker -> deferred PartialReleased([1]) MUST send automatically!
        stuck_list.lock().unwrap().clear();
        let _ = unblock_exit_tx.send(());
        sched.notify_stuck_worker_exited();
        let mut saw_partial_released = false;
        let wait_end = Instant::now() + Duration::from_secs(5);
        while Instant::now() < wait_end {
            if let Ok(ClientMsg::PartialReleased {
                lease_id,
                released_gpu_indices,
                vram_bytes_remaining,
                ..
            }) = heard_rx.recv_timeout(Duration::from_millis(50))
            {
                assert_eq!(lease_id, "lease-partial-stuck");
                assert_eq!(released_gpu_indices, vec![1]);
                assert_eq!(vram_bytes_remaining, 0);
                saw_partial_released = true;
                break;
            }
        }
        assert!(
            saw_partial_released,
            "deferred ClientMsg::PartialReleased must send automatically once stuck worker exits"
        );
        assert!(wait_until(Duration::from_secs(3), || {
            sched
                .active_external_lease()
                .is_some_and(|l| l.gpu_indices == vec![0])
        }));
        let occ = sched.gpu_occupancy();
        assert_eq!(occ[0].worker_incarnation, 1);
        assert!(!occ[1].out_of_service && occ[1].worker_incarnation == 0 && occ[1].worker_pid.is_none());

        done_tx.send(()).unwrap();
        stopping.store(true, Ordering::Release);
        sched.stop();
        srv.join().unwrap();
    }

    /// Overlapping partial `ServerMsg::Yield` while an earlier `PendingReleaseKind::PartialReleased`
    /// is withheld on a stuck retired worker:
    /// 1. Further partial shrink (`[2, 3]` withheld -> follow-up partial `Yield([1])`) retires GPU 1,
    ///    keeps GPU 0 alive and usable, merges `[1, 2, 3]`, and emits ONE merged
    ///    `ClientMsg::PartialReleased([1, 2, 3])` once the stuck worker exits.
    /// 2. Lease-emptying partial shrink (`[1]` withheld -> follow-up partial `Yield([0])`)
    ///    escalates cleanly to full `PendingReleaseKind::Released`, retires GPU 0, and emits
    ///    `ClientMsg::Released` (zero stale `PartialReleased`) once the stuck worker exits.
    #[cfg(unix)]
    #[test]
    fn arbiter_overlapping_partial_yield_while_withheld_merges_and_escalates_cleanly() {
        use std::os::unix::net::UnixListener;
        use crate::arbiter_client::{ClientMsg, ServerMsg, read_frame, write_frame};

        // Case 1: Further partial shrink 4 -> 2 (stuck on GPU 3) -> 1 (GPU 1) merges [1, 2, 3].
        {
            let dir = tempfile::tempdir().unwrap();
            let sock = dir.path().join("arbiter-overlap-merge.sock");
            let listener = UnixListener::bind(&sock).unwrap();

            let spawner = MockSpawner::new();
            let stopping = Arc::new(AtomicBool::new(false));
            let gpu0_reaped_early = Arc::new(AtomicBool::new(false));
            let stopping_0 = Arc::clone(&stopping);
            let early_0 = Arc::clone(&gpu0_reaped_early);
            spawner.reap_hooks.lock().unwrap().insert(
                (gpu_id(0), 1),
                Box::new(move || {
                    if !stopping_0.load(Ordering::Acquire) {
                        early_0.store(true, Ordering::Release);
                    }
                    true
                }),
            );
            let reap1_called = Arc::new(AtomicBool::new(false));
            let reap1_flag = Arc::clone(&reap1_called);
            spawner.reap_hooks.lock().unwrap().insert(
                (gpu_id(1), 1),
                Box::new(move || {
                    reap1_flag.store(true, Ordering::Release);
                    true
                }),
            );
            let reap3_called = Arc::new(AtomicBool::new(false));
            let reap3_flag = Arc::clone(&reap3_called);
            let stuck_list: Arc<Mutex<Vec<platform::contain::Stuck>>> = Arc::new(Mutex::new(Vec::new()));
            let stuck_for_reap = Arc::clone(&stuck_list);
            spawner.reap_hooks.lock().unwrap().insert(
                (gpu_id(3), 1),
                Box::new(move || {
                    stuck_for_reap.lock().unwrap().push(platform::contain::Stuck {
                        pid: 42_021,
                        command: "gpu-worker".into(),
                        wchan: "nvidia_ioctl".into(),
                        since_unix_ms: 1,
                        resident_bytes: 0,
                    });
                    reap3_flag.store(true, Ordering::Release);
                    false
                }),
            );
            let (unblock_exit_tx, unblock_exit_rx) = mpsc::channel::<()>();
            spawner.exit_threads.lock().unwrap().insert(
                (gpu_id(3), 1),
                std::thread::spawn(move || {
                    let _ = unblock_exit_rx.recv();
                }),
            );

            let (y1_tx, y1_rx) = mpsc::channel::<()>();
            let (y2_tx, y2_rx) = mpsc::channel::<()>();
            let (heard_tx, heard_rx) = mpsc::channel::<ClientMsg>();
            let (done_tx, done_rx) = mpsc::channel::<()>();
            let srv = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let _: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
                write_frame(&mut stream, &mock_welcome(60_000)).unwrap();
                let req_id = match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::AcquireLease { request_id, .. } => request_id,
                    other => panic!("expected AcquireLease, got {other:?}"),
                };
                write_frame(
                    &mut stream,
                    &mock_grant(req_id, "lease-overlap-4", vec![0, 1, 2, 3]),
                )
                .unwrap();

                y1_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                write_frame(
                    &mut stream,
                    &ServerMsg::Yield {
                        lease_id: "lease-overlap-4".into(),
                        deadline_ms: 5_000,
                        reason: "shrink_23".into(),
                        gpu_indices: vec![2, 3],
                        gpu_uuids: vec![
                            gpu_id(2).as_str().to_owned(),
                            gpu_id(3).as_str().to_owned(),
                        ],
                    },
                )
                .unwrap();

                y2_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                write_frame(
                    &mut stream,
                    &ServerMsg::Yield {
                        lease_id: "lease-overlap-4".into(),
                        deadline_ms: 5_000,
                        reason: "shrink_1".into(),
                        gpu_indices: vec![1],
                        gpu_uuids: vec![gpu_id(1).as_str().to_owned()],
                    },
                )
                .unwrap();

                stream
                    .set_read_timeout(Some(Duration::from_millis(50)))
                    .unwrap();
                loop {
                    if done_rx.try_recv().is_ok() {
                        break;
                    }
                    match read_frame::<_, ClientMsg>(&mut stream) {
                        Ok(Some(ClientMsg::Heartbeat { .. })) => continue,
                        Ok(Some(msg)) => {
                            let _ = heard_tx.send(msg);
                        }
                        Ok(None) => break,
                        Err(e)
                            if matches!(
                                e.kind(),
                                io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                            ) =>
                        {
                            continue;
                        }
                        Err(_) => break,
                    }
                }
            });

            let sched = boot_arbiter_sched(4, spawner.clone());
            let stuck_for_probe = Arc::clone(&stuck_list);
            sched.set_stuck_probe_for_test(Some(Arc::new(move || {
                stuck_for_probe.lock().unwrap().clone()
            })));
            let _arb = sched
                .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
                .expect("attach");

            let f1 = submit_arbiter_gang(&sched, 991, 4, "run-warm-4", "m-4", false)
                .recv_timeout(Duration::from_secs(5))
                .unwrap()
                .unwrap();
            assert_eq!(f1.outcome.as_ref().map(|o| o.terminal.as_str()), Some("succeeded"));
            sched.caught_up();

            // 1. First partial Yield([2, 3]) -> GPU 3 stuck -> withheld.
            sched.record_stuck_gpu_pid(42_021);
            y1_tx.send(()).unwrap();
            assert!(wait_until(Duration::from_secs(3), || {
                reap3_called.load(Ordering::Acquire)
            }));

            // 2. Second overlapping partial Yield([1]) while [2, 3] is withheld -> retires GPU 1
            //    and merges [1, 2, 3], while GPU 0 stays alive and usable!
            y2_tx.send(()).unwrap();
            assert!(wait_until(Duration::from_secs(3), || {
                reap1_called.load(Ordering::Acquire)
            }));
            assert!(!gpu0_reaped_early.load(Ordering::Acquire));

            let f2 = submit_arbiter_gang(&sched, 992, 1, "run-gpu0-during-overlap", "m-1", false)
                .recv_timeout(Duration::from_secs(5))
                .expect("surviving GPU 0 must stay usable during overlapping withheld partial yield")
                .unwrap();
            assert_eq!(f2.outcome.as_ref().map(|o| o.terminal.as_str()), Some("succeeded"));

            // Nothing sent while GPU 3 remains stuck.
            let check_end = Instant::now() + Duration::from_millis(150);
            while Instant::now() < check_end {
                if let Ok(msg) = heard_rx.recv_timeout(Duration::from_millis(25)) {
                    panic!("unexpected release message while GPU 3 still stuck: {msg:?}");
                }
            }

            // 3. Unstick GPU 3 -> ONE merged ClientMsg::PartialReleased([1, 2, 3]) sent!
            stuck_list.lock().unwrap().clear();
            let _ = unblock_exit_tx.send(());
            sched.notify_stuck_worker_exited();
            let msg = heard_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("expected merged PartialReleased([1, 2, 3])");
            assert_eq!(
                msg,
                ClientMsg::PartialReleased {
                    lease_id: "lease-overlap-4".into(),
                    released_gpu_uuids: vec![
                        gpu_id(1).as_str().to_owned(),
                        gpu_id(2).as_str().to_owned(),
                        gpu_id(3).as_str().to_owned(),
                    ],
                    released_gpu_indices: vec![1, 2, 3],
                    vram_bytes_remaining: 0,
                }
            );
            assert!(wait_until(Duration::from_secs(3), || {
                sched
                    .active_external_lease()
                    .is_some_and(|l| l.gpu_indices == vec![0])
            }));
            let occ = sched.gpu_occupancy();
            assert_eq!(occ[0].worker_incarnation, 1);
            for ord in [1usize, 2, 3] {
                assert!(
                    !occ[ord].out_of_service && occ[ord].worker_incarnation == 0 && occ[ord].worker_pid.is_none(),
                    "GPU {ord} must be unleased: {:?}",
                    occ[ord]
                );
            }

            done_tx.send(()).unwrap();
            stopping.store(true, Ordering::Release);
            sched.stop();
            srv.join().unwrap();
        }

        // Case 2: Lease-emptying second partial Yield([0]) while [1] is withheld escalates to full Released.
        {
            let dir = tempfile::tempdir().unwrap();
            let sock = dir.path().join("arbiter-overlap-escalate.sock");
            let listener = UnixListener::bind(&sock).unwrap();

            let spawner = MockSpawner::new();
            let reap0_called = Arc::new(AtomicBool::new(false));
            let reap0_flag = Arc::clone(&reap0_called);
            spawner.reap_hooks.lock().unwrap().insert(
                (gpu_id(0), 1),
                Box::new(move || {
                    reap0_flag.store(true, Ordering::Release);
                    true
                }),
            );
            let reap1_called = Arc::new(AtomicBool::new(false));
            let reap1_flag = Arc::clone(&reap1_called);
            let stuck_list: Arc<Mutex<Vec<platform::contain::Stuck>>> = Arc::new(Mutex::new(Vec::new()));
            let stuck_for_reap = Arc::clone(&stuck_list);
            spawner.reap_hooks.lock().unwrap().insert(
                (gpu_id(1), 1),
                Box::new(move || {
                    stuck_for_reap.lock().unwrap().push(platform::contain::Stuck {
                        pid: 42_022,
                        command: "gpu-worker".into(),
                        wchan: "nvidia_ioctl".into(),
                        since_unix_ms: 1,
                        resident_bytes: 0,
                    });
                    reap1_flag.store(true, Ordering::Release);
                    false
                }),
            );
            let (unblock_exit_tx, unblock_exit_rx) = mpsc::channel::<()>();
            spawner.exit_threads.lock().unwrap().insert(
                (gpu_id(1), 1),
                std::thread::spawn(move || {
                    let _ = unblock_exit_rx.recv();
                }),
            );

            let (y1_tx, y1_rx) = mpsc::channel::<()>();
            let (y2_tx, y2_rx) = mpsc::channel::<()>();
            let (heard_tx, heard_rx) = mpsc::channel::<ClientMsg>();
            let (done_tx, done_rx) = mpsc::channel::<()>();
            let srv = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let _: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
                write_frame(&mut stream, &mock_welcome(60_000)).unwrap();
                let req_id = match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::AcquireLease { request_id, .. } => request_id,
                    other => panic!("expected AcquireLease, got {other:?}"),
                };
                write_frame(
                    &mut stream,
                    &mock_grant(req_id, "lease-overlap-esc", vec![0, 1]),
                )
                .unwrap();

                y1_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                write_frame(
                    &mut stream,
                    &ServerMsg::Yield {
                        lease_id: "lease-overlap-esc".into(),
                        deadline_ms: 5_000,
                        reason: "shrink_1".into(),
                        gpu_indices: vec![1],
                        gpu_uuids: vec![gpu_id(1).as_str().to_owned()],
                    },
                )
                .unwrap();

                y2_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                write_frame(
                    &mut stream,
                    &ServerMsg::Yield {
                        lease_id: "lease-overlap-esc".into(),
                        deadline_ms: 5_000,
                        reason: "shrink_0_empties_lease".into(),
                        gpu_indices: vec![0],
                        gpu_uuids: vec![gpu_id(0).as_str().to_owned()],
                    },
                )
                .unwrap();

                stream
                    .set_read_timeout(Some(Duration::from_millis(50)))
                    .unwrap();
                loop {
                    if done_rx.try_recv().is_ok() {
                        break;
                    }
                    match read_frame::<_, ClientMsg>(&mut stream) {
                        Ok(Some(ClientMsg::Heartbeat { .. })) => continue,
                        Ok(Some(msg)) => {
                            let _ = heard_tx.send(msg);
                        }
                        Ok(None) => break,
                        Err(e)
                            if matches!(
                                e.kind(),
                                io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                            ) =>
                        {
                            continue;
                        }
                        Err(_) => break,
                    }
                }
            });

            let sched = boot_arbiter_sched(2, spawner);
            let stuck_for_probe = Arc::clone(&stuck_list);
            sched.set_stuck_probe_for_test(Some(Arc::new(move || {
                stuck_for_probe.lock().unwrap().clone()
            })));
            let _arb = sched
                .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
                .expect("attach");

            let f1 = submit_arbiter_gang(&sched, 993, 2, "run-warm-2-esc", "m-2", false)
                .recv_timeout(Duration::from_secs(5))
                .unwrap()
                .unwrap();
            assert_eq!(f1.outcome.as_ref().map(|o| o.terminal.as_str()), Some("succeeded"));
            sched.caught_up();

            sched.record_stuck_gpu_pid(42_022);
            y1_tx.send(()).unwrap();
            assert!(wait_until(Duration::from_secs(3), || {
                reap1_called.load(Ordering::Acquire)
            }));

            // Second partial yield empties remaining GPU 0 -> escalates to full yield & retires GPU 0.
            y2_tx.send(()).unwrap();
            assert!(wait_until(Duration::from_secs(3), || {
                reap0_called.load(Ordering::Acquire)
            }));

            // Unstick GPU 1 -> MUST emit full ClientMsg::Released (never a stale PartialReleased).
            stuck_list.lock().unwrap().clear();
            let _ = unblock_exit_tx.send(());
            sched.notify_stuck_worker_exited();
            let msg = heard_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("expected escalated ClientMsg::Released");
            assert!(
                matches!(
                    msg,
                    ClientMsg::Released { ref lease_id, vram_bytes_remaining: 0, .. }
                        if lease_id == "lease-overlap-esc"
                ),
                "expected full ClientMsg::Released, got {msg:?}"
            );
            assert!(wait_until(Duration::from_secs(3), || {
                sched.active_external_lease().is_none() && all_unleased(&sched)
            }));

            done_tx.send(()).unwrap();
            sched.stop();
            srv.join().unwrap();
        }
    }

    /// On a 2-GPU arbiter-managed host where GPU 1 suffers a non-retryable spawn failure and
    /// later receives `GpuRecovered`:
    /// - Initial elastic job `[1, 2]` dispatches cleanly on healthy GPU 0 once GPU 1 faults
    ///   (no stall in `external_lease_awaiting_spawning_gpus`).
    /// - Subsequent `GpuRecovered(gpu 1)` clears stale `spawn_failures` and spawns a fresh worker
    ///   on GPU 1 so a follow-up width-2 job runs across `[0, 1]` without deadlock.
    #[cfg(unix)]
    #[test]
    fn arbiter_nonretryable_spawn_failure_then_gpu_recovered_does_not_stall() {
        use std::os::unix::net::UnixListener;
        use crate::arbiter_client::{ClientMsg, read_frame, write_frame};

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-fault-recover-no-stall.sock");
        let listener = UnixListener::bind(&sock).unwrap();
        let (done_tx, done_rx) = mpsc::channel::<()>();

        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            write_frame(&mut stream, &mock_welcome(60_000)).unwrap();
            let req_id = match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                ClientMsg::AcquireLease { request_id, .. } => request_id,
                other => panic!("expected AcquireLease, got {other:?}"),
            };
            write_frame(
                &mut stream,
                &mock_grant(req_id, "lease-fault-rec-2", vec![0, 1]),
            )
            .unwrap();
            let _ = done_rx.recv_timeout(Duration::from_secs(5));
        });

        let spawner = MockSpawner::new();
        spawner.fail_spawns_nonretryable.lock().unwrap().insert(
            gpu_id(1),
            VecDeque::from(["CUDA error: transient init failure".to_owned()]),
        );

        let sched = boot_arbiter_sched(2, spawner.clone());
        let _arb = sched
            .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
            .expect("attach");

        // Job 1 (elastic [1, 2]) must dispatch on GPU 0 once GPU 1 fails startup non-retryably.
        let (r1_tx, r1_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(995),
                priority: Priority::Normal,
                model_key: "m-elastic".into(),
                allowed_widths: vec![1, 2],
                is_gang_capable: true,
                per_rank_vram_bytes: 4 * GIB,
                per_rank_host_ram_bytes: GIB,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: make_gang_payload("run-after-fault1", "m-elastic"),
                reply: r1_tx,
            },
        );
        let f1 = r1_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("job 1 must not deadlock when GPU 1 faults non-retryably")
            .unwrap();
        assert_eq!(f1.outcome.as_ref().map(|o| o.terminal.as_str()), Some("succeeded"));

        // Now GPU 1 recovers: MUST spawn incarnation 2 on GPU 1 cleanly (no ghost `spawning = true`).
        sched.gpu_recovered(gpu_id(1));
        assert!(wait_until(Duration::from_secs(5), || {
            sched.gpu_occupancy().iter().any(|o| {
                o.gpu == gpu_id(1) && !o.out_of_service && o.worker_incarnation >= 2
            })
        }));

        // Follow-up width-2 gang runs across both GPUs [0, 1]!
        let f2 = submit_arbiter_gang(&sched, 996, 2, "run-after-rec1", "m-2", false)
            .recv_timeout(Duration::from_secs(5))
            .expect("width-2 job must run after GPU 1 recovers")
            .unwrap();
        assert_eq!(f2.outcome.as_ref().map(|o| o.terminal.as_str()), Some("succeeded"));

        let _ = done_tx.send(());
        sched.stop();
        srv.join().unwrap();
    }

    /// Regression: flapping `GpuFault -> GpuRecovered -> GpuFault` while a stale worker spawn
    /// (`inc = 1`) is still in flight MUST clear `self.spawning_gpus` unconditionally once the
    /// stale spawn finishes (even though the GPU is faulted again), so a subsequent `GpuRecovered`
    /// cleanly spawns a fresh worker instead of deadlocking with a leaked `spawning_gpus` entry.
    #[cfg(unix)]
    #[test]
    fn arbiter_flapping_gpu_fault_during_stale_spawn_clears_spawning_gpus_and_recovers() {
        use std::os::unix::net::UnixListener;
        use crate::arbiter_client::{ClientMsg, read_frame, write_frame};

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-flap-stale-spawn.sock");
        let listener = UnixListener::bind(&sock).unwrap();
        let (done_tx, done_rx) = mpsc::channel::<()>();

        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            write_frame(&mut stream, &mock_welcome(60_000)).unwrap();
            let req_id = match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                ClientMsg::AcquireLease { request_id, .. } => request_id,
                other => panic!("expected AcquireLease, got {other:?}"),
            };
            write_frame(
                &mut stream,
                &mock_grant(req_id, "lease-flap-2", vec![0, 1]),
            )
            .unwrap();
            let _ = done_rx.recv_timeout(Duration::from_secs(5));
        });

        let spawner = MockSpawner::new();
        let ((spawn1_started_tx, spawn1_started_rx), (unblock_spawn1_tx, unblock_spawn1_rx)) =
            (mpsc::channel(), mpsc::channel());
        spawner.spawn_hooks.lock().unwrap().insert(
            (gpu_id(1), 1),
            Box::new(move || {
                let _ = spawn1_started_tx.send(());
                let _ = unblock_spawn1_rx.recv_timeout(Duration::from_secs(5));
            }),
        );
        let stale_reaped = Arc::new(AtomicBool::new(false));
        let stale_reaped_flag = Arc::clone(&stale_reaped);
        spawner.reap_hooks.lock().unwrap().insert(
            (gpu_id(1), 1),
            Box::new(move || {
                stale_reaped_flag.store(true, Ordering::Release);
                true
            }),
        );

        let sched = boot_arbiter_sched(2, spawner.clone());
        let _arb = sched
            .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
            .expect("attach");

        // Submit elastic [1, 2] job so [0, 1] lease is granted and GPU 1 enters inc=1 spawn.
        let (r1_tx, r1_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(997),
                priority: Priority::Normal,
                model_key: "m-flap".into(),
                allowed_widths: vec![1, 2],
                is_gang_capable: true,
                per_rank_vram_bytes: 4 * GIB,
                per_rank_host_ram_bytes: GIB,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: make_gang_payload("run-flap-1", "m-flap"),
                reply: r1_tx,
            },
        );
        spawn1_started_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("GPU 1 inc=1 spawn must start");

        // Flap GpuFault -> GpuRecovered -> GpuFault while inc=1 spawn is still in flight:
        // Core bumps GPU 1 incarnation 1 -> 2, deferred spawn is suppressed by `spawning_gpus`,
        // then second GpuFault leaves GPU 1 faulted with `r.spawning == false`.
        sched.gpu_fault(gpu_id(1), "flap 1");
        sched.gpu_recovered(gpu_id(1));
        sched.gpu_fault(gpu_id(1), "flap 2");
        sched.caught_up();

        // Job 1 runs on healthy GPU 0 once GPU 1 is faulted.
        let f1 = r1_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("job 1 must run on GPU 0 while GPU 1 is faulted")
            .unwrap();
        assert_eq!(f1.outcome.as_ref().map(|o| o.terminal.as_str()), Some("succeeded"));

        // Unblock the stale inc=1 spawn: it MUST be reaped AND clear `spawning_gpus` even though
        // GPU 1 is currently faulted.
        unblock_spawn1_tx.send(()).unwrap();
        assert!(wait_until(Duration::from_secs(5), || {
            stale_reaped.load(Ordering::Acquire)
        }));
        sched.caught_up();

        // Subsequent GpuRecovered MUST cleanly spawn incarnation 3 on GPU 1 (proving `spawning_gpus`
        // was NOT leaked!) so a width-2 gang runs across [0, 1].
        sched.gpu_recovered(gpu_id(1));
        assert!(
            wait_until(Duration::from_secs(5), || {
                sched.gpu_occupancy().iter().any(|o| {
                    o.gpu == gpu_id(1) && !o.out_of_service && o.worker_incarnation >= 3
                })
            }),
            "GPU 1 must spawn fresh worker after stale spawn cleared spawning_gpus: {:?}",
            sched.gpu_occupancy()
        );

        let f2 = submit_arbiter_gang(&sched, 998, 2, "run-flap-2", "m-2", false)
            .recv_timeout(Duration::from_secs(5))
            .expect("width-2 gang must succeed once GPU 1 recovers")
            .unwrap();
        assert_eq!(f2.outcome.as_ref().map(|o| o.terminal.as_str()), Some("succeeded"));

        let _ = done_tx.send(());
        sched.stop();
        srv.join().unwrap();
    }

    /// Live `ShrinkVram` + `ExpandVram` UDS round-trip: solo job granted `94 GiB` ->
    /// `ShrinkVram(47 GiB)` sends live `WireCommand::SetVramCap(47 GiB)` without pausing or
    /// yielding the running job -> worker acks `WireEvent::VramCapApplied` -> engine replies
    /// `ClientMsg::VramShrunk(47 GiB)` -> `ExpandVram(94 GiB)` sends `SetVramCap(94 GiB)` and
    /// raises the active lease cap back to `94 GiB` while the job completes with zero yields.
    #[cfg(unix)]
    #[test]
    fn uds_live_vram_shrink_and_expand_without_pausing_job() {
        use crate::arbiter_client::{ClientMsg, ServerMsg, read_frame, write_frame};
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-live-shrink-expand.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let spawner = MockSpawner::new();
        spawner.behaviors.lock().unwrap().insert(
            gpu_id(0),
            MockWorkerBehavior {
                hold_before_reply_ms: 400,
                ..MockWorkerBehavior::default()
            },
        );

        let (running_tx, running_rx) = mpsc::channel::<()>();
        let (expanded_tx, expanded_rx) = mpsc::channel::<()>();

        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            assert!(matches!(
                hello,
                ClientMsg::Hello {
                    protocol_version: 1,
                    supports_partial_yield: true,
                    supports_vram_shrink: true,
                    ..
                }
            ));
            write_frame(
                &mut stream,
                &ServerMsg::Welcome {
                    protocol_version: 1,
                    server_version: "mock-arbiter/vram".into(),
                    heartbeat_interval_ms: 60_000,
                    vram_share_bytes: Some(24 * GIB),
                    gpus: vec![],
                },
            )
            .unwrap();

            let req_id = match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                ClientMsg::AcquireLease {
                    request_id,
                    min_vram_bytes,
                    ideal_vram_bytes,
                    ..
                } => {
                    assert_eq!(min_vram_bytes, 6 * GIB + (512 << 20));
                    assert!(
                        ideal_vram_bytes >= 40 * GIB,
                        "solo client supporting ShrinkVram must request full ideal VRAM (got {} GiB)",
                        ideal_vram_bytes / GIB
                    );
                    request_id
                }
                other => panic!("expected AcquireLease, got {other:?}"),
            };
            write_frame(
                &mut stream,
                &ServerMsg::Grant {
                    request_id: req_id,
                    lease_id: "lease-solo-94g".into(),
                    gpu_indices: vec![0],
                    vram_cap_bytes: 94 * GIB,
                    time_slice_ms: 15_000,
                },
            )
            .unwrap();

            running_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("job should start running");
            write_frame(
                &mut stream,
                &ServerMsg::ShrinkVram {
                    lease_id: "lease-solo-94g".into(),
                    target_vram_cap_bytes: 47 * GIB,
                    deadline_ms: 2_000,
                    reason: "elastic_vram_fair_share".into(),
                    gpu_indices: vec![0],
                    gpu_uuids: vec![gpu_id(0).as_str().to_owned()],
                },
            )
            .unwrap();

            let shrunk = loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    other => break other,
                }
            };
            assert_eq!(
                shrunk,
                ClientMsg::VramShrunk {
                    lease_id: "lease-solo-94g".into(),
                    vram_cap_bytes: 47 * GIB,
                    gpu_indices: vec![0],
                    gpu_uuids: vec![gpu_id(0).as_str().to_owned()],
                }
            );

            write_frame(
                &mut stream,
                &ServerMsg::ExpandVram {
                    lease_id: "lease-solo-94g".into(),
                    new_vram_cap_bytes: 94 * GIB,
                    gpu_indices: vec![0],
                    gpu_uuids: vec![gpu_id(0).as_str().to_owned()],
                },
            )
            .unwrap();
            let _ = expanded_rx.recv_timeout(Duration::from_secs(5));
        });

        let sched = NodeScheduler::boot(
            vec![GpuDeviceInfo {
                gpu: gpu_id(0),
                ordinal: 0,
                total_vram_bytes: 96 * GIB,
            }],
            PairwiseTopology::SingleGpu,
            Arc::new(HostRamBudget::new(256 * GIB)),
            Arc::clone(&spawner) as Arc<dyn WorkerSpawner>,
        )
        .expect("boot 1-GPU scheduler");
        assert!(wait_until(Duration::from_secs(5), || {
            sched
                .gpu_occupancy()
                .iter()
                .filter(|o| !o.out_of_service)
                .count()
                == 1
        }));
        let _arbiter = sched
            .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
            .expect("attach arbiter");

        let (r_tx, r_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(722),
                priority: Priority::Normal,
                model_key: "flux-40g".into(),
                allowed_widths: vec![1],
                per_rank_vram_bytes: 6 * GIB,
                concurrent_vram_bytes: 40 * GIB,
                bound_slots_vram_bytes: 40 * GIB,
                per_rank_host_ram_bytes: 2 * GIB,
                yieldable: true,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: make_gang_payload("run-live-vram", "flux-40g"),
                reply: r_tx,
            },
        );

        assert!(wait_until(Duration::from_secs(5), || {
            !spawner.invokes_seen.lock().unwrap().is_empty()
        }));
        running_tx.send(()).unwrap();

        assert!(
            wait_until(Duration::from_secs(5), || {
                let seen = spawner.vram_cap_cmds_seen.lock().unwrap();
                seen.len() >= 2
                    && seen[0].1 == 47 * GIB
                    && seen[1].1 == 94 * GIB
                    && sched
                        .active_external_lease()
                        .is_some_and(|l| l.vram_cap_for_gpu(0) == 94 * GIB)
            }),
            "expected live SetVramCap(47 GiB -> 94 GiB), seen={:?}, lease={:?}",
            *spawner.vram_cap_cmds_seen.lock().unwrap(),
            sched.active_external_lease()
        );
        let frame = r_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("job reply")
            .expect("job ok");
        assert_eq!(
            frame.outcome.as_ref().map(|o| o.terminal.as_str()),
            Some("succeeded")
        );
        assert!(
            spawner.yield_cmds_seen.lock().unwrap().is_empty(),
            "live ShrinkVram/ExpandVram must never pause or yield the running job"
        );
        expanded_tx.send(()).unwrap();
        sched.stop();
        srv.join().unwrap();
    }

    /// Multi-GPU heterogeneous `ShrinkVram` commits honest per-GPU caps (GPU 0 partial
    /// `94 -> 60 GiB`, GPU 1 full `47 GiB`), updates `core.external_lease` to the actual
    /// committed caps, and omits `gpu_uuids` when GPUs carry synthetic non-`GPU-`/`MIG-` IDs.
    #[cfg(unix)]
    #[test]
    fn multi_gpu_heterogeneous_shrink_commits_honest_per_gpu_caps_and_omits_synthetic_uuids() {
        use crate::arbiter_client::{ClientMsg, ServerMsg, read_frame, write_frame};
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-het-shrink.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let spawner = MockSpawner::new();
        let syn0 = PhysicalGpuId::new("cuda:0");
        let syn1 = PhysicalGpuId::new("cuda:1");
        spawner
            .vram_cap_actual_override
            .lock()
            .unwrap()
            .insert(syn0.clone(), 60 * GIB);
        spawner.behaviors.lock().unwrap().insert(
            syn0.clone(),
            MockWorkerBehavior {
                hold_before_reply_ms: 400,
                ..MockWorkerBehavior::default()
            },
        );
        spawner.behaviors.lock().unwrap().insert(
            syn1.clone(),
            MockWorkerBehavior {
                hold_before_reply_ms: 400,
                ..MockWorkerBehavior::default()
            },
        );

        let (running_tx, running_rx) = mpsc::channel::<()>();
        let (done_tx, done_rx) = mpsc::channel::<()>();

        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::Welcome {
                    protocol_version: 1,
                    server_version: "mock-arbiter/het".into(),
                    heartbeat_interval_ms: 60_000,
                    vram_share_bytes: Some(24 * GIB),
                    gpus: vec![],
                },
            )
            .unwrap();
            let req_id = match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                ClientMsg::AcquireLease { request_id, .. } => request_id,
                other => panic!("expected AcquireLease, got {other:?}"),
            };
            write_frame(
                &mut stream,
                &ServerMsg::Grant {
                    request_id: req_id,
                    lease_id: "lease-2gpu-het".into(),
                    gpu_indices: vec![0, 1],
                    vram_cap_bytes: 94 * GIB,
                    time_slice_ms: 15_000,
                },
            )
            .unwrap();
            running_rx.recv_timeout(Duration::from_secs(5)).unwrap();

            write_frame(
                &mut stream,
                &ServerMsg::ShrinkVram {
                    lease_id: "lease-2gpu-het".into(),
                    target_vram_cap_bytes: 47 * GIB,
                    deadline_ms: 2_000,
                    reason: "heterogeneous_test".into(),
                    gpu_indices: vec![0, 1],
                    gpu_uuids: Vec::new(),
                },
            )
            .unwrap();

            let mut got = Vec::new();
            while got.len() < 2 {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    ClientMsg::VramShrunk {
                        lease_id,
                        vram_cap_bytes,
                        gpu_indices,
                        gpu_uuids,
                    } => {
                        assert_eq!(lease_id, "lease-2gpu-het");
                        assert!(
                            gpu_uuids.is_empty(),
                            "synthetic non-GPU-/MIG- IDs must be omitted from VramShrunk.gpu_uuids (got {gpu_uuids:?})"
                        );
                        got.push((gpu_indices, vram_cap_bytes));
                    }
                    other => panic!("unexpected msg: {other:?}"),
                }
            }
            got.sort();
            assert_eq!(got, vec![(vec![0], 60 * GIB), (vec![1], 47 * GIB)]);
            let _ = done_rx.recv_timeout(Duration::from_secs(5));
        });

        let sched = NodeScheduler::boot(
            vec![
                GpuDeviceInfo {
                    gpu: syn0.clone(),
                    ordinal: 0,
                    total_vram_bytes: 96 * GIB,
                },
                GpuDeviceInfo {
                    gpu: syn1.clone(),
                    ordinal: 1,
                    total_vram_bytes: 96 * GIB,
                },
            ],
            PairwiseTopology::NvSwitchFull,
            Arc::new(HostRamBudget::new(256 * GIB)),
            Arc::clone(&spawner) as Arc<dyn WorkerSpawner>,
        )
        .expect("boot 2-GPU scheduler");
        assert!(wait_until(Duration::from_secs(5), || {
            sched
                .gpu_occupancy()
                .iter()
                .filter(|o| !o.out_of_service)
                .count()
                == 2
        }));
        let _arbiter = sched
            .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
            .expect("attach arbiter");

        let (r_tx, r_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(723),
                priority: Priority::Normal,
                model_key: "minimax-h3".into(),
                allowed_widths: vec![1, 2],
                is_gang_capable: true,
                workload_tokens: 60_000,
                per_rank_vram_bytes: 6 * GIB,
                concurrent_vram_bytes: 40 * GIB,
                per_rank_host_ram_bytes: 2 * GIB,
                yieldable: true,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: make_gang_payload("run-het-shrink", "minimax-h3"),
                reply: r_tx,
            },
        );
        assert!(wait_until(Duration::from_secs(5), || {
            spawner.invokes_seen.lock().unwrap().len() >= 2
        }));
        running_tx.send(()).unwrap();

        assert!(
            wait_until(Duration::from_secs(5), || {
                sched.active_external_lease().is_some_and(|l| {
                    l.vram_cap_for_gpu(0) == 60 * GIB && l.vram_cap_for_gpu(1) == 47 * GIB
                })
            }),
            "expected honest per-GPU committed caps (0: 60 GiB, 1: 47 GiB), got {:?}",
            sched.active_external_lease()
        );
        // GPU 0 achieved a partial reduction (60 GiB > 47 GiB target), so the scheduler must push
        // SetVramCap(60 GiB) back to widen GPU 0 from the unachieved 47 GiB target while GPU 1
        // stays at 47 GiB with no redundant push.
        assert!(
            wait_until(Duration::from_secs(5), || {
                let cmds = spawner.vram_cap_cmds_seen.lock().unwrap();
                let gpu0: Vec<u64> = cmds.iter().filter(|(g, _, _)| *g == syn0).map(|(_, l, _)| *l).collect();
                let gpu1: Vec<u64> = cmds.iter().filter(|(g, _, _)| *g == syn1).map(|(_, l, _)| *l).collect();
                gpu0 == vec![47 * GIB, 60 * GIB] && gpu1 == vec![47 * GIB]
            }),
            "partial reduction must push SetVramCap(60 GiB) back to GPU 0, got {:?}",
            *spawner.vram_cap_cmds_seen.lock().unwrap()
        );
        let frame = r_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        assert_eq!(
            frame.outcome.as_ref().map(|o| o.terminal.as_str()),
            Some("succeeded")
        );
        done_tx.send(()).unwrap();
        sched.stop();
        srv.join().unwrap();
    }

    /// Across Lease #1 -> `ShrinkVram(24 GiB)` -> `Yield` -> Lease #2 `Grant(94 GiB)`:
    /// 1. Under `#6526` lease-scoped workers, `Yield` retires & reaps incarnation 1 before
    ///    `Released`, and Lease #2 spawns fresh incarnation 2 whose `Command::Start` receives
    ///    `external_vram_cap_bytes == Some(94 GiB)` (with zero spurious `SetVramCap`).
    /// 2. If a still-live warm worker that previously received `SetVramCap(24 GiB)` receives a new
    ///    `ExternalLeaseGranted(94 GiB)` without retiring, `ExternalLeaseGranted` pushes
    ///    `SetVramCap(94 GiB)` so its `vram_cap_controller.live_cap_override()` widens cleanly.
    #[cfg(unix)]
    #[test]
    fn second_lease_grant_pushes_set_vram_cap_to_widen_previously_shrunk_warm_worker() {
        use crate::arbiter_client::{ClientMsg, ServerMsg, read_frame, write_frame};
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-regrant-widen.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let spawner = MockSpawner::new();
        spawner.behaviors.lock().unwrap().insert(
            gpu_id(0),
            MockWorkerBehavior {
                hold_before_reply_ms: 250,
                ..MockWorkerBehavior::default()
            },
        );

        let (job1_running_tx, job1_running_rx) = mpsc::channel::<()>();
        let (job1_done_tx, job1_done_rx) = mpsc::channel::<()>();
        let (shrink2_tx, shrink2_rx) = mpsc::channel::<()>();
        let (shrink2_done_tx, shrink2_done_rx) = mpsc::channel::<()>();
        let (done_tx, done_rx) = mpsc::channel::<()>();

        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::Welcome {
                    protocol_version: 1,
                    server_version: "mock-arbiter/regrant".into(),
                    heartbeat_interval_ms: 60_000,
                    vram_share_bytes: Some(24 * GIB),
                    gpus: vec![],
                },
            )
            .unwrap();

            let req1 = match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                ClientMsg::AcquireLease { request_id, .. } => request_id,
                other => panic!("expected AcquireLease #1, got {other:?}"),
            };
            write_frame(
                &mut stream,
                &ServerMsg::Grant {
                    request_id: req1,
                    lease_id: "lease-1".into(),
                    gpu_indices: vec![0],
                    vram_cap_bytes: 94 * GIB,
                    time_slice_ms: 15_000,
                },
            )
            .unwrap();
            job1_running_rx.recv_timeout(Duration::from_secs(5)).unwrap();

            write_frame(
                &mut stream,
                &ServerMsg::ShrinkVram {
                    lease_id: "lease-1".into(),
                    target_vram_cap_bytes: 24 * GIB,
                    deadline_ms: 2_000,
                    reason: "peer_arrived".into(),
                    gpu_indices: vec![0],
                    gpu_uuids: vec![gpu_id(0).as_str().to_owned()],
                },
            )
            .unwrap();
            loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    ClientMsg::VramShrunk {
                        lease_id,
                        vram_cap_bytes,
                        ..
                    } => {
                        assert_eq!(lease_id, "lease-1");
                        assert_eq!(vram_cap_bytes, 24 * GIB);
                        break;
                    }
                    other => panic!("expected VramShrunk, got {other:?}"),
                }
            }

            job1_done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::Yield {
                    lease_id: "lease-1".into(),
                    deadline_ms: 2_000,
                    reason: "reclaim_between_jobs".into(),
                    gpu_indices: Vec::new(),
                    gpu_uuids: Vec::new(),
                },
            )
            .unwrap();
            loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    ClientMsg::Released { lease_id, .. } => {
                        assert_eq!(lease_id, "lease-1");
                        break;
                    }
                    other => panic!("expected Released, got {other:?}"),
                }
            }

            let req2 = loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    ClientMsg::AcquireLease { request_id, .. } => break request_id,
                    other => panic!("expected AcquireLease #2, got {other:?}"),
                }
            };
            write_frame(
                &mut stream,
                &ServerMsg::Grant {
                    request_id: req2,
                    lease_id: "lease-2".into(),
                    gpu_indices: vec![0],
                    vram_cap_bytes: 94 * GIB,
                    time_slice_ms: 15_000,
                },
            )
            .unwrap();

            shrink2_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::ShrinkVram {
                    lease_id: "lease-2".into(),
                    target_vram_cap_bytes: 24 * GIB,
                    deadline_ms: 2_000,
                    reason: "shrink_warm_inc2".into(),
                    gpu_indices: vec![0],
                    gpu_uuids: vec![gpu_id(0).as_str().to_owned()],
                },
            )
            .unwrap();
            loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    ClientMsg::VramShrunk {
                        lease_id,
                        vram_cap_bytes,
                        ..
                    } => {
                        assert_eq!(lease_id, "lease-2");
                        assert_eq!(vram_cap_bytes, 24 * GIB);
                        break;
                    }
                    other => panic!("expected VramShrunk on lease-2, got {other:?}"),
                }
            }
            shrink2_done_tx.send(()).unwrap();
            let _ = done_rx.recv_timeout(Duration::from_secs(5));
        });

        let sched = NodeScheduler::boot(
            vec![GpuDeviceInfo {
                gpu: gpu_id(0),
                ordinal: 0,
                total_vram_bytes: 96 * GIB,
            }],
            PairwiseTopology::SingleGpu,
            Arc::new(HostRamBudget::new(256 * GIB)),
            Arc::clone(&spawner) as Arc<dyn WorkerSpawner>,
        )
        .expect("boot 1-GPU scheduler");
        assert!(wait_until(Duration::from_secs(5), || {
            sched
                .gpu_occupancy()
                .iter()
                .filter(|o| !o.out_of_service)
                .count()
                == 1
        }));
        let _arbiter = sched
            .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
            .expect("attach arbiter");

        let (r1_tx, r1_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(724),
                priority: Priority::Normal,
                model_key: "flux-40g".into(),
                allowed_widths: vec![1],
                per_rank_vram_bytes: 6 * GIB,
                concurrent_vram_bytes: 40 * GIB,
                per_rank_host_ram_bytes: 2 * GIB,
                yieldable: true,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: make_gang_payload("run-lease1", "flux-40g"),
                reply: r1_tx,
            },
        );
        assert!(wait_until(Duration::from_secs(5), || {
            !spawner.invokes_seen.lock().unwrap().is_empty()
        }));
        assert!(
            spawner.vram_cap_cmds_seen.lock().unwrap().is_empty(),
            "fresh Lease #1 Grant must not send spurious SetVramCap before any ShrinkVram"
        );
        job1_running_tx.send(()).unwrap();
        let frame1 = r1_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        assert_eq!(
            frame1.outcome.as_ref().map(|o| o.terminal.as_str()),
            Some("succeeded")
        );
        assert_eq!(spawner.vram_cap_cmds_seen.lock().unwrap().len(), 1);
        assert_eq!(spawner.vram_cap_cmds_seen.lock().unwrap()[0].1, 24 * GIB);
        job1_done_tx.send(()).unwrap();

        assert!(wait_until(Duration::from_secs(5), || {
            sched.active_external_lease().is_none()
        }));

        // Part 1: under #6526 lease-scoped teardown, Yield retired incarnation 1 and Lease #2
        // spawns fresh incarnation 2 receiving Start.external_vram_cap_bytes == Some(94 GiB)
        // with zero spurious SetVramCap.
        let (r2_tx, r2_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(725),
                priority: Priority::Normal,
                model_key: "flux-40g".into(),
                allowed_widths: vec![1],
                per_rank_vram_bytes: 6 * GIB,
                concurrent_vram_bytes: 40 * GIB,
                per_rank_host_ram_bytes: 2 * GIB,
                yieldable: true,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: make_gang_payload("run-lease2", "flux-40g"),
                reply: r2_tx,
            },
        );
        let frame2 = r2_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        assert_eq!(
            frame2.outcome.as_ref().map(|o| o.terminal.as_str()),
            Some("succeeded")
        );
        assert_eq!(
            spawner.spawns.lock().unwrap().len(),
            2,
            "lease-scoped Yield must retire incarnation 1 and spawn fresh incarnation 2 on Lease #2"
        );
        assert!(
            spawner
                .start_external_vram_caps_seen
                .lock()
                .unwrap()
                .contains(&(gpu_id(0), 2, Some(94 * GIB))),
            "fresh Lease #2 incarnation 2 must receive Start.external_vram_cap_bytes == Some(94 GiB)"
        );
        assert_eq!(
            spawner.vram_cap_cmds_seen.lock().unwrap().len(),
            1,
            "fresh Lease #2 incarnation 2 must not receive spurious SetVramCap"
        );

        // Part 2: shrink warm incarnation 2 to 24 GiB, then replace lease directly with 94 GiB
        // while incarnation 2 stays live -> ExternalLeaseGranted must push SetVramCap(94 GiB) to
        // widen the warm worker's live_cap_override without restarting it.
        shrink2_tx.send(()).unwrap();
        shrink2_done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let _ = sched.inbox.send(InboxMsg::ExternalLeaseGranted(ExternalGpuLease {
            lease_id: "lease-3".into(),
            gpu_indices: vec![0],
            vram_cap_bytes: 94 * GIB,
            time_slice_ms: 15_000,
            ..Default::default()
        }));
        sched.caught_up();

        let caps_seen: Vec<u64> = spawner
            .vram_cap_cmds_seen
            .lock()
            .unwrap()
            .iter()
            .map(|(_, lim, _)| *lim)
            .collect();
        assert_eq!(
            caps_seen,
            vec![24 * GIB, 24 * GIB, 94 * GIB],
            "ExternalLeaseGranted(94 GiB) on a still-live shrunk warm worker must push SetVramCap(94 GiB)"
        );
        assert_eq!(
            spawner.spawns.lock().unwrap().len(),
            2,
            "direct ExternalLeaseGranted widening must keep warm incarnation 2 alive"
        );
        done_tx.send(()).unwrap();
        sched.stop();
        srv.join().unwrap();
    }

    /// Live `ShrinkVram` must never falsely confirm `VramShrunk` for a GPU occupied by an active
    /// standalone worker (such as a package with custom GPU kernels or an `ExclusiveLease`), even
    /// though that GPU's permanent worker is idle. Sibling GPUs without standalone workers shrink
    /// cleanly, and once the standalone worker finishes the previously occupied GPU shrinks cleanly.
    #[cfg(unix)]
    #[test]
    fn shrink_vram_refuses_confirmation_while_standalone_worker_occupies_gpu() {
        use crate::arbiter_client::{ClientMsg, ServerMsg, read_frame, write_frame};
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-standalone-shrink.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let spawner = MockSpawner::new();
        let (standalone_ready_tx, standalone_ready_rx) = mpsc::channel::<()>();
        let (after_first_shrink_tx, after_first_shrink_rx) = mpsc::channel::<()>();
        let (standalone_done_tx, standalone_done_rx) = mpsc::channel::<()>();
        let (after_second_shrink_tx, after_second_shrink_rx) = mpsc::channel::<()>();
        let (done_tx, done_rx) = mpsc::channel::<()>();

        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::Welcome {
                    protocol_version: 1,
                    server_version: "mock-arbiter/standalone".into(),
                    heartbeat_interval_ms: 60_000,
                    vram_share_bytes: Some(24 * GIB),
                    gpus: vec![],
                },
            )
            .unwrap();

            let req_id = match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                ClientMsg::AcquireLease { request_id, .. } => request_id,
                other => panic!("expected AcquireLease, got {other:?}"),
            };
            write_frame(
                &mut stream,
                &ServerMsg::Grant {
                    request_id: req_id,
                    lease_id: "lease-standalone".into(),
                    gpu_indices: vec![0, 1],
                    vram_cap_bytes: 94 * GIB,
                    time_slice_ms: 15_000,
                },
            )
            .unwrap();

            standalone_ready_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            // Request ShrinkVram on BOTH GPUs while GPU 0 runs a standalone worker and GPU 1 is idle.
            write_frame(
                &mut stream,
                &ServerMsg::ShrinkVram {
                    lease_id: "lease-standalone".into(),
                    target_vram_cap_bytes: 47 * GIB,
                    deadline_ms: 2_000,
                    reason: "peer_arrived".into(),
                    gpu_indices: vec![0, 1],
                    gpu_uuids: vec![gpu_id(0).as_str().to_owned(), gpu_id(1).as_str().to_owned()],
                },
            )
            .unwrap();
            // Must confirm ONLY GPU 1 — NEVER GPU 0 while the standalone worker occupies GPU 0.
            let msg1 = loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    other => break other,
                }
            };
            assert_eq!(
                msg1,
                ClientMsg::VramShrunk {
                    lease_id: "lease-standalone".into(),
                    vram_cap_bytes: 47 * GIB,
                    gpu_indices: vec![1],
                    gpu_uuids: vec![gpu_id(1).as_str().to_owned()],
                }
            );
            after_first_shrink_tx.send(()).unwrap();

            // Once the standalone worker exits, ShrinkVram([0]) succeeds and confirms GPU 0.
            standalone_done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::ShrinkVram {
                    lease_id: "lease-standalone".into(),
                    target_vram_cap_bytes: 47 * GIB,
                    deadline_ms: 2_000,
                    reason: "after_standalone_exit".into(),
                    gpu_indices: vec![0],
                    gpu_uuids: vec![gpu_id(0).as_str().to_owned()],
                },
            )
            .unwrap();
            let msg2 = loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    other => break other,
                }
            };
            assert_eq!(
                msg2,
                ClientMsg::VramShrunk {
                    lease_id: "lease-standalone".into(),
                    vram_cap_bytes: 47 * GIB,
                    gpu_indices: vec![0],
                    gpu_uuids: vec![gpu_id(0).as_str().to_owned()],
                }
            );
            after_second_shrink_tx.send(()).unwrap();
            let _ = done_rx.recv_timeout(Duration::from_secs(5));
        });

        let sched = NodeScheduler::boot(
            vec![
                GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 96 * GIB },
                GpuDeviceInfo { gpu: gpu_id(1), ordinal: 1, total_vram_bytes: 96 * GIB },
            ],
            PairwiseTopology::NvSwitchFull,
            Arc::new(HostRamBudget::new(256 * GIB)),
            Arc::clone(&spawner) as Arc<dyn WorkerSpawner>,
        )
        .expect("boot 2-GPU scheduler");
        assert!(wait_until(Duration::from_secs(5), || {
            sched.gpu_occupancy().iter().filter(|o| !o.out_of_service).count() == 2
        }));
        let _arbiter = sched
            .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
            .expect("attach arbiter");

        // Dispatch a standalone-worker job onto GPU 0 (`uses_standalone_worker = true`); the
        // permanent worker on GPU 0 stays alive and idle while the standalone process holds VRAM.
        let (g_tx, g_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(930),
                priority: Priority::Normal,
                model_key: "custom-kernel-pkg".into(),
                allowed_widths: vec![1],
                preferred_gpus: vec![gpu_id(0)],
                per_rank_vram_bytes: 6 * GIB,
                per_rank_host_ram_bytes: 2 * GIB,
                ..JobSpec::default()
            },
            JobMeta {
                uses_standalone_worker: true,
                ..Default::default()
            },
            JobAction::OnDispatch(Box::new(move |r| {
                let _ = g_tx.send(r);
            })),
        );
        let grant = g_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        assert_eq!(grant.gang_gpus, vec![gpu_id(0)]);
        assert!(grant.has_permanent_workers());
        grant.mark_standalone_worker_active();
        sched.caught_up();

        standalone_ready_tx.send(()).unwrap();
        after_first_shrink_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(sched.pending_vram_shrink_count(), 0);
        // GPU 0's permanent worker was never asked to confirm ShrinkVram while standalone held GPU 0,
        // and GPU 0's lease cap remains honest at 94 GiB while GPU 1 shrank to 47 GiB.
        assert!(
            !spawner
                .vram_cap_cmds_seen
                .lock()
                .unwrap()
                .iter()
                .any(|(g, _, _)| *g == gpu_id(0)),
            "GPU 0 permanent worker must not be sent ShrinkVram while standalone worker holds GPU 0"
        );
        let lease_mid = sched.active_external_lease().unwrap();
        assert_eq!(lease_mid.vram_cap_for_gpu(0), 94 * GIB);
        assert_eq!(lease_mid.vram_cap_for_gpu(1), 47 * GIB);

        // Finish standalone worker -> subsequent ShrinkVram([0]) now succeeds cleanly.
        grant.finish(true, "");
        sched.caught_up();
        standalone_done_tx.send(()).unwrap();
        after_second_shrink_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(
            sched.active_external_lease().unwrap().vram_cap_for_gpu(0),
            47 * GIB
        );

        done_tx.send(()).unwrap();
        sched.stop();
        srv.join().unwrap();
    }

    /// `ExternalLeaseExpanded` must push `SetVramCap` only after verifying the lease is still held
    /// and not yielding: stale lease IDs or expansion arriving during a full yield must not emit
    /// `WireCommand::SetVramCap`.
    #[cfg(unix)]
    #[test]
    fn stale_or_yielding_external_lease_expanded_does_not_push_set_vram_cap() {
        use crate::arbiter_client::{ClientMsg, ServerMsg, read_frame, write_frame};
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-expand-guard.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let spawner = MockSpawner::new();
        let (done_tx, done_rx) = mpsc::channel::<()>();

        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::Welcome {
                    protocol_version: 1,
                    server_version: "mock-arbiter/expand-guard".into(),
                    heartbeat_interval_ms: 60_000,
                    vram_share_bytes: Some(24 * GIB),
                    gpus: vec![],
                },
            )
            .unwrap();
            let req = match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                ClientMsg::AcquireLease { request_id, .. } => request_id,
                other => panic!("expected AcquireLease, got {other:?}"),
            };
            write_frame(
                &mut stream,
                &ServerMsg::Grant {
                    request_id: req,
                    lease_id: "lease-held".into(),
                    gpu_indices: vec![0],
                    vram_cap_bytes: 63 * GIB,
                    time_slice_ms: 15_000,
                },
            )
            .unwrap();
            let _ = done_rx.recv_timeout(Duration::from_secs(5));
        });

        let sched = NodeScheduler::boot(
            vec![
                GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 96 * GIB },
                GpuDeviceInfo { gpu: gpu_id(1), ordinal: 1, total_vram_bytes: 96 * GIB },
            ],
            PairwiseTopology::NvSwitchFull,
            Arc::new(HostRamBudget::new(256 * GIB)),
            Arc::clone(&spawner) as Arc<dyn WorkerSpawner>,
        )
        .expect("boot 2-GPU scheduler");
        assert!(wait_until(Duration::from_secs(5), || {
            sched.gpu_occupancy().iter().filter(|o| !o.out_of_service).count() == 2
        }));
        let _arbiter = sched
            .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
            .expect("attach arbiter");

        // Acquire `lease-held` on [0] via a quick job.
        let (r_tx, r_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(931),
                priority: Priority::Normal,
                model_key: "klein".into(),
                allowed_widths: vec![1],
                per_rank_vram_bytes: 6 * GIB,
                per_rank_host_ram_bytes: 2 * GIB,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: make_gang_payload("run-expand-guard", "klein"),
                reply: r_tx,
            },
        );
        assert!(r_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap().ok);
        spawner.vram_cap_cmds_seen.lock().unwrap().clear();

        // 1. Stale lease ID must NOT push SetVramCap to GPU 1.
        sched
            .inbox
            .send(InboxMsg::ExternalLeaseExpanded {
                lease_id: "lease-stale".into(),
                gpu_indices: vec![1],
                gpu_uuids: vec![gpu_id(1).as_str().to_owned()],
                vram_cap_bytes: 24 * GIB,
            })
            .unwrap();
        sched.caught_up();
        assert!(
            spawner.vram_cap_cmds_seen.lock().unwrap().is_empty(),
            "stale ExternalLeaseExpanded must not push SetVramCap"
        );

        // 2. Active lease currently yielding must NOT push SetVramCap either.
        let (y_tx, _y_rx) = mpsc::channel();
        sched
            .inbox
            .send(InboxMsg::BeginExternalYield {
                lease_id: "lease-held".into(),
                reason: "preempt".into(),
                reply: y_tx,
            })
            .unwrap();
        sched
            .inbox
            .send(InboxMsg::ExternalLeaseExpanded {
                lease_id: "lease-held".into(),
                gpu_indices: vec![1],
                gpu_uuids: vec![gpu_id(1).as_str().to_owned()],
                vram_cap_bytes: 24 * GIB,
            })
            .unwrap();
        sched.caught_up();
        assert!(
            spawner.vram_cap_cmds_seen.lock().unwrap().is_empty(),
            "ExternalLeaseExpanded while yielding must not push SetVramCap"
        );

        done_tx.send(()).unwrap();
        sched.stop();
        srv.join().unwrap();
    }

    /// When `RetireIdleWorkers` removes an idle worker that has an open pending live shrink, the
    /// shrink entry for that GPU is marked failed immediately so pending shrinks complete cleanly
    /// instead of hanging forever.
    #[cfg(unix)]
    #[test]
    fn retire_idle_workers_during_live_shrink_fails_pending_shrink_cleanly() {
        use crate::arbiter_client::{ClientMsg, ServerMsg, read_frame, write_frame};
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-retire-shrink.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let spawner = MockSpawner::new();
        // Hold GPU 0's VramCapApplied reply so GPU 0 stays awaiting when RetireIdleWorkers runs.
        spawner.defer_vram_cap_reply.lock().unwrap().insert(gpu_id(0));
        let (ready_tx, ready_rx) = mpsc::channel::<()>();
        let (shrunk_tx, shrunk_rx) = mpsc::channel::<ClientMsg>();
        let (done_tx, done_rx) = mpsc::channel::<()>();

        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::Welcome {
                    protocol_version: 1,
                    server_version: "mock-arbiter/retire".into(),
                    heartbeat_interval_ms: 60_000,
                    vram_share_bytes: Some(24 * GIB),
                    gpus: vec![],
                },
            )
            .unwrap();
            let req = match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                ClientMsg::AcquireLease { request_id, .. } => request_id,
                other => panic!("expected AcquireLease, got {other:?}"),
            };
            write_frame(
                &mut stream,
                &ServerMsg::Grant {
                    request_id: req,
                    lease_id: "lease-retire".into(),
                    gpu_indices: vec![0, 1],
                    vram_cap_bytes: 94 * GIB,
                    time_slice_ms: 15_000,
                },
            )
            .unwrap();
            ready_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::ShrinkVram {
                    lease_id: "lease-retire".into(),
                    target_vram_cap_bytes: 47 * GIB,
                    deadline_ms: 2_000,
                    reason: "peer_arrived".into(),
                    gpu_indices: vec![0, 1],
                    gpu_uuids: vec![gpu_id(0).as_str().to_owned(), gpu_id(1).as_str().to_owned()],
                },
            )
            .unwrap();
            let msg = loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    other => break other,
                }
            };
            shrunk_tx.send(msg).unwrap();
            let _ = done_rx.recv_timeout(Duration::from_secs(5));
        });

        let sched = NodeScheduler::boot(
            vec![
                GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 96 * GIB },
                GpuDeviceInfo { gpu: gpu_id(1), ordinal: 1, total_vram_bytes: 96 * GIB },
            ],
            PairwiseTopology::NvSwitchFull,
            Arc::new(HostRamBudget::new(256 * GIB)),
            Arc::clone(&spawner) as Arc<dyn WorkerSpawner>,
        )
        .expect("boot 2-GPU scheduler");
        assert!(wait_until(Duration::from_secs(5), || {
            sched.gpu_occupancy().iter().filter(|o| !o.out_of_service).count() == 2
        }));
        let _arbiter = sched
            .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
            .expect("attach arbiter");

        // Warm up lease-retire via a quick job, then leave both workers idle.
        let (r_tx, r_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(932),
                priority: Priority::Normal,
                model_key: "klein".into(),
                allowed_widths: vec![1],
                per_rank_vram_bytes: 6 * GIB,
                per_rank_host_ram_bytes: 2 * GIB,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: make_gang_payload("run-retire-warm", "klein"),
                reply: r_tx,
            },
        );
        assert!(r_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap().ok);

        ready_tx.send(()).unwrap();
        assert!(wait_until(Duration::from_secs(5), || {
            spawner.vram_cap_cmds_seen.lock().unwrap().len() >= 2
                && sched.pending_vram_shrink_count() == 1
        }));

        // Retire idle workers while GPU 0 still has an open pending shrink.
        sched.retire_idle_workers();

        // Pending shrink completes immediately: GPU 1 commits VramShrunk(47 GiB), GPU 0 is marked
        // failed (stays honest at 94 GiB), and pending_vram_shrinks drains to 0!
        let msg = shrunk_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(
            msg,
            ClientMsg::VramShrunk {
                lease_id: "lease-retire".into(),
                vram_cap_bytes: 47 * GIB,
                gpu_indices: vec![1],
                gpu_uuids: vec![gpu_id(1).as_str().to_owned()],
            }
        );
        assert_eq!(sched.pending_vram_shrink_count(), 0);
        let lease = sched.active_external_lease().unwrap();
        assert_eq!(lease.vram_cap_for_gpu(0), 94 * GIB);
        assert_eq!(lease.vram_cap_for_gpu(1), 47 * GIB);

        done_tx.send(()).unwrap();
        sched.stop();
        srv.join().unwrap();
    }

    /// Canceling an active job while a live `ShrinkVram` is in flight finishes cleanly without
    /// hanging `VramShrunk` or leaking the pre-shrink cap onto subsequent jobs.
    #[cfg(unix)]
    #[test]
    fn job_canceled_during_live_shrink_completes_vram_shrunk_without_hanging() {
        use crate::arbiter_client::{ClientMsg, ServerMsg, read_frame, write_frame};
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-cancel-during-shrink.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let spawner = MockSpawner::new();
        spawner.behaviors.lock().unwrap().insert(
            gpu_id(0),
            MockWorkerBehavior {
                yield_at_step: Some((2, 20)),
                ..MockWorkerBehavior::default()
            },
        );
        // Defer VramCapApplied until Cancel unwinds the invoke (matching runtime drain after cancel).
        spawner.defer_vram_cap_reply.lock().unwrap().insert(gpu_id(0));
        let (running_tx, running_rx) = mpsc::channel::<()>();
        let (shrunk_tx, shrunk_rx) = mpsc::channel::<ClientMsg>();
        let (done_tx, done_rx) = mpsc::channel::<()>();

        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::Welcome {
                    protocol_version: 1,
                    server_version: "mock-arbiter/cancel".into(),
                    heartbeat_interval_ms: 60_000,
                    vram_share_bytes: Some(24 * GIB),
                    gpus: vec![],
                },
            )
            .unwrap();
            let req = match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                ClientMsg::AcquireLease { request_id, .. } => request_id,
                other => panic!("expected AcquireLease, got {other:?}"),
            };
            write_frame(
                &mut stream,
                &ServerMsg::Grant {
                    request_id: req,
                    lease_id: "lease-cancel".into(),
                    gpu_indices: vec![0],
                    vram_cap_bytes: 94 * GIB,
                    time_slice_ms: 15_000,
                },
            )
            .unwrap();

            running_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::ShrinkVram {
                    lease_id: "lease-cancel".into(),
                    target_vram_cap_bytes: 47 * GIB,
                    deadline_ms: 2_000,
                    reason: "peer_arrived".into(),
                    gpu_indices: vec![0],
                    gpu_uuids: vec![gpu_id(0).as_str().to_owned()],
                },
            )
            .unwrap();
            let msg = loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    other => break other,
                }
            };
            shrunk_tx.send(msg).unwrap();
            let _ = done_rx.recv_timeout(Duration::from_secs(5));
        });

        let sched = NodeScheduler::boot(
            vec![GpuDeviceInfo {
                gpu: gpu_id(0),
                ordinal: 0,
                total_vram_bytes: 96 * GIB,
            }],
            PairwiseTopology::SingleGpu,
            Arc::new(HostRamBudget::new(256 * GIB)),
            Arc::clone(&spawner) as Arc<dyn WorkerSpawner>,
        )
        .expect("boot 1-GPU scheduler");
        assert!(wait_until(Duration::from_secs(5), || {
            sched.gpu_occupancy().iter().filter(|o| !o.out_of_service).count() == 1
        }));
        let _arbiter = sched
            .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
            .expect("attach arbiter");

        let (r1_tx, r1_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(933),
                priority: Priority::Normal,
                model_key: "flux-40g".into(),
                allowed_widths: vec![1],
                per_rank_vram_bytes: 6 * GIB,
                concurrent_vram_bytes: 40 * GIB,
                per_rank_host_ram_bytes: 2 * GIB,
                yieldable: true,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: make_gang_payload("run-bg-cancel-shrink", "flux-40g"),
                reply: r1_tx,
            },
        );
        assert!(wait_until(Duration::from_secs(5), || {
            !spawner.invokes_seen.lock().unwrap().is_empty()
        }));
        running_tx.send(()).unwrap();
        assert!(wait_until(Duration::from_secs(5), || {
            !spawner.vram_cap_cmds_seen.lock().unwrap().is_empty()
                && sched.pending_vram_shrink_count() == 1
        }));

        // Cancel the running job while ShrinkVram is still awaiting VramCapApplied.
        sched.cancel_job(JobId(933), "user_canceled");
        let f1 = r1_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        assert_eq!(
            f1.outcome.as_ref().map(|o| o.terminal.as_str()),
            Some("canceled")
        );

        let shrunk = shrunk_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(
            shrunk,
            ClientMsg::VramShrunk {
                lease_id: "lease-cancel".into(),
                vram_cap_bytes: 47 * GIB,
                gpu_indices: vec![0],
                gpu_uuids: vec![gpu_id(0).as_str().to_owned()],
            }
        );
        assert_eq!(sched.pending_vram_shrink_count(), 0);
        assert_eq!(
            sched.active_external_lease().unwrap().vram_cap_for_gpu(0),
            47 * GIB
        );

        // Next job must observe the shrunken 47 GiB cap (no leaked 94 GiB cap).
        spawner.defer_vram_cap_reply.lock().unwrap().clear();
        spawner.start_vram_limits_seen.lock().unwrap().clear();
        let (r2_tx, r2_rx) = mpsc::channel();
        let mut p2 = make_gang_payload("run-after-cancel-shrink", "flux-40g");
        p2.start_template.application = "flux_40g:after_cancel".into();
        sched.submit_job(
            JobSpec {
                id: JobId(934),
                priority: Priority::Normal,
                model_key: "flux-40g".into(),
                allowed_widths: vec![1],
                per_rank_vram_bytes: 6 * GIB,
                per_rank_host_ram_bytes: 2 * GIB,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: p2,
                reply: r2_tx,
            },
        );
        let f2 = r2_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        assert_eq!(
            f2.outcome.as_ref().map(|o| o.terminal.as_str()),
            Some("succeeded")
        );
        assert_eq!(
            spawner.start_vram_limits_seen.lock().unwrap().last().cloned(),
            Some((gpu_id(0), Some(47 * GIB)))
        );

        done_tx.send(()).unwrap();
        sched.stop();
        srv.join().unwrap();
    }

    /// When a worker dies during a live `ShrinkVram`, its ordinal is marked failed immediately so
    /// the shrink tracker wakes cleanly (never hangs), surviving GPUs report `VramShrunk` honestly,
    /// and the dead GPU is omitted from `VramShrunk`.
    #[cfg(unix)]
    #[test]
    fn worker_death_during_live_shrink_fails_ordinal_cleanly_without_hanging() {
        use crate::arbiter_client::{ClientMsg, ServerMsg, read_frame, write_frame};
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-death-during-shrink.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let spawner = MockSpawner::new();
        spawner.defer_vram_cap_reply.lock().unwrap().insert(gpu_id(0));
        let (ready_tx, ready_rx) = mpsc::channel::<()>();
        let (shrunk_tx, shrunk_rx) = mpsc::channel::<ClientMsg>();
        let (done_tx, done_rx) = mpsc::channel::<()>();

        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::Welcome {
                    protocol_version: 1,
                    server_version: "mock-arbiter/death".into(),
                    heartbeat_interval_ms: 60_000,
                    vram_share_bytes: Some(24 * GIB),
                    gpus: vec![],
                },
            )
            .unwrap();
            let req = match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                ClientMsg::AcquireLease { request_id, .. } => request_id,
                other => panic!("expected AcquireLease, got {other:?}"),
            };
            write_frame(
                &mut stream,
                &ServerMsg::Grant {
                    request_id: req,
                    lease_id: "lease-death".into(),
                    gpu_indices: vec![0, 1],
                    vram_cap_bytes: 94 * GIB,
                    time_slice_ms: 15_000,
                },
            )
            .unwrap();
            ready_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::ShrinkVram {
                    lease_id: "lease-death".into(),
                    target_vram_cap_bytes: 47 * GIB,
                    deadline_ms: 2_000,
                    reason: "peer_arrived".into(),
                    gpu_indices: vec![0, 1],
                    gpu_uuids: vec![gpu_id(0).as_str().to_owned(), gpu_id(1).as_str().to_owned()],
                },
            )
            .unwrap();
            let msg = loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    other => break other,
                }
            };
            shrunk_tx.send(msg).unwrap();
            let _ = done_rx.recv_timeout(Duration::from_secs(5));
        });

        let sched = NodeScheduler::boot(
            vec![
                GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 96 * GIB },
                GpuDeviceInfo { gpu: gpu_id(1), ordinal: 1, total_vram_bytes: 96 * GIB },
            ],
            PairwiseTopology::NvSwitchFull,
            Arc::new(HostRamBudget::new(256 * GIB)),
            Arc::clone(&spawner) as Arc<dyn WorkerSpawner>,
        )
        .expect("boot 2-GPU scheduler");
        assert!(wait_until(Duration::from_secs(5), || {
            sched.gpu_occupancy().iter().filter(|o| !o.out_of_service).count() == 2
        }));
        let _arbiter = sched
            .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
            .expect("attach arbiter");

        let (r_tx, r_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(935),
                priority: Priority::Normal,
                model_key: "klein".into(),
                allowed_widths: vec![1],
                per_rank_vram_bytes: 6 * GIB,
                per_rank_host_ram_bytes: 2 * GIB,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: make_gang_payload("run-death-warm", "klein"),
                reply: r_tx,
            },
        );
        assert!(r_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap().ok);

        ready_tx.send(()).unwrap();
        assert!(wait_until(Duration::from_secs(5), || {
            spawner.vram_cap_cmds_seen.lock().unwrap().len() >= 2
                && sched.pending_vram_shrink_count() == 1
        }));

        // Drop GPU 0's worker IPC stream mid-shrink (unexpected worker death).
        spawner.drop_worker_stream(&gpu_id(0), 1);

        let shrunk = shrunk_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(
            shrunk,
            ClientMsg::VramShrunk {
                lease_id: "lease-death".into(),
                vram_cap_bytes: 47 * GIB,
                gpu_indices: vec![1],
                gpu_uuids: vec![gpu_id(1).as_str().to_owned()],
            }
        );
        assert_eq!(sched.pending_vram_shrink_count(), 0);
        let lease = sched.active_external_lease().unwrap();
        assert_eq!(lease.vram_cap_for_gpu(0), 94 * GIB);
        assert_eq!(lease.vram_cap_for_gpu(1), 47 * GIB);

        done_tx.send(()).unwrap();
        sched.stop();
        srv.join().unwrap();
    }

    /// Shrinking close to (and right at) the minimum VRAM the lease asked for (`6 GiB + 512 MiB`
    /// worker reserve) converges cleanly without false failure or underflow, and a follow-up job
    /// needing `6 GiB` still dispatches under the shrunken lease. A subsequent shrink below the
    /// worker's floor (e.g. `256 MiB < LEAST_VRAM_BYTES`) also completes without underflow or
    /// bogus confirmation.
    #[cfg(unix)]
    #[test]
    fn shrink_vram_near_lease_minimum_converges_cleanly_without_underflow() {
        use crate::arbiter_client::{ClientMsg, ServerMsg, read_frame, write_frame};
        use std::os::unix::net::UnixListener;

        const MIB: u64 = 1 << 20;
        let min_lease_cap = 6 * GIB + 512 * MIB;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-min-lease-shrink.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let spawner = MockSpawner::new();
        spawner
            .vram_cap_actual_override
            .lock()
            .unwrap()
            .insert(gpu_id(0), min_lease_cap);
        spawner.behaviors.lock().unwrap().insert(
            gpu_id(0),
            MockWorkerBehavior {
                hold_before_reply_ms: 250,
                ..MockWorkerBehavior::default()
            },
        );
        let (running_tx, running_rx) = mpsc::channel::<()>();
        let (shrunk_min_tx, shrunk_min_rx) = mpsc::channel::<ClientMsg>();
        let (below_floor_tx, below_floor_rx) = mpsc::channel::<()>();
        let (zero_cap_tx, zero_cap_rx) = mpsc::channel::<()>();
        let (zero_sent_tx, zero_sent_rx) = mpsc::channel::<()>();
        let (done_tx, done_rx) = mpsc::channel::<()>();

        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::Welcome {
                    protocol_version: 1,
                    server_version: "mock-arbiter/min-floor".into(),
                    heartbeat_interval_ms: 60_000,
                    vram_share_bytes: Some(24 * GIB),
                    gpus: vec![],
                },
            )
            .unwrap();
            let req = match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                ClientMsg::AcquireLease {
                    request_id,
                    min_vram_bytes,
                    ..
                } => {
                    assert_eq!(min_vram_bytes, min_lease_cap);
                    request_id
                }
                other => panic!("expected AcquireLease, got {other:?}"),
            };
            write_frame(
                &mut stream,
                &ServerMsg::Grant {
                    request_id: req,
                    lease_id: "lease-min".into(),
                    gpu_indices: vec![0],
                    vram_cap_bytes: 94 * GIB,
                    time_slice_ms: 15_000,
                },
            )
            .unwrap();

            running_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            // 1. Shrink right to the lease's requested minimum (`min_lease_cap = 6 GiB + 512 MiB`).
            write_frame(
                &mut stream,
                &ServerMsg::ShrinkVram {
                    lease_id: "lease-min".into(),
                    target_vram_cap_bytes: min_lease_cap,
                    deadline_ms: 2_000,
                    reason: "tight_fair_share".into(),
                    gpu_indices: vec![0],
                    gpu_uuids: vec![gpu_id(0).as_str().to_owned()],
                },
            )
            .unwrap();
            let msg = loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    other => break other,
                }
            };
            shrunk_min_tx.send(msg).unwrap();

            // 2. Further shrink below `LEAST_VRAM_BYTES` (256 MiB) while worker stays at its
            //    `min_lease_cap` floor: must not underflow, must push `SetVramCap(min_lease_cap)`
            //    back to restore the worker's cap, and must not emit a bogus VramShrunk.
            below_floor_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::ShrinkVram {
                    lease_id: "lease-min".into(),
                    target_vram_cap_bytes: 256 * MIB,
                    deadline_ms: 2_000,
                    reason: "below_worker_floor".into(),
                    gpu_indices: vec![0],
                    gpu_uuids: vec![gpu_id(0).as_str().to_owned()],
                },
            )
            .unwrap();

            // 3. Zero-cap ShrinkVram must be ignored completely (never clear software caps or
            //    emit `VramShrunk { vram_cap_bytes: 0 }`).
            zero_cap_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::ShrinkVram {
                    lease_id: "lease-min".into(),
                    target_vram_cap_bytes: 0,
                    deadline_ms: 2_000,
                    reason: "malformed_zero_cap".into(),
                    gpu_indices: vec![0],
                    gpu_uuids: vec![gpu_id(0).as_str().to_owned()],
                },
            )
            .unwrap();
            zero_sent_tx.send(()).unwrap();
            let _ = done_rx.recv_timeout(Duration::from_secs(5));
        });

        let sched = NodeScheduler::boot(
            vec![GpuDeviceInfo {
                gpu: gpu_id(0),
                ordinal: 0,
                total_vram_bytes: 96 * GIB,
            }],
            PairwiseTopology::SingleGpu,
            Arc::new(HostRamBudget::new(256 * GIB)),
            Arc::clone(&spawner) as Arc<dyn WorkerSpawner>,
        )
        .expect("boot 1-GPU scheduler");
        assert!(wait_until(Duration::from_secs(5), || {
            sched.gpu_occupancy().iter().filter(|o| !o.out_of_service).count() == 1
        }));
        let _arbiter = sched
            .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
            .expect("attach arbiter");

        let (r1_tx, r1_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(936),
                priority: Priority::Normal,
                model_key: "flux-40g".into(),
                allowed_widths: vec![1],
                per_rank_vram_bytes: 6 * GIB,
                concurrent_vram_bytes: 40 * GIB,
                per_rank_host_ram_bytes: 2 * GIB,
                yieldable: true,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: make_gang_payload("run-min-1", "flux-40g"),
                reply: r1_tx,
            },
        );
        assert!(wait_until(Duration::from_secs(5), || {
            !spawner.invokes_seen.lock().unwrap().is_empty()
        }));
        running_tx.send(()).unwrap();

        let shrunk = shrunk_min_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(
            shrunk,
            ClientMsg::VramShrunk {
                lease_id: "lease-min".into(),
                vram_cap_bytes: min_lease_cap,
                gpu_indices: vec![0],
                gpu_uuids: vec![gpu_id(0).as_str().to_owned()],
            }
        );
        let f1 = r1_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        assert_eq!(f1.outcome.as_ref().map(|o| o.terminal.as_str()), Some("succeeded"));
        assert_eq!(
            sched.active_external_lease().unwrap().vram_cap_for_gpu(0),
            min_lease_cap
        );

        // Follow-up job needing 6 GiB still fits cleanly under the shrunken `6 GiB + 512 MiB` lease.
        let (r2_tx, r2_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(937),
                priority: Priority::Normal,
                model_key: "flux-40g".into(),
                allowed_widths: vec![1],
                per_rank_vram_bytes: 6 * GIB,
                per_rank_host_ram_bytes: 2 * GIB,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: make_gang_payload("run-min-2", "flux-40g"),
                reply: r2_tx,
            },
        );
        let f2 = r2_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        assert_eq!(f2.outcome.as_ref().map(|o| o.terminal.as_str()), Some("succeeded"));

        // Second shrink below `LEAST_VRAM_BYTES` (256 MiB) where worker stays at `min_lease_cap`:
        // completes pending shrink tracker cleanly without underflow, pushes `SetVramCap(min_lease_cap)`
        // back to restore the worker from the rejected 256 MiB target, and preserves `min_lease_cap`.
        below_floor_tx.send(()).unwrap();
        assert!(
            wait_until(Duration::from_secs(5), || {
                let cmds: Vec<u64> = spawner
                    .vram_cap_cmds_seen
                    .lock()
                    .unwrap()
                    .iter()
                    .map(|(_, limit, _)| *limit)
                    .collect();
                cmds == vec![min_lease_cap, 256 * MIB, min_lease_cap]
                    && sched.pending_vram_shrink_count() == 0
            }),
            "rejected shrink must restore worker cap to old_cap via SetVramCap, got {:?}",
            *spawner.vram_cap_cmds_seen.lock().unwrap()
        );
        assert_eq!(
            sched.active_external_lease().unwrap().vram_cap_for_gpu(0),
            min_lease_cap
        );

        // Zero-cap ShrinkVram must be ignored without clearing worker caps or sending SetVramCap(0).
        zero_cap_tx.send(()).unwrap();
        zero_sent_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        std::thread::sleep(Duration::from_millis(80));
        sched.caught_up();
        assert_eq!(sched.pending_vram_shrink_count(), 0);
        assert_eq!(
            spawner
                .vram_cap_cmds_seen
                .lock()
                .unwrap()
                .iter()
                .map(|(_, limit, _)| *limit)
                .collect::<Vec<_>>(),
            vec![min_lease_cap, 256 * MIB, min_lease_cap],
            "zero-cap ShrinkVram must not emit SetVramCap(0)"
        );
        assert_eq!(
            sched.active_external_lease().unwrap().vram_cap_for_gpu(0),
            min_lease_cap
        );

        // Follow-up job must still observe the restored `min_lease_cap`, not the rejected 256 MiB.
        spawner.start_vram_limits_seen.lock().unwrap().clear();
        let (r3_tx, r3_rx) = mpsc::channel();
        let mut p3 = make_gang_payload("run-min-3", "flux-40g");
        p3.start_template.application = "flux_40g:after_rejected".into();
        sched.submit_job(
            JobSpec {
                id: JobId(938),
                priority: Priority::Normal,
                model_key: "flux-40g".into(),
                allowed_widths: vec![1],
                per_rank_vram_bytes: 6 * GIB,
                per_rank_host_ram_bytes: 2 * GIB,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: p3,
                reply: r3_tx,
            },
        );
        let f3 = r3_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        assert_eq!(f3.outcome.as_ref().map(|o| o.terminal.as_str()), Some("succeeded"));
        assert_eq!(
            spawner.start_vram_limits_seen.lock().unwrap().last().cloned(),
            Some((gpu_id(0), Some(min_lease_cap)))
        );

        done_tx.send(()).unwrap();
        sched.stop();
        srv.join().unwrap();
    }

    /// Standalone worker shrink protection must survive an idle permanent worker crashing and
    /// respawning on the same GPU — both when `uses_standalone_worker` is declared upfront and
    /// when a grant marks itself standalone dynamically via `mark_standalone_worker_active()`.
    #[cfg(unix)]
    #[test]
    fn standalone_worker_shrink_protection_survives_permanent_worker_exit() {
        use crate::arbiter_client::{ClientMsg, ServerMsg, read_frame, write_frame};
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-standalone-crash.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let spawner = MockSpawner::new();
        let (phase1_tx, phase1_rx) = mpsc::channel::<()>();
        let (phase1_done_tx, phase1_done_rx) = mpsc::channel::<()>();
        let (phase2_tx, phase2_rx) = mpsc::channel::<()>();
        let (phase2_done_tx, phase2_done_rx) = mpsc::channel::<()>();
        let (phase3_tx, phase3_rx) = mpsc::channel::<()>();
        let (phase3_done_tx, phase3_done_rx) = mpsc::channel::<()>();
        let (done_tx, done_rx) = mpsc::channel::<()>();

        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::Welcome {
                    protocol_version: 1,
                    server_version: "mock-arbiter/standalone-crash".into(),
                    heartbeat_interval_ms: 60_000,
                    vram_share_bytes: Some(24 * GIB),
                    gpus: vec![],
                },
            )
            .unwrap();
            let req = match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                ClientMsg::AcquireLease { request_id, .. } => request_id,
                other => panic!("expected AcquireLease, got {other:?}"),
            };
            write_frame(
                &mut stream,
                &ServerMsg::Grant {
                    request_id: req,
                    lease_id: "lease-standalone-crash".into(),
                    gpu_indices: vec![0, 1],
                    vram_cap_bytes: 94 * GIB,
                    time_slice_ms: 15_000,
                },
            )
            .unwrap();

            // Phase 1: upfront standalone worker on GPU 0 after permanent worker crashed & respawned.
            phase1_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::ShrinkVram {
                    lease_id: "lease-standalone-crash".into(),
                    target_vram_cap_bytes: 47 * GIB,
                    deadline_ms: 2_000,
                    reason: "after_perm_crash_upfront".into(),
                    gpu_indices: vec![0, 1],
                    gpu_uuids: vec![gpu_id(0).as_str().to_owned(), gpu_id(1).as_str().to_owned()],
                },
            )
            .unwrap();
            let m1 = loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    other => break other,
                }
            };
            assert_eq!(
                m1,
                ClientMsg::VramShrunk {
                    lease_id: "lease-standalone-crash".into(),
                    vram_cap_bytes: 47 * GIB,
                    gpu_indices: vec![1],
                    gpu_uuids: vec![gpu_id(1).as_str().to_owned()],
                }
            );
            phase1_done_tx.send(()).unwrap();

            // Phase 2: dynamic standalone worker on GPU 0 after another permanent worker crash.
            phase2_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::ShrinkVram {
                    lease_id: "lease-standalone-crash".into(),
                    target_vram_cap_bytes: 24 * GIB,
                    deadline_ms: 2_000,
                    reason: "after_perm_crash_dynamic".into(),
                    gpu_indices: vec![0, 1],
                    gpu_uuids: vec![gpu_id(0).as_str().to_owned(), gpu_id(1).as_str().to_owned()],
                },
            )
            .unwrap();
            let m2 = loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    other => break other,
                }
            };
            assert_eq!(
                m2,
                ClientMsg::VramShrunk {
                    lease_id: "lease-standalone-crash".into(),
                    vram_cap_bytes: 24 * GIB,
                    gpu_indices: vec![1],
                    gpu_uuids: vec![gpu_id(1).as_str().to_owned()],
                }
            );
            phase2_done_tx.send(()).unwrap();

            // Phase 3: after standalone grant drops/finishes, GPU 0 shrinks cleanly.
            phase3_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::ShrinkVram {
                    lease_id: "lease-standalone-crash".into(),
                    target_vram_cap_bytes: 47 * GIB,
                    deadline_ms: 2_000,
                    reason: "after_standalone_drop".into(),
                    gpu_indices: vec![0],
                    gpu_uuids: vec![gpu_id(0).as_str().to_owned()],
                },
            )
            .unwrap();
            let m3 = loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    other => break other,
                }
            };
            assert_eq!(
                m3,
                ClientMsg::VramShrunk {
                    lease_id: "lease-standalone-crash".into(),
                    vram_cap_bytes: 47 * GIB,
                    gpu_indices: vec![0],
                    gpu_uuids: vec![gpu_id(0).as_str().to_owned()],
                }
            );
            phase3_done_tx.send(()).unwrap();
            let _ = done_rx.recv_timeout(Duration::from_secs(5));
        });

        let sched = NodeScheduler::boot(
            vec![
                GpuDeviceInfo { gpu: gpu_id(0), ordinal: 0, total_vram_bytes: 96 * GIB },
                GpuDeviceInfo { gpu: gpu_id(1), ordinal: 1, total_vram_bytes: 96 * GIB },
            ],
            PairwiseTopology::NvSwitchFull,
            Arc::new(HostRamBudget::new(256 * GIB)),
            Arc::clone(&spawner) as Arc<dyn WorkerSpawner>,
        )
        .expect("boot 2-GPU scheduler");
        assert!(wait_until(Duration::from_secs(5), || {
            sched.gpu_occupancy().iter().filter(|o| !o.out_of_service).count() == 2
        }));
        let _arbiter = sched
            .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
            .expect("attach arbiter");

        // Phase 1: submit upfront standalone worker on GPU 0, crash GPU 0's idle permanent worker,
        // wait for incarnation 2 to respawn idle, and verify ShrinkVram STILL refuses GPU 0.
        let (g1_tx, g1_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(940),
                priority: Priority::Normal,
                model_key: "standalone-upfront".into(),
                allowed_widths: vec![1],
                preferred_gpus: vec![gpu_id(0)],
                per_rank_vram_bytes: 6 * GIB,
                per_rank_host_ram_bytes: 2 * GIB,
                ..JobSpec::default()
            },
            JobMeta {
                uses_standalone_worker: true,
                ..Default::default()
            },
            JobAction::OnDispatch(Box::new(move |r| {
                let _ = g1_tx.send(r);
            })),
        );
        let grant1 = g1_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        assert_eq!(grant1.gang_gpus, vec![gpu_id(0)]);

        spawner.drop_worker_stream(&gpu_id(0), 1);
        assert!(wait_until(Duration::from_secs(5), || {
            spawner
                .spawns
                .lock()
                .unwrap()
                .iter()
                .any(|s| s.gpu == gpu_id(0) && s.incarnation >= 2)
                && sched.gpu_occupancy().first().is_some_and(|o| !o.out_of_service && o.busy)
        }));

        phase1_tx.send(()).unwrap();
        phase1_done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(sched.active_external_lease().unwrap().vram_cap_for_gpu(0), 94 * GIB);
        assert_eq!(sched.active_external_lease().unwrap().vram_cap_for_gpu(1), 47 * GIB);
        assert!(
            !spawner
                .vram_cap_cmds_seen
                .lock()
                .unwrap()
                .iter()
                .any(|(g, _, _)| *g == gpu_id(0)),
            "GPU 0 must not receive SetVramCap after permanent worker crash while upfront standalone holds it"
        );
        grant1.finish(true, "");
        assert!(wait_until(Duration::from_secs(5), || {
            sched.gpu_occupancy().first().is_some_and(|o| !o.busy)
        }));

        // Phase 2: submit a grant that is NOT flagged standalone upfront, mark it standalone
        // dynamically via mark_standalone_worker_active(), then crash GPU 0's permanent worker
        // (incarnation 2 -> 3). Even though Core's isolate_gpu_fault marks the non-upfront job
        // failed and clears active_jobs, the RAII guard held by `grant2` MUST keep GPU 0 protected
        // against false VramShrunk confirmation until `grant2` actually finishes/drops!
        let (g2_tx, g2_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(941),
                priority: Priority::Normal,
                model_key: "standalone-dynamic".into(),
                allowed_widths: vec![1],
                preferred_gpus: vec![gpu_id(0)],
                per_rank_vram_bytes: 6 * GIB,
                per_rank_host_ram_bytes: 2 * GIB,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::OnDispatch(Box::new(move |r| {
                let _ = g2_tx.send(r);
            })),
        );
        let grant2 = g2_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        assert_eq!(grant2.gang_gpus, vec![gpu_id(0)]);
        grant2.mark_standalone_worker_active();
        sched.caught_up();

        spawner.drop_worker_stream(&gpu_id(0), 2);
        assert!(wait_until(Duration::from_secs(5), || {
            spawner
                .spawns
                .lock()
                .unwrap()
                .iter()
                .any(|s| s.gpu == gpu_id(0) && s.incarnation >= 3)
                && sched.gpu_occupancy().first().is_some_and(|o| !o.out_of_service)
        }));

        phase2_tx.send(()).unwrap();
        phase2_done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(sched.active_external_lease().unwrap().vram_cap_for_gpu(0), 94 * GIB);
        assert_eq!(sched.active_external_lease().unwrap().vram_cap_for_gpu(1), 24 * GIB);
        assert!(
            !spawner
                .vram_cap_cmds_seen
                .lock()
                .unwrap()
                .iter()
                .any(|(g, _, _)| *g == gpu_id(0)),
            "RAII standalone guard must still block ShrinkVram on GPU 0 after permanent worker crash"
        );

        // Phase 3: once grant2 drops (standalone OS process exits), GPU 0 shrinks cleanly.
        drop(grant2);
        sched.caught_up();
        phase3_tx.send(()).unwrap();
        phase3_done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(sched.active_external_lease().unwrap().vram_cap_for_gpu(0), 47 * GIB);

        done_tx.send(()).unwrap();
        sched.stop();
        srv.join().unwrap();
    }

    /// `#6522 x #6526` lease-scoped lazy workers + live VRAM shrink/expand:
    /// 1. `ShrinkVram([0, 1, 2], 47 GiB)` while GPU 0 is live, GPU 1 is still spawning, and GPU 2
    ///    is faulted (no worker): confirms `VramShrunk(47 GiB)` ONLY for `[0, 2]`, NEVER for
    ///    spawning GPU 1 (whose cap remains `94 GiB`).
    /// 2. `ExpandVram([1], 80 GiB)` while GPU 1 is still spawning -> once GPU 1 finishes spawning,
    ///    its first `Command::Start` receives `external_vram_cap_bytes == Some(80 GiB)`.
    /// 3. `GpuRecovered(2)` AFTER `ShrinkVram` committed `47 GiB` on GPU 2 -> lazy worker on GPU 2
    ///    receives `external_vram_cap_bytes == Some(47 GiB)` on its first `Command::Start`.
    /// 4. `ExpandAvailable([3], 52 GiB)` -> lazy worker on GPU 3 receives
    ///    `external_vram_cap_bytes == Some(52 GiB)` on its first `Command::Start`.
    #[cfg(unix)]
    #[test]
    fn arbiter_lease_scoped_lazy_worker_receives_updated_vram_cap_after_shrink_and_expand() {
        use crate::arbiter_client::{ClientMsg, ServerMsg, read_frame, write_frame};
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-lazy-cap-sync.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let spawner = MockSpawner::new();
        let ((spawn1_started_tx, spawn1_started_rx), (release_spawn1_tx, release_spawn1_rx)) =
            (mpsc::channel(), mpsc::channel());
        spawner.spawn_hooks.lock().unwrap().insert(
            (gpu_id(1), 1),
            Box::new(move || {
                let _ = spawn1_started_tx.send(());
                let _ = release_spawn1_rx.recv_timeout(Duration::from_secs(5));
            }),
        );

        let (ready_for_shrink_tx, ready_for_shrink_rx) = mpsc::channel::<()>();
        let (shrunk_02_tx, shrunk_02_rx) = mpsc::channel::<()>();
        let (expand_vram_1_tx, expand_vram_1_rx) = mpsc::channel::<()>();
        let (expand_avail_3_tx, expand_avail_3_rx) = mpsc::channel::<()>();
        let (done_tx, done_rx) = mpsc::channel::<()>();

        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let hello: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            assert!(matches!(
                hello,
                ClientMsg::Hello {
                    protocol_version: 1,
                    lease_scoped_workers: true,
                    supports_expand: true,
                    supports_partial_yield: true,
                    supports_vram_shrink: true,
                    ..
                }
            ));
            write_frame(
                &mut stream,
                &ServerMsg::Welcome {
                    protocol_version: 1,
                    server_version: "mock-arbiter/lazy-cap".into(),
                    heartbeat_interval_ms: 60_000,
                    vram_share_bytes: None,
                    gpus: vec![],
                },
            )
            .unwrap();
            let req_id = match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                ClientMsg::AcquireLease { request_id, .. } => request_id,
                other => panic!("expected AcquireLease, got {other:?}"),
            };
            write_frame(
                &mut stream,
                &ServerMsg::Grant {
                    request_id: req_id,
                    lease_id: "lease-lazy-cap".into(),
                    gpu_indices: vec![0, 1, 2],
                    vram_cap_bytes: 94 * GIB,
                    time_slice_ms: 15_000,
                },
            )
            .unwrap();

            ready_for_shrink_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::ShrinkVram {
                    lease_id: "lease-lazy-cap".into(),
                    target_vram_cap_bytes: 47 * GIB,
                    deadline_ms: 2_000,
                    reason: "lazy_shrink_test".into(),
                    gpu_indices: vec![0, 1, 2],
                    gpu_uuids: vec![
                        gpu_id(0).as_str().to_owned(),
                        gpu_id(1).as_str().to_owned(),
                        gpu_id(2).as_str().to_owned(),
                    ],
                },
            )
            .unwrap();

            // Must confirm ONLY [0, 2] — NEVER spawning GPU 1!
            let shrunk = loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    other => break other,
                }
            };
            assert_eq!(
                shrunk,
                ClientMsg::VramShrunk {
                    lease_id: "lease-lazy-cap".into(),
                    vram_cap_bytes: 47 * GIB,
                    gpu_indices: vec![0, 2],
                    gpu_uuids: vec![
                        gpu_id(0).as_str().to_owned(),
                        gpu_id(2).as_str().to_owned(),
                    ],
                }
            );
            shrunk_02_tx.send(()).unwrap();

            // ExpandVram on GPU 1 while GPU 1 is STILL spawning.
            expand_vram_1_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::ExpandVram {
                    lease_id: "lease-lazy-cap".into(),
                    new_vram_cap_bytes: 80 * GIB,
                    gpu_indices: vec![1],
                    gpu_uuids: vec![gpu_id(1).as_str().to_owned()],
                },
            )
            .unwrap();

            // Later ExpandAvailable([3], 52 GiB).
            expand_avail_3_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::ExpandAvailable {
                    lease_id: "lease-lazy-cap".into(),
                    gpu_indices: vec![3],
                    gpu_uuids: vec![gpu_id(3).as_str().to_owned()],
                    vram_cap_bytes: 52 * GIB,
                },
            )
            .unwrap();

            let _ = done_rx.recv_timeout(Duration::from_secs(5));
        });

        let gpus = (0..4u32)
            .map(|i| GpuDeviceInfo {
                gpu: gpu_id(i),
                ordinal: i,
                total_vram_bytes: 96 * GIB,
            })
            .collect();
        let sched = NodeScheduler::boot_arbiter_managed(
            gpus,
            PairwiseTopology::NvSwitchFull,
            Arc::new(HostRamBudget::new(256 * GIB)),
            Arc::clone(&spawner) as Arc<dyn WorkerSpawner>,
        )
        .expect("boot 4-GPU arbiter-managed scheduler");
        assert!(all_unleased(&sched));
        // Fault GPU 2 before Grant so GPU 2 has no worker and is not spawning.
        sched.gpu_fault(gpu_id(2), "pre_grant_fault");
        sched.caught_up();

        let _arbiter = sched
            .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
            .expect("attach arbiter");

        // Trigger AcquireLease with a 1-GPU job pinned to GPU 0 so Grant([0, 1, 2]) spawns [0, 1].
        let (j0_tx, j0_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(950),
                priority: Priority::Normal,
                model_key: "m-gpu0".into(),
                allowed_widths: vec![1],
                preferred_gpus: vec![gpu_id(0)],
                per_rank_vram_bytes: 4 * GIB,
                per_rank_host_ram_bytes: GIB,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: make_gang_payload("run-lazy-0", "m-gpu0"),
                reply: j0_tx,
            },
        );
        spawn1_started_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("GPU 1 inc=1 spawn must be in flight");
        let f0 = j0_rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        assert_eq!(f0.outcome.as_ref().map(|o| o.terminal.as_str()), Some("succeeded"));

        // Send ShrinkVram([0, 1, 2], 47 GiB) while GPU 1 is still spawning.
        ready_for_shrink_tx.send(()).unwrap();
        shrunk_02_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(wait_until(Duration::from_secs(5), || {
            sched.active_external_lease().is_some_and(|l| {
                l.vram_cap_for_gpu(0) == 47 * GIB
                    && l.vram_cap_for_gpu(1) == 94 * GIB
                    && l.vram_cap_for_gpu(2) == 47 * GIB
            })
        }));

        // ExpandVram([1], 80 GiB) while GPU 1 is STILL spawning, then unblock GPU 1's spawn.
        expand_vram_1_tx.send(()).unwrap();
        assert!(wait_until(Duration::from_secs(5), || {
            sched
                .active_external_lease()
                .is_some_and(|l| l.vram_cap_for_gpu(1) == 80 * GIB)
        }));
        release_spawn1_tx.send(()).unwrap();

        // Recover GPU 2 AFTER ShrinkVram committed 47 GiB -> GPU 2 spawns lazily with 47 GiB.
        sched.gpu_recovered(gpu_id(2));
        assert!(wait_until(Duration::from_secs(5), || {
            let occ = sched.gpu_occupancy();
            !occ[1].out_of_service
                && occ[1].worker_incarnation == 1
                && !occ[2].out_of_service
                && occ[2].worker_incarnation == 1
        }));

        // ExpandAvailable([3], 52 GiB) -> GPU 3 spawns lazily with 52 GiB.
        expand_avail_3_tx.send(()).unwrap();
        assert!(wait_until(Duration::from_secs(5), || {
            let occ = sched.gpu_occupancy();
            !occ[3].out_of_service && occ[3].worker_incarnation == 1
        }));

        // Dispatch one job onto each lazily spawned GPU [1, 2, 3] and verify Start caps.
        for (idx, (ord, expected_cap)) in [(1u32, 80 * GIB), (2u32, 47 * GIB), (3u32, 52 * GIB)]
            .into_iter()
            .enumerate()
        {
            let (tx, rx) = mpsc::channel();
            sched.submit_job(
                JobSpec {
                    id: JobId(951 + idx as u64),
                    priority: Priority::Normal,
                    model_key: format!("m-gpu{ord}"),
                    allowed_widths: vec![1],
                    preferred_gpus: vec![gpu_id(ord)],
                    per_rank_vram_bytes: 4 * GIB,
                    per_rank_host_ram_bytes: GIB,
                    ..JobSpec::default()
                },
                JobMeta::default(),
                JobAction::GangInvoke {
                    payload: make_gang_payload(&format!("run-lazy-{ord}"), &format!("m-gpu{ord}")),
                    reply: tx,
                },
            );
            let f = rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
            assert_eq!(f.outcome.as_ref().map(|o| o.terminal.as_str()), Some("succeeded"));

            let ext_caps = spawner.start_external_vram_caps_seen.lock().unwrap();
            assert!(
                ext_caps.contains(&(gpu_id(ord), 1, Some(expected_cap))),
                "GPU {ord} lazy worker must receive Start.external_vram_cap_bytes == Some({expected_cap}), seen={ext_caps:?}"
            );
        }

        done_tx.send(()).unwrap();
        sched.stop();
        srv.join().unwrap();
    }

    /// `#6522 x #6526 x #6521`: retiring workers via partial or full external lease release
    /// mid-shrink cleanly fails/aborts the pending shrink without hanging, never confirms
    /// `VramShrunk` for yielding/retired GPUs, and still confirms surviving GPUs honestly.
    #[cfg(unix)]
    #[test]
    fn arbiter_lease_scoped_external_release_mid_shrink_aborts_pending_shrink_without_hanging() {
        use crate::arbiter_client::{ClientMsg, ServerMsg, read_frame, write_frame};
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-release-mid-shrink.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let spawner = MockSpawner::new();
        // Hold GPU 1's VramCapApplied reply during Part A so GPU 1 is awaiting when partial Yield arrives.
        spawner.defer_vram_cap_reply.lock().unwrap().insert(gpu_id(1));

        let (both_live_tx, both_live_rx) = mpsc::channel::<()>();
        let (shrink1_pending_tx, shrink1_pending_rx) = mpsc::channel::<()>();
        let (part_a_done_tx, part_a_done_rx) = mpsc::channel::<()>();
        let (part_b_armed_tx, part_b_armed_rx) = mpsc::channel::<()>();
        let (shrink2_pending_tx, shrink2_pending_rx) = mpsc::channel::<()>();
        let (part_b_done_tx, part_b_done_rx) = mpsc::channel::<()>();
        let (done_tx, done_rx) = mpsc::channel::<()>();

        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::Welcome {
                    protocol_version: 1,
                    server_version: "mock-arbiter/rel-shrink".into(),
                    heartbeat_interval_ms: 60_000,
                    vram_share_bytes: None,
                    gpus: vec![],
                },
            )
            .unwrap();
            let req_id = match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                ClientMsg::AcquireLease { request_id, .. } => request_id,
                other => panic!("expected AcquireLease, got {other:?}"),
            };
            write_frame(
                &mut stream,
                &ServerMsg::Grant {
                    request_id: req_id,
                    lease_id: "lease-rel-shrink".into(),
                    gpu_indices: vec![0, 1],
                    vram_cap_bytes: 94 * GIB,
                    time_slice_ms: 15_000,
                },
            )
            .unwrap();

            both_live_rx.recv_timeout(Duration::from_secs(5)).unwrap();

            // Part A: ShrinkVram([0, 1], 47 GiB) -> GPU 0 replies immediately, GPU 1 defers.
            write_frame(
                &mut stream,
                &ServerMsg::ShrinkVram {
                    lease_id: "lease-rel-shrink".into(),
                    target_vram_cap_bytes: 47 * GIB,
                    deadline_ms: 5_000,
                    reason: "shrink_before_partial_yield".into(),
                    gpu_indices: vec![0, 1],
                    gpu_uuids: vec![
                        gpu_id(0).as_str().to_owned(),
                        gpu_id(1).as_str().to_owned(),
                    ],
                },
            )
            .unwrap();
            shrink1_pending_rx.recv_timeout(Duration::from_secs(5)).unwrap();

            // Partial Yield([1]) mid-shrink: GPU 1 is retired & reaped; surviving GPU 0 confirms
            // VramShrunk([0], 47 GiB) and GPU 1 emits PartialReleased([1]).
            write_frame(
                &mut stream,
                &ServerMsg::Yield {
                    lease_id: "lease-rel-shrink".into(),
                    deadline_ms: 5_000,
                    reason: "partial_yield_mid_shrink".into(),
                    gpu_indices: vec![1],
                    gpu_uuids: vec![gpu_id(1).as_str().to_owned()],
                },
            )
            .unwrap();

            let mut saw_shrunk_0 = false;
            let mut saw_partial_rel_1 = false;
            while !(saw_shrunk_0 && saw_partial_rel_1) {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    ClientMsg::VramShrunk {
                        lease_id,
                        vram_cap_bytes,
                        gpu_indices,
                        ..
                    } => {
                        assert_eq!(lease_id, "lease-rel-shrink");
                        assert_eq!(vram_cap_bytes, 47 * GIB);
                        assert_eq!(
                            gpu_indices,
                            vec![0],
                            "must confirm VramShrunk ONLY for surviving GPU 0, NEVER yielding GPU 1"
                        );
                        saw_shrunk_0 = true;
                    }
                    ClientMsg::PartialReleased {
                        lease_id,
                        released_gpu_indices,
                        ..
                    } => {
                        assert_eq!(lease_id, "lease-rel-shrink");
                        assert_eq!(released_gpu_indices, vec![1]);
                        saw_partial_rel_1 = true;
                    }
                    other => panic!("unexpected msg in Part A: {other:?}"),
                }
            }
            part_a_done_tx.send(()).unwrap();

            // Part B: defer GPU 0 reply too, send ShrinkVram([0], 24 GiB), then full Yield.
            part_b_armed_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::ShrinkVram {
                    lease_id: "lease-rel-shrink".into(),
                    target_vram_cap_bytes: 24 * GIB,
                    deadline_ms: 5_000,
                    reason: "shrink_before_full_yield".into(),
                    gpu_indices: vec![0],
                    gpu_uuids: vec![gpu_id(0).as_str().to_owned()],
                },
            )
            .unwrap();
            shrink2_pending_rx.recv_timeout(Duration::from_secs(5)).unwrap();

            write_frame(
                &mut stream,
                &ServerMsg::Yield {
                    lease_id: "lease-rel-shrink".into(),
                    deadline_ms: 5_000,
                    reason: "full_yield_mid_shrink".into(),
                    gpu_indices: vec![],
                    gpu_uuids: vec![],
                },
            )
            .unwrap();
            loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    ClientMsg::Released { lease_id, .. } => {
                        assert_eq!(lease_id, "lease-rel-shrink");
                        break;
                    }
                    ClientMsg::VramShrunk { .. } => {
                        panic!("must NEVER confirm VramShrunk(24 GiB) during full Yield");
                    }
                    other => panic!("unexpected msg in Part B: {other:?}"),
                }
            }
            part_b_done_tx.send(()).unwrap();
            let _ = done_rx.recv_timeout(Duration::from_secs(5));
        });

        let gpus = (0..2u32)
            .map(|i| GpuDeviceInfo {
                gpu: gpu_id(i),
                ordinal: i,
                total_vram_bytes: 96 * GIB,
            })
            .collect();
        let sched = NodeScheduler::boot_arbiter_managed(
            gpus,
            PairwiseTopology::NvSwitchFull,
            Arc::new(HostRamBudget::new(256 * GIB)),
            Arc::clone(&spawner) as Arc<dyn WorkerSpawner>,
        )
        .expect("boot 2-GPU arbiter-managed scheduler");
        let _arbiter = sched
            .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
            .expect("attach arbiter");

        let f_init = submit_arbiter_gang(&sched, 960, 2, "run-rel-shrink-init", "m2", false)
            .recv_timeout(Duration::from_secs(5))
            .unwrap()
            .unwrap();
        assert_eq!(f_init.outcome.as_ref().map(|o| o.terminal.as_str()), Some("succeeded"));
        both_live_tx.send(()).unwrap();

        assert!(wait_until(Duration::from_secs(5), || {
            sched.pending_vram_shrink_count() == 1
                && spawner.vram_cap_cmds_seen.lock().unwrap().len() >= 2
        }));
        shrink1_pending_tx.send(()).unwrap();

        part_a_done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(sched.pending_vram_shrink_count(), 0);
        assert!(wait_until(Duration::from_secs(5), || {
            sched
                .active_external_lease()
                .is_some_and(|l| l.gpu_indices == vec![0] && l.vram_cap_for_gpu(0) == 47 * GIB)
        }));
        let occ_a = sched.gpu_occupancy();
        assert!(!occ_a[0].out_of_service && occ_a[0].worker_incarnation == 1);
        assert!(occ_a[1].worker_pid.is_none() && occ_a[1].worker_incarnation == 0);

        // Part B: defer GPU 0 reply and full-yield mid-shrink.
        spawner.defer_vram_cap_reply.lock().unwrap().insert(gpu_id(0));
        part_b_armed_tx.send(()).unwrap();
        assert!(wait_until(Duration::from_secs(5), || {
            sched.pending_vram_shrink_count() == 1
        }));
        shrink2_pending_tx.send(()).unwrap();

        part_b_done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(sched.pending_vram_shrink_count(), 0);
        assert!(wait_until(Duration::from_secs(5), || {
            sched.active_external_lease().is_none() && all_unleased(&sched)
        }));

        done_tx.send(()).unwrap();
        sched.stop();
        srv.join().unwrap();
    }

    /// Regression: if GPU 1 was faulted/absent when `ShrinkVram([0, 1], 47 GiB)` arrived (so GPU 1
    /// started with `awaiting = false, actual = 0`) and GPU 1 recovers and starts spawning BEFORE
    /// sibling GPU 0 finishes replying `VramCapApplied`, GPU 1 MUST be marked failed in the open
    /// pending shrink so `VramShrunk` is emitted ONLY for `[0]` and NEVER confirms `47 GiB` for a
    /// freshly spawned GPU 1 that booted under the old `94 GiB` cap.
    #[cfg(unix)]
    #[test]
    fn arbiter_lease_scoped_gpu_recovering_mid_pending_shrink_never_confirms_stale_cap() {
        use crate::arbiter_client::{ClientMsg, ServerMsg, read_frame, write_frame};
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-rec-mid-shrink.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let spawner = MockSpawner::new();
        spawner.defer_vram_cap_reply.lock().unwrap().insert(gpu_id(0));
        spawner.behaviors.lock().unwrap().insert(
            gpu_id(0),
            MockWorkerBehavior {
                hold_before_reply_ms: 5_000,
                ..MockWorkerBehavior::default()
            },
        );

        let (running_tx, running_rx) = mpsc::channel::<()>();
        let (shrunk_only0_tx, shrunk_only0_rx) = mpsc::channel::<()>();
        let (done_tx, done_rx) = mpsc::channel::<()>();

        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::Welcome {
                    protocol_version: 1,
                    server_version: "mock-arbiter/rec-mid-shrink".into(),
                    heartbeat_interval_ms: 60_000,
                    vram_share_bytes: None,
                    gpus: vec![],
                },
            )
            .unwrap();
            let req_id = match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                ClientMsg::AcquireLease { request_id, .. } => request_id,
                other => panic!("expected AcquireLease, got {other:?}"),
            };
            write_frame(
                &mut stream,
                &ServerMsg::Grant {
                    request_id: req_id,
                    lease_id: "lease-rec-mid".into(),
                    gpu_indices: vec![0, 1],
                    vram_cap_bytes: 94 * GIB,
                    time_slice_ms: 15_000,
                },
            )
            .unwrap();

            running_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::ShrinkVram {
                    lease_id: "lease-rec-mid".into(),
                    target_vram_cap_bytes: 47 * GIB,
                    deadline_ms: 5_000,
                    reason: "rec_mid_shrink".into(),
                    gpu_indices: vec![0, 1],
                    gpu_uuids: vec![
                        gpu_id(0).as_str().to_owned(),
                        gpu_id(1).as_str().to_owned(),
                    ],
                },
            )
            .unwrap();

            let shrunk = loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    other => break other,
                }
            };
            assert_eq!(
                shrunk,
                ClientMsg::VramShrunk {
                    lease_id: "lease-rec-mid".into(),
                    vram_cap_bytes: 47 * GIB,
                    gpu_indices: vec![0],
                    gpu_uuids: vec![gpu_id(0).as_str().to_owned()],
                }
            );
            shrunk_only0_tx.send(()).unwrap();
            let _ = done_rx.recv_timeout(Duration::from_secs(5));
        });

        let gpus = (0..2u32)
            .map(|i| GpuDeviceInfo {
                gpu: gpu_id(i),
                ordinal: i,
                total_vram_bytes: 96 * GIB,
            })
            .collect();
        let sched = NodeScheduler::boot_arbiter_managed(
            gpus,
            PairwiseTopology::NvSwitchFull,
            Arc::new(HostRamBudget::new(256 * GIB)),
            Arc::clone(&spawner) as Arc<dyn WorkerSpawner>,
        )
        .expect("boot 2-GPU arbiter-managed scheduler");
        sched.gpu_fault(gpu_id(1), "pre_grant_fault");
        sched.caught_up();
        let _arbiter = sched
            .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
            .expect("attach arbiter");

        let (j0_tx, j0_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(970),
                priority: Priority::Normal,
                model_key: "m-hold".into(),
                allowed_widths: vec![1],
                preferred_gpus: vec![gpu_id(0)],
                per_rank_vram_bytes: 4 * GIB,
                per_rank_host_ram_bytes: GIB,
                ..JobSpec::default()
            },
            JobMeta::default(),
            JobAction::GangInvoke {
                payload: make_gang_payload("run-rec-mid", "m-hold"),
                reply: j0_tx,
            },
        );
        assert!(wait_until(Duration::from_secs(5), || {
            !spawner.invokes_seen.lock().unwrap().is_empty()
        }));
        running_tx.send(()).unwrap();

        assert!(wait_until(Duration::from_secs(5), || {
            sched.pending_vram_shrink_count() == 1
                && spawner.vram_cap_cmds_seen.lock().unwrap().len() == 1
        }));

        // Recover GPU 1 while GPU 0 is STILL awaiting VramCapApplied -> GPU 1 spawns lazily
        // with the old 94 GiB cap and MUST be marked failed in the in-flight shrink.
        sched.gpu_recovered(gpu_id(1));
        assert!(wait_until(Duration::from_secs(5), || {
            let occ = sched.gpu_occupancy();
            !occ[1].out_of_service && occ[1].worker_incarnation == 1
        }));

        // Cancel GPU 0's job so GPU 0 flushes its deferred VramCapApplied(47 GiB).
        sched.cancel_job(JobId(970), "flush_deferred_vram_cap");
        let _ = j0_rx.recv_timeout(Duration::from_secs(5));

        shrunk_only0_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(sched.pending_vram_shrink_count(), 0);
        let lease = sched.active_external_lease().unwrap();
        assert_eq!(lease.vram_cap_for_gpu(0), 47 * GIB);
        assert_eq!(
            lease.vram_cap_for_gpu(1),
            94 * GIB,
            "GPU 1 spawned mid-shrink must stay at 94 GiB and never be falsely shrunk to 47 GiB"
        );

        done_tx.send(()).unwrap();
        sched.stop();
        srv.join().unwrap();
    }

    /// Regression for MUST-FIX #2: when a live `ShrinkVram(24 GiB)` sent `SetVramCap(24 GiB)` to
    /// GPU 0's permanent worker and a standalone worker then starts on GPU 0 mid-shrink (marking
    /// `st.failed = true`), `check_pending_vram_shrinks()` MUST push rollback `SetVramCap(94 GiB)`
    /// back to GPU 0's still-live permanent worker so it is never left clamped at `24 GiB`.
    #[cfg(unix)]
    #[test]
    fn mid_shrink_standalone_takeover_rolls_back_set_vram_cap_to_old_cap_on_live_permanent_worker() {
        use crate::arbiter_client::{ClientMsg, ServerMsg, read_frame, write_frame};
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-mid-shrink-standalone-rollback.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let spawner = MockSpawner::new();
        spawner.defer_vram_cap_reply.lock().unwrap().insert(gpu_id(0));

        let (live_tx, live_rx) = mpsc::channel::<()>();
        let (done_tx, done_rx) = mpsc::channel::<()>();
        let saw_vram_shrunk = Arc::new(AtomicBool::new(false));
        let saw_vram_shrunk_srv = Arc::clone(&saw_vram_shrunk);

        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::Welcome {
                    protocol_version: 1,
                    server_version: "mock-arbiter/rollback".into(),
                    heartbeat_interval_ms: 60_000,
                    vram_share_bytes: None,
                    gpus: vec![],
                },
            )
            .unwrap();
            let req_id = match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                ClientMsg::AcquireLease { request_id, .. } => request_id,
                other => panic!("expected AcquireLease, got {other:?}"),
            };
            write_frame(
                &mut stream,
                &ServerMsg::Grant {
                    request_id: req_id,
                    lease_id: "lease-rollback".into(),
                    gpu_indices: vec![0],
                    vram_cap_bytes: 94 * GIB,
                    time_slice_ms: 15_000,
                },
            )
            .unwrap();

            live_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::ShrinkVram {
                    lease_id: "lease-rollback".into(),
                    target_vram_cap_bytes: 24 * GIB,
                    deadline_ms: 5_000,
                    reason: "rollback_test".into(),
                    gpu_indices: vec![0],
                    gpu_uuids: vec![gpu_id(0).as_str().to_owned()],
                },
            )
            .unwrap();

            stream
                .set_read_timeout(Some(Duration::from_millis(50)))
                .unwrap();
            while done_rx.try_recv().is_err() {
                match read_frame::<_, ClientMsg>(&mut stream) {
                    Ok(Some(ClientMsg::VramShrunk { .. })) => {
                        saw_vram_shrunk_srv.store(true, Ordering::Release);
                    }
                    Ok(Some(_)) => {}
                    Ok(None) => break,
                    Err(e)
                        if matches!(
                            e.kind(),
                            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                        ) => {}
                    Err(_) => break,
                }
            }
        });

        let sched = NodeScheduler::boot_arbiter_managed(
            vec![GpuDeviceInfo {
                gpu: gpu_id(0),
                ordinal: 0,
                total_vram_bytes: 96 * GIB,
            }],
            PairwiseTopology::SingleGpu,
            Arc::new(HostRamBudget::new(256 * GIB)),
            Arc::clone(&spawner) as Arc<dyn WorkerSpawner>,
        )
        .expect("boot 1-GPU arbiter-managed scheduler");
        let _arbiter = sched
            .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
            .expect("attach arbiter");

        let f0 = submit_arbiter_gang(&sched, 975, 1, "run-rollback-init", "m0", false)
            .recv_timeout(Duration::from_secs(5))
            .unwrap()
            .unwrap();
        assert_eq!(f0.outcome.as_ref().map(|o| o.terminal.as_str()), Some("succeeded"));
        live_tx.send(()).unwrap();

        // Wait until ShrinkVram(24 GiB) sent SetVramCap(24 GiB) to GPU 0 and is awaiting reply.
        assert!(wait_until(Duration::from_secs(5), || {
            sched.pending_vram_shrink_count() == 1
                && spawner
                    .vram_cap_cmds_seen
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|(g, lim, _)| *g == gpu_id(0) && *lim == 24 * GIB)
        }));

        // Start a standalone worker (`ExclusiveLease`) on GPU 0 while shrink is awaiting reply:
        // must fail the shrink AND push rollback `SetVramCap(94 GiB)` back to GPU 0's live worker!
        let (lease_tx, lease_rx) = mpsc::channel();
        sched.submit_job(
            JobSpec {
                id: JobId(976),
                priority: Priority::Normal,
                model_key: "standalone-mid-shrink".into(),
                allowed_widths: vec![1],
                preferred_gpus: vec![gpu_id(0)],
                per_rank_vram_bytes: 6 * GIB,
                per_rank_host_ram_bytes: 2 * GIB,
                uses_standalone_worker: true,
                ..JobSpec::default()
            },
            JobMeta {
                uses_standalone_worker: true,
                ..JobMeta::default()
            },
            JobAction::ExclusiveLease { reply: lease_tx },
        );
        let standalone_lease = lease_rx
            .recv_timeout(Duration::from_secs(5))
            .unwrap()
            .unwrap();
        sched.caught_up();

        assert!(
            wait_until(Duration::from_secs(5), || {
                let caps: Vec<u64> = spawner
                    .vram_cap_cmds_seen
                    .lock()
                    .unwrap()
                    .iter()
                    .filter(|(g, _, _)| *g == gpu_id(0))
                    .map(|(_, lim, _)| *lim)
                    .collect();
                sched.pending_vram_shrink_count() == 0 && caps == vec![24 * GIB, 94 * GIB]
            }),
            "expected rollback SetVramCap(94 GiB) on GPU 0, seen={:?}",
            *spawner.vram_cap_cmds_seen.lock().unwrap()
        );
        assert_eq!(
            sched.active_external_lease().unwrap().vram_cap_for_gpu(0),
            94 * GIB
        );
        assert!(
            !saw_vram_shrunk.load(Ordering::Acquire),
            "must never confirm VramShrunk when standalone worker starts mid-shrink"
        );

        drop(standalone_lease);
        done_tx.send(()).unwrap();
        sched.stop();
        srv.join().unwrap();
    }

    /// Regression for MUST-FIX #4: `ShrinkVram` MUST fail closed (NOT confirm `VramShrunk` with
    /// `actual = 0`) while a faulted/exited GPU's previous worker process is still being reaped in
    /// `reap_threads` OR still tracked in `unproven_worker_births` (`State::Alive`).
    #[cfg(unix)]
    #[test]
    fn shrink_vram_fails_closed_while_reap_thread_or_unproven_worker_birth_is_active() {
        use crate::arbiter_client::{ClientMsg, ServerMsg, read_frame, write_frame};
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-reap-unproven-shrink.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let spawner = MockSpawner::new();
        let ((reap_started_tx, reap_started_rx), (unblock_reap_tx, unblock_reap_rx)) =
            (mpsc::channel(), mpsc::channel());
        spawner.reap_hooks.lock().unwrap().insert(
            (gpu_id(1), 1),
            Box::new(move || {
                let _ = reap_started_tx.send(());
                let _ = unblock_reap_rx.recv_timeout(Duration::from_secs(5));
                true
            }),
        );

        let (phase1_tx, phase1_rx) = mpsc::channel::<()>();
        let (phase1_done_tx, phase1_done_rx) = mpsc::channel::<()>();
        let (phase2_tx, phase2_rx) = mpsc::channel::<()>();
        let (phase2_done_tx, phase2_done_rx) = mpsc::channel::<()>();
        let (phase3_tx, phase3_rx) = mpsc::channel::<()>();
        let (phase3_done_tx, phase3_done_rx) = mpsc::channel::<()>();
        let (done_tx, done_rx) = mpsc::channel::<()>();

        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::Welcome {
                    protocol_version: 1,
                    server_version: "mock-arbiter/reap-fail-closed".into(),
                    heartbeat_interval_ms: 60_000,
                    vram_share_bytes: None,
                    gpus: vec![],
                },
            )
            .unwrap();
            let req_id = match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                ClientMsg::AcquireLease { request_id, .. } => request_id,
                other => panic!("expected AcquireLease, got {other:?}"),
            };
            write_frame(
                &mut stream,
                &ServerMsg::Grant {
                    request_id: req_id,
                    lease_id: "lease-reap-fc".into(),
                    gpu_indices: vec![0, 1],
                    vram_cap_bytes: 94 * GIB,
                    time_slice_ms: 15_000,
                },
            )
            .unwrap();

            // Phase 1: GPU 1 worker is blocked inside `reap_threads` -> ShrinkVram([0, 1], 47 GiB)
            // must confirm ONLY [0], NEVER GPU 1!
            phase1_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::ShrinkVram {
                    lease_id: "lease-reap-fc".into(),
                    target_vram_cap_bytes: 47 * GIB,
                    deadline_ms: 5_000,
                    reason: "reap_in_flight".into(),
                    gpu_indices: vec![0, 1],
                    gpu_uuids: vec![
                        gpu_id(0).as_str().to_owned(),
                        gpu_id(1).as_str().to_owned(),
                    ],
                },
            )
            .unwrap();
            let shrunk1 = loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    other => break other,
                }
            };
            assert_eq!(
                shrunk1,
                ClientMsg::VramShrunk {
                    lease_id: "lease-reap-fc".into(),
                    vram_cap_bytes: 47 * GIB,
                    gpu_indices: vec![0],
                    gpu_uuids: vec![gpu_id(0).as_str().to_owned()],
                }
            );
            phase1_done_tx.send(()).unwrap();

            // Phase 2: reap finished, but an unproven worker birth is still alive -> ShrinkVram([0, 1], 36 GiB)
            // must confirm ONLY [0], NEVER GPU 1!
            phase2_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::ShrinkVram {
                    lease_id: "lease-reap-fc".into(),
                    target_vram_cap_bytes: 36 * GIB,
                    deadline_ms: 5_000,
                    reason: "unproven_birth_alive".into(),
                    gpu_indices: vec![0, 1],
                    gpu_uuids: vec![
                        gpu_id(0).as_str().to_owned(),
                        gpu_id(1).as_str().to_owned(),
                    ],
                },
            )
            .unwrap();
            let shrunk2 = loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    other => break other,
                }
            };
            assert_eq!(
                shrunk2,
                ClientMsg::VramShrunk {
                    lease_id: "lease-reap-fc".into(),
                    vram_cap_bytes: 36 * GIB,
                    gpu_indices: vec![0],
                    gpu_uuids: vec![gpu_id(0).as_str().to_owned()],
                }
            );
            phase2_done_tx.send(()).unwrap();

            // Phase 3: unproven birth confirmed Gone -> ShrinkVram([1], 36 GiB) now confirms [1]!
            phase3_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::ShrinkVram {
                    lease_id: "lease-reap-fc".into(),
                    target_vram_cap_bytes: 36 * GIB,
                    deadline_ms: 5_000,
                    reason: "unproven_birth_gone".into(),
                    gpu_indices: vec![1],
                    gpu_uuids: vec![gpu_id(1).as_str().to_owned()],
                },
            )
            .unwrap();
            let shrunk3 = loop {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    other => break other,
                }
            };
            assert_eq!(
                shrunk3,
                ClientMsg::VramShrunk {
                    lease_id: "lease-reap-fc".into(),
                    vram_cap_bytes: 36 * GIB,
                    gpu_indices: vec![1],
                    gpu_uuids: vec![gpu_id(1).as_str().to_owned()],
                }
            );
            phase3_done_tx.send(()).unwrap();

            let _ = done_rx.recv_timeout(Duration::from_secs(5));
        });

        let gpus = (0..2u32)
            .map(|i| GpuDeviceInfo {
                gpu: gpu_id(i),
                ordinal: i,
                total_vram_bytes: 96 * GIB,
            })
            .collect();
        let sched = NodeScheduler::boot_arbiter_managed(
            gpus,
            PairwiseTopology::NvSwitchFull,
            Arc::new(HostRamBudget::new(256 * GIB)),
            Arc::clone(&spawner) as Arc<dyn WorkerSpawner>,
        )
        .expect("boot 2-GPU arbiter-managed scheduler");
        let _arbiter = sched
            .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
            .expect("attach arbiter");

        let f_init = submit_arbiter_gang(&sched, 980, 2, "run-reap-init", "m2", false)
            .recv_timeout(Duration::from_secs(5))
            .unwrap()
            .unwrap();
        assert_eq!(f_init.outcome.as_ref().map(|o| o.terminal.as_str()), Some("succeeded"));

        // Make GPU 1's respawn fail non-retryably so GPU 1 has NO live/spawning worker while its
        // incarnation 1 process is still blocked inside `reap_threads`.
        spawner
            .fail_spawns_nonretryable
            .lock()
            .unwrap()
            .entry(gpu_id(1))
            .or_default()
            .push_back("deterministic_init_failure".into());
        spawner.drop_worker_stream(&gpu_id(1), 1);
        reap_started_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("GPU 1 inc=1 reap thread must be active");
        assert!(wait_until(Duration::from_secs(5), || {
            sched.gpu_occupancy()[1].out_of_service
        }));

        phase1_tx.send(()).unwrap();
        phase1_done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(sched.active_external_lease().unwrap().vram_cap_for_gpu(0), 47 * GIB);
        assert_eq!(
            sched.active_external_lease().unwrap().vram_cap_for_gpu(1),
            94 * GIB,
            "GPU 1 must NOT confirm VramShrunk while its old worker is still in reap_threads"
        );

        // Unblock reap thread, wait for it to finish, then install an unproven worker birth (Alive).
        let birth_gone = Arc::new(AtomicBool::new(false));
        let birth_flag = Arc::clone(&birth_gone);
        sched.set_birth_state_probe_for_test(Some(Arc::new(move |_| {
            if birth_flag.load(Ordering::Acquire) {
                Ok(platform::process::State::Gone)
            } else {
                Ok(platform::process::State::Live)
            }
        })));
        sched.record_unproven_worker_exit(platform::process::Birth {
            pid: 999_991,
            boot_id: "test-boot".into(),
            start_ticks: 1,
        });
        unblock_reap_tx.send(()).unwrap();
        sched.caught_up();

        phase2_tx.send(()).unwrap();
        phase2_done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(sched.active_external_lease().unwrap().vram_cap_for_gpu(0), 36 * GIB);
        assert_eq!(
            sched.active_external_lease().unwrap().vram_cap_for_gpu(1),
            94 * GIB,
            "GPU 1 must NOT confirm VramShrunk while an unproven worker birth is still Alive"
        );

        // Mark unproven birth Gone -> ShrinkVram([1], 36 GiB) now succeeds cleanly!
        birth_gone.store(true, Ordering::Release);
        phase3_tx.send(()).unwrap();
        phase3_done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(sched.active_external_lease().unwrap().vram_cap_for_gpu(1), 36 * GIB);

        done_tx.send(()).unwrap();
        sched.stop();
        srv.join().unwrap();
    }

    /// Regression for MUST-FIX #5: in `BeginExternalPartialYield`, `CoreEvent::ExternalLeasePartialYieldRequested`
    /// MUST be applied strictly BEFORE `check_pending_vram_shrinks()` (which emits
    /// `CoreEvent::ExternalLeaseVramCapUpdated` -> `Core::pump_all`), guaranteeing that
    /// `draining_ordinals` are already marked in `external_lease_yielding_gpus` before `pump_all`
    /// runs so no waiting job can ever dispatch onto a draining GPU.
    #[cfg(unix)]
    #[test]
    fn partial_yield_mid_shrink_applies_partial_yield_event_before_vram_cap_update_pump() {
        use crate::arbiter_client::{ClientMsg, ServerMsg, read_frame, write_frame};
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("arbiter-py-before-vram-cap-pump.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let spawner = MockSpawner::new();
        spawner.defer_vram_cap_reply.lock().unwrap().insert(gpu_id(1));

        let (live_tx, live_rx) = mpsc::channel::<()>();
        let (shrink_armed_tx, shrink_armed_rx) = mpsc::channel::<()>();
        let (done_tx, done_rx) = mpsc::channel::<()>();

        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _: ClientMsg = read_frame(&mut stream).unwrap().unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::Welcome {
                    protocol_version: 1,
                    server_version: "mock-arbiter/py-order".into(),
                    heartbeat_interval_ms: 60_000,
                    vram_share_bytes: None,
                    gpus: vec![],
                },
            )
            .unwrap();
            let req_id = match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                ClientMsg::AcquireLease { request_id, .. } => request_id,
                other => panic!("expected AcquireLease, got {other:?}"),
            };
            write_frame(
                &mut stream,
                &ServerMsg::Grant {
                    request_id: req_id,
                    lease_id: "lease-py-order".into(),
                    gpu_indices: vec![0, 1],
                    vram_cap_bytes: 94 * GIB,
                    time_slice_ms: 15_000,
                },
            )
            .unwrap();

            live_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            write_frame(
                &mut stream,
                &ServerMsg::ShrinkVram {
                    lease_id: "lease-py-order".into(),
                    target_vram_cap_bytes: 47 * GIB,
                    deadline_ms: 5_000,
                    reason: "py_order_shrink".into(),
                    gpu_indices: vec![0, 1],
                    gpu_uuids: vec![
                        gpu_id(0).as_str().to_owned(),
                        gpu_id(1).as_str().to_owned(),
                    ],
                },
            )
            .unwrap();
            shrink_armed_rx.recv_timeout(Duration::from_secs(5)).unwrap();

            write_frame(
                &mut stream,
                &ServerMsg::Yield {
                    lease_id: "lease-py-order".into(),
                    deadline_ms: 5_000,
                    reason: "py_order_yield".into(),
                    gpu_indices: vec![1],
                    gpu_uuids: vec![gpu_id(1).as_str().to_owned()],
                },
            )
            .unwrap();
            let mut saw_shrunk = false;
            let mut saw_partial = false;
            while !(saw_shrunk && saw_partial) {
                match read_frame::<_, ClientMsg>(&mut stream).unwrap().unwrap() {
                    ClientMsg::Heartbeat { .. } => continue,
                    ClientMsg::VramShrunk {
                        gpu_indices,
                        vram_cap_bytes,
                        ..
                    } => {
                        assert_eq!(gpu_indices, vec![0]);
                        assert_eq!(vram_cap_bytes, 47 * GIB);
                        saw_shrunk = true;
                    }
                    ClientMsg::PartialReleased {
                        released_gpu_indices,
                        ..
                    } => {
                        assert_eq!(released_gpu_indices, vec![1]);
                        saw_partial = true;
                    }
                    other => panic!("unexpected msg: {other:?}"),
                }
            }
            let _ = done_rx.recv_timeout(Duration::from_secs(5));
        });

        let gpus = (0..2u32)
            .map(|i| GpuDeviceInfo {
                gpu: gpu_id(i),
                ordinal: i,
                total_vram_bytes: 96 * GIB,
            })
            .collect();
        let sched = NodeScheduler::boot_arbiter_managed(
            gpus,
            PairwiseTopology::NvSwitchFull,
            Arc::new(HostRamBudget::new(256 * GIB)),
            Arc::clone(&spawner) as Arc<dyn WorkerSpawner>,
        )
        .expect("boot 2-GPU arbiter-managed scheduler");
        let events_log: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let events_log_hook = Arc::clone(&events_log);
        sched.before_each_event(move |ev| match ev {
            CoreEvent::ExternalLeasePartialYieldRequested { gpu_indices, .. } => {
                events_log_hook
                    .lock()
                    .unwrap()
                    .push(format!("partial_yield:{gpu_indices:?}"));
            }
            CoreEvent::ExternalLeaseVramCapUpdated {
                gpu_indices,
                vram_cap_bytes,
                ..
            } => {
                events_log_hook
                    .lock()
                    .unwrap()
                    .push(format!("vram_cap:{gpu_indices:?}:{vram_cap_bytes}"));
            }
            _ => {}
        });
        let _arbiter = sched
            .attach_arbiter(ArbiterClientConfig::new(&sock), None, None)
            .expect("attach arbiter");

        let f_init = submit_arbiter_gang(&sched, 985, 2, "run-py-order", "m2", false)
            .recv_timeout(Duration::from_secs(5))
            .unwrap()
            .unwrap();
        assert_eq!(f_init.outcome.as_ref().map(|o| o.terminal.as_str()), Some("succeeded"));
        live_tx.send(()).unwrap();

        assert!(wait_until(Duration::from_secs(5), || {
            sched.pending_vram_shrink_count() == 1
                && spawner.vram_cap_cmds_seen.lock().unwrap().len() >= 2
        }));
        shrink_armed_tx.send(()).unwrap();

        assert!(wait_until(Duration::from_secs(5), || {
            sched
                .active_external_lease()
                .is_some_and(|l| l.gpu_indices == vec![0] && l.vram_cap_for_gpu(0) == 47 * GIB)
        }));
        sched.caught_up();

        // Inspect reactor CoreEvent order: `ExternalLeasePartialYieldRequested([1])` MUST strictly
        // precede `ExternalLeaseVramCapUpdated([0], 47 GiB)` so GPU 1 is already yielding before pump_all!
        let evs = events_log.lock().unwrap().clone();
        let expected_cap = format!("vram_cap:[0]:{}", 47 * GIB);
        let pos_py = evs
            .iter()
            .position(|e| e == "partial_yield:[1]")
            .unwrap_or_else(|| panic!("ExternalLeasePartialYieldRequested([1]) missing: {evs:?}"));
        let pos_cap = evs
            .iter()
            .position(|e| e == &expected_cap)
            .unwrap_or_else(|| panic!("ExternalLeaseVramCapUpdated([0], 47 GiB) missing: {evs:?}"));
        assert!(
            pos_py < pos_cap,
            "ExternalLeasePartialYieldRequested (pos={pos_py}) MUST precede ExternalLeaseVramCapUpdated (pos={pos_cap}): {evs:?}"
        );

        done_tx.send(()).unwrap();
        sched.stop();
        srv.join().unwrap();
    }
}
