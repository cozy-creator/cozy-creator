//! Imperative shell for `Engine::NodeScheduler` (`cl-1443`, `cl-1444`, `cl-1445`, Owner decision D2).
//!
//! Owns:
//! - ONE pure deterministic [`Core`] state machine
//! - ONE append-only SQLite [`SchedulerEventLog`] (backing `cozy machine replay <from-seq>`)
//! - `N` permanent per-GPU worker handles (`workers: BTreeMap<PhysicalGpuId, WorkerHandle>`) with
//!   concurrent cross-worker event multiplexing & EOF/death detection (each worker gets its own
//!   non-blocking reader feeding a shared channel so a wedged rank 0 NEVER blocks monitoring
//!   ranks `1..N-1`!).
//!
//! Stays 100% zero-CUDA / zero-`libnccl`: rank-0 workers mint `ncclUniqueId` via
//! `Command::MintNcclUniqueId` and the shell relays the 128-byte unique ID to ranks `1..W-1`.

use std::collections::BTreeMap;
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use executor_api::{
    AbortNcclComm, Command as WireCommand, InitNcclComm, MintNcclUniqueId, RestoreLender,
    ResumeGang, SuspendGang, YieldLenderVram,
};

use super::core::Core;
use super::event_log::{SchedulerEventLog, default_log_path};
use super::types::*;

/// One permanent per-GPU pure-executor worker handle managed by [`NodeScheduler`].
pub struct WorkerHandle {
    pub gpu: PhysicalGpuId,
    pub local_ordinal: u32,
    pub worker_incarnation: u64,
    pub pid: Option<u32>,
    pub alive: Arc<AtomicBool>,
    sender: Arc<dyn Fn(&WireCommand) -> bool + Send + Sync>,
}

impl WorkerHandle {
    pub fn new(
        gpu: PhysicalGpuId,
        local_ordinal: u32,
        worker_incarnation: u64,
        pid: Option<u32>,
        sender: Arc<dyn Fn(&WireCommand) -> bool + Send + Sync>,
    ) -> Self {
        Self {
            gpu,
            local_ordinal,
            worker_incarnation,
            pid,
            alive: Arc::new(AtomicBool::new(true)),
            sender,
        }
    }

    pub fn is_alive(&self) -> bool {
        self.alive.load(Ordering::Acquire)
    }

    pub fn send(&self, cmd: &WireCommand) -> bool {
        if !self.is_alive() {
            return false;
        }
        (self.sender)(cmd)
    }
}

/// Event delivered concurrently from ANY per-GPU worker reader thread (or EOF monitor) into
/// [`NodeScheduler`]'s multiplexed inbox.
pub struct WorkerInboxEvent {
    pub tick: Tick,
    pub event: Event,
}

/// Live GPU preemption & residency overlay exported into `StatusFrame::gpus` (`cl-1443`).
#[derive(Clone, Debug, Default)]
pub struct GpuOverlay {
    pub tier1_capable: bool,
    pub tier2_yield_eta_ms: Option<u64>,
    pub residency: api::machine::GpuResidencySummary,
}

/// Imperative shell wrapping the single deterministic [`Core`] authority + SQLite event log +
/// `N` permanent per-GPU pure-executor workers (`cl-1443`, Owner decision D2 2026-12-18).
pub struct NodeScheduler {
    boot_instant: Instant,
    next_job_id: AtomicU64,
    next_scope_id: AtomicU64,
    scope_ids: Mutex<BTreeMap<Option<String>, ScopeId>>,
    core: Mutex<Core>,
    log: Option<Mutex<SchedulerEventLog>>,
    workers: Mutex<BTreeMap<PhysicalGpuId, WorkerHandle>>,
    inbox_tx: mpsc::Sender<WorkerInboxEvent>,
    inbox_rx: Mutex<mpsc::Receiver<WorkerInboxEvent>>,
    request_ids: Mutex<BTreeMap<JobId, String>>,
}

impl NodeScheduler {
    /// Open a persistent `NodeScheduler` with its append-only SQLite event log in `machine_root`.
    pub fn open(machine_root: &Path, config: CoreConfig) -> io::Result<Arc<Self>> {
        let log_path = default_log_path(machine_root);
        let log = SchedulerEventLog::open(&log_path, &config)?;
        Ok(Self::with_log(config, Some(log)))
    }

    /// Create an in-memory `NodeScheduler` (with an in-memory SQLite log for testing/replay).
    pub fn in_memory(config: CoreConfig) -> io::Result<Arc<Self>> {
        let log = SchedulerEventLog::open_in_memory(&config)?;
        Ok(Self::with_log(config, Some(log)))
    }

    fn with_log(config: CoreConfig, log: Option<SchedulerEventLog>) -> Arc<Self> {
        let (inbox_tx, inbox_rx) = mpsc::channel();
        let mut scopes = BTreeMap::new();
        scopes.insert(None, ScopeId(0));
        Arc::new(Self {
            boot_instant: Instant::now(),
            next_job_id: AtomicU64::new(1),
            next_scope_id: AtomicU64::new(1),
            scope_ids: Mutex::new(scopes),
            core: Mutex::new(Core::new(config)),
            log: log.map(Mutex::new),
            workers: Mutex::new(BTreeMap::new()),
            inbox_tx,
            inbox_rx: Mutex::new(inbox_rx),
            request_ids: Mutex::new(BTreeMap::new()),
        })
    }

    /// Current monotonic scheduler tick in milliseconds since scheduler boot.
    pub fn now_tick(&self) -> Tick {
        Tick(self.boot_instant.elapsed().as_millis() as u64)
    }

    /// Allocate a machine-global monotonic [`JobId`] (`cl-1443`).
    pub fn alloc_job_id(&self) -> JobId {
        JobId(self.next_job_id.fetch_add(1, Ordering::Relaxed))
    }

    /// Resolve or assign a deterministic machine-local [`ScopeId`] for a vault/project scope
    /// (replaces ambient TLS scope with an explicit value, `cl-1443`).
    pub fn scope_id_for(&self, scope: Option<&str>) -> ScopeId {
        let key = scope.map(ToOwned::to_owned);
        let mut map = self.scope_ids.lock().unwrap_or_else(|e| e.into_inner());
        *map.entry(key).or_insert_with(|| {
            let id = self.next_scope_id.fetch_add(1, Ordering::Relaxed) as u32;
            ScopeId(id)
        })
    }

    /// Bind a human/wire `request_id` to a machine-global `JobId` so cross-process wire commands
    /// carry both the typed `GangControlStamp` and `request_id`.
    pub fn bind_request_id(&self, job_id: JobId, request_id: String) {
        self.request_ids
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(job_id, request_id);
    }

    /// Shared sender cloned into EVERY per-GPU worker's dedicated reader thread + OS EOF monitor
    /// so ALL `N` workers multiplex concurrently into [`NodeScheduler`] (zero rank-0 blocking!).
    pub fn inbox_sender(&self) -> mpsc::Sender<WorkerInboxEvent> {
        self.inbox_tx.clone()
    }

    /// Register one permanent per-GPU pure-executor worker handle and feed `WorkerRegistered`
    /// into [`Core`].
    pub fn register_worker(&self, handle: WorkerHandle, vram_capacity_bytes: u64) -> Vec<Command> {
        let ev = Event::WorkerRegistered {
            gpu: handle.gpu.clone(),
            local_ordinal: handle.local_ordinal,
            worker_incarnation: handle.worker_incarnation,
            vram_capacity_bytes,
        };
        {
            let mut workers = self.workers.lock().unwrap_or_else(|e| e.into_inner());
            workers.insert(handle.gpu.clone(), handle);
        }
        self.apply_now(ev)
    }

    /// Observe EOF / process death on a per-GPU worker handle, mark it dead, and drive `Core`
    /// rank-loss recovery (aborting ONLY affected communicators while preserving disjoint healthy
    /// groups!).
    pub fn notify_worker_eof(
        &self,
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        pid: Option<u32>,
        detail: impl Into<String>,
    ) -> Vec<Command> {
        {
            let workers = self.workers.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(w) = workers.get(&gpu) {
                if w.worker_incarnation == worker_incarnation {
                    w.alive.store(false, Ordering::Release);
                }
            }
        }
        self.apply_now(Event::WorkerExited {
            gpu,
            worker_incarnation,
            evidence: FaultEvidence::WorkerEof {
                pid,
                detail: detail.into(),
            },
        })
    }

    /// Drain all currently pending events from the multiplexed multi-worker inbox and apply them
    /// sequentially through [`Core::apply`] + SQLite event log + wire command dispatch.
    pub fn drain_inbox(&self) -> Vec<Command> {
        let pending: Vec<WorkerInboxEvent> = {
            let rx = self.inbox_rx.lock().unwrap_or_else(|e| e.into_inner());
            let mut batch = Vec::new();
            while let Ok(msg) = rx.try_recv() {
                batch.push(msg);
            }
            batch
        };
        let mut all_cmds = Vec::new();
        for msg in pending {
            all_cmds.extend(self.apply_at(msg.tick, msg.event));
        }
        all_cmds
    }

    /// Persist `ev` at the current monotonic tick, apply it to [`Core`], and execute wire commands
    /// against registered per-GPU workers.
    pub fn apply_now(&self, ev: Event) -> Vec<Command> {
        self.apply_at(self.now_tick(), ev)
    }

    /// Persist `(at, ev)` to SQLite, transition [`Core`], and forward wire control commands to
    /// the targeted per-GPU workers.
    pub fn apply_at(&self, at: Tick, ev: Event) -> Vec<Command> {
        if let Some(ref log) = self.log {
            if let Err(err) = log.lock().unwrap_or_else(|e| e.into_inner()).append(at, &ev) {
                tracing::warn!("scheduler event log append failed: {err}");
            }
        }
        let cmds = {
            let mut core = self.core.lock().unwrap_or_else(|e| e.into_inner());
            core.apply(at, ev)
        };
        self.forward_wire_commands(&cmds);
        cmds
    }

    /// Forward scheduler commands that map directly to Option B worker control frames.
    fn forward_wire_commands(&self, cmds: &[Command]) {
        let workers = self.workers.lock().unwrap_or_else(|e| e.into_inner());
        let req_ids = self.request_ids.lock().unwrap_or_else(|e| e.into_inner());
        for cmd in cmds {
            match cmd {
                Command::MintNcclUniqueId {
                    gang_gpus,
                    comm_generation,
                    rank0_gpu,
                    worker_incarnation,
                } => {
                    if let Some(w) = workers
                        .get(rank0_gpu)
                        .filter(|w| w.worker_incarnation == *worker_incarnation)
                    {
                        let _ = w.send(&WireCommand::MintNcclUniqueId(MintNcclUniqueId {
                            gang_gpus: gang_gpus.0.clone(),
                            comm_generation: *comm_generation,
                            worker_incarnation: *worker_incarnation,
                        }));
                    }
                }
                Command::InitNcclComm {
                    gang_gpus,
                    comm_generation,
                    target_gpu,
                    rank,
                    world_size,
                    unique_id_b64,
                    worker_incarnation,
                } => {
                    if let Some(w) = workers
                        .get(target_gpu)
                        .filter(|w| w.worker_incarnation == *worker_incarnation)
                    {
                        let _ = w.send(&WireCommand::InitNcclComm(InitNcclComm {
                            gang_gpus: gang_gpus.0.clone(),
                            comm_generation: *comm_generation,
                            rank: *rank,
                            world_size: *world_size,
                            unique_id_b64: unique_id_b64.clone(),
                            worker_incarnation: *worker_incarnation,
                        }));
                    }
                }
                Command::AbortNcclComm {
                    gang_gpus,
                    comm_generation,
                    target_gpu,
                    worker_incarnation,
                    reason,
                } => {
                    if let Some(w) = workers
                        .get(target_gpu)
                        .filter(|w| w.worker_incarnation == *worker_incarnation)
                    {
                        let _ = w.send(&WireCommand::AbortNcclComm(AbortNcclComm {
                            gang_gpus: gang_gpus.0.clone(),
                            comm_generation: *comm_generation,
                            worker_incarnation: *worker_incarnation,
                            reason: reason.clone(),
                        }));
                    }
                }
                Command::EvictNcclComm {
                    gang_gpus,
                    comm_generation,
                    target_gpu,
                    worker_incarnation,
                } => {
                    if let Some(w) = workers
                        .get(target_gpu)
                        .filter(|w| w.worker_incarnation == *worker_incarnation)
                    {
                        let _ = w.send(&WireCommand::AbortNcclComm(AbortNcclComm {
                            gang_gpus: gang_gpus.0.clone(),
                            comm_generation: *comm_generation,
                            worker_incarnation: *worker_incarnation,
                            reason: "lru_evict".into(),
                        }));
                    }
                }
                Command::SuspendGang {
                    stamp,
                    target_gpu,
                    lending_gpu,
                    is_lender,
                    reason,
                } => {
                    if let Some(w) = workers
                        .get(target_gpu)
                        .filter(|w| w.worker_incarnation == stamp.worker_incarnation)
                    {
                        let request_id = req_ids
                            .get(&stamp.job_id)
                            .cloned()
                            .unwrap_or_else(|| stamp.job_id.to_string());
                        let _ = w.send(&WireCommand::SuspendGang(SuspendGang {
                            stamp: *stamp,
                            request_id,
                            lending_gpu: lending_gpu.clone(),
                            is_lender: *is_lender,
                            reason: reason.clone(),
                        }));
                    }
                }
                Command::YieldLenderVram {
                    stamp,
                    lending_gpu,
                    step_idx,
                } => {
                    if let Some(w) = workers
                        .get(lending_gpu)
                        .filter(|w| w.worker_incarnation == stamp.worker_incarnation)
                    {
                        let request_id = req_ids
                            .get(&stamp.job_id)
                            .cloned()
                            .unwrap_or_else(|| stamp.job_id.to_string());
                        let _ = w.send(&WireCommand::YieldLenderVram(YieldLenderVram {
                            stamp: *stamp,
                            request_id,
                            lending_gpu: lending_gpu.clone(),
                            step_idx: *step_idx,
                        }));
                    }
                }
                Command::RestoreLender {
                    stamp,
                    lending_gpu,
                    host_ram_credit_bytes,
                } => {
                    if let Some(w) = workers
                        .get(lending_gpu)
                        .filter(|w| w.worker_incarnation == stamp.worker_incarnation)
                    {
                        let request_id = req_ids
                            .get(&stamp.job_id)
                            .cloned()
                            .unwrap_or_else(|| stamp.job_id.to_string());
                        let _ = w.send(&WireCommand::RestoreLender(RestoreLender {
                            stamp: *stamp,
                            request_id,
                            lending_gpu: lending_gpu.clone(),
                            host_ram_credit_bytes: *host_ram_credit_bytes,
                        }));
                    }
                }
                Command::ResumeGang {
                    stamp,
                    target_gpu,
                    step_idx,
                } => {
                    if let Some(w) = workers
                        .get(target_gpu)
                        .filter(|w| w.worker_incarnation == stamp.worker_incarnation)
                    {
                        let request_id = req_ids
                            .get(&stamp.job_id)
                            .cloned()
                            .unwrap_or_else(|| stamp.job_id.to_string());
                        let _ = w.send(&WireCommand::ResumeGang(ResumeGang {
                            stamp: *stamp,
                            request_id,
                            step_idx: *step_idx,
                        }));
                    }
                }
                Command::CancelWorkerJob {
                    job_id,
                    target_gpu,
                    worker_incarnation,
                    ..
                } => {
                    if let Some(w) = workers
                        .get(target_gpu)
                        .filter(|w| w.worker_incarnation == *worker_incarnation)
                    {
                        let request_id = req_ids
                            .get(job_id)
                            .cloned()
                            .unwrap_or_else(|| job_id.to_string());
                        let _ = w.send(&WireCommand::Cancel(executor_api::Cancel { request_id }));
                    }
                }
                _ => {}
            }
        }
    }

    /// Deterministically replay this machine's SQLite event log (`GET /v1/scheduler/replay`).
    pub fn replay(
        &self,
        from_seq: u64,
        to_seq: Option<u64>,
    ) -> io::Result<api::machine::SchedulerReplayReport> {
        let Some(ref log) = self.log else {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                "scheduler event log is not enabled on this machine",
            ));
        };
        let out = log
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .replay(from_seq, to_seq)?;
        Ok(out.to_wire_report())
    }

    /// Snapshot live per-GPU Tier 1 / Tier 2 preemption & residency overlay for `StatusFrame::gpus`.
    pub fn gpu_overlays(&self) -> BTreeMap<u32, GpuOverlay> {
        let core = self.core.lock().unwrap_or_else(|e| e.into_inner());
        let now = self.now_tick();
        let mut out = BTreeMap::new();
        for rec in core.gpus.values() {
            let active = rec
                .active_job
                .and_then(|jid| core.active_jobs.get(&jid));
            let tier1_capable = rec.state.is_healthy()
                && rec.tier1_cotenant.is_none()
                && rec.tier2_borrower.is_none()
                && active.is_some_and(|a| {
                    a.gpus.len() == 1
                        && !a.phase.is_peak()
                        && !a.spec.priority.is_interactive()
                })
                && rec.tier1_available_bytes() >= core.config.tier1_safety_margin_bytes + (4 << 30);
            let tier2_yield_eta_ms = if rec.state.is_healthy()
                && active.is_some_and(|a| !a.spec.priority.is_interactive() && !a.phase.is_peak())
            {
                if rec.not_yieldable_until > now {
                    Some(rec.not_yieldable_until.saturating_sub_ms(now))
                } else {
                    Some(1_500)
                }
            } else {
                None
            };
            out.insert(
                rec.local_ordinal,
                GpuOverlay {
                    tier1_capable,
                    tier2_yield_eta_ms,
                    residency: api::machine::GpuResidencySummary {
                        nvml_free_bytes: rec.nvml_free_bytes,
                        varena_reclaimable_bytes: rec.varena_reclaimable_bytes,
                        varena_pinned_bytes: rec.varena_pinned_bytes,
                        nccl_comm_bytes: rec.nccl_comm_bytes,
                        warm_models: rec.resident_vram_models.iter().cloned().collect(),
                    },
                },
            );
        }
        out
    }

    /// Snapshot current deterministic [`Core`] state (for diagnostics & tests).
    pub fn snapshot(&self) -> Core {
        self.core.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Total node-wide host-RAM budget ceiling governed by `Core::host_budget` (D2).
    pub fn host_ram_total_budget_bytes(&self) -> u64 {
        self.core
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .host_budget
            .total_budget_bytes
    }

    /// Total host RAM currently reserved by active jobs in `Core::host_budget`.
    pub fn host_ram_reserved_bytes(&self) -> u64 {
        self.core
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .host_budget
            .reserved_bytes()
    }

    /// Unreserved host RAM currently available in `Core::host_budget`.
    pub fn host_ram_available_bytes(&self) -> u64 {
        self.core
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .host_budget
            .available_bytes()
    }

    /// Atomically reserve `bytes` for `job_id` in `Core::host_budget` when within ceiling.
    pub fn reserve_host_ram(&self, job_id: JobId, bytes: u64) -> bool {
        self.core
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .host_budget
            .reserve(job_id, bytes)
    }

    /// Unconditionally record a host-RAM reservation for `job_id` (used only when zero other
    /// heavy LLM instances exist on the node so a single run on a tight-RAM host never deadlocks
    /// while still debiting `available_bytes()` against concurrent siblings).
    pub fn force_reserve_host_ram(&self, job_id: JobId, bytes: u64) {
        self.core
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .host_budget
            .reserved_by_job
            .insert(job_id, bytes);
    }

    /// Release `job_id`'s host-RAM reservation in `Core::host_budget`.
    pub fn release_host_ram(&self, job_id: JobId) -> u64 {
        self.core
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .host_budget
            .release(job_id)
    }

    /// Override the node-wide host-RAM budget ceiling in deterministic unit tests.
    #[cfg(test)]
    pub fn set_host_ram_budget_bytes(&self, total_bytes: u64) {
        self.core
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .host_budget
            .total_budget_bytes = total_bytes;
    }

    /// Helper: current host-memory budget ceiling derived from node + cgroup limits (Owner
    /// decision D2 — NEVER per-worker `(50% RAM)/N` static splits!).
    pub fn default_node_host_budget_bytes() -> u64 {
        let total_host = platform::contain::host_memory::limit().unwrap_or(64 << 30);
        // Reserve 25% for OS/page-cache/Engine; share 75% dynamically across workers via credits.
        total_host.saturating_mul(3) / 4
    }

    /// Unix timestamp helper (imperative shell only — never called inside `Core`).
    pub fn now_unix_ms() -> i64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as i64)
    }
}
