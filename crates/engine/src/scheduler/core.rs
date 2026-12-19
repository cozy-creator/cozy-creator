//! Pure deterministic single-threaded scheduling state machine (`Core::apply`) for Option B
//! (`cl-1443` + `cl-1444` + `cl-1445`, Owner decision D2 2026-12-18).
//!
//! Invariants:
//! - Pure functional transition: `Core::apply(&mut self, at: Tick, ev: Event) -> Vec<Command>`.
//! - 100% deterministic: `BTreeMap` / `BTreeSet` / `VecDeque` ONLY; zero `HashMap`, zero
//!   `Instant::now()`, zero I/O, zero CUDA / `libnccl` dependency.
//! - On-first-use per-gang NCCL communicators cached per exact sorted `Vec<PhysicalGpuId>`,
//!   minted by the gang's rank-0 worker, initialized strictly ONE gang at a time.
//! - Explicit 8-step cross-process gang preemption protocol with 5-tuple fencing stamps.
//! - Fairness invariant rechecked after EVERY committed start (never 5 overtakes on max 4).
//! - Per-run `PlanFailed` isolation across explicit `ScopeId`s.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use super::types::*;

/// Deterministic single-node GPU scheduler state machine (`cl-1443`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Core {
    pub config: CoreConfig,
    pub gpus: BTreeMap<PhysicalGpuId, GpuRecord>,
    pub topology: TopologyMatrix,
    pub host_budget: HostRamBudget,
    /// Queued ready jobs in FIFO arrival order (ordered dynamically per fairness policy).
    pub queue: Vec<JobSpec>,
    /// Active running jobs keyed by machine-global `JobId`.
    pub active_jobs: BTreeMap<JobId, ActiveJob>,
    /// Per-job completed ranks tracking for multi-GPU gang completion.
    pub finished_ranks: BTreeMap<JobId, BTreeSet<PhysicalGpuId>>,
    /// Cached per-gang NCCL communicators keyed by exact sorted physical GPU UUID set (`cl-1444`, D2).
    #[serde(with = "super::types::btreemap_vec")]
    pub comms: BTreeMap<CommKey, CommEntry>,
    /// Currently initializing communicator (`None` when idle; enforces one-gang-at-a-time init!).
    pub active_comm_init: Option<CommKey>,
    /// FIFO queue of gangs waiting to initialize a communicator once `active_comm_init` finishes.
    pub pending_comm_inits: VecDeque<PendingCommInit>,
    /// GPUs reserved for a gang currently waiting in `active_comm_init` or `pending_comm_inits`.
    pub comm_init_reservations: BTreeMap<PhysicalGpuId, JobId>,
    /// In-flight cross-process gang preemption rounds keyed by `victim_job` (`cl-1445`).
    pub preempt_rounds: BTreeMap<JobId, PreemptRound>,
    /// Durable committed outcomes for recent preemption rounds `(victim_job, pause_epoch)`.
    #[serde(with = "super::types::btreemap_vec")]
    pub committed_rounds: BTreeMap<(JobId, u64), CommittedRoundOutcome>,
    /// Monotonic counters.
    pub next_attempt_id: u64,
    pub next_comm_generation: u64,
    pub next_pause_epoch: u64,
    /// Fairness state (`cl-1443` / `cl-1445`).
    pub interactive_consecutive: usize,
    pub per_model_served: BTreeMap<String, usize>,
    pub skips: BTreeMap<JobId, usize>,
    /// Telemetry / audit counters.
    pub stale_events_rejected: u64,
    pub last_tick: Tick,
}

impl Core {
    pub fn new(config: CoreConfig) -> Self {
        let host_budget = HostRamBudget::new(config.node_host_ram_budget_bytes);
        Self {
            config,
            gpus: BTreeMap::new(),
            topology: TopologyMatrix::default(),
            host_budget,
            queue: Vec::new(),
            active_jobs: BTreeMap::new(),
            finished_ranks: BTreeMap::new(),
            comms: BTreeMap::new(),
            active_comm_init: None,
            pending_comm_inits: VecDeque::new(),
            comm_init_reservations: BTreeMap::new(),
            preempt_rounds: BTreeMap::new(),
            committed_rounds: BTreeMap::new(),
            next_attempt_id: 1,
            next_comm_generation: 1,
            next_pause_epoch: 1,
            interactive_consecutive: 0,
            per_model_served: BTreeMap::new(),
            skips: BTreeMap::new(),
            stale_events_rejected: 0,
            last_tick: Tick(0),
        }
    }

    /// Canonical SHA-256 digest of the complete deterministic state (for bit-identical replay proof).
    pub fn state_digest_sha256(&self) -> String {
        use std::fmt::Write as _;
        let json = serde_json::to_vec(self).expect("Core state is JSON-serializable");
        let digest = Sha256::digest(&json);
        let mut out = String::with_capacity(digest.len() * 2);
        for b in digest {
            let _ = write!(&mut out, "{b:02x}");
        }
        out
    }

    /// Pure deterministic transition: process one `Event` at `at` and return ordered `Command`s.
    pub fn apply(&mut self, at: Tick, ev: Event) -> Vec<Command> {
        self.last_tick = at.max(self.last_tick);
        let mut cmds = Vec::new();
        match ev {
            Event::WorkerRegistered {
                gpu,
                local_ordinal,
                worker_incarnation,
                vram_capacity_bytes,
            } => {
                self.on_worker_registered(
                    at,
                    gpu,
                    local_ordinal,
                    worker_incarnation,
                    vram_capacity_bytes,
                    &mut cmds,
                );
            }
            Event::TopologyLink { gpu_a, gpu_b, link } => {
                self.topology.set_link(gpu_a, gpu_b, link);
            }
            Event::SubmitJob(mut spec) => {
                if spec.enqueued_at == Tick(0) {
                    spec.enqueued_at = at;
                }
                if !self.queue.iter().any(|j| j.job_id == spec.job_id)
                    && !self.active_jobs.contains_key(&spec.job_id)
                {
                    self.queue.push(spec);
                }
                self.schedule_ready(at, &mut cmds);
            }
            Event::PlanFailed {
                job_id,
                scope_id,
                code,
                reason,
            } => {
                self.on_plan_failed(at, job_id, scope_id, code, reason, &mut cmds);
            }
            Event::CancelJob { job_id } => {
                self.on_cancel_job(at, job_id, &mut cmds);
            }
            Event::JobProgress {
                job_id,
                attempt_id,
                gpu,
                worker_incarnation,
                phase,
                step_idx,
                substep_counter,
            } => {
                self.on_job_progress(
                    job_id,
                    attempt_id,
                    &gpu,
                    worker_incarnation,
                    phase,
                    step_idx,
                    substep_counter,
                );
            }
            Event::JobFinished {
                job_id,
                attempt_id,
                gpu,
                worker_incarnation,
                ok,
                detail,
            } => {
                self.on_job_finished(
                    at,
                    job_id,
                    attempt_id,
                    gpu,
                    worker_incarnation,
                    ok,
                    detail,
                    &mut cmds,
                );
            }
            Event::ResidencyUpdated {
                gpu,
                worker_incarnation,
                nvml_free_bytes,
                varena_reclaimable_bytes,
                varena_pinned_bytes,
                nccl_comm_bytes,
                host_ram_used_bytes,
                vram_models,
                ram_models,
            } => {
                self.on_residency_updated(
                    &gpu,
                    worker_incarnation,
                    nvml_free_bytes,
                    varena_reclaimable_bytes,
                    varena_pinned_bytes,
                    nccl_comm_bytes,
                    host_ram_used_bytes,
                    vram_models,
                    ram_models,
                );
                self.schedule_ready(at, &mut cmds);
            }
            Event::NcclUniqueIdMinted {
                gang_gpus,
                comm_generation,
                rank0_gpu,
                worker_incarnation,
                unique_id_b64,
            } => {
                self.on_nccl_unique_id_minted(
                    gang_gpus,
                    comm_generation,
                    rank0_gpu,
                    worker_incarnation,
                    unique_id_b64,
                    &mut cmds,
                );
            }
            Event::NcclCommReady {
                gang_gpus,
                comm_generation,
                gpu,
                worker_incarnation,
                comm_vram_bytes,
            } => {
                self.on_nccl_comm_ready(
                    at,
                    gang_gpus,
                    comm_generation,
                    gpu,
                    worker_incarnation,
                    comm_vram_bytes,
                    &mut cmds,
                );
            }
            Event::NcclCommAborted {
                gang_gpus,
                comm_generation,
                gpu,
                worker_incarnation,
            } => {
                self.on_nccl_comm_aborted(
                    at,
                    gang_gpus,
                    comm_generation,
                    gpu,
                    worker_incarnation,
                    &mut cmds,
                );
            }
            Event::GangStepStopped {
                stamp,
                gpu,
                step_idx,
                collectives_drained,
            } => {
                self.on_gang_step_stopped(
                    at,
                    stamp,
                    gpu,
                    step_idx,
                    collectives_drained,
                    &mut cmds,
                );
            }
            Event::AckNotYieldable {
                stamp,
                gpu,
                reason,
                eta_ms,
            } => {
                self.on_ack_not_yieldable(at, stamp, gpu, reason, eta_ms, &mut cmds);
            }
            Event::AckYielded {
                stamp,
                gpu,
                freed_vram_bytes,
                post_reclaim_free_bytes,
            } => {
                self.on_ack_yielded(
                    at,
                    stamp,
                    gpu,
                    freed_vram_bytes,
                    post_reclaim_free_bytes,
                    &mut cmds,
                );
            }
            Event::LenderRestored {
                stamp,
                gpu,
                ok,
                registration_valid,
                error,
            } => {
                self.on_lender_restored(at, stamp, gpu, ok, registration_valid, error, &mut cmds);
            }
            Event::GangResumed {
                stamp,
                gpu,
                step_idx,
            } => {
                self.on_gang_resumed(at, stamp, gpu, step_idx, &mut cmds);
            }
            Event::WorkerExited {
                gpu,
                worker_incarnation,
                evidence,
            }
            | Event::GpuFault {
                gpu,
                worker_incarnation,
                evidence,
            } => {
                self.on_worker_fault(at, gpu, worker_incarnation, evidence, &mut cmds);
            }
            Event::Tick => {
                self.schedule_ready(at, &mut cmds);
            }
        }
        cmds
    }

    // ----------------------------------------------------------------------- worker registration & residency

    fn on_worker_registered(
        &mut self,
        at: Tick,
        gpu: PhysicalGpuId,
        local_ordinal: u32,
        worker_incarnation: u64,
        vram_capacity_bytes: u64,
        cmds: &mut Vec<Command>,
    ) {
        if let Some(existing) = self.gpus.get(&gpu) {
            if worker_incarnation <= existing.worker_incarnation && existing.state.is_healthy() {
                self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
                return;
            }
            if worker_incarnation < existing.worker_incarnation {
                self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
                return;
            }
        }
        self.gpus.insert(
            gpu.clone(),
            GpuRecord::new(gpu, local_ordinal, worker_incarnation, vram_capacity_bytes),
        );
        self.pump_pending_comm_inits(at, cmds);
        self.schedule_ready(at, cmds);
    }

    #[allow(clippy::too_many_arguments)]
    fn on_residency_updated(
        &mut self,
        gpu: &PhysicalGpuId,
        worker_incarnation: u64,
        nvml_free_bytes: u64,
        varena_reclaimable_bytes: u64,
        varena_pinned_bytes: u64,
        nccl_comm_bytes: u64,
        host_ram_used_bytes: u64,
        vram_models: BTreeSet<String>,
        ram_models: BTreeSet<String>,
    ) {
        let Some(rec) = self.gpus.get_mut(gpu) else {
            self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
            return;
        };
        if !rec.state.is_healthy() || rec.worker_incarnation != worker_incarnation {
            self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
            return;
        }
        rec.nvml_free_bytes = nvml_free_bytes;
        rec.varena_reclaimable_bytes = varena_reclaimable_bytes;
        rec.varena_pinned_bytes = varena_pinned_bytes;
        if nccl_comm_bytes > 0 {
            rec.nccl_comm_bytes = rec.nccl_comm_bytes.max(nccl_comm_bytes);
        }
        rec.host_ram_used_bytes = host_ram_used_bytes;
        rec.resident_vram_models = vram_models;
        rec.resident_ram_models = ram_models;
    }

    // ----------------------------------------------------------------------- PlanFailed isolation & job lifecycle

    fn on_plan_failed(
        &mut self,
        at: Tick,
        job_id: JobId,
        scope_id: ScopeId,
        code: String,
        reason: String,
        cmds: &mut Vec<Command>,
    ) {
        self.queue.retain(|j| j.job_id != job_id);
        self.skips.remove(&job_id);
        self.release_comm_init_reservations_for_job(job_id);
        self.pending_comm_inits.retain(|p| p.job_id != job_id);
        cmds.push(Command::FailJob {
            job_id,
            scope_id,
            code,
            reason,
        });
        // Healthy runs from this and other scopes dispatch unimpeded (`cl-1443`).
        self.pump_pending_comm_inits(at, cmds);
        self.schedule_ready(at, cmds);
    }

    #[allow(clippy::too_many_arguments)]
    fn on_job_progress(
        &mut self,
        job_id: JobId,
        attempt_id: AttemptId,
        gpu: &PhysicalGpuId,
        worker_incarnation: u64,
        phase: StagePhase,
        step_idx: u64,
        substep_counter: u64,
    ) {
        let Some(rec) = self.gpus.get(gpu) else {
            self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
            return;
        };
        if !rec.state.is_healthy() || rec.worker_incarnation != worker_incarnation {
            self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
            return;
        }
        let Some(job) = self.active_jobs.get_mut(&job_id) else {
            self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
            return;
        };
        if job.attempt_id != attempt_id
            || job.worker_incarnations.get(gpu).copied() != Some(worker_incarnation)
        {
            self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
            return;
        }
        job.phase = phase;
        job.last_step_idx = job.last_step_idx.max(step_idx);
        job.substep_counter = job.substep_counter.max(substep_counter);
    }

    #[allow(clippy::too_many_arguments)]
    fn on_job_finished(
        &mut self,
        at: Tick,
        job_id: JobId,
        attempt_id: AttemptId,
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        ok: bool,
        detail: String,
        cmds: &mut Vec<Command>,
    ) {
        let valid = self
            .active_jobs
            .get(&job_id)
            .is_some_and(|job| {
                job.attempt_id == attempt_id
                    && job.worker_incarnations.get(&gpu).copied() == Some(worker_incarnation)
            });
        if !valid {
            self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
            return;
        }

        let job_width = self.active_jobs[&job_id].gpus.len();
        if ok && job_width > 1 {
            let entry = self.finished_ranks.entry(job_id).or_default();
            entry.insert(gpu.clone());
            if entry.len() < job_width {
                // Wait until all ranks of the gang report completion.
                return;
            }
        }

        let Some(job) = self.active_jobs.remove(&job_id) else {
            return;
        };
        self.finished_ranks.remove(&job_id);
        self.release_job_resources(&job);

        // If this failed on a multi-GPU gang, cancel surviving ranks so none hang on collectives.
        if !ok && job.gpus.len() > 1 {
            for peer in &job.gpus {
                if *peer != gpu {
                    if let Some(&inc) = job.worker_incarnations.get(peer) {
                        if self.gpus.get(peer).is_some_and(|r| r.state.is_healthy() && r.worker_incarnation == inc) {
                            cmds.push(Command::CancelWorkerJob {
                                job_id,
                                attempt_id,
                                target_gpu: peer.clone(),
                                worker_incarnation: inc,
                            });
                        }
                    }
                }
            }
        }

        // If this job was a Tier 2 borrower, trigger Step 6 (or coalesced next borrower) on its victim!
        if let Some(victim_job) = job.borrowed_from_victim {
            self.on_tier2_borrower_drained(at, victim_job, job_id, cmds);
        }

        // If this job was the victim of an active preempt round (e.g., finished naturally before
        // pause or exited normally after ResumeGang commit):
        if let Some(round) = self.preempt_rounds.remove(&job_id) {
            if round.committed_outcome != Some(CommittedRoundOutcome::Resumed) {
                cmds.push(Command::CommitRoundOutcome {
                    job_id,
                    attempt_id,
                    pause_epoch: round.pause_epoch,
                    outcome: CommittedRoundOutcome::Cancelled,
                });
                self.committed_rounds
                    .insert((job_id, round.pause_epoch), CommittedRoundOutcome::Cancelled);
            }
        }

        cmds.push(Command::CompleteJob {
            job_id,
            scope_id: job.spec.scope_id,
            ok,
            detail,
        });
        self.pump_pending_comm_inits(at, cmds);
        self.schedule_ready(at, cmds);
    }

    fn on_cancel_job(&mut self, at: Tick, job_id: JobId, cmds: &mut Vec<Command>) {
        // Case 1: Job is still queued.
        if let Some(pos) = self.queue.iter().position(|j| j.job_id == job_id) {
            let spec = self.queue.remove(pos);
            self.skips.remove(&job_id);
            self.release_comm_init_reservations_for_job(job_id);
            self.pending_comm_inits.retain(|p| p.job_id != job_id);

            // If this queued job was the pending borrower of an in-flight Tier 2 PreemptRound,
            // clear `pending_borrower` and unwind cleanly if no other interactive borrower waits!
            let victims: Vec<JobId> = self
                .preempt_rounds
                .iter()
                .filter_map(|(&vid, r)| (r.pending_borrower == Some(job_id)).then_some(vid))
                .collect();
            for vid in victims {
                self.on_pending_borrower_cancelled(at, vid, job_id, cmds);
            }

            cmds.push(Command::CompleteJob {
                job_id,
                scope_id: spec.scope_id,
                ok: false,
                detail: "cancelled".into(),
            });
            self.pump_pending_comm_inits(at, cmds);
            self.schedule_ready(at, cmds);
            return;
        }

        // Case 2: Job is active.
        if let Some(job) = self.active_jobs.remove(&job_id) {
            self.finished_ranks.remove(&job_id);
            self.release_job_resources(&job);
            for g in &job.gpus {
                if let Some(&inc) = job.worker_incarnations.get(g) {
                    if self
                        .gpus
                        .get(g)
                        .is_some_and(|r| r.state.is_healthy() && r.worker_incarnation == inc)
                    {
                        cmds.push(Command::CancelWorkerJob {
                            job_id,
                            attempt_id: job.attempt_id,
                            target_gpu: g.clone(),
                            worker_incarnation: inc,
                        });
                    }
                }
            }

            // If cancelled job was a Tier 2 borrower: trigger Step 6 restoration on victim!
            if let Some(victim_job) = job.borrowed_from_victim {
                self.on_tier2_borrower_drained(at, victim_job, job_id, cmds);
            }

            // If cancelled job was a Tier 2 victim: abort its preempt round cleanly (never advance a rank!).
            if let Some(round) = self.preempt_rounds.remove(&job_id) {
                cmds.push(Command::CommitRoundOutcome {
                    job_id,
                    attempt_id: job.attempt_id,
                    pause_epoch: round.pause_epoch,
                    outcome: CommittedRoundOutcome::Cancelled,
                });
                self.committed_rounds
                    .insert((job_id, round.pause_epoch), CommittedRoundOutcome::Cancelled);
                // If a borrower was running on `lending_gpu`, it keeps running until it finishes;
                // detach its `borrowed_from_victim` so it doesn't try to restore a cancelled victim.
                if let PreemptPhase::BorrowerActive { borrower_job, .. } = round.phase {
                    if let Some(borrower) = self.active_jobs.get_mut(&borrower_job) {
                        borrower.borrowed_from_victim = None;
                    }
                }
            }

            cmds.push(Command::CompleteJob {
                job_id,
                scope_id: job.spec.scope_id,
                ok: false,
                detail: "cancelled".into(),
            });
            self.pump_pending_comm_inits(at, cmds);
            self.schedule_ready(at, cmds);
        }
    }

    fn release_job_resources(&mut self, job: &ActiveJob) {
        self.host_budget.release(job.spec.job_id);
        for g in &job.gpus {
            if let Some(rec) = self.gpus.get_mut(g) {
                match job.tier {
                    DispatchTier::Tier0Free => {
                        if rec.active_job == Some(job.spec.job_id) {
                            rec.active_job = None;
                        }
                    }
                    DispatchTier::Tier1CoResident => {
                        if rec.tier1_cotenant == Some(job.spec.job_id) {
                            rec.tier1_cotenant = None;
                        }
                    }
                    DispatchTier::Tier2SuspendLease => {
                        if rec.tier2_borrower == Some(job.spec.job_id) {
                            rec.tier2_borrower = None;
                        }
                    }
                }
                rec.host_ram_credit_bytes = rec
                    .host_ram_credit_bytes
                    .saturating_sub(job.spec.host_ram_need_bytes / (job.gpus.len().max(1) as u64));
            }
        }
    }

    // ----------------------------------------------------------------------- NCCL registry (cl-1444, D2)

    fn start_comm_init(&mut self, at: Tick, key: CommKey, job_id: JobId, cmds: &mut Vec<Command>) {
        // Ensure all members are healthy before starting.
        if !key
            .as_slice()
            .iter()
            .all(|g| self.gpus.get(g).is_some_and(|r| r.state.is_healthy()))
        {
            self.release_comm_init_reservations_for_job(job_id);
            return;
        }

        // Enforce per-GPU communicator cap via LRU eviction of idle communicators (`var-047`).
        self.evict_lru_comms_if_needed(&key, cmds);

        let comm_generation = self.next_comm_generation;
        self.next_comm_generation = self.next_comm_generation.saturating_add(1);
        let mut member_incarnations = BTreeMap::new();
        for g in key.as_slice() {
            let inc = self.gpus[g].worker_incarnation;
            member_incarnations.insert(g.clone(), inc);
            self.comm_init_reservations.insert(g.clone(), job_id);
        }
        let rank0_gpu = key.rank0().expect("gang comm has >= 2 GPUs").clone();
        let rank0_inc = member_incarnations[&rank0_gpu];

        self.comms.insert(
            key.clone(),
            CommEntry {
                key: key.clone(),
                comm_generation,
                member_incarnations,
                state: CommState::Initializing {
                    awaiting_unique_id: true,
                    unique_id_b64: None,
                    ready_ranks: BTreeSet::new(),
                    pending_job: Some(job_id),
                },
                comm_vram_bytes: 0,
                last_used_tick: at,
            },
        );
        self.active_comm_init = Some(key.clone());

        // Owner decision D2: rank-0 worker mints `ncclUniqueId`, keeping NodeScheduler zero-CUDA!
        cmds.push(Command::MintNcclUniqueId {
            gang_gpus: key,
            comm_generation,
            rank0_gpu,
            worker_incarnation: rank0_inc,
        });
    }

    fn evict_lru_comms_if_needed(&mut self, incoming: &CommKey, cmds: &mut Vec<Command>) {
        let cap = self.config.max_comms_per_gpu.max(1);
        for g in incoming.as_slice() {
            loop {
                let count = self
                    .comms
                    .values()
                    .filter(|c| c.key.contains(g) && c.is_ready())
                    .count();
                if count < cap {
                    break;
                }
                let victim_key = self
                    .comms
                    .values()
                    .filter(|c| {
                        c.key.contains(g)
                            && c.is_ready()
                            && c.key != *incoming
                            && !self.is_comm_in_use(&c.key)
                    })
                    .min_by_key(|c| (c.last_used_tick, c.comm_generation))
                    .map(|c| c.key.clone());
                let Some(vk) = victim_key else {
                    break;
                };
                if let Some(removed) = self.comms.remove(&vk) {
                    for member in removed.key.as_slice() {
                        if let Some(rec) = self.gpus.get_mut(member) {
                            rec.nccl_comm_bytes =
                                rec.nccl_comm_bytes.saturating_sub(removed.comm_vram_bytes);
                            if rec.state.is_healthy()
                                && removed.member_incarnations.get(member).copied()
                                    == Some(rec.worker_incarnation)
                            {
                                cmds.push(Command::EvictNcclComm {
                                    gang_gpus: removed.key.clone(),
                                    comm_generation: removed.comm_generation,
                                    target_gpu: member.clone(),
                                    worker_incarnation: rec.worker_incarnation,
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    fn is_comm_in_use(&self, key: &CommKey) -> bool {
        let Some(entry) = self.comms.get(key) else {
            return false;
        };
        self.active_jobs
            .values()
            .any(|j| j.comm_generation == entry.comm_generation && j.gpus.len() > 1)
            || self
                .preempt_rounds
                .values()
                .any(|r| r.group_generation == entry.comm_generation)
    }

    fn on_nccl_unique_id_minted(
        &mut self,
        gang_gpus: CommKey,
        comm_generation: u64,
        rank0_gpu: PhysicalGpuId,
        worker_incarnation: u64,
        unique_id_b64: String,
        cmds: &mut Vec<Command>,
    ) {
        let Some(entry) = self.comms.get_mut(&gang_gpus) else {
            self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
            return;
        };
        if entry.comm_generation != comm_generation
            || gang_gpus.rank0() != Some(&rank0_gpu)
            || entry.member_incarnations.get(&rank0_gpu).copied() != Some(worker_incarnation)
            || self
                .gpus
                .get(&rank0_gpu)
                .is_none_or(|r| !r.state.is_healthy() || r.worker_incarnation != worker_incarnation)
        {
            self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
            return;
        }
        let CommState::Initializing {
            awaiting_unique_id,
            unique_id_b64: slot,
            ..
        } = &mut entry.state
        else {
            self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
            return;
        };
        if !*awaiting_unique_id {
            self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
            return;
        }
        *awaiting_unique_id = false;
        *slot = Some(unique_id_b64.clone());

        let world_size = gang_gpus.len() as u32;
        for (rank_idx, target_gpu) in gang_gpus.as_slice().iter().enumerate() {
            let inc = entry.member_incarnations[target_gpu];
            cmds.push(Command::InitNcclComm {
                gang_gpus: gang_gpus.clone(),
                comm_generation,
                target_gpu: target_gpu.clone(),
                rank: rank_idx as u32,
                world_size,
                unique_id_b64: unique_id_b64.clone(),
                worker_incarnation: inc,
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn on_nccl_comm_ready(
        &mut self,
        at: Tick,
        gang_gpus: CommKey,
        comm_generation: u64,
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        comm_vram_bytes: u64,
        cmds: &mut Vec<Command>,
    ) {
        let valid_gpu = self
            .gpus
            .get(&gpu)
            .is_some_and(|r| r.state.is_healthy() && r.worker_incarnation == worker_incarnation);
        if !valid_gpu {
            self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
            return;
        }
        let all_ready = {
            let Some(entry) = self.comms.get_mut(&gang_gpus) else {
                self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
                return;
            };
            if entry.comm_generation != comm_generation
                || entry.member_incarnations.get(&gpu).copied() != Some(worker_incarnation)
            {
                self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
                return;
            }
            let CommState::Initializing {
                awaiting_unique_id,
                ready_ranks,
                ..
            } = &mut entry.state
            else {
                self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
                return;
            };
            if *awaiting_unique_id {
                self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
                return;
            }
            let newly_added = ready_ranks.insert(gpu.clone());
            if newly_added {
                entry.comm_vram_bytes = entry.comm_vram_bytes.max(comm_vram_bytes);
                if let Some(rec) = self.gpus.get_mut(&gpu) {
                    rec.nccl_comm_bytes = rec.nccl_comm_bytes.saturating_add(comm_vram_bytes);
                }
            }
            ready_ranks.len() == gang_gpus.len()
        };

        if all_ready {
            let pending_job = {
                let entry = self.comms.get_mut(&gang_gpus).expect("comm present");
                let pending = match &entry.state {
                    CommState::Initializing { pending_job, .. } => *pending_job,
                    _ => None,
                };
                entry.state = CommState::Ready {
                    captured_collectives_valid: true,
                };
                entry.last_used_tick = at;
                pending
            };
            if self.active_comm_init.as_ref() == Some(&gang_gpus) {
                self.active_comm_init = None;
            }
            if let Some(job_id) = pending_job {
                self.release_comm_init_reservations_for_job(job_id);
                // Dispatch the waiting gang job immediately on this exact freshly initialized set!
                if let Some(pos) = self.queue.iter().position(|j| j.job_id == job_id) {
                    let gpus_idle = gang_gpus.as_slice().iter().all(|g| {
                        self.gpus.get(g).is_some_and(GpuRecord::is_idle)
                            && !self.comm_init_reservations.contains_key(g)
                    });
                    let host_fits = self.host_budget.can_reserve(self.queue[pos].host_ram_need_bytes);
                    if gpus_idle && host_fits {
                        let spec = self.queue.remove(pos);
                        self.commit_job_dispatch(
                            at,
                            spec,
                            gang_gpus.as_slice().to_vec(),
                            comm_generation,
                            DispatchTier::Tier0Free,
                            None,
                            cmds,
                        );
                    }
                }
            }
            self.pump_pending_comm_inits(at, cmds);
            self.schedule_ready(at, cmds);
        }
    }

    fn on_nccl_comm_aborted(
        &mut self,
        at: Tick,
        gang_gpus: CommKey,
        comm_generation: u64,
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        cmds: &mut Vec<Command>,
    ) {
        let done = {
            let Some(entry) = self.comms.get_mut(&gang_gpus) else {
                self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
                return;
            };
            if entry.comm_generation != comm_generation
                || entry.member_incarnations.get(&gpu).copied() != Some(worker_incarnation)
            {
                self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
                return;
            }
            let CommState::Aborting {
                surviving_targets,
                aborted_ranks,
            } = &mut entry.state
            else {
                self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
                return;
            };
            if aborted_ranks.insert(gpu.clone()) {
                if let Some(rec) = self.gpus.get_mut(&gpu) {
                    rec.nccl_comm_bytes =
                        rec.nccl_comm_bytes.saturating_sub(entry.comm_vram_bytes);
                }
            }
            surviving_targets.iter().all(|g| aborted_ranks.contains(g))
        };
        if done {
            self.comms.remove(&gang_gpus);
            self.pump_pending_comm_inits(at, cmds);
            self.schedule_ready(at, cmds);
        }
    }

    fn pump_pending_comm_inits(&mut self, at: Tick, cmds: &mut Vec<Command>) {
        while self.active_comm_init.is_none() {
            let Some(next) = self.pending_comm_inits.pop_front() else {
                break;
            };
            // Drop stale pending init if its job left the queue or a member became unhealthy.
            let still_queued = self.queue.iter().any(|j| j.job_id == next.job_id);
            let members_healthy = next
                .key
                .as_slice()
                .iter()
                .all(|g| self.gpus.get(g).is_some_and(|r| r.state.is_healthy()));
            if !still_queued || !members_healthy {
                self.release_comm_init_reservations_for_job(next.job_id);
                continue;
            }
            if self.comm_ready_for_current_incarnations(&next.key).is_some() {
                self.release_comm_init_reservations_for_job(next.job_id);
                continue;
            }
            if self
                .comms
                .get(&next.key)
                .is_some_and(|c| matches!(c.state, CommState::Aborting { .. }))
            {
                // Still draining abort; push back and stop pumping until abort completes.
                self.pending_comm_inits.push_front(next);
                break;
            }
            self.start_comm_init(at, next.key, next.job_id, cmds);
            break;
        }
    }

    fn release_comm_init_reservations_for_job(&mut self, job_id: JobId) {
        self.comm_init_reservations.retain(|_, &mut j| j != job_id);
    }

    fn comm_ready_for_current_incarnations(&self, key: &CommKey) -> Option<u64> {
        let entry = self.comms.get(key)?;
        let CommState::Ready {
            captured_collectives_valid: true,
        } = entry.state
        else {
            return None;
        };
        let all_match = key.as_slice().iter().all(|g| {
            self.gpus.get(g).is_some_and(|r| {
                r.state.is_healthy()
                    && entry.member_incarnations.get(g).copied() == Some(r.worker_incarnation)
            })
        });
        all_match.then_some(entry.comm_generation)
    }

    // ----------------------------------------------------------------------- Worker death / fault recovery (cl-1444)

    fn on_worker_fault(
        &mut self,
        at: Tick,
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        evidence: FaultEvidence,
        cmds: &mut Vec<Command>,
    ) {
        let Some(rec) = self.gpus.get_mut(&gpu) else {
            self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
            return;
        };
        if rec.worker_incarnation != worker_incarnation {
            self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
            return;
        }
        rec.state = GpuState::Out(evidence.clone());
        rec.nccl_comm_bytes = 0;
        rec.host_ram_credit_bytes = 0;
        let dead_active = rec.active_job.take();
        let dead_t1 = rec.tier1_cotenant.take();
        let dead_t2 = rec.tier2_borrower.take();

        // 1. Immediately abort every communicator containing `gpu`, preserving ALL disjoint
        //    healthy communicators completely untouched (`cl-1444`).
        let affected_comms: Vec<CommKey> = self
            .comms
            .keys()
            .filter(|k| k.contains(&gpu))
            .cloned()
            .collect();
        for key in affected_comms {
            if self.active_comm_init.as_ref() == Some(&key) {
                self.active_comm_init = None;
            }
            if let Some(entry) = self.comms.get_mut(&key) {
                if let CommState::Initializing {
                    pending_job: Some(pj),
                    ..
                } = entry.state
                {
                    self.comm_init_reservations.retain(|_, &mut j| j != pj);
                }
                let mut surviving_targets = BTreeSet::new();
                for member in key.as_slice() {
                    if *member == gpu {
                        continue;
                    }
                    if let Some(mrec) = self.gpus.get(member) {
                        if mrec.state.is_healthy()
                            && entry.member_incarnations.get(member).copied()
                                == Some(mrec.worker_incarnation)
                        {
                            surviving_targets.insert(member.clone());
                            cmds.push(Command::AbortNcclComm {
                                gang_gpus: key.clone(),
                                comm_generation: entry.comm_generation,
                                target_gpu: member.clone(),
                                worker_incarnation: mrec.worker_incarnation,
                                reason: format!("peer_gpu_out:{gpu}"),
                            });
                        }
                    }
                }
                if surviving_targets.is_empty() {
                    self.comms.remove(&key);
                } else {
                    entry.state = CommState::Aborting {
                        surviving_targets,
                        aborted_ranks: BTreeSet::new(),
                    };
                }
            }
        }

        // Drop pending comm inits that include `gpu` so their waiting jobs can re-place.
        let mut dropped_pending = Vec::new();
        self.pending_comm_inits.retain(|p| {
            if p.key.contains(&gpu) {
                dropped_pending.push(p.job_id);
                false
            } else {
                true
            }
        });
        for jid in dropped_pending {
            self.release_comm_init_reservations_for_job(jid);
        }
        self.comm_init_reservations.remove(&gpu);

        // 2. Abort any in-flight Tier 2 preempt round involving `gpu` (NEVER advance a survivor alone!).
        let affected_rounds: Vec<JobId> = self
            .preempt_rounds
            .iter()
            .filter_map(|(&vid, r)| {
                (r.gang_gpus.contains(&gpu) || r.lending_gpu == gpu).then_some(vid)
            })
            .collect();
        for vid in affected_rounds {
            if let Some(round) = self.preempt_rounds.remove(&vid) {
                cmds.push(Command::CommitRoundOutcome {
                    job_id: vid,
                    attempt_id: round.victim_attempt,
                    pause_epoch: round.pause_epoch,
                    outcome: CommittedRoundOutcome::Cancelled,
                });
                self.committed_rounds
                    .insert((vid, round.pause_epoch), CommittedRoundOutcome::Cancelled);
                if let PreemptPhase::BorrowerActive { borrower_job, .. } = round.phase {
                    if let Some(borrower) = self.active_jobs.get_mut(&borrower_job) {
                        borrower.borrowed_from_victim = None;
                    }
                }
            }
        }

        // 3. Fail every active job that touched `gpu`, cancelling surviving sibling ranks cleanly.
        let mut affected_jobs = BTreeSet::new();
        for maybe_jid in [dead_active, dead_t1, dead_t2].into_iter().flatten() {
            affected_jobs.insert(maybe_jid);
        }
        for (&jid, job) in &self.active_jobs {
            if job.gpus.contains(&gpu) {
                affected_jobs.insert(jid);
            }
        }
        for jid in affected_jobs {
            if let Some(job) = self.active_jobs.remove(&jid) {
                self.finished_ranks.remove(&jid);
                self.release_job_resources(&job);
                for peer in &job.gpus {
                    if *peer == gpu {
                        continue;
                    }
                    if let Some(&inc) = job.worker_incarnations.get(peer) {
                        if self
                            .gpus
                            .get(peer)
                            .is_some_and(|r| r.state.is_healthy() && r.worker_incarnation == inc)
                        {
                            cmds.push(Command::CancelWorkerJob {
                                job_id: jid,
                                attempt_id: job.attempt_id,
                                target_gpu: peer.clone(),
                                worker_incarnation: inc,
                            });
                        }
                    }
                }
                cmds.push(Command::FailJob {
                    job_id: jid,
                    scope_id: job.spec.scope_id,
                    code: "worker_fault".into(),
                    reason: format!("GPU {gpu} out of service: {evidence:?}"),
                });
            }
        }

        // 4. Request fresh worker incarnation spawn if auto-recovery is enabled.
        if self.config.auto_respawn_workers {
            cmds.push(Command::SpawnWorker {
                gpu,
                next_incarnation: worker_incarnation.saturating_add(1),
            });
        }

        self.pump_pending_comm_inits(at, cmds);
        self.schedule_ready(at, cmds);
    }

    // ----------------------------------------------------------------------- 8-Step Cross-Process Gang Preemption (cl-1445)

    fn on_gang_step_stopped(
        &mut self,
        at: Tick,
        stamp: GangControlStamp,
        gpu: PhysicalGpuId,
        step_idx: u64,
        collectives_drained: bool,
        cmds: &mut Vec<Command>,
    ) {
        let Some(round) = self.preempt_rounds.get_mut(&stamp.job_id) else {
            self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
            return;
        };
        if !round.matches_stamp(&gpu, &stamp) || !collectives_drained {
            self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
            return;
        }
        let PreemptPhase::SuspendingRanks {
            stopped_ranks,
            agreed_step_idx,
        } = &mut round.phase
        else {
            self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
            return;
        };

        if let Some(prev) = *agreed_step_idx {
            if prev != step_idx {
                // Step skew across gang ranks! Abort the round and fail the victim safely.
                let victim_id = stamp.job_id;
                self.abort_victim_round_without_resume(
                    at,
                    victim_id,
                    format!("gang step skew: expected {prev}, got {step_idx} on {gpu}"),
                    cmds,
                );
                return;
            }
        } else {
            *agreed_step_idx = Some(step_idx);
        }
        stopped_ranks.insert(gpu, step_idx);

        if stopped_ranks.len() < round.gang_gpus.len() {
            return;
        }

        // ALL ranks confirmed the exact same `step_idx` and drained collectives!
        let agreed = agreed_step_idx.unwrap_or(step_idx);
        let borrower_still_waiting = round
            .pending_borrower
            .is_some_and(|bid| self.queue.iter().any(|j| j.job_id == bid))
            || self.queue.iter().any(|j| j.priority.is_interactive() && j.width == 1);

        if !borrower_still_waiting {
            // Borrower cancelled/withdrawn before Step 3: skip unmap & resume all ranks immediately!
            let round = self.preempt_rounds.get_mut(&stamp.job_id).expect("round");
            round.committed_outcome = Some(CommittedRoundOutcome::Resumed);
            round.phase = PreemptPhase::ResumingRanks {
                step_idx: agreed,
                resumed_ranks: BTreeSet::new(),
            };
            cmds.push(Command::CommitRoundOutcome {
                job_id: round.victim_job,
                attempt_id: round.victim_attempt,
                pause_epoch: round.pause_epoch,
                outcome: CommittedRoundOutcome::Resumed,
            });
            self.committed_rounds
                .insert((round.victim_job, round.pause_epoch), CommittedRoundOutcome::Resumed);
            for g in &round.gang_gpus {
                if let Some(st) = round.stamp_for(g) {
                    cmds.push(Command::ResumeGang {
                        stamp: st,
                        target_gpu: g.clone(),
                        step_idx: agreed,
                    });
                }
            }
            return;
        }

        // Step 3: ONLY `lending_gpu` unmaps VMM weights + trims non-registered scratch!
        let lending_gpu = round.lending_gpu.clone();
        let lender_stamp = round.stamp_for(&lending_gpu).expect("lender in gang");
        round.phase = PreemptPhase::AwaitingLenderYield { step_idx: agreed };
        cmds.push(Command::YieldLenderVram {
            stamp: lender_stamp,
            lending_gpu,
            step_idx: agreed,
        });
    }

    fn on_ack_not_yieldable(
        &mut self,
        at: Tick,
        stamp: GangControlStamp,
        gpu: PhysicalGpuId,
        _reason: String,
        eta_ms: u64,
        cmds: &mut Vec<Command>,
    ) {
        let valid = self
            .preempt_rounds
            .get(&stamp.job_id)
            .is_some_and(|r| r.matches_stamp(&gpu, &stamp));
        if !valid {
            self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
            return;
        }
        let Some(round) = self.preempt_rounds.remove(&stamp.job_id) else {
            return;
        };
        let until = at.saturating_add_ms(eta_ms.max(1));
        for g in &round.gang_gpus {
            if let Some(rec) = self.gpus.get_mut(g) {
                rec.not_yieldable_until = rec.not_yieldable_until.max(until);
            }
        }
        // Release ALL ranks in the gang so neither already-paused ranks nor in-flight pausing
        // ranks can ever stay stranded at the barrier when one rank replies `AckNotYieldable`.
        if let PreemptPhase::SuspendingRanks {
            agreed_step_idx, ..
        } = &round.phase
        {
            let step = agreed_step_idx.unwrap_or(0);
            cmds.push(Command::CommitRoundOutcome {
                job_id: round.victim_job,
                attempt_id: round.victim_attempt,
                pause_epoch: round.pause_epoch,
                outcome: CommittedRoundOutcome::Resumed,
            });
            self.committed_rounds
                .insert((round.victim_job, round.pause_epoch), CommittedRoundOutcome::Resumed);
            for member_gpu in &round.gang_gpus {
                if let Some(st) = round.stamp_for(member_gpu) {
                    cmds.push(Command::ResumeGang {
                        stamp: st,
                        target_gpu: member_gpu.clone(),
                        step_idx: step,
                    });
                }
            }
        }
        // Try another eligible GPU/victim immediately (zero 15s watchdog thrash!).
        self.schedule_ready(at, cmds);
    }

    fn on_ack_yielded(
        &mut self,
        at: Tick,
        stamp: GangControlStamp,
        gpu: PhysicalGpuId,
        freed_vram_bytes: u64,
        post_reclaim_free_bytes: u64,
        cmds: &mut Vec<Command>,
    ) {
        let (step_idx, lending_gpu, victim_restoration_reserve) = {
            let Some(round) = self.preempt_rounds.get(&stamp.job_id) else {
                self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
                return;
            };
            if !round.matches_stamp(&gpu, &stamp) || round.lending_gpu != gpu {
                self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
                return;
            }
            let PreemptPhase::AwaitingLenderYield { step_idx } = round.phase else {
                self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
                return;
            };
            let reserve = self
                .active_jobs
                .get(&round.victim_job)
                .map_or(0, |j| j.spec.restoration_reserve_bytes);
            (step_idx, round.lending_gpu.clone(), reserve)
        };

        // Record fresh post-reclaim free reading on `lending_gpu` (NEVER add `freed_vram_bytes`
        // to `post_reclaim_free_bytes` — that double-counts VRAM, `cl-1445`!).
        let effective_free = if let Some(rec) = self.gpus.get_mut(&lending_gpu) {
            rec.nvml_free_bytes = post_reclaim_free_bytes;
            post_reclaim_free_bytes.min(rec.effective_capacity_bytes())
        } else {
            0
        };

        // Step 4: Verify fresh per-device grant for the interactive borrower!
        let outcome = self.try_admit_borrower_on_yielded_lender(
            at,
            stamp.job_id,
            &lending_gpu,
            step_idx,
            freed_vram_bytes,
            effective_free,
            victim_restoration_reserve,
            cmds,
        );

        match outcome {
            BorrowerAdmitOutcome::Admitted => {}
            BorrowerAdmitOutcome::InsufficientBudget => {
                // Prevent immediate spin-loop re-preempting the same zero-reclaimable victim at `at`.
                if let Some(rec) = self.gpus.get_mut(&lending_gpu) {
                    rec.not_yieldable_until = rec.not_yieldable_until.max(at.saturating_add_ms(5_000));
                }
                self.begin_lender_restore(stamp.job_id, step_idx, cmds);
            }
            BorrowerAdmitOutcome::NoBorrowerOrFairnessBlocked => {
                // Borrower cancelled or fairness blocked: go straight to Step 6 (`RestoreLender`)!
                self.begin_lender_restore(stamp.job_id, step_idx, cmds);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_admit_borrower_on_yielded_lender(
        &mut self,
        at: Tick,
        victim_job: JobId,
        lending_gpu: &PhysicalGpuId,
        step_idx: u64,
        freed_vram_bytes: u64,
        effective_post_reclaim_free: u64,
        victim_restoration_reserve: u64,
        cmds: &mut Vec<Command>,
    ) -> BorrowerAdmitOutcome {
        // Enforce interactive overtake fairness cap before coalescing/admitting!
        if self.interactive_overtake_blocked(at) {
            return BorrowerAdmitOutcome::NoBorrowerOrFairnessBlocked;
        }
        let preferred_borrower = self
            .preempt_rounds
            .get(&victim_job)
            .and_then(|r| r.pending_borrower);

        let candidate_pos = preferred_borrower
            .and_then(|bid| self.queue.iter().position(|j| j.job_id == bid))
            .or_else(|| {
                self.queue
                    .iter()
                    .position(|j| j.priority.is_interactive() && j.width == 1)
            });
        let Some(pos) = candidate_pos else {
            return BorrowerAdmitOutcome::NoBorrowerOrFairnessBlocked;
        };

        let borrower = &self.queue[pos];
        let required_vram = borrower
            .vram_need_bytes
            .saturating_add(borrower.kv_growth_bytes)
            .saturating_add(borrower.upcoming_decode_reserve_bytes)
            .saturating_add(victim_restoration_reserve);

        // Fresh per-device grant: strictly compare `effective_post_reclaim_free` (never
        // `post_reclaim_free + freed_vram_bytes`!) + shared host RAM budget!
        if effective_post_reclaim_free < required_vram {
            return BorrowerAdmitOutcome::InsufficientBudget;
        }
        if !self.host_budget.can_reserve(borrower.host_ram_need_bytes) {
            return BorrowerAdmitOutcome::InsufficientBudget;
        }

        let spec = self.queue.remove(pos);
        let borrower_id = spec.job_id;
        if let Some(round) = self.preempt_rounds.get_mut(&victim_job) {
            round.pending_borrower = None;
            round.phase = PreemptPhase::BorrowerActive {
                step_idx,
                borrower_job: borrower_id,
                freed_vram_bytes,
                post_reclaim_free_bytes: effective_post_reclaim_free,
            };
        }
        self.commit_job_dispatch(
            at,
            spec,
            vec![lending_gpu.clone()],
            0,
            DispatchTier::Tier2SuspendLease,
            Some(victim_job),
            cmds,
        );
        BorrowerAdmitOutcome::Admitted
    }

    fn on_tier2_borrower_drained(
        &mut self,
        at: Tick,
        victim_job: JobId,
        borrower_id: JobId,
        cmds: &mut Vec<Command>,
    ) {
        let info = self.preempt_rounds.get(&victim_job).and_then(|r| {
            match r.phase {
                PreemptPhase::BorrowerActive {
                    step_idx,
                    borrower_job,
                    freed_vram_bytes,
                    post_reclaim_free_bytes,
                } if borrower_job == borrower_id => Some((
                    step_idx,
                    r.lending_gpu.clone(),
                    freed_vram_bytes,
                    post_reclaim_free_bytes,
                )),
                _ => None,
            }
        });
        let Some((step_idx, lending_gpu, freed_vram_bytes, post_reclaim_free_bytes)) = info else {
            return;
        };
        let victim_restoration_reserve = self
            .active_jobs
            .get(&victim_job)
            .map_or(0, |j| j.spec.restoration_reserve_bytes);

        // Coalesce another waiting interactive job inside the SAME suspend window if fairness &
        // fresh VRAM/host grant allow; otherwise immediately begin Step 6 (`RestoreLender`)!
        let outcome = self.try_admit_borrower_on_yielded_lender(
            at,
            victim_job,
            &lending_gpu,
            step_idx,
            freed_vram_bytes,
            post_reclaim_free_bytes,
            victim_restoration_reserve,
            cmds,
        );
        if outcome != BorrowerAdmitOutcome::Admitted {
            self.begin_lender_restore(victim_job, step_idx, cmds);
        }
    }

    fn on_pending_borrower_cancelled(
        &mut self,
        _at: Tick,
        victim_job: JobId,
        cancelled_borrower: JobId,
        cmds: &mut Vec<Command>,
    ) {
        let Some(round) = self.preempt_rounds.get_mut(&victim_job) else {
            return;
        };
        if round.pending_borrower == Some(cancelled_borrower) {
            round.pending_borrower = self
                .queue
                .iter()
                .find(|j| j.priority.is_interactive() && j.width == 1)
                .map(|j| j.job_id);
        }
        // If still awaiting Step 2 and all ranks haven't stopped yet, let Step 2 finish and
        // immediately resume when they stop (or if already stopped, resume now).
        let all_stopped = match &round.phase {
            PreemptPhase::SuspendingRanks {
                stopped_ranks,
                agreed_step_idx,
            } if stopped_ranks.len() == round.gang_gpus.len() && round.pending_borrower.is_none() => {
                Some(agreed_step_idx.unwrap_or(0))
            }
            _ => None,
        };
        if let Some(step_idx) = all_stopped {
            round.committed_outcome = Some(CommittedRoundOutcome::Resumed);
            round.phase = PreemptPhase::ResumingRanks {
                step_idx,
                resumed_ranks: BTreeSet::new(),
            };
            cmds.push(Command::CommitRoundOutcome {
                job_id: round.victim_job,
                attempt_id: round.victim_attempt,
                pause_epoch: round.pause_epoch,
                outcome: CommittedRoundOutcome::Resumed,
            });
            self.committed_rounds
                .insert((round.victim_job, round.pause_epoch), CommittedRoundOutcome::Resumed);
            for g in &round.gang_gpus {
                if let Some(st) = round.stamp_for(g) {
                    cmds.push(Command::ResumeGang {
                        stamp: st,
                        target_gpu: g.clone(),
                        step_idx,
                    });
                }
            }
        }
    }

    fn begin_lender_restore(&mut self, victim_job: JobId, step_idx: u64, cmds: &mut Vec<Command>) {
        let host_credit = self
            .active_jobs
            .get(&victim_job)
            .map_or(0, |j| j.spec.host_ram_need_bytes / (j.gpus.len().max(1) as u64));
        let Some(round) = self.preempt_rounds.get_mut(&victim_job) else {
            return;
        };
        let lending_gpu = round.lending_gpu.clone();
        let Some(lender_stamp) = round.stamp_for(&lending_gpu) else {
            return;
        };
        round.phase = PreemptPhase::RestoringLender { step_idx };
        cmds.push(Command::RestoreLender {
            stamp: lender_stamp,
            lending_gpu,
            host_ram_credit_bytes: host_credit,
        });
    }

    fn on_lender_restored(
        &mut self,
        at: Tick,
        stamp: GangControlStamp,
        gpu: PhysicalGpuId,
        ok: bool,
        registration_valid: bool,
        error: Option<String>,
        cmds: &mut Vec<Command>,
    ) {
        let step_idx = {
            let Some(round) = self.preempt_rounds.get(&stamp.job_id) else {
                self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
                return;
            };
            if !round.matches_stamp(&gpu, &stamp) || round.lending_gpu != gpu {
                self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
                return;
            }
            let PreemptPhase::RestoringLender { step_idx } = round.phase else {
                self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
                return;
            };
            step_idx
        };

        // Failed restoration OR invalid NCCL registration (`cl-1445`, `var-047`):
        // NEVER emit `Command::ResumeGang` to ANY peer rank! Abort cleanly.
        if !ok || !registration_valid {
            let detail = error.unwrap_or_else(|| {
                if !registration_valid {
                    "NCCL buffer registration invalid after lender restore".into()
                } else {
                    "lender VMM restoration failed".into()
                }
            });
            self.abort_victim_round_without_resume(at, stamp.job_id, detail, cmds);
            return;
        }

        // Step 7: Commit durable `Resumed` outcome BEFORE broadcasting `ResumeGang` to EVERY rank!
        let round = self.preempt_rounds.get_mut(&stamp.job_id).expect("round");
        round.committed_outcome = Some(CommittedRoundOutcome::Resumed);
        round.phase = PreemptPhase::ResumingRanks {
            step_idx,
            resumed_ranks: BTreeSet::new(),
        };
        cmds.push(Command::CommitRoundOutcome {
            job_id: round.victim_job,
            attempt_id: round.victim_attempt,
            pause_epoch: round.pause_epoch,
            outcome: CommittedRoundOutcome::Resumed,
        });
        self.committed_rounds
            .insert((round.victim_job, round.pause_epoch), CommittedRoundOutcome::Resumed);
        for g in &round.gang_gpus {
            if let Some(st) = round.stamp_for(g) {
                cmds.push(Command::ResumeGang {
                    stamp: st,
                    target_gpu: g.clone(),
                    step_idx,
                });
            }
        }
    }

    fn on_gang_resumed(
        &mut self,
        at: Tick,
        stamp: GangControlStamp,
        gpu: PhysicalGpuId,
        _step_idx: u64,
        cmds: &mut Vec<Command>,
    ) {
        let done = {
            let Some(round) = self.preempt_rounds.get_mut(&stamp.job_id) else {
                self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
                return;
            };
            if !round.matches_stamp(&gpu, &stamp) {
                self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
                return;
            }
            let PreemptPhase::ResumingRanks { resumed_ranks, .. } = &mut round.phase else {
                self.stale_events_rejected = self.stale_events_rejected.saturating_add(1);
                return;
            };
            resumed_ranks.insert(gpu);
            resumed_ranks.len() == round.gang_gpus.len()
        };
        if done {
            self.preempt_rounds.remove(&stamp.job_id);
            self.schedule_ready(at, cmds);
        }
    }

    /// Abort a victim gang whose lender failed restoration (or had step skew) WITHOUT EVER
    /// sending `Command::ResumeGang` to any peer rank (`cl-1445`).
    fn abort_victim_round_without_resume(
        &mut self,
        at: Tick,
        victim_job: JobId,
        detail: String,
        cmds: &mut Vec<Command>,
    ) {
        let Some(round) = self.preempt_rounds.remove(&victim_job) else {
            return;
        };
        cmds.push(Command::CommitRoundOutcome {
            job_id: victim_job,
            attempt_id: round.victim_attempt,
            pause_epoch: round.pause_epoch,
            outcome: CommittedRoundOutcome::Cancelled,
        });
        self.committed_rounds
            .insert((victim_job, round.pause_epoch), CommittedRoundOutcome::Cancelled);

        // Invalidate & abort the gang communicator if multi-GPU.
        if round.gang_gpus.len() > 1 {
            let key = CommKey::new(round.gang_gpus.clone());
            if let Some(entry) = self.comms.get_mut(&key) {
                if entry.comm_generation == round.group_generation {
                    let mut surviving = BTreeSet::new();
                    for g in key.as_slice() {
                        if let Some(rec) = self.gpus.get(g) {
                            if rec.state.is_healthy()
                                && entry.member_incarnations.get(g).copied()
                                    == Some(rec.worker_incarnation)
                            {
                                surviving.insert(g.clone());
                                cmds.push(Command::AbortNcclComm {
                                    gang_gpus: key.clone(),
                                    comm_generation: entry.comm_generation,
                                    target_gpu: g.clone(),
                                    worker_incarnation: rec.worker_incarnation,
                                    reason: detail.clone(),
                                });
                            }
                        }
                    }
                    if surviving.is_empty() {
                        self.comms.remove(&key);
                    } else {
                        entry.state = CommState::Aborting {
                            surviving_targets: surviving,
                            aborted_ranks: BTreeSet::new(),
                        };
                    }
                }
            }
        }

        if let Some(job) = self.active_jobs.remove(&victim_job) {
            self.finished_ranks.remove(&victim_job);
            self.release_job_resources(&job);
            for g in &job.gpus {
                if let Some(&inc) = job.worker_incarnations.get(g) {
                    if self
                        .gpus
                        .get(g)
                        .is_some_and(|r| r.state.is_healthy() && r.worker_incarnation == inc)
                    {
                        cmds.push(Command::CancelWorkerJob {
                            job_id: victim_job,
                            attempt_id: job.attempt_id,
                            target_gpu: g.clone(),
                            worker_incarnation: inc,
                        });
                    }
                }
            }
            cmds.push(Command::FailJob {
                job_id: victim_job,
                scope_id: job.spec.scope_id,
                code: "restore_failed".into(),
                reason: detail,
            });
        }

        self.pump_pending_comm_inits(at, cmds);
        self.schedule_ready(at, cmds);
    }

    // ----------------------------------------------------------------------- Unified Priority-Fair Dispatch & Preemption

    fn has_waiting_non_interactive(&self) -> bool {
        self.queue.iter().any(|j| !j.priority.is_interactive())
    }

    fn interactive_overtake_blocked(&self, at: Tick) -> bool {
        if !self.has_waiting_non_interactive() {
            return false;
        }
        if self.interactive_consecutive >= self.config.max_interactive_consecutive {
            return true;
        }
        self.queue.iter().any(|j| {
            !j.priority.is_interactive()
                && at.saturating_sub_ms(j.enqueued_at) >= self.config.background_starve_age_ms
        })
    }

    fn is_starved(&self, job: &JobSpec, at: Tick) -> bool {
        let skips = self.skips.get(&job.job_id).copied().unwrap_or(0);
        skips >= self.config.max_starve_skips
            || at.saturating_sub_ms(job.enqueued_at) >= self.config.max_starve_age_ms
    }

    fn available_idle_gpus(&self) -> Vec<PhysicalGpuId> {
        self.gpus
            .values()
            .filter(|r| r.is_idle() && !self.comm_init_reservations.contains_key(&r.gpu))
            .map(|r| r.gpu.clone())
            .collect()
    }

    /// Main deterministic scheduling loop: picks ONE job at a time and re-evaluates fairness
    /// after EVERY committed start (`cl-1445`: at 3 prior overtakes + 2 free slots, committing
    /// the 4th interactive start leaves slot 2 strictly for background work!).
    fn schedule_ready(&mut self, at: Tick, cmds: &mut Vec<Command>) {
        loop {
            let Some(action) = self.select_next_action(at) else {
                break;
            };
            match action {
                NextAction::Dispatch {
                    queue_pos,
                    gpus,
                    comm_generation,
                    tier,
                } => {
                    let spec = self.queue.remove(queue_pos);
                    self.commit_job_dispatch(at, spec, gpus, comm_generation, tier, None, cmds);
                }
                NextAction::InitComm { queue_pos, key } => {
                    let job_id = self.queue[queue_pos].job_id;
                    for g in key.as_slice() {
                        self.comm_init_reservations.insert(g.clone(), job_id);
                    }
                    if self.active_comm_init.is_none() {
                        self.start_comm_init(at, key, job_id, cmds);
                    } else if !self.pending_comm_inits.iter().any(|p| p.job_id == job_id) {
                        self.pending_comm_inits.push_back(PendingCommInit {
                            key,
                            job_id,
                            requested_at: at,
                        });
                    }
                    // Continue loop so disjoint idle GPUs can still dispatch independent jobs!
                }
                NextAction::StartTier2Preempt {
                    borrower_job,
                    victim_job,
                    lending_gpu,
                } => {
                    self.start_tier2_preemption(borrower_job, victim_job, lending_gpu, cmds);
                    break;
                }
            }
        }
    }

    fn select_next_action(&self, at: Tick) -> Option<NextAction> {
        if self.queue.is_empty() {
            return None;
        }
        let idle = self.available_idle_gpus();
        let interactive_blocked = self.interactive_overtake_blocked(at);

        // 0. Child calls of active parents ALWAYS run first to prevent orchestrator deadlock (`cl-1443`).
        for (pos, job) in self.queue.iter().enumerate() {
            if job
                .parent_job_id
                .is_some_and(|pid| self.active_jobs.contains_key(&pid))
            {
                if let Some(act) = self.try_place_on_idle(pos, job, &idle) {
                    return Some(act);
                }
            }
        }

        // 1. Fairness floor: if interactive overtake cap or background starve age hit, dispatch
        //    waiting non-interactive work strictly before any interactive job (`cl-1445`).
        if interactive_blocked {
            if let Some(act) = self.select_non_interactive_action(at, &idle) {
                return Some(act);
            }
            // Only if NO non-interactive job can fit on current idle GPUs do we stop (never let
            // interactive jump past a waiting background job that already owns the fairness slot!).
            return None;
        }

        // 2. Interactive priority: Tier 0 (free GPU, preferring warm & highest ordinal N-1) ->
        //    Tier 1 (0 ms in-process co-residency on 1-GPU non-peak render) ->
        //    Tier 2 (8-step cross-process gang preemption).
        let interactive_positions: Vec<usize> = self
            .queue
            .iter()
            .enumerate()
            .filter_map(|(pos, j)| j.priority.is_interactive().then_some(pos))
            .collect();

        // Pass 2a: Tier 0 free GPU(s) for interactive jobs.
        for &pos in &interactive_positions {
            let job = &self.queue[pos];
            if let Some(act) = self.try_place_on_idle(pos, job, &idle) {
                return Some(act);
            }
        }

        // Pass 2b: Tier 1 co-residency (0 ms pause) for 1-GPU interactive jobs when no free GPU fits.
        for &pos in &interactive_positions {
            let job = &self.queue[pos];
            if job.width == 1 && job.tier1_eligible {
                if let Some(gpu) = self.find_tier1_gpu(job) {
                    return Some(NextAction::Dispatch {
                        queue_pos: pos,
                        gpus: vec![gpu],
                        comm_generation: 0,
                        tier: DispatchTier::Tier1CoResident,
                    });
                }
            }
        }

        // Pass 2c: Tier 2 targeted single-rank gang preemption when no Tier 0/1 slot exists.
        if self.preempt_rounds.is_empty() {
            for &pos in &interactive_positions {
                let job = &self.queue[pos];
                if job.width == 1 && job.tier1_eligible {
                    if let Some((victim_job, lending_gpu)) = self.find_tier2_victim(at, job) {
                        return Some(NextAction::StartTier2Preempt {
                            borrower_job: job.job_id,
                            victim_job,
                            lending_gpu,
                        });
                    }
                }
            }
        }

        // 3. Normal & Background jobs (starvation-bounded warm coalescing + gang barrier).
        self.select_non_interactive_action(at, &idle)
    }

    fn select_non_interactive_action(
        &self,
        at: Tick,
        idle: &[PhysicalGpuId],
    ) -> Option<NextAction> {
        if idle.is_empty() {
            return None;
        }
        // Separate Normal vs Background (Normal strictly precedes Background unless Background is starved).
        let eligible_positions: Vec<usize> = self
            .queue
            .iter()
            .enumerate()
            .filter_map(|(pos, j)| {
                (!j.priority.is_interactive() && !self.job_already_waiting_comm_init(j.job_id))
                    .then_some(pos)
            })
            .collect();
        if eligible_positions.is_empty() {
            return None;
        }

        // 3a. Starved jobs first (skips >= max_starve_skips or age >= max_starve_age_ms).
        for &pos in &eligible_positions {
            let job = &self.queue[pos];
            if self.is_starved(job, at) {
                if let Some(act) = self.try_place_on_idle(pos, job, idle) {
                    return Some(act);
                }
                // Gang drain barrier: head-of-line starved multi-GPU gang blocks lower jobs from
                // stealing its needed GPUs when enough healthy GPUs exist on the machine.
                if job.width > 1 && self.healthy_gpu_count() >= job.width {
                    return None;
                }
            }
        }

        // 3b. Highest non-interactive priority tier first (`Normal` before `Background`).
        let top_prio = eligible_positions
            .iter()
            .map(|&pos| self.queue[pos].priority)
            .max()?;
        let tier_positions: Vec<usize> = eligible_positions
            .into_iter()
            .filter(|&pos| self.queue[pos].priority == top_prio)
            .collect();

        // Check if head-of-line in this tier is a multi-GPU gang needing more idle GPUs (drain barrier).
        let head_job = &self.queue[tier_positions[0]];
        if head_job.width > 1
            && head_job.width > idle.len()
            && self.healthy_gpu_count() >= head_job.width
        {
            return None;
        }

        // 3c. Warm-affinity matching bounded by `max_coalesce_batch`.
        let has_multiple_models = {
            let mut models = BTreeSet::new();
            for &pos in &tier_positions {
                models.insert(self.queue[pos].model_key.as_str());
            }
            models.len() > 1
        };
        for &pos in &tier_positions {
            let job = &self.queue[pos];
            let served = self
                .per_model_served
                .get(&job.model_key)
                .copied()
                .unwrap_or(0);
            let within_cap = !has_multiple_models || served < self.config.max_coalesce_batch;
            let warm_on_idle = idle
                .iter()
                .any(|g| self.gpus[g].resident_vram_models.contains(&job.model_key));
            if within_cap && warm_on_idle {
                if let Some(act) = self.try_place_on_idle(pos, job, idle) {
                    return Some(act);
                }
            }
        }

        // 3d. Work-conserving fallback in FIFO arrival order.
        for &pos in &tier_positions {
            let job = &self.queue[pos];
            if let Some(act) = self.try_place_on_idle(pos, job, idle) {
                return Some(act);
            }
        }
        None
    }

    fn job_already_waiting_comm_init(&self, job_id: JobId) -> bool {
        self.comm_init_reservations.values().any(|&j| j == job_id)
    }

    fn healthy_gpu_count(&self) -> usize {
        self.gpus.values().filter(|r| r.state.is_healthy()).count()
    }

    fn try_place_on_idle(
        &self,
        queue_pos: usize,
        job: &JobSpec,
        idle: &[PhysicalGpuId],
    ) -> Option<NextAction> {
        if job.width == 0 || idle.len() < job.width {
            return None;
        }
        if !self.host_budget.can_reserve(job.host_ram_need_bytes) {
            return None;
        }

        // Filter idle GPUs that satisfy this job's VRAM budget (after debiting live NCCL comms!).
        let fitting: Vec<PhysicalGpuId> = idle
            .iter()
            .filter(|g| {
                let rec = &self.gpus[*g];
                rec.effective_capacity_bytes() >= job.vram_need_bytes
            })
            .cloned()
            .collect();
        if fitting.len() < job.width {
            return None;
        }

        if job.width == 1 {
            // Tier 0 preference (`cl-1443`): (vram_warm, ram_warm, !other_vram_warm, highest_ordinal)
            // Naturally keeps interactive LLMs on GPU N-1!
            let chosen = fitting
                .into_iter()
                .max_by_key(|g| {
                    let rec = &self.gpus[g];
                    let vram_warm = rec.resident_vram_models.contains(&job.model_key);
                    let ram_warm = rec.resident_ram_models.contains(&job.model_key);
                    let no_other_vram_warm = rec
                        .resident_vram_models
                        .iter()
                        .all(|m| m == &job.model_key);
                    (vram_warm, ram_warm, no_other_vram_warm, rec.local_ordinal)
                })?;
            return Some(NextAction::Dispatch {
                queue_pos,
                gpus: vec![chosen],
                comm_generation: 0,
                tier: DispatchTier::Tier0Free,
            });
        }

        // Multi-GPU arbitrary rank-set placement (`cl-1444`, D2):
        // Select the exact `job.width` subset maximizing:
        // (1) already-ready cached communicator, (2) topology interconnect score, (3) warm model hits,
        // (4) contiguous ordinals tie-break. Supports `[1,2]` when `0` & `3` are busy AND 7 of 8 GPUs!
        let chosen_set = self.choose_best_gang_subset(&fitting, job.width, &job.model_key)?;
        let key = CommKey::new(chosen_set);

        // If communicator is currently aborting for this exact key, wait for abort completion.
        if self
            .comms
            .get(&key)
            .is_some_and(|c| matches!(c.state, CommState::Aborting { .. }))
        {
            return None;
        }

        if let Some(comm_gen) = self.comm_ready_for_current_incarnations(&key) {
            Some(NextAction::Dispatch {
                queue_pos,
                gpus: key.0,
                comm_generation: comm_gen,
                tier: DispatchTier::Tier0Free,
            })
        } else {
            Some(NextAction::InitComm { queue_pos, key })
        }
    }

    fn choose_best_gang_subset(
        &self,
        candidates: &[PhysicalGpuId],
        width: usize,
        model_key: &str,
    ) -> Option<Vec<PhysicalGpuId>> {
        if candidates.len() < width || width == 0 {
            return None;
        }
        if candidates.len() == width {
            return Some(CommKey::new(candidates.to_vec()).0);
        }

        // Enumerate exact subsets (node GPU count N <= 16; fast & 100% exact for arbitrary sets
        // including `[1, 2]` and 7-of-8!).
        let mut best: Option<((bool, (u64, u64), usize, std::cmp::Reverse<u32>), Vec<PhysicalGpuId>)> = None;
        let mut cur = Vec::with_capacity(width);

        fn dfs(
            core: &Core,
            candidates: &[PhysicalGpuId],
            start: usize,
            width: usize,
            model_key: &str,
            cur: &mut Vec<PhysicalGpuId>,
            best: &mut Option<((bool, (u64, u64), usize, std::cmp::Reverse<u32>), Vec<PhysicalGpuId>)>,
        ) {
            if cur.len() == width {
                let key = CommKey::new(cur.clone());
                if core
                    .comms
                    .get(&key)
                    .is_some_and(|c| matches!(c.state, CommState::Aborting { .. }))
                {
                    return;
                }
                let comm_hot = core.comm_ready_for_current_incarnations(&key).is_some();
                let topo_score = core.topology.group_score(key.as_slice());
                let warm_hits = key
                    .as_slice()
                    .iter()
                    .filter(|g| core.gpus[*g].resident_vram_models.contains(model_key))
                    .count();
                let ordinals: Vec<u32> = key
                    .as_slice()
                    .iter()
                    .map(|g| core.gpus[g].local_ordinal)
                    .collect();
                let span = ordinals
                    .iter()
                    .max()
                    .copied()
                    .unwrap_or(0)
                    .saturating_sub(ordinals.iter().min().copied().unwrap_or(0));
                let score = (comm_hot, topo_score, warm_hits, std::cmp::Reverse(span));
                if best.as_ref().is_none_or(|(b_score, _)| score > *b_score) {
                    *best = Some((score, key.0));
                }
                return;
            }
            let remaining_needed = width - cur.len();
            if candidates.len() - start < remaining_needed {
                return;
            }
            for i in start..=(candidates.len() - remaining_needed) {
                cur.push(candidates[i].clone());
                dfs(core, candidates, i + 1, width, model_key, cur, best);
                cur.pop();
            }
        }

        dfs(self, candidates, 0, width, model_key, &mut cur, &mut best);
        best.map(|(_, gpus)| gpus)
    }

    fn find_tier1_gpu(&self, job: &JobSpec) -> Option<PhysicalGpuId> {
        if !self.host_budget.can_reserve(job.host_ram_need_bytes) {
            return None;
        }
        let required = job
            .vram_need_bytes
            .saturating_add(job.kv_growth_bytes)
            .saturating_add(job.upcoming_decode_reserve_bytes)
            .saturating_add(self.config.tier1_safety_margin_bytes);

        self.gpus
            .values()
            .filter(|rec| {
                if !rec.state.is_healthy()
                    || rec.tier1_cotenant.is_some()
                    || rec.tier2_borrower.is_some()
                    || self.comm_init_reservations.contains_key(&rec.gpu)
                {
                    return false;
                }
                let Some(active_id) = rec.active_job else {
                    return false;
                };
                let Some(active) = self.active_jobs.get(&active_id) else {
                    return false;
                };
                // Strictly 1-GPU non-peak renders ONLY (never multi-GPU gang, never PeakDecode!).
                active.gpus.len() == 1
                    && !active.phase.is_peak()
                    && !active.spec.priority.is_interactive()
                    && !self.preempt_rounds.contains_key(&active_id)
                    && rec.tier1_available_bytes() >= required
            })
            .max_by_key(|rec| {
                (
                    rec.resident_vram_models.contains(&job.model_key),
                    rec.resident_ram_models.contains(&job.model_key),
                    rec.tier1_available_bytes(),
                    rec.local_ordinal,
                )
            })
            .map(|rec| rec.gpu.clone())
    }

    fn find_tier2_victim(
        &self,
        at: Tick,
        borrower: &JobSpec,
    ) -> Option<(JobId, PhysicalGpuId)> {
        let mut candidates: Vec<((bool, bool, u32, JobId), JobId, PhysicalGpuId)> = Vec::new();
        for (&job_id, active) in &self.active_jobs {
            if active.spec.priority.is_interactive()
                || active.phase.is_peak()
                || self.preempt_rounds.contains_key(&job_id)
                || active.gpus.is_empty()
            {
                continue;
            }
            // All ranks in the victim gang must currently be healthy.
            if !active.gpus.iter().all(|g| {
                self.gpus.get(g).is_some_and(|r| {
                    r.state.is_healthy()
                        && r.tier2_borrower.is_none()
                        && r.tier1_cotenant.is_none()
                        && r.not_yieldable_until <= at
                })
            }) {
                continue;
            }
            // Select the actual `lending_gpu` within the gang (NEVER assume `gang.last() == N-1`!).
            let lending_gpu = if let Some(ref pref) = borrower.preferred_lending_gpu {
                if active.gpus.contains(pref) {
                    pref.clone()
                } else {
                    self.pick_best_lender_in_gang(&active.gpus, borrower)?
                }
            } else {
                self.pick_best_lender_in_gang(&active.gpus, borrower)?
            };
            let rec = &self.gpus[&lending_gpu];
            let vram_warm = rec.resident_vram_models.contains(&borrower.model_key);
            let ram_warm = rec.resident_ram_models.contains(&borrower.model_key);
            candidates.push(((vram_warm, ram_warm, rec.local_ordinal, job_id), job_id, lending_gpu));
        }
        candidates
            .into_iter()
            .max_by(|a, b| a.0.cmp(&b.0))
            .map(|(_, vid, lg)| (vid, lg))
    }

    fn pick_best_lender_in_gang(
        &self,
        gang_gpus: &[PhysicalGpuId],
        borrower: &JobSpec,
    ) -> Option<PhysicalGpuId> {
        gang_gpus
            .iter()
            .filter_map(|g| self.gpus.get(g))
            .max_by_key(|rec| {
                (
                    rec.resident_vram_models.contains(&borrower.model_key),
                    rec.resident_ram_models.contains(&borrower.model_key),
                    rec.local_ordinal,
                )
            })
            .map(|rec| rec.gpu.clone())
    }

    fn start_tier2_preemption(
        &mut self,
        borrower_job: JobId,
        victim_job: JobId,
        lending_gpu: PhysicalGpuId,
        cmds: &mut Vec<Command>,
    ) {
        let Some(victim) = self.active_jobs.get(&victim_job) else {
            return;
        };
        let pause_epoch = self.next_pause_epoch;
        self.next_pause_epoch = self.next_pause_epoch.saturating_add(1);
        let round = PreemptRound {
            victim_job,
            victim_attempt: victim.attempt_id,
            group_generation: victim.comm_generation,
            pause_epoch,
            gang_gpus: victim.gpus.clone(),
            member_incarnations: victim.worker_incarnations.clone(),
            lending_gpu: lending_gpu.clone(),
            pending_borrower: Some(borrower_job),
            committed_outcome: None,
            phase: PreemptPhase::SuspendingRanks {
                stopped_ranks: BTreeMap::new(),
                agreed_step_idx: None,
            },
        };
        // Step 1: Send `Command::SuspendGang` to EVERY rank in the gang naming `lending_gpu`.
        for g in &round.gang_gpus {
            if let Some(stamp) = round.stamp_for(g) {
                cmds.push(Command::SuspendGang {
                    stamp,
                    target_gpu: g.clone(),
                    lending_gpu: lending_gpu.clone(),
                    is_lender: *g == lending_gpu,
                    reason: format!("interactive_preempt:{borrower_job}"),
                });
            }
        }
        self.preempt_rounds.insert(victim_job, round);
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_job_dispatch(
        &mut self,
        at: Tick,
        spec: JobSpec,
        gpus: Vec<PhysicalGpuId>,
        comm_generation: u64,
        tier: DispatchTier,
        borrowed_from_victim: Option<JobId>,
        cmds: &mut Vec<Command>,
    ) {
        let attempt_id = AttemptId(self.next_attempt_id);
        self.next_attempt_id = self.next_attempt_id.saturating_add(1);

        // Update fairness counters atomically on EVERY committed start (`cl-1445`)!
        if spec.priority.is_interactive() {
            if self.has_waiting_non_interactive() {
                self.interactive_consecutive = self.interactive_consecutive.saturating_add(1);
            } else {
                self.interactive_consecutive = 0;
            }
        } else {
            self.interactive_consecutive = 0;
            let mut other_waiting = false;
            for waiting in &self.queue {
                if !waiting.priority.is_interactive() && waiting.model_key != spec.model_key {
                    other_waiting = true;
                    if waiting.enqueued_at < spec.enqueued_at
                        || (waiting.enqueued_at == spec.enqueued_at && waiting.job_id < spec.job_id)
                    {
                        let cnt = self.skips.entry(waiting.job_id).or_insert(0);
                        *cnt = cnt.saturating_add(1);
                    }
                }
            }
            if other_waiting {
                let cap = self.config.max_coalesce_batch;
                self.per_model_served
                    .retain(|m, cnt| m == &spec.model_key || *cnt < cap);
                let entry = self
                    .per_model_served
                    .entry(spec.model_key.clone())
                    .or_insert(0);
                *entry = entry.saturating_add(1);
            } else {
                self.per_model_served.clear();
            }
        }
        self.skips.remove(&spec.job_id);

        // Reserve shared node-wide host RAM credit against node + cgroup budget (`cl-1443`, D2).
        let _ = self.host_budget.reserve(spec.job_id, spec.host_ram_need_bytes);
        let per_gpu_host_credit = spec.host_ram_need_bytes / (gpus.len().max(1) as u64);

        let mut worker_incarnations = BTreeMap::new();
        let mut min_vram_budget = u64::MAX;
        for g in &gpus {
            let rec = self.gpus.get_mut(g).expect("dispatched GPU exists");
            worker_incarnations.insert(g.clone(), rec.worker_incarnation);
            min_vram_budget = min_vram_budget.min(rec.effective_capacity_bytes());
            rec.host_ram_credit_bytes = rec
                .host_ram_credit_bytes
                .saturating_add(per_gpu_host_credit);
            match tier {
                DispatchTier::Tier0Free => rec.active_job = Some(spec.job_id),
                DispatchTier::Tier1CoResident => rec.tier1_cotenant = Some(spec.job_id),
                DispatchTier::Tier2SuspendLease => rec.tier2_borrower = Some(spec.job_id),
            }
        }

        if comm_generation > 0 {
            let key = CommKey::new(gpus.clone());
            if let Some(entry) = self.comms.get_mut(&key) {
                entry.last_used_tick = at;
            }
        }

        let job_id = spec.job_id;
        let scope_id = spec.scope_id;
        let vram_budget_bytes = if min_vram_budget == u64::MAX {
            0
        } else {
            min_vram_budget
        };
        let host_ram_credit_bytes = spec.host_ram_need_bytes;

        self.active_jobs.insert(
            job_id,
            ActiveJob {
                spec,
                attempt_id,
                gpus: gpus.clone(),
                worker_incarnations: worker_incarnations.clone(),
                comm_generation,
                phase: StagePhase::Encode,
                last_step_idx: 0,
                substep_counter: 0,
                started_at: at,
                tier,
                borrowed_from_victim,
            },
        );

        cmds.push(Command::DispatchJob {
            job_id,
            attempt_id,
            scope_id,
            gpus,
            worker_incarnations,
            comm_generation,
            vram_budget_bytes,
            host_ram_credit_bytes,
            tier,
        });
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BorrowerAdmitOutcome {
    Admitted,
    NoBorrowerOrFairnessBlocked,
    InsufficientBudget,
}

enum NextAction {
    Dispatch {
        queue_pos: usize,
        gpus: Vec<PhysicalGpuId>,
        comm_generation: u64,
        tier: DispatchTier,
    },
    InitComm {
        queue_pos: usize,
        key: CommKey,
    },
    StartTier2Preempt {
        borrower_job: JobId,
        victim_job: JobId,
        lending_gpu: PhysicalGpuId,
    },
}
