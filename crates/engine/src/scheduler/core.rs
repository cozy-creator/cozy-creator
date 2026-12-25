//! Pure synchronous functional core for `Engine::NodeScheduler` (`cl-1443`, `cl-1444`, `cr-497`).
//! ZERO I/O, ZERO `Instant`, ZERO `HashMap`, ZERO CUDA/libnccl (`BTreeMap`/`BTreeSet`/`VecDeque` only).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::hash::{Hash, Hasher};
use std::path::PathBuf;

use api::estimate::{Scaling, sanitize_ulysses_degrees};
use executor_api::{AttemptId, JobId, PhysicalGpuId, ResidencyTier, StagePhase};
use serde::{Deserialize, Serialize};

use super::allocate::{
    AllocationContext, FLEX_STARVE_AGE_MS, GpuSlot, JobRunState, MAX_CONSECUTIVE_HIGH,
    MIN_RUN_STEPS_BEFORE_REPAUSE, RunnableJob, YieldReason, has_topology_subset,
    plan_allocation,
};
use super::types::{
    CommKey, CommState, Command, Event, GpuDeviceInfo, GpuState, GpuStatusOverlay, JobPriority,
    JobSpec, PairwiseTopology, PausedJob, Priority, Tick,
};

pub const MAX_INTERACTIVE_CONSECUTIVE: usize = MAX_CONSECUTIVE_HIGH;
pub const BACKGROUND_STARVE_AGE_MS: u64 = FLEX_STARVE_AGE_MS;
pub const MAX_COALESCE_BATCH: usize = api::estimate::MAX_COALESCE_BATCH;
pub const MAX_STARVE_SKIPS: usize = 4;
pub const MAX_STARVE_AGE_MS: u64 = 60_000;
/// Maximum simultaneously live NCCL communicators cached per physical GPU (`strassen/nccl_ffi.rs`).
pub const MAX_LIVE_COMMS_PER_GPU: usize = 2;
const DEFAULT_YIELD_ETA_MS: u64 = 1_500;

#[derive(Clone, Debug, Default, Hash, Serialize, Deserialize)]
pub(super) struct GpuRecord {
    pub(super) ordinal: u32,
    pub(super) total_vram: u64,
    pub(super) state: GpuState,
    pub(super) incarnation: u64,
    pub(super) registered: bool,
    #[serde(default)]
    pub(super) gpu_faulted: bool,
    pub(super) step_yield: bool,
    pub(super) nccl_version: i32,
    #[serde(default)]
    pub(super) concurrent_llm: bool,
    /// `None` = no real VRAM telemetry reported yet; `Some(0)` = truthful reported zero free bytes (`B4b`).
    pub(super) nvml_free: Option<u64>,
    pub(super) reclaimable: u64,
    #[serde(default)]
    pub(super) worker_reported: bool,
    pub(super) pinned: u64,
    pub(super) nccl_comm: u64,
    pub(super) host_used: u64,
    pub(super) warm_models: BTreeSet<String>,
    pub(super) remaining_ms: Option<u64>,
    pub(super) last_step_ms: Option<u64>,
}
impl GpuRecord {
    fn from_info(i: &GpuDeviceInfo) -> Self {
        Self {
            ordinal: i.ordinal,
            total_vram: i.total_vram_bytes,
            incarnation: 1,
            nvml_free: None,
            ..Default::default()
        }
    }
    pub(super) fn avail_vram(&self) -> u64 {
        let raw = self
            .nvml_free
            .map_or(self.total_vram, |f| f.saturating_add(self.reclaimable));
        if self.total_vram > 0 { raw.min(self.total_vram) } else { raw }
    }
    pub(super) fn is_live(&self) -> bool {
        self.registered && !matches!(self.state, GpuState::Out { .. })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DispatchMode {
    Exclusive,
    MultiplexedCoresident,
}

#[derive(Clone, Debug, Hash, Serialize, Deserialize)]
pub(super) struct QueuedEntry {
    pub(super) spec: JobSpec,
    pub(super) skips: usize,
}

#[derive(Clone, Debug, Hash, Serialize, Deserialize)]
pub(super) struct RunningJob {
    pub(super) attempt_id: AttemptId,
    pub(super) spec: JobSpec,
    pub(super) gang_gpus: Vec<PhysicalGpuId>,
    pub(super) comm: Option<(u64, u64)>,
    pub(super) slab_id: Option<String>,
    pub(super) canceling: Option<String>,
    pub(super) coresident_on: Option<PhysicalGpuId>,
    /// Set when this single-rank job executes in an independent standalone worker process on `gpu`
    /// while a parent is parked on `gpu`, so a permanent-worker crash never double-assigns `gpu`.
    #[serde(default)]
    pub(super) standalone_on_gpu: Option<PhysicalGpuId>,
    #[serde(default)]
    pub(super) started_at: Tick,
    #[serde(default)]
    pub(super) completed_steps: u32,
    #[serde(default)]
    pub(super) steps_in_current_attempt: u32,
    #[serde(default)]
    pub(super) yield_count: u32,
    #[serde(default)]
    pub(super) resumed_awaiting_progress: bool,
    #[serde(default)]
    pub(super) yielding_expand_target: Option<Vec<PhysicalGpuId>>,
    #[serde(default)]
    pub(super) prewarm_failed_gpus: BTreeSet<PhysicalGpuId>,
}

struct PausedResume {
    checkpoint_path: Option<PathBuf>,
    next_step: u32,
    total_steps: u32,
    yield_count: u32,
    last_step_ms: Option<u64>,
    last_width: u32,
}

#[derive(Clone, Debug, Hash, Serialize, Deserialize)]
pub(super) struct PendingCommInit {
    pub(super) key: CommKey,
    pub(super) job_id: JobId,
}

/// Active voluntary GPU-lane suspension held by a 1-GPU parent awaiting child run(s) (`cr-434` Item 5).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(super) struct SuspendedParent {
    pub(super) gpu: PhysicalGpuId,
    pub(super) worker_incarnation: u64,
    pub(super) grant_token: String,
    pub(super) saved_phase: StagePhase,
    pub(super) waiting_reacquire: bool,
}

mod btreemap_entries {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::collections::BTreeMap;
    pub(super) fn serialize<K: Serialize, V: Serialize, S: Serializer>(
        map: &BTreeMap<K, V>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        let entries: Vec<(&K, &V)> = map.iter().collect();
        entries.serialize(s)
    }
    pub(super) fn deserialize<'de, K: Ord + Deserialize<'de>, V: Deserialize<'de>, D: Deserializer<'de>>(
        d: D,
    ) -> Result<BTreeMap<K, V>, D::Error> {
        Ok(Vec::<(K, V)>::deserialize(d)?.into_iter().collect())
    }
}

/// Pure deterministic `Engine::NodeScheduler` state machine (`cl-1443`, `cl-1444`, `cr-497`).
#[derive(Clone, Debug, Default, Hash, Serialize, Deserialize)]
pub struct Core {
    pub topology: PairwiseTopology,
    pub host_budget_limit_bytes: u64,
    pub(super) gpus: BTreeMap<PhysicalGpuId, GpuRecord>,
    pub(super) queued: BTreeMap<JobId, QueuedEntry>,
    #[serde(default)]
    pub(super) paused: BTreeMap<JobId, PausedJob>,
    pub(super) running: BTreeMap<JobId, RunningJob>,
    #[serde(with = "btreemap_entries")]
    pub(super) comms: BTreeMap<CommKey, CommState>,
    #[serde(default, with = "btreemap_entries")]
    pub(super) comm_last_used: BTreeMap<CommKey, u64>,
    #[serde(default)]
    comm_use_seq: u64,
    pub(super) active_comm_init: Option<CommKey>,
    pub(super) pending_comm_inits: VecDeque<PendingCommInit>,
    #[serde(with = "btreemap_entries")]
    aborting_ranks: BTreeMap<CommKey, (u64, u64, BTreeSet<PhysicalGpuId>)>,
    /// GPUs currently awaiting `NcclCommAborted` or `WorkerExited` for an aborted `Initializing`
    /// communicator (`cr-422`): excluded from immediate placement so a 1-GPU job never lands on a
    /// peer still wedged inside `ncclCommInitRank` before the shell kills & respawns it.
    #[serde(default)]
    pub(super) aborting_init_gpus: BTreeMap<PhysicalGpuId, (u64, u64)>,
    pub(super) host_ram_by_job: BTreeMap<JobId, u64>,
    pub(super) shared_slabs: BTreeMap<String, (u64, BTreeSet<JobId>)>,
    pub(super) gpu_attached_slabs: BTreeMap<PhysicalGpuId, BTreeMap<String, usize>>,
    pub(super) next_comm_id: u64,
    pub(super) next_comm_generation: u64,
    next_attempt_id: u64,
    #[serde(default)]
    next_prewarm_id: u64,
    pub(super) interactive_consecutive: usize,
    last_non_interactive_model: Option<String>,
    per_model_served: BTreeMap<String, usize>,
    pub(super) coresident_by_gpu: BTreeMap<PhysicalGpuId, JobId>,
    /// Voluntarily suspended single-GPU parents awaiting child runs (`cr-434` Item 5).
    #[serde(default)]
    pub(super) parent_suspended: BTreeMap<JobId, SuspendedParent>,
    /// Sticky poisoned parent suspensions whose GPU faulted or parent canceled before `GpuReacquire`.
    #[serde(default)]
    pub(super) poisoned_parent_suspensions: BTreeMap<JobId, (String, String)>,
}

struct Fnv64(u64);
impl Hasher for Fnv64 {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
    }
}

pub(super) fn slab_key_for(spec: &JobSpec) -> Option<String> {
    (spec.shared_slab_bytes > 0).then(|| {
        spec.shared_slab_key.clone().unwrap_or_else(|| {
            if spec.model_key.is_empty() {
                format!("slab:job-{}", spec.id.0)
            } else {
                format!("slab:{}", spec.model_key)
            }
        })
    })
}

impl Core {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn gpu_state(&self, gpu: &PhysicalGpuId) -> Option<&GpuState> {
        self.gpus.get(gpu).map(|r| &r.state)
    }
    pub fn comm_state(&self, key: &CommKey) -> Option<&CommState> {
        self.comms.get(key)
    }
    pub fn active_comm_init(&self) -> Option<&CommKey> {
        self.active_comm_init.as_ref()
    }
    pub fn queued_len(&self) -> usize {
        self.queued.len()
    }
    pub fn paused_len(&self) -> usize {
        self.paused.len()
    }
    pub fn running_len(&self) -> usize {
        self.running.len()
    }
    pub fn paused_job(&self, job_id: JobId) -> Option<&PausedJob> {
        self.paused.get(&job_id)
    }
    pub fn is_job_paused(&self, job_id: JobId) -> bool {
        self.paused.contains_key(&job_id)
    }
    pub fn is_job_yielding(&self, job_id: JobId) -> bool {
        self.running.get(&job_id).is_some_and(|run| {
            run.gang_gpus.iter().any(|g| {
                matches!(
                    self.gpus.get(g).map(|r| &r.state),
                    Some(GpuState::Busy { job_id: jid, yielding: true, .. }) if *jid == job_id
                )
            })
        })
    }
    pub fn coresident_job(&self, gpu: &PhysicalGpuId) -> Option<JobId> {
        self.coresident_by_gpu.get(gpu).copied()
    }
    pub fn has_suspended_parent_on_gpu(&self, gpu: &PhysicalGpuId) -> bool {
        self.parent_suspended.values().any(|sp| sp.gpu == *gpu)
    }
    pub fn is_parent_suspended(&self, job_id: JobId) -> bool {
        self.parent_suspended.contains_key(&job_id)
    }

    /// All currently parked GPU ancestors of `start`, walking `caller_id` through `running`
    /// with a cycle guard.
    pub(super) fn parked_ancestors_of_caller(&self, start: Option<JobId>) -> Vec<JobId> {
        let mut out = Vec::new();
        let mut visited = BTreeSet::new();
        let mut cur = start;
        while let Some(jid) = cur {
            if !visited.insert(jid) {
                break;
            }
            if self.parent_suspended.contains_key(&jid) {
                out.push(jid);
            }
            cur = self.running.get(&jid).and_then(|r| r.spec.caller_id);
        }
        out
    }
    pub(super) fn has_parked_gpu_ancestor(&self, spec: &JobSpec) -> bool {
        !self.parked_ancestors_of_caller(spec.caller_id).is_empty()
    }
    pub(super) fn running_has_parked_gpu_ancestor(&self, job_id: JobId) -> bool {
        let caller = self.running.get(&job_id).and_then(|r| r.spec.caller_id);
        !self.parked_ancestors_of_caller(caller).is_empty()
    }
    fn is_descendant_of_any(&self, start: Option<JobId>, targets: &BTreeSet<JobId>) -> bool {
        let mut visited = BTreeSet::new();
        let mut cur = start;
        while let Some(jid) = cur {
            if targets.contains(&jid) {
                return true;
            }
            if !visited.insert(jid) {
                break;
            }
            cur = self.running.get(&jid).and_then(|r| r.spec.caller_id);
        }
        false
    }
    fn standalone_job_on_gpu(&self, gpu: &PhysicalGpuId) -> Option<JobId> {
        self.running
            .iter()
            .find_map(|(&jid, r)| (r.standalone_on_gpu.as_ref() == Some(gpu)).then_some(jid))
    }
    fn is_waiting_job(&self, job_id: JobId) -> bool {
        self.queued.contains_key(&job_id) || self.paused.contains_key(&job_id)
    }
    fn waiting_spec(&self, job_id: JobId) -> Option<&JobSpec> {
        self.queued
            .get(&job_id)
            .map(|e| &e.spec)
            .or_else(|| self.paused.get(&job_id).map(|p| &p.spec))
    }
    fn take_waiting_job(&mut self, job_id: JobId) -> Option<(JobSpec, Option<PausedResume>)> {
        if let Some(e) = self.queued.remove(&job_id) {
            return Some((e.spec, None));
        }
        self.paused.remove(&job_id).map(|p| {
            (
                p.spec,
                Some(PausedResume {
                    checkpoint_path: p.checkpoint_path,
                    next_step: p.next_step,
                    total_steps: p.total_steps,
                    yield_count: p.yield_count,
                    last_step_ms: p.last_step_ms,
                    last_width: p.last_width,
                }),
            )
        })
    }

    pub fn reserved_host_ram_bytes(&self) -> u64 {
        self.host_ram_by_job
            .values()
            .copied()
            .fold(0u64, u64::saturating_add)
            .saturating_add(
                self.shared_slabs
                    .values()
                    .map(|(b, _)| *b)
                    .fold(0u64, u64::saturating_add),
            )
    }
    /// Real committed host RAM bytes across active ranks, pending comm inits, live idle workers'
    /// observed host usage, and deduplicated shared slabs.
    pub fn committed_host_ram_bytes(&self) -> u64 {
        self.committed_host_ram_excluding(None, &[])
    }
    pub(super) fn committed_host_ram_excluding(
        &self,
        exclude_job: Option<JobId>,
        reset_idle_gpus: &[PhysicalGpuId],
    ) -> u64 {
        let mut active_gpus = BTreeSet::new();
        let mut total = 0u64;
        for (jid, run) in &self.running {
            if Some(*jid) == exclude_job {
                continue;
            }
            let parked = self.parent_suspended.contains_key(jid);
            if run.gang_gpus.is_empty() {
                if !parked {
                    total = total.saturating_add(self.host_ram_by_job.get(jid).copied().unwrap_or(0));
                }
            } else {
                for g in &run.gang_gpus {
                    active_gpus.insert(g);
                    let obs = self
                        .gpus
                        .get(g)
                        .filter(|r| r.nvml_free.is_some())
                        .map_or(0, |r| r.host_used);
                    let rank_bytes = if parked {
                        obs
                    } else {
                        run.spec.per_rank_host_ram_bytes.max(obs)
                    };
                    total = total.saturating_add(rank_bytes);
                }
            }
        }
        for (jid, &bytes) in &self.host_ram_by_job {
            if !self.running.contains_key(jid) && Some(*jid) != exclude_job {
                total = total.saturating_add(bytes);
            }
        }
        for (g, r) in &self.gpus {
            let idle_reclaimable = reset_idle_gpus.contains(g)
                && !self.has_suspended_parent_on_gpu(g)
                && matches!(
                    r.state,
                    GpuState::Healthy { .. }
                        | GpuState::DrainingForGang { .. }
                        | GpuState::PrewarmingFor { .. }
                );
            if r.is_live() && r.nvml_free.is_some() && !active_gpus.contains(g) && !idle_reclaimable {
                total = total.saturating_add(r.host_used);
            }
        }
        total.saturating_add(
            self.shared_slabs
                .values()
                .map(|(b, _)| *b)
                .fold(0u64, u64::saturating_add),
        )
    }

    /// Deterministic 64-bit FNV-1a hash over canonical `BTree` state for WAL replay verification.
    pub fn state_hash(&self) -> u64 {
        let mut h = Fnv64(0xcbf29ce484222325);
        self.hash(&mut h);
        h.finish()
    }

    fn running_job_is_yieldable_structurally(&self, job_id: JobId, run: &RunningJob) -> bool {
        run.spec.yieldable
            && run.canceling.is_none()
            && run.standalone_on_gpu.is_none()
            && run.coresident_on.is_none()
            && !self.parent_suspended.contains_key(&job_id)
            && !self.running_has_parked_gpu_ancestor(job_id)
            && !run.gang_gpus.is_empty()
            && run.gang_gpus.iter().all(|g| {
                !self.has_suspended_parent_on_gpu(g)
                    && !self.coresident_by_gpu.contains_key(g)
                    && self.gpus.get(g).is_some_and(|r| r.is_live() && r.step_yield)
            })
    }

    /// Authoritative per-GPU residency & yield-ETA overlays for Calcifer quoting and status frames.
    pub fn gpu_status_overlays(&self) -> BTreeMap<PhysicalGpuId, GpuStatusOverlay> {
        self.gpus
            .iter()
            .map(|(gpu, r)| {
                let tier2_yield_eta_ms = match &r.state {
                    GpuState::Busy { job_id, phase, yielding: false, .. }
                        if phase.is_yieldable() =>
                    {
                        self.running.get(job_id).and_then(|run| {
                            if run.spec.priority.to_tier() == Priority::High
                                || !self.running_job_is_yieldable_structurally(*job_id, run)
                            {
                                return None;
                            }
                            let runnable = self.running_to_runnable(*job_id, run);
                            let (rem_steps, rem_ms) = super::allocate::remaining_steps_and_ms(&runnable);
                            if rem_steps.is_some_and(|s| s < super::allocate::MIN_YIELD_REMAINING_STEPS)
                                || rem_ms.is_some_and(|ms| ms < super::allocate::PAUSE_MIN_REMAINING_MS)
                            {
                                return None;
                            }
                            Some(r.last_step_ms.unwrap_or(DEFAULT_YIELD_ETA_MS))
                        })
                    }
                    _ => None,
                };
                (
                    gpu.clone(),
                    GpuStatusOverlay {
                        gpu: gpu.clone(),
                        tier1_capable: false,
                        tier2_yield_eta_ms,
                        nvml_free_bytes: r.nvml_free.unwrap_or(0),
                        varena_reclaimable_bytes: r.reclaimable,
                        varena_pinned_bytes: r.pinned,
                        nccl_comm_bytes: r.nccl_comm,
                        warm_models: r.warm_models.iter().cloned().collect(),
                        worker_reported: r.worker_reported,
                        telemetry_reported: r.nvml_free.is_some(),
                        busy: matches!(r.state, GpuState::Busy { .. }),
                        host_ram_used_bytes: r.host_used,
                    },
                )
            })
            .collect()
    }

    /// Pure deterministic state transition: apply `ev` at `at` and return emitted shell commands.
    pub fn apply(&mut self, at: Tick, ev: Event) -> Vec<Command> {
        let mut cmds = Vec::new();
        match ev {
            Event::BootTopology { gpus, topology, host_budget_limit_bytes } => {
                *self = Self { topology, host_budget_limit_bytes, ..Self::default() };
                for info in gpus {
                    self.gpus.insert(info.gpu.clone(), GpuRecord::from_info(&info));
                    cmds.push(Command::SpawnWorker { gpu: info.gpu, next_incarnation: 1 });
                }
            }
            Event::WorkerRegistered { gpu, worker_incarnation, step_yield, nccl_version } => {
                let standalone_jid = self.standalone_job_on_gpu(&gpu);
                let mut respawned = false;
                if let Some(r) = self.gpus.get_mut(&gpu).filter(|r| worker_incarnation >= r.incarnation) {
                    if worker_incarnation > r.incarnation {
                        r.worker_reported = false;
                        respawned = true;
                    }
                    (r.incarnation, r.registered, r.step_yield, r.nccl_version) =
                        (worker_incarnation, true, step_yield, nccl_version);
                    r.concurrent_llm = false;
                    // Hardware/NVML `GpuFault` must be cleared explicitly by `Event::GpuRecovered` (`P1-7`).
                    if matches!(r.state, GpuState::Out { .. }) && !r.gpu_faulted {
                        r.state = if let Some(jid) = standalone_jid {
                            GpuState::Busy {
                                job_id: jid,
                                gang_gpus: vec![gpu.clone()],
                                phase: StagePhase::Encode,
                                yielding: false,
                            }
                        } else {
                            GpuState::Healthy { idle_since: at }
                        };
                    }
                    if respawned {
                        for run in self.running.values_mut() {
                            run.prewarm_failed_gpus.remove(&gpu);
                        }
                    }
                    self.pump(at, &mut cmds);
                }
            }
            Event::WorkerLlmConcurrency { gpu, worker_incarnation, enabled } => {
                if let Some(r) = self
                    .gpus
                    .get_mut(&gpu)
                    .filter(|r| r.registered && r.incarnation == worker_incarnation)
                {
                    r.concurrent_llm = enabled;
                    self.pump(at, &mut cmds);
                }
            }
            Event::WorkerExited { gpu, worker_incarnation, reason } => {
                self.handle_gpu_down(at, gpu, Some(worker_incarnation), reason, &mut cmds);
            }
            Event::GpuFault { gpu, reason } => {
                self.handle_gpu_down(at, gpu, None, reason, &mut cmds);
            }
            Event::GpuRecovered { gpu } => {
                let standalone_jid = self.standalone_job_on_gpu(&gpu);
                if let Some(r) = self.gpus.get_mut(&gpu) {
                    r.gpu_faulted = false;
                    if r.registered && matches!(r.state, GpuState::Out { .. }) {
                        r.state = if let Some(jid) = standalone_jid {
                            GpuState::Busy {
                                job_id: jid,
                                gang_gpus: vec![gpu.clone()],
                                phase: StagePhase::Encode,
                                yielding: false,
                            }
                        } else {
                            GpuState::Healthy { idle_since: at }
                        };
                        self.pump(at, &mut cmds);
                    } else if !r.registered && matches!(r.state, GpuState::Out { .. }) {
                        r.state = GpuState::Out { reason: "spawning".into() };
                    }
                }
            }
            Event::ResidencyReport { gpu, worker_incarnation, residency } => {
                if let Some(r) = self
                    .gpus
                    .get_mut(&gpu)
                    .filter(|r| r.incarnation == worker_incarnation)
                {
                    r.worker_reported = true;
                    (r.nvml_free, r.reclaimable, r.pinned, r.nccl_comm, r.host_used) = (
                        Some(residency.nvml_free_bytes),
                        residency.varena_reclaimable_bytes,
                        residency.varena_pinned_bytes,
                        residency.nccl_comm_bytes,
                        residency.host_ram_used_bytes,
                    );
                    r.warm_models = residency
                        .resident_models
                        .into_iter()
                        .filter(|m| m.tier == ResidencyTier::Gpu && !m.construction.is_empty())
                        .map(|m| m.construction)
                        .collect();
                    if matches!(&r.state, GpuState::PrewarmingFor { model_key, .. } if r.warm_models.contains(model_key)) {
                        r.state = GpuState::Healthy { idle_since: at };
                    }
                    let warm = r.warm_models.clone();
                    for run in self.running.values_mut() {
                        if warm.contains(&run.spec.model_key) {
                            run.prewarm_failed_gpus.remove(&gpu);
                        }
                    }
                    self.pump(at, &mut cmds);
                }
            }
            Event::NvmlFreeUpdated { gpu, worker_incarnation, nvml_free_bytes, clear_reclaimable } => {
                if let Some(r) = self
                    .gpus
                    .get_mut(&gpu)
                    .filter(|r| r.incarnation == worker_incarnation)
                {
                    if let Some(free) = nvml_free_bytes {
                        r.nvml_free = Some(free);
                    }
                    if clear_reclaimable && matches!(r.state, GpuState::Healthy { .. }) {
                        r.reclaimable = 0;
                        r.pinned = 0;
                        r.warm_models.clear();
                    }
                    self.pump(at, &mut cmds);
                }
            }
            Event::WarmModelsUpdated { gpu, worker_incarnation, warm_models } => {
                if let Some(r) = self
                    .gpus
                    .get_mut(&gpu)
                    .filter(|r| r.incarnation == worker_incarnation)
                {
                    r.warm_models = warm_models.into_iter().filter(|m| !m.is_empty()).collect();
                    if matches!(&r.state, GpuState::PrewarmingFor { model_key, .. } if r.warm_models.contains(model_key)) {
                        r.state = GpuState::Healthy { idle_since: at };
                    }
                    let warm = r.warm_models.clone();
                    for run in self.running.values_mut() {
                        if warm.contains(&run.spec.model_key) {
                            run.prewarm_failed_gpus.remove(&gpu);
                        }
                    }
                    self.pump(at, &mut cmds);
                }
            }
            Event::SubmitJob(mut spec) => {
                if !self.queued.contains_key(&spec.id)
                    && !self.paused.contains_key(&spec.id)
                    && !self.running.contains_key(&spec.id)
                {
                    if spec.enqueued_at.0 == 0 {
                        spec.enqueued_at = at;
                    }
                    if self.host_budget_limit_bytes > 0 {
                        let widths = self.effective_widths(&spec);
                        let fits_host_budget = widths.iter().any(|&w| {
                            spec.per_rank_host_ram_bytes
                                .saturating_mul(u64::from(w))
                                .saturating_add(spec.shared_slab_bytes)
                                <= self.host_budget_limit_bytes
                        });
                        if !widths.is_empty() && !fits_host_budget {
                            const MIB: u64 = 1 << 20;
                            let min_w = widths[0];
                            let required_bytes = spec
                                .per_rank_host_ram_bytes
                                .saturating_mul(u64::from(min_w))
                                .saturating_add(spec.shared_slab_bytes);
                            cmds.push(Command::FailJob {
                                job_id: spec.id,
                                reason: format!(
                                    "insufficient host RAM: job requires {} MiB (width {}) but node host RAM budget is {} MiB",
                                    required_bytes.div_ceil(MIB),
                                    min_w,
                                    self.host_budget_limit_bytes / MIB,
                                ),
                            });
                            return cmds;
                        }
                    }
                    self.queued.insert(spec.id, QueuedEntry { spec, skips: 0 });
                    self.pump(at, &mut cmds);
                }
            }
            Event::PlanFailed { job_id, reason } => {
                self.abort_waiting_job(at, job_id, &reason, &mut cmds);
                self.pump_all(at, &mut cmds);
            }
            Event::CancelJob { job_id, reason } => {
                if self.is_waiting_job(job_id) {
                    self.abort_waiting_job(at, job_id, &reason, &mut cmds);
                    self.pump_all(at, &mut cmds);
                } else if let Some(run) = self.running.get_mut(&job_id) {
                    run.canceling = Some(reason.clone());
                    let gpus = run.gang_gpus.clone();
                    let is_standalone = run.standalone_on_gpu.is_some();
                    if let Some(sp) = self.parent_suspended.remove(&job_id) {
                        let cancel_msg = format!("parent run was canceled: {reason}");
                        if sp.waiting_reacquire {
                            cmds.push(Command::ParentGpuReacquireFailed {
                                job_id,
                                grant_token: sp.grant_token,
                                reason: cancel_msg,
                            });
                        } else {
                            self.poisoned_parent_suspensions
                                .insert(job_id, (sp.grant_token, cancel_msg));
                        }
                    }
                    for g in gpus {
                        if let Some(r) = self.gpus.get(&g).filter(|r| r.registered || is_standalone) {
                            cmds.push(Command::CancelWorkerJob {
                                job_id,
                                gpu: g,
                                worker_incarnation: r.incarnation,
                                reason: reason.clone(),
                            });
                        }
                    }
                    self.cancel_prewarms_for_job(at, job_id, "job_canceled", &mut cmds);
                    self.pump(at, &mut cmds);
                }
            }
            Event::JobProgress { job_id, gpu, phase, step_ms, remaining_ms } => {
                let is_rank0 = self
                    .running
                    .get(&job_id)
                    .is_some_and(|r| r.gang_gpus.first() == Some(&gpu));
                let gpus = if is_rank0 {
                    self.running[&job_id].gang_gpus.clone()
                } else {
                    vec![gpu]
                };
                for g in gpus {
                    if let Some(r) = self.gpus.get_mut(&g) {
                        if let GpuState::Busy { job_id: jid, phase: p, .. } = &mut r.state {
                            if *jid == job_id {
                                *p = phase;
                                if step_ms.is_some() {
                                    r.last_step_ms = step_ms;
                                }
                                if remaining_ms.is_some() {
                                    r.remaining_ms = remaining_ms;
                                }
                            }
                        }
                    }
                }
                if phase.is_yieldable() {
                    if let Some(run) = self.running.get_mut(&job_id) {
                        if is_rank0 {
                            if let (Some(tot), Some(ms), Some(rem)) = (
                                run.spec.total_steps,
                                step_ms.filter(|&m| m > 0),
                                remaining_ms,
                            ) {
                                let rem_steps = (rem / ms).min(tot);
                                let derived = tot.saturating_sub(rem_steps).min(u64::from(u32::MAX)) as u32;
                                if derived > run.completed_steps {
                                    run.steps_in_current_attempt = run
                                        .steps_in_current_attempt
                                        .saturating_add(derived - run.completed_steps);
                                    run.completed_steps = derived;
                                } else if step_ms.is_some() {
                                    run.steps_in_current_attempt =
                                        run.steps_in_current_attempt.saturating_add(1);
                                    run.completed_steps = run.completed_steps.saturating_add(1);
                                }
                            } else if step_ms.is_some() {
                                run.steps_in_current_attempt =
                                    run.steps_in_current_attempt.saturating_add(1);
                                run.completed_steps = run.completed_steps.saturating_add(1);
                            }
                        }
                        if run.resumed_awaiting_progress
                            && run.steps_in_current_attempt >= MIN_RUN_STEPS_BEFORE_REPAUSE
                        {
                            run.resumed_awaiting_progress = false;
                            self.interactive_consecutive = 0;
                        }
                    }
                    self.pump(at, &mut cmds);
                }
            }
            Event::JobPaused { job_id, checkpoint_path, next_step, total_steps } => {
                if let Some(run) = self.running.remove(&job_id) {
                    let last_step_ms = run
                        .gang_gpus
                        .first()
                        .and_then(|g| self.gpus.get(g))
                        .and_then(|r| r.last_step_ms);
                    let last_width = run.gang_gpus.len().max(1) as u32;
                    if let Some(sp) = self.parent_suspended.remove(&job_id) {
                        if sp.waiting_reacquire {
                            cmds.push(Command::ParentGpuReacquireFailed {
                                job_id,
                                grant_token: sp.grant_token,
                                reason: "parent paused while awaiting GPU reacquire".into(),
                            });
                        }
                    }
                    self.poisoned_parent_suspensions.remove(&job_id);
                    self.release_job_resources(job_id, &run.gang_gpus, run.slab_id.as_deref(), &mut cmds);
                    if let Some(co_gpu) = run.coresident_on {
                        if self.coresident_by_gpu.get(&co_gpu) == Some(&job_id) {
                            self.coresident_by_gpu.remove(&co_gpu);
                        }
                    } else {
                        for g in &run.gang_gpus {
                            if let Some(r) = self.gpus.get_mut(g).filter(|r| {
                                matches!(r.state, GpuState::Busy { job_id: jid, .. } if jid == job_id)
                            }) {
                                if let Some(co_id) = self.coresident_by_gpu.remove(g) {
                                    (r.state, r.remaining_ms, r.last_step_ms) = (
                                        GpuState::Busy {
                                            job_id: co_id,
                                            gang_gpus: vec![g.clone()],
                                            phase: StagePhase::Encode,
                                            yielding: false,
                                        },
                                        None,
                                        None,
                                    );
                                    if let Some(co) = self.running.get_mut(&co_id) {
                                        co.coresident_on = None;
                                    }
                                } else {
                                    (r.state, r.remaining_ms, r.last_step_ms) =
                                        (GpuState::Healthy { idle_since: at }, None, None);
                                }
                            }
                        }
                    }
                    if let Some(cancel_reason) = run.canceling {
                        cmds.push(Command::FailJob { job_id, reason: cancel_reason });
                    } else if next_step > 0 && checkpoint_path.is_none() {
                        cmds.push(Command::FailJob {
                            job_id,
                            reason: "job paused without checkpoint".into(),
                        });
                    } else {
                        let mut spec = run.spec;
                        if total_steps > 0 {
                            spec.total_steps = Some(u64::from(total_steps));
                        }
                        self.paused.insert(
                            job_id,
                            PausedJob {
                                spec,
                                checkpoint_path,
                                next_step,
                                total_steps,
                                paused_at: at,
                                yield_count: run.yield_count.saturating_add(1),
                                last_step_ms,
                                last_width,
                            },
                        );
                    }
                    self.cancel_prewarms_for_job(at, job_id, "job_paused", &mut cmds);
                    self.prune_fairness_state();
                    self.pump_all(at, &mut cmds);
                }
            }
            Event::JobFinished { job_id, ok, detail } => {
                if let Some(run) = self.running.remove(&job_id) {
                    if let Some(sp) = self.parent_suspended.remove(&job_id) {
                        if sp.waiting_reacquire {
                            cmds.push(Command::ParentGpuReacquireFailed {
                                job_id,
                                grant_token: sp.grant_token,
                                reason: "parent finished while awaiting GPU reacquire".into(),
                            });
                        }
                    }
                    self.poisoned_parent_suspensions.remove(&job_id);
                    self.release_job_resources(job_id, &run.gang_gpus, run.slab_id.as_deref(), &mut cmds);
                    cmds.push(if ok && run.canceling.is_none() {
                        Command::CompleteJob { job_id }
                    } else {
                        Command::FailJob {
                            job_id,
                            reason: run.canceling.unwrap_or(detail),
                        }
                    });
                    if let Some(co_gpu) = run.coresident_on {
                        if self.coresident_by_gpu.get(&co_gpu) == Some(&job_id) {
                            self.coresident_by_gpu.remove(&co_gpu);
                        }
                    } else {
                        for g in &run.gang_gpus {
                            if let Some(r) = self.gpus.get_mut(g).filter(|r| {
                                matches!(r.state, GpuState::Busy { job_id: jid, .. } if jid == job_id)
                            }) {
                                if let Some(co_id) = self.coresident_by_gpu.remove(g) {
                                    (r.state, r.remaining_ms, r.last_step_ms) = (
                                        GpuState::Busy {
                                            job_id: co_id,
                                            gang_gpus: vec![g.clone()],
                                            phase: StagePhase::Encode,
                                            yielding: false,
                                        },
                                        None,
                                        None,
                                    );
                                    if let Some(co) = self.running.get_mut(&co_id) {
                                        co.coresident_on = None;
                                    }
                                } else {
                                    (r.state, r.remaining_ms, r.last_step_ms) =
                                        (GpuState::Healthy { idle_since: at }, None, None);
                                }
                            }
                        }
                    }
                    self.cancel_prewarms_for_job(at, job_id, "job_finished", &mut cmds);
                    self.prune_fairness_state();
                    self.pump_all(at, &mut cmds);
                }
            }
            Event::PrewarmCompleted {
                job_id,
                gpu,
                worker_incarnation,
                model_key,
                prewarm_id,
            } => {
                if !self.live_inc(&gpu, worker_incarnation) {
                    return cmds;
                }
                let matched = self.gpus.get_mut(&gpu).is_some_and(|r| {
                    let is_match = matches!(
                        &r.state,
                        GpuState::PrewarmingFor { job_id: j, model_key: m, prewarm_id: pid, .. }
                            if *j == job_id
                                && *m == model_key
                                && (prewarm_id == 0 || *pid == prewarm_id)
                    );
                    if is_match {
                        if !model_key.is_empty() {
                            r.warm_models.insert(model_key.clone());
                        }
                        r.state = GpuState::Healthy { idle_since: at };
                    }
                    is_match
                });
                if matched {
                    if let Some(run) = self.running.get_mut(&job_id) {
                        run.prewarm_failed_gpus.remove(&gpu);
                    }
                    self.pump(at, &mut cmds);
                }
            }
            Event::PrewarmFailed {
                job_id,
                gpu,
                worker_incarnation,
                model_key,
                prewarm_id,
                reason: _,
            } => {
                if !self.live_inc(&gpu, worker_incarnation) {
                    return cmds;
                }
                let matched = self.gpus.get_mut(&gpu).is_some_and(|r| {
                    let is_match = matches!(
                        &r.state,
                        GpuState::PrewarmingFor { job_id: j, model_key: m, prewarm_id: pid, .. }
                            if *j == job_id
                                && *m == model_key
                                && (prewarm_id == 0 || *pid == prewarm_id)
                    );
                    if is_match {
                        r.state = GpuState::Healthy { idle_since: at };
                    }
                    is_match
                });
                if matched {
                    if let Some(run) = self.running.get_mut(&job_id) {
                        run.prewarm_failed_gpus.insert(gpu);
                    }
                    self.pump(at, &mut cmds);
                }
            }
            Event::NcclUniqueIdMinted {
                comm_id,
                comm_generation,
                gang_gpus,
                unique_id_b64,
                worker_incarnation,
            } => {
                let key = CommKey::new(gang_gpus);
                if key.rank0().is_none_or(|r0| !self.live_inc(r0, worker_incarnation))
                    || !key.0.iter().all(|g| self.gpus.get(g).is_some_and(GpuRecord::is_live))
                {
                    return cmds;
                }
                let Some(CommState::Minting { comm_id: c, comm_generation: g, waiting_jobs }) =
                    self.comms.get(&key)
                else {
                    return cmds;
                };
                if (*c, *g) != (comm_id, comm_generation) {
                    return cmds;
                }
                let (wj, ord) = (
                    waiting_jobs.clone(),
                    key.0.iter().map(|g| self.gpus[g].ordinal).collect::<Vec<_>>(),
                );
                self.comms.insert(
                    key.clone(),
                    CommState::Initializing {
                        comm_id,
                        comm_generation,
                        ready_ranks: BTreeSet::new(),
                        waiting_jobs: wj,
                    },
                );
                for (rank, gpu) in key.0.iter().enumerate() {
                    cmds.push(Command::InitNcclComm {
                        gpu: gpu.clone(),
                        worker_incarnation: self.gpus[gpu].incarnation,
                        comm_id,
                        comm_generation,
                        gang_gpus: key.0.clone(),
                        rank: rank as u32,
                        world_size: key.len() as u32,
                        ordered_physical_ranks: ord.clone(),
                        unique_id_b64: unique_id_b64.clone(),
                    });
                }
            }
            Event::NcclCommReady {
                comm_id,
                comm_generation,
                gang_gpus,
                gpu,
                worker_incarnation,
                comm_vram_bytes,
            } => {
                let key = CommKey::new(gang_gpus);
                if !self.live_inc(&gpu, worker_incarnation) || !key.contains(&gpu) {
                    return cmds;
                }
                let Some(CommState::Initializing {
                    comm_id: c,
                    comm_generation: g,
                    ready_ranks,
                    waiting_jobs,
                }) = self.comms.get_mut(&key)
                else {
                    return cmds;
                };
                if (*c, *g) != (comm_id, comm_generation) {
                    return cmds;
                }
                ready_ranks.insert(gpu.clone());
                if let Some(r) = self.gpus.get_mut(&gpu) {
                    r.nccl_comm = r.nccl_comm.max(comm_vram_bytes);
                }
                if ready_ranks.len() == key.len() {
                    let jobs = std::mem::take(waiting_jobs);
                    self.comms.insert(
                        key.clone(),
                        CommState::Ready { comm_id, comm_generation, comm_vram_bytes },
                    );
                    self.touch_comm_used(&key);
                    if self.active_comm_init.as_ref() == Some(&key) {
                        self.active_comm_init = None;
                    }
                    for jid in jobs {
                        if let Some((spec, resume)) = self.take_waiting_job(jid) {
                            self.dispatch_job(
                                at,
                                spec,
                                key.0.clone(),
                                Some((comm_id, comm_generation)),
                                resume,
                                &mut cmds,
                            );
                        }
                    }
                    self.pump_all(at, &mut cmds);
                }
            }
            Event::NcclInitFailed {
                comm_id,
                comm_generation,
                gang_gpus,
                gpu,
                worker_incarnation,
                detail,
            } => {
                let key = CommKey::new(gang_gpus);
                if self.gpus.get(&gpu).is_none_or(|r| r.incarnation != worker_incarnation) {
                    return cmds;
                }
                let (was_init, waiting) = match self.comms.get(&key) {
                    Some(CommState::Minting { comm_id: c, comm_generation: g, waiting_jobs })
                        if (*c, *g) == (comm_id, comm_generation) =>
                    {
                        (false, waiting_jobs.clone())
                    }
                    Some(CommState::Initializing { comm_id: c, comm_generation: g, waiting_jobs, .. })
                        if (*c, *g) == (comm_id, comm_generation) =>
                    {
                        (true, waiting_jobs.clone())
                    }
                    _ => return cmds,
                };
                if self.active_comm_init.as_ref() == Some(&key) {
                    self.active_comm_init = None;
                }
                if was_init {
                    self.abort_comm_peers(&key, comm_id, comm_generation, Some(&gpu), &detail, &mut cmds);
                } else {
                    self.comms.remove(&key);
                    self.comm_last_used.remove(&key);
                }
                let reason = format!("nccl_init_failed: {detail}");
                for jid in waiting {
                    self.fail_waiting_job(at, jid, &reason, &mut cmds);
                }
                self.prune_fairness_state();
                self.pump_all(at, &mut cmds);
            }
            Event::NcclCommInvalidated { comm_id, comm_generation, gang_gpus, reason } => {
                let key = CommKey::new(gang_gpus);
                let Some(st) = self.comms.get(&key).cloned() else { return cmds };
                if st.ids() != (comm_id, comm_generation) {
                    return cmds;
                }
                match st {
                    CommState::Aborting { .. } => return cmds,
                    CommState::Minting { waiting_jobs, .. } => {
                        if self.active_comm_init.as_ref() == Some(&key) {
                            self.active_comm_init = None;
                        }
                        self.comms.remove(&key);
                        self.comm_last_used.remove(&key);
                        for jid in waiting_jobs {
                            self.fail_waiting_job(at, jid, &reason, &mut cmds);
                        }
                    }
                    CommState::Initializing { waiting_jobs, .. } => {
                        if self.active_comm_init.as_ref() == Some(&key) {
                            self.active_comm_init = None;
                        }
                        self.abort_comm_peers(&key, comm_id, comm_generation, None, &reason, &mut cmds);
                        for jid in waiting_jobs {
                            self.fail_waiting_job(at, jid, &reason, &mut cmds);
                        }
                    }
                    CommState::Ready { .. } => {
                        self.abort_comm_peers(&key, comm_id, comm_generation, None, &reason, &mut cmds);
                    }
                }
                self.prune_fairness_state();
                self.pump_all(at, &mut cmds);
            }
            Event::NcclCommAborted {
                comm_id,
                comm_generation,
                gang_gpus,
                gpu,
                worker_incarnation,
            } => {
                let key = CommKey::new(gang_gpus);
                if self.gpus.get(&gpu).is_some_and(|r| r.incarnation == worker_incarnation) {
                    let mut should_pump = self
                        .aborting_init_gpus
                        .get(&gpu)
                        .is_some_and(|&ids| ids == (comm_id, comm_generation))
                        && self.aborting_init_gpus.remove(&gpu).is_some();
                    if self.aborting_ranks.get_mut(&key).is_some_and(|(c, g, p)| {
                        (*c, *g) == (comm_id, comm_generation) && {
                            p.remove(&gpu);
                            p.is_empty()
                        }
                    }) {
                        self.aborting_ranks.remove(&key);
                        if matches!(
                            self.comms.get(&key),
                            Some(CommState::Aborting { comm_id: c, comm_generation: g })
                                if (*c, *g) == (comm_id, comm_generation)
                        ) {
                            self.comms.remove(&key);
                            self.comm_last_used.remove(&key);
                        }
                        should_pump = true;
                    }
                    if should_pump {
                        self.pump_all(at, &mut cmds);
                    }
                }
            }
            Event::ParentGpuReleased { job_id, grant_token } => {
                self.on_parent_gpu_released(at, job_id, grant_token, &mut cmds);
            }
            Event::ParentGpuReacquireRequested { job_id, grant_token } => {
                self.on_parent_gpu_reacquire_requested(at, job_id, grant_token, &mut cmds);
            }
        }
        cmds
    }

    pub(crate) fn live_inc(&self, gpu: &PhysicalGpuId, inc: u64) -> bool {
        self.gpus
            .get(gpu)
            .is_some_and(|r| r.registered && r.incarnation == inc)
    }
    pub(super) fn touch_comm_used(&mut self, key: &CommKey) {
        self.comm_use_seq = self.comm_use_seq.saturating_add(1);
        self.comm_last_used.insert(key.clone(), self.comm_use_seq);
    }
    pub(super) fn live_comms_on_gpu(&self, gpu: &PhysicalGpuId) -> usize {
        self.comms
            .iter()
            .filter(|(k, st)| k.contains(gpu) && !matches!(st, CommState::Minting { .. }))
            .count()
    }
    fn comm_is_in_use(&self, key: &CommKey, cid: u64, cgen: u64) -> bool {
        self.running
            .values()
            .any(|r| r.comm == Some((cid, cgen)) || CommKey::new(r.gang_gpus.clone()) == *key)
    }

    fn handle_gpu_down(
        &mut self,
        at: Tick,
        gpu: PhysicalGpuId,
        exited_inc: Option<u64>,
        reason: String,
        cmds: &mut Vec<Command>,
    ) {
        let Some(r) = self.gpus.get_mut(&gpu) else { return };
        if exited_inc.is_some_and(|inc| inc < r.incarnation) {
            return;
        }
        let dead_inc = r.incarnation;
        let respawn = exited_inc.map(|_| {
            r.incarnation = r.incarnation.saturating_add(1);
            r.worker_reported = false;
            (r.registered, r.concurrent_llm, r.nvml_free, r.reclaimable, r.pinned, r.nccl_comm, r.host_used) =
                (false, false, None, 0, 0, 0, 0);
            r.warm_models.clear();
            r.incarnation
        });
        if respawn.is_none() {
            r.gpu_faulted = true;
        }
        (r.state, r.remaining_ms, r.last_step_ms) = (GpuState::Out { reason: reason.clone() }, None, None);
        self.aborting_init_gpus.remove(&gpu);
        if respawn.is_some() {
            self.gpu_attached_slabs.remove(&gpu);
        }
        self.isolate_gpu_fault(at, &gpu, exited_inc.map(|_| dead_inc), &reason, cmds);
        if let Some(next_incarnation) = respawn {
            cmds.push(Command::SpawnWorker { gpu, next_incarnation });
        }
        self.pump_all(at, cmds);
    }

    pub(super) fn pump_all(&mut self, at: Tick, cmds: &mut Vec<Command>) {
        self.pump_pending_comm_inits(at, cmds);
        self.pump(at, cmds);
    }

    fn waiting_comm_key(&self, job_id: JobId) -> Option<&CommKey> {
        self.pending_comm_inits
            .iter()
            .find(|p| p.job_id == job_id)
            .map(|p| &p.key)
            .or_else(|| {
                self.comms.iter().find_map(|(k, s)| match s {
                    CommState::Minting { waiting_jobs, .. }
                    | CommState::Initializing { waiting_jobs, .. }
                        if waiting_jobs.contains(&job_id) =>
                    {
                        Some(k)
                    }
                    _ => None,
                })
            })
    }
    pub(super) fn job_already_waiting_comm_init(&self, job_id: JobId) -> bool {
        self.waiting_comm_key(job_id).is_some()
    }
    fn release_drain_for(&mut self, at: Tick, job_id: JobId) {
        for r in self.gpus.values_mut() {
            if matches!(r.state, GpuState::DrainingForGang { target_job } if target_job == job_id) {
                r.state = GpuState::Healthy { idle_since: at };
            }
        }
    }
    fn cancel_prewarms_for_job(
        &mut self,
        at: Tick,
        job_id: JobId,
        reason: &str,
        cmds: &mut Vec<Command>,
    ) {
        for (gpu, r) in &mut self.gpus {
            let cancel_info = match &r.state {
                GpuState::PrewarmingFor { job_id: j, model_key, prewarm_id, .. } if *j == job_id => {
                    Some((model_key.clone(), *prewarm_id, r.is_live(), r.incarnation))
                }
                _ => None,
            };
            if let Some((model_key, prewarm_id, live, worker_incarnation)) = cancel_info {
                r.state = GpuState::Healthy { idle_since: at };
                if live {
                    cmds.push(Command::CancelPrewarmWorker {
                        job_id,
                        gpu: gpu.clone(),
                        worker_incarnation,
                        model_key,
                        prewarm_id,
                        reason: reason.to_owned(),
                    });
                }
            }
        }
    }
    fn fail_waiting_job(&mut self, at: Tick, job_id: JobId, reason: &str, cmds: &mut Vec<Command>) {
        self.release_drain_for(at, job_id);
        self.release_job_resources(job_id, &[], None, cmds);
        self.queued.remove(&job_id);
        self.paused.remove(&job_id);
        cmds.push(Command::FailJob { job_id, reason: reason.to_owned() });
    }
    fn release_paused_comm_wait(&mut self, at: Tick, job_id: JobId, cmds: &mut Vec<Command>) {
        self.release_drain_for(at, job_id);
        self.release_job_resources(job_id, &[], None, cmds);
    }
    pub(super) fn abort_comm_peers(
        &mut self,
        key: &CommKey,
        comm_id: u64,
        comm_generation: u64,
        exclude: Option<&PhysicalGpuId>,
        reason: &str,
        cmds: &mut Vec<Command>,
    ) {
        let from_init = matches!(self.comms.get(key), Some(CommState::Initializing { .. }));
        let mut waiting = BTreeSet::new();
        for peer in key.0.iter().filter(|p| exclude != Some(*p)) {
            if let Some(r) = self.gpus.get(peer).filter(|r| r.is_live()) {
                waiting.insert(peer.clone());
                if from_init {
                    self.aborting_init_gpus.insert(peer.clone(), (comm_id, comm_generation));
                }
                cmds.push(Command::AbortNcclComm {
                    gpu: peer.clone(),
                    worker_incarnation: r.incarnation,
                    comm_id,
                    comm_generation,
                    gang_gpus: key.0.clone(),
                    reason: reason.to_owned(),
                });
            }
        }
        if waiting.is_empty() {
            self.comms.remove(key);
            self.comm_last_used.remove(key);
            self.aborting_ranks.remove(key);
        } else {
            self.comms.insert(key.clone(), CommState::Aborting { comm_id, comm_generation });
            self.aborting_ranks.insert(key.clone(), (comm_id, comm_generation, waiting));
        }
    }

    fn isolate_gpu_fault(
        &mut self,
        at: Tick,
        dead: &PhysicalGpuId,
        worker_exited_inc: Option<u64>,
        reason: &str,
        cmds: &mut Vec<Command>,
    ) {
        let msg = format!("gpu {dead} fault: {reason}");
        for key in self.comms.keys().filter(|k| k.contains(dead)).cloned().collect::<Vec<_>>() {
            let Some(st) = self.comms.get(&key).cloned() else { continue };
            let (cid, cgen) = st.ids();
            if self.active_comm_init.as_ref() == Some(&key) {
                self.active_comm_init = None;
            }
            match &st {
                CommState::Ready { .. } | CommState::Initializing { .. } => {
                    self.abort_comm_peers(&key, cid, cgen, Some(dead), reason, cmds);
                }
                CommState::Minting { .. } => {
                    self.comms.remove(&key);
                    self.comm_last_used.remove(&key);
                    self.aborting_ranks.remove(&key);
                }
                CommState::Aborting { .. } => {
                    let done = self.aborting_ranks.get_mut(&key).is_none_or(|(_, _, p)| {
                        p.remove(dead);
                        p.is_empty()
                    });
                    if done {
                        self.comms.remove(&key);
                        self.comm_last_used.remove(&key);
                        self.aborting_ranks.remove(&key);
                    }
                }
            }
            if let CommState::Minting { waiting_jobs, .. } | CommState::Initializing { waiting_jobs, .. } = st {
                for jid in waiting_jobs {
                    if self.paused.contains_key(&jid) {
                        // Paused job's checkpoint lives safely in Engine's spool -> resume on surviving GPUs!
                        self.release_paused_comm_wait(at, jid, cmds);
                    } else {
                        self.fail_waiting_job(at, jid, &msg, cmds);
                    }
                }
            }
        }
        let mut kept = VecDeque::new();
        while let Some(p) = self.pending_comm_inits.pop_front() {
            if p.key.contains(dead) {
                if self.paused.contains_key(&p.job_id) {
                    self.release_paused_comm_wait(at, p.job_id, cmds);
                } else if self.queued.contains_key(&p.job_id) {
                    self.fail_waiting_job(at, p.job_id, &msg, cmds);
                }
            } else {
                kept.push_back(p);
            }
        }
        self.pending_comm_inits = kept;
        self.coresident_by_gpu.remove(dead);
        let dead_parents: Vec<JobId> = self
            .parent_suspended
            .iter()
            .filter(|(_, sp)| sp.gpu == *dead)
            .map(|(jid, _)| *jid)
            .collect();
        for &jid in &dead_parents {
            if let Some(sp) = self.parent_suspended.remove(&jid) {
                if sp.waiting_reacquire {
                    cmds.push(Command::ParentGpuReacquireFailed {
                        job_id: jid,
                        grant_token: sp.grant_token,
                        reason: msg.clone(),
                    });
                } else {
                    self.poisoned_parent_suspensions
                        .insert(jid, (sp.grant_token, msg.clone()));
                }
            }
        }
        let mut permanent_dead = BTreeSet::new();
        let mut surviving_standalone = BTreeSet::new();
        for (&job_id, run) in &self.running {
            if run.gang_gpus.contains(dead) {
                if worker_exited_inc.is_some() && run.standalone_on_gpu.as_ref() == Some(dead) {
                    surviving_standalone.insert(job_id);
                } else {
                    permanent_dead.insert(job_id);
                }
            }
        }
        let mut crashed_roots = permanent_dead.clone();
        crashed_roots.extend(dead_parents.iter().copied());
        let orphaned_running: BTreeSet<JobId> = self
            .running
            .iter()
            .filter(|(jid, run)| {
                !permanent_dead.contains(jid)
                    && self.is_descendant_of_any(run.spec.caller_id, &crashed_roots)
            })
            .map(|(&jid, _)| jid)
            .collect();
        for &job_id in &surviving_standalone {
            if let Some(run) = self.running.get_mut(&job_id) {
                run.coresident_on = None;
                if orphaned_running.contains(&job_id) {
                    if run.canceling.is_none() {
                        run.canceling = Some(msg.clone());
                    }
                    cmds.push(Command::CancelWorkerJob {
                        job_id,
                        gpu: dead.clone(),
                        worker_incarnation: worker_exited_inc.unwrap_or(0),
                        reason: msg.clone(),
                    });
                }
            }
        }
        for &job_id in &orphaned_running {
            if surviving_standalone.contains(&job_id) {
                continue;
            }
            let gpus = match self.running.get_mut(&job_id) {
                Some(run) => {
                    if run.canceling.is_none() {
                        run.canceling = Some(msg.clone());
                    }
                    run.gang_gpus.clone()
                }
                None => continue,
            };
            for g in gpus {
                if let Some(r) = self.gpus.get(&g).filter(|r| r.is_live()) {
                    cmds.push(Command::CancelWorkerJob {
                        job_id,
                        gpu: g,
                        worker_incarnation: r.incarnation,
                        reason: msg.clone(),
                    });
                }
            }
        }
        for job_id in permanent_dead {
            let Some(run) = self.running.remove(&job_id) else { continue };
            self.release_job_resources(job_id, &run.gang_gpus, run.slab_id.as_deref(), cmds);
            for peer in run.gang_gpus.iter().filter(|p| *p != dead) {
                if let Some(r) = self.gpus.get_mut(peer) {
                    if r.is_live() {
                        cmds.push(Command::CancelWorkerJob {
                            job_id,
                            gpu: peer.clone(),
                            worker_incarnation: r.incarnation,
                            reason: msg.clone(),
                        });
                    }
                    if matches!(r.state, GpuState::Busy { job_id: jid, .. } if jid == job_id) {
                        (r.state, r.remaining_ms, r.last_step_ms) =
                            (GpuState::Healthy { idle_since: at }, None, None);
                    }
                }
            }
            cmds.push(Command::FailJob { job_id, reason: msg.clone() });
        }
        self.prune_fairness_state();
    }

    fn abort_waiting_job(&mut self, at: Tick, job_id: JobId, reason: &str, cmds: &mut Vec<Command>) {
        self.pending_comm_inits.retain(|p| p.job_id != job_id);
        let mut empty = None;
        for (key, st) in &mut self.comms {
            let (was_init, cid, cgen, wj) = match st {
                CommState::Minting { comm_id, comm_generation, waiting_jobs } => {
                    (false, *comm_id, *comm_generation, waiting_jobs)
                }
                CommState::Initializing { comm_id, comm_generation, waiting_jobs, .. } => {
                    (true, *comm_id, *comm_generation, waiting_jobs)
                }
                _ => continue,
            };
            let had = !wj.is_empty();
            wj.retain(|&id| id != job_id);
            if had && wj.is_empty() {
                empty = Some((key.clone(), cid, cgen, was_init));
            }
        }
        if let Some((key, cid, cgen, was_init)) = empty {
            if self.active_comm_init.as_ref() == Some(&key) {
                self.active_comm_init = None;
            }
            if was_init {
                self.abort_comm_peers(&key, cid, cgen, None, reason, cmds);
            } else {
                self.comms.remove(&key);
            }
        }
        self.fail_waiting_job(at, job_id, reason, cmds);
        self.prune_fairness_state();
    }

    fn reserve_job_host_ram(&mut self, spec: &JobSpec, width: usize) -> Option<String> {
        self.host_ram_by_job
            .insert(spec.id, spec.per_rank_host_ram_bytes.saturating_mul(width as u64));
        slab_key_for(spec).inspect(|k| {
            self.shared_slabs
                .entry(k.clone())
                .or_insert_with(|| (spec.shared_slab_bytes, BTreeSet::new()))
                .1
                .insert(spec.id);
        })
    }

    pub(super) fn release_job_resources(
        &mut self,
        job_id: JobId,
        gang_gpus: &[PhysicalGpuId],
        slab_id: Option<&str>,
        cmds: &mut Vec<Command>,
    ) {
        self.host_ram_by_job.remove(&job_id);
        self.shared_slabs.retain(|_, (_, h)| {
            h.remove(&job_id);
            !h.is_empty()
        });
        if let Some(sid) = slab_id {
            for gpu in gang_gpus {
                if self
                    .gpu_attached_slabs
                    .get_mut(gpu)
                    .and_then(|m| {
                        let c = m.get_mut(sid)?;
                        *c = c.saturating_sub(1);
                        if *c == 0 {
                            m.remove(sid);
                            Some(true)
                        } else {
                            Some(false)
                        }
                    })
                    .unwrap_or(false)
                {
                    if let Some(r) = self.gpus.get(gpu).filter(|r| r.is_live()) {
                        cmds.push(Command::DetachSharedSlab {
                            gpu: gpu.clone(),
                            worker_incarnation: r.incarnation,
                            slab_id: sid.to_owned(),
                        });
                    }
                }
            }
        }
    }

    pub(super) fn host_ram_fits_on_gpus(
        &self,
        spec: &JobSpec,
        target_gpus: &[PhysicalGpuId],
        w: usize,
    ) -> bool {
        if self.host_budget_limit_bytes == 0 {
            return true;
        }
        let delta = slab_key_for(spec)
            .filter(|k| !self.shared_slabs.contains_key(k))
            .map_or(0, |_| spec.shared_slab_bytes);
        self.committed_host_ram_excluding(Some(spec.id), target_gpus)
            .saturating_add(spec.per_rank_host_ram_bytes.saturating_mul(w as u64))
            .saturating_add(delta)
            <= self.host_budget_limit_bytes
    }

    fn compute_dispatch_host_credit(&self, spec: &JobSpec, gang_gpus: &[PhysicalGpuId]) -> u64 {
        if self.host_budget_limit_bytes == 0 {
            return 0;
        }
        let other = self.committed_host_ram_excluding(Some(spec.id), gang_gpus);
        let per_rank_cap =
            self.host_budget_limit_bytes.saturating_sub(other) / (gang_gpus.len().max(1) as u64);
        spec.effective_host_ram_credit_bytes()
            .min(per_rank_cap)
            .max(spec.per_rank_host_ram_bytes)
    }

    pub(super) fn effective_widths(&self, spec: &JobSpec) -> Vec<u32> {
        let raw = if spec.allowed_widths.is_empty() {
            vec![1]
        } else {
            spec.allowed_widths.clone()
        };
        sanitize_ulysses_degrees(
            &raw.into_iter()
                .filter(|&w| spec.is_gang_capable || w == 1)
                .collect::<Vec<_>>(),
            self.gpus.len() as u32,
        )
    }

    pub(super) fn ordered_gpus(&self) -> Vec<PhysicalGpuId> {
        let mut v: Vec<(u32, PhysicalGpuId)> =
            self.gpus.iter().map(|(id, r)| (r.ordinal, id.clone())).collect();
        v.sort();
        v.into_iter().map(|(_, id)| id).collect()
    }

    /// Physical free VRAM genuinely available on a GPU whose permanent worker is parked inside a
    /// parent `on_invoke`. Never adds un-evictable `reclaimable` while parked.
    fn parked_gpu_free_vram(&self, gpu: &PhysicalGpuId) -> u64 {
        let Some(r) = self.gpus.get(gpu) else { return 0 };
        let free = match r.nvml_free {
            Some(f) => f,
            None => r.total_vram.saturating_sub(r.pinned.saturating_add(r.reclaimable)),
        };
        if r.total_vram > 0 { free.min(r.total_vram) } else { free }
    }

    fn avail_vram_for_gpu(&self, gpu: &PhysicalGpuId) -> u64 {
        if self.has_suspended_parent_on_gpu(gpu) {
            self.parked_gpu_free_vram(gpu)
        } else {
            self.gpus.get(gpu).map_or(0, GpuRecord::avail_vram)
        }
    }

    /// Idle GPUs that a waiting job is kept off only by their last free-memory reading: the worker's incarnation, and the free
    /// bytes that would let the smallest such job on. Another program's memory comes back without an event of ours.
    pub(super) fn short_of_memory(&self) -> BTreeMap<PhysicalGpuId, (u64, u64)> {
        let idle = self.gpus.iter().filter(|(_, r)| r.registered && matches!(r.state, GpuState::Healthy { .. }));
        idle.filter_map(|(gpu, r)| {
            let waiting = self.queued.values().map(|e| &e.spec).chain(self.paused.values().map(|p| &p.spec));
            // A parked parent's memory can't be reclaimed for another job.
            let own = if self.has_suspended_parent_on_gpu(gpu) { 0 } else { r.reclaimable };
            let short = waiting.map(|spec| spec.per_rank_vram_bytes).filter(|&need| need <= r.total_vram && need > self.avail_vram_for_gpu(gpu));
            Some((gpu.clone(), (r.incarnation, short.min()?.saturating_sub(own))))
        })
        .collect()
    }

    pub(super) fn has_gang_subset_in(&self, width: usize, capable: &BTreeSet<PhysicalGpuId>) -> bool {
        has_topology_subset(&self.topology, width, capable)
    }

    #[cfg(test)]
    fn find_drain_target(&self, spec: &JobSpec) -> Option<Vec<PhysicalGpuId>> {
        let capable: BTreeSet<PhysicalGpuId> = self
            .ordered_gpus()
            .into_iter()
            .filter(|g| {
                let r = &self.gpus[g];
                let avail = self.avail_vram_for_gpu(g);
                r.is_live()
                    && !self.has_suspended_parent_on_gpu(g)
                    && r.total_vram >= spec.per_rank_vram_bytes
                    && (!matches!(r.state, GpuState::Healthy { .. }) || avail >= spec.per_rank_vram_bytes)
            })
            .collect();
        let ic = self.topology.to_interconnect_class();
        self.effective_widths(spec)
            .into_iter()
            .filter(|&w| {
                w > 1
                    && (spec.explicit_width
                        || spec.workload_tokens == 0
                        || spec.workload_tokens >= api::estimate::min_tokens_for_width(ic, w, 0, 0))
                    && self.has_gang_subset_in(w as usize, &capable)
            })
            .next()
            .map(|w| capable.into_iter().take(w as usize).collect())
    }

    fn child_blocked_by_parked_set(
        &self,
        spec: &JobSpec,
        parked_parents: &BTreeSet<JobId>,
        multi_parent_deadlock: bool,
    ) -> Option<String> {
        if parked_parents.is_empty() {
            return None;
        }
        let widths = self.effective_widths(spec);
        if widths.is_empty() {
            return None;
        }
        if self.host_budget_limit_bytes > 0 {
            let child_key = slab_key_for(spec);
            let mut retained = 0u64;
            let mut held_slabs = BTreeSet::new();
            for &pid in parked_parents {
                if let Some(sp) = self.parent_suspended.get(&pid) {
                    let observed = self
                        .gpus
                        .get(&sp.gpu)
                        .filter(|r| r.nvml_free.is_some())
                        .map_or(0, |r| r.host_used);
                    retained = retained.saturating_add(observed);
                }
                if let Some(parent_key) = self.running.get(&pid).and_then(|r| r.slab_id.as_ref()) {
                    if held_slabs.insert(parent_key.clone()) {
                        if let Some((bytes, _)) = self.shared_slabs.get(parent_key) {
                            retained = retained.saturating_add(*bytes);
                        }
                    }
                }
            }
            let child_slab = match child_key.as_ref() {
                Some(k) if held_slabs.contains(k) => 0,
                _ => spec.shared_slab_bytes,
            };
            let min_width = widths.iter().copied().min().unwrap_or(1);
            let need = spec
                .per_rank_host_ram_bytes
                .saturating_mul(u64::from(min_width))
                .saturating_add(child_slab);
            if retained.saturating_add(need) > self.host_budget_limit_bytes {
                let who = if multi_parent_deadlock { "multiple parents are" } else { "parent is" };
                return Some(format!(
                    "insufficient host RAM while {who} parked: parked parent(s) retain {retained} B, child needs {need} B, budget {} B",
                    self.host_budget_limit_bytes
                ));
            }
        }
        let parked_gpus: BTreeSet<PhysicalGpuId> = parked_parents
            .iter()
            .filter_map(|pid| self.parent_suspended.get(pid).map(|sp| sp.gpu.clone()))
            .collect();
        if !widths.contains(&1) {
            let capable: BTreeSet<PhysicalGpuId> = self
                .gpus
                .iter()
                .filter(|(gpu, r)| {
                    !r.gpu_faulted
                        && r.total_vram >= spec.per_rank_vram_bytes
                        && !parked_gpus.contains(*gpu)
                })
                .map(|(gpu, _)| gpu.clone())
                .collect();
            if !widths.iter().any(|&w| self.has_gang_subset_in(w as usize, &capable)) {
                return Some("child gang requires a parked parent worker".into());
            }
            return None;
        }
        let any_gpu_capable = self.gpus.iter().any(|(gpu, r)| {
            !r.gpu_faulted
                && r.total_vram >= spec.per_rank_vram_bytes
                && (!parked_gpus.contains(gpu)
                    || self.parked_gpu_free_vram(gpu) >= spec.per_rank_vram_bytes)
        });
        if !any_gpu_capable {
            let first_gpu = parked_gpus.iter().next();
            let free = first_gpu.map_or(0, |g| self.parked_gpu_free_vram(g));
            let label = first_gpu.map_or_else(|| "unknown".to_owned(), ToString::to_string);
            return Some(format!(
                "insufficient free VRAM on parked parent GPU {label}: child requires {} B, only {} B free while parent holds live VRAM",
                spec.per_rank_vram_bytes, free
            ));
        }
        None
    }

    fn child_blocked_by_parked_parent(&self, spec: &JobSpec) -> Option<String> {
        let parked: BTreeSet<JobId> = self
            .parked_ancestors_of_caller(spec.caller_id)
            .into_iter()
            .collect();
        self.child_blocked_by_parked_set(spec, &parked, parked.len() > 1)
    }

    fn fail_blocked_parked_children(&mut self, at: Tick, cmds: &mut Vec<Command>) -> bool {
        if self.parent_suspended.is_empty() || self.queued.is_empty() {
            return false;
        }
        let blocked: Vec<(JobId, String)> = self
            .queued
            .iter()
            .filter(|(&qid, _)| !self.job_already_waiting_comm_init(qid))
            .filter_map(|(&qid, entry)| {
                self.child_blocked_by_parked_parent(&entry.spec)
                    .map(|reason| (qid, reason))
            })
            .collect();
        if blocked.is_empty() {
            return false;
        }
        for (qid, reason) in blocked {
            self.abort_waiting_job(at, qid, &reason, cmds);
        }
        true
    }

    fn break_parked_parent_deadlocks(&mut self, at: Tick, cmds: &mut Vec<Command>) -> bool {
        if self.parent_suspended.is_empty() || self.queued.is_empty() {
            return false;
        }
        let mut descendants_by_parent: BTreeMap<JobId, Vec<JobId>> = BTreeMap::new();
        for (&qid, entry) in &self.queued {
            if self.job_already_waiting_comm_init(qid) {
                continue;
            }
            for pid in self.parked_ancestors_of_caller(entry.spec.caller_id) {
                if self.parent_suspended.get(&pid).is_some_and(|sp| !sp.waiting_reacquire) {
                    descendants_by_parent.entry(pid).or_default().push(qid);
                }
            }
        }
        let mut stuck: BTreeSet<JobId> = descendants_by_parent.keys().copied().collect();
        if stuck.is_empty() {
            return false;
        }
        loop {
            let mut freed_any = false;
            let unblocked: Vec<JobId> = stuck
                .iter()
                .copied()
                .filter(|&pid| {
                    descendants_by_parent.get(&pid).is_none_or(|qids| {
                        qids.iter().all(|qid| {
                            self.queued.get(qid).is_none_or(|e| {
                                self.child_blocked_by_parked_set(&e.spec, &stuck, stuck.len() > 1)
                                    .is_none()
                            })
                        })
                    })
                })
                .collect();
            for pid in unblocked {
                stuck.remove(&pid);
                freed_any = true;
            }
            if !freed_any || stuck.is_empty() {
                break;
            }
        }
        if stuck.is_empty() {
            return false;
        }
        let mut victim: Option<(bool, Tick, JobId, String)> = None;
        for &pid in &stuck {
            let Some(qids) = descendants_by_parent.get(&pid) else { continue };
            for &qid in qids {
                let Some(entry) = self.queued.get(&qid) else { continue };
                let Some(reason) =
                    self.child_blocked_by_parked_set(&entry.spec, &stuck, stuck.len() > 1)
                else {
                    continue;
                };
                let self_impossible = self.child_blocked_by_parked_parent(&entry.spec).is_some();
                let key = (self_impossible, entry.spec.enqueued_at, qid);
                if victim.as_ref().is_none_or(|(si, t, id, _)| key > (*si, *t, *id)) {
                    victim = Some((self_impossible, entry.spec.enqueued_at, qid, reason));
                }
            }
        }
        let Some((_, _, victim_id, reason)) = victim else { return false };
        self.abort_waiting_job(at, victim_id, &reason, cmds);
        true
    }

    pub(super) fn record_commit_fairness(&mut self, c: &JobSpec) {
        if self.has_parked_gpu_ancestor(c) {
            return;
        }
        let prio = c.priority.scheduling_class();
        let non_int_wait = self.paused.values().any(|p| p.spec.id != c.id && p.spec.priority.scheduling_class().is_non_interactive())
            || self.queued.values().any(|e| {
                e.spec.id != c.id
                    && e.spec.priority.scheduling_class().is_non_interactive()
                    && !self.job_already_waiting_comm_init(e.spec.id)
            });
        if prio == JobPriority::Interactive {
            self.interactive_consecutive = if non_int_wait {
                self.interactive_consecutive.saturating_add(1)
            } else {
                0
            };
            return;
        }
        self.interactive_consecutive = 0;
        for o in self.queued.values_mut() {
            if o.spec.id != c.id
                && o.spec.priority.scheduling_class() == prio
                && o.spec.model_key != c.model_key
                && (o.spec.enqueued_at, o.spec.id) < (c.enqueued_at, c.id)
            {
                o.skips = o.skips.saturating_add(1);
            }
        }
        if self.last_non_interactive_model.as_deref() == Some(c.model_key.as_str()) {
            *self.per_model_served.entry(c.model_key.clone()).or_insert(0) += 1;
        } else {
            self.per_model_served.clear();
            self.per_model_served.insert(c.model_key.clone(), 1);
        }
        self.last_non_interactive_model = Some(c.model_key.clone());
    }

    pub(super) fn prune_fairness_state(&mut self) {
        if self.queued.is_empty() && self.paused.is_empty() && self.running.is_empty() {
            self.per_model_served.clear();
            self.last_non_interactive_model = None;
            return;
        }
        let qm: BTreeSet<String> = self
            .queued
            .values()
            .map(|e| e.spec.model_key.clone())
            .chain(self.paused.values().map(|p| p.spec.model_key.clone()))
            .collect();
        self.per_model_served
            .retain(|m, _| qm.contains(m) || self.last_non_interactive_model.as_deref() == Some(m.as_str()));
    }

    fn dispatch_job(
        &mut self,
        at: Tick,
        spec: JobSpec,
        gang_gpus: Vec<PhysicalGpuId>,
        comm: Option<(u64, u64)>,
        resume: Option<PausedResume>,
        cmds: &mut Vec<Command>,
    ) {
        self.dispatch_job_with_mode(at, spec, gang_gpus, comm, resume, DispatchMode::Exclusive, cmds);
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_job_with_mode(
        &mut self,
        at: Tick,
        spec: JobSpec,
        gang_gpus: Vec<PhysicalGpuId>,
        comm: Option<(u64, u64)>,
        resume: Option<PausedResume>,
        mode: DispatchMode,
        cmds: &mut Vec<Command>,
    ) {
        self.release_drain_for(at, spec.id);
        let host_ram_credit_bytes = self.compute_dispatch_host_credit(&spec, &gang_gpus);
        let slab_id = self.reserve_job_host_ram(&spec, gang_gpus.len());
        if comm.is_some() && gang_gpus.len() > 1 {
            self.touch_comm_used(&CommKey::new(gang_gpus.clone()));
        }
        self.next_attempt_id += 1;
        let (attempt_id, world_size) = (AttemptId(self.next_attempt_id), gang_gpus.len() as u32);
        if let Some(ref sid) = slab_id {
            for gpu in &gang_gpus {
                let cnt = self
                    .gpu_attached_slabs
                    .entry(gpu.clone())
                    .or_default()
                    .entry(sid.clone())
                    .or_insert(0);
                if *cnt == 0 {
                    cmds.push(Command::AttachSharedSlab {
                        gpu: gpu.clone(),
                        worker_incarnation: self.gpus[gpu].incarnation,
                        slab_id: sid.clone(),
                        byte_len: spec.shared_slab_bytes,
                    });
                }
                *cnt += 1;
            }
        }
        let scaling = Scaling::for_interconnect(self.topology.to_interconnect_class());
        let (rem, init_step_ms, completed_steps, yield_count, resumed_awaiting_progress, rank0_ckpt) =
            match resume {
                Some(res) => {
                    let rem_steps = res.total_steps.saturating_sub(res.next_step);
                    let scaled_step = res.last_step_ms.map(|ms| {
                        let ratio = scaling.at(world_size) / scaling.at(res.last_width.max(1));
                        ((ms as f64) * ratio).round().max(1.0) as u64
                    });
                    let rem_ms = scaled_step
                        .map(|ms| u64::from(rem_steps).saturating_mul(ms))
                        .or_else(|| {
                            spec.estimated_one_gpu_ms
                                .map(|m| (m as f64 * scaling.at(world_size)).round() as u64)
                        });
                    (rem_ms, scaled_step, res.next_step, res.yield_count, true, res.checkpoint_path)
                }
                None => {
                    let rem_ms = spec
                        .estimated_one_gpu_ms
                        .map(|m| (m as f64 * scaling.at(world_size)).round() as u64);
                    (rem_ms, None, 0, 0, false, None)
                }
            };
        for (rank, gpu) in gang_gpus.iter().enumerate() {
            let r = self.gpus.get_mut(gpu).expect("valid gpu");
            match mode {
                DispatchMode::Exclusive => {
                    (r.state, r.remaining_ms, r.last_step_ms) = (
                        GpuState::Busy {
                            job_id: spec.id,
                            gang_gpus: gang_gpus.clone(),
                            phase: StagePhase::Encode,
                            yielding: false,
                        },
                        rem,
                        init_step_ms,
                    );
                }
                DispatchMode::MultiplexedCoresident => {
                    self.coresident_by_gpu.insert(gpu.clone(), spec.id);
                }
            }
            cmds.push(Command::DispatchGangRank {
                job_id: spec.id,
                attempt_id,
                scope_id: spec.scope_id,
                gpu: gpu.clone(),
                worker_incarnation: r.incarnation,
                rank: rank as u32,
                world_size,
                gang_gpus: gang_gpus.clone(),
                comm_id: comm.map(|(c, _)| c),
                comm_generation: comm.map(|(_, g)| g),
                host_ram_credit_bytes,
                vram_budget_bytes: spec.per_rank_vram_bytes,
                resume_checkpoint: if rank == 0 { rank0_ckpt.clone() } else { None },
            });
        }
        let coresident_on = match mode {
            DispatchMode::Exclusive => None,
            DispatchMode::MultiplexedCoresident => gang_gpus.first().cloned(),
        };
        let standalone_on_gpu = (gang_gpus.len() == 1)
            .then(|| gang_gpus[0].clone())
            .filter(|g| self.has_suspended_parent_on_gpu(g));
        self.running.insert(
            spec.id,
            RunningJob {
                attempt_id,
                spec,
                gang_gpus,
                comm,
                slab_id,
                canceling: None,
                coresident_on,
                standalone_on_gpu,
                started_at: at,
                completed_steps,
                steps_in_current_attempt: 0,
                yield_count,
                resumed_awaiting_progress,
                yielding_expand_target: None,
                prewarm_failed_gpus: BTreeSet::new(),
            },
        );
    }

    pub(super) fn pump_pending_comm_inits(&mut self, at: Tick, cmds: &mut Vec<Command>) {
        let mut idx = 0usize;
        while self.active_comm_init.is_none() {
            let Some(p) = self.pending_comm_inits.get(idx).cloned() else { break };
            if !self.is_waiting_job(p.job_id)
                || !p.key.0.iter().all(|g| self.gpus.get(g).is_some_and(GpuRecord::is_live))
            {
                self.pending_comm_inits.remove(idx);
                continue;
            }
            if p.key.0.iter().any(|g| self.aborting_init_gpus.contains_key(g)) {
                idx += 1;
                continue;
            }
            if let Some(&CommState::Ready { comm_id, comm_generation, .. }) = self.comms.get(&p.key) {
                self.pending_comm_inits.remove(idx);
                if let Some((spec, resume)) = self.take_waiting_job(p.job_id) {
                    self.dispatch_job(at, spec, p.key.0, Some((comm_id, comm_generation)), resume, cmds);
                }
                continue;
            }
            if matches!(
                self.comms.get(&p.key),
                Some(CommState::Aborting { .. } | CommState::Minting { .. } | CommState::Initializing { .. })
            ) {
                idx += 1;
                continue;
            }
            let mut blocked_by_slots = false;
            for g in &p.key.0 {
                if self.live_comms_on_gpu(g) < MAX_LIVE_COMMS_PER_GPU {
                    continue;
                }
                blocked_by_slots = true;
                let already_aborting = self
                    .comms
                    .iter()
                    .any(|(k, st)| k.contains(g) && matches!(st, CommState::Aborting { .. }));
                if already_aborting {
                    continue;
                }
                let victim = self
                    .comms
                    .iter()
                    .filter_map(|(k, st)| match *st {
                        CommState::Ready { comm_id, comm_generation, .. }
                            if k.contains(g) && !self.comm_is_in_use(k, comm_id, comm_generation) =>
                        {
                            Some((
                                self.comm_last_used.get(k).copied().unwrap_or(0),
                                k.clone(),
                                comm_id,
                                comm_generation,
                            ))
                        }
                        _ => None,
                    })
                    .min_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                if let Some((_, vk, vcid, vcgen)) = victim {
                    self.abort_comm_peers(&vk, vcid, vcgen, None, "evict_comm_slot_limit", cmds);
                }
            }
            if blocked_by_slots {
                idx += 1;
                continue;
            }
            self.pending_comm_inits.remove(idx);
            (self.next_comm_id, self.next_comm_generation) =
                (self.next_comm_id + 1, self.next_comm_generation + 1);
            let (comm_id, comm_generation, rank0) =
                (self.next_comm_id, self.next_comm_generation, p.key.rank0().expect("gang").clone());
            self.active_comm_init = Some(p.key.clone());
            let waiting_jobs = vec![p.job_id];
            self.comms
                .insert(p.key.clone(), CommState::Minting { comm_id, comm_generation, waiting_jobs });
            cmds.push(Command::MintNcclUniqueId {
                gpu: rank0.clone(),
                worker_incarnation: self.gpus[&rank0].incarnation,
                comm_id,
                comm_generation,
                gang_gpus: p.key.0,
            });
            break;
        }
    }

    fn on_parent_gpu_released(
        &mut self,
        at: Tick,
        job_id: JobId,
        grant_token: String,
        cmds: &mut Vec<Command>,
    ) {
        let Some(run) = self.running.get(&job_id) else {
            cmds.push(Command::ParentGpuReleaseAck {
                job_id,
                ok: false,
                detail: "parent job is not currently running on a GPU".into(),
            });
            return;
        };
        if run.canceling.is_some() {
            cmds.push(Command::ParentGpuReleaseAck {
                job_id,
                ok: false,
                detail: "parent run was canceled".into(),
            });
            return;
        }
        if run.gang_gpus.len() != 1 {
            cmds.push(Command::ParentGpuReleaseAck {
                job_id,
                ok: false,
                detail: format!(
                    "multi-GPU gang parent (degree={}) cannot release a single rank during child wait",
                    run.gang_gpus.len()
                ),
            });
            return;
        }
        if self.parent_suspended.contains_key(&job_id) {
            cmds.push(Command::ParentGpuReleaseAck {
                job_id,
                ok: false,
                detail: "parent GPU grant is already suspended".into(),
            });
            return;
        }
        if self.is_job_yielding(job_id) {
            cmds.push(Command::ParentGpuReleaseAck {
                job_id,
                ok: false,
                detail: "parent GPU is currently yielding".into(),
            });
            return;
        }
        let gpu = run.gang_gpus[0].clone();
        if self.coresident_by_gpu.contains_key(&gpu) {
            cmds.push(Command::ParentGpuReleaseAck {
                job_id,
                ok: false,
                detail: format!("parent job shares GPU {gpu} with a co-resident job"),
            });
            return;
        }
        let Some(r) = self.gpus.get_mut(&gpu) else {
            cmds.push(Command::ParentGpuReleaseAck {
                job_id,
                ok: false,
                detail: format!("parent GPU {gpu} not found"),
            });
            return;
        };
        if !r.is_live() {
            cmds.push(Command::ParentGpuReleaseAck {
                job_id,
                ok: false,
                detail: format!("parent GPU {gpu} is out of service"),
            });
            return;
        }
        let saved_phase = match r.state {
            GpuState::Busy { job_id: jid, phase, .. } if jid == job_id => phase,
            _ => {
                cmds.push(Command::ParentGpuReleaseAck {
                    job_id,
                    ok: false,
                    detail: format!("parent job does not exclusively hold GPU {gpu}"),
                });
                return;
            }
        };
        let worker_incarnation = r.incarnation;
        (r.state, r.remaining_ms, r.last_step_ms) = (GpuState::Healthy { idle_since: at }, None, None);
        self.parent_suspended.insert(
            job_id,
            SuspendedParent {
                gpu,
                worker_incarnation,
                grant_token,
                saved_phase,
                waiting_reacquire: false,
            },
        );
        cmds.push(Command::ParentGpuReleaseAck { job_id, ok: true, detail: String::new() });
        self.pump_all(at, cmds);
    }

    fn on_parent_gpu_reacquire_requested(
        &mut self,
        at: Tick,
        job_id: JobId,
        grant_token: String,
        cmds: &mut Vec<Command>,
    ) {
        if let Some((_tok, reason)) = self.poisoned_parent_suspensions.remove(&job_id) {
            cmds.push(Command::ParentGpuReacquireFailed { job_id, grant_token, reason });
            return;
        }
        let Some(sp) = self.parent_suspended.get_mut(&job_id) else {
            cmds.push(Command::ParentGpuReacquireFailed {
                job_id,
                grant_token,
                reason: "parent GPU grant is not currently suspended".into(),
            });
            return;
        };
        if sp.grant_token != grant_token {
            cmds.push(Command::ParentGpuReacquireFailed {
                job_id,
                grant_token,
                reason: "grant_token mismatch".into(),
            });
            return;
        }
        if self.running.get(&job_id).is_none_or(|r| r.canceling.is_some()) {
            let sp = self.parent_suspended.remove(&job_id).expect("checked");
            cmds.push(Command::ParentGpuReacquireFailed {
                job_id,
                grant_token: sp.grant_token,
                reason: "parent run was canceled".into(),
            });
            return;
        }
        let gpu_ok = self
            .gpus
            .get(&sp.gpu)
            .is_some_and(|r| r.is_live() && r.incarnation == sp.worker_incarnation);
        if !gpu_ok {
            let sp = self.parent_suspended.remove(&job_id).expect("checked");
            cmds.push(Command::ParentGpuReacquireFailed {
                job_id,
                grant_token: sp.grant_token,
                reason: format!("parent GPU {} lost or worker restarted while suspended", sp.gpu),
            });
            return;
        }
        sp.waiting_reacquire = true;
        self.pump_all(at, cmds);
    }

    fn pump_parent_reacquires(&mut self, cmds: &mut Vec<Command>) {
        let ready: Vec<JobId> = self
            .parent_suspended
            .iter()
            .filter_map(|(&jid, sp)| {
                if !sp.waiting_reacquire {
                    return None;
                }
                let r = self.gpus.get(&sp.gpu)?;
                let avail = r.is_live()
                    && r.incarnation == sp.worker_incarnation
                    && matches!(r.state, GpuState::Healthy { .. })
                    && !self.aborting_init_gpus.contains_key(&sp.gpu);
                avail.then_some(jid)
            })
            .collect();
        for jid in ready {
            let Some(sp) = self.parent_suspended.get(&jid) else { continue };
            let still_healthy = self.gpus.get(&sp.gpu).is_some_and(|r| {
                r.is_live()
                    && r.incarnation == sp.worker_incarnation
                    && matches!(r.state, GpuState::Healthy { .. })
            });
            if !still_healthy {
                continue;
            }
            let sp = self.parent_suspended.remove(&jid).expect("checked");
            if let Some(r) = self.gpus.get_mut(&sp.gpu) {
                (r.state, r.remaining_ms, r.last_step_ms) = (
                    GpuState::Busy {
                        job_id: jid,
                        gang_gpus: vec![sp.gpu.clone()],
                        phase: sp.saved_phase,
                        yielding: false,
                    },
                    None,
                    None,
                );
            }
            cmds.push(Command::ParentGpuReacquired {
                job_id: jid,
                gpu: sp.gpu,
                worker_incarnation: sp.worker_incarnation,
                grant_token: sp.grant_token,
            });
        }
    }

    fn try_coreside_multiplexed_all(&mut self, at: Tick, cmds: &mut Vec<Command>) -> bool {
        let candidates: Vec<JobId> = self
            .queued
            .values()
            .filter(|e| {
                e.spec.is_multiplexed()
                    && !e.spec.model_key.is_empty()
                    && !self.job_already_waiting_comm_init(e.spec.id)
                    && self.effective_widths(&e.spec).contains(&1)
            })
            .map(|e| e.spec.id)
            .collect();
        let mut any = false;
        for jid in candidates {
            let Some(spec) = self.queued.get(&jid).map(|e| e.spec.clone()) else { continue };
            let Some(gpu) = self
                .ordered_gpus()
                .into_iter()
                .filter(|g| {
                    let r = &self.gpus[g];
                    r.is_live()
                        && r.concurrent_llm
                        && !self.coresident_by_gpu.contains_key(g)
                        && matches!(
                            &r.state,
                            GpuState::Busy { job_id, gang_gpus, yielding: false, .. }
                                if gang_gpus.len() == 1
                                    && self.running.get(job_id).is_some_and(|run| {
                                        run.spec.is_multiplexed()
                                            && run.spec.model_key == spec.model_key
                                            && run.canceling.is_none()
                                    })
                        )
                })
                .max_by_key(|g| (spec.preferred_gpus.contains(g), self.gpus[g].ordinal))
            else {
                continue;
            };
            if let Some(e) = self.queued.remove(&jid) {
                self.record_commit_fairness(&e.spec);
                self.dispatch_job_with_mode(
                    at,
                    e.spec,
                    vec![gpu],
                    None,
                    None,
                    DispatchMode::MultiplexedCoresident,
                    cmds,
                );
                any = true;
            }
        }
        any
    }

    fn running_to_runnable(&self, job_id: JobId, run: &RunningJob) -> RunnableJob {
        let r0 = run.gang_gpus.first().and_then(|g| self.gpus.get(g));
        let (phase, yielding) = match r0.map(|r| &r.state) {
            Some(GpuState::Busy { phase, yielding, .. }) => (*phase, *yielding),
            _ => (StagePhase::Encode, false),
        };
        let yieldable = self.running_job_is_yieldable_structurally(job_id, run);
        RunnableJob {
            id: job_id,
            priority: run.spec.priority.to_tier(),
            has_parked_gpu_ancestor: self.running_has_parked_gpu_ancestor(job_id),
            enqueued_at: run.spec.enqueued_at,
            model_key: run.spec.model_key.clone(),
            allowed_widths: run.spec.allowed_widths.clone(),
            is_gang_capable: run.spec.is_gang_capable,
            explicit_width: run.spec.explicit_width,
            workload_tokens: run.spec.workload_tokens,
            estimated_one_gpu_ms: run.spec.estimated_one_gpu_ms,
            cold_load_ms: run.spec.cold_load_ms,
            per_rank_vram_bytes: run.spec.per_rank_vram_bytes,
            per_rank_host_ram_bytes: run.spec.per_rank_host_ram_bytes,
            shared_slab_key: slab_key_for(&run.spec),
            shared_slab_bytes: run.spec.shared_slab_bytes,
            preferred_gpus: run.spec.preferred_gpus.clone(),
            total_steps: run.spec.total_steps.map(|t| t.min(u64::from(u32::MAX)) as u32),
            est_attach_warm_ms: run.spec.est_attach_warm_ms,
            est_attach_cold_ms: run.spec.est_attach_cold_ms,
            yield_count: run.yield_count,
            skips: 0,
            waiting_comm_init: false,
            prewarm_failed_gpus: run.prewarm_failed_gpus.clone(),
            state: JobRunState::Running {
                current_gpus: run.gang_gpus.clone(),
                phase,
                started_at: run.started_at,
                yielding,
                yielding_expand_target: run.yielding_expand_target.clone(),
                step_ms: r0.and_then(|r| r.last_step_ms),
                remaining_ms: r0.and_then(|r| r.remaining_ms),
                completed_steps: run.completed_steps,
                steps_in_current_attempt: run.steps_in_current_attempt,
                yieldable,
            },
        }
    }

    fn build_and_plan(&self, at: Tick) -> super::allocate::AllocationPlan {
        let mut fixed_host_ram_bytes = 0u64;
        let mut fixed_slabs = BTreeSet::new();

        // Parked parents retain their observed host RAM + shared slabs while suspended.
        for (&pid, sp) in &self.parent_suspended {
            let obs = self
                .gpus
                .get(&sp.gpu)
                .filter(|r| r.nvml_free.is_some())
                .map_or(0, |r| r.host_used);
            fixed_host_ram_bytes = fixed_host_ram_bytes.saturating_add(obs);
            if let Some(sid) = self.running.get(&pid).and_then(|r| r.slab_id.as_ref()) {
                if fixed_slabs.insert(sid.clone()) {
                    if let Some(&(bytes, _)) = self.shared_slabs.get(sid) {
                        fixed_host_ram_bytes = fixed_host_ram_bytes.saturating_add(bytes);
                    }
                }
            }
        }
        // Co-resident shared-LLM jobs and jobs mid-CommInit hold fixed host RAM outside `plan_allocation`.
        for run in self.running.values() {
            if run.coresident_on.is_some() {
                fixed_host_ram_bytes =
                    fixed_host_ram_bytes.saturating_add(run.spec.per_rank_host_ram_bytes);
                if let Some(ref sid) = run.slab_id {
                    if fixed_slabs.insert(sid.clone()) {
                        if let Some(&(bytes, _)) = self.shared_slabs.get(sid) {
                            fixed_host_ram_bytes = fixed_host_ram_bytes.saturating_add(bytes);
                        }
                    }
                }
            }
        }
        for (&jid, &bytes) in &self.host_ram_by_job {
            if !self.running.contains_key(&jid) {
                fixed_host_ram_bytes = fixed_host_ram_bytes.saturating_add(bytes);
                if let Some(spec) = self.waiting_spec(jid) {
                    if let Some(sid) = slab_key_for(spec) {
                        if fixed_slabs.insert(sid.clone()) {
                            if let Some(&(sb, _)) = self.shared_slabs.get(&sid) {
                                fixed_host_ram_bytes = fixed_host_ram_bytes.saturating_add(sb);
                            }
                        }
                    }
                }
            }
        }

        let gpu_slots: Vec<GpuSlot> = self
            .ordered_gpus()
            .into_iter()
            .filter_map(|g| {
                let r = &self.gpus[&g];
                if !r.is_live() || self.aborting_init_gpus.contains_key(&g) {
                    return None;
                }
                let has_parked = self.has_suspended_parent_on_gpu(&g);
                let (idle, draining_for, prewarming_for) = match r.state {
                    GpuState::Healthy { .. } => (true, None, None),
                    GpuState::DrainingForGang { target_job } => {
                        let comm_locked =
                            self.waiting_comm_key(target_job).is_some_and(|k| k.contains(&g));
                        (!comm_locked, Some(target_job), None)
                    }
                    GpuState::PrewarmingFor { job_id, started_at, .. } => {
                        (true, None, Some((job_id, started_at)))
                    }
                    _ => (false, None, None),
                };
                // Parked parents' host RAM is already in `fixed_host_ram_bytes` (cannot be reclaimed by child).
                let observed_host_used_bytes = if has_parked || r.nvml_free.is_none() {
                    0
                } else {
                    r.host_used
                };
                Some(GpuSlot {
                    gpu: g.clone(),
                    ordinal: r.ordinal,
                    total_vram_bytes: r.total_vram,
                    avail_vram_bytes: self.avail_vram_for_gpu(&g),
                    step_yield: r.step_yield,
                    warm_models: r.warm_models.clone(),
                    has_parked_parent: has_parked,
                    idle,
                    draining_for,
                    prewarming_for,
                    observed_host_used_bytes,
                })
            })
            .collect();

        let mut jobs = Vec::with_capacity(self.running.len() + self.paused.len() + self.queued.len());
        for (&jid, run) in &self.running {
            if self.parent_suspended.contains_key(&jid) || run.coresident_on.is_some() {
                continue;
            }
            jobs.push(self.running_to_runnable(jid, run));
        }
        for (&jid, p) in &self.paused {
            let remaining_one_gpu_ms = p.spec.estimated_one_gpu_ms.map(|ms| {
                if p.total_steps > 0 && p.next_step < p.total_steps {
                    let rem = u64::from(p.total_steps - p.next_step);
                    ms.saturating_mul(rem).div_ceil(u64::from(p.total_steps)).max(1)
                } else {
                    ms
                }
            });
            jobs.push(RunnableJob {
                id: jid,
                priority: p.spec.priority.to_tier(),
                has_parked_gpu_ancestor: self.has_parked_gpu_ancestor(&p.spec),
                enqueued_at: p.spec.enqueued_at,
                model_key: p.spec.model_key.clone(),
                allowed_widths: p.spec.allowed_widths.clone(),
                is_gang_capable: p.spec.is_gang_capable,
                explicit_width: p.spec.explicit_width,
                workload_tokens: p.spec.workload_tokens,
                estimated_one_gpu_ms: remaining_one_gpu_ms,
                cold_load_ms: p.spec.cold_load_ms,
                per_rank_vram_bytes: p.spec.per_rank_vram_bytes,
                per_rank_host_ram_bytes: p.spec.per_rank_host_ram_bytes,
                shared_slab_key: slab_key_for(&p.spec),
                shared_slab_bytes: p.spec.shared_slab_bytes,
                preferred_gpus: p.spec.preferred_gpus.clone(),
                total_steps: Some(p.total_steps).filter(|&t| t > 0).or_else(|| {
                    p.spec.total_steps.map(|t| t.min(u64::from(u32::MAX)) as u32)
                }),
                est_attach_warm_ms: p.spec.est_attach_warm_ms,
                est_attach_cold_ms: p.spec.est_attach_cold_ms,
                yield_count: p.yield_count,
                skips: 0,
                waiting_comm_init: self.job_already_waiting_comm_init(jid),
                prewarm_failed_gpus: BTreeSet::new(),
                state: JobRunState::Paused {
                    next_step: p.next_step,
                    total_steps: p.total_steps,
                    paused_at: p.paused_at,
                },
            });
        }
        for (&jid, e) in &self.queued {
            jobs.push(RunnableJob {
                id: jid,
                priority: e.spec.priority.to_tier(),
                has_parked_gpu_ancestor: self.has_parked_gpu_ancestor(&e.spec),
                enqueued_at: e.spec.enqueued_at,
                model_key: e.spec.model_key.clone(),
                allowed_widths: e.spec.allowed_widths.clone(),
                is_gang_capable: e.spec.is_gang_capable,
                explicit_width: e.spec.explicit_width,
                workload_tokens: e.spec.workload_tokens,
                estimated_one_gpu_ms: e.spec.estimated_one_gpu_ms,
                cold_load_ms: e.spec.cold_load_ms,
                per_rank_vram_bytes: e.spec.per_rank_vram_bytes,
                per_rank_host_ram_bytes: e.spec.per_rank_host_ram_bytes,
                shared_slab_key: slab_key_for(&e.spec),
                shared_slab_bytes: e.spec.shared_slab_bytes,
                preferred_gpus: e.spec.preferred_gpus.clone(),
                total_steps: e.spec.total_steps.map(|t| t.min(u64::from(u32::MAX)) as u32),
                est_attach_warm_ms: e.spec.est_attach_warm_ms,
                est_attach_cold_ms: e.spec.est_attach_cold_ms,
                yield_count: 0,
                skips: e.skips,
                waiting_comm_init: self.job_already_waiting_comm_init(jid),
                prewarm_failed_gpus: BTreeSet::new(),
                state: JobRunState::Queued,
            });
        }

        let ready_comms = self
            .comms
            .iter()
            .filter_map(|(k, st)| matches!(st, CommState::Ready { .. }).then(|| k.clone()))
            .collect();
        let aborting_comms = self
            .comms
            .iter()
            .filter_map(|(k, st)| matches!(st, CommState::Aborting { .. }).then(|| k.clone()))
            .collect();

        let alloc_ctx = AllocationContext {
            topology: self.topology.clone(),
            total_cluster_gpus: self.gpus.len() as u32,
            high_consecutive: self.interactive_consecutive,
            host_budget_limit_bytes: self.host_budget_limit_bytes,
            fixed_host_ram_bytes,
            fixed_slabs,
            ready_comms,
            aborting_comms,
            last_non_interactive_model: self.last_non_interactive_model.clone(),
            per_model_served: self.per_model_served.clone(),
            max_coalesce_batch: MAX_COALESCE_BATCH,
            max_starve_skips: MAX_STARVE_SKIPS,
            max_starve_age_ms: MAX_STARVE_AGE_MS,
        };
        plan_allocation(&gpu_slots, &jobs, &alloc_ctx, at)
    }

    pub(super) fn pump(&mut self, at: Tick, cmds: &mut Vec<Command>) {
        loop {
            self.pump_parent_reacquires(cmds);
            if self.fail_blocked_parked_children(at, cmds) {
                continue;
            }
            let mut made_progress = false;
            let plan = self.build_and_plan(at);

            // Reconcile soft `PrewarmingFor` reservations FIRST so preempted/obsolete prewarms
            // emit `CancelPrewarmWorker` strictly before any higher-priority `DispatchGangRank`!
            let mut desired_prewarms: BTreeMap<PhysicalGpuId, (JobId, String)> = BTreeMap::new();
            for pd in &plan.prewarms {
                for g in &pd.prewarm_gpus {
                    desired_prewarms.insert(g.clone(), (pd.job_id, pd.model_key.clone()));
                }
            }
            let mut claimed_for_other: BTreeMap<PhysicalGpuId, JobId> = BTreeMap::new();
            for (jid, gang) in &plan.dispatches {
                for g in gang {
                    claimed_for_other.insert(g.clone(), *jid);
                }
            }
            for (g, &jid) in &plan.drains {
                claimed_for_other.entry(g.clone()).or_insert(jid);
            }
            for (gpu, r) in &mut self.gpus {
                let stale = match &r.state {
                    GpuState::PrewarmingFor { job_id, model_key, prewarm_id, .. }
                        if desired_prewarms.get(gpu) != Some(&(*job_id, model_key.clone())) =>
                    {
                        Some((*job_id, model_key.clone(), *prewarm_id, r.is_live(), r.incarnation))
                    }
                    _ => None,
                };
                if let Some((job_id, model_key, prewarm_id, live, worker_incarnation)) = stale {
                    r.state = GpuState::Healthy { idle_since: at };
                    if live {
                        let reason = if claimed_for_other.get(gpu).is_some_and(|&cid| cid != job_id) {
                            "preempted_for_higher_priority"
                        } else if !self.running.contains_key(&job_id) {
                            "job_ended"
                        } else {
                            "expand_no_longer_beneficial"
                        };
                        cmds.push(Command::CancelPrewarmWorker {
                            job_id,
                            gpu: gpu.clone(),
                            worker_incarnation,
                            model_key,
                            prewarm_id,
                            reason: reason.to_owned(),
                        });
                    }
                }
            }

            // Sync soft `DrainingForGang` marks without disturbing active CommInit reservations.
            let active_comm_drains: BTreeSet<(PhysicalGpuId, JobId)> = self
                .gpus
                .iter()
                .filter_map(|(gpu, r)| {
                    let GpuState::DrainingForGang { target_job } = r.state else { return None };
                    self.waiting_comm_key(target_job)
                        .is_some_and(|k| k.contains(gpu))
                        .then(|| (gpu.clone(), target_job))
                })
                .collect();
            for (gpu, r) in &mut self.gpus {
                if let GpuState::DrainingForGang { target_job } = r.state {
                    if !active_comm_drains.contains(&(gpu.clone(), target_job))
                        && plan.drains.get(gpu) != Some(&target_job)
                    {
                        r.state = GpuState::Healthy { idle_since: at };
                    }
                }
            }
            for (gpu, &target_job) in &plan.drains {
                if let Some(r) = self
                    .gpus
                    .get_mut(gpu)
                    .filter(|r| matches!(r.state, GpuState::Healthy { .. }))
                {
                    r.state = GpuState::DrainingForGang { target_job };
                }
            }

            // Start newly requested overlapped joining-GPU prewarms (`cr-497`).
            for (gpu, (job_id, model_key)) in desired_prewarms {
                let can_start = self
                    .gpus
                    .get(&gpu)
                    .is_some_and(|r| r.is_live() && matches!(r.state, GpuState::Healthy { .. }));
                if can_start {
                    self.next_prewarm_id = self.next_prewarm_id.saturating_add(1);
                    let prewarm_id = self.next_prewarm_id;
                    let r = self.gpus.get_mut(&gpu).expect("checked");
                    let worker_incarnation = r.incarnation;
                    r.state = GpuState::PrewarmingFor {
                        job_id,
                        model_key: model_key.clone(),
                        prewarm_id,
                        started_at: at,
                    };
                    cmds.push(Command::PrewarmWorker {
                        job_id,
                        gpu,
                        worker_incarnation,
                        model_key,
                        prewarm_id,
                    });
                }
            }

            // Emit cooperative step-boundary yields to rank 0 ONLY.
            for yd in plan.yields {
                if let Some(run) = self.running.get_mut(&yd.job_id) {
                    run.yielding_expand_target = (yd.reason == YieldReason::ExpandIntoIdleGpus)
                        .then_some(yd.target_gpus.clone());
                    let gang_gpus = run.gang_gpus.clone();
                    for g in &gang_gpus {
                        if let Some(r) = self.gpus.get_mut(g) {
                            if let GpuState::Busy { job_id: jid, yielding, .. } = &mut r.state {
                                if *jid == yd.job_id {
                                    *yielding = true;
                                }
                            }
                        }
                    }
                    if let Some(r0) = gang_gpus.first() {
                        if let Some(r) = self.gpus.get(r0).filter(|r| r.is_live()) {
                            cmds.push(Command::YieldWorkerJob {
                                job_id: yd.job_id,
                                attempt_id: run.attempt_id,
                                gpu: r0.clone(),
                                worker_incarnation: r.incarnation,
                                reason: yd.reason.as_str().to_owned(),
                            });
                        }
                    }
                }
            }

            // Dispatch immediately-ready placements or initiate serialized NCCL comm bootstrap.
            for (job_id, gang) in plan.dispatches {
                if gang.is_empty()
                    || !self.is_waiting_job(job_id)
                    || self.job_already_waiting_comm_init(job_id)
                {
                    continue;
                }
                let spec_for_check = self.waiting_spec(job_id).expect("checked").clone();
                if !self.host_ram_fits_on_gpus(&spec_for_check, &gang, gang.len()) {
                    continue;
                }
                self.record_commit_fairness(&spec_for_check);
                made_progress = true;
                if gang.len() <= 1 {
                    let (spec, resume) = self.take_waiting_job(job_id).expect("checked");
                    self.dispatch_job(at, spec, gang, None, resume, cmds);
                    continue;
                }
                let key = CommKey::new(gang);
                if let Some(&CommState::Ready { comm_id, comm_generation, .. }) = self.comms.get(&key) {
                    let (spec, resume) = self.take_waiting_job(job_id).expect("checked");
                    self.dispatch_job(
                        at,
                        spec,
                        key.0,
                        Some((comm_id, comm_generation)),
                        resume,
                        cmds,
                    );
                } else {
                    self.release_drain_for(at, job_id);
                    for g in &key.0 {
                        if let Some(r) = self.gpus.get_mut(g) {
                            r.state = GpuState::DrainingForGang { target_job: job_id };
                        }
                    }
                    self.reserve_job_host_ram(&spec_for_check, key.len());
                    self.pending_comm_inits.push_back(PendingCommInit { key, job_id });
                    self.pump_pending_comm_inits(at, cmds);
                }
            }

            if self.try_coreside_multiplexed_all(at, cmds) {
                made_progress = true;
            }

            let broke_deadlock = self.break_parked_parent_deadlocks(at, cmds);
            if !made_progress && !broke_deadlock {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use executor_api::{GpuResidency, ResidentModel};

    const GIB: u64 = 1 << 30;
    fn gpu(n: u32) -> PhysicalGpuId {
        PhysicalGpuId::new(format!("GPU-{n}"))
    }
    fn boot(n: u32, topology: PairwiseTopology, vram_gib: u64, host_gib: u64) -> Core {
        let mut c = Core::new();
        let gpus = (0..n)
            .map(|i| GpuDeviceInfo {
                gpu: gpu(i),
                ordinal: i,
                total_vram_bytes: vram_gib * GIB,
            })
            .collect();
        assert_eq!(
            c.apply(
                Tick(0),
                Event::BootTopology {
                    gpus,
                    topology,
                    host_budget_limit_bytes: host_gib * GIB,
                },
            )
            .len(),
            n as usize
        );
        for i in 0..n {
            let _ = c.apply(
                Tick(1),
                Event::WorkerRegistered {
                    gpu: gpu(i),
                    worker_incarnation: 1,
                    step_yield: true,
                    nccl_version: 23203,
                },
            );
        }
        c
    }
    fn job(id: u64, priority: JobPriority, model: &str, widths: Vec<u32>) -> JobSpec {
        JobSpec {
            id: JobId(id),
            priority,
            model_key: model.into(),
            allowed_widths: widths.clone(),
            is_gang_capable: widths.iter().any(|&w| w > 1),
            per_rank_vram_bytes: 8 * GIB,
            per_rank_host_ram_bytes: 2 * GIB,
            ..JobSpec::default()
        }
    }
    fn warm(c: &mut Core, n: u32, model: &str, free_gib: u64) {
        let _ = c.apply(
            Tick(2),
            Event::ResidencyReport {
                gpu: gpu(n),
                worker_incarnation: 1,
                residency: GpuResidency {
                    gpu: gpu(n),
                    local_ordinal: n,
                    worker_incarnation: 1,
                    nvml_free_bytes: free_gib * GIB,
                    varena_reclaimable_bytes: 8 * GIB,
                    resident_models: vec![ResidentModel {
                        construction: model.into(),
                        gpu: n,
                        tier: ResidencyTier::Gpu,
                        ..Default::default()
                    }],
                    ..Default::default()
                },
            },
        );
    }
    fn dispatched(cmds: &[Command]) -> Vec<JobId> {
        cmds.iter()
            .filter_map(|c| match c {
                Command::DispatchGangRank { job_id, rank: 0, .. } => Some(*job_id),
                _ => None,
            })
            .collect()
    }
    fn finish_comm(c: &mut Core, t: u64, mint_cmds: &[Command]) -> (u64, u64, Vec<Command>) {
        let (cid, cgen, gpus) = match &mint_cmds[0] {
            Command::MintNcclUniqueId { comm_id, comm_generation, gang_gpus, .. } => {
                (*comm_id, *comm_generation, gang_gpus.clone())
            }
            o => panic!("expected Mint, got {o:?}"),
        };
        assert_eq!(
            c.apply(
                Tick(t),
                Event::NcclUniqueIdMinted {
                    comm_id: cid,
                    comm_generation: cgen,
                    gang_gpus: gpus.clone(),
                    unique_id_b64: "U".into(),
                    worker_incarnation: 1,
                },
            )
            .len(),
            gpus.len()
        );
        (
            cid,
            cgen,
            gpus.iter()
                .flat_map(|g| {
                    c.apply(
                        Tick(t + 1),
                        Event::NcclCommReady {
                            comm_id: cid,
                            comm_generation: cgen,
                            gang_gpus: gpus.clone(),
                            gpu: g.clone(),
                            worker_incarnation: 1,
                            comm_vram_bytes: 64 << 20,
                        },
                    )
                })
                .collect(),
        )
    }

    // --- Unified Scheduler Core E2E State-Machine Tests (`cr-497`) ---

    #[test]
    fn unified_1gpu_regular_pause_high_resume_with_checkpoint() {
        let mut c = boot(1, PairwiseTopology::SingleGpu, 24, 64);
        let mut reg = job(1, JobPriority::Normal, "minimax-h3", vec![1]);
        reg.total_steps = Some(20);
        let init_cmds = c.apply(Tick(10), Event::SubmitJob(reg));
        assert_eq!(dispatched(&init_cmds), vec![JobId(1)]);
        let init_attempt = init_cmds.iter().find_map(|x| match x {
            Command::DispatchGangRank { job_id: JobId(1), attempt_id, .. } => Some(*attempt_id),
            _ => None,
        }).expect("initial attempt_id");
        let _ = c.apply(
            Tick(11),
            Event::JobProgress {
                job_id: JobId(1),
                gpu: gpu(0),
                phase: StagePhase::Denoise,
                step_ms: Some(1_500),
                remaining_ms: Some(27_000),
            },
        );
        // High arrives -> emits YieldWorkerJob on rank 0 (GPU-0) fenced with `init_attempt`.
        let ycmds = c.apply(Tick(12), Event::SubmitJob(job(2, JobPriority::Interactive, "qwen35", vec![1])));
        assert!(ycmds.iter().any(|x| matches!(
            x,
            Command::YieldWorkerJob { job_id: JobId(1), attempt_id, gpu: g, .. }
                if *attempt_id == init_attempt && *g == gpu(0)
        )));
        assert!(c.is_job_yielding(JobId(1)));
        assert!(dispatched(&ycmds).is_empty());

        // Job 1 finishes current step and pauses -> Job 2 IMMEDIATELY dispatches on GPU-0!
        let ckpt = PathBuf::from("/spool/job-1-step-3.bin");
        let pcmds = c.apply(
            Tick(13),
            Event::JobPaused {
                job_id: JobId(1),
                checkpoint_path: Some(ckpt.clone()),
                next_step: 3,
                total_steps: 20,
            },
        );
        assert!(c.is_job_paused(JobId(1)));
        assert_eq!(dispatched(&pcmds), vec![JobId(2)]);

        // Job 2 finishes -> Job 1 resumes seamlessly with `resume_checkpoint: Some(ckpt)` and a strictly newer `attempt_id`!
        let rcmds = c.apply(Tick(20), Event::JobFinished { job_id: JobId(2), ok: true, detail: String::new() });
        assert!(rcmds.iter().any(|x| matches!(
            x,
            Command::DispatchGangRank { job_id: JobId(1), attempt_id, rank: 0, resume_checkpoint: Some(p), .. }
                if *attempt_id > init_attempt && p == &ckpt
        )));
        assert!(!c.is_job_paused(JobId(1)));
    }

    #[test]
    fn unified_4gpu_regular_shrinks_4_to_2_for_high_and_reexpands_2_to_4() {
        let mut c = boot(4, PairwiseTopology::NvSwitchFull, 48, 256);
        for i in 0..4 {
            warm(&mut c, i, "minimax-h3", 40);
        }
        let mut reg = job(1, JobPriority::Normal, "minimax-h3", vec![1, 2, 4]);
        (reg.total_steps, reg.workload_tokens, reg.estimated_one_gpu_ms) = (Some(20), 60_000, Some(120_000));
        let m4 = c.apply(Tick(10), Event::SubmitJob(reg));
        let (_, _, d4) = finish_comm(&mut c, 11, &m4);
        assert_eq!(dispatched(&d4), vec![JobId(1)]);
        let _ = c.apply(
            Tick(15),
            Event::JobProgress {
                job_id: JobId(1),
                gpu: gpu(0),
                phase: StagePhase::Denoise,
                step_ms: Some(1_500),
                remaining_ms: Some(27_000),
            },
        );

        // 2-GPU High arrives -> Regular yields ONCE (sent ONLY to rank 0 GPU-0)!
        let ycmds = c.apply(Tick(20), Event::SubmitJob(job(2, JobPriority::Interactive, "high2", vec![2])));
        assert_eq!(
            ycmds.iter().filter(|x| matches!(x, Command::YieldWorkerJob { job_id: JobId(1), gpu: g, .. } if *g == gpu(0))).count(),
            1
        );

        // Regular pauses at step 4 -> High gets [2, 3], Regular resumes on [0, 1] (keeping rank 0)!
        let ckpt = PathBuf::from("/spool/job-1-step-4.bin");
        let pcmds = c.apply(
            Tick(25),
            Event::JobPaused {
                job_id: JobId(1),
                checkpoint_path: Some(ckpt.clone()),
                next_step: 4,
                total_steps: 20,
            },
        );
        // High mints comm [2, 3] first; Regular [0, 1] queues behind serialized comm init!
        let m_high: Vec<_> = pcmds.iter().filter(|x| matches!(x, Command::MintNcclUniqueId { .. })).cloned().collect();
        assert_eq!(m_high.len(), 1);
        let (_, _, after_high_comm) = finish_comm(&mut c, 26, &m_high);
        assert!(after_high_comm.iter().any(|x| matches!(x, Command::DispatchGangRank { job_id: JobId(2), gang_gpus, .. } if *gang_gpus == vec![gpu(2), gpu(3)])));
        let m_reg2: Vec<_> = after_high_comm.iter().filter(|x| matches!(x, Command::MintNcclUniqueId { .. })).cloned().collect();
        assert_eq!(m_reg2.len(), 1);
        let (_, _, after_reg2) = finish_comm(&mut c, 28, &m_reg2);
        assert!(after_reg2.iter().any(|x| matches!(
            x,
            Command::DispatchGangRank { job_id: JobId(1), rank: 0, gang_gpus, resume_checkpoint: Some(p), .. }
                if *gang_gpus == vec![gpu(0), gpu(1)] && p == &ckpt
        )));
        assert!(after_reg2.iter().any(|x| matches!(
            x,
            Command::DispatchGangRank { job_id: JobId(1), rank: 1, resume_checkpoint: None, .. }
        )));

        // Regular completes 1 step on [0, 1] (satisfies MIN_RUN_STEPS_BEFORE_REPAUSE), then High finishes!
        let _ = c.apply(
            Tick(35),
            Event::JobProgress {
                job_id: JobId(1),
                gpu: gpu(0),
                phase: StagePhase::Denoise,
                step_ms: Some(2_500),
                remaining_ms: Some(35_000),
            },
        );
        let exp_cmds = c.apply(Tick(40), Event::JobFinished { job_id: JobId(2), ok: true, detail: String::new() });
        assert!(exp_cmds.iter().any(|x| matches!(x, Command::YieldWorkerJob { job_id: JobId(1), reason, .. } if reason == "expand_into_idle_gpus")));

        // Regular pauses at step 6 -> comm [0, 1, 2, 3] is ALREADY Ready -> dispatches IMMEDIATELY on 4 GPUs!
        let ckpt2 = PathBuf::from("/spool/job-1-step-6.bin");
        let reexp = c.apply(
            Tick(45),
            Event::JobPaused {
                job_id: JobId(1),
                checkpoint_path: Some(ckpt2.clone()),
                next_step: 6,
                total_steps: 20,
            },
        );
        assert!(reexp.iter().any(|x| matches!(
            x,
            Command::DispatchGangRank { job_id: JobId(1), rank: 0, world_size: 4, resume_checkpoint: Some(p), .. } if p == &ckpt2
        )));
    }

    #[test]
    fn unified_4gpu_full_gang_pause_for_4gpu_high_and_resume() {
        let mut c = boot(4, PairwiseTopology::NvSwitchFull, 48, 256);
        let mut reg = job(1, JobPriority::Normal, "minimax-h3", vec![1, 2, 4]);
        reg.total_steps = Some(20);
        let m4 = c.apply(Tick(10), Event::SubmitJob(reg));
        let _ = finish_comm(&mut c, 11, &m4);
        let _ = c.apply(
            Tick(15),
            Event::JobProgress {
                job_id: JobId(1),
                gpu: gpu(0),
                phase: StagePhase::Denoise,
                step_ms: Some(1_500),
                remaining_ms: Some(27_000),
            },
        );
        // 4-GPU High pauses entire 4-GPU Regular gang (`[0,1,2,3] -> []`).
        let y = c.apply(Tick(20), Event::SubmitJob(job(2, JobPriority::Interactive, "high4", vec![4])));
        assert!(y.iter().any(|x| matches!(x, Command::YieldWorkerJob { job_id: JobId(1), reason, .. } if reason == "pause_for_higher_priority")));
        let ckpt = PathBuf::from("/spool/job-1-step-4.bin");
        let p = c.apply(
            Tick(25),
            Event::JobPaused { job_id: JobId(1), checkpoint_path: Some(ckpt.clone()), next_step: 4, total_steps: 20 },
        );
        // Comm [0,1,2,3] is already cached Ready -> High 4-GPU dispatches immediately!
        assert!(p.iter().any(|x| matches!(x, Command::DispatchGangRank { job_id: JobId(2), rank: 0, world_size: 4, .. })));
        assert!(c.is_job_paused(JobId(1)));
        // High finishes -> Regular immediately resumes on all 4 GPUs!
        let r = c.apply(Tick(40), Event::JobFinished { job_id: JobId(2), ok: true, detail: String::new() });
        assert!(r.iter().any(|x| matches!(
            x,
            Command::DispatchGangRank { job_id: JobId(1), rank: 0, world_size: 4, resume_checkpoint: Some(p), .. } if p == &ckpt
        )));
    }

    #[test]
    fn unified_2gpu_opportunistic_expand_1_to_2_and_flex_yield() {
        // 1. 2 GPUs: GPU 0 busy with short job, H3 starts on GPU 1, GPU 0 frees -> H3 expands [1] -> [0, 1].
        let mut c = boot(2, PairwiseTopology::NvSwitchFull, 48, 128);
        warm(&mut c, 0, "minimax-h3", 40);
        warm(&mut c, 1, "minimax-h3", 40);
        let mut blk = job(1, JobPriority::Normal, "img", vec![1]);
        blk.preferred_gpus = vec![gpu(0)];
        assert_eq!(dispatched(&c.apply(Tick(10), Event::SubmitJob(blk))), vec![JobId(1)]);
        let mut h3 = job(2, JobPriority::Normal, "minimax-h3", vec![1, 2]);
        (h3.total_steps, h3.workload_tokens) = (Some(20), 60_000);
        assert_eq!(dispatched(&c.apply(Tick(11), Event::SubmitJob(h3))), vec![JobId(2)]);
        let _ = c.apply(
            Tick(12),
            Event::JobProgress { job_id: JobId(2), gpu: gpu(1), phase: StagePhase::Denoise, step_ms: Some(2_000), remaining_ms: Some(36_000) },
        );
        let fin1 = c.apply(Tick(15), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() });
        assert!(fin1.iter().any(|x| matches!(x, Command::YieldWorkerJob { job_id: JobId(2), gpu: g, reason, .. } if *g == gpu(1) && reason == "expand_into_idle_gpus")));
        assert_eq!(c.gpu_state(&gpu(0)), Some(&GpuState::DrainingForGang { target_job: JobId(2) }));
        let ckpt = PathBuf::from("/spool/h3-step-2.bin");
        let p = c.apply(Tick(18), Event::JobPaused { job_id: JobId(2), checkpoint_path: Some(ckpt.clone()), next_step: 2, total_steps: 20 });
        let (_, _, exp_d) = finish_comm(&mut c, 19, &p);
        assert!(exp_d.iter().any(|x| matches!(
            x,
            Command::DispatchGangRank { job_id: JobId(2), rank: 0, world_size: 2, resume_checkpoint: Some(p), .. } if p == &ckpt
        )));

        // 2. Flex yields immediately for Regular, and Regular never shrinks for peer Regular!
        let mut f = boot(2, PairwiseTopology::NvSwitchFull, 48, 128);
        let mut flex = job(10, JobPriority::Background, "batch", vec![1, 2]);
        flex.total_steps = Some(20);
        let mf = f.apply(Tick(10), Event::SubmitJob(flex));
        let _ = finish_comm(&mut f, 11, &mf);
        let _ = f.apply(
            Tick(12),
            Event::JobProgress { job_id: JobId(10), gpu: gpu(0), phase: StagePhase::Denoise, step_ms: Some(2_000), remaining_ms: Some(36_000) },
        );
        let y_flex = f.apply(Tick(15), Event::SubmitJob(job(11, JobPriority::Normal, "user", vec![1, 2])));
        assert!(y_flex.iter().any(|x| matches!(x, Command::YieldWorkerJob { job_id: JobId(10), .. })));
    }

    #[test]
    fn unified_cancel_while_paused_and_gpu_fault_while_paused_recovery() {
        // 1. Cancel-while-paused emits FailJob cleanly and removes from paused pool.
        let mut c = boot(1, PairwiseTopology::SingleGpu, 24, 64);
        let mut reg = job(1, JobPriority::Normal, "h3", vec![1]);
        reg.total_steps = Some(20);
        let _ = c.apply(Tick(10), Event::SubmitJob(reg));
        let _ = c.apply(Tick(11), Event::JobProgress { job_id: JobId(1), gpu: gpu(0), phase: StagePhase::Denoise, step_ms: Some(2_000), remaining_ms: Some(36_000) });
        let _ = c.apply(Tick(12), Event::SubmitJob(job(2, JobPriority::Interactive, "q", vec![1])));
        let _ = c.apply(Tick(13), Event::JobPaused { job_id: JobId(1), checkpoint_path: Some(PathBuf::from("/spool/p1.bin")), next_step: 2, total_steps: 20 });
        assert!(c.is_job_paused(JobId(1)));
        let cancel_cmds = c.apply(Tick(14), Event::CancelJob { job_id: JobId(1), reason: "user_cancel".into() });
        assert_eq!(cancel_cmds, vec![Command::FailJob { job_id: JobId(1), reason: "user_cancel".into() }]);
        assert!(!c.is_job_paused(JobId(1)));
        assert_eq!(c.paused_len(), 0);

        // 2. GPU fault while paused: 2-GPU job paused for 2-GPU High; GPU 1 faults while paused;
        //    High fails on GPU 1 fault, and paused Job 1 AUTOMATICALLY resumes on surviving GPU 0!
        let mut f = boot(2, PairwiseTopology::NvSwitchFull, 48, 128);
        let mut reg2 = job(10, JobPriority::Normal, "h3", vec![1, 2]);
        reg2.total_steps = Some(20);
        let m = f.apply(Tick(10), Event::SubmitJob(reg2));
        let _ = finish_comm(&mut f, 11, &m);
        let _ = f.apply(Tick(12), Event::JobProgress { job_id: JobId(10), gpu: gpu(0), phase: StagePhase::Denoise, step_ms: Some(2_000), remaining_ms: Some(36_000) });
        let _ = f.apply(Tick(15), Event::SubmitJob(job(11, JobPriority::Interactive, "h2", vec![2])));
        let ckpt = PathBuf::from("/spool/reg2.bin");
        let _ = f.apply(Tick(18), Event::JobPaused { job_id: JobId(10), checkpoint_path: Some(ckpt.clone()), next_step: 4, total_steps: 20 });
        assert!(f.is_job_paused(JobId(10)));
        let fault_cmds = f.apply(Tick(20), Event::GpuFault { gpu: gpu(1), reason: "xid_79".into() });
        assert!(fault_cmds.iter().any(|x| matches!(x, Command::FailJob { job_id: JobId(11), .. })));
        assert!(!fault_cmds.iter().any(|x| matches!(x, Command::FailJob { job_id: JobId(10), .. })), "paused job must survive GPU-1 fault");
        assert!(fault_cmds.iter().any(|x| matches!(
            x,
            Command::DispatchGangRank { job_id: JobId(10), gpu: g, world_size: 1, resume_checkpoint: Some(p), .. }
                if *g == gpu(0) && p == &ckpt
        )), "paused job must resume on surviving GPU 0: {fault_cmds:?}");
    }

    #[test]
    fn fairness_per_slot_interactive_cap_starvation_age_and_bounded_coalescing() {
        let mut c = boot(2, PairwiseTopology::NvSwitchFull, 48, 64);
        c.interactive_consecutive = 3;
        for i in 0..2 {
            let _ = c.apply(Tick(5), Event::GpuFault { gpu: gpu(i), reason: "hold".into() });
        }
        for (t, id, p, m) in [
            (6, 100, JobPriority::Normal, "h3"),
            (7, 101, JobPriority::Interactive, "q"),
            (8, 102, JobPriority::Interactive, "q"),
        ] {
            let _ = c.apply(Tick(t), Event::SubmitJob(job(id, p, m, vec![1])));
        }
        c.gpus.get_mut(&gpu(0)).unwrap().state = GpuState::Healthy { idle_since: Tick(9) };
        assert_eq!(dispatched(&c.apply(Tick(10), Event::GpuRecovered { gpu: gpu(1) })), vec![JobId(101), JobId(100)]);

        let mut bg = boot(1, PairwiseTopology::SingleGpu, 48, 64);
        for (t, id, p, m) in [
            (0, 1, JobPriority::Normal, "m"),
            (1, 2, JobPriority::Background, "bg"),
            (120_001, 3, JobPriority::Interactive, "q"),
        ] {
            let _ = bg.apply(Tick(t), Event::SubmitJob(job(id, p, m, vec![1])));
        }
        assert_eq!(dispatched(&bg.apply(Tick(120_002), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() })), vec![JobId(2)]);

        let mut coal = boot(1, PairwiseTopology::SingleGpu, 48, 64);
        warm(&mut coal, 0, "A", 40);
        for (t, id, m) in [(10, 1, "A"), (11, 99, "B"), (12, 2, "A"), (13, 3, "A"), (14, 4, "A"), (15, 5, "A")] {
            let _ = coal.apply(Tick(t), Event::SubmitJob(job(id, JobPriority::Normal, m, vec![1])));
        }
        let (mut order, mut prev) = (vec![JobId(1)], JobId(1));
        for s in 0..5 {
            prev = dispatched(&coal.apply(Tick(100 + s), Event::JobFinished { job_id: prev, ok: true, detail: String::new() }))[0];
            order.push(prev);
        }
        assert_eq!(order, vec![JobId(1), JobId(2), JobId(3), JobId(4), JobId(99), JobId(5)]);

        let mut age = boot(1, PairwiseTopology::SingleGpu, 48, 64);
        warm(&mut age, 0, "A", 40);
        for (t, id, m) in [(10, 1, "A"), (11, 50, "B"), (12, 2, "A")] {
            let _ = age.apply(Tick(t), Event::SubmitJob(job(id, JobPriority::Normal, m, vec![1])));
        }
        assert_eq!(dispatched(&age.apply(Tick(60_020), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() })), vec![JobId(50)]);
    }

    #[test]
    fn gang_placement_islands_arbitrary_subsets_and_pro80_four_gpu_expansion() {
        let mut isl = boot(4, PairwiseTopology::NvLinkIslands { islands: vec![vec![gpu(0), gpu(1)], vec![gpu(2), gpu(3)]] }, 80, 128);
        let _ = isl.apply(Tick(5), Event::SubmitJob(job(1, JobPriority::Normal, "te", vec![1])));
        assert!(isl.apply(Tick(6), Event::SubmitJob(job(2, JobPriority::Normal, "h3", vec![2]))).iter().any(|c| matches!(c, Command::MintNcclUniqueId { gang_gpus, .. } if *gang_gpus == vec![gpu(2), gpu(3)])));
        for topo in [PairwiseTopology::NvSwitchFull, PairwiseTopology::PcieOnly] {
            let mut c = boot(4, topo, 80, 128);
            for (id, g) in [(1, gpu(0)), (2, gpu(3))] {
                let mut j = job(id, JobPriority::Normal, "x", vec![1]);
                j.preferred_gpus = vec![g];
                let _ = c.apply(Tick(5), Event::SubmitJob(j));
            }
            assert!(c.apply(Tick(6), Event::SubmitJob(job(3, JobPriority::Normal, "h3", vec![2]))).iter().any(|c| matches!(c, Command::MintNcclUniqueId { gang_gpus, .. } if *gang_gpus == vec![gpu(1), gpu(2)])));
        }
        let mut p80 = boot(4, PairwiseTopology::NvSwitchFull, 80, 128);
        for (i, m) in [(0, "minimax-h3"), (1, "minimax-h3"), (2, "qwen4"), (3, "qwen4")] {
            warm(&mut p80, i, m, 60);
        }
        let mut h3 = job(7, JobPriority::Normal, "minimax-h3", vec![1, 2, 4]);
        (h3.estimated_one_gpu_ms, h3.workload_tokens, h3.cold_load_ms) = (Some(120_000), 60_000, 5_000);
        assert!(p80.apply(Tick(10), Event::SubmitJob(h3)).iter().any(|c| matches!(c, Command::MintNcclUniqueId { gang_gpus, .. } if *gang_gpus == vec![gpu(0), gpu(1), gpu(2), gpu(3)])));
    }

    #[test]
    fn safe_gang_drain_barrier_never_starves_on_impossible_width4() {
        let mut c = boot(4, PairwiseTopology::NvSwitchFull, 24, 32);
        let _ = c.apply(Tick(5), Event::GpuFault { gpu: gpu(3), reason: "xid".into() });
        for (t, id, w) in [(6, 1, 1), (7, 2, 4)] {
            let _ = c.apply(Tick(t), Event::SubmitJob(job(id, JobPriority::Normal, "m", vec![w])));
        }
        assert!(!matches!(c.gpu_state(&gpu(1)), Some(GpuState::DrainingForGang { .. })));
        assert_eq!(dispatched(&c.apply(Tick(8), Event::SubmitJob(job(3, JobPriority::Background, "s", vec![1])))), vec![JobId(3)]);
        let mut c2 = boot(2, PairwiseTopology::NvSwitchFull, 80, 32);
        for (t, id, w) in [(5, 1, 1), (6, 2, 2)] {
            let _ = c2.apply(Tick(t), Event::SubmitJob(job(id, JobPriority::Normal, "m", vec![w])));
        }
        assert_eq!(c2.gpu_state(&gpu(1)), Some(&GpuState::DrainingForGang { target_job: JobId(2) }));
        assert!(c2.apply(Tick(7), Event::SubmitJob(job(3, JobPriority::Normal, "w1", vec![1]))).is_empty());
        assert_eq!(dispatched(&c2.apply(Tick(8), Event::GpuFault { gpu: gpu(0), reason: "lost".into() })), vec![JobId(3)]);
    }

    #[test]
    fn lazy_comm_registry_caching_double_reserve_guard_and_init_failed_recovery() {
        for prio in [JobPriority::Child, JobPriority::Interactive, JobPriority::Normal, JobPriority::Background] {
            let mut g = boot(4, PairwiseTopology::NvSwitchFull, 80, 128);
            let mut j = job(1, prio, "h3", vec![2]);
            j.preferred_gpus = vec![gpu(0), gpu(1)];
            assert_eq!(g.apply(Tick(5), Event::SubmitJob(j)).len(), 1);
            warm(&mut g, 2, "q", 60);
            assert_eq!((g.gpu_state(&gpu(2)), g.gpu_state(&gpu(3))), (Some(&GpuState::Healthy { idle_since: Tick(1) }), Some(&GpuState::Healthy { idle_since: Tick(1) })));
        }
        let mut c = boot(4, PairwiseTopology::NvSwitchFull, 80, 128);
        let mut g1 = job(1, JobPriority::Normal, "h3", vec![2]);
        g1.preferred_gpus = vec![gpu(1), gpu(2)];
        let c1 = c.apply(Tick(10), Event::SubmitJob(g1.clone()));
        assert!(matches!(&c1[0], Command::MintNcclUniqueId { gpu: g, gang_gpus, .. } if *g == gpu(1) && *gang_gpus == vec![gpu(1), gpu(2)]));
        let (cid, cgen, dr) = finish_comm(&mut c, 11, &c1);
        let match_dispatch = |cmds: &[Command], id| {
            cmds.iter()
                .filter(|x| matches!(x, Command::DispatchGangRank { job_id, comm_id: Some(a), comm_generation: Some(b), .. } if *job_id == JobId(id) && (*a, *b) == (cid, cgen)))
                .count()
        };
        assert_eq!(match_dispatch(&dr, 1), 2);
        let _ = c.apply(Tick(14), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() });
        let mut g1b = g1;
        g1b.id = JobId(2);
        let reuse = c.apply(Tick(15), Event::SubmitJob(g1b));
        assert!(!reuse.iter().any(|x| matches!(x, Command::MintNcclUniqueId { .. } | Command::InitNcclComm { .. })) && match_dispatch(&reuse, 2) == 2);
        let _ = c.apply(Tick(16), Event::JobFinished { job_id: JobId(2), ok: true, detail: String::new() });

        let (mut ga, mut gb) = (job(20, JobPriority::Child, "h3", vec![2]), job(21, JobPriority::Normal, "h3", vec![2]));
        (ga.preferred_gpus, gb.preferred_gpus) = (vec![gpu(0), gpu(1)], vec![gpu(2), gpu(3)]);
        let ca = c.apply(Tick(20), Event::SubmitJob(ga));
        let (cid_a, cgen_a) = match &ca[0] {
            Command::MintNcclUniqueId { comm_id, comm_generation, .. } => (*comm_id, *comm_generation),
            _ => panic!(),
        };
        assert!(c.apply(Tick(21), Event::SubmitJob(gb)).is_empty());
        let _ = c.apply(Tick(22), Event::NcclUniqueIdMinted { comm_id: cid_a, comm_generation: cgen_a, gang_gpus: vec![gpu(0), gpu(1)], unique_id_b64: "U".into(), worker_incarnation: 1 });
        let cf = c.apply(Tick(23), Event::NcclInitFailed { comm_id: cid_a, comm_generation: cgen_a, gang_gpus: vec![gpu(0), gpu(1)], gpu: gpu(1), worker_incarnation: 1, detail: "timeout".into() });
        assert!(cf.iter().any(|x| matches!(x, Command::AbortNcclComm { gpu: g, comm_id, .. } if *g == gpu(0) && *comm_id == cid_a)));
        assert!(cf.iter().any(|x| matches!(x, Command::FailJob { job_id: JobId(20), .. })));
        assert!(cf.iter().any(|x| matches!(x, Command::MintNcclUniqueId { gpu: g, gang_gpus, .. } if *g == gpu(2) && *gang_gpus == vec![gpu(2), gpu(3)])));
        assert_eq!((c.gpu_state(&gpu(0)), c.gpu_state(&gpu(1))), (Some(&GpuState::Healthy { idle_since: Tick(23) }), Some(&GpuState::Healthy { idle_since: Tick(23) })));
    }

    #[test]
    fn nonzero_rank_worker_exited_isolates_fault_to_affected_gang_only() {
        let mut c = boot(4, PairwiseTopology::NvSwitchFull, 80, 128);
        for (id, gp) in [(1, vec![gpu(0), gpu(1)]), (2, vec![gpu(2), gpu(3)])] {
            let mut j = job(id, JobPriority::Normal, "h3", vec![2]);
            j.preferred_gpus = gp;
            let cm = c.apply(Tick(10 + id), Event::SubmitJob(j));
            let _ = finish_comm(&mut c, 20 + id * 2, &cm);
        }
        let cmds = c.apply(Tick(50), Event::WorkerExited { gpu: gpu(1), worker_incarnation: 1, reason: "segfault".into() });
        assert!(cmds.iter().any(|x| matches!(x, Command::AbortNcclComm { gpu: g, .. } if *g == gpu(0))) && cmds.iter().any(|x| matches!(x, Command::CancelWorkerJob { job_id: JobId(1), gpu: g, .. } if *g == gpu(0))));
        assert!(cmds.iter().any(|x| matches!(x, Command::FailJob { job_id: JobId(1), .. })) && cmds.iter().any(|x| matches!(x, Command::SpawnWorker { gpu: g, next_incarnation: 2 } if *g == gpu(1))));
        assert!(!cmds.iter().any(|x| matches!(x, Command::AbortNcclComm { gpu: g, .. } | Command::CancelWorkerJob { gpu: g, .. } if *g == gpu(2) || *g == gpu(3))));
        assert!(matches!(c.comm_state(&CommKey::new(vec![gpu(2), gpu(3)])), Some(CommState::Ready { .. })) && matches!(c.gpu_state(&gpu(2)), Some(GpuState::Busy { job_id: JobId(2), .. })));
    }

    #[test]
    fn plan_failed_isolation_pruning_host_ram_conservation_and_replay_determinism() {
        let mut c = boot(4, PairwiseTopology::NvSwitchFull, 80, 32);
        let mut g4 = job(1, JobPriority::Normal, "h3", vec![4]);
        (g4.per_rank_host_ram_bytes, g4.shared_slab_key, g4.shared_slab_bytes) = (2 * GIB, Some("slab-h3".into()), 16 * GIB);
        let c1 = c.apply(Tick(10), Event::SubmitJob(g4));
        assert_eq!(c.reserved_host_ram_bytes(), 24 * GIB);
        let (_, _, disp) = finish_comm(&mut c, 11, &c1);
        assert_eq!(disp.iter().filter(|x| matches!(x, Command::AttachSharedSlab { slab_id, .. } if slab_id == "slab-h3")).count(), 4);
        let (mut j3, mut j4) = (job(3, JobPriority::Normal, "good", vec![1]), job(4, JobPriority::Normal, "good", vec![1]));
        (j3.shared_slab_key, j3.shared_slab_bytes, j4.shared_slab_key, j4.shared_slab_bytes) = (Some("slab-qwen".into()), 20 * GIB, Some("slab-qwen".into()), 20 * GIB);
        for (t, j) in [(13, job(2, JobPriority::Normal, "bad", vec![1])), (14, j3), (14, j4)] {
            let _ = c.apply(Tick(t), Event::SubmitJob(j));
        }
        assert_eq!(c.apply(Tick(15), Event::PlanFailed { job_id: JobId(2), reason: "bad".into() }), vec![Command::FailJob { job_id: JobId(2), reason: "bad".into() }]);
        let fin = c.apply(Tick(20), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() });
        assert_eq!(fin.iter().filter(|x| matches!(x, Command::DetachSharedSlab { slab_id, .. } if slab_id == "slab-h3")).count(), 4);
        assert_eq!((dispatched(&fin), c.reserved_host_ram_bytes()), (vec![JobId(3), JobId(4)], 24 * GIB));
        let _ = c.apply(Tick(21), Event::JobProgress { job_id: JobId(3), gpu: gpu(0), phase: StagePhase::Denoise, step_ms: Some(900), remaining_ms: Some(9000) });
        assert_eq!(c.gpu_status_overlays()[&gpu(0)].tier2_yield_eta_ms, Some(900));
        let _ = c.apply(Tick(22), Event::JobProgress { job_id: JobId(3), gpu: gpu(0), phase: StagePhase::PeakDecode, step_ms: None, remaining_ms: Some(1000) });
        assert_eq!(c.gpu_status_overlays()[&gpu(0)].tier2_yield_eta_ms, None);
        for id in [3, 4] {
            let _ = c.apply(Tick(30 + id), Event::JobFinished { job_id: JobId(id), ok: true, detail: String::new() });
        }
        assert_eq!((c.queued_len(), c.running_len(), c.reserved_host_ram_bytes()), (0, 0, 0));

        // State-hash determinism across pause/resume replay!
        let trace = vec![
            (Tick(0), Event::BootTopology { gpus: vec![GpuDeviceInfo { gpu: gpu(0), ordinal: 0, total_vram_bytes: 80 * GIB }], topology: PairwiseTopology::SingleGpu, host_budget_limit_bytes: 64 * GIB }),
            (Tick(1), Event::WorkerRegistered { gpu: gpu(0), worker_incarnation: 1, step_yield: true, nccl_version: 23203 }),
            (Tick(2), Event::SubmitJob(job(1, JobPriority::Normal, "m", vec![1]))),
            (Tick(3), Event::JobProgress { job_id: JobId(1), gpu: gpu(0), phase: StagePhase::Denoise, step_ms: Some(1_500), remaining_ms: Some(18_000) }),
            (Tick(4), Event::SubmitJob(job(2, JobPriority::Interactive, "q", vec![1]))),
            (Tick(5), Event::JobPaused { job_id: JobId(1), checkpoint_path: Some(PathBuf::from("/spool/p.bin")), next_step: 2, total_steps: 14 }),
            (Tick(6), Event::JobFinished { job_id: JobId(2), ok: true, detail: String::new() }),
            (Tick(7), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() }),
        ];
        let run = || {
            let mut x = Core::new();
            (trace.iter().cloned().flat_map(|(t, e)| x.apply(t, e)).collect::<Vec<_>>(), x.state_hash())
        };
        assert_eq!(run(), run());
    }

    #[test]
    fn b3_nccl_invalidation_forces_new_generation_and_two_comm_limit_evicts_lru_with_ack() {
        let mut c = boot(4, PairwiseTopology::NvSwitchFull, 80, 128);
        let mut g01 = job(1, JobPriority::Normal, "h3", vec![2]);
        g01.preferred_gpus = vec![gpu(0), gpu(1)];
        let m1 = c.apply(Tick(10), Event::SubmitJob(g01.clone()));
        let (cid1, gen1, _) = finish_comm(&mut c, 11, &m1);
        let _ = c.apply(Tick(15), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() });

        let inv = c.apply(Tick(20), Event::NcclCommInvalidated { comm_id: cid1, comm_generation: gen1, gang_gpus: vec![gpu(0), gpu(1)], reason: "rank1_prepare_refused".into() });
        assert_eq!(inv.iter().filter(|x| matches!(x, Command::AbortNcclComm { comm_id, comm_generation, .. } if (*comm_id, *comm_generation) == (cid1, gen1))).count(), 2);
        let mut retry = g01;
        retry.id = JobId(2);
        assert!(c.apply(Tick(21), Event::SubmitJob(retry)).is_empty());
        assert!(c.apply(Tick(22), Event::NcclCommAborted { comm_id: cid1, comm_generation: gen1, gang_gpus: vec![gpu(0), gpu(1)], gpu: gpu(0), worker_incarnation: 1 }).is_empty());
        let remint = c.apply(Tick(23), Event::NcclCommAborted { comm_id: cid1, comm_generation: gen1, gang_gpus: vec![gpu(0), gpu(1)], gpu: gpu(1), worker_incarnation: 1 });
        let (cid2, gen2, _) = finish_comm(&mut c, 24, &remint);
        assert!(gen2 > gen1 && cid2 > cid1);
        let _ = c.apply(Tick(26), Event::JobFinished { job_id: JobId(2), ok: true, detail: String::new() });

        let mut g02 = job(3, JobPriority::Normal, "h3", vec![2]);
        g02.preferred_gpus = vec![gpu(0), gpu(2)];
        let m2 = c.apply(Tick(30), Event::SubmitJob(g02));
        let (cid3, gen3, _) = finish_comm(&mut c, 31, &m2);
        let _ = c.apply(Tick(35), Event::JobFinished { job_id: JobId(3), ok: true, detail: String::new() });

        let mut g03 = job(4, JobPriority::Normal, "h3", vec![2]);
        g03.preferred_gpus = vec![gpu(0), gpu(3)];
        let evict = c.apply(Tick(40), Event::SubmitJob(g03));
        assert!(!evict.iter().any(|x| matches!(x, Command::MintNcclUniqueId { .. })));
        assert_eq!(evict.iter().filter(|x| matches!(x, Command::AbortNcclComm { comm_id, comm_generation, .. } if (*comm_id, *comm_generation) == (cid2, gen2))).count(), 2);
        assert!(c.apply(Tick(41), Event::NcclCommAborted { comm_id: cid2, comm_generation: gen2, gang_gpus: vec![gpu(0), gpu(1)], gpu: gpu(0), worker_incarnation: 1 }).is_empty());
        let m3 = c.apply(Tick(42), Event::NcclCommAborted { comm_id: cid2, comm_generation: gen2, gang_gpus: vec![gpu(0), gpu(1)], gpu: gpu(1), worker_incarnation: 1 });
        let (_, _, disp3) = finish_comm(&mut c, 43, &m3);
        assert_eq!(dispatched(&disp3), vec![JobId(4)]);
        assert!(matches!(c.comm_state(&CommKey::new(vec![gpu(0), gpu(2)])), Some(CommState::Ready { comm_id, comm_generation, .. }) if (*comm_id, *comm_generation) == (cid3, gen3)));
        assert!(c.comm_state(&CommKey::new(vec![gpu(0), gpu(1)])).is_none());
    }

    #[test]
    fn b4_unified_width_feasibility_and_honest_zero_free_telemetry() {
        let mut c = boot(2, PairwiseTopology::NvSwitchFull, 80, 128);
        let _ = c.apply(Tick(10), Event::SubmitJob(job(1, JobPriority::Normal, "m", vec![1])));
        let mut forced = job(2, JobPriority::Normal, "h3", vec![2]);
        (forced.workload_tokens, forced.explicit_width) = (1_024, true);
        let _ = c.apply(Tick(11), Event::SubmitJob(forced));
        assert_eq!(c.gpu_state(&gpu(1)), Some(&GpuState::DrainingForGang { target_job: JobId(2) }));
        let fin = c.apply(Tick(12), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() });
        assert!(fin.iter().any(|x| matches!(x, Command::MintNcclUniqueId { gang_gpus, .. } if *gang_gpus == vec![gpu(0), gpu(1)])));

        let mut c2 = boot(2, PairwiseTopology::NvSwitchFull, 80, 128);
        let _ = c2.apply(Tick(10), Event::SubmitJob(job(1, JobPriority::Normal, "m", vec![1])));
        let mut auto_j = job(2, JobPriority::Normal, "h3", vec![1, 2]);
        auto_j.workload_tokens = 1_024;
        let auto_disp = c2.apply(Tick(11), Event::SubmitJob(auto_j));
        assert_eq!(dispatched(&auto_disp), vec![JobId(2)]);
        assert!(!matches!(c2.gpu_state(&gpu(1)), Some(GpuState::DrainingForGang { .. })));

        let mut t = boot(1, PairwiseTopology::SingleGpu, 80, 64);
        assert!(!t.gpu_status_overlays()[&gpu(0)].telemetry_reported);
        let _ = t.apply(Tick(10), Event::SubmitJob(job(1, JobPriority::Normal, "h3", vec![1])));
        let _ = t.apply(Tick(11), Event::ResidencyReport { gpu: gpu(0), worker_incarnation: 1, residency: GpuResidency { gpu: gpu(0), local_ordinal: 0, worker_incarnation: 1, nvml_free_bytes: 0, varena_reclaimable_bytes: 0, host_ram_used_bytes: 8 * GIB, ..Default::default() } });
        let _ = t.apply(Tick(12), Event::WarmModelsUpdated { gpu: gpu(0), worker_incarnation: 1, warm_models: vec!["qwen4".into()] });
        let ov = &t.gpu_status_overlays()[&gpu(0)];
        assert_eq!((ov.telemetry_reported, ov.nvml_free_bytes, ov.varena_reclaimable_bytes, ov.host_ram_used_bytes, ov.tier1_capable, ov.warm_models.as_slice()), (true, 0, 0, 8 * GIB, false, &["qwen4".to_owned()][..]));
    }

    #[test]
    fn cr445_review_driver_refresh_is_not_worker_residency() {
        let mut core = boot(1, PairwiseTopology::SingleGpu, 16, 64);
        core.apply(Tick(10), Event::NvmlFreeUpdated { gpu: gpu(0), worker_incarnation: 1, nvml_free_bytes: Some(12 * GIB), clear_reclaimable: true });
        let status = &core.gpu_status_overlays()[&gpu(0)];
        assert!(status.telemetry_reported && !status.worker_reported);
        core.apply(Tick(11), Event::ResidencyReport { gpu: gpu(0), worker_incarnation: 1, residency: GpuResidency::default() });
        assert!(core.gpu_status_overlays()[&gpu(0)].worker_reported);
        core.apply(Tick(12), Event::WorkerExited { gpu: gpu(0), worker_incarnation: 1, reason: "test".into() });
        assert!(!core.gpu_status_overlays()[&gpu(0)].worker_reported);
    }

    #[test]
    fn p1_8_draining_for_gang_clears_immediately_when_gang_places_on_other_island() {
        let islands = PairwiseTopology::NvLinkIslands { islands: vec![vec![gpu(0), gpu(1)], vec![gpu(2), gpu(3)]] };
        let mut c = boot(4, islands.clone(), 80, 128);
        let mut j0 = job(1, JobPriority::Normal, "m", vec![1]);
        j0.preferred_gpus = vec![gpu(0)];
        let mut j2 = job(2, JobPriority::Normal, "m", vec![1]);
        j2.preferred_gpus = vec![gpu(2)];
        assert_eq!(dispatched(&c.apply(Tick(5), Event::SubmitJob(j0))), vec![JobId(1)]);
        assert_eq!(dispatched(&c.apply(Tick(6), Event::SubmitJob(j2))), vec![JobId(2)]);
        assert!(c.apply(Tick(7), Event::SubmitJob(job(3, JobPriority::Normal, "h3", vec![2]))).is_empty());
        assert_eq!(c.gpu_state(&gpu(1)), Some(&GpuState::DrainingForGang { target_job: JobId(3) }));
        let fin = c.apply(Tick(10), Event::JobFinished { job_id: JobId(2), ok: true, detail: String::new() });
        assert!(fin.iter().any(|x| matches!(x, Command::MintNcclUniqueId { gang_gpus, .. } if *gang_gpus == vec![gpu(2), gpu(3)])));
        assert_eq!(c.gpu_state(&gpu(1)), Some(&GpuState::Healthy { idle_since: Tick(10) }));
        let d4 = c.apply(Tick(11), Event::SubmitJob(job(4, JobPriority::Normal, "q", vec![1])));
        assert!(d4.iter().any(|x| matches!(x, Command::DispatchGangRank { job_id: JobId(4), gpu: g, .. } if *g == gpu(1))));
        let mint_cmd: Vec<Command> = fin.into_iter().filter(|x| matches!(x, Command::MintNcclUniqueId { .. })).collect();
        let _ = finish_comm(&mut c, 12, &mint_cmd);
        assert!(matches!(c.gpu_state(&gpu(2)), Some(GpuState::Busy { job_id: JobId(3), .. })));
        assert!(matches!(c.gpu_state(&gpu(3)), Some(GpuState::Busy { job_id: JobId(3), .. })));
    }

    #[test]
    fn p1_7_worker_registered_does_not_silently_clear_hardware_gpu_fault() {
        let mut c = Core::new();
        let _ = c.apply(Tick(0), Event::BootTopology { gpus: vec![GpuDeviceInfo { gpu: gpu(0), ordinal: 0, total_vram_bytes: 48 * GIB }], topology: PairwiseTopology::SingleGpu, host_budget_limit_bytes: 64 * GIB });
        let _ = c.apply(Tick(1), Event::GpuFault { gpu: gpu(0), reason: "nvml_xid_79".into() });
        assert!(c.apply(Tick(2), Event::WorkerRegistered { gpu: gpu(0), worker_incarnation: 1, step_yield: true, nccl_version: 23203 }).is_empty());
        assert!(matches!(c.gpu_state(&gpu(0)), Some(GpuState::Out { reason }) if reason == "nvml_xid_79"));
        assert!(c.apply(Tick(3), Event::SubmitJob(job(1, JobPriority::Normal, "m", vec![1]))).is_empty());
        assert_eq!(dispatched(&c.apply(Tick(4), Event::GpuRecovered { gpu: gpu(0) })), vec![JobId(1)]);
        let _ = c.apply(Tick(5), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() });
        let _ = c.apply(Tick(6), Event::GpuFault { gpu: gpu(0), reason: "nvml_ecc_uncorrectable".into() });
        let _ = c.apply(Tick(7), Event::WorkerRegistered { gpu: gpu(0), worker_incarnation: 2, step_yield: true, nccl_version: 23203 });
        assert!(matches!(c.gpu_state(&gpu(0)), Some(GpuState::Out { reason }) if reason == "nvml_ecc_uncorrectable"));
        let _ = c.apply(Tick(8), Event::GpuRecovered { gpu: gpu(0) });
        assert_eq!(c.gpu_state(&gpu(0)), Some(&GpuState::Healthy { idle_since: Tick(8) }));
        let exit_cmds = c.apply(Tick(9), Event::WorkerExited { gpu: gpu(0), worker_incarnation: 2, reason: "worker_crash".into() });
        assert!(exit_cmds.iter().any(|x| matches!(x, Command::SpawnWorker { gpu: g, next_incarnation: 3 } if *g == gpu(0))));
        let _ = c.apply(Tick(10), Event::WorkerRegistered { gpu: gpu(0), worker_incarnation: 3, step_yield: true, nccl_version: 23203 });
        assert_eq!(c.gpu_state(&gpu(0)), Some(&GpuState::Healthy { idle_since: Tick(10) }));
    }

    #[test]
    fn llm_idle_gpu_host_cache_dispatches_immediately_and_oversized_host_ram_fails_upfront() {
        const MIB: u64 = 1 << 20;
        let mut nagyunn = boot(1, PairwiseTopology::SingleGpu, 32, 22);
        let _ = nagyunn.apply(Tick(2), Event::ResidencyReport { gpu: gpu(0), worker_incarnation: 1, residency: GpuResidency { gpu: gpu(0), local_ordinal: 0, worker_incarnation: 1, nvml_free_bytes: 28 * GIB, varena_reclaimable_bytes: 4 * GIB, host_ram_used_bytes: 16 * GIB, ..Default::default() } });
        let mut qwen4 = job(10, JobPriority::Interactive, "qwen4-35b-a3b", vec![1]);
        qwen4.per_rank_vram_bytes = 24 * GIB;
        qwen4.per_rank_host_ram_bytes = 6 * GIB + 410 * MIB;
        assert_eq!(dispatched(&nagyunn.apply(Tick(3), Event::SubmitJob(qwen4))), vec![JobId(10)]);

        let mut pro46 = boot(1, PairwiseTopology::SingleGpu, 6, 24);
        let mut q8_32b = job(20, JobPriority::Interactive, "qwen-32b-q8", vec![1]);
        q8_32b.per_rank_vram_bytes = 4 * GIB;
        q8_32b.per_rank_host_ram_bytes = 37 * GIB + 512 * MIB;
        let fail_cmds = pro46.apply(Tick(4), Event::SubmitJob(q8_32b));
        assert!(fail_cmds.iter().any(|x| matches!(x, Command::FailJob { job_id: JobId(20), reason } if reason.contains("insufficient host RAM"))));

        let mut dual = boot(2, PairwiseTopology::PcieOnly, 32, 22);
        let mut bg = job(30, JobPriority::Normal, "flux2", vec![1]);
        bg.preferred_gpus = vec![gpu(1)];
        assert_eq!(dispatched(&dual.apply(Tick(5), Event::SubmitJob(bg))), vec![JobId(30)]);
        let _ = dual.apply(Tick(6), Event::ResidencyReport { gpu: gpu(1), worker_incarnation: 1, residency: GpuResidency { gpu: gpu(1), local_ordinal: 1, worker_incarnation: 1, nvml_free_bytes: 16 * GIB, host_ram_used_bytes: 16 * GIB, ..Default::default() } });
        let _ = dual.apply(Tick(7), Event::ResidencyReport { gpu: gpu(0), worker_incarnation: 1, residency: GpuResidency { gpu: gpu(0), local_ordinal: 0, worker_incarnation: 1, nvml_free_bytes: 28 * GIB, host_ram_used_bytes: 12 * GIB, ..Default::default() } });
        let mut llm7 = job(31, JobPriority::Normal, "qwen4", vec![1]);
        llm7.per_rank_host_ram_bytes = 7 * GIB;
        assert!(dual.apply(Tick(8), Event::SubmitJob(llm7)).is_empty());
        let drop_cmds = dual.apply(Tick(9), Event::ResidencyReport { gpu: gpu(1), worker_incarnation: 1, residency: GpuResidency { gpu: gpu(1), local_ordinal: 1, worker_incarnation: 1, nvml_free_bytes: 28 * GIB, host_ram_used_bytes: 2 * GIB, ..Default::default() } });
        assert_eq!(dispatched(&drop_cmds), vec![JobId(31)]);
    }

    #[test]
    fn cr422_aborting_init_peer_blocks_placement_and_overlapping_comm_mint() {
        let mut c = boot(2, PairwiseTopology::NvSwitchFull, 24, 64);
        let mut gang = job(1, JobPriority::Normal, "h3", vec![2]);
        gang.preferred_gpus = vec![gpu(0), gpu(1)];
        let m = c.apply(Tick(10), Event::SubmitJob(gang));
        let (cid, cgen) = match &m[0] { Command::MintNcclUniqueId { comm_id, comm_generation, .. } => (*comm_id, *comm_generation), o => panic!("{o:?}") };
        let _ = c.apply(Tick(11), Event::NcclUniqueIdMinted { comm_id: cid, comm_generation: cgen, gang_gpus: vec![gpu(0), gpu(1)], unique_id_b64: "U".into(), worker_incarnation: 1 });
        assert!(c.apply(Tick(12), Event::SubmitJob(job(2, JobPriority::Normal, "birefnet", vec![1]))).is_empty());
        let ex0 = c.apply(Tick(13), Event::WorkerExited { gpu: gpu(0), worker_incarnation: 1, reason: "cuda error".into() });
        assert!(ex0.iter().any(|x| matches!(x, Command::AbortNcclComm { gpu: g, comm_id, .. } if *g == gpu(1) && *comm_id == cid)));
        assert!(dispatched(&ex0).is_empty() && c.gpu_state(&gpu(1)) == Some(&GpuState::Healthy { idle_since: Tick(13) }));
        let ex1 = c.apply(Tick(14), Event::WorkerExited { gpu: gpu(1), worker_incarnation: 1, reason: "wedged in init".into() });
        assert!(ex1.iter().any(|x| matches!(x, Command::SpawnWorker { gpu: g, next_incarnation: 2 } if *g == gpu(1))));
        let reg1 = c.apply(Tick(15), Event::WorkerRegistered { gpu: gpu(1), worker_incarnation: 2, step_yield: true, nccl_version: 23203 });
        assert!(reg1.iter().any(|x| matches!(x, Command::DispatchGangRank { job_id: JobId(2), gpu: g, worker_incarnation: 2, .. } if *g == gpu(1))));
    }

    #[test]
    fn live_exec_reclaimable_vmm_reuses_warm_gpu_and_post_evict_residency_unblocks_queue() {
        const MIB: u64 = 1 << 20;
        let rep = |n: u32, free: u64, rec: u64, host: u64, warm: Option<&str>| Event::ResidencyReport {
            gpu: gpu(n),
            worker_incarnation: 1,
            residency: GpuResidency {
                gpu: gpu(n),
                local_ordinal: n,
                worker_incarnation: 1,
                nvml_free_bytes: free,
                varena_reclaimable_bytes: rec,
                host_ram_used_bytes: host,
                quiescent: true,
                resident_models: warm.into_iter().map(|m| ResidentModel { construction: m.into(), gpu: n, tier: ResidencyTier::Gpu, ..Default::default() }).collect(),
                ..Default::default()
            },
        };
        let mut c = boot(2, PairwiseTopology::PcieOnly, 12, 64);
        let _ = c.apply(Tick(5), rep(0, 1760 * MIB, 10_270 * MIB, 2 * GIB, Some("flux3-klein")));
        let _ = c.apply(Tick(5), rep(1, 11_800 * MIB, 0, 0, None));
        let mut run2 = job(2, JobPriority::Normal, "flux3-klein", vec![1]);
        run2.per_rank_vram_bytes = 10_500 * MIB;
        let d2 = c.apply(Tick(10), Event::SubmitJob(run2));
        assert!(d2.iter().any(|cmd| matches!(cmd, Command::DispatchGangRank { job_id: JobId(2), gpu: g, .. } if *g == gpu(0))));
        let _ = c.apply(Tick(20), Event::JobFinished { job_id: JobId(2), ok: true, detail: String::new() });
        let _ = c.apply(Tick(21), rep(1, 1760 * MIB, 10_066 * MIB, 2 * GIB, Some("flux3-klein")));
        let mut run3 = job(3, JobPriority::Normal, "qwen-image-2.1", vec![1]);
        run3.per_rank_vram_bytes = 10_500 * MIB;
        assert_eq!(dispatched(&c.apply(Tick(22), Event::SubmitJob(run3))), vec![JobId(3)]);

        let mut s = boot(1, PairwiseTopology::SingleGpu, 12, 64);
        let _ = s.apply(Tick(5), rep(0, 1760 * MIB, 4000 * MIB, 3 * GIB, Some("flux3-klein")));
        let mut j5 = job(5, JobPriority::Normal, "qwen-image-2.1", vec![1]);
        j5.per_rank_vram_bytes = 10_500 * MIB;
        assert!(s.short_of_memory().is_empty());
        assert!(s.apply(Tick(6), Event::SubmitJob(j5)).is_empty());
        assert_eq!(s.short_of_memory(), BTreeMap::from([(gpu(0), (1, 6500 * MIB))]));
        let d5 = s.apply(Tick(7), Event::NvmlFreeUpdated { gpu: gpu(0), worker_incarnation: 1, nvml_free_bytes: Some(7000 * MIB), clear_reclaimable: false });
        assert_eq!(dispatched(&d5), vec![JobId(5)]);
        assert!(s.short_of_memory().is_empty());
    }

    /// What a parked parent could give back isn't counted for another job: that one waits for free memory alone.
    #[test]
    fn a_job_short_of_memory_beside_a_parked_parent_starts_once_it_is_free() {
        for need in [8 * GIB, 9 * GIB] {
            let mut c = boot(1, PairwiseTopology::SingleGpu, 24, 64);
            let mut parent = job(1, JobPriority::Normal, "parent", vec![1]);
            parent.per_rank_vram_bytes = GIB;
            assert_eq!(dispatched(&c.apply(Tick(2), Event::SubmitJob(parent))), vec![JobId(1)]);
            let residency = GpuResidency { gpu: gpu(0), worker_incarnation: 1, nvml_free_bytes: 2 * GIB, varena_reclaimable_bytes: 6 * GIB, ..Default::default() };
            c.apply(Tick(3), Event::ResidencyReport { gpu: gpu(0), worker_incarnation: 1, residency });
            c.apply(Tick(4), Event::ParentGpuReleased { job_id: JobId(1), grant_token: "t".into() });
            let mut other = job(2, JobPriority::Normal, "other", vec![1]);
            other.per_rank_vram_bytes = need;
            assert!(c.apply(Tick(5), Event::SubmitJob(other)).is_empty());
            assert_eq!(c.short_of_memory(), BTreeMap::from([(gpu(0), (1, need))]));
            let read = Event::NvmlFreeUpdated { gpu: gpu(0), worker_incarnation: 1, nvml_free_bytes: Some(need), clear_reclaimable: false };
            assert_eq!(dispatched(&c.apply(Tick(6), read)), vec![JobId(2)]);
        }
    }

    #[test]
    fn parked_rank_cannot_join_a_gang_even_with_a_warm_communicator() {
        for cached in [false, true] {
            let mut c = boot(2, PairwiseTopology::PcieOnly, 24, 64);
            if cached {
                let mint = c.apply(Tick(2), Event::SubmitJob(job(10, JobPriority::Normal, "warm", vec![2])));
                let (_, _, run) = finish_comm(&mut c, 3, &mint);
                assert_eq!(dispatched(&run), vec![JobId(10)]);
                c.apply(Tick(5), Event::JobFinished { job_id: JobId(10), ok: true, detail: String::new() });
            }
            c.apply(Tick(6), Event::SubmitJob(job(1, JobPriority::Normal, "parent", vec![1])));
            let release = c.apply(Tick(7), Event::ParentGpuReleased { job_id: JobId(1), grant_token: "t".into() });
            assert!(matches!(release.as_slice(), [Command::ParentGpuReleaseAck { ok: true, .. }]));
            let mut gang = job(2, JobPriority::Normal, "video", vec![2]);
            gang.explicit_width = true;
            assert!(c.find_drain_target(&gang).is_none());
            assert!(c.apply(Tick(8), Event::SubmitJob(gang)).is_empty());
            assert!(matches!(c.apply(Tick(9), Event::ParentGpuReacquireRequested { job_id: JobId(1), grant_token: "t".into() }).as_slice(), [Command::ParentGpuReacquired { .. }]));
            let next = c.apply(Tick(10), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() });
            let run = if cached { next } else { finish_comm(&mut c, 11, &next[1..]).2 };
            assert_eq!(run.iter().filter(|cmd| matches!(cmd, Command::DispatchGangRank { job_id: JobId(2), world_size: 2, .. })).count(), 2);
        }
    }

    #[test]
    fn parked_rank_requires_exclusive_ownership_and_admits_children_cleanly() {
        let mut c = boot(1, PairwiseTopology::SingleGpu, 48, 64);
        let _ = c.apply(Tick(2), Event::WorkerLlmConcurrency { gpu: gpu(0), worker_incarnation: 1, enabled: true });
        let mut p = job(1, JobPriority::Interactive, "qwen", vec![1]);
        p.concurrency = api::ConcurrencyMode::Multiplexed;
        c.apply(Tick(3), Event::SubmitJob(p.clone()));
        let mut p2 = p;
        p2.id = JobId(2);
        c.apply(Tick(4), Event::SubmitJob(p2));
        assert_eq!(c.coresident_job(&gpu(0)), Some(JobId(2)));
        let release = c.apply(Tick(5), Event::ParentGpuReleased { job_id: JobId(1), grant_token: "t".into() });
        assert!(matches!(release.as_slice(), [Command::ParentGpuReleaseAck { ok: false, .. }]));
        c.apply(Tick(6), Event::JobFinished { job_id: JobId(2), ok: true, detail: String::new() });
        let retry = c.apply(Tick(7), Event::ParentGpuReleased { job_id: JobId(1), grant_token: "retry".into() });
        assert!(matches!(retry.as_slice(), [Command::ParentGpuReleaseAck { ok: true, .. }]));

        let mut child = job(3, JobPriority::Child, "child", vec![1]);
        child.caller_id = Some(JobId(1));
        assert_eq!(dispatched(&c.apply(Tick(8), Event::SubmitJob(child))), vec![JobId(3)]);
        let _ = c.apply(Tick(9), Event::JobFinished { job_id: JobId(3), ok: true, detail: String::new() });
        assert!(c.apply(Tick(10), Event::ParentGpuReacquireRequested { job_id: JobId(1), grant_token: "retry".into() }).iter().any(|x| matches!(x, Command::ParentGpuReacquired { job_id: JobId(1), .. })));
    }

    #[test]
    fn multiplexed_job_coresides_concurrent_chats_promotes_on_cancel_and_admits_third() {
        let mut c = boot(1, PairwiseTopology::SingleGpu, 24, 64);
        let _ = c.apply(Tick(2), Event::WorkerLlmConcurrency { gpu: gpu(0), worker_incarnation: 1, enabled: true });
        let llm_job = |id: u64| {
            let mut s = job(id, JobPriority::Interactive, "qwen35-9b", vec![1]);
            s.concurrency = api::ConcurrencyMode::Multiplexed;
            s
        };
        assert_eq!(dispatched(&c.apply(Tick(10), Event::SubmitJob(llm_job(1)))), vec![JobId(1)]);
        assert_eq!(dispatched(&c.apply(Tick(11), Event::SubmitJob(llm_job(2)))), vec![JobId(2)]);
        assert_eq!(c.coresident_job(&gpu(0)), Some(JobId(2)));
        let _ = c.apply(Tick(12), Event::JobFinished { job_id: JobId(1), ok: false, detail: "canceled".into() });
        assert_eq!(c.coresident_job(&gpu(0)), None);
        assert_eq!(dispatched(&c.apply(Tick(13), Event::SubmitJob(llm_job(3)))), vec![JobId(3)]);
        assert_eq!(c.coresident_job(&gpu(0)), Some(JobId(3)));
    }

    #[test]
    fn unparked_workflow_children_and_hang1_hang2_and_parked_crash_safety() {
        // Unparked children yield to Interactive; parked parent's child jumps ahead of Interactive.
        let mut c = boot(1, PairwiseTopology::SingleGpu, 24, 64);
        assert_eq!(dispatched(&c.apply(Tick(10), Event::SubmitJob(job(1, JobPriority::Normal, "bg-img", vec![1])))), vec![JobId(1)]);
        for i in 0..10u64 {
            let prio = if i < 5 { JobPriority::Background } else { JobPriority::Child };
            assert!(c.apply(Tick(20 + i), Event::SubmitJob(job(10 + i, prio, "bg-img", vec![1]))).is_empty());
        }
        assert!(c.apply(Tick(70), Event::SubmitJob(job(100, JobPriority::Interactive, "int", vec![1]))).is_empty());
        assert_eq!(dispatched(&c.apply(Tick(80), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() })), vec![JobId(100)]);

        // Hang 1: oversized grandchild of parked parent fails cleanly.
        let mut h1 = boot(1, PairwiseTopology::SingleGpu, 24, 64);
        let _ = h1.apply(Tick(1), Event::SubmitJob(job(1, JobPriority::Normal, "parent", vec![1])));
        let _ = h1.apply(Tick(2), Event::ResidencyReport { gpu: gpu(0), worker_incarnation: 1, residency: GpuResidency { gpu: gpu(0), worker_incarnation: 1, nvml_free_bytes: 6 * GIB, varena_pinned_bytes: 6 * GIB, varena_reclaimable_bytes: 12 * GIB, ..Default::default() } });
        let _ = h1.apply(Tick(3), Event::ParentGpuReleased { job_id: JobId(1), grant_token: "t-h1".into() });
        let mut gc = job(2, JobPriority::Normal, "big-gc", vec![1]);
        gc.caller_id = Some(JobId(1));
        gc.per_rank_vram_bytes = 10 * GIB;
        assert!(h1.apply(Tick(4), Event::SubmitJob(gc)).iter().any(|x| matches!(x, Command::FailJob { job_id: JobId(2), reason } if reason.contains("insufficient free VRAM"))));

        // Hang 2: two parked parents holding 28/32 GiB host RAM break mutual deadlock cleanly.
        let mut h2 = boot(2, PairwiseTopology::PcieOnly, 24, 32);
        let mut p1 = job(1, JobPriority::Normal, "p1", vec![1]);
        p1.preferred_gpus = vec![gpu(0)];
        let mut p2 = job(2, JobPriority::Normal, "p2", vec![1]);
        p2.preferred_gpus = vec![gpu(1)];
        let _ = h2.apply(Tick(1), Event::SubmitJob(p1));
        let _ = h2.apply(Tick(2), Event::SubmitJob(p2));
        for n in 0..2u32 {
            let _ = h2.apply(Tick(3), Event::ResidencyReport { gpu: gpu(n), worker_incarnation: 1, residency: GpuResidency { gpu: gpu(n), local_ordinal: n, worker_incarnation: 1, nvml_free_bytes: 16 * GIB, host_ram_used_bytes: 14 * GIB, ..Default::default() } });
        }
        let _ = h2.apply(Tick(4), Event::ParentGpuReleased { job_id: JobId(1), grant_token: "t1".into() });
        let _ = h2.apply(Tick(5), Event::ParentGpuReleased { job_id: JobId(2), grant_token: "t2".into() });
        let mut c1 = job(10, JobPriority::Normal, "c1", vec![1]);
        (c1.caller_id, c1.per_rank_host_ram_bytes) = (Some(JobId(1)), 8 * GIB);
        assert!(h2.apply(Tick(6), Event::SubmitJob(c1)).is_empty());
        let mut c2 = job(20, JobPriority::Normal, "c2", vec![1]);
        (c2.caller_id, c2.per_rank_host_ram_bytes) = (Some(JobId(2)), 8 * GIB);
        assert!(h2.apply(Tick(7), Event::SubmitJob(c2)).iter().any(|x| matches!(x, Command::FailJob { job_id: JobId(20), reason } if reason.contains("insufficient host RAM"))));
        let _ = h2.apply(Tick(8), Event::ParentGpuReacquireRequested { job_id: JobId(2), grant_token: "t2".into() });
        assert_eq!(dispatched(&h2.apply(Tick(9), Event::JobFinished { job_id: JobId(2), ok: true, detail: String::new() })), vec![JobId(10)]);

        // Worker crash while parent parked holds GPU until standalone child drains.
        let mut cr = boot(1, PairwiseTopology::SingleGpu, 24, 64);
        let _ = cr.apply(Tick(1), Event::SubmitJob(job(1, JobPriority::Normal, "parent", vec![1])));
        let _ = cr.apply(Tick(2), Event::ParentGpuReleased { job_id: JobId(1), grant_token: "tok-crash".into() });
        let mut ch = job(2, JobPriority::Normal, "child", vec![1]);
        ch.caller_id = Some(JobId(1));
        assert_eq!(dispatched(&cr.apply(Tick(3), Event::SubmitJob(ch))), vec![JobId(2)]);
        assert!(cr.apply(Tick(4), Event::SubmitJob(job(3, JobPriority::Normal, "next", vec![1]))).is_empty());
        let crash = cr.apply(Tick(5), Event::WorkerExited { gpu: gpu(0), worker_incarnation: 1, reason: "sigsegv".into() });
        assert!(crash.iter().any(|x| matches!(x, Command::FailJob { job_id: JobId(1), .. })));
        assert!(crash.iter().any(|x| matches!(x, Command::CancelWorkerJob { job_id: JobId(2), .. })));
        let reg = cr.apply(Tick(6), Event::WorkerRegistered { gpu: gpu(0), worker_incarnation: 2, step_yield: true, nccl_version: 23203 });
        assert!(dispatched(&reg).is_empty());
        let drain = cr.apply(Tick(7), Event::JobFinished { job_id: JobId(2), ok: false, detail: "canceled".into() });
        assert!(drain.iter().any(|x| matches!(x, Command::DispatchGangRank { job_id: JobId(3), worker_incarnation: 2, .. })));
    }

    #[test]
    fn non_yieldable_job_spec_never_receives_yield_or_reports_yield_eta() {
        let mut c = boot(1, PairwiseTopology::SingleGpu, 48, 128);
        let mut reg = job(1, JobPriority::Normal, "qwen-image-2", vec![1]);
        reg.yieldable = false;
        reg.total_steps = Some(20);
        assert_eq!(dispatched(&c.apply(Tick(10), Event::SubmitJob(reg))), vec![JobId(1)]);
        let _ = c.apply(
            Tick(15),
            Event::JobProgress {
                job_id: JobId(1),
                gpu: gpu(0),
                phase: StagePhase::Denoise,
                step_ms: Some(1_000),
                remaining_ms: Some(18_000),
            },
        );
        assert_eq!(c.gpu_status_overlays()[&gpu(0)].tier2_yield_eta_ms, None);
        let cmds = c.apply(Tick(20), Event::SubmitJob(job(2, JobPriority::Interactive, "qwen4", vec![1])));
        assert!(cmds.is_empty(), "non-yieldable job must never receive YieldWorkerJob: {cmds:?}");
        assert!(!c.is_job_yielding(JobId(1)));
    }

    // --- Prewarm-Before-Expand State-Machine Tests (`cr-497` PR 4) ---

    fn setup_2gpu_expand_scenario(warm_gpu0: bool) -> Core {
        let mut c = boot(2, PairwiseTopology::NvSwitchFull, 48, 128);
        warm(&mut c, 1, "minimax-h3", 40);
        if warm_gpu0 {
            warm(&mut c, 0, "minimax-h3", 40);
        }
        let mut blk = job(1, JobPriority::Normal, "other-img", vec![1]);
        blk.preferred_gpus = vec![gpu(0)];
        assert_eq!(dispatched(&c.apply(Tick(10), Event::SubmitJob(blk))), vec![JobId(1)]);

        let mut h3 = job(2, JobPriority::Normal, "minimax-h3", vec![1, 2]);
        (h3.total_steps, h3.workload_tokens, h3.cold_load_ms) = (Some(20), 60_000, 4_000);
        assert_eq!(dispatched(&c.apply(Tick(11), Event::SubmitJob(h3))), vec![JobId(2)]);
        let _ = c.apply(
            Tick(12),
            Event::JobProgress {
                job_id: JobId(2),
                gpu: gpu(1),
                phase: StagePhase::Denoise,
                step_ms: Some(2_000),
                remaining_ms: Some(36_000),
            },
        );
        c
    }

    #[test]
    fn prewarm_before_expand_warm_immediate_vs_cold_prewarm_then_expand() {
        // 1. Warm joining GPU -> immediate zero-wait YieldWorkerJob(ExpandIntoIdleGpus), ZERO PrewarmWorker!
        let mut cw = setup_2gpu_expand_scenario(true);
        let fin_w = cw.apply(Tick(15), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() });
        assert!(
            !fin_w.iter().any(|x| matches!(x, Command::PrewarmWorker { .. })),
            "warm joining GPU must expand immediately without prewarming: {fin_w:?}"
        );
        assert!(fin_w.iter().any(|x| matches!(
            x,
            Command::YieldWorkerJob { job_id: JobId(2), gpu: g, reason, .. }
                if *g == gpu(1) && reason == "expand_into_idle_gpus"
        )));
        assert_eq!(cw.gpu_state(&gpu(0)), Some(&GpuState::DrainingForGang { target_job: JobId(2) }));

        // 2. Cold joining GPU -> PrewarmWorker on GPU 0 while Job 2 keeps stepping uninterrupted on GPU 1!
        let mut cc = setup_2gpu_expand_scenario(false);
        let fin_c = cc.apply(Tick(15), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() });
        let prewarm_id = fin_c.iter().find_map(|x| match x {
            Command::PrewarmWorker { job_id: JobId(2), gpu: g, worker_incarnation: 1, model_key, prewarm_id }
                if *g == gpu(0) && model_key == "minimax-h3" && *prewarm_id > 0 => Some(*prewarm_id),
            _ => None,
        }).expect("cold GPU 0 must emit PrewarmWorker");
        assert!(
            !fin_c.iter().any(|x| matches!(x, Command::YieldWorkerJob { .. })),
            "running gang must NOT yield while joining GPU is still cold: {fin_c:?}"
        );
        assert!(!cc.is_job_yielding(JobId(2)));
        assert!(matches!(
            cc.gpu_state(&gpu(0)),
            Some(GpuState::PrewarmingFor { job_id: JobId(2), model_key, prewarm_id: pid, started_at: Tick(15) })
                if model_key == "minimax-h3" && *pid == prewarm_id
        ));

        // While prewarming, Job 2 keeps stepping uninterrupted: ZERO duplicate PrewarmWorker, ZERO YieldWorkerJob!
        let prog = cc.apply(
            Tick(2_015),
            Event::JobProgress {
                job_id: JobId(2),
                gpu: gpu(1),
                phase: StagePhase::Denoise,
                step_ms: Some(2_000),
                remaining_ms: Some(34_000),
            },
        );
        assert!(prog.is_empty(), "in-flight prewarm must not duplicate PrewarmWorker or yield: {prog:?}");

        // Prewarm completes on GPU 0 -> GPU 0 now warm -> triggers YieldWorkerJob(ExpandIntoIdleGpus) immediately!
        let done = cc.apply(
            Tick(4_015),
            Event::PrewarmCompleted {
                job_id: JobId(2),
                gpu: gpu(0),
                worker_incarnation: 1,
                model_key: "minimax-h3".into(),
                prewarm_id,
            },
        );
        assert!(done.iter().any(|x| matches!(
            x,
            Command::YieldWorkerJob { job_id: JobId(2), gpu: g, reason, .. }
                if *g == gpu(1) && reason == "expand_into_idle_gpus"
        )), "PrewarmCompleted must trigger immediate expand yield: {done:?}");
        assert!(cc.is_job_yielding(JobId(2)));
        assert_eq!(cc.gpu_state(&gpu(0)), Some(&GpuState::DrainingForGang { target_job: JobId(2) }));

        // Job 2 pauses at step boundary -> resumes on [GPU-0, GPU-1] with checkpoint and 0 ms weight load!
        let ckpt = PathBuf::from("/spool/h3-prewarm-step-4.bin");
        let paused = cc.apply(
            Tick(4_500),
            Event::JobPaused { job_id: JobId(2), checkpoint_path: Some(ckpt.clone()), next_step: 4, total_steps: 20 },
        );
        let (_, _, exp_d) = finish_comm(&mut cc, 4_510, &paused);
        assert!(exp_d.iter().any(|x| matches!(
            x,
            Command::DispatchGangRank { job_id: JobId(2), rank: 0, world_size: 2, resume_checkpoint: Some(p), .. }
                if p == &ckpt
        )));
    }

    #[test]
    fn prewarm_before_expand_job_finishes_cancels_or_pauses_releases_gpu_cleanly() {
        // 1. Job finishes while joining GPU is prewarming -> CancelPrewarmWorker + GPU 0 Healthy, zero leak!
        let mut c1 = setup_2gpu_expand_scenario(false);
        let fin1 = c1.apply(Tick(15), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() });
        let pid1 = fin1.iter().find_map(|x| match x {
            Command::PrewarmWorker { prewarm_id, .. } => Some(*prewarm_id),
            _ => None,
        }).expect("prewarm started");
        let end = c1.apply(Tick(20), Event::JobFinished { job_id: JobId(2), ok: true, detail: String::new() });
        assert!(end.iter().any(|x| matches!(
            x,
            Command::CancelPrewarmWorker { job_id: JobId(2), gpu: g, prewarm_id, reason, .. }
                if *g == gpu(0) && *prewarm_id == pid1 && reason == "job_finished"
        )), "job finish must cancel in-flight prewarm: {end:?}");
        assert_eq!(c1.gpu_state(&gpu(0)), Some(&GpuState::Healthy { idle_since: Tick(20) }));
        assert_eq!(c1.gpu_state(&gpu(1)), Some(&GpuState::Healthy { idle_since: Tick(20) }));
        // Stale PrewarmCompleted arriving after job finish must be ignored safely.
        assert!(c1.apply(Tick(25), Event::PrewarmCompleted {
            job_id: JobId(2), gpu: gpu(0), worker_incarnation: 1, model_key: "minimax-h3".into(), prewarm_id: pid1,
        }).is_empty());

        // 2. Job canceled while joining GPU is prewarming -> immediate CancelPrewarmWorker + GPU 0 Healthy!
        let mut c2 = setup_2gpu_expand_scenario(false);
        let _ = c2.apply(Tick(15), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() });
        let cancel = c2.apply(Tick(20), Event::CancelJob { job_id: JobId(2), reason: "user_cancel".into() });
        assert!(cancel.iter().any(|x| matches!(
            x,
            Command::CancelPrewarmWorker { job_id: JobId(2), gpu: g, reason, .. }
                if *g == gpu(0) && reason == "job_canceled"
        )));
        assert_eq!(c2.gpu_state(&gpu(0)), Some(&GpuState::Healthy { idle_since: Tick(20) }));

        // 3. 2-GPU High job arrives and pauses Job 2 while GPU 0 is prewarming -> cancels prewarm + drains GPU 0 for High!
        let mut c3 = setup_2gpu_expand_scenario(false);
        let _ = c3.apply(Tick(15), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() });
        let hi2 = c3.apply(Tick(20), Event::SubmitJob(job(3, JobPriority::Interactive, "high2", vec![2])));
        assert!(hi2.iter().any(|x| matches!(x, Command::CancelPrewarmWorker { job_id: JobId(2), gpu: g, .. } if *g == gpu(0))));
        assert!(hi2.iter().any(|x| matches!(x, Command::YieldWorkerJob { job_id: JobId(2), reason, .. } if reason == "pause_for_higher_priority")));
        assert_eq!(c3.gpu_state(&gpu(0)), Some(&GpuState::DrainingForGang { target_job: JobId(3) }));
    }

    #[test]
    fn prewarm_before_expand_high_steals_prewarming_gpu_while_flex_cannot() {
        let mut c = setup_2gpu_expand_scenario(false);
        let fin1 = c.apply(Tick(15), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() });
        let pid1 = fin1.iter().find_map(|x| match x {
            Command::PrewarmWorker { prewarm_id, .. } => Some(*prewarm_id),
            _ => None,
        }).expect("prewarm started");

        // 1. Lower-priority Flex job arrives while GPU 0 is PrewarmingFor(Regular Job 2) -> MUST NOT steal GPU 0!
        let flex_cmds = c.apply(Tick(18), Event::SubmitJob(job(3, JobPriority::Background, "flex-batch", vec![1])));
        assert!(flex_cmds.is_empty(), "Flex must not steal Regular's prewarming GPU: {flex_cmds:?}");
        assert!(matches!(c.gpu_state(&gpu(0)), Some(GpuState::PrewarmingFor { job_id: JobId(2), .. })));

        // 2. High job arrives -> IMMEDIATELY cancels prewarm AND dispatches onto GPU 0 (strictly ordered)!
        let high_cmds = c.apply(Tick(20), Event::SubmitJob(job(4, JobPriority::Interactive, "qwen35", vec![1])));
        let cancel_pos = high_cmds.iter().position(|x| matches!(
            x,
            Command::CancelPrewarmWorker { job_id: JobId(2), gpu: g, prewarm_id, reason, .. }
                if *g == gpu(0) && *prewarm_id == pid1 && reason == "preempted_for_higher_priority"
        )).expect("High must cancel in-flight prewarm on GPU 0");
        let dispatch_pos = high_cmds.iter().position(|x| matches!(
            x,
            Command::DispatchGangRank { job_id: JobId(4), gpu: g, .. } if *g == gpu(0)
        )).expect("High must dispatch immediately onto GPU 0");
        assert!(cancel_pos < dispatch_pos, "CancelPrewarmWorker must precede DispatchGangRank: {high_cmds:?}");
        assert!(!c.is_job_yielding(JobId(2)), "Job 2 must keep stepping uninterrupted on GPU 1");

        // Stale late PrewarmCompleted from old prewarm_id must never corrupt High's Busy GPU 0!
        let stale = c.apply(Tick(22), Event::PrewarmCompleted {
            job_id: JobId(2), gpu: gpu(0), worker_incarnation: 1, model_key: "minimax-h3".into(), prewarm_id: pid1,
        });
        assert!(stale.is_empty());
        assert!(matches!(c.gpu_state(&gpu(0)), Some(GpuState::Busy { job_id: JobId(4), .. })));
    }

    #[test]
    fn prewarm_before_expand_failure_and_gpu_fault_fallback_keep_job_running() {
        // 1. PrewarmFailed (OOM) -> clears GPU 0 to Healthy, keeps Job 2 running uninterrupted, never fails Job 2,
        //    and does NOT retry prewarm on subsequent progress ticks!
        let mut c = setup_2gpu_expand_scenario(false);
        let fin1 = c.apply(Tick(15), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() });
        let pid1 = fin1.iter().find_map(|x| match x {
            Command::PrewarmWorker { prewarm_id, .. } => Some(*prewarm_id),
            _ => None,
        }).expect("prewarm started");

        let failed = c.apply(
            Tick(20),
            Event::PrewarmFailed {
                job_id: JobId(2),
                gpu: gpu(0),
                worker_incarnation: 1,
                model_key: "minimax-h3".into(),
                prewarm_id: pid1,
                reason: "out_of_memory".into(),
            },
        );
        assert!(
            !failed.iter().any(|x| matches!(x, Command::FailJob { .. } | Command::YieldWorkerJob { .. } | Command::PrewarmWorker { .. })),
            "PrewarmFailed must fall back gracefully without failing, yielding, or retrying: {failed:?}"
        );
        assert_eq!(c.gpu_state(&gpu(0)), Some(&GpuState::Healthy { idle_since: Tick(20) }));
        assert!(matches!(c.gpu_state(&gpu(1)), Some(GpuState::Busy { job_id: JobId(2), yielding: false, .. })));

        // Subsequent JobProgress ticks must NOT retry failed cold prewarm on GPU 0.
        let prog = c.apply(
            Tick(2_020),
            Event::JobProgress {
                job_id: JobId(2),
                gpu: gpu(1),
                phase: StagePhase::Denoise,
                step_ms: Some(2_000),
                remaining_ms: Some(34_000),
            },
        );
        assert!(prog.is_empty(), "must not retry failed prewarm GPU in a loop: {prog:?}");
        // Another job can still immediately use Healthy GPU 0!
        assert_eq!(dispatched(&c.apply(Tick(2_030), Event::SubmitJob(job(3, JobPriority::Normal, "other", vec![1])))), vec![JobId(3)]);

        // 2. Joining GPU fault during 2 -> 4 prewarm aborts sibling prewarm cleanly while Job keeps running!
        let mut c4 = boot(4, PairwiseTopology::NvSwitchFull, 48, 256);
        warm(&mut c4, 0, "minimax-h3", 40);
        warm(&mut c4, 1, "minimax-h3", 40);
        let mut blk2 = job(10, JobPriority::Normal, "blk2", vec![2]);
        blk2.preferred_gpus = vec![gpu(2), gpu(3)];
        let m_blk = c4.apply(Tick(10), Event::SubmitJob(blk2));
        let _ = finish_comm(&mut c4, 11, &m_blk);

        let mut reg = job(11, JobPriority::Normal, "minimax-h3", vec![2, 4]);
        (reg.total_steps, reg.workload_tokens, reg.cold_load_ms) = (Some(20), 60_000, 4_000);
        let m_reg = c4.apply(Tick(12), Event::SubmitJob(reg));
        let _ = finish_comm(&mut c4, 13, &m_reg);
        let _ = c4.apply(
            Tick(14),
            Event::JobProgress {
                job_id: JobId(11),
                gpu: gpu(0),
                phase: StagePhase::Denoise,
                step_ms: Some(2_500),
                remaining_ms: Some(45_000),
            },
        );
        let fin_blk = c4.apply(Tick(20), Event::JobFinished { job_id: JobId(10), ok: true, detail: String::new() });
        let prewarm_gpus: BTreeSet<PhysicalGpuId> = fin_blk.iter().filter_map(|x| match x {
            Command::PrewarmWorker { job_id: JobId(11), gpu, .. } => Some(gpu.clone()),
            _ => None,
        }).collect();
        assert_eq!(prewarm_gpus, BTreeSet::from([gpu(2), gpu(3)]));

        // GPU 2 faults mid-prewarm -> sibling GPU 3's prewarm cancels cleanly and Job 11 keeps running on [0, 1]!
        let fault = c4.apply(Tick(25), Event::GpuFault { gpu: gpu(2), reason: "xid_79".into() });
        assert!(!fault.iter().any(|x| matches!(x, Command::FailJob { job_id: JobId(11), .. })));
        assert!(fault.iter().any(|x| matches!(
            x,
            Command::CancelPrewarmWorker { job_id: JobId(11), gpu: g, .. } if *g == gpu(3)
        )), "GPU 2 fault must abort orphaned sibling prewarm on GPU 3: {fault:?}");
        assert_eq!(c4.gpu_state(&gpu(3)), Some(&GpuState::Healthy { idle_since: Tick(25) }));
        assert!(matches!(c4.gpu_state(&gpu(0)), Some(GpuState::Busy { job_id: JobId(11), yielding: false, .. })));
        assert!(matches!(c4.gpu_state(&gpu(1)), Some(GpuState::Busy { job_id: JobId(11), yielding: false, .. })));
    }
}
