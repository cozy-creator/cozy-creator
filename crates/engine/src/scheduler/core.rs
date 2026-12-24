//! Pure synchronous functional core for `Engine::NodeScheduler` (`cl-1443`, `cl-1444`).
//! ZERO I/O, ZERO `Instant`, ZERO `HashMap`, ZERO CUDA/libnccl (`BTreeMap`/`BTreeSet`/`VecDeque` only).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::hash::{Hash, Hasher};

use api::estimate::{GpuPlanState, Job as PlanJob, PlanQueueJob, PlanTopology, Scaling, min_tokens_for_width, plan_queue, sanitize_ulysses_degrees};
use executor_api::{AttemptId, JobId, PhysicalGpuId, ResidencyTier, ScopeId, StagePhase};
use serde::{Deserialize, Serialize};

use super::elastic::ElasticReconfigRound;
use super::preempt::{AbortingRound, PreemptRound};
use super::types::{CommKey, CommState, Command, Event, GpuDeviceInfo, GpuState, GpuStatusOverlay, JobPriority, JobSpec, PairwiseTopology, Tick};

pub const MAX_INTERACTIVE_CONSECUTIVE: usize = api::estimate::MAX_INTERACTIVE_CONSECUTIVE;
pub const BACKGROUND_STARVE_AGE_MS: u64 = 120_000;
pub const MAX_COALESCE_BATCH: usize = api::estimate::MAX_COALESCE_BATCH;
pub const MAX_STARVE_SKIPS: usize = 4;
pub const MAX_STARVE_AGE_MS: u64 = 60_000;
/// Maximum simultaneously live NCCL communicators cached per physical GPU (`strassen/nccl_ffi.rs`).
pub const MAX_LIVE_COMMS_PER_GPU: usize = 2;
const DEFAULT_YIELD_ETA_MS: u64 = 1_500;
pub(super) const SHARED_INTERACTIVE_MIN_GPU_BYTES: u64 = 44 << 30;
pub(super) const SHARED_INTERACTIVE_MIN_AVAIL_BYTES: u64 = 24 << 30;

#[derive(Clone, Debug, Default, Hash, Serialize, Deserialize)]
pub(super) struct GpuRecord {
    pub(super) ordinal: u32, pub(super) total_vram: u64, pub(super) state: GpuState, pub(super) incarnation: u64, pub(super) registered: bool,
    #[serde(default)] pub(super) gpu_faulted: bool,
    pub(super) step_yield: bool, pub(super) nccl_version: i32,
    #[serde(default)] pub(super) can_serve_concurrent_borrower: bool,
    #[serde(default)] pub(super) concurrent_llm: bool,
    /// `None` = no real VRAM telemetry reported yet; `Some(0)` = truthful reported zero free bytes (`B4b`).
    pub(super) nvml_free: Option<u64>, pub(super) reclaimable: u64,
    #[serde(default)] pub(super) worker_reported: bool,
    /// `true` once a live mid-invoke `ResidencyReport` has arrived for the current `Busy` job;
    /// cleared on `Exclusive` dispatch, `JobFinished`, and respawn so Tier-1 co-residency never
    /// counts stale quiescent idle-TE/pinned reclaimability while a job is running (`cl-1443`).
    #[serde(default)] pub(super) busy_report_received: bool,
    pub(super) pinned: u64, pub(super) nccl_comm: u64, pub(super) host_used: u64, pub(super) warm_models: BTreeSet<String>,
    pub(super) remaining_ms: Option<u64>, pub(super) last_step_ms: Option<u64>,
}
impl GpuRecord {
    fn from_info(i: &GpuDeviceInfo) -> Self { Self { ordinal: i.ordinal, total_vram: i.total_vram_bytes, incarnation: 1, nvml_free: None, ..Default::default() } }
    pub(super) fn avail_vram(&self) -> u64 {
        let raw = self.nvml_free.map_or(self.total_vram, |f| f.saturating_add(self.reclaimable));
        if self.total_vram > 0 { raw.min(self.total_vram) } else { raw }
    }
    /// Available VRAM while `Busy` for Tier-1 co-residency: only adds `reclaimable` after a live
    /// mid-invoke `ResidencyReport` has arrived for the active job (never stale quiescent TE bytes).
    pub(super) fn busy_avail_vram(&self) -> u64 {
        let rec = if self.busy_report_received { self.reclaimable } else { 0 };
        let raw = self.nvml_free.map_or(self.total_vram, |f| f.saturating_add(rec));
        if self.total_vram > 0 { raw.min(self.total_vram) } else { raw }
    }
    pub(super) fn is_live(&self) -> bool { self.registered && !matches!(self.state, GpuState::Out { .. }) }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(super) struct NotYieldableGuard { pub(super) until: Option<Tick> }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DispatchMode { Exclusive, Borrowed { victim_job_id: JobId }, Tier1Coresident }
#[derive(Clone, Debug, Hash, Serialize, Deserialize)]
pub(super) struct QueuedEntry { pub(super) spec: JobSpec, pub(super) skips: usize }
#[derive(Clone, Debug, Hash, Serialize, Deserialize)]
pub(super) struct RunningJob {
    pub(super) attempt_id: AttemptId, pub(super) priority: JobPriority, pub(super) gang_gpus: Vec<PhysicalGpuId>,
    pub(super) comm: Option<(u64, u64)>, pub(super) per_rank_host_ram_bytes: u64,
    #[serde(default)] pub(super) per_rank_host_ram_credit_bytes: u64,
    pub(super) slab_id: Option<String>, pub(super) canceling: Option<String>,
    pub(super) not_yieldable: Option<NotYieldableGuard>, pub(super) borrowed_from_victim: Option<JobId>,
    pub(super) coresident_on: Option<PhysicalGpuId>, pub(super) resumed_awaiting_progress: bool,
    #[serde(default)] pub(super) model_key: String,
    #[serde(default)] pub(super) shared_llm_model: bool,
    #[serde(default)] pub(super) caller_id: Option<JobId>,
    /// Set when this single-rank job executes in an independent standalone worker process on `gpu`
    /// (e.g. while a parent is parked on `gpu` or `independent_borrower_path` is true), so a crash
    /// of the permanent worker on `gpu` never frees/double-assigns `gpu` before `JobFinished` arrives.
    #[serde(default)] pub(super) standalone_on_gpu: Option<PhysicalGpuId>,
    #[serde(default)] pub(super) scope_id: ScopeId, #[serde(default)] pub(super) allowed_widths: Vec<u32>,
    #[serde(default)] pub(super) is_gang_capable: bool, #[serde(default)] pub(super) explicit_width: bool,
    #[serde(default)] pub(super) workload_tokens: usize, #[serde(default)] pub(super) cold_load_ms: u64,
    #[serde(default)] pub(super) per_rank_vram_bytes: u64, #[serde(default)] pub(super) shared_slab_bytes: u64,
    #[serde(default)] pub(super) elastic_gang_capable: bool, #[serde(default)] pub(super) total_steps: Option<u64>,
    #[serde(default)] pub(super) current_step: u64, #[serde(default)] pub(super) est_attach_warm_ms: Option<u64>,
    #[serde(default)] pub(super) est_attach_cold_ms: Option<u64>, #[serde(default)] pub(super) last_reconfig_at: Option<Tick>,
    #[serde(default)] pub(super) reconfig_count: u32,
}
impl RunningJob {
    pub(super) fn is_not_yieldable(&self, at: Tick) -> bool {
        match self.not_yieldable { None => false, Some(NotYieldableGuard { until: Some(t) }) => at < t, Some(NotYieldableGuard { until: None }) => true }
    }
    pub(super) fn effective_host_ram_credit_bytes(&self) -> u64 {
        self.per_rank_host_ram_credit_bytes.max(self.per_rank_host_ram_bytes)
    }
}
#[derive(Clone, Debug, Hash, Serialize, Deserialize)]
pub(super) struct PendingCommInit { pub(super) key: CommKey, pub(super) job_id: JobId }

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
    pub(super) fn serialize<K: Serialize, V: Serialize, S: Serializer>(map: &BTreeMap<K, V>, s: S) -> Result<S::Ok, S::Error> {
        let entries: Vec<(&K, &V)> = map.iter().collect();
        entries.serialize(s)
    }
    pub(super) fn deserialize<'de, K: Ord + Deserialize<'de>, V: Deserialize<'de>, D: Deserializer<'de>>(d: D) -> Result<BTreeMap<K, V>, D::Error> {
        Ok(Vec::<(K, V)>::deserialize(d)?.into_iter().collect())
    }
}

/// Pure deterministic `Engine::NodeScheduler` state machine (`cl-1443`, `cl-1444`, `cl-1445`).
#[derive(Clone, Debug, Default, Hash, Serialize, Deserialize)]
pub struct Core {
    pub topology: PairwiseTopology, pub host_budget_limit_bytes: u64,
    pub(super) gpus: BTreeMap<PhysicalGpuId, GpuRecord>, pub(super) queued: BTreeMap<JobId, QueuedEntry>, pub(super) running: BTreeMap<JobId, RunningJob>,
    #[serde(with = "btreemap_entries")] pub(super) comms: BTreeMap<CommKey, CommState>,
    #[serde(default, with = "btreemap_entries")] pub(super) comm_last_used: BTreeMap<CommKey, u64>,
    #[serde(default)] comm_use_seq: u64,
    pub(super) active_comm_init: Option<CommKey>, pub(super) pending_comm_inits: VecDeque<PendingCommInit>,
    #[serde(with = "btreemap_entries")] aborting_ranks: BTreeMap<CommKey, (u64, u64, BTreeSet<PhysicalGpuId>)>,
    /// GPUs currently awaiting `NcclCommAborted` or `WorkerExited` for an aborted `Initializing`
    /// communicator (`cr-422`): excluded from immediate placement so a 1-GPU job never lands on a
    /// peer still wedged inside `ncclCommInitRank` before the shell kills & respawns it.
    #[serde(default)] pub(super) aborting_init_gpus: BTreeMap<PhysicalGpuId, (u64, u64)>,
    pub(super) host_ram_by_job: BTreeMap<JobId, u64>, pub(super) shared_slabs: BTreeMap<String, (u64, BTreeSet<JobId>)>,
    pub(super) gpu_attached_slabs: BTreeMap<PhysicalGpuId, BTreeMap<String, usize>>,
    pub(super) next_comm_id: u64, pub(super) next_comm_generation: u64, next_attempt_id: u64,
    pub(super) interactive_consecutive: usize, last_non_interactive_model: Option<String>, per_model_served: BTreeMap<String, usize>,
    pub(super) preemptions: BTreeMap<JobId, PreemptRound>,
    #[serde(default, with = "btreemap_entries")] pub(super) aborting_preemptions: BTreeMap<(JobId, u64), AbortingRound>,
    #[serde(default)] pub(super) elastic_reconfigs: BTreeMap<JobId, ElasticReconfigRound>,
    #[serde(default, with = "btreemap_entries")] pub(super) aborting_reconfigs: BTreeMap<(JobId, u64), AbortingRound>,
    pub(super) next_pause_epoch: u64,
    pub(super) coresident_by_gpu: BTreeMap<PhysicalGpuId, JobId>,
    /// Voluntarily suspended single-GPU parents awaiting child runs (`cr-434` Item 5).
    #[serde(default)] pub(super) parent_suspended: BTreeMap<JobId, SuspendedParent>,
    /// Sticky poisoned parent suspensions whose GPU faulted or parent canceled before `GpuReacquire`.
    #[serde(default)] pub(super) poisoned_parent_suspensions: BTreeMap<JobId, (String, String)>,
}

struct Fnv64(u64);
impl Hasher for Fnv64 {
    fn finish(&self) -> u64 { self.0 }
    fn write(&mut self, bytes: &[u8]) { for &b in bytes { self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x100000001b3); } }
}
pub(super) fn slab_key_for(spec: &JobSpec) -> Option<String> {
    (spec.shared_slab_bytes > 0).then(|| spec.shared_slab_key.clone().unwrap_or_else(|| if spec.model_key.is_empty() { format!("slab:job-{}", spec.id.0) } else { format!("slab:{}", spec.model_key) }))
}

impl Core {
    pub fn new() -> Self { Self::default() }
    pub fn gpu_state(&self, gpu: &PhysicalGpuId) -> Option<&GpuState> { self.gpus.get(gpu).map(|r| &r.state) }
    pub fn comm_state(&self, key: &CommKey) -> Option<&CommState> { self.comms.get(key) }
    pub fn active_comm_init(&self) -> Option<&CommKey> { self.active_comm_init.as_ref() }
    pub fn queued_len(&self) -> usize { self.queued.len() }
    pub fn running_len(&self) -> usize { self.running.len() }
    pub fn has_suspended_parent_on_gpu(&self, gpu: &PhysicalGpuId) -> bool {
        self.parent_suspended.values().any(|sp| sp.gpu == *gpu)
    }
    pub fn is_parent_suspended(&self, job_id: JobId) -> bool {
        self.parent_suspended.contains_key(&job_id)
    }
    /// All currently parked GPU ancestors of `start`, walking `caller_id` through `running`
    /// with a cycle guard (handles both direct children and multi-hop GPU->CPU->GPU or
    /// GPU->GPU->GPU descendants).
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
            cur = self.running.get(&jid).and_then(|r| r.caller_id);
        }
        out
    }
    pub(super) fn has_parked_gpu_ancestor(&self, spec: &JobSpec) -> bool {
        !self.parked_ancestors_of_caller(spec.caller_id).is_empty()
    }
    pub(super) fn running_has_parked_gpu_ancestor(&self, job_id: JobId) -> bool {
        let caller = self.running.get(&job_id).and_then(|r| r.caller_id);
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
            cur = self.running.get(&jid).and_then(|r| r.caller_id);
        }
        false
    }
    fn standalone_job_on_gpu(&self, gpu: &PhysicalGpuId) -> Option<JobId> {
        self.running
            .iter()
            .find_map(|(&jid, r)| (r.standalone_on_gpu.as_ref() == Some(gpu)).then_some(jid))
    }
    pub fn reserved_host_ram_bytes(&self) -> u64 {
        self.host_ram_by_job.values().copied().fold(0u64, u64::saturating_add)
            .saturating_add(self.shared_slabs.values().map(|(b, _)| *b).fold(0u64, u64::saturating_add))
    }
    /// Real committed host RAM bytes across active ranks (`max(committed_floor, observed_host_used)`),
    /// pending comm inits, live idle workers' observed host usage, and deduplicated shared slabs.
    pub fn committed_host_ram_bytes(&self) -> u64 {
        self.committed_host_ram_excluding(None, &[])
    }
    pub(super) fn committed_host_ram_with(
        &self,
        exclude_job: Option<JobId>,
        yielding_victim: Option<JobId>,
        reset_idle_gpus: &[PhysicalGpuId],
    ) -> u64 {
        let mut active_gpus = BTreeSet::new();
        let mut total = 0u64;
        for (jid, run) in &self.running {
            if Some(*jid) == exclude_job { continue; }
            let yielding = Some(*jid) == yielding_victim || self.parent_suspended.contains_key(jid);
            if run.gang_gpus.is_empty() {
                if !yielding {
                    total = total.saturating_add(self.host_ram_by_job.get(jid).copied().unwrap_or(0));
                }
            } else {
                for g in &run.gang_gpus {
                    active_gpus.insert(g);
                    let obs = self.gpus.get(g).filter(|r| r.nvml_free.is_some()).map_or(0, |r| r.host_used);
                    let rank_bytes = if yielding { obs } else { run.per_rank_host_ram_bytes.max(obs) };
                    total = total.saturating_add(rank_bytes);
                }
            }
        }
        for (jid, round) in &self.elastic_reconfigs {
            if Some(*jid) == exclude_job || !round.has_staging_ranks() { continue; }
            let Some(run) = self.running.get(jid) else { continue };
            for g in round.joining_gpus() {
                if active_gpus.insert(g) {
                    let obs = self.gpus.get(g).filter(|r| r.nvml_free.is_some()).map_or(0, |r| r.host_used);
                    total = total.saturating_add(run.per_rank_host_ram_bytes.max(obs));
                }
            }
        }
        for (jid, &bytes) in &self.host_ram_by_job {
            if !self.running.contains_key(jid) && Some(*jid) != exclude_job && Some(*jid) != yielding_victim {
                total = total.saturating_add(bytes);
            }
        }
        for (g, r) in &self.gpus {
            let idle_reclaimable = reset_idle_gpus.contains(g)
                && matches!(r.state, GpuState::Healthy { .. } | GpuState::DrainingForGang { .. });
            if r.is_live() && r.nvml_free.is_some() && !active_gpus.contains(g) && !idle_reclaimable {
                total = total.saturating_add(r.host_used);
            }
        }
        total.saturating_add(self.shared_slabs.values().map(|(b, _)| *b).fold(0u64, u64::saturating_add))
    }
    pub(super) fn committed_host_ram_excluding(&self, exclude_job: Option<JobId>, reset_idle_gpus: &[PhysicalGpuId]) -> u64 {
        self.committed_host_ram_with(exclude_job, None, reset_idle_gpus)
    }
    /// Deterministic 64-bit FNV-1a hash over canonical `BTree` state for WAL replay verification.
    pub fn state_hash(&self) -> u64 { let mut h = Fnv64(0xcbf29ce484222325); self.hash(&mut h); h.finish() }

    /// Authoritative per-GPU residency & preemption overlays for Calcifer quoting and status frames.
    pub fn gpu_status_overlays(&self) -> BTreeMap<PhysicalGpuId, GpuStatusOverlay> {
        self.gpus.iter().map(|(gpu, r)| {
            let (tier1_capable, tier2_yield_eta_ms) = match &r.state {
                GpuState::Busy { job_id, gang_gpus, phase }
                    if !phase.is_peak()
                        && !self.has_suspended_parent_on_gpu(gpu)
                        && !self.elastic_reconfigs.contains_key(job_id)
                        && self.running.get(job_id).is_none_or(|run| run.standalone_on_gpu.is_none()) =>
                (
                    gang_gpus.len() == 1 && !self.coresident_by_gpu.contains_key(gpu)
                        && r.total_vram >= SHARED_INTERACTIVE_MIN_GPU_BYTES
                        && r.nvml_free.is_some()
                        && r.busy_avail_vram() >= SHARED_INTERACTIVE_MIN_AVAIL_BYTES,
                    // Owner decision (2026-12-20): only single-GPU jobs are yieldable for Tier 2 preemption;
                    // multi-GPU gangs never pause for interactive requests.
                    (gang_gpus.len() == 1
                        && r.step_yield
                        && phase.is_yieldable()
                        && self.running.get(job_id).is_some_and(|run| {
                            run.priority.scheduling_class().is_non_interactive()
                                && !self.running_has_parked_gpu_ancestor(*job_id)
                                && !matches!(run.not_yieldable, Some(NotYieldableGuard { until: None }))
                        }))
                        .then(|| r.last_step_ms.unwrap_or(DEFAULT_YIELD_ETA_MS)),
                ),
                _ => (false, None),
            };
            (gpu.clone(), GpuStatusOverlay {
                gpu: gpu.clone(), tier1_capable, tier2_yield_eta_ms,
                nvml_free_bytes: r.nvml_free.unwrap_or(0), varena_reclaimable_bytes: r.reclaimable,
                varena_pinned_bytes: r.pinned, nccl_comm_bytes: r.nccl_comm,
                warm_models: r.warm_models.iter().cloned().collect(),
                worker_reported: r.worker_reported,
                telemetry_reported: r.nvml_free.is_some(), busy: matches!(r.state, GpuState::Busy { .. } | GpuState::Suspended { .. }), host_ram_used_bytes: r.host_used,
            })
        }).collect()
    }

    /// Pure deterministic state transition: apply `ev` at `at` and return emitted shell commands.
    pub fn apply(&mut self, at: Tick, ev: Event) -> Vec<Command> {
        let mut cmds = Vec::new();
        match ev {
            Event::BootTopology { gpus, topology, host_budget_limit_bytes } => {
                *self = Self { topology, host_budget_limit_bytes, ..Self::default() };
                for info in gpus { self.gpus.insert(info.gpu.clone(), GpuRecord::from_info(&info)); cmds.push(Command::SpawnWorker { gpu: info.gpu, next_incarnation: 1 }); }
            }
            Event::WorkerRegistered { gpu, worker_incarnation, step_yield, nccl_version, can_serve_concurrent_borrower } => {
                let standalone_jid = self.standalone_job_on_gpu(&gpu);
                if let Some(r) = self.gpus.get_mut(&gpu).filter(|r| worker_incarnation >= r.incarnation) {
                    if worker_incarnation > r.incarnation { r.worker_reported = false; }
                    (r.incarnation, r.registered, r.step_yield, r.nccl_version, r.can_serve_concurrent_borrower) = (worker_incarnation, true, step_yield, nccl_version, can_serve_concurrent_borrower);
                    r.concurrent_llm = false;
                    // Only transition transient spawn/respawn `Out` states to `Healthy` (or back to
                    // `Busy` if an independent standalone child/job is still draining on this GPU);
                    // a hardware/NVML `GpuFault` must be cleared explicitly by `Event::GpuRecovered` (`P1-7`).
                    if matches!(r.state, GpuState::Out { .. }) && !r.gpu_faulted {
                        r.state = if let Some(jid) = standalone_jid {
                            GpuState::Busy { job_id: jid, gang_gpus: vec![gpu.clone()], phase: StagePhase::Encode }
                        } else {
                            GpuState::Healthy { idle_since: at }
                        };
                    }
                    self.pump(at, &mut cmds);
                }
            }
            Event::WorkerLlmConcurrency { gpu, worker_incarnation, enabled } => if let Some(r) = self.gpus.get_mut(&gpu).filter(|r| r.registered && r.incarnation == worker_incarnation) {
                r.concurrent_llm = enabled;
                self.pump(at, &mut cmds);
            },
            Event::WorkerExited { gpu, worker_incarnation, reason } => self.handle_gpu_down(at, gpu, Some(worker_incarnation), reason, &mut cmds),
            Event::GpuFault { gpu, reason } => self.handle_gpu_down(at, gpu, None, reason, &mut cmds),
            Event::GpuRecovered { gpu } => {
                let standalone_jid = self.standalone_job_on_gpu(&gpu);
                if let Some(r) = self.gpus.get_mut(&gpu) {
                    r.gpu_faulted = false;
                    if r.registered && matches!(r.state, GpuState::Out { .. }) {
                        r.state = if let Some(jid) = standalone_jid {
                            GpuState::Busy { job_id: jid, gang_gpus: vec![gpu.clone()], phase: StagePhase::Encode }
                        } else {
                            GpuState::Healthy { idle_since: at }
                        };
                        self.pump(at, &mut cmds);
                    } else if !r.registered && matches!(r.state, GpuState::Out { .. }) {
                        r.state = GpuState::Out { reason: "spawning".into() };
                    }
                }
            }
            Event::ResidencyReport { gpu, worker_incarnation, residency } => if let Some(r) = self.gpus.get_mut(&gpu).filter(|r| r.incarnation == worker_incarnation) {
                r.worker_reported = true;
                (r.nvml_free, r.reclaimable, r.pinned, r.nccl_comm, r.host_used) = (Some(residency.nvml_free_bytes), residency.varena_reclaimable_bytes, residency.varena_pinned_bytes, residency.nccl_comm_bytes, residency.host_ram_used_bytes);
                r.busy_report_received = matches!(r.state, GpuState::Busy { .. }) && !residency.quiescent;
                r.warm_models = residency.resident_models.into_iter().filter(|m| m.tier == ResidencyTier::Gpu && !m.construction.is_empty()).map(|m| m.construction).collect();
                self.pump(at, &mut cmds);
            },
            Event::NvmlFreeUpdated { gpu, worker_incarnation, nvml_free_bytes, clear_reclaimable } => if let Some(r) = self.gpus.get_mut(&gpu).filter(|r| r.incarnation == worker_incarnation) {
                if let Some(free) = nvml_free_bytes {
                    r.nvml_free = Some(free);
                }
                if clear_reclaimable && matches!(r.state, GpuState::Healthy { .. }) {
                    r.reclaimable = 0;
                    r.pinned = 0;
                    r.warm_models.clear();
                }
                self.pump(at, &mut cmds);
            },
            Event::WarmModelsUpdated { gpu, worker_incarnation, warm_models } => if let Some(r) = self.gpus.get_mut(&gpu).filter(|r| r.incarnation == worker_incarnation) {
                r.warm_models = warm_models.into_iter().filter(|m| !m.is_empty()).collect();
                self.pump(at, &mut cmds);
            },
            Event::SubmitJob(mut spec) => if !self.queued.contains_key(&spec.id) && !self.running.contains_key(&spec.id) {
                if spec.enqueued_at.0 == 0 { spec.enqueued_at = at; }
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
                self.queued.insert(spec.id, QueuedEntry { spec, skips: 0 }); self.pump(at, &mut cmds);
            },
            Event::PlanFailed { job_id, reason } => { self.abort_queued_job(at, job_id, &reason, &mut cmds); self.pump_all(at, &mut cmds); }
            Event::CancelJob { job_id, reason } => if self.queued.contains_key(&job_id) { self.abort_queued_job(at, job_id, &reason, &mut cmds); self.pump_all(at, &mut cmds); } else if let Some(run) = self.running.get_mut(&job_id) {
                run.canceling = Some(reason.clone());
                let gpus = run.gang_gpus.clone();
                let is_standalone = run.standalone_on_gpu.is_some();
                self.clear_aborting_preemptions_for_job(job_id);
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
                for g in gpus { if let Some(r) = self.gpus.get(&g).filter(|r| r.registered || is_standalone) { cmds.push(Command::CancelWorkerJob { job_id, gpu: g, worker_incarnation: r.incarnation, reason: reason.clone() }); } }
                self.on_job_canceled_for_elastic(at, job_id, &reason, &mut cmds);
            },
            Event::JobProgress { job_id, gpu, phase, step_ms, remaining_ms } => {
                let is_rank0 = self.running.get(&job_id).is_some_and(|r| r.gang_gpus.first() == Some(&gpu));
                let gpus = if is_rank0 { self.running[&job_id].gang_gpus.clone() } else { vec![gpu] };
                for g in gpus { if let Some(r) = self.gpus.get_mut(&g) { if let GpuState::Busy { job_id: jid, phase: p, .. } = &mut r.state { if *jid == job_id { *p = phase; if step_ms.is_some() { r.last_step_ms = step_ms; } if remaining_ms.is_some() { r.remaining_ms = remaining_ms; } } } } }
                if phase.is_yieldable() {
                    if let Some(run) = self.running.get_mut(&job_id) {
                        run.not_yieldable = None;
                        if is_rank0 {
                            if let (Some(tot), Some(ms), Some(rem)) = (run.total_steps, step_ms.filter(|&m| m > 0), remaining_ms) {
                                run.current_step = tot.saturating_sub(rem / ms);
                            } else if step_ms.is_some() {
                                run.current_step = run.current_step.saturating_add(1);
                            }
                        }
                        if run.resumed_awaiting_progress { run.resumed_awaiting_progress = false; self.interactive_consecutive = 0; }
                    }
                    self.pump(at, &mut cmds);
                } else {
                    self.on_non_yieldable_phase_for_elastic(at, job_id, &mut cmds);
                }
            }
            Event::JobFinished { job_id, ok, detail } => if let Some(run) = self.running.remove(&job_id) {
                self.clear_aborting_preemptions_for_job(job_id);
                self.on_job_finished_for_elastic(at, job_id, run.slab_id.as_deref(), &mut cmds);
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
                cmds.push(if ok && run.canceling.is_none() { Command::CompleteJob { job_id } } else { Command::FailJob { job_id, reason: run.canceling.unwrap_or(detail) } });
                if let Some(co_gpu) = run.coresident_on {
                    if self.coresident_by_gpu.get(&co_gpu) == Some(&job_id) { self.coresident_by_gpu.remove(&co_gpu); }
                } else if let Some(victim_id) = run.borrowed_from_victim {
                    self.on_borrower_finished(at, victim_id, job_id, &mut cmds);
                } else {
                    if self.preemptions.contains_key(&job_id) { self.on_victim_finished_early(at, job_id); }
                    for g in &run.gang_gpus { if let Some(r) = self.gpus.get_mut(g).filter(|r| matches!(r.state, GpuState::Busy { job_id: jid, .. } if jid == job_id)) {
                        r.busy_report_received = false;
                        if let Some(co_id) = self.coresident_by_gpu.remove(g) { (r.state, r.remaining_ms, r.last_step_ms) = (GpuState::Busy { job_id: co_id, gang_gpus: vec![g.clone()], phase: StagePhase::Encode }, None, None); if let Some(co) = self.running.get_mut(&co_id) { co.coresident_on = None; } }
                        else { (r.state, r.remaining_ms, r.last_step_ms) = (GpuState::Healthy { idle_since: at }, None, None); }
                    } }
                }
                self.prune_fairness_state(); self.pump_all(at, &mut cmds);
            },
            Event::NcclUniqueIdMinted { comm_id, comm_generation, gang_gpus, unique_id_b64, worker_incarnation } => {
                let key = CommKey::new(gang_gpus);
                if key.rank0().is_none_or(|r0| !self.live_inc(r0, worker_incarnation)) || !key.0.iter().all(|g| self.gpus.get(g).is_some_and(GpuRecord::is_live)) { return cmds; }
                let Some(CommState::Minting { comm_id: c, comm_generation: g, waiting_jobs }) = self.comms.get(&key) else { return cmds };
                if (*c, *g) != (comm_id, comm_generation) { return cmds; }
                let (wj, ord) = (waiting_jobs.clone(), key.0.iter().map(|g| self.gpus[g].ordinal).collect::<Vec<_>>());
                self.comms.insert(key.clone(), CommState::Initializing { comm_id, comm_generation, ready_ranks: BTreeSet::new(), waiting_jobs: wj });
                for (rank, gpu) in key.0.iter().enumerate() { cmds.push(Command::InitNcclComm { gpu: gpu.clone(), worker_incarnation: self.gpus[gpu].incarnation, comm_id, comm_generation, gang_gpus: key.0.clone(), rank: rank as u32, world_size: key.len() as u32, ordered_physical_ranks: ord.clone(), unique_id_b64: unique_id_b64.clone() }); }
            }
            Event::NcclCommReady { comm_id, comm_generation, gang_gpus, gpu, worker_incarnation, comm_vram_bytes } => {
                let key = CommKey::new(gang_gpus);
                if !self.live_inc(&gpu, worker_incarnation) || !key.contains(&gpu) { return cmds; }
                let Some(CommState::Initializing { comm_id: c, comm_generation: g, ready_ranks, waiting_jobs }) = self.comms.get_mut(&key) else { return cmds };
                if (*c, *g) != (comm_id, comm_generation) { return cmds; }
                ready_ranks.insert(gpu.clone());
                if let Some(r) = self.gpus.get_mut(&gpu) { r.nccl_comm = r.nccl_comm.max(comm_vram_bytes); }
                if ready_ranks.len() == key.len() {
                    let jobs = std::mem::take(waiting_jobs);
                    self.comms.insert(key.clone(), CommState::Ready { comm_id, comm_generation, comm_vram_bytes });
                    self.touch_comm_used(&key);
                    if self.active_comm_init.as_ref() == Some(&key) { self.active_comm_init = None; }
                    for jid in jobs { if let Some(e) = self.queued.remove(&jid) { self.dispatch_job(at, e.spec, key.0.clone(), Some((comm_id, comm_generation)), &mut cmds); } }
                    self.on_elastic_comm_ready(at, &key, comm_id, comm_generation, &mut cmds);
                    self.pump_all(at, &mut cmds);
                }
            }
            Event::NcclInitFailed { comm_id, comm_generation, gang_gpus, gpu, worker_incarnation, detail } => {
                let key = CommKey::new(gang_gpus);
                if self.gpus.get(&gpu).is_none_or(|r| r.incarnation != worker_incarnation) { return cmds; }
                let (was_init, waiting) = match self.comms.get(&key) {
                    Some(CommState::Minting { comm_id: c, comm_generation: g, waiting_jobs }) if (*c, *g) == (comm_id, comm_generation) => (false, waiting_jobs.clone()),
                    Some(CommState::Initializing { comm_id: c, comm_generation: g, waiting_jobs, .. }) if (*c, *g) == (comm_id, comm_generation) => (true, waiting_jobs.clone()),
                    _ => return cmds,
                };
                if self.active_comm_init.as_ref() == Some(&key) { self.active_comm_init = None; }
                if was_init { self.abort_comm_peers(&key, comm_id, comm_generation, Some(&gpu), &detail, &mut cmds); } else { self.comms.remove(&key); self.comm_last_used.remove(&key); }
                let reason = format!("nccl_init_failed: {detail}");
                for jid in waiting { self.fail_waiting_job(at, jid, &reason, &mut cmds); }
                self.on_elastic_comm_failed(at, &key, &reason, &mut cmds);
                self.prune_fairness_state(); self.pump_all(at, &mut cmds);
            }
            Event::NcclCommInvalidated { comm_id, comm_generation, gang_gpus, reason } => {
                let key = CommKey::new(gang_gpus);
                let Some(st) = self.comms.get(&key).cloned() else { return cmds };
                if st.ids() != (comm_id, comm_generation) { return cmds; }
                match st {
                    CommState::Aborting { .. } => return cmds,
                    CommState::Minting { waiting_jobs, .. } => {
                        if self.active_comm_init.as_ref() == Some(&key) { self.active_comm_init = None; }
                        self.comms.remove(&key);
                        self.comm_last_used.remove(&key);
                        for jid in waiting_jobs { self.fail_waiting_job(at, jid, &reason, &mut cmds); }
                    }
                    CommState::Initializing { waiting_jobs, .. } => {
                        if self.active_comm_init.as_ref() == Some(&key) { self.active_comm_init = None; }
                        self.abort_comm_peers(&key, comm_id, comm_generation, None, &reason, &mut cmds);
                        for jid in waiting_jobs { self.fail_waiting_job(at, jid, &reason, &mut cmds); }
                    }
                    CommState::Ready { .. } => {
                        self.abort_comm_peers(&key, comm_id, comm_generation, None, &reason, &mut cmds);
                    }
                }
                self.on_elastic_comm_failed(at, &key, &reason, &mut cmds);
                self.prune_fairness_state(); self.pump_all(at, &mut cmds);
            }
            Event::NcclCommAborted { comm_id, comm_generation, gang_gpus, gpu, worker_incarnation } => {
                let key = CommKey::new(gang_gpus);
                if self.gpus.get(&gpu).is_some_and(|r| r.incarnation == worker_incarnation) {
                    let mut should_pump = self
                        .aborting_init_gpus
                        .get(&gpu)
                        .is_some_and(|&ids| ids == (comm_id, comm_generation))
                        && self.aborting_init_gpus.remove(&gpu).is_some();
                    if self.aborting_ranks.get_mut(&key).is_some_and(|(c, g, p)| (*c, *g) == (comm_id, comm_generation) && { p.remove(&gpu); p.is_empty() }) {
                        self.aborting_ranks.remove(&key);
                        if matches!(self.comms.get(&key), Some(CommState::Aborting { comm_id: c, comm_generation: g }) if (*c, *g) == (comm_id, comm_generation)) {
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
            Event::GangStepStopped { stamp, gpu, step_idx, collectives_drained } => self.on_gang_step_stopped(at, stamp, gpu, step_idx, collectives_drained, &mut cmds),
            Event::AckYielded { stamp, gpu, freed_vram_bytes, post_reclaim_free_bytes } => self.on_ack_yielded(at, stamp, gpu, freed_vram_bytes, post_reclaim_free_bytes, &mut cmds),
            Event::AckNotYieldable { stamp, gpu, eta_ms, reason } => self.on_ack_not_yieldable(at, stamp, gpu, eta_ms, reason, &mut cmds),
            Event::LenderRestored { stamp, gpu, ok, registration_valid } => self.on_lender_restored(at, stamp, gpu, ok, registration_valid, &mut cmds),
            Event::GangResumed { stamp, gpu, step_idx } => {
                self.on_gang_resumed(at, stamp, gpu.clone(), step_idx, &mut cmds);
                self.on_aborting_reconfig_resumed(&gpu, stamp, step_idx);
            }
            Event::ParentGpuReleased { job_id, grant_token } => self.on_parent_gpu_released(at, job_id, grant_token, &mut cmds),
            Event::ParentGpuReacquireRequested { job_id, grant_token } => self.on_parent_gpu_reacquire_requested(at, job_id, grant_token, &mut cmds),
            Event::ExpandRankStaged { stamp, gpu, ready, detail } => self.on_expand_rank_staged(at, stamp, gpu, ready, detail, &mut cmds),
            Event::GangReconfigStopped { stamp, gpu, step_idx, collectives_drained } => self.on_gang_reconfig_stopped(at, stamp, gpu, step_idx, collectives_drained, &mut cmds),
            Event::GangReconfigResumed { stamp, gpu, step_idx, new_world_size } => self.on_gang_reconfig_resumed(at, stamp, gpu, step_idx, new_world_size, &mut cmds),
            Event::GangReconfigRejected { stamp, gpu, reason } => self.on_gang_reconfig_rejected(at, stamp, gpu, reason, &mut cmds),
        }
        cmds
    }

    pub(crate) fn live_inc(&self, gpu: &PhysicalGpuId, inc: u64) -> bool { self.gpus.get(gpu).is_some_and(|r| r.registered && r.incarnation == inc) }
    /// True when `job_id` was admitted onto `gpu` as a Tier-1 co-resident or Tier-2 suspended-lender
    /// borrower and must therefore execute in an isolated standalone worker process rather than
    /// attaching to the busy/suspended permanent worker on `gpu`.
    pub(crate) fn is_job_borrowing_gpu(&self, job_id: JobId, gpu: &PhysicalGpuId) -> bool {
        self.running.get(&job_id).is_some_and(|run| {
            (run.borrowed_from_victim.is_some() && run.gang_gpus.contains(gpu))
                || run.coresident_on.as_ref() == Some(gpu)
        })
    }
    pub(super) fn can_borrow_gpu(&self, spec: &JobSpec, gpu: &PhysicalGpuId) -> bool {
        // The permanent worker is parked. The standalone assignee has no permanent
        // worker control channel on which to negotiate a second borrower.
        !self.has_suspended_parent_on_gpu(gpu)
            && (spec.independent_borrower_path || self.gpus.get(gpu).is_some_and(|r| r.can_serve_concurrent_borrower))
    }
    pub(super) fn touch_comm_used(&mut self, key: &CommKey) {
        self.comm_use_seq = self.comm_use_seq.saturating_add(1);
        self.comm_last_used.insert(key.clone(), self.comm_use_seq);
    }
    pub(super) fn live_comms_on_gpu(&self, gpu: &PhysicalGpuId) -> usize {
        self.comms.iter().filter(|(k, st)| k.contains(gpu) && !matches!(st, CommState::Minting { .. })).count()
    }
    fn comm_is_in_use(&self, key: &CommKey, cid: u64, cgen: u64) -> bool {
        self.running.values().any(|r| r.comm == Some((cid, cgen)) || CommKey::new(r.gang_gpus.clone()) == *key)
            || self.elastic_reconfigs.values().any(|er| er.uses_comm(key, cid, cgen))
    }
    fn handle_gpu_down(&mut self, at: Tick, gpu: PhysicalGpuId, exited_inc: Option<u64>, reason: String, cmds: &mut Vec<Command>) {
        let Some(r) = self.gpus.get_mut(&gpu) else { return };
        if exited_inc.is_some_and(|inc| inc < r.incarnation) { return; }
        let dead_inc = r.incarnation;
        let respawn = exited_inc.map(|_| {
            r.incarnation = r.incarnation.saturating_add(1);
            r.worker_reported = false;
            (r.registered, r.can_serve_concurrent_borrower, r.concurrent_llm, r.nvml_free, r.reclaimable, r.busy_report_received, r.pinned, r.nccl_comm, r.host_used) = (false, false, false, None, 0, false, 0, 0, 0);
            r.warm_models.clear();
            r.incarnation
        });
        if respawn.is_none() {
            r.gpu_faulted = true;
        }
        (r.state, r.remaining_ms, r.last_step_ms) = (GpuState::Out { reason: reason.clone() }, None, None);
        self.aborting_init_gpus.remove(&gpu);
        if respawn.is_some() { self.gpu_attached_slabs.remove(&gpu); }
        self.isolate_gpu_fault(at, &gpu, exited_inc.map(|_| dead_inc), &reason, cmds);
        if let Some(next_incarnation) = respawn { cmds.push(Command::SpawnWorker { gpu, next_incarnation }); }
        self.pump_all(at, cmds);
    }
    pub(super) fn pump_all(&mut self, at: Tick, cmds: &mut Vec<Command>) { self.pump_pending_comm_inits(at, cmds); self.pump(at, cmds); }
    fn waiting_comm_key(&self, job_id: JobId) -> Option<&CommKey> {
        self.pending_comm_inits.iter().find(|p| p.job_id == job_id).map(|p| &p.key).or_else(|| {
            self.comms.iter().find_map(|(k, s)| match s {
                CommState::Minting { waiting_jobs, .. } | CommState::Initializing { waiting_jobs, .. } if waiting_jobs.contains(&job_id) => Some(k),
                _ => None,
            })
        })
    }
    pub(super) fn job_already_waiting_comm_init(&self, job_id: JobId) -> bool { self.waiting_comm_key(job_id).is_some() }
    fn release_drain_for(&mut self, at: Tick, job_id: JobId) { for r in self.gpus.values_mut() { if matches!(r.state, GpuState::DrainingForGang { target_job } if target_job == job_id) { r.state = GpuState::Healthy { idle_since: at }; } } }
    fn release_stale_drains(&mut self, at: Tick) -> bool {
        let any_busy = self.gpus.values().any(|r| matches!(r.state, GpuState::Busy { .. } | GpuState::Suspended { .. }));
        let stale_gpus: Vec<PhysicalGpuId> = self.gpus.iter().filter_map(|(gpu, r)| {
            let GpuState::DrainingForGang { target_job } = r.state else { return None };
            let valid = if let Some(key) = self.waiting_comm_key(target_job) {
                key.contains(gpu)
            } else {
                any_busy && self.queued.get(&target_job).is_some_and(|e| self.find_drain_target(&e.spec).is_some_and(|t| t.contains(gpu)))
            };
            (!valid).then(|| gpu.clone())
        }).collect();
        for gpu in &stale_gpus {
            if let Some(r) = self.gpus.get_mut(gpu) {
                r.state = GpuState::Healthy { idle_since: at };
            }
        }
        !stale_gpus.is_empty()
    }
    fn fail_waiting_job(&mut self, at: Tick, job_id: JobId, reason: &str, cmds: &mut Vec<Command>) {
        self.release_drain_for(at, job_id); self.release_job_resources(job_id, &[], None, cmds); self.queued.remove(&job_id);
        cmds.push(Command::FailJob { job_id, reason: reason.to_owned() });
    }
    pub(super) fn abort_comm_peers(&mut self, key: &CommKey, comm_id: u64, comm_generation: u64, exclude: Option<&PhysicalGpuId>, reason: &str, cmds: &mut Vec<Command>) {
        let from_init = matches!(self.comms.get(key), Some(CommState::Initializing { .. }));
        let mut waiting = BTreeSet::new();
        for peer in key.0.iter().filter(|p| exclude != Some(*p)) {
            if let Some(r) = self.gpus.get(peer).filter(|r| r.is_live()) {
                waiting.insert(peer.clone());
                if from_init {
                    self.aborting_init_gpus.insert(peer.clone(), (comm_id, comm_generation));
                }
                cmds.push(Command::AbortNcclComm { gpu: peer.clone(), worker_incarnation: r.incarnation, comm_id, comm_generation, gang_gpus: key.0.clone(), reason: reason.to_owned() });
            }
        }
        if waiting.is_empty() { self.comms.remove(key); self.comm_last_used.remove(key); self.aborting_ranks.remove(key); } else { self.comms.insert(key.clone(), CommState::Aborting { comm_id, comm_generation }); self.aborting_ranks.insert(key.clone(), (comm_id, comm_generation, waiting)); }
    }

    fn isolate_gpu_fault(&mut self, at: Tick, dead: &PhysicalGpuId, worker_exited_inc: Option<u64>, reason: &str, cmds: &mut Vec<Command>) {
        let msg = format!("gpu {dead} fault: {reason}");
        for key in self.comms.keys().filter(|k| k.contains(dead)).cloned().collect::<Vec<_>>() {
            let Some(st) = self.comms.get(&key).cloned() else { continue };
            let (cid, cgen) = st.ids();
            if self.active_comm_init.as_ref() == Some(&key) { self.active_comm_init = None; }
            match &st {
                CommState::Ready { .. } | CommState::Initializing { .. } => self.abort_comm_peers(&key, cid, cgen, Some(dead), reason, cmds),
                CommState::Minting { .. } => { self.comms.remove(&key); self.comm_last_used.remove(&key); self.aborting_ranks.remove(&key); }
                CommState::Aborting { .. } => {
                    let done = self.aborting_ranks.get_mut(&key).is_none_or(|(_, _, p)| { p.remove(dead); p.is_empty() });
                    if done { self.comms.remove(&key); self.comm_last_used.remove(&key); self.aborting_ranks.remove(&key); }
                }
            }
            if let CommState::Minting { waiting_jobs, .. } | CommState::Initializing { waiting_jobs, .. } = st { for jid in waiting_jobs { self.fail_waiting_job(at, jid, &msg, cmds); } }
        }
        let mut kept = VecDeque::new();
        while let Some(p) = self.pending_comm_inits.pop_front() {
            if p.key.contains(dead) {
                if self.queued.contains_key(&p.job_id) { self.fail_waiting_job(at, p.job_id, &msg, cmds); }
            } else { kept.push_back(p); }
        }
        self.pending_comm_inits = kept;
        self.abort_preemptions_for_dead_gpu(at, dead, &msg, cmds);
        self.on_gpu_down_for_elastic(at, dead, &msg, cmds);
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
        // Crash safety (`GEMINI-NEXT-11` §4 #5): when the permanent worker crashes while a parent
        // is parked on `dead`, any standalone child/job executing in a separate OS process on
        // `dead` is STILL occupying `dead` until its own `JobFinished` arrives. Keep it in
        // `self.running` (canceling orphaned descendants of crashed parents immediately) so GPU
        // `dead` is NEVER handed to another job after respawn while the standalone child drains!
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
            .filter(|(jid, run)| !permanent_dead.contains(jid) && self.is_descendant_of_any(run.caller_id, &crashed_roots))
            .map(|(&jid, _)| jid)
            .collect();
        for &job_id in &surviving_standalone {
            if let Some(run) = self.running.get_mut(&job_id) {
                run.coresident_on = None;
                run.borrowed_from_victim = None;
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
                    if r.is_live() { cmds.push(Command::CancelWorkerJob { job_id, gpu: peer.clone(), worker_incarnation: r.incarnation, reason: msg.clone() }); }
                    if matches!(r.state, GpuState::Busy { job_id: jid, .. } if jid == job_id) { (r.state, r.remaining_ms, r.last_step_ms) = (GpuState::Healthy { idle_since: at }, None, None); }
                }
            }
            cmds.push(Command::FailJob { job_id, reason: msg.clone() });
        }
        self.release_stale_drains(at);
        self.prune_fairness_state();
    }
    fn abort_queued_job(&mut self, at: Tick, job_id: JobId, reason: &str, cmds: &mut Vec<Command>) {
        self.pending_comm_inits.retain(|p| p.job_id != job_id);
        let mut empty = None;
        for (key, st) in &mut self.comms {
            let (was_init, cid, cgen, wj) = match st { CommState::Minting { comm_id, comm_generation, waiting_jobs } => (false, *comm_id, *comm_generation, waiting_jobs), CommState::Initializing { comm_id, comm_generation, waiting_jobs, .. } => (true, *comm_id, *comm_generation, waiting_jobs), _ => continue };
            let had = !wj.is_empty(); wj.retain(|&id| id != job_id);
            if had && wj.is_empty() { empty = Some((key.clone(), cid, cgen, was_init)); }
        }
        if let Some((key, cid, cgen, was_init)) = empty {
            if self.active_comm_init.as_ref() == Some(&key) { self.active_comm_init = None; }
            if was_init { self.abort_comm_peers(&key, cid, cgen, None, reason, cmds); } else { self.comms.remove(&key); }
        }
        self.fail_waiting_job(at, job_id, reason, cmds); self.prune_fairness_state();
    }
    fn reserve_job_host_ram(&mut self, spec: &JobSpec, width: usize) -> Option<String> {
        self.host_ram_by_job.insert(spec.id, spec.per_rank_host_ram_bytes.saturating_mul(width as u64));
        slab_key_for(spec).inspect(|k| { self.shared_slabs.entry(k.clone()).or_insert_with(|| (spec.shared_slab_bytes, BTreeSet::new())).1.insert(spec.id); })
    }
    pub(super) fn release_job_resources(&mut self, job_id: JobId, gang_gpus: &[PhysicalGpuId], slab_id: Option<&str>, cmds: &mut Vec<Command>) {
        self.host_ram_by_job.remove(&job_id);
        self.shared_slabs.retain(|_, (_, h)| { h.remove(&job_id); !h.is_empty() });
        if let Some(sid) = slab_id {
            for gpu in gang_gpus {
                if self.gpu_attached_slabs.get_mut(gpu).and_then(|m| { let c = m.get_mut(sid)?; *c = c.saturating_sub(1); if *c == 0 { m.remove(sid); Some(true) } else { Some(false) } }).unwrap_or(false) {
                    if let Some(r) = self.gpus.get(gpu).filter(|r| r.is_live()) { cmds.push(Command::DetachSharedSlab { gpu: gpu.clone(), worker_incarnation: r.incarnation, slab_id: sid.to_owned() }); }
                }
            }
        }
    }
    /// Check host-RAM fit for placing `spec` at width `w` onto `target_gpus`.
    /// When `target_gpus` are idle (`GpuState::Healthy` / `DrainingForGang`), their clean
    /// worker host cache is reclaimed before the incoming job (including standalone LLMs)
    /// loads; busy/suspended GPUs are never excluded (`committed_host_ram_with`).
    pub(super) fn host_ram_fits_on_gpus(&self, spec: &JobSpec, target_gpus: &[PhysicalGpuId], w: usize) -> bool {
        let delta = slab_key_for(spec).filter(|k| !self.shared_slabs.contains_key(k)).map_or(0, |_| spec.shared_slab_bytes);
        self.committed_host_ram_excluding(Some(spec.id), target_gpus)
            .saturating_add(spec.per_rank_host_ram_bytes.saturating_mul(w as u64))
            .saturating_add(delta)
            <= self.host_budget_limit_bytes
    }
    pub(super) fn host_ram_fits_now(&self, spec: &JobSpec, w: usize) -> bool {
        self.host_ram_fits_on_gpus(spec, &[], w)
    }
    /// Host-RAM check for Tier 2 borrowing against a single-GPU victim (`P1-5`): excludes the
    /// victim's yieldable reservation while retaining any live reported `host_used` on that GPU
    /// and all other active jobs/idle workers/shared slabs.
    pub(super) fn host_ram_fits_with_victim_yield(&self, spec: &JobSpec, victim_id: JobId) -> bool {
        let delta = slab_key_for(spec).filter(|k| !self.shared_slabs.contains_key(k)).map_or(0, |_| spec.shared_slab_bytes);
        self.committed_host_ram_with(Some(spec.id), Some(victim_id), &[])
            .saturating_add(spec.per_rank_host_ram_bytes)
            .saturating_add(delta)
            <= self.host_budget_limit_bytes
    }
    fn compute_dispatch_host_credit(&self, spec: &JobSpec, gang_gpus: &[PhysicalGpuId], yielding_victim: Option<JobId>) -> u64 {
        if self.host_budget_limit_bytes == 0 { return 0; }
        let reset = if yielding_victim.is_some() { &[][..] } else { gang_gpus };
        let other = self.committed_host_ram_with(Some(spec.id), yielding_victim, reset);
        let per_rank_cap = self.host_budget_limit_bytes.saturating_sub(other) / (gang_gpus.len().max(1) as u64);
        spec.effective_host_ram_credit_bytes().min(per_rank_cap).max(spec.per_rank_host_ram_bytes)
    }
    pub(super) fn compute_lender_restore_credit(&self, victim_id: JobId, lending_gpu: &PhysicalGpuId) -> u64 {
        let Some(run) = self.running.get(&victim_id) else { return 0 };
        if self.host_budget_limit_bytes == 0 { return 0; }
        let total = self.committed_host_ram_excluding(None, &[]);
        let lender_obs = self.gpus.get(lending_gpu).filter(|r| r.nvml_free.is_some()).map_or(0, |r| r.host_used);
        let lender_counted = run.per_rank_host_ram_bytes.max(lender_obs);
        let avail_for_lender = self.host_budget_limit_bytes.saturating_sub(total.saturating_sub(lender_counted));
        run.effective_host_ram_credit_bytes().min(avail_for_lender).max(run.per_rank_host_ram_bytes)
    }
    pub(super) fn effective_widths(&self, spec: &JobSpec) -> Vec<u32> {
        let raw = if spec.allowed_widths.is_empty() { vec![1] } else { spec.allowed_widths.clone() };
        sanitize_ulysses_degrees(&raw.into_iter().filter(|&w| spec.is_gang_capable || w == 1).collect::<Vec<_>>(), self.gpus.len() as u32)
    }
    /// Single shared width-feasibility predicate for BOTH dispatch and drain (`B4a`):
    /// validates hardware/topology/host-RAM feasibility first, then applies the automatic
    /// token-efficiency heuristic only when the caller did not pin an explicit width AND a
    /// smaller efficient width exists.
    pub(super) fn feasible_widths(&self, spec: &JobSpec) -> Vec<u32> {
        let fitting = self.fitting_gpus(spec, false);
        let hw: Vec<u32> = self.effective_widths(spec).into_iter().filter(|&w| {
            spec.per_rank_host_ram_bytes.saturating_mul(w as u64).saturating_add(spec.shared_slab_bytes) <= self.host_budget_limit_bytes
                && self.find_best_gang_subset(w as usize, &fitting, spec).is_some()
        }).collect();
        if hw.is_empty() || spec.explicit_width || spec.workload_tokens == 0 { return hw; }
        let ic = self.topology.to_interconnect_class();
        let efficient: Vec<u32> = hw.iter().copied().filter(|&w| w <= 1 || spec.workload_tokens >= min_tokens_for_width(ic, w, 0, 0)).collect();
        if efficient.is_empty() { hw } else { efficient }
    }
    pub(super) fn ordered_gpus(&self) -> Vec<PhysicalGpuId> {
        let mut v: Vec<(u32, PhysicalGpuId)> = self.gpus.iter().map(|(id, r)| (r.ordinal, id.clone())).collect();
        v.sort(); v.into_iter().map(|(_, id)| id).collect()
    }
    /// Physical free VRAM genuinely available on a GPU whose permanent worker is parked inside a
    /// parent `on_invoke`. Because the parked worker cannot service `release_constructions`
    /// (`gpu_service.rs:2059`), NEVER add `r.reclaimable` to `nvml_free` while parked.
    fn parked_gpu_free_vram(&self, gpu: &PhysicalGpuId) -> u64 {
        let Some(r) = self.gpus.get(gpu) else {
            return 0;
        };
        let free = match r.nvml_free {
            Some(f) => f,
            None => r
                .total_vram
                .saturating_sub(r.pinned.saturating_add(r.reclaimable)),
        };
        if r.total_vram > 0 {
            free.min(r.total_vram)
        } else {
            free
        }
    }
    fn avail_vram_for_gpu(&self, gpu: &PhysicalGpuId) -> u64 {
        if self.has_suspended_parent_on_gpu(gpu) {
            self.parked_gpu_free_vram(gpu)
        } else {
            self.gpus.get(gpu).map_or(0, GpuRecord::avail_vram)
        }
    }
    fn fitting_gpus(&self, spec: &JobSpec, idle_only: bool) -> Vec<PhysicalGpuId> {
        self.ordered_gpus().into_iter().filter(|g| {
            let r = &self.gpus[g];
            let idle = matches!(r.state, GpuState::Healthy { .. }) || matches!(r.state, GpuState::DrainingForGang { target_job } if target_job == spec.id);
            let avail = self.avail_vram_for_gpu(g);
            let vram = r.total_vram >= spec.per_rank_vram_bytes && (!matches!(r.state, GpuState::Healthy { .. }) || avail >= spec.per_rank_vram_bytes);
            if idle_only { r.registered && idle && vram && avail >= spec.per_rank_vram_bytes && !self.aborting_init_gpus.contains_key(g) } else { r.is_live() && vram }
        }).collect()
    }
    fn gpu_score(&self, gpu: &PhysicalGpuId, spec: &JobSpec) -> (bool, bool, bool, i64) {
        let r = &self.gpus[gpu];
        let tie = if spec.priority.scheduling_class() == JobPriority::Interactive && spec.allowed_widths == [1] { i64::from(r.ordinal) } else { -i64::from(r.ordinal) };
        (spec.preferred_gpus.contains(gpu), !spec.model_key.is_empty() && r.warm_models.contains(&spec.model_key), r.warm_models.is_empty(), tie)
    }

    pub(super) fn has_gang_subset_in(&self, width: usize, capable: &BTreeSet<PhysicalGpuId>) -> bool {
        if width == 0 || capable.len() < width {
            return false;
        }
        if width == 1 {
            return true;
        }
        match &self.topology {
            PairwiseTopology::SingleGpu => false,
            PairwiseTopology::NvSwitchFull | PairwiseTopology::PcieOnly => true,
            PairwiseTopology::NvLinkIslands { islands } => {
                if width <= islands.iter().map(Vec::len).max().unwrap_or(0) {
                    islands.iter().any(|isl| {
                        isl.len() >= width
                            && isl
                                .windows(width)
                                .any(|w| w.iter().all(|g| capable.contains(g)))
                    })
                } else {
                    (0..islands.len()).any(|s| {
                        let mut acc = 0usize;
                        for isl in &islands[s..] {
                            if !isl.iter().all(|g| capable.contains(g)) {
                                break;
                            }
                            acc += isl.len();
                            if acc >= width {
                                return acc == width;
                            }
                        }
                        false
                    })
                }
            }
        }
    }

    fn find_best_gang_subset(&self, width: usize, eligible: &[PhysicalGpuId], spec: &JobSpec) -> Option<Vec<PhysicalGpuId>> {
        if width == 0 || eligible.len() < width { return None; }
        if width == 1 { return eligible.iter().max_by_key(|g| self.gpu_score(g, spec)).map(|g| vec![g.clone()]); }
        // A parked GPU can dispatch a one-rank standalone worker. Its permanent
        // worker cannot mint or join NCCL until the parent resumes. Apply this
        // before ranking, including drain targets and cached communicators.
        let eset: BTreeSet<&PhysicalGpuId> = eligible.iter()
            .filter(|g| !self.has_suspended_parent_on_gpu(g)).collect();
        if eset.len() < width { return None; }
        let score = |sub: &[PhysicalGpuId]| (sub.iter().filter(|g| spec.preferred_gpus.contains(g)).count(), sub.iter().filter(|g| !spec.model_key.is_empty() && self.gpus[*g].warm_models.contains(&spec.model_key)).count(), matches!(self.comms.get(&CommKey::new(sub.to_vec())), Some(CommState::Ready { .. })), sub.iter().filter(|g| self.gpus[*g].warm_models.is_empty()).count(), -i64::from(sub.iter().map(|g| self.gpus[g].ordinal).min().unwrap_or(0)));
        match &self.topology {
            PairwiseTopology::SingleGpu => None,
            PairwiseTopology::NvLinkIslands { islands } => {
                let mut cands = Vec::new();
                if width <= islands.iter().map(Vec::len).max().unwrap_or(0) {
                    for isl in islands.iter().filter(|i| i.len() >= width) { cands.extend(isl.windows(width).filter(|w| w.iter().all(|g| eset.contains(g))).map(<[PhysicalGpuId]>::to_vec)); }
                } else {
                    for s in 0..islands.len() { let mut acc = Vec::new(); for isl in &islands[s..] { if !isl.iter().all(|g| eset.contains(g)) { break; } acc.extend(isl.iter().cloned()); if acc.len() >= width { if acc.len() == width { cands.push(acc); } break; } } }
                }
                cands.into_iter().max_by_key(|s| score(s)).map(|s| CommKey::new(s).0)
            }
            PairwiseTopology::NvSwitchFull | PairwiseTopology::PcieOnly => {
                let mut ranked: Vec<_> = eligible.iter().filter(|g| eset.contains(g)).cloned().collect();
                ranked.sort_by(|a, b| self.gpu_score(b, spec).cmp(&self.gpu_score(a, spec)));
                let mut best = CommKey::new(ranked[..width].to_vec()).0;
                for (k, st) in &self.comms { if matches!(st, CommState::Ready { .. }) && k.len() == width && k.0.iter().all(|g| eset.contains(g)) && score(&k.0) > score(&best) { best = k.0.clone(); } }
                Some(best)
            }
        }
    }

    /// Check whether `spec` is permanently impossible while every parent in `parked_parents` stays
    /// parked (holding its observed host RAM, shared slabs, and GPU lane).
    ///
    /// Covers:
    /// 1. Host RAM impossibility against the retained host RAM + deduplicated shared slabs of
    ///    `parked_parents` (single parked chain OR multi-parked-parent Hang 2).
    /// 2. Multi-rank gang (`width >= 2`) requiring a GPU held by `parked_parents` (Codex #5428).
    /// 3. Single-rank VRAM exceeding physical free VRAM on parked GPUs (`parked_gpu_free_vram`,
    ///    never counting un-evictable `reclaimable`) when no non-parked GPU can fit `spec`
    ///    (Codex #5419 review item #3, Hang 1 via CPU workflow hops).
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
                let who = if multi_parent_deadlock {
                    "multiple parents are"
                } else {
                    "parent is"
                };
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
            if !widths
                .iter()
                .any(|&w| self.has_gang_subset_in(w as usize, &capable))
            {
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

    /// Detect a descendant job (direct child or multi-hop through CPU workflows, Hang 1) that
    /// CANNOT make progress while its own parked GPU ancestor(s) wait on it.
    fn child_blocked_by_parked_parent(&self, spec: &JobSpec) -> Option<String> {
        let parked: BTreeSet<JobId> = self
            .parked_ancestors_of_caller(spec.caller_id)
            .into_iter()
            .collect();
        self.child_blocked_by_parked_set(spec, &parked, parked.len() > 1)
    }

    /// Banker's-algorithm fixed-point deadlock detector across multiple parked parents (`GEMINI-NEXT-11`
    /// §4 #5 Hang 2): detects when two or more parked parents hold host RAM / VRAM / GPU lanes such
    /// that NONE of them can finish their queued descendants even if every non-stuck job finishes.
    /// Aborts ONE deterministic victim child (newest blocked child) so the remaining parent(s) wake
    /// up, release their resources, and let the surviving parent's child run to completion.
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
                if self
                    .parent_suspended
                    .get(&pid)
                    .is_some_and(|sp| !sp.waiting_reacquire)
                {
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
            let Some(qids) = descendants_by_parent.get(&pid) else {
                continue;
            };
            for &qid in qids {
                let Some(entry) = self.queued.get(&qid) else {
                    continue;
                };
                let Some(reason) =
                    self.child_blocked_by_parked_set(&entry.spec, &stuck, stuck.len() > 1)
                else {
                    continue;
                };
                let self_impossible = self.child_blocked_by_parked_parent(&entry.spec).is_some();
                let key = (self_impossible, entry.spec.enqueued_at, qid);
                let replace = match &victim {
                    None => true,
                    Some((si, t, id, _)) => key > (*si, *t, *id),
                };
                if replace {
                    victim = Some((self_impossible, entry.spec.enqueued_at, qid, reason));
                }
            }
        }
        let Some((_, _, victim_id, reason)) = victim else {
            return false;
        };
        self.abort_queued_job(at, victim_id, &reason, cmds);
        true
    }

    fn planned_width(&self, spec: &JobSpec, widths: &[u32]) -> u32 {
        let ov = self.gpu_status_overlays();
        let states: Vec<GpuPlanState> = self.ordered_gpus().into_iter().map(|g| {
            let (r, o) = (&self.gpus[&g], &ov[&g]);
            let free_ms = match &r.state { GpuState::Healthy { .. } => Some(0.0), GpuState::DrainingForGang { target_job } if *target_job == spec.id => Some(0.0), GpuState::Busy { .. } => r.remaining_ms.map(|m| m as f64), _ => None };
            GpuPlanState { ordinal: r.ordinal as usize, free_ms, out_of_service: !r.is_live(), tier1_capable: o.tier1_capable, tier2_yield_eta_ms: o.tier2_yield_eta_ms, warm_keys: o.warm_models.clone() }
        }).collect();
        let ic = self.topology.to_interconnect_class();
        let top = PlanTopology { interconnect: ic, max_coalesce_batch: MAX_COALESCE_BATCH, max_interactive_consecutive: MAX_INTERACTIVE_CONSECUTIVE, prior_interactive_overtakes: self.interactive_consecutive, gpu_states_preseeded: true };
        let tokens = if spec.workload_tokens > 0 { spec.workload_tokens } else if widths.iter().any(|&w| w > 1) { usize::MAX / 2 } else { 0 };
        let req_priority = if self.has_parked_gpu_ancestor(spec) {
            api::machine::RequestPriority::Interactive
        } else {
            spec.priority.scheduling_class().to_request_priority()
        };
        let item = PlanQueueJob { job: PlanJob { widths: widths.to_vec(), one_ms: spec.estimated_one_gpu_ms.map(|m| m as f64), scaling: Scaling::for_interconnect(ic), ready_ms: Some(0.0), running: None }, priority: req_priority, model_key: Some(spec.model_key.clone()), workload_tokens: tokens };
        plan_queue(&[item], &states, &top).first().map_or(0, |p| p.placed.width)
    }
    fn choose_immediate_placement(&self, spec: &JobSpec) -> Option<Vec<PhysicalGpuId>> {
        let (widths, idle) = (self.feasible_widths(spec), self.fitting_gpus(spec, true));
        if widths.is_empty() || idle.is_empty() { return None; }
        let (ic, planned_w) = (self.topology.to_interconnect_class(), self.planned_width(spec, &widths));
        let scaling = Scaling::for_interconnect(ic);
        let mut viable: Vec<(u32, Vec<PhysicalGpuId>, Option<f64>)> = widths.iter().copied().filter_map(|w| {
            let sub = if w == 1 {
                // Filter candidate single GPUs by per-target host-RAM fit BEFORE ranking so a
                // parked or non-reclaimable GPU winning ordinal tie-break never hides another idle
                // GPU whose clean host cache can be reclaimed (`GEMINI-NEXT-11` §4 #5 Hang 2).
                let host_ok: Vec<PhysicalGpuId> = idle
                    .iter()
                    .filter(|&g| self.host_ram_fits_on_gpus(spec, std::slice::from_ref(g), 1))
                    .cloned()
                    .collect();
                self.find_best_gang_subset(1, &host_ok, spec)?
            } else {
                let sub = self.find_best_gang_subset(w as usize, &idle, spec)?;
                if !self.host_ram_fits_on_gpus(spec, &sub, w as usize) { return None; }
                sub
            };
            if w > 1 && matches!(self.comms.get(&CommKey::new(sub.clone())), Some(CommState::Aborting { .. })) { return None; }
            let eta = spec.estimated_one_gpu_ms.map(|m| (if sub.iter().any(|g| !self.gpus[g].warm_models.contains(&spec.model_key)) { spec.cold_load_ms as f64 } else { 0.0 }) + (m as f64) * scaling.at(w));
            Some((w, sub, eta))
        }).collect();
        if viable.is_empty() { return None; }
        viable.sort_by(|a, b| a.2.unwrap_or(f64::INFINITY).total_cmp(&b.2.unwrap_or(f64::INFINITY)).then_with(|| (b.0 == planned_w).cmp(&(a.0 == planned_w))).then_with(|| b.0.cmp(&a.0)));
        Some(viable.swap_remove(0).1)
    }
    fn find_drain_target(&self, spec: &JobSpec) -> Option<Vec<PhysicalGpuId>> {
        let fitting = self.fitting_gpus(spec, false);
        self.feasible_widths(spec).into_iter().filter(|&w| w > 1).find_map(|w| self.find_best_gang_subset(w as usize, &fitting, spec))
    }

    fn next_candidate(&self, at: Tick, tried: &BTreeSet<JobId>) -> Option<JobId> {
        let elig: Vec<&QueuedEntry> = self.queued.values().filter(|e| !tried.contains(&e.spec.id) && !self.job_already_waiting_comm_init(e.spec.id)).collect();
        let fifo = |e: &QueuedEntry| (e.spec.enqueued_at, e.spec.id);
        // Only children whose ancestor is currently parked holding a GPU jump ahead of the queue;
        // unparked workflow children inherit their root run's priority (`GEMINI-NEXT-11` §4 #4).
        if let Some(c) = elig.iter().copied().filter(|e| self.has_parked_gpu_ancestor(&e.spec)).min_by_key(|e| fifo(e)) { return Some(c.spec.id); }
        let non_int: Vec<&QueuedEntry> = elig.iter().copied().filter(|e| e.spec.priority.scheduling_class().is_non_interactive()).collect();
        if let Some(bg) = non_int.iter().copied().filter(|e| e.spec.priority.scheduling_class() == JobPriority::Background && at.elapsed_since(e.spec.enqueued_at) >= BACKGROUND_STARVE_AGE_MS).min_by_key(|e| fifo(e)) { return Some(bg.spec.id); }
        let warm_idle: BTreeSet<&str> = self.gpus.values().filter(|r| matches!(r.state, GpuState::Healthy { .. })).flat_map(|r| r.warm_models.iter().map(String::as_str)).collect();
        if non_int.is_empty() || self.interactive_consecutive < MAX_INTERACTIVE_CONSECUTIVE {
            if let Some(i) = elig.iter().copied().filter(|e| e.spec.priority.scheduling_class() == JobPriority::Interactive).min_by_key(|e| (!warm_idle.contains(e.spec.model_key.as_str()), fifo(e))) { return Some(i.spec.id); }
        }
        let top = non_int.iter().map(|e| e.spec.priority.scheduling_class()).max()?;
        let tier: Vec<&QueuedEntry> = non_int.into_iter().filter(|e| e.spec.priority.scheduling_class() == top).collect();
        if let Some(s) = tier.iter().copied().filter(|e| e.skips >= MAX_STARVE_SKIPS || at.elapsed_since(e.spec.enqueued_at) >= MAX_STARVE_AGE_MS).min_by_key(|e| fifo(e)) { return Some(s.spec.id); }
        let multi = tier.iter().map(|e| e.spec.model_key.as_str()).collect::<BTreeSet<_>>().len() > 1;
        let under = |m: &str| !multi || self.per_model_served.get(m).copied().unwrap_or(0) < MAX_COALESCE_BATCH;
        self.last_non_interactive_model.as_deref().filter(|m| under(m) && warm_idle.contains(m)).and_then(|m| tier.iter().copied().filter(|e| e.spec.model_key == m).min_by_key(|e| fifo(e)))
            .or_else(|| tier.iter().copied().filter(|e| warm_idle.contains(e.spec.model_key.as_str()) && under(&e.spec.model_key)).min_by_key(|e| fifo(e)))
            .or_else(|| self.last_non_interactive_model.as_deref().filter(|m| multi && !under(m)).and_then(|m| tier.iter().copied().filter(|e| e.spec.model_key != m).min_by_key(|e| fifo(e))))
            .or_else(|| tier.iter().copied().min_by_key(|e| fifo(e))).map(|e| e.spec.id)
    }

    pub(super) fn record_commit_fairness(&mut self, c: &JobSpec) {
        if self.has_parked_gpu_ancestor(c) { return; }
        let prio = c.priority.scheduling_class();
        let non_int_wait = self.has_suspended_non_interactive_victim() || self.queued.values().any(|e| e.spec.id != c.id && e.spec.priority.scheduling_class().is_non_interactive() && !self.job_already_waiting_comm_init(e.spec.id));
        if prio == JobPriority::Interactive { self.interactive_consecutive = if non_int_wait { self.interactive_consecutive.saturating_add(1) } else { 0 }; return; }
        self.interactive_consecutive = 0;
        for o in self.queued.values_mut() { if o.spec.id != c.id && o.spec.priority.scheduling_class() == prio && o.spec.model_key != c.model_key && (o.spec.enqueued_at, o.spec.id) < (c.enqueued_at, c.id) { o.skips = o.skips.saturating_add(1); } }
        if self.last_non_interactive_model.as_deref() == Some(c.model_key.as_str()) { *self.per_model_served.entry(c.model_key.clone()).or_insert(0) += 1; }
        else { self.per_model_served.clear(); self.per_model_served.insert(c.model_key.clone(), 1); }
        self.last_non_interactive_model = Some(c.model_key.clone());
    }
    pub(super) fn prune_fairness_state(&mut self) {
        if self.queued.is_empty() && self.running.is_empty() { self.per_model_served.clear(); self.last_non_interactive_model = None; return; }
        let qm: BTreeSet<String> = self.queued.values().map(|e| e.spec.model_key.clone()).collect();
        self.per_model_served.retain(|m, _| qm.contains(m) || self.last_non_interactive_model.as_deref() == Some(m.as_str()));
    }

    fn dispatch_job(&mut self, at: Tick, spec: JobSpec, gang_gpus: Vec<PhysicalGpuId>, comm: Option<(u64, u64)>, cmds: &mut Vec<Command>) {
        self.dispatch_job_with_mode(at, spec, gang_gpus, comm, DispatchMode::Exclusive, cmds);
    }
    pub(super) fn dispatch_job_with_mode(&mut self, at: Tick, spec: JobSpec, gang_gpus: Vec<PhysicalGpuId>, comm: Option<(u64, u64)>, mode: DispatchMode, cmds: &mut Vec<Command>) {
        // Clear any `DrainingForGang` mark held by `spec.id` before placing it, even if it
        // dispatched on a different GPU subset (`P1-8`).
        self.release_drain_for(at, spec.id);
        let yielding_victim = match mode { DispatchMode::Borrowed { victim_job_id } => Some(victim_job_id), _ => None };
        let host_ram_credit_bytes = self.compute_dispatch_host_credit(&spec, &gang_gpus, yielding_victim);
        let slab_id = self.reserve_job_host_ram(&spec, gang_gpus.len());
        if comm.is_some() && gang_gpus.len() > 1 { self.touch_comm_used(&CommKey::new(gang_gpus.clone())); }
        self.next_attempt_id += 1;
        let (attempt_id, world_size) = (AttemptId(self.next_attempt_id), gang_gpus.len() as u32);
        if let Some(ref sid) = slab_id {
            for gpu in &gang_gpus { let cnt = self.gpu_attached_slabs.entry(gpu.clone()).or_default().entry(sid.clone()).or_insert(0); if *cnt == 0 { cmds.push(Command::AttachSharedSlab { gpu: gpu.clone(), worker_incarnation: self.gpus[gpu].incarnation, slab_id: sid.clone(), byte_len: spec.shared_slab_bytes }); } *cnt += 1; }
        }
        let rem = spec.estimated_one_gpu_ms.map(|m| (m as f64 * Scaling::for_interconnect(self.topology.to_interconnect_class()).at(world_size)).round() as u64);
        for (rank, gpu) in gang_gpus.iter().enumerate() {
            let r = self.gpus.get_mut(gpu).expect("valid gpu");
            match mode {
                DispatchMode::Exclusive => {
                    // Preserve quiescent `r.reclaimable` across standalone-LLM runs that do not
                    // emit a permanent-worker `ResidencyReport` on finish, while clearing
                    // `busy_report_received` so Tier-1 co-residency ignores stale quiescent
                    // reclaimability until a live mid-invoke report arrives (`cl-1443`).
                    r.busy_report_received = false;
                    (r.state, r.remaining_ms, r.last_step_ms) = (GpuState::Busy { job_id: spec.id, gang_gpus: gang_gpus.clone(), phase: StagePhase::Encode }, rem, None);
                }
                DispatchMode::Borrowed { victim_job_id } => r.state = GpuState::Suspended { victim_job_id, lending_gpu: gpu.clone(), borrower_job_id: Some(spec.id) },
                DispatchMode::Tier1Coresident => { self.coresident_by_gpu.insert(gpu.clone(), spec.id); }
            }
            cmds.push(Command::DispatchGangRank { job_id: spec.id, attempt_id, scope_id: spec.scope_id, gpu: gpu.clone(), worker_incarnation: r.incarnation, rank: rank as u32, world_size, gang_gpus: gang_gpus.clone(), comm_id: comm.map(|(c, _)| c), comm_generation: comm.map(|(_, g)| g), host_ram_credit_bytes, vram_budget_bytes: spec.per_rank_vram_bytes });
        }
        let (borrowed_from_victim, coresident_on) = match mode {
            DispatchMode::Exclusive => (None, None),
            DispatchMode::Borrowed { victim_job_id } => (Some(victim_job_id), None),
            DispatchMode::Tier1Coresident => (None, gang_gpus.first().cloned()),
        };
        let is_borrowing = borrowed_from_victim.is_some() || coresident_on.is_some();
        let standalone_on_gpu = (gang_gpus.len() == 1)
            .then(|| gang_gpus[0].clone())
            .filter(|g| {
                self.has_suspended_parent_on_gpu(g)
                    || is_borrowing
                    || spec.exclusive_standalone_path
            });
        let credit_ceiling = spec.effective_host_ram_credit_bytes();
        self.running.insert(spec.id, RunningJob {
            attempt_id, priority: spec.priority, gang_gpus, comm, per_rank_host_ram_bytes: spec.per_rank_host_ram_bytes, per_rank_host_ram_credit_bytes: credit_ceiling,
            slab_id, canceling: None, not_yieldable: None, borrowed_from_victim, coresident_on, resumed_awaiting_progress: false,
            model_key: spec.model_key, shared_llm_model: spec.shared_llm_model, caller_id: spec.caller_id, standalone_on_gpu,
            scope_id: spec.scope_id, allowed_widths: spec.allowed_widths, is_gang_capable: spec.is_gang_capable, explicit_width: spec.explicit_width,
            workload_tokens: spec.workload_tokens, cold_load_ms: spec.cold_load_ms, per_rank_vram_bytes: spec.per_rank_vram_bytes,
            shared_slab_bytes: spec.shared_slab_bytes, elastic_gang_capable: spec.elastic_gang_capable, total_steps: spec.total_steps,
            current_step: 0, est_attach_warm_ms: spec.est_attach_warm_ms, est_attach_cold_ms: spec.est_attach_cold_ms, last_reconfig_at: None, reconfig_count: 0,
        });
    }
    pub(super) fn pump_pending_comm_inits(&mut self, at: Tick, cmds: &mut Vec<Command>) {
        let mut idx = 0usize;
        while self.active_comm_init.is_none() {
            let Some(p) = self.pending_comm_inits.get(idx).cloned() else { break };
            let active_elastic = self.elastic_reconfigs.get(&p.job_id).is_some_and(|r| r.needs_comm_key(&p.key));
            if !(self.queued.contains_key(&p.job_id) || active_elastic) || !p.key.0.iter().all(|g| self.gpus.get(g).is_some_and(GpuRecord::is_live)) {
                self.pending_comm_inits.remove(idx);
                continue;
            }
            if p.key.0.iter().any(|g| self.aborting_init_gpus.contains_key(g)) {
                idx += 1;
                continue;
            }
            if let Some(&CommState::Ready { comm_id, comm_generation, .. }) = self.comms.get(&p.key) {
                self.pending_comm_inits.remove(idx);
                if let Some(e) = self.queued.remove(&p.job_id) { self.dispatch_job(at, e.spec, p.key.0, Some((comm_id, comm_generation)), cmds); }
                else if active_elastic { self.on_elastic_comm_ready(at, &p.key, comm_id, comm_generation, cmds); }
                continue;
            }
            if matches!(self.comms.get(&p.key), Some(CommState::Aborting { .. } | CommState::Minting { .. } | CommState::Initializing { .. })) {
                idx += 1;
                continue;
            }
            // Enforce per-GPU live communicator ceiling (`MAX_LIVE_COMMS_PER_GPU == 2`, `B3b`):
            // evict LRU unused `Ready` comms with acknowledgment before initializing a 3rd group.
            let mut blocked_by_slots = false;
            for g in &p.key.0 {
                if self.live_comms_on_gpu(g) < MAX_LIVE_COMMS_PER_GPU { continue; }
                blocked_by_slots = true;
                let already_aborting = self.comms.iter().any(|(k, st)| k.contains(g) && matches!(st, CommState::Aborting { .. }));
                if already_aborting { continue; }
                let victim = self.comms.iter().filter_map(|(k, st)| match *st {
                    CommState::Ready { comm_id, comm_generation, .. } if k.contains(g) && !self.comm_is_in_use(k, comm_id, comm_generation) => {
                        Some((self.comm_last_used.get(k).copied().unwrap_or(0), k.clone(), comm_id, comm_generation))
                    }
                    _ => None,
                }).min_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                if let Some((_, vk, vcid, vcgen)) = victim {
                    self.abort_comm_peers(&vk, vcid, vcgen, None, "evict_comm_slot_limit", cmds);
                }
            }
            if blocked_by_slots { idx += 1; continue; }
            self.pending_comm_inits.remove(idx);
            (self.next_comm_id, self.next_comm_generation) = (self.next_comm_id + 1, self.next_comm_generation + 1);
            let (comm_id, comm_generation, rank0) = (self.next_comm_id, self.next_comm_generation, p.key.rank0().expect("gang").clone());
            self.active_comm_init = Some(p.key.clone());
            let waiting_jobs = if self.queued.contains_key(&p.job_id) { vec![p.job_id] } else { Vec::new() };
            self.comms.insert(p.key.clone(), CommState::Minting { comm_id, comm_generation, waiting_jobs });
            cmds.push(Command::MintNcclUniqueId { gpu: rank0.clone(), worker_incarnation: self.gpus[&rank0].incarnation, comm_id, comm_generation, gang_gpus: p.key.0 });
            break;
        }
    }
    fn on_parent_gpu_released(&mut self, at: Tick, job_id: JobId, grant_token: String, cmds: &mut Vec<Command>) {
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
        if self.preemptions.contains_key(&job_id) || self.elastic_reconfigs.contains_key(&job_id) {
            cmds.push(Command::ParentGpuReleaseAck {
                job_id,
                ok: false,
                detail: "parent GPU is currently preempted or reconfiguring".into(),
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
        r.busy_report_received = false;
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
        cmds.push(Command::ParentGpuReleaseAck {
            job_id,
            ok: true,
            detail: String::new(),
        });
        self.pump_all(at, cmds);
    }

    fn on_parent_gpu_reacquire_requested(&mut self, at: Tick, job_id: JobId, grant_token: String, cmds: &mut Vec<Command>) {
        if let Some((_tok, reason)) = self.poisoned_parent_suspensions.remove(&job_id) {
            cmds.push(Command::ParentGpuReacquireFailed {
                job_id,
                grant_token,
                reason,
            });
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
            // Re-verify GPU is still Healthy in case an earlier parent in `ready` claimed the same GPU.
            let still_healthy = self
                .gpus
                .get(&sp.gpu)
                .is_some_and(|r| r.is_live() && r.incarnation == sp.worker_incarnation && matches!(r.state, GpuState::Healthy { .. }));
            if !still_healthy {
                continue;
            }
            let sp = self.parent_suspended.remove(&jid).expect("checked");
            if let Some(r) = self.gpus.get_mut(&sp.gpu) {
                r.busy_report_received = false;
                (r.state, r.remaining_ms, r.last_step_ms) = (
                    GpuState::Busy {
                        job_id: jid,
                        gang_gpus: vec![sp.gpu.clone()],
                        phase: sp.saved_phase,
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

    /// Admit a concurrent width-1 native LLM request onto a busy GPU already running the EXACT
    /// same LLM construction (`model_key`) on a permanent worker advertising `concurrent_llm`,
    /// sharing one `WorkerLlmHost` and one resident pinned weight set without double-counting weights.
    fn try_coreside_shared_llm(&mut self, at: Tick, spec: &JobSpec, cmds: &mut Vec<Command>) -> bool {
        if !spec.shared_llm_model || spec.model_key.is_empty() || !self.effective_widths(spec).contains(&1) {
            return false;
        }
        let Some(gpu) = self.ordered_gpus().into_iter().filter(|g| {
            let r = &self.gpus[g];
            r.is_live()
                && r.concurrent_llm
                && !self.coresident_by_gpu.contains_key(g)
                && !self.preemptions.values().any(|p| p.lending_gpu == *g)
                && matches!(
                    &r.state,
                    GpuState::Busy { job_id, gang_gpus, .. }
                        if gang_gpus.len() == 1
                            && self.running.get(job_id).is_some_and(|run| {
                                run.shared_llm_model
                                    && run.model_key == spec.model_key
                                    && run.canceling.is_none()
                            })
                )
        }).max_by_key(|g| {
            let r = &self.gpus[g];
            (spec.preferred_gpus.contains(g), r.ordinal)
        }) else {
            return false;
        };
        if let Some(e) = self.queued.remove(&spec.id) {
            self.record_commit_fairness(&e.spec);
            self.dispatch_job_with_mode(at, e.spec, vec![gpu], None, DispatchMode::Tier1Coresident, cmds);
            return true;
        }
        false
    }

    pub(super) fn pump(&mut self, at: Tick, cmds: &mut Vec<Command>) {
        loop {
            self.pump_parent_reacquires(cmds);
            let mut tried = BTreeSet::new();
            while let Some(job_id) = self.next_candidate(at, &tried) {
                let spec = self.queued[&job_id].spec.clone();
                let Some(gang) = self.choose_immediate_placement(&spec) else {
                    if let Some(reason) = self.child_blocked_by_parked_parent(&spec) {
                        self.abort_queued_job(at, job_id, &reason, cmds);
                        continue;
                    }
                    if self.try_coreside_shared_llm(at, &spec, cmds) { continue; }
                    if self.try_elastic_contract_for(at, &spec, cmds) { tried.insert(job_id); continue; }
                    if spec.priority.scheduling_class() == JobPriority::Interactive && self.effective_widths(&spec).contains(&1) {
                        if self.try_preempt_or_coreside(at, &spec, cmds) { continue; }
                    } else if self.gpus.values().any(|r| matches!(r.state, GpuState::Busy { .. })) {
                        if let Some(t) = self.find_drain_target(&spec) {
                            for (g, r) in &mut self.gpus {
                                if matches!(r.state, GpuState::DrainingForGang { target_job } if target_job == spec.id) && !t.contains(g) {
                                    r.state = GpuState::Healthy { idle_since: at };
                                }
                            }
                            for g in t { if let Some(r) = self.gpus.get_mut(&g).filter(|r| matches!(r.state, GpuState::Healthy { .. })) { r.state = GpuState::DrainingForGang { target_job: spec.id }; } }
                        }
                    }
                    tried.insert(job_id); continue;
                };
                self.record_commit_fairness(&spec);
                if gang.len() <= 1 { let e = self.queued.remove(&job_id).expect("queued"); self.dispatch_job(at, e.spec, gang, None, cmds); continue; }
                let key = CommKey::new(gang);
                if let Some(&CommState::Ready { comm_id, comm_generation, .. }) = self.comms.get(&key) { let e = self.queued.remove(&job_id).expect("queued"); self.dispatch_job(at, e.spec, key.0, Some((comm_id, comm_generation)), cmds); } else {
                    // Release any prior drain marks belonging to `job_id` on other GPUs before
                    // reserving `key.0` for communicator initialization (`P1-8`).
                    self.release_drain_for(at, job_id);
                    for g in &key.0 { if let Some(r) = self.gpus.get_mut(g) { r.state = GpuState::DrainingForGang { target_job: job_id }; } }
                    self.reserve_job_host_ram(&spec, key.len()); self.pending_comm_inits.push_back(PendingCommInit { key, job_id }); self.pump_pending_comm_inits(at, cmds);
                }
            }
            let broke_deadlock = self.break_parked_parent_deadlocks(at, cmds);
            let released_drains = self.release_stale_drains(at);
            if !broke_deadlock && !released_drains {
                self.try_elastic_expand(at, cmds);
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
    fn gpu(n: u32) -> PhysicalGpuId { PhysicalGpuId::new(format!("GPU-{n}")) }
    fn boot(n: u32, topology: PairwiseTopology, vram_gib: u64, host_gib: u64) -> Core {
        let mut c = Core::new();
        let gpus = (0..n).map(|i| GpuDeviceInfo { gpu: gpu(i), ordinal: i, total_vram_bytes: vram_gib * GIB }).collect();
        assert_eq!(c.apply(Tick(0), Event::BootTopology { gpus, topology, host_budget_limit_bytes: host_gib * GIB }).len(), n as usize);
        for i in 0..n { let _ = c.apply(Tick(1), Event::WorkerRegistered { gpu: gpu(i), worker_incarnation: 1, step_yield: true, nccl_version: 23203, can_serve_concurrent_borrower: false }); }
        c
    }
    fn job(id: u64, priority: JobPriority, model: &str, widths: Vec<u32>) -> JobSpec {
        JobSpec { id: JobId(id), priority, model_key: model.into(), allowed_widths: widths.clone(), is_gang_capable: widths.iter().any(|&w| w > 1), per_rank_vram_bytes: 8 * GIB, per_rank_host_ram_bytes: 2 * GIB, ..JobSpec::default() }
    }
    fn warm(c: &mut Core, n: u32, model: &str, free_gib: u64) {
        let _ = c.apply(Tick(2), Event::ResidencyReport { gpu: gpu(n), worker_incarnation: 1, residency: GpuResidency { gpu: gpu(n), local_ordinal: n, worker_incarnation: 1, nvml_free_bytes: free_gib * GIB, varena_reclaimable_bytes: 8 * GIB, resident_models: vec![ResidentModel { construction: model.into(), gpu: n, tier: ResidencyTier::Gpu, ..Default::default() }], ..Default::default() } });
    }
    fn dispatched(cmds: &[Command]) -> Vec<JobId> { cmds.iter().filter_map(|c| match c { Command::DispatchGangRank { job_id, rank: 0, .. } => Some(*job_id), _ => None }).collect() }
    fn finish_comm(c: &mut Core, t: u64, mint_cmds: &[Command]) -> (u64, u64, Vec<Command>) {
        let (cid, cgen, gpus) = match &mint_cmds[0] { Command::MintNcclUniqueId { comm_id, comm_generation, gang_gpus, .. } => (*comm_id, *comm_generation, gang_gpus.clone()), o => panic!("expected Mint, got {o:?}") };
        assert_eq!(c.apply(Tick(t), Event::NcclUniqueIdMinted { comm_id: cid, comm_generation: cgen, gang_gpus: gpus.clone(), unique_id_b64: "U".into(), worker_incarnation: 1 }).len(), gpus.len());
        (cid, cgen, gpus.iter().flat_map(|g| c.apply(Tick(t + 1), Event::NcclCommReady { comm_id: cid, comm_generation: cgen, gang_gpus: gpus.clone(), gpu: g.clone(), worker_incarnation: 1, comm_vram_bytes: 64 << 20 })).collect())
    }

    #[test]
    fn fairness_per_slot_interactive_cap_starvation_age_and_bounded_coalescing() {
        let mut c = boot(2, PairwiseTopology::NvSwitchFull, 48, 64); c.interactive_consecutive = 3;
        for i in 0..2 { let _ = c.apply(Tick(5), Event::GpuFault { gpu: gpu(i), reason: "hold".into() }); }
        for (t, id, p, m) in [(6, 100, JobPriority::Normal, "h3"), (7, 101, JobPriority::Interactive, "q"), (8, 102, JobPriority::Interactive, "q")] { let _ = c.apply(Tick(t), Event::SubmitJob(job(id, p, m, vec![1]))); }
        c.gpus.get_mut(&gpu(0)).unwrap().state = GpuState::Healthy { idle_since: Tick(9) };
        assert_eq!(dispatched(&c.apply(Tick(10), Event::GpuRecovered { gpu: gpu(1) })), vec![JobId(101), JobId(100)]);

        let mut bg = boot(1, PairwiseTopology::SingleGpu, 48, 64);
        for (t, id, p, m) in [(0, 1, JobPriority::Normal, "m"), (1, 2, JobPriority::Background, "bg"), (120_001, 3, JobPriority::Interactive, "q")] { let _ = bg.apply(Tick(t), Event::SubmitJob(job(id, p, m, vec![1]))); }
        assert_eq!(dispatched(&bg.apply(Tick(120_002), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() })), vec![JobId(2)]);

        let mut coal = boot(1, PairwiseTopology::SingleGpu, 48, 64); warm(&mut coal, 0, "A", 40);
        for (t, id, m) in [(10, 1, "A"), (11, 99, "B"), (12, 2, "A"), (13, 3, "A"), (14, 4, "A"), (15, 5, "A")] { let _ = coal.apply(Tick(t), Event::SubmitJob(job(id, JobPriority::Normal, m, vec![1]))); }
        let (mut order, mut prev) = (vec![JobId(1)], JobId(1));
        for s in 0..5 { prev = dispatched(&coal.apply(Tick(100 + s), Event::JobFinished { job_id: prev, ok: true, detail: String::new() }))[0]; order.push(prev); }
        assert_eq!(order, vec![JobId(1), JobId(2), JobId(3), JobId(4), JobId(99), JobId(5)]);

        let mut age = boot(1, PairwiseTopology::SingleGpu, 48, 64); warm(&mut age, 0, "A", 40);
        for (t, id, m) in [(10, 1, "A"), (11, 50, "B"), (12, 2, "A")] { let _ = age.apply(Tick(t), Event::SubmitJob(job(id, JobPriority::Normal, m, vec![1]))); }
        assert_eq!(dispatched(&age.apply(Tick(60_020), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() })), vec![JobId(50)]);
    }

    #[test]
    fn gang_placement_islands_arbitrary_subsets_and_pro80_four_gpu_expansion() {
        let mut isl = boot(4, PairwiseTopology::NvLinkIslands { islands: vec![vec![gpu(0), gpu(1)], vec![gpu(2), gpu(3)]] }, 80, 128);
        let _ = isl.apply(Tick(5), Event::SubmitJob(job(1, JobPriority::Normal, "te", vec![1])));
        assert!(isl.apply(Tick(6), Event::SubmitJob(job(2, JobPriority::Normal, "h3", vec![2]))).iter().any(|c| matches!(c, Command::MintNcclUniqueId { gang_gpus, .. } if *gang_gpus == vec![gpu(2), gpu(3)])));
        for topo in [PairwiseTopology::NvSwitchFull, PairwiseTopology::PcieOnly] {
            let mut c = boot(4, topo, 80, 128);
            for (id, g) in [(1, gpu(0)), (2, gpu(3))] { let mut j = job(id, JobPriority::Normal, "x", vec![1]); j.preferred_gpus = vec![g]; let _ = c.apply(Tick(5), Event::SubmitJob(j)); }
            assert!(c.apply(Tick(6), Event::SubmitJob(job(3, JobPriority::Normal, "h3", vec![2]))).iter().any(|c| matches!(c, Command::MintNcclUniqueId { gang_gpus, .. } if *gang_gpus == vec![gpu(1), gpu(2)])));
        }
        let mut p80 = boot(4, PairwiseTopology::NvSwitchFull, 80, 128);
        for (i, m) in [(0, "minimax-h3"), (1, "minimax-h3"), (2, "qwen4"), (3, "qwen4")] { warm(&mut p80, i, m, 60); }
        let mut h3 = job(7, JobPriority::Normal, "minimax-h3", vec![1, 2, 4]);
        (h3.estimated_one_gpu_ms, h3.workload_tokens, h3.cold_load_ms) = (Some(120_000), 60_000, 5_000);
        assert!(p80.apply(Tick(10), Event::SubmitJob(h3)).iter().any(|c| matches!(c, Command::MintNcclUniqueId { gang_gpus, .. } if *gang_gpus == vec![gpu(0), gpu(1), gpu(2), gpu(3)])));
    }

    #[test]
    fn safe_gang_drain_barrier_never_starves_on_impossible_width4() {
        let mut c = boot(4, PairwiseTopology::NvSwitchFull, 24, 32);
        let _ = c.apply(Tick(5), Event::GpuFault { gpu: gpu(3), reason: "xid".into() });
        for (t, id, w) in [(6, 1, 1), (7, 2, 4)] { let _ = c.apply(Tick(t), Event::SubmitJob(job(id, JobPriority::Normal, "m", vec![w]))); }
        assert!(!matches!(c.gpu_state(&gpu(1)), Some(GpuState::DrainingForGang { .. })));
        assert_eq!(dispatched(&c.apply(Tick(8), Event::SubmitJob(job(3, JobPriority::Background, "s", vec![1])))), vec![JobId(3)]);
        let mut c2 = boot(2, PairwiseTopology::NvSwitchFull, 80, 32);
        for (t, id, w) in [(5, 1, 1), (6, 2, 2)] { let _ = c2.apply(Tick(t), Event::SubmitJob(job(id, JobPriority::Normal, "m", vec![w]))); }
        assert_eq!(c2.gpu_state(&gpu(1)), Some(&GpuState::DrainingForGang { target_job: JobId(2) }));
        assert!(c2.apply(Tick(7), Event::SubmitJob(job(3, JobPriority::Normal, "w1", vec![1]))).is_empty());
        assert_eq!(dispatched(&c2.apply(Tick(8), Event::GpuFault { gpu: gpu(0), reason: "lost".into() })), vec![JobId(3)]);
    }

    #[test]
    fn lazy_comm_registry_caching_double_reserve_guard_and_init_failed_recovery() {
        for prio in [JobPriority::Child, JobPriority::Interactive, JobPriority::Normal, JobPriority::Background] {
            let mut g = boot(4, PairwiseTopology::NvSwitchFull, 80, 128);
            let mut j = job(1, prio, "h3", vec![2]); j.preferred_gpus = vec![gpu(0), gpu(1)];
            assert_eq!(g.apply(Tick(5), Event::SubmitJob(j)).len(), 1); warm(&mut g, 2, "q", 60);
            assert_eq!((g.gpu_state(&gpu(2)), g.gpu_state(&gpu(3))), (Some(&GpuState::Healthy { idle_since: Tick(1) }), Some(&GpuState::Healthy { idle_since: Tick(1) })));
        }
        let mut c = boot(4, PairwiseTopology::NvSwitchFull, 80, 128);
        let mut g1 = job(1, JobPriority::Normal, "h3", vec![2]); g1.preferred_gpus = vec![gpu(1), gpu(2)];
        let c1 = c.apply(Tick(10), Event::SubmitJob(g1.clone()));
        assert!(matches!(&c1[0], Command::MintNcclUniqueId { gpu: g, gang_gpus, .. } if *g == gpu(1) && *gang_gpus == vec![gpu(1), gpu(2)]));
        let (cid, cgen, dr) = finish_comm(&mut c, 11, &c1);
        let match_dispatch = |cmds: &[Command], id| cmds.iter().filter(|x| matches!(x, Command::DispatchGangRank { job_id, comm_id: Some(a), comm_generation: Some(b), .. } if *job_id == JobId(id) && (*a, *b) == (cid, cgen))).count();
        assert_eq!(match_dispatch(&dr, 1), 2);
        let _ = c.apply(Tick(14), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() });
        let mut g1b = g1; g1b.id = JobId(2);
        let reuse = c.apply(Tick(15), Event::SubmitJob(g1b));
        assert!(!reuse.iter().any(|x| matches!(x, Command::MintNcclUniqueId { .. } | Command::InitNcclComm { .. })) && match_dispatch(&reuse, 2) == 2);
        let _ = c.apply(Tick(16), Event::JobFinished { job_id: JobId(2), ok: true, detail: String::new() });

        let (mut ga, mut gb) = (job(20, JobPriority::Child, "h3", vec![2]), job(21, JobPriority::Normal, "h3", vec![2]));
        (ga.preferred_gpus, gb.preferred_gpus) = (vec![gpu(0), gpu(1)], vec![gpu(2), gpu(3)]);
        let ca = c.apply(Tick(20), Event::SubmitJob(ga));
        let (cid_a, cgen_a) = match &ca[0] { Command::MintNcclUniqueId { comm_id, comm_generation, .. } => (*comm_id, *comm_generation), _ => panic!() };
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
            let mut j = job(id, JobPriority::Normal, "h3", vec![2]); j.preferred_gpus = gp;
            let cm = c.apply(Tick(10 + id), Event::SubmitJob(j)); let _ = finish_comm(&mut c, 20 + id * 2, &cm);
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
        let c1 = c.apply(Tick(10), Event::SubmitJob(g4)); assert_eq!(c.reserved_host_ram_bytes(), 24 * GIB);
        let (_, _, disp) = finish_comm(&mut c, 11, &c1);
        assert_eq!(disp.iter().filter(|x| matches!(x, Command::AttachSharedSlab { slab_id, .. } if slab_id == "slab-h3")).count(), 4);
        let (mut j3, mut j4) = (job(3, JobPriority::Normal, "good", vec![1]), job(4, JobPriority::Normal, "good", vec![1]));
        (j3.shared_slab_key, j3.shared_slab_bytes, j4.shared_slab_key, j4.shared_slab_bytes) = (Some("slab-qwen".into()), 20 * GIB, Some("slab-qwen".into()), 20 * GIB);
        for (t, j) in [(13, job(2, JobPriority::Normal, "bad", vec![1])), (14, j3), (14, j4)] { let _ = c.apply(Tick(t), Event::SubmitJob(j)); }
        assert_eq!(c.apply(Tick(15), Event::PlanFailed { job_id: JobId(2), reason: "bad".into() }), vec![Command::FailJob { job_id: JobId(2), reason: "bad".into() }]);
        let fin = c.apply(Tick(20), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() });
        assert_eq!(fin.iter().filter(|x| matches!(x, Command::DetachSharedSlab { slab_id, .. } if slab_id == "slab-h3")).count(), 4);
        // Both j3 and j4 share "slab-qwen" (20 GiB charged ONCE + 2*2 GiB per-rank = 24 GiB <= 32 GiB)!
        assert_eq!((dispatched(&fin), c.reserved_host_ram_bytes()), (vec![JobId(3), JobId(4)], 24 * GIB));
        let _ = c.apply(Tick(21), Event::JobProgress { job_id: JobId(3), gpu: gpu(0), phase: StagePhase::Denoise, step_ms: Some(900), remaining_ms: Some(9000) });
        assert_eq!(c.gpu_status_overlays()[&gpu(0)].tier2_yield_eta_ms, Some(900));
        let _ = c.apply(Tick(22), Event::JobProgress { job_id: JobId(3), gpu: gpu(0), phase: StagePhase::PeakDecode, step_ms: None, remaining_ms: Some(1000) });
        assert_eq!(c.gpu_status_overlays()[&gpu(0)].tier2_yield_eta_ms, None);
        for id in [3, 4] { let _ = c.apply(Tick(30 + id), Event::JobFinished { job_id: JobId(id), ok: true, detail: String::new() }); }
        assert_eq!((c.queued_len(), c.running_len(), c.reserved_host_ram_bytes()), (0, 0, 0));

        let trace = vec![
            (Tick(0), Event::BootTopology { gpus: vec![GpuDeviceInfo { gpu: gpu(0), ordinal: 0, total_vram_bytes: 80 * GIB }], topology: PairwiseTopology::SingleGpu, host_budget_limit_bytes: 64 * GIB }),
            (Tick(1), Event::WorkerRegistered { gpu: gpu(0), worker_incarnation: 1, step_yield: true, nccl_version: 23203, can_serve_concurrent_borrower: false }),
            (Tick(2), Event::SubmitJob(job(1, JobPriority::Normal, "m", vec![1]))),
            (Tick(3), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() }),
        ];
        let run = || { let mut x = Core::new(); (trace.iter().cloned().flat_map(|(t, e)| x.apply(t, e)).collect::<Vec<_>>(), x.state_hash()) };
        assert_eq!(run(), run());
    }

    #[test]
    fn b3_nccl_invalidation_forces_new_generation_and_two_comm_limit_evicts_lru_with_ack() {
        let mut c = boot(4, PairwiseTopology::NvSwitchFull, 80, 128);
        let mut g01 = job(1, JobPriority::Normal, "h3", vec![2]); g01.preferred_gpus = vec![gpu(0), gpu(1)];
        let m1 = c.apply(Tick(10), Event::SubmitJob(g01.clone()));
        let (cid1, gen1, _) = finish_comm(&mut c, 11, &m1);
        let _ = c.apply(Tick(15), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() });

        // Rank-1 PrepareRequest refusal -> NcclCommInvalidated aborts BOTH ranks (including refuser!).
        let inv = c.apply(Tick(20), Event::NcclCommInvalidated { comm_id: cid1, comm_generation: gen1, gang_gpus: vec![gpu(0), gpu(1)], reason: "rank1_prepare_refused".into() });
        assert_eq!(inv.iter().filter(|x| matches!(x, Command::AbortNcclComm { comm_id, comm_generation, .. } if (*comm_id, *comm_generation) == (cid1, gen1))).count(), 2);
        // Retry submitted while Aborting waits until BOTH ranks ack NcclCommAborted, then mints gen > gen1.
        let mut retry = g01; retry.id = JobId(2);
        assert!(c.apply(Tick(21), Event::SubmitJob(retry)).is_empty());
        assert!(c.apply(Tick(22), Event::NcclCommAborted { comm_id: cid1, comm_generation: gen1, gang_gpus: vec![gpu(0), gpu(1)], gpu: gpu(0), worker_incarnation: 1 }).is_empty());
        let remint = c.apply(Tick(23), Event::NcclCommAborted { comm_id: cid1, comm_generation: gen1, gang_gpus: vec![gpu(0), gpu(1)], gpu: gpu(1), worker_incarnation: 1 });
        let (cid2, gen2, _) = finish_comm(&mut c, 24, &remint);
        assert!(gen2 > gen1 && cid2 > cid1);
        let _ = c.apply(Tick(26), Event::JobFinished { job_id: JobId(2), ok: true, detail: String::new() });

        // 2-communicator limit per GPU: warm [0, 2], then request 3rd overlapping group [0, 3] on GPU-0.
        let mut g02 = job(3, JobPriority::Normal, "h3", vec![2]); g02.preferred_gpus = vec![gpu(0), gpu(2)];
        let m2 = c.apply(Tick(30), Event::SubmitJob(g02));
        let (cid3, gen3, _) = finish_comm(&mut c, 31, &m2);
        let _ = c.apply(Tick(35), Event::JobFinished { job_id: JobId(3), ok: true, detail: String::new() });

        let mut g03 = job(4, JobPriority::Normal, "h3", vec![2]); g03.preferred_gpus = vec![gpu(0), gpu(3)];
        let evict = c.apply(Tick(40), Event::SubmitJob(g03));
        // Must evict LRU [0, 1] with ack BEFORE minting [0, 3]!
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
        // B4a: forced width 2 with 1,024 tokens (< 10,000 floor) drains cleanly and dispatches once GPU-0 frees.
        let mut c = boot(2, PairwiseTopology::NvSwitchFull, 80, 128);
        let _ = c.apply(Tick(10), Event::SubmitJob(job(1, JobPriority::Normal, "m", vec![1])));
        let mut forced = job(2, JobPriority::Normal, "h3", vec![2]);
        (forced.workload_tokens, forced.explicit_width) = (1_024, true);
        let _ = c.apply(Tick(11), Event::SubmitJob(forced));
        assert_eq!(c.gpu_state(&gpu(1)), Some(&GpuState::DrainingForGang { target_job: JobId(2) }));
        let fin = c.apply(Tick(12), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() });
        assert!(fin.iter().any(|x| matches!(x, Command::MintNcclUniqueId { gang_gpus, .. } if *gang_gpus == vec![gpu(0), gpu(1)])));

        // Automatic [1, 2] with 1,024 tokens preserves efficiency heuristic: dispatches width 1, never drains!
        let mut c2 = boot(2, PairwiseTopology::NvSwitchFull, 80, 128);
        let _ = c2.apply(Tick(10), Event::SubmitJob(job(1, JobPriority::Normal, "m", vec![1])));
        let mut auto_j = job(2, JobPriority::Normal, "h3", vec![1, 2]);
        auto_j.workload_tokens = 1_024;
        let auto_disp = c2.apply(Tick(11), Event::SubmitJob(auto_j));
        assert_eq!(dispatched(&auto_disp), vec![JobId(2)]);
        assert!(!matches!(c2.gpu_state(&gpu(1)), Some(GpuState::DrainingForGang { .. })));

        // B4b: zero free + zero reclaimable + 8 GiB host use followed by WarmModelsUpdated cannot manufacture capacity!
        let mut t = boot(1, PairwiseTopology::SingleGpu, 80, 64);
        assert!(!t.gpu_status_overlays()[&gpu(0)].telemetry_reported);
        let _ = t.apply(Tick(10), Event::SubmitJob(job(1, JobPriority::Normal, "h3", vec![1])));
        let _ = t.apply(Tick(11), Event::ResidencyReport { gpu: gpu(0), worker_incarnation: 1, residency: GpuResidency { gpu: gpu(0), local_ordinal: 0, worker_incarnation: 1, nvml_free_bytes: 0, varena_reclaimable_bytes: 0, host_ram_used_bytes: 8 * GIB, ..Default::default() } });
        let _ = t.apply(Tick(12), Event::WarmModelsUpdated { gpu: gpu(0), worker_incarnation: 1, warm_models: vec!["qwen4".into()] });
        let ov = &t.gpu_status_overlays()[&gpu(0)];
        assert_eq!((ov.telemetry_reported, ov.nvml_free_bytes, ov.varena_reclaimable_bytes, ov.host_ram_used_bytes, ov.tier1_capable, ov.warm_models.as_slice()), (true, 0, 0, 8 * GIB, false, &["qwen4".to_owned()][..]));
        let mut co = job(2, JobPriority::Interactive, "qwen4", vec![1]);
        (co.independent_borrower_path, co.per_rank_vram_bytes) = (true, 0);
        // Zero free VRAM -> Tier 1 co-residency MUST NOT admit!
        assert!(!t.apply(Tick(13), Event::SubmitJob(co)).iter().any(|x| matches!(x, Command::DispatchGangRank { job_id: JobId(2), .. })));
    }

    #[test]
    fn cr445_review_driver_refresh_is_not_worker_residency() {
        let mut core = boot(1, PairwiseTopology::SingleGpu, 16, 64);
        core.apply(Tick(10), Event::NvmlFreeUpdated {
            gpu: gpu(0), worker_incarnation: 1, nvml_free_bytes: Some(12 * GIB), clear_reclaimable: true,
        });
        let status = &core.gpu_status_overlays()[&gpu(0)];
        assert!(status.telemetry_reported);
        assert!(!status.worker_reported);
        core.apply(Tick(11), Event::ResidencyReport {
            gpu: gpu(0), worker_incarnation: 1, residency: GpuResidency::default(),
        });
        assert!(core.gpu_status_overlays()[&gpu(0)].worker_reported);
        core.apply(Tick(12), Event::WorkerExited {
            gpu: gpu(0), worker_incarnation: 1, reason: "test".into(),
        });
        assert!(!core.gpu_status_overlays()[&gpu(0)].worker_reported);
    }

    #[test]
    fn p1_8_draining_for_gang_clears_immediately_when_gang_places_on_other_island() {
        let islands = PairwiseTopology::NvLinkIslands { islands: vec![vec![gpu(0), gpu(1)], vec![gpu(2), gpu(3)]] };

        // Case 1: cold comm mint on [2, 3] clears GPU-1's drain mark IMMEDIATELY (before comm ready!).
        let mut c = boot(4, islands.clone(), 80, 128);
        let mut j0 = job(1, JobPriority::Normal, "m", vec![1]); j0.preferred_gpus = vec![gpu(0)];
        let mut j2 = job(2, JobPriority::Normal, "m", vec![1]); j2.preferred_gpus = vec![gpu(2)];
        assert_eq!(dispatched(&c.apply(Tick(5), Event::SubmitJob(j0))), vec![JobId(1)]);
        assert_eq!(dispatched(&c.apply(Tick(6), Event::SubmitJob(j2))), vec![JobId(2)]);
        // Width-2 gang J cannot place yet -> drains GPU-1 on island [0, 1].
        assert!(c.apply(Tick(7), Event::SubmitJob(job(3, JobPriority::Normal, "h3", vec![2]))).is_empty());
        assert_eq!(c.gpu_state(&gpu(1)), Some(&GpuState::DrainingForGang { target_job: JobId(3) }));
        // GPU-2 frees first -> J takes island [2, 3]; GPU-1 MUST immediately return to Healthy!
        let fin = c.apply(Tick(10), Event::JobFinished { job_id: JobId(2), ok: true, detail: String::new() });
        assert!(fin.iter().any(|x| matches!(x, Command::MintNcclUniqueId { gang_gpus, .. } if *gang_gpus == vec![gpu(2), gpu(3)])));
        assert_eq!(c.gpu_state(&gpu(1)), Some(&GpuState::Healthy { idle_since: Tick(10) }));
        // A new width-1 job MUST immediately dispatch onto GPU-1 without waiting for J or GPU-0!
        let d4 = c.apply(Tick(11), Event::SubmitJob(job(4, JobPriority::Normal, "q", vec![1])));
        assert!(d4.iter().any(|x| matches!(x, Command::DispatchGangRank { job_id: JobId(4), gpu: g, .. } if *g == gpu(1))));
        let mint_cmd: Vec<Command> = fin.into_iter().filter(|x| matches!(x, Command::MintNcclUniqueId { .. })).collect();
        let _ = finish_comm(&mut c, 12, &mint_cmd);
        assert!(matches!(c.gpu_state(&gpu(2)), Some(GpuState::Busy { job_id: JobId(3), .. })));
        assert!(matches!(c.gpu_state(&gpu(3)), Some(GpuState::Busy { job_id: JobId(3), .. })));

        // Case 2: pre-warmed `Ready` comms on both islands (`[0, 1]` wins drain tiebreak -> drains GPU-1),
        // then GPU-2 frees first -> direct dispatch on `[2, 3]` ALSO clears GPU-1 immediately!
        let mut c2 = boot(4, islands, 80, 128);
        for (id, pair) in [(9, vec![gpu(0), gpu(1)]), (10, vec![gpu(2), gpu(3)])] {
            let mut warm_g = job(id, JobPriority::Normal, "h3", vec![2]); warm_g.preferred_gpus = pair;
            let m = c2.apply(Tick(2), Event::SubmitJob(warm_g));
            let _ = finish_comm(&mut c2, 3, &m);
            let _ = c2.apply(Tick(4), Event::JobFinished { job_id: JobId(id), ok: true, detail: String::new() });
        }
        let mut a = job(11, JobPriority::Normal, "m", vec![1]); a.preferred_gpus = vec![gpu(0)];
        let mut b = job(12, JobPriority::Normal, "m", vec![1]); b.preferred_gpus = vec![gpu(2)];
        let _ = c2.apply(Tick(5), Event::SubmitJob(a));
        let _ = c2.apply(Tick(6), Event::SubmitJob(b));
        assert!(c2.apply(Tick(7), Event::SubmitJob(job(13, JobPriority::Normal, "h3", vec![2]))).is_empty());
        assert_eq!(c2.gpu_state(&gpu(1)), Some(&GpuState::DrainingForGang { target_job: JobId(13) }));
        let fin2 = c2.apply(Tick(10), Event::JobFinished { job_id: JobId(12), ok: true, detail: String::new() });
        assert!(fin2.iter().any(|x| matches!(x, Command::DispatchGangRank { job_id: JobId(13), gpu: g, .. } if *g == gpu(2))));
        assert!(fin2.iter().any(|x| matches!(x, Command::DispatchGangRank { job_id: JobId(13), gpu: g, .. } if *g == gpu(3))));
        assert_eq!(c2.gpu_state(&gpu(1)), Some(&GpuState::Healthy { idle_since: Tick(10) }));
        let d14 = c2.apply(Tick(11), Event::SubmitJob(job(14, JobPriority::Normal, "q", vec![1])));
        assert!(d14.iter().any(|x| matches!(x, Command::DispatchGangRank { job_id: JobId(14), gpu: g, .. } if *g == gpu(1))));
    }

    #[test]
    fn p1_7_worker_registered_does_not_silently_clear_hardware_gpu_fault() {
        // Case 1: GpuFault before initial WorkerRegistered stays Out until explicit GpuRecovered.
        let mut c = Core::new();
        let _ = c.apply(Tick(0), Event::BootTopology {
            gpus: vec![GpuDeviceInfo { gpu: gpu(0), ordinal: 0, total_vram_bytes: 48 * GIB }],
            topology: PairwiseTopology::SingleGpu,
            host_budget_limit_bytes: 64 * GIB,
        });
        let _ = c.apply(Tick(1), Event::GpuFault { gpu: gpu(0), reason: "nvml_xid_79".into() });
        let reg = c.apply(Tick(2), Event::WorkerRegistered { gpu: gpu(0), worker_incarnation: 1, step_yield: true, nccl_version: 23203, can_serve_concurrent_borrower: false });
        assert!(reg.is_empty());
        assert!(matches!(c.gpu_state(&gpu(0)), Some(GpuState::Out { reason }) if reason == "nvml_xid_79"));
        assert!(c.apply(Tick(3), Event::SubmitJob(job(1, JobPriority::Normal, "m", vec![1]))).is_empty());
        let rec = c.apply(Tick(4), Event::GpuRecovered { gpu: gpu(0) });
        assert_eq!(dispatched(&rec), vec![JobId(1)]);

        // Case 2: GpuFault after registration is NOT cleared by a later WorkerRegistered, only GpuRecovered.
        let _ = c.apply(Tick(5), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() });
        let _ = c.apply(Tick(6), Event::GpuFault { gpu: gpu(0), reason: "nvml_ecc_uncorrectable".into() });
        let _ = c.apply(Tick(7), Event::WorkerRegistered { gpu: gpu(0), worker_incarnation: 2, step_yield: true, nccl_version: 23203, can_serve_concurrent_borrower: false });
        assert!(matches!(c.gpu_state(&gpu(0)), Some(GpuState::Out { reason }) if reason == "nvml_ecc_uncorrectable"));
        let _ = c.apply(Tick(8), Event::GpuRecovered { gpu: gpu(0) });
        assert_eq!(c.gpu_state(&gpu(0)), Some(&GpuState::Healthy { idle_since: Tick(8) }));

        // Case 3: Transient WorkerExited (not a hardware GpuFault) DOES recover on respawn WorkerRegistered.
        let exit_cmds = c.apply(Tick(9), Event::WorkerExited { gpu: gpu(0), worker_incarnation: 2, reason: "worker_crash".into() });
        assert!(exit_cmds.iter().any(|x| matches!(x, Command::SpawnWorker { gpu: g, next_incarnation: 3 } if *g == gpu(0))));
        let _ = c.apply(Tick(10), Event::WorkerRegistered { gpu: gpu(0), worker_incarnation: 3, step_yield: true, nccl_version: 23203, can_serve_concurrent_borrower: false });
        assert_eq!(c.gpu_state(&gpu(0)), Some(&GpuState::Healthy { idle_since: Tick(10) }));
    }

    #[test]
    fn llm_idle_gpu_host_cache_dispatches_immediately_and_oversized_host_ram_fails_upfront() {
        const MIB: u64 = 1 << 20;

        // 1. nagyunn repro: 1x 32 GiB RTX 5090 + 22 GiB host budget (~29.3 GiB cgroup RAM * 75%).
        //    Even when idle GPU-0 reports 16 GiB warm host weight cache, Qwen4 35B-A3B (~6.4 GiB
        //    spillover + overhead) dispatches immediately without deadlocking in queue!
        let mut nagyunn = boot(1, PairwiseTopology::SingleGpu, 32, 22);
        let _ = nagyunn.apply(Tick(2), Event::ResidencyReport {
            gpu: gpu(0),
            worker_incarnation: 1,
            residency: GpuResidency {
                gpu: gpu(0),
                local_ordinal: 0,
                worker_incarnation: 1,
                nvml_free_bytes: 28 * GIB,
                varena_reclaimable_bytes: 4 * GIB,
                host_ram_used_bytes: 16 * GIB,
                ..Default::default()
            },
        });
        let mut qwen4 = job(10, JobPriority::Interactive, "qwen4-35b-a3b", vec![1]);
        qwen4.independent_borrower_path = true;
        qwen4.per_rank_vram_bytes = 24 * GIB;
        qwen4.per_rank_host_ram_bytes = 6 * GIB + 410 * MIB;
        let d_qwen = nagyunn.apply(Tick(3), Event::SubmitJob(qwen4));
        assert_eq!(dispatched(&d_qwen), vec![JobId(10)]);
        assert_eq!(nagyunn.queued_len(), 0);

        // 2. PRO-46 repro: 6 GiB GPU cap + 32 GiB container (24 GiB host budget). 32B Q8
        //    requiring 37.5 GiB host RAM fails upfront via Command::FailJob (zero queue deadlock!).
        let mut pro46 = boot(1, PairwiseTopology::SingleGpu, 6, 24);
        let mut q8_32b = job(20, JobPriority::Interactive, "qwen-32b-q8", vec![1]);
        q8_32b.independent_borrower_path = true;
        q8_32b.per_rank_vram_bytes = 4 * GIB;
        q8_32b.per_rank_host_ram_bytes = 37 * GIB + 512 * MIB;
        let fail_cmds = pro46.apply(Tick(4), Event::SubmitJob(q8_32b));
        assert!(fail_cmds.iter().any(|x| matches!(
            x,
            Command::FailJob { job_id: JobId(20), reason }
                if reason.contains("insufficient host RAM")
                    && reason.contains("38400 MiB")
                    && reason.contains("24576 MiB")
        )));
        assert_eq!((pro46.queued_len(), pro46.running_len()), (0, 0));

        // 3. Busy GPU host_used is NEVER ignored: 2-GPU node (22 GiB host budget) where GPU-1 is
        //    actively running with 16 GiB live host_used and GPU-0 is idle with 12 GiB warm cache.
        //    Incoming 7 GiB LLM must wait while busy GPU-1 holds 16 GiB (16 + 7 > 22) and
        //    dispatch onto idle GPU-0 as soon as GPU-1's live host_used drops to 2 GiB!
        let mut dual = boot(2, PairwiseTopology::PcieOnly, 32, 22);
        let mut bg = job(30, JobPriority::Normal, "flux2", vec![1]);
        bg.preferred_gpus = vec![gpu(1)];
        assert_eq!(dispatched(&dual.apply(Tick(5), Event::SubmitJob(bg))), vec![JobId(30)]);
        let _ = dual.apply(Tick(6), Event::ResidencyReport {
            gpu: gpu(1),
            worker_incarnation: 1,
            residency: GpuResidency { gpu: gpu(1), local_ordinal: 1, worker_incarnation: 1, nvml_free_bytes: 16 * GIB, host_ram_used_bytes: 16 * GIB, ..Default::default() },
        });
        let _ = dual.apply(Tick(7), Event::ResidencyReport {
            gpu: gpu(0),
            worker_incarnation: 1,
            residency: GpuResidency { gpu: gpu(0), local_ordinal: 0, worker_incarnation: 1, nvml_free_bytes: 28 * GIB, host_ram_used_bytes: 12 * GIB, ..Default::default() },
        });
        let mut llm7 = job(31, JobPriority::Normal, "qwen4", vec![1]);
        llm7.independent_borrower_path = true;
        llm7.per_rank_host_ram_bytes = 7 * GIB;
        assert!(dual.apply(Tick(8), Event::SubmitJob(llm7)).is_empty());
        assert_eq!(dual.queued_len(), 1);
        let drop_cmds = dual.apply(Tick(9), Event::ResidencyReport {
            gpu: gpu(1),
            worker_incarnation: 1,
            residency: GpuResidency { gpu: gpu(1), local_ordinal: 1, worker_incarnation: 1, nvml_free_bytes: 28 * GIB, host_ram_used_bytes: 2 * GIB, ..Default::default() },
        });
        assert_eq!(dispatched(&drop_cmds), vec![JobId(31)]);
        assert_eq!(dual.queued_len(), 0);
    }

    #[test]
    fn cr422_aborting_init_peer_blocks_placement_and_overlapping_comm_mint() {
        // 1. 1-GPU job does not land on aborting-init GPU-1 until GPU-1 respawns at incarnation 2.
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
        let reg1 = c.apply(Tick(15), Event::WorkerRegistered { gpu: gpu(1), worker_incarnation: 2, step_yield: true, nccl_version: 23203, can_serve_concurrent_borrower: false });
        assert!(reg1.iter().any(|x| matches!(x, Command::DispatchGangRank { job_id: JobId(2), gpu: g, worker_incarnation: 2, .. } if *g == gpu(1))));

        // 2. Overlapping Gang B [GPU1, GPU2] queued behind Initializing Gang A [GPU0, GPU1] MUST NOT
        //    receive MintNcclUniqueId on dying GPU1 (inc 1) while GPU1 is in aborting_init_gpus!
        let mut c3 = boot(3, PairwiseTopology::NvSwitchFull, 24, 96);
        let (mut ga, mut gb) = (job(10, JobPriority::Normal, "h3", vec![2]), job(11, JobPriority::Normal, "h3", vec![2]));
        (ga.preferred_gpus, gb.preferred_gpus) = (vec![gpu(0), gpu(1)], vec![gpu(1), gpu(2)]);
        let ma = c3.apply(Tick(10), Event::SubmitJob(ga));
        let (cid_a, cgen_a) = match &ma[0] { Command::MintNcclUniqueId { comm_id, comm_generation, .. } => (*comm_id, *comm_generation), o => panic!("{o:?}") };
        let _ = c3.apply(Tick(11), Event::NcclUniqueIdMinted { comm_id: cid_a, comm_generation: cgen_a, gang_gpus: vec![gpu(0), gpu(1)], unique_id_b64: "U".into(), worker_incarnation: 1 });
        assert!(c3.apply(Tick(12), Event::SubmitJob(gb)).is_empty());
        // Also seed PendingCommInit directly to exercise pump_pending_comm_inits deferral on overlapping GPU1!
        let ex_a0 = c3.apply(Tick(13), Event::WorkerExited { gpu: gpu(0), worker_incarnation: 1, reason: "cuda error".into() });
        assert!(ex_a0.iter().any(|x| matches!(x, Command::AbortNcclComm { gpu: g, comm_id, .. } if *g == gpu(1) && *comm_id == cid_a)));
        assert!(!ex_a0.iter().any(|x| matches!(x, Command::MintNcclUniqueId { .. })), "Gang B must not mint on dying GPU1: {ex_a0:?}");
        c3.pending_comm_inits.push_back(PendingCommInit { key: CommKey::new(vec![gpu(1), gpu(2)]), job_id: JobId(11) });
        let mut deferred = Vec::new();
        c3.pump_pending_comm_inits(Tick(14), &mut deferred);
        assert!(deferred.is_empty(), "pump_pending_comm_inits must defer overlapping aborting_init_gpus: {deferred:?}");
        c3.pending_comm_inits.clear();
        let _ = c3.apply(Tick(15), Event::WorkerExited { gpu: gpu(1), worker_incarnation: 1, reason: "wedged in init".into() });
        let reg_b1 = c3.apply(Tick(16), Event::WorkerRegistered { gpu: gpu(1), worker_incarnation: 2, step_yield: true, nccl_version: 23203, can_serve_concurrent_borrower: false });
        assert!(reg_b1.iter().any(|x| matches!(x, Command::MintNcclUniqueId { gpu: g, worker_incarnation: 2, gang_gpus, .. } if *g == gpu(1) && *gang_gpus == vec![gpu(1), gpu(2)])));
    }

    #[test]
    fn exclusive_dispatch_ignores_stale_quiescent_reclaimable_for_tier1_without_deadlocking_next_llm() {
        // (a) On an 80 GiB GPU, prior quiescent report has 12 GiB free + 16 GiB idle TE/pinned
        //     reclaimable (sum 28 GiB >= 24 GiB). While Job 1 is actively `Busy` without a live
        //     mid-invoke report, Tier-1 co-residency MUST ignore stale quiescent `reclaimable`.
        let mut c = boot(1, PairwiseTopology::SingleGpu, 80, 128);
        let _ = c.apply(Tick(5), Event::ResidencyReport {
            gpu: gpu(0),
            worker_incarnation: 1,
            residency: GpuResidency {
                gpu: gpu(0),
                local_ordinal: 0,
                worker_incarnation: 1,
                nvml_free_bytes: 12 * GIB,
                varena_reclaimable_bytes: 16 * GIB,
                ..Default::default()
            },
        });
        let disp = c.apply(Tick(10), Event::SubmitJob(job(1, JobPriority::Normal, "ltx", vec![1])));
        assert_eq!(dispatched(&disp), vec![JobId(1)]);
        assert!(!c.gpu_status_overlays()[&gpu(0)].tier1_capable, "stale quiescent reclaimable must not enable Tier-1 co-residency");
        let mut intr = job(2, JobPriority::Interactive, "qwen4", vec![1]);
        intr.independent_borrower_path = true;
        intr.per_rank_vram_bytes = 18 * GIB;
        intr.concurrent_vram_bytes = 18 * GIB;
        assert!(c.apply(Tick(11), Event::SubmitJob(intr)).is_empty(), "interactive job must not Tier-1 co-reside on stale quiescent reclaimable");

        // (b) On a 32 GiB GPU (`UI-4` `ltx-2.5 -> qwen4/ask #1 -> qwen4/ask #2`), `qwen4/ask #1`
        //     (22 GiB standalone LLM, no post-finish permanent ResidencyReport) finishes cleanly
        //     and `qwen4/ask #2` (22 GiB) MUST dispatch immediately without deadlocking.
        let mut s = boot(1, PairwiseTopology::SingleGpu, 32, 128);
        let _ = s.apply(Tick(5), Event::ResidencyReport {
            gpu: gpu(0),
            worker_incarnation: 1,
            residency: GpuResidency {
                gpu: gpu(0),
                local_ordinal: 0,
                worker_incarnation: 1,
                nvml_free_bytes: 15 * GIB,
                varena_reclaimable_bytes: 16 * GIB,
                ..Default::default()
            },
        });
        let mut ask1 = job(10, JobPriority::Interactive, "qwen4", vec![1]);
        ask1.per_rank_vram_bytes = 22 * GIB;
        assert_eq!(dispatched(&s.apply(Tick(10), Event::SubmitJob(ask1))), vec![JobId(10)]);
        let _ = s.apply(Tick(20), Event::JobFinished { job_id: JobId(10), ok: true, detail: String::new() });
        let mut ask2 = job(11, JobPriority::Interactive, "qwen4", vec![1]);
        ask2.per_rank_vram_bytes = 22 * GIB;
        assert_eq!(
            dispatched(&s.apply(Tick(21), Event::SubmitJob(ask2))),
            vec![JobId(11)],
            "2nd 22 GiB standalone LLM turn must dispatch immediately after 1st finishes without a permanent ResidencyReport"
        );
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
                resident_models: warm.into_iter().map(|m| ResidentModel {
                    construction: m.into(),
                    gpu: n,
                    tier: ResidencyTier::Gpu,
                    ..Default::default()
                }).collect(),
                ..Default::default()
            },
        };

        // 1. 2x 12 GiB GPUs: GPU 0 holds flux3-klein LiveExecBackend (1.7 GiB free + 10.03 GiB
        //    quiescent reclaimable VMM). Run #2 (same model, 10.5 GiB) must reuse warm GPU 0
        //    instead of spilling cold onto GPU 1, and Run #3 (different 10.5 GiB model) must admit
        //    cleanly even when both idle GPUs hold warm 10.03 GiB models.
        let mut c = boot(2, PairwiseTopology::PcieOnly, 12, 64);
        let _ = c.apply(Tick(5), rep(0, 1760 * MIB, 10_270 * MIB, 2 * GIB, Some("flux3-klein")));
        let _ = c.apply(Tick(5), rep(1, 11_800 * MIB, 0, 0, None));
        let mut run2 = job(2, JobPriority::Normal, "flux3-klein", vec![1]);
        run2.per_rank_vram_bytes = 10_500 * MIB;
        let d2 = c.apply(Tick(10), Event::SubmitJob(run2));
        assert!(d2.iter().any(|cmd| matches!(cmd, Command::DispatchGangRank { job_id: JobId(2), gpu: g, .. } if *g == gpu(0))), "warm GPU 0 with reclaimable LiveExecBackend VMM must be reused: {d2:?}");
        let _ = c.apply(Tick(20), Event::JobFinished { job_id: JobId(2), ok: true, detail: String::new() });
        let _ = c.apply(Tick(21), rep(1, 1760 * MIB, 10_066 * MIB, 2 * GIB, Some("flux3-klein")));
        let mut run3 = job(3, JobPriority::Normal, "qwen-image-2.1", vec![1]);
        run3.per_rank_vram_bytes = 10_500 * MIB;
        assert_eq!(dispatched(&c.apply(Tick(22), Event::SubmitJob(run3))), vec![JobId(3)], "other model must not deadlock when idle GPUs report LiveExecBackend VMM reclaimable");

        // 2a. `NvmlFreeUpdated { clear_reclaimable: false }` (standalone evict on idle GPU) updates
        //     ONLY `nvml_free_bytes`, preserving newer worker residency fields (`reclaimable`,
        //     `host_ram_used_bytes`, `warm_models`) while immediately waking queued runs.
        let mut s = boot(1, PairwiseTopology::SingleGpu, 12, 64);
        let _ = s.apply(Tick(5), rep(0, 1760 * MIB, 4000 * MIB, 3 * GIB, Some("flux3-klein")));
        let mut j5 = job(5, JobPriority::Normal, "qwen-image-2.1", vec![1]);
        j5.per_rank_vram_bytes = 10_500 * MIB;
        assert!(s.apply(Tick(6), Event::SubmitJob(j5)).is_empty());
        let d5 = s.apply(Tick(7), Event::NvmlFreeUpdated {
            gpu: gpu(0),
            worker_incarnation: 1,
            nvml_free_bytes: Some(7000 * MIB),
            clear_reclaimable: false,
        });
        assert_eq!(dispatched(&d5), vec![JobId(5)]);
        let ov5 = &s.gpu_status_overlays()[&gpu(0)];
        assert_eq!(
            (ov5.nvml_free_bytes, ov5.varena_reclaimable_bytes, ov5.host_ram_used_bytes, ov5.warm_models.as_slice()),
            (7000 * MIB, 4000 * MIB, 3 * GIB, &["flux3-klein".to_owned()][..]),
            "nvml_free-only refresh must not clobber newer worker residency fields"
        );

        // 2b. `NvmlFreeUpdated { clear_reclaimable: true }` (confirmed post-evict refresh) clears
        //     stale reclaimable/warm residency on `Healthy` GPUs, preserves `host_ram_used_bytes`,
        //     wakes queued runs, and refuses to clear warm/reclaimable once a GPU is `Busy`.
        let mut q = boot(2, PairwiseTopology::PcieOnly, 12, 64);
        let _ = q.apply(Tick(5), rep(0, 1760 * MIB, 160 * MIB, 2 * GIB, Some("flux3-klein")));
        let _ = q.apply(Tick(5), rep(1, 1760 * MIB, 160 * MIB, 2 * GIB, Some("flux3-klein")));
        let mut j6 = job(6, JobPriority::Normal, "qwen-image-2.1", vec![1]);
        let mut j7 = job(7, JobPriority::Normal, "qwen-image-2.1", vec![1]);
        (j6.per_rank_vram_bytes, j7.per_rank_vram_bytes) = (10_500 * MIB, 10_500 * MIB);
        assert!(q.apply(Tick(10), Event::SubmitJob(j6)).is_empty());
        assert!(q.apply(Tick(11), Event::SubmitJob(j7)).is_empty());
        assert_eq!(
            dispatched(&q.apply(Tick(12), Event::NvmlFreeUpdated {
                gpu: gpu(0),
                worker_incarnation: 1,
                nvml_free_bytes: Some(11_800 * MIB),
                clear_reclaimable: true,
            })),
            vec![JobId(6)]
        );
        let ov0 = &q.gpu_status_overlays()[&gpu(0)];
        assert_eq!(
            (ov0.nvml_free_bytes, ov0.varena_reclaimable_bytes, ov0.host_ram_used_bytes),
            (11_800 * MIB, 0, 2 * GIB)
        );
        assert!(ov0.warm_models.is_empty());
        // GPU 0 is now `Busy` with Job 6; a subsequent quiescent Load report sets warm_models, and
        // a late `NvmlFreeUpdated { clear_reclaimable: true }` while `Busy` must NOT wipe it.
        let _ = q.apply(Tick(12), rep(0, 2000 * MIB, 9000 * MIB, 2 * GIB, Some("qwen-image-2.1")));
        let _ = q.apply(Tick(13), Event::NvmlFreeUpdated {
            gpu: gpu(0),
            worker_incarnation: 1,
            nvml_free_bytes: None,
            clear_reclaimable: true,
        });
        let ov0_busy = &q.gpu_status_overlays()[&gpu(0)];
        assert_eq!(ov0_busy.varena_reclaimable_bytes, 9000 * MIB);
        assert_eq!(ov0_busy.warm_models, vec!["qwen-image-2.1".to_owned()]);
        assert_eq!(
            dispatched(&q.apply(Tick(14), Event::NvmlFreeUpdated {
                gpu: gpu(1),
                worker_incarnation: 1,
                nvml_free_bytes: Some(11_800 * MIB),
                clear_reclaimable: true,
            })),
            vec![JobId(7)]
        );
    }

    #[test]
    fn busy_gpu_ignores_quiescent_load_residency_report_for_tier1_coresidency() {
        // Must-Fix 1 OOM repro on a 24 GiB GPU (FAILS on `ba6d8d1bca95` where `Load`'s
        // `ResidencyReport` flipped `busy_report_received = true` while `GpuState::Busy`):
        // Idle model A holds 10 GiB persistent VMM, 13 GiB NVML free. Job B (8 GiB) starts
        // (`GpuState::Busy`), and its quiescent `Load` report arrives showing 13 GiB free +
        // 10 GiB reclaimable (= 23 GiB). Because busy executor weights cannot be evicted while
        // Job B runs, a 12 GiB interactive job MUST NOT be Tier-1 co-admitted into 13 GiB!
        let mut c = boot(1, PairwiseTopology::SingleGpu, 24, 64);
        let _ = c.apply(
            Tick(5),
            Event::ResidencyReport {
                gpu: gpu(0),
                worker_incarnation: 1,
                residency: GpuResidency {
                    gpu: gpu(0),
                    local_ordinal: 0,
                    worker_incarnation: 1,
                    nvml_free_bytes: 13 * GIB,
                    varena_reclaimable_bytes: 10 * GIB,
                    quiescent: true,
                    resident_models: vec![ResidentModel {
                        construction: "model-a".into(),
                        gpu: 0,
                        tier: ResidencyTier::Gpu,
                        ..Default::default()
                    }],
                    ..Default::default()
                },
            },
        );
        let mut job_b = job(1, JobPriority::Normal, "model-b", vec![1]);
        job_b.per_rank_vram_bytes = 8 * GIB;
        assert_eq!(dispatched(&c.apply(Tick(10), Event::SubmitJob(job_b))), vec![JobId(1)]);

        // Job B's `Command::Load` emits a quiescent `ResidencyReport` while GPU 0 is `Busy`.
        let _ = c.apply(
            Tick(11),
            Event::ResidencyReport {
                gpu: gpu(0),
                worker_incarnation: 1,
                residency: GpuResidency {
                    gpu: gpu(0),
                    local_ordinal: 0,
                    worker_incarnation: 1,
                    nvml_free_bytes: 13 * GIB,
                    varena_reclaimable_bytes: 10 * GIB,
                    quiescent: true,
                    resident_models: vec![
                        ResidentModel {
                            construction: "model-a".into(),
                            gpu: 0,
                            tier: ResidencyTier::Gpu,
                            ..Default::default()
                        },
                        ResidentModel {
                            construction: "model-b".into(),
                            gpu: 0,
                            tier: ResidencyTier::Gpu,
                            ..Default::default()
                        },
                    ],
                    ..Default::default()
                },
            },
        );
        let mut intr = job(2, JobPriority::Interactive, "qwen4", vec![1]);
        intr.independent_borrower_path = true;
        intr.per_rank_vram_bytes = 12 * GIB;
        intr.concurrent_vram_bytes = 12 * GIB;
        let co = c.apply(Tick(12), Event::SubmitJob(intr));
        assert!(
            co.is_empty() && c.coresident_job(&gpu(0)).is_none(),
            "quiescent Load report while Busy MUST NOT co-admit 12 GiB interactive job into 13 GiB free: {co:?}"
        );

        // Once Job B finishes (`Healthy`), quiescent reclaimable (13 + 10 = 23 GiB) DOES admit
        // the queued 12 GiB interactive job immediately.
        let fin = c.apply(
            Tick(20),
            Event::JobFinished {
                job_id: JobId(1),
                ok: true,
                detail: String::new(),
            },
        );
        assert_eq!(dispatched(&fin), vec![JobId(2)]);

        // On an 80 GiB GPU, a quiescent report arriving while `Busy` clears `busy_report_received`
        // and disables `tier1_capable` even after a prior mid-invoke (`quiescent: false`) report.
        let mut big = boot(1, PairwiseTopology::SingleGpu, 80, 128);
        assert_eq!(
            dispatched(&big.apply(Tick(10), Event::SubmitJob(job(10, JobPriority::Normal, "h3", vec![1])))),
            vec![JobId(10)]
        );
        let _ = big.apply(
            Tick(11),
            Event::ResidencyReport {
                gpu: gpu(0),
                worker_incarnation: 1,
                residency: GpuResidency {
                    gpu: gpu(0),
                    local_ordinal: 0,
                    worker_incarnation: 1,
                    nvml_free_bytes: 16 * GIB,
                    varena_reclaimable_bytes: 20 * GIB,
                    quiescent: false,
                    ..Default::default()
                },
            },
        );
        assert!(big.gpu_status_overlays()[&gpu(0)].tier1_capable);
        let _ = big.apply(
            Tick(12),
            Event::ResidencyReport {
                gpu: gpu(0),
                worker_incarnation: 1,
                residency: GpuResidency {
                    gpu: gpu(0),
                    local_ordinal: 0,
                    worker_incarnation: 1,
                    nvml_free_bytes: 16 * GIB,
                    varena_reclaimable_bytes: 20 * GIB,
                    quiescent: true,
                    ..Default::default()
                },
            },
        );
        assert!(
            !big.gpu_status_overlays()[&gpu(0)].tier1_capable,
            "quiescent report while Busy must clear busy_report_received and disable Tier-1 co-residency"
        );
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
            assert!(c.find_drain_target(&gang).is_none(), "parked worker cannot run NCCL");
            let blocked = c.apply(Tick(8), Event::SubmitJob(gang));
            assert!(blocked.is_empty(), "unexpected mint or dispatch: {blocked:?}");
            assert_eq!(c.queued_len(), 1);
            let ack = c.apply(Tick(9), Event::ParentGpuReacquireRequested { job_id: JobId(1), grant_token: "t".into() });
            assert!(matches!(ack.as_slice(), [Command::ParentGpuReacquired { .. }]));
            let next = c.apply(Tick(10), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() });
            let run = if cached {
                next
            } else {
                assert!(matches!(next.as_slice(), [Command::CompleteJob { .. }, Command::MintNcclUniqueId { .. }]));
                finish_comm(&mut c, 11, &next[1..]).2
            };
            assert_eq!(run.iter().filter(|cmd| matches!(cmd,
                Command::DispatchGangRank { job_id: JobId(2), world_size: 2, .. }
            )).count(), 2);
        }
    }

    #[test]
    fn parked_rank_refuses_an_impossible_child_gang_but_allows_disjoint_ranks() {
        for n in [2, 3] {
            let mut c = boot(n, PairwiseTopology::NvSwitchFull, 24, 64);
            c.apply(Tick(2), Event::SubmitJob(job(1, JobPriority::Normal, "parent", vec![1])));
            let mut child = job(2, JobPriority::Child, "video", vec![2]);
            child.caller_id = Some(JobId(1));
            child.preferred_gpus = vec![gpu(0), gpu(1)];
            c.apply(Tick(3), Event::ParentGpuReleased { job_id: JobId(1), grant_token: "t".into() });
            let cmds = c.apply(Tick(4), Event::SubmitJob(child));
            if n == 2 {
                assert!(matches!(cmds.as_slice(), [Command::FailJob { job_id: JobId(2), .. }]), "{cmds:?}");
                assert_eq!(c.queued_len(), 0);
            } else {
                assert!(matches!(cmds.as_slice(), [Command::MintNcclUniqueId { gang_gpus, .. }]
                    if gang_gpus == &[gpu(1), gpu(2)]), "{cmds:?}");
                assert_eq!(dispatched(&finish_comm(&mut c, 5, &cmds).2), vec![JobId(2)]);
            }
        }
    }

    #[test]
    fn parked_rank_standalone_job_cannot_lend_the_parent_worker() {
        let mut c = boot(1, PairwiseTopology::SingleGpu, 48, 64);
        warm(&mut c, 0, "parent", 32);
        c.apply(Tick(3), Event::SubmitJob(job(1, JobPriority::Normal, "parent", vec![1])));
        c.apply(Tick(4), Event::ParentGpuReleased { job_id: JobId(1), grant_token: "t".into() });
        let dispatch = c.apply(Tick(5), Event::SubmitJob(job(2, JobPriority::Normal, "standalone", vec![1])));
        assert_eq!(dispatched(&dispatch), vec![JobId(2)]);
        let mut other = job(3, JobPriority::Interactive, "chat", vec![1]);
        other.independent_borrower_path = true;
        let blocked = c.apply(Tick(6), Event::SubmitJob(other));
        assert!(blocked.is_empty(), "unexpected borrowing from a parked worker: {blocked:?}");
        assert!(!c.gpu_status_overlays()[&gpu(0)].tier1_capable);
        let next = c.apply(Tick(7), Event::JobFinished { job_id: JobId(2), ok: true, detail: String::new() });
        assert_eq!(dispatched(&next), vec![JobId(3)]);
    }

    #[test]
    fn parked_rank_requires_exclusive_ownership() {
        let mut c = boot(1, PairwiseTopology::SingleGpu, 48, 64);
        warm(&mut c, 0, "parent", 32);
        c.apply(Tick(3), Event::SubmitJob(job(1, JobPriority::Normal, "parent", vec![1])));
        let mut other = job(2, JobPriority::Interactive, "chat", vec![1]);
        other.independent_borrower_path = true;
        c.apply(Tick(4), Event::SubmitJob(other));
        assert_eq!(c.coresident_job(&gpu(0)), Some(JobId(2)));
        let release = c.apply(Tick(5), Event::ParentGpuReleased { job_id: JobId(1), grant_token: "t".into() });
        assert!(matches!(release.as_slice(), [Command::ParentGpuReleaseAck { ok: false, .. }]));
        assert!(!c.has_suspended_parent_on_gpu(&gpu(0)));
        assert!(matches!(c.gpu_state(&gpu(0)), Some(GpuState::Busy { job_id: JobId(1), .. })));
        c.apply(Tick(6), Event::JobFinished { job_id: JobId(2), ok: true, detail: String::new() });
        let retry = c.apply(Tick(7), Event::ParentGpuReleased { job_id: JobId(1), grant_token: "retry".into() });
        assert!(matches!(retry.as_slice(), [Command::ParentGpuReleaseAck { ok: true, .. }]));
    }

    #[test]
    fn parent_gpu_release_admits_children_on_same_gpu_reacquires_and_propagates_fault_poison() {
        // 1. Single-GPU A -> (B1, B2) -> A: parent releases GPU, two Child jobs execute on the same
        //    GPU ahead of a queued Normal root job, then parent reacquires BEFORE the Normal job!
        let mut c = boot(1, PairwiseTopology::SingleGpu, 24, 32);
        assert_eq!(
            dispatched(&c.apply(Tick(10), Event::SubmitJob(job(1, JobPriority::Normal, "parent", vec![1])))),
            vec![JobId(1)]
        );
        assert!(matches!(c.gpu_state(&gpu(0)), Some(GpuState::Busy { job_id: JobId(1), .. })));

        // Submit child 1 (linked to parent) + unrelated normal job while parent still holds GPU -> both queue.
        let mut child1 = job(2, JobPriority::Child, "child1", vec![1]);
        child1.caller_id = Some(JobId(1));
        assert!(c.apply(Tick(11), Event::SubmitJob(child1)).is_empty());
        assert!(c.apply(Tick(12), Event::SubmitJob(job(99, JobPriority::Normal, "other", vec![1]))).is_empty());

        // Parent releases GPU -> ack ok=true AND child 1 IMMEDIATELY dispatches onto GPU-0!
        let rel = c.apply(Tick(13), Event::ParentGpuReleased { job_id: JobId(1), grant_token: "tok-1".into() });
        assert!(rel.iter().any(|cmd| matches!(cmd, Command::ParentGpuReleaseAck { job_id: JobId(1), ok: true, .. })));
        assert_eq!(dispatched(&rel), vec![JobId(2)]);
        assert!(c.has_suspended_parent_on_gpu(&gpu(0)));

        // Double release while already suspended refuses cleanly.
        let dup = c.apply(Tick(14), Event::ParentGpuReleased { job_id: JobId(1), grant_token: "tok-dup".into() });
        assert!(dup.iter().any(|cmd| matches!(cmd, Command::ParentGpuReleaseAck { job_id: JobId(1), ok: false, .. })));

        // Submit child 2 (concurrent join(c1, c2)); when child 1 finishes, child 2 runs next!
        let mut child2 = job(3, JobPriority::Child, "child2", vec![1]);
        child2.caller_id = Some(JobId(1));
        assert!(c.apply(Tick(15), Event::SubmitJob(child2)).is_empty());
        let fin1 = c.apply(Tick(16), Event::JobFinished { job_id: JobId(2), ok: true, detail: String::new() });
        assert_eq!(dispatched(&fin1), vec![JobId(3)]);

        // Parent requests reacquire while child 2 is still running -> parks without double-booking GPU-0!
        let req_early = c.apply(Tick(17), Event::ParentGpuReacquireRequested { job_id: JobId(1), grant_token: "tok-1".into() });
        assert!(req_early.is_empty());
        assert!(matches!(c.gpu_state(&gpu(0)), Some(GpuState::Busy { job_id: JobId(3), .. })));

        // Child 2 finishes -> parent IMMEDIATELY reacquires GPU-0 ahead of queued Normal job 99!
        let fin2 = c.apply(Tick(18), Event::JobFinished { job_id: JobId(3), ok: true, detail: String::new() });
        assert!(fin2.iter().any(|cmd| matches!(cmd, Command::ParentGpuReacquired { job_id: JobId(1), grant_token, .. } if grant_token == "tok-1")));
        assert!(dispatched(&fin2).is_empty(), "normal job 99 must not steal GPU from reacquiring parent");
        assert!(!c.has_suspended_parent_on_gpu(&gpu(0)));
        assert!(matches!(c.gpu_state(&gpu(0)), Some(GpuState::Busy { job_id: JobId(1), .. })));

        // Parent finishes -> Normal job 99 now runs cleanly!
        let fin_p = c.apply(Tick(19), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() });
        assert_eq!(dispatched(&fin_p), vec![JobId(99)]);

        // 2. Multi-GPU gang parent (`degree == 2`) refuses release loudly.
        let mut gang = boot(2, PairwiseTopology::NvSwitchFull, 48, 64);
        let mut g2 = job(10, JobPriority::Normal, "gang", vec![2]);
        g2.preferred_gpus = vec![gpu(0), gpu(1)];
        let mint = gang.apply(Tick(20), Event::SubmitJob(g2));
        let (_, _, dr) = finish_comm(&mut gang, 21, &mint);
        assert_eq!(dispatched(&dr), vec![JobId(10)]);
        let g_rel = gang.apply(Tick(25), Event::ParentGpuReleased { job_id: JobId(10), grant_token: "tok-g".into() });
        assert!(g_rel.iter().any(|cmd| matches!(cmd, Command::ParentGpuReleaseAck { job_id: JobId(10), ok: false, detail } if detail.contains("multi-GPU"))));

        // 3. GPU fault while parent is suspended -> reacquire fails loudly (poisoned propagation).
        let mut fault_c = boot(1, PairwiseTopology::SingleGpu, 24, 32);
        assert_eq!(dispatched(&fault_c.apply(Tick(30), Event::SubmitJob(job(20, JobPriority::Normal, "p", vec![1])))), vec![JobId(20)]);
        let _ = fault_c.apply(Tick(31), Event::ParentGpuReleased { job_id: JobId(20), grant_token: "tok-f".into() });
        let _ = fault_c.apply(Tick(32), Event::GpuFault { gpu: gpu(0), reason: "xid 79 fallen off bus".into() });
        let fail_reacq = fault_c.apply(Tick(33), Event::ParentGpuReacquireRequested { job_id: JobId(20), grant_token: "tok-f".into() });
        assert!(fail_reacq.iter().any(|cmd| matches!(cmd, Command::ParentGpuReacquireFailed { job_id: JobId(20), reason, .. } if reason.contains("xid 79"))));

        // 4. Child cancel leaves suspended parent healthy and able to reacquire cleanly.
        let mut cc = boot(1, PairwiseTopology::SingleGpu, 24, 32);
        assert_eq!(dispatched(&cc.apply(Tick(40), Event::SubmitJob(job(30, JobPriority::Normal, "p", vec![1])))), vec![JobId(30)]);
        let _ = cc.apply(Tick(41), Event::ParentGpuReleased { job_id: JobId(30), grant_token: "tok-cc".into() });
        let mut ch = job(31, JobPriority::Child, "ch", vec![1]);
        ch.caller_id = Some(JobId(30));
        assert_eq!(dispatched(&cc.apply(Tick(42), Event::SubmitJob(ch))), vec![JobId(31)]);
        let _ = cc.apply(Tick(43), Event::CancelJob { job_id: JobId(31), reason: "child canceled".into() });
        let _ = cc.apply(Tick(44), Event::JobFinished { job_id: JobId(31), ok: false, detail: "child canceled".into() });
        let reacq_ok = cc.apply(Tick(45), Event::ParentGpuReacquireRequested { job_id: JobId(30), grant_token: "tok-cc".into() });
        assert!(reacq_ok.iter().any(|cmd| matches!(cmd, Command::ParentGpuReacquired { job_id: JobId(30), .. })));
        assert!(matches!(cc.gpu_state(&gpu(0)), Some(GpuState::Busy { job_id: JobId(30), .. })));
    }

    #[test]
    fn parked_parent_vram_headroom_refuses_oversized_child_and_admits_subsequent_job() {
        // Codex #5419 item #3: 1 GPU (24 GiB). Parent holds live pinned VRAM leaving only 6 GiB
        // free, PLUS 12 GiB marked reclaimable on the parked permanent worker (which cannot be
        // evicted while parked!). A 10 GiB child MUST be refused at a safe point (never admitted
        // onto 6 GiB free VRAM and never deadlocked!), a 4 GiB child fits and completes, and
        // once the parent finishes and frees VRAM, a subsequent 10 GiB admission succeeds cleanly.
        let mut c = boot(1, PairwiseTopology::SingleGpu, 24, 32);
        assert_eq!(
            dispatched(&c.apply(Tick(1), Event::SubmitJob(job(1, JobPriority::Normal, "parent", vec![1])))),
            vec![JobId(1)]
        );
        // Report realistic post-reclaim residency: 6 GiB NVML free, 6 GiB pinned, 12 GiB reclaimable
        // on the parked permanent worker (which cannot be evicted while parent is suspended!).
        let _ = c.apply(
            Tick(2),
            Event::ResidencyReport {
                gpu: gpu(0),
                worker_incarnation: 1,
                residency: GpuResidency {
                    gpu: gpu(0),
                    worker_incarnation: 1,
                    nvml_free_bytes: 6 * GIB,
                    varena_pinned_bytes: 6 * GIB,
                    varena_reclaimable_bytes: 12 * GIB,
                    ..GpuResidency::default()
                },
            },
        );
        let rel = c.apply(Tick(3), Event::ParentGpuReleased { job_id: JobId(1), grant_token: "t-vram".into() });
        assert!(rel.iter().any(|cmd| matches!(cmd, Command::ParentGpuReleaseAck { ok: true, .. })));

        // Oversized child (10 GiB > 6 GiB real free, even though 6 + 12 = 18 GiB!) is refused!
        let mut big_child = job(2, JobPriority::Child, "big-child", vec![1]);
        big_child.caller_id = Some(JobId(1));
        big_child.per_rank_vram_bytes = 10 * GIB;
        let big_cmds = c.apply(Tick(4), Event::SubmitJob(big_child));
        assert!(
            big_cmds.iter().any(|cmd| matches!(
                cmd,
                Command::FailJob { job_id: JobId(2), reason } if reason.contains("insufficient free VRAM")
            )),
            "oversized child must be refused cleanly, got {big_cmds:?}"
        );
        assert!(dispatched(&big_cmds).is_empty());

        // Smaller child (4 GiB <= 6 GiB real free) fits and completes cleanly!
        let mut small_child = job(3, JobPriority::Child, "small-child", vec![1]);
        small_child.caller_id = Some(JobId(1));
        small_child.per_rank_vram_bytes = 4 * GIB;
        assert_eq!(dispatched(&c.apply(Tick(5), Event::SubmitJob(small_child))), vec![JobId(3)]);
        let _ = c.apply(Tick(6), Event::JobFinished { job_id: JobId(3), ok: true, detail: String::new() });

        // Parent reacquires and finishes, releasing its VRAM -> subsequent 10 GiB job succeeds!
        let reacq = c.apply(Tick(7), Event::ParentGpuReacquireRequested { job_id: JobId(1), grant_token: "t-vram".into() });
        assert!(reacq.iter().any(|cmd| matches!(cmd, Command::ParentGpuReacquired { job_id: JobId(1), .. })));
        let _ = c.apply(Tick(8), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() });
        let _ = c.apply(
            Tick(9),
            Event::ResidencyReport {
                gpu: gpu(0),
                worker_incarnation: 1,
                residency: GpuResidency {
                    gpu: gpu(0),
                    worker_incarnation: 1,
                    nvml_free_bytes: 22 * GIB,
                    varena_pinned_bytes: 0,
                    varena_reclaimable_bytes: 0,
                    ..GpuResidency::default()
                },
            },
        );
        let mut next_big = job(4, JobPriority::Normal, "next-10g", vec![1]);
        next_big.per_rank_vram_bytes = 10 * GIB;
        assert_eq!(dispatched(&c.apply(Tick(10), Event::SubmitJob(next_big))), vec![JobId(4)]);
    }

    #[test]
    fn shared_llm_model_coresides_concurrent_chats_promotes_on_cancel_and_admits_third() {
        let mut c = boot(1, PairwiseTopology::SingleGpu, 24, 64);
        let _ = c.apply(
            Tick(2),
            Event::WorkerLlmConcurrency {
                gpu: gpu(0),
                worker_incarnation: 1,
                enabled: true,
            },
        );
        let llm_job = |id: u64| {
            let mut s = job(id, JobPriority::Interactive, "qwen35-9b", vec![1]);
            s.shared_llm_model = true;
            s
        };

        // Chat 1 starts on GPU 0.
        assert_eq!(dispatched(&c.apply(Tick(10), Event::SubmitJob(llm_job(1)))), vec![JobId(1)]);
        // Chat 2 for the same LLM construction co-resides immediately on GPU 0!
        assert_eq!(dispatched(&c.apply(Tick(11), Event::SubmitJob(llm_job(2)))), vec![JobId(2)]);
        assert_eq!(c.coresident_job(&gpu(0)), Some(JobId(2)));

        // Cancel Chat 1 -> Chat 2 is promoted to primary, and Chat 3 co-resides immediately!
        let _ = c.apply(
            Tick(12),
            Event::JobFinished {
                job_id: JobId(1),
                ok: false,
                detail: "canceled".into(),
            },
        );
        assert_eq!(c.coresident_job(&gpu(0)), None);
        assert_eq!(dispatched(&c.apply(Tick(13), Event::SubmitJob(llm_job(3)))), vec![JobId(3)]);
        assert_eq!(c.coresident_job(&gpu(0)), Some(JobId(3)));
    }

    #[test]
    fn unparked_workflow_children_inherit_priority_and_do_not_block_interactive_unless_parent_parked() {
        // GEMINI-NEXT-11 §4 #4: A background workflow with 40 queued children MUST NOT block an
        // Interactive render when no ancestor is parked holding a GPU (both inherited Background
        // priority AND legacy unparked JobPriority::Child must yield to Interactive!).
        let mut c = boot(1, PairwiseTopology::SingleGpu, 24, 64);
        assert_eq!(
            dispatched(&c.apply(Tick(10), Event::SubmitJob(job(1, JobPriority::Normal, "bg-img", vec![1])))),
            vec![JobId(1)]
        );
        for i in 0..40u64 {
            let prio = if i < 20 { JobPriority::Background } else { JobPriority::Child };
            assert!(c.apply(Tick(20 + i), Event::SubmitJob(job(10 + i, prio, "bg-img", vec![1]))).is_empty());
        }
        assert!(
            c.apply(Tick(70), Event::SubmitJob(job(100, JobPriority::Interactive, "interactive-img", vec![1])))
                .is_empty()
        );
        let next = c.apply(Tick(80), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() });
        assert_eq!(
            dispatched(&next),
            vec![JobId(100)],
            "Interactive render must beat 40 unparked workflow children"
        );

        // Conversely, when a parent IS parked holding a GPU, even its Background-priority child
        // MUST get head-of-line priority ahead of an Interactive render so the parked GPU frees.
        let mut p = boot(1, PairwiseTopology::SingleGpu, 24, 64);
        assert_eq!(
            dispatched(&p.apply(Tick(10), Event::SubmitJob(job(200, JobPriority::Background, "parent", vec![1])))),
            vec![JobId(200)]
        );
        assert!(p.apply(Tick(11), Event::SubmitJob(job(201, JobPriority::Interactive, "interactive", vec![1]))).is_empty());
        let mut parked_child = job(202, JobPriority::Background, "child-a", vec![1]);
        parked_child.caller_id = Some(JobId(200));
        assert!(p.apply(Tick(12), Event::SubmitJob(parked_child)).is_empty());
        let mut parked_child2 = job(203, JobPriority::Background, "child-b", vec![1]);
        parked_child2.caller_id = Some(JobId(200));
        assert!(p.apply(Tick(13), Event::SubmitJob(parked_child2)).is_empty());

        let rel = p.apply(Tick(14), Event::ParentGpuReleased { job_id: JobId(200), grant_token: "tok-p".into() });
        assert_eq!(
            dispatched(&rel),
            vec![JobId(202)],
            "child of parked GPU parent must jump ahead of queued Interactive job"
        );
        let fin_c1 = p.apply(Tick(15), Event::JobFinished { job_id: JobId(202), ok: true, detail: String::new() });
        assert_eq!(dispatched(&fin_c1), vec![JobId(203)]);
    }

    #[test]
    fn hang1_gpu_parent_cpu_workflow_grandchild_blocked_by_parked_parent_fails_cleanly() {
        // GEMINI-NEXT-11 §4 #5 Hang 1: GPU parent parked -> intermediate CPU workflow -> Normal
        // GPU grandchild (priority != JobPriority::Child, caller_id linked to parked GPU ancestor).
        // Case A: oversized single-GPU grandchild refuses cleanly instead of deadlocking.
        let mut c = boot(1, PairwiseTopology::SingleGpu, 24, 64);
        assert_eq!(
            dispatched(&c.apply(Tick(1), Event::SubmitJob(job(1, JobPriority::Normal, "parent", vec![1])))),
            vec![JobId(1)]
        );
        let _ = c.apply(
            Tick(2),
            Event::ResidencyReport {
                gpu: gpu(0),
                worker_incarnation: 1,
                residency: GpuResidency {
                    gpu: gpu(0),
                    worker_incarnation: 1,
                    nvml_free_bytes: 6 * GIB,
                    varena_pinned_bytes: 6 * GIB,
                    varena_reclaimable_bytes: 12 * GIB,
                    ..GpuResidency::default()
                },
            },
        );
        let _ = c.apply(Tick(3), Event::ParentGpuReleased { job_id: JobId(1), grant_token: "t-h1".into() });
        let mut grandchild = job(2, JobPriority::Normal, "oversized-grandchild", vec![1]);
        grandchild.caller_id = Some(JobId(1));
        grandchild.per_rank_vram_bytes = 10 * GIB;
        let cmds = c.apply(Tick(4), Event::SubmitJob(grandchild));
        assert!(
            cmds.iter().any(|cmd| matches!(
                cmd,
                Command::FailJob { job_id: JobId(2), reason } if reason.contains("insufficient free VRAM")
            )),
            "oversized Normal-priority grandchild of parked GPU parent must fail cleanly, got: {cmds:?}"
        );
        assert_eq!(c.queued_len(), 0);

        // Case B: impossible width-2 gang grandchild on a 2-GPU node fails cleanly.
        let mut g = boot(2, PairwiseTopology::NvSwitchFull, 24, 64);
        assert_eq!(
            dispatched(&g.apply(Tick(1), Event::SubmitJob(job(10, JobPriority::Normal, "parent", vec![1])))),
            vec![JobId(10)]
        );
        let _ = g.apply(Tick(2), Event::ParentGpuReleased { job_id: JobId(10), grant_token: "t-g".into() });
        let mut gang_grandchild = job(11, JobPriority::Normal, "gang-grandchild", vec![2]);
        gang_grandchild.caller_id = Some(JobId(10));
        let gcmds = g.apply(Tick(3), Event::SubmitJob(gang_grandchild));
        assert!(
            gcmds.iter().any(|cmd| matches!(
                cmd,
                Command::FailJob { job_id: JobId(11), reason } if reason.contains("parked parent")
            )),
            "impossible gang grandchild of parked GPU parent must fail cleanly, got: {gcmds:?}"
        );
        assert_eq!(g.queued_len(), 0);
    }

    #[test]
    fn hang2_two_parked_parents_holding_host_ram_break_mutual_deadlock_cleanly() {
        // GEMINI-NEXT-11 §4 #5 Hang 2: Two parked parents on a 2-GPU / 32 GiB host-RAM node each
        // retain 14 GiB host RAM (28 GiB total, 4 GiB free).
        let setup_two_parked = || {
            let mut c = boot(2, PairwiseTopology::PcieOnly, 24, 32);
            let mut p1 = job(1, JobPriority::Normal, "p1", vec![1]);
            p1.preferred_gpus = vec![gpu(0)];
            let mut p2 = job(2, JobPriority::Normal, "p2", vec![1]);
            p2.preferred_gpus = vec![gpu(1)];
            assert_eq!(dispatched(&c.apply(Tick(1), Event::SubmitJob(p1))), vec![JobId(1)]);
            assert_eq!(dispatched(&c.apply(Tick(2), Event::SubmitJob(p2))), vec![JobId(2)]);
            for n in 0..2u32 {
                let _ = c.apply(
                    Tick(3),
                    Event::ResidencyReport {
                        gpu: gpu(n),
                        worker_incarnation: 1,
                        residency: GpuResidency {
                            gpu: gpu(n),
                            local_ordinal: n,
                            worker_incarnation: 1,
                            nvml_free_bytes: 16 * GIB,
                            host_ram_used_bytes: 14 * GIB,
                            ..GpuResidency::default()
                        },
                    },
                );
            }
            let _ = c.apply(Tick(4), Event::ParentGpuReleased { job_id: JobId(1), grant_token: "t1".into() });
            let _ = c.apply(Tick(5), Event::ParentGpuReleased { job_id: JobId(2), grant_token: "t2".into() });
            c
        };

        // 1. True mutual deadlock: both children need 8 GiB host RAM (> 4 GiB free).
        //    First child queues without false refusal; second child triggers Banker's deadlock
        //    breaker, refusing newest victim (Job 20) so Parent 2 resumes/finishes and Job 10 runs!
        let mut c = setup_two_parked();
        let mut c1 = job(10, JobPriority::Normal, "c1", vec![1]);
        c1.caller_id = Some(JobId(1));
        c1.per_rank_host_ram_bytes = 8 * GIB;
        assert!(
            c.apply(Tick(6), Event::SubmitJob(c1)).is_empty(),
            "first child alone must queue (other parked parent has not deadlocked yet)"
        );
        assert_eq!(c.queued_len(), 1);

        let mut c2 = job(20, JobPriority::Normal, "c2", vec![1]);
        c2.caller_id = Some(JobId(2));
        c2.per_rank_host_ram_bytes = 8 * GIB;
        let cmds = c.apply(Tick(7), Event::SubmitJob(c2));
        assert!(
            cmds.iter().any(|cmd| matches!(
                cmd,
                Command::FailJob { job_id: JobId(20), reason } if reason.contains("insufficient host RAM")
            )),
            "mutual parked-parent host-RAM deadlock must abort newest victim child 20, got: {cmds:?}"
        );
        assert_eq!(c.queued_len(), 1, "older child 10 must remain queued");

        // Parent 2 reacquires GPU 1 (still holding its 14 GiB host RAM while active -> Child 10
        // remains queued), then finishes (freeing GPU 1's idle host cache -> Child 10 dispatches
        // immediately, finishes, and Parent 1 reacquires GPU 0 cleanly!).
        let reacq2 = c.apply(Tick(8), Event::ParentGpuReacquireRequested { job_id: JobId(2), grant_token: "t2".into() });
        assert!(reacq2.iter().any(|cmd| matches!(cmd, Command::ParentGpuReacquired { job_id: JobId(2), .. })));
        assert!(dispatched(&reacq2).is_empty(), "child 10 must wait until parent 2 releases host RAM");
        let fin2 = c.apply(Tick(9), Event::JobFinished { job_id: JobId(2), ok: true, detail: String::new() });
        assert_eq!(dispatched(&fin2), vec![JobId(10)], "surviving child 10 must dispatch once parent 2 releases host RAM");
        let _ = c.apply(Tick(10), Event::JobFinished { job_id: JobId(10), ok: true, detail: String::new() });
        let reacq1 = c.apply(Tick(11), Event::ParentGpuReacquireRequested { job_id: JobId(1), grant_token: "t1".into() });
        assert!(reacq1.iter().any(|cmd| matches!(cmd, Command::ParentGpuReacquired { job_id: JobId(1), .. })));

        // 2. No false refusal when one parked parent's child fits (2 GiB <= 4 GiB free):
        let mut safe = setup_two_parked();
        let mut big = job(30, JobPriority::Normal, "big", vec![1]);
        big.caller_id = Some(JobId(1));
        big.per_rank_host_ram_bytes = 8 * GIB;
        assert!(safe.apply(Tick(6), Event::SubmitJob(big)).is_empty());
        let mut small = job(31, JobPriority::Normal, "small", vec![1]);
        small.caller_id = Some(JobId(2));
        small.per_rank_host_ram_bytes = 2 * GIB;
        let ok_cmds = safe.apply(Tick(7), Event::SubmitJob(small));
        assert_eq!(dispatched(&ok_cmds), vec![JobId(31)], "feasible second child must dispatch without aborting first child");
        assert!(
            !ok_cmds.iter().any(|cmd| matches!(cmd, Command::FailJob { .. })),
            "must not falsely fail any child when a safe completion order exists: {ok_cmds:?}"
        );
        assert_eq!(safe.queued_len(), 1);
    }

    #[test]
    fn worker_crash_while_parent_parked_cancels_child_and_holds_gpu_until_child_drains() {
        // GEMINI-NEXT-11 §4 #5 Crash safety: permanent worker inc 1 crashes while Parent 1 is
        // parked on GPU 0 and standalone Child 2 is still running on GPU 0. Parent 1 fails,
        // Child 2 is canceled, and even if respawned worker inc 2 registers BEFORE Child 2 exits,
        // GPU 0 MUST stay Busy(Child 2) so queued Job 3 is NEVER double-assigned onto GPU 0 until
        // JobFinished(Child 2) confirms the standalone child has drained!
        let mut c = boot(1, PairwiseTopology::SingleGpu, 24, 64);
        assert_eq!(
            dispatched(&c.apply(Tick(1), Event::SubmitJob(job(1, JobPriority::Normal, "parent", vec![1])))),
            vec![JobId(1)]
        );
        let _ = c.apply(Tick(2), Event::ParentGpuReleased { job_id: JobId(1), grant_token: "tok-crash".into() });
        let mut child = job(2, JobPriority::Normal, "child", vec![1]);
        child.caller_id = Some(JobId(1));
        assert_eq!(dispatched(&c.apply(Tick(3), Event::SubmitJob(child))), vec![JobId(2)]);
        assert!(c.apply(Tick(4), Event::SubmitJob(job(3, JobPriority::Normal, "next-job", vec![1]))).is_empty());

        let crash = c.apply(
            Tick(5),
            Event::WorkerExited {
                gpu: gpu(0),
                worker_incarnation: 1,
                reason: "sigsegv".into(),
            },
        );
        assert!(
            crash.iter().any(|cmd| matches!(cmd, Command::FailJob { job_id: JobId(1), .. })),
            "crashed parked parent must fail: {crash:?}"
        );
        assert!(
            crash.iter().any(|cmd| matches!(cmd, Command::CancelWorkerJob { job_id: JobId(2), .. })),
            "orphaned standalone child must be canceled on parked parent crash: {crash:?}"
        );
        assert!(
            !crash.iter().any(|cmd| matches!(cmd, Command::FailJob { job_id: JobId(2), .. })),
            "standalone child must remain tracked until its own JobFinished arrives: {crash:?}"
        );
        assert!(
            crash.iter().any(|cmd| matches!(cmd, Command::SpawnWorker { next_incarnation: 2, .. })),
            "permanent worker must respawn: {crash:?}"
        );

        // Respawned permanent worker inc 2 registers BEFORE Child 2 drains -> GPU 0 MUST stay Busy
        // with Child 2, NOT dispatch queued Job 3!
        let reg = c.apply(
            Tick(6),
            Event::WorkerRegistered {
                gpu: gpu(0),
                worker_incarnation: 2,
                step_yield: true,
                nccl_version: 23203,
                can_serve_concurrent_borrower: false,
            },
        );
        assert!(
            dispatched(&reg).is_empty(),
            "GPU 0 must NOT be double-assigned to Job 3 before standalone Child 2 finishes: {reg:?}"
        );
        assert!(matches!(c.gpu_state(&gpu(0)), Some(GpuState::Busy { job_id: JobId(2), .. })));

        // Once Child 2 finishes and exits, GPU 0 frees and Job 3 dispatches cleanly on inc 2!
        let drain = c.apply(
            Tick(7),
            Event::JobFinished {
                job_id: JobId(2),
                ok: false,
                detail: "canceled".into(),
            },
        );
        assert!(
            drain.iter().any(|cmd| matches!(
                cmd,
                Command::DispatchGangRank { job_id: JobId(3), worker_incarnation: 2, .. }
            )),
            "Job 3 must dispatch on respawned worker inc 2 once Child 2 drains: {drain:?}"
        );
    }
}
