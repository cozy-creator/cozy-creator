//! Pure synchronous functional core for `Engine::NodeScheduler` (`cl-1443`, `cl-1444`, `cr-497`).
//! ZERO I/O, ZERO `Instant`, ZERO `HashMap`, ZERO CUDA/libnccl (`BTreeMap`/`BTreeSet`/`VecDeque` only).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::hash::{Hash, Hasher};

use api::estimate::{Scaling, sanitize_ulysses_degrees};
use executor_api::{AttemptId, JobId, PhysicalGpuId, ResidencyTier, ScopeId, StagePhase};
use serde::{Deserialize, Serialize};

use super::allocate::{
    AllocationContext, GpuSlot, JobRunState,
    MIN_RUN_STEPS_BEFORE_REPAUSE, RunnableJob, YieldReason, has_topology_subset,
    plan_allocation,
};
use super::types::{
    CommKey, CommState, Command, Event, ExternalGpuLease, GpuDeviceInfo, GpuState,
    GpuStatusOverlay, JobSpec, PairwiseTopology, PausedJob, Priority, Tick,
};

pub const MAX_COALESCE_BATCH: usize = api::estimate::MAX_COALESCE_BATCH;
pub const MAX_STARVE_SKIPS: usize = 4;
pub const MAX_STARVE_AGE_MS: u64 = 60_000;
/// Maximum simultaneously live NCCL communicators cached per physical GPU (`strassen/nccl_ffi.rs`).
pub const MAX_LIVE_COMMS_PER_GPU: usize = 2;
/// Computer RAM that must be free for a job's first pause; from then on its state's own size is known (`PausedJob::state_bytes`).
const PAUSED_STATE_ROOM_BYTES: u64 = 512 << 20;
const DEFAULT_YIELD_ETA_MS: u64 = 1_500;
/// `GpuState::Out { reason }` marker for an unleased GPU under `--gpu-arbiter-socket`
/// (distinct from `gpu_faulted` hardware/spawn faults).
pub(super) const UNLEASED_GPU_REASON: &str = "unleased";

#[derive(Clone, Debug, Default, Hash, Serialize, Deserialize)]
pub(super) struct GpuRecord {
    pub(super) ordinal: u32,
    pub(super) total_vram: u64,
    pub(super) state: GpuState,
    pub(super) incarnation: u64,
    pub(super) registered: bool,
    #[serde(default)]
    pub(super) spawning: bool,
    #[serde(default)]
    pub(super) gpu_faulted: bool,
    pub(super) step_yield: bool,
    pub(super) nccl_version: i32,
    #[serde(default)]
    pub(super) concurrent_llm: bool,
    /// `None` = no real VRAM telemetry reported yet; `Some(0)` = truthful reported zero free bytes (`B4b`).
    pub(super) nvml_free: Option<u64>,
    pub(super) reclaimable: u64,
    /// What other programs held at that reading. None: its worker reported since, or the driver doesn't say.
    #[serde(default)]
    pub(super) others: Option<u64>,
    /// What it had available when the job on it was sent there.
    #[serde(default)]
    pub(super) had: u64,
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
            spawning: true,
            nvml_free: None,
            ..Default::default()
        }
    }
    fn unleased_from_info(i: &GpuDeviceInfo) -> Self {
        Self {
            ordinal: i.ordinal,
            total_vram: i.total_vram_bytes,
            state: GpuState::Out {
                reason: UNLEASED_GPU_REASON.into(),
            },
            incarnation: 0,
            registered: false,
            spawning: false,
            gpu_faulted: false,
            nvml_free: None,
            ..Default::default()
        }
    }
    pub(super) fn is_unleased(&self) -> bool {
        !self.registered
            && matches!(&self.state, GpuState::Out { reason } if reason == UNLEASED_GPU_REASON)
    }
    pub(super) fn avail_vram(&self) -> u64 {
        let raw = self
            .nvml_free
            .map_or(self.total_vram, |f| f.saturating_add(self.reclaimable));
        if self.total_vram > 0 { raw.min(self.total_vram) } else { raw }
    }
    /// What `lease` leaves a model here. Its limit holds for all that the worker has on the GPU, CUDA and its reserve too; one for the whole
    /// GPU limits nothing, and what's free lacks those already.
    fn leased_room(&self, lease: &ExternalGpuLease) -> u64 {
        let cap = lease.vram_cap_for_gpu(self.ordinal);
        let whole = self.total_vram > 0 && cap >= self.total_vram;
        if whole { self.total_vram } else { cap.saturating_sub(LEAST_VRAM_BYTES) }
    }
    pub(super) fn is_live(&self) -> bool {
        self.registered && !matches!(self.state, GpuState::Out { .. })
    }
}

fn least_width(spec: &JobSpec) -> usize {
    spec.allowed_widths.iter().copied().min().unwrap_or(1).max(1) as usize
}

/// What an idle GPU has free at least for a job to be sent there: with less, no worker has room for CUDA and its reserve.
/// A job starts with this little only where waiting would bring no more (`Core::asks`), and its worker knows what it really needs.
const LEAST_VRAM_BYTES: u64 = 512 << 20;

/// The least `spec` can start with, as far as is known.
fn least_vram(spec: &JobSpec) -> u64 {
    spec.needs_vram_bytes.unwrap_or(LEAST_VRAM_BYTES.min(spec.per_rank_vram_bytes))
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
    /// What its state took when it was last paused.
    #[serde(default)]
    pub(super) state_bytes: Option<u64>,
    #[serde(default)]
    last_step_at: Option<Tick>,
    #[serde(default)]
    join: Option<Join>,
    /// What the last join cost kept this job from another GPU, and has been lowered for it.
    #[serde(default)]
    kept_by_cost: bool,
}

/// GPUs that joined a running job, until the time that cost it is known.
#[derive(Clone, Debug, Hash, Serialize, Deserialize)]
struct Join {
    last_step_at: Tick,
    /// Whether one of them had to load the model.
    cold: bool,
    first_step_at: Option<Tick>,
}

struct PausedResume {
    state_bytes: u64,
    next_step: u32,
    total_steps: u32,
    yield_count: u32,
    last_step_ms: Option<u64>,
    last_width: u32,
    paused_at: Tick,
    grows_from: Option<(Tick, Vec<PhysicalGpuId>)>,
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
    /// What runs' files take of the computer's RAM, by the job that started each, until its folder is gone.
    #[serde(default)]
    pub(super) files: BTreeMap<JobId, u64>,
    #[serde(default)]
    files_room_bytes: u64,
    /// See `Event::HostRam`.
    #[serde(default)]
    pub(super) ram_is_gone: bool,
    pub(super) shared_slabs: BTreeMap<String, (u64, BTreeSet<JobId>)>,
    pub(super) gpu_attached_slabs: BTreeMap<PhysicalGpuId, BTreeMap<String, usize>>,
    pub(super) next_comm_id: u64,
    pub(super) next_comm_generation: u64,
    next_attempt_id: u64,
    pub(super) interactive_consecutive: usize,
    last_non_interactive_model: Option<String>,
    per_model_served: BTreeMap<String, usize>,
    /// What the last join cost a job of each model, by whether a GPU had to load it.
    #[serde(default, with = "btreemap_entries")]
    join_ms: BTreeMap<(String, bool), u64>,
    pub(super) coresident_by_gpu: BTreeMap<PhysicalGpuId, JobId>,
    /// Voluntarily suspended single-GPU parents awaiting child runs (`cr-434` Item 5).
    #[serde(default)]
    pub(super) parent_suspended: BTreeMap<JobId, SuspendedParent>,
    /// Sticky poisoned parent suspensions whose GPU faulted or parent canceled before `GpuReacquire`.
    #[serde(default)]
    pub(super) poisoned_parent_suspensions: BTreeMap<JobId, (String, String)>,
    /// When true (`--gpu-arbiter-socket`, `cr-721`), GPU dispatch requires an active
    /// [`ExternalGpuLease`] and restricts placement to its `gpu_indices` & `vram_cap_bytes`.
    #[serde(default)]
    pub(super) external_lease_required: bool,
    /// Active external GPU lease granted by the arbiter (`None` when standalone or unleased).
    #[serde(default)]
    pub(super) external_lease: Option<ExternalGpuLease>,
    /// Active lease ID currently draining via cooperative full-lease `Resize(W -> 0)` yield.
    #[serde(default)]
    pub(super) external_lease_yielding: Option<String>,
    /// The open holds (`Event::HoldOpened`), each with the GPU that the last job of its scope ended on.
    #[serde(default)]
    holds: BTreeMap<u64, (ScopeId, Option<PhysicalGpuId>)>,
    /// Container-local GPU ordinals currently draining for a partial external arbiter `Yield`.
    /// Excluded from placement until committed via `ExternalLeasePartialReleased`.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub(super) external_lease_yielding_gpus: BTreeSet<u32>,
}

/// Parameters derived by `Core` for the next `ClientMsg::AcquireLease` request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ExternalLeaseRequestSpec {
    pub(super) job_id: JobId,
    pub(super) min_vram_bytes: u64,
    pub(super) ideal_vram_bytes: u64,
    pub(super) min_gpus: u32,
    pub(super) ideal_gpus: u32,
    pub(super) priority: Priority,
}

/// Deterministic planning outcome for a partial external arbiter `ServerMsg::Yield`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum PartialYieldPlan {
    /// No active lease matched or none of the requested GPUs are held on it.
    NotActive,
    /// No valid non-zero width remains (e.g. `1 -> 0`, or running job cannot resize) -> fall back
    /// cleanly to full-lease `Released`.
    FullRelease,
    /// Cooperative partial shrink off `draining_ordinals` (which includes any extra GPUs dropped
    /// to land on a valid discrete Ulysses width, e.g. `[2, 3]` for `4 -> 2`).
    Partial { draining_ordinals: Vec<u32> },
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
    /// True when `gpu` is cleanly unleased under `--gpu-arbiter-socket` (no live/booting worker,
    /// not faulted).
    pub fn is_gpu_unleased(&self, gpu: &PhysicalGpuId) -> bool {
        self.external_lease_required
            && self
                .gpus
                .get(gpu)
                .is_some_and(|r| r.is_unleased() && !r.gpu_faulted && !self.gpu_actively_leased(r.ordinal))
    }
    /// True when `ordinal` is permitted to run or auto-respawn a permanent GPU worker: always true
    /// without an external arbiter, and true under `--gpu-arbiter-socket` strictly while an active
    /// non-yielding external lease includes `ordinal` (and `ordinal` is not draining for a partial
    /// yield).
    pub(super) fn gpu_actively_leased(&self, ordinal: u32) -> bool {
        !self.external_lease_required
            || (self.external_lease_yielding.is_none()
                && !self.external_lease_yielding_gpus.contains(&ordinal)
                && self
                    .external_lease
                    .as_ref()
                    .is_some_and(|l| l.gpu_indices.contains(&ordinal)))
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
    /// It's paused and has no GPU to go on with. A gang that changes its size has the new one's already.
    pub(super) fn paused_without_gpus(&self, job_id: JobId) -> bool {
        self.paused.contains_key(&job_id) && self.waiting_comm_key(job_id).is_none()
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
    pub(super) fn has_waiting_work(&self) -> bool {
        !self.queued.is_empty() || !self.paused.is_empty()
    }
    pub(super) fn has_active_or_waiting_work(&self) -> bool {
        !self.running.is_empty() || !self.queued.is_empty() || !self.paused.is_empty()
    }
    /// Whether a job that waits may get a GPU as far as the lease goes. While the lease is given back, a running job and those it has
    /// called still end under it: a parent that lent its GPU can't pause, and would wait for its call forever. Nothing else starts.
    /// A running parent isn't asked to pause again once it has its GPU back, as its next wait for a call would be refused.
    fn lease_lets(&self, spec: &JobSpec) -> bool {
        !self.external_lease_required
            || self.external_lease.is_some() && (self.external_lease_yielding.is_none() || self.called_by_running(spec))
    }
    fn lease_lets_waiting(&self, job_id: JobId) -> bool {
        !self.external_lease_required || self.waiting_spec(job_id).is_some_and(|spec| self.lease_lets(spec))
    }
    /// Whether a running job waits for `spec`, directly or through one that waits itself.
    fn called_by_running(&self, spec: &JobSpec) -> bool {
        let (mut seen, mut caller) = (BTreeSet::new(), spec.caller_id);
        while let Some(id) = caller.filter(|id| seen.insert(*id)) {
            if self.running.contains_key(&id) {
                return true;
            }
            caller = self.waiting_spec(id).and_then(|spec| spec.caller_id);
        }
        false
    }
    /// What of `has` on `gpu` the lease leaves a job. Its limit holds for the whole worker, so what a parked parent can't give up counts too.
    fn lease_room(&self, gpu: &PhysicalGpuId, r: &GpuRecord, has: u64) -> u64 {
        let Some(lease) = &self.external_lease else { return has };
        if !lease.gpu_indices.contains(&r.ordinal)
            || self.external_lease_yielding_gpus.contains(&r.ordinal)
        {
            return 0;
        }
        let kept = if self.has_suspended_parent_on_gpu(gpu) { r.pinned } else { 0 };
        has.min(r.leased_room(lease).saturating_sub(kept))
    }
    /// What the lease leaves on each of its non-draining GPUs. One that's out of service counts, as it may come back: the lease is as large as before.
    fn lease_rooms(&self, lease: &ExternalGpuLease) -> Vec<u64> {
        self.gpus
            .values()
            .filter(|r| {
                lease.gpu_indices.contains(&r.ordinal)
                    && !self.external_lease_yielding_gpus.contains(&r.ordinal)
            })
            .map(|r| r.leased_room(lease))
            .collect()
    }
    fn lease_has_gpus(&self, gpus: &[PhysicalGpuId]) -> bool {
        self.external_lease.as_ref().is_none_or(|lease| {
            gpus.iter().all(|gpu| {
                self.gpus.get(gpu).is_some_and(|r| {
                    lease.gpu_indices.contains(&r.ordinal)
                        && !self.external_lease_yielding_gpus.contains(&r.ordinal)
                })
            })
        })
    }
    /// Check whether `lease` names faulted or unknown GPUs leaving fewer healthy GPUs than any
    /// waiting job requires. GPUs whose worker spawn is underway or has a transient backoff retry
    /// planned/pending (`retrying_or_spawning`) are excluded so first-start retries complete
    /// cleanly under the active lease. Returns `Some(reason)` when the lease cannot run any
    /// waiting job because of permanently faulted/unusable GPUs in `lease.gpu_indices`.
    fn grant_lacks_healthy_gpus_for_waiting(
        &self,
        lease: &ExternalGpuLease,
        retrying_or_spawning: &BTreeSet<PhysicalGpuId>,
    ) -> Option<String> {
        if !self.has_waiting_work() {
            return None;
        }
        let mut healthy_rooms = Vec::new();
        let mut faulted_notes = Vec::new();
        for &ord in &lease.gpu_indices {
            match self.gpus.iter().find(|(_, r)| r.ordinal == ord) {
                Some((gpu_id, r)) if !r.gpu_faulted || retrying_or_spawning.contains(gpu_id) => {
                    healthy_rooms.push(r.leased_room(lease));
                }
                Some((_, r)) => {
                    let why = match &r.state {
                        GpuState::Out { reason } if !reason.is_empty() => reason.as_str(),
                        _ => "faulted",
                    };
                    faulted_notes.push(format!("GPU {ord} ({why})"));
                }
                None => faulted_notes.push(format!("GPU {ord} (unknown)")),
            }
        }
        if faulted_notes.is_empty() {
            return None;
        }
        let mut waiting = self
            .queued
            .values()
            .map(|e| &e.spec)
            .chain(self.paused.values().map(|p| &p.spec));
        let any_fits = waiting.any(|spec| {
            healthy_rooms
                .iter()
                .filter(|&&room| least_vram(spec) <= room)
                .count()
                >= least_width(spec)
        });
        (!any_fits).then(|| {
            format!(
                "granted GPU lease {} lacks enough healthy GPUs for waiting work ({})",
                lease.lease_id,
                faulted_notes.join(", ")
            )
        })
    }

    /// Whether the currently held external lease names faulted/broken GPUs leaving too few
    /// healthy GPUs for any waiting job (so the lease must be released and the run failed
    /// cleanly rather than waiting forever). Excludes GPUs in `retrying_or_spawning`.
    pub(super) fn held_external_lease_faulted_for_waiting(
        &self,
        retrying_or_spawning: &BTreeSet<PhysicalGpuId>,
    ) -> Option<String> {
        let lease = self.external_lease.as_ref().filter(|_| {
            self.external_lease_yielding.is_none()
                && self.external_lease_yielding_gpus.is_empty()
                && self.running.is_empty()
                && self.has_waiting_work()
        })?;
        self.grant_lacks_healthy_gpus_for_waiting(lease, retrying_or_spawning)
    }

    /// Highest-priority waiting (paused or queued) job spec using the same deterministic ordering
    /// as [`Self::external_lease_request_spec`].
    fn best_waiting_spec(&self) -> Option<&JobSpec> {
        self.paused
            .values()
            .map(|p| (&p.spec, true))
            .chain(self.queued.values().map(|e| (&e.spec, false)))
            .max_by(|(sa, pa), (sb, pb)| {
                sa.priority
                    .cmp(&sb.priority)
                    .then_with(|| pa.cmp(pb))
                    .then_with(|| sb.enqueued_at.cmp(&sa.enqueued_at))
                    .then_with(|| sb.id.cmp(&sa.id))
            })
            .map(|(s, _)| s)
    }

    /// Best usable gang width `>= 1` for `spec` on the container's currently live, lazily
    /// spawning, or healthy unleased GPUs, respecting discrete `effective_widths`, topology
    /// islands, host RAM budget, and the interconnect's minimum token threshold
    /// (`min_tokens_for_width`).
    fn desired_ideal_gpus(&self, spec: &JobSpec) -> usize {
        let need_vram = least_vram(spec);
        let live_capable: BTreeSet<PhysicalGpuId> = self
            .gpus
            .iter()
            .filter(|(_, r)| {
                (r.is_live()
                    || (self.external_lease_required
                        && !r.gpu_faulted
                        && (r.is_unleased() || r.spawning)))
                    && (r.total_vram == 0 || r.total_vram >= need_vram)
            })
            .map(|(g, _)| g.clone())
            .collect();
        if live_capable.is_empty() {
            return 1;
        }
        let live_vec: Vec<PhysicalGpuId> = live_capable.iter().cloned().collect();
        let ic = self.topology.to_interconnect_class();
        self.effective_widths(spec)
            .into_iter()
            .filter(|&w| {
                let wu = w as usize;
                wu >= 1
                    && wu <= live_capable.len()
                    && self.has_gang_subset_in(wu, &live_capable)
                    && self.host_ram_fits_on_gpus(spec, &live_vec, wu)
                    && (wu == 1
                        || spec.explicit_width
                        || spec.workload_tokens == 0
                        || spec.workload_tokens
                            >= api::estimate::min_tokens_for_width(ic, w, 0, 0))
            })
            .max()
            .unwrap_or(1) as usize
    }

    /// True when an active non-yielding external lease still has lazily-spawning (non-faulted)
    /// GPU worker(s) whose registration would allow `spec` to run/expand at a strictly wider
    /// valid width than `current_width`. Respects per-GPU `leased_room`, GPU availability
    /// (idle/draining, or already running `spec.id` when expanding), discrete `effective_widths`,
    /// topology islands (`has_gang_subset_in`), host RAM budget, and `min_tokens_for_width`.
    fn external_lease_awaiting_spawning_gpus(&self, spec: &JobSpec, current_width: usize) -> bool {
        if !self.external_lease_required
            || self.external_lease_yielding.is_some()
            || !self.external_lease_yielding_gpus.is_empty()
        {
            return false;
        }
        let Some(lease) = self.external_lease.as_ref() else {
            return false;
        };
        let need_vram = least_vram(spec);
        let mut potential_gpus = BTreeSet::new();
        let mut has_spawning = false;
        for (gpu_id, r) in &self.gpus {
            if !lease.gpu_indices.contains(&r.ordinal)
                || self.external_lease_yielding_gpus.contains(&r.ordinal)
            {
                continue;
            }
            if self.lease_room(gpu_id, r, r.leased_room(lease)) < need_vram {
                continue;
            }
            if r.spawning && !r.gpu_faulted && !r.registered {
                potential_gpus.insert(gpu_id.clone());
                has_spawning = true;
            } else if r.is_live() && !self.aborting_init_gpus.contains_key(gpu_id) {
                let available = match r.state {
                    GpuState::Healthy { .. } | GpuState::DrainingForGang { .. } => true,
                    GpuState::Busy { job_id, .. } => job_id == spec.id,
                    GpuState::Out { .. } => false,
                };
                if available {
                    potential_gpus.insert(gpu_id.clone());
                }
            }
        }
        if !has_spawning || potential_gpus.len() <= current_width {
            return false;
        }
        let potential_vec: Vec<PhysicalGpuId> = potential_gpus.iter().cloned().collect();
        let ic = self.topology.to_interconnect_class();
        self.effective_widths(spec).into_iter().any(|w| {
            let wu = w as usize;
            wu > current_width
                && wu <= potential_gpus.len()
                && self.has_gang_subset_in(wu, &potential_gpus)
                && self.host_ram_fits_on_gpus(spec, &potential_vec, wu)
                && (wu == 1
                    || spec.explicit_width
                    || spec.workload_tokens == 0
                    || spec.workload_tokens >= api::estimate::min_tokens_for_width(ic, w, 0, 0))
        })
    }

    /// Whether a narrow idle external lease (e.g. a 1-GPU lease acquired for a single-GPU job)
    /// should be upgraded before dispatching a waiting multi-GPU job whose `desired_ideal_gpus`
    /// exceeds both the currently held GPU count and the `requested_ideal_gpus` originally asked
    /// of the arbiter.
    ///
    /// Anti-thrash invariant: if the arbiter already granted a partial width for an `AcquireLease`
    /// with `ideal_gpus >= desired`, `lease.requested_ideal_gpus >= desired` returns `false`, so
    /// the job dispatches immediately on the granted subset and waits for `ExpandAvailable`.
    pub(super) fn held_external_lease_wants_width_upgrade_for_waiting(&self) -> bool {
        let Some(lease) = self.external_lease.as_ref().filter(|_| {
            self.external_lease_required
                && self.external_lease_yielding.is_none()
                && self.external_lease_yielding_gpus.is_empty()
                && self.running.is_empty()
                && self.has_waiting_work()
        }) else {
            return false;
        };
        if lease.requested_ideal_gpus == 0 {
            return false;
        }
        let Some(best) = self.best_waiting_spec() else {
            return false;
        };
        let desired = self.desired_ideal_gpus(best);
        desired > lease.gpu_indices.len() && (lease.requested_ideal_gpus as usize) < desired
    }

    /// Whether a lease is held, nothing runs, and it's too small for every job that waits.
    /// Leases referencing unknown GPU ordinals are handled by
    /// [`Self::held_external_lease_faulted_for_waiting`] rather than misreported as undersized.
    pub(super) fn held_external_lease_insufficient_for_waiting(&self) -> bool {
        let Some(lease) = self.external_lease.as_ref().filter(|_| {
            self.external_lease_yielding.is_none()
                && self.external_lease_yielding_gpus.is_empty()
                && self.running.is_empty()
                && self.has_waiting_work()
        }) else {
            return false;
        };
        let rooms = self.lease_rooms(lease);
        if rooms.len() != lease.gpu_indices.len() {
            return false;
        }
        let mut waiting = self.queued.values().map(|e| &e.spec).chain(self.paused.values().map(|p| &p.spec));
        !waiting.any(|spec| rooms.iter().filter(|&&room| least_vram(spec) <= room).count() >= least_width(spec))
    }

    /// Pick a topology-valid subset of `target_width` GPUs from `candidates` (preserving order so
    /// rank 0 remains sticky whenever possible).
    fn pick_topology_subset_preserving_order(
        &self,
        candidates: &[PhysicalGpuId],
        target_width: usize,
    ) -> Option<Vec<PhysicalGpuId>> {
        if target_width == 0 || candidates.len() < target_width {
            return None;
        }
        if target_width == 1 {
            return Some(vec![candidates[0].clone()]);
        }
        let cand_set: BTreeSet<PhysicalGpuId> = candidates.iter().cloned().collect();
        if !self.has_gang_subset_in(target_width, &cand_set) {
            return None;
        }
        match &self.topology {
            PairwiseTopology::SingleGpu | PairwiseTopology::PcieOnly | PairwiseTopology::NvSwitchFull => {
                Some(candidates.iter().take(target_width).cloned().collect())
            }
            PairwiseTopology::NvLinkIslands { islands } => {
                // Prefer an island containing rank 0 (`candidates[0]`) with >= `target_width` members.
                let rank0 = &candidates[0];
                let mut best: Option<(bool, Vec<PhysicalGpuId>)> = None;
                for island in islands {
                    let members: Vec<PhysicalGpuId> = candidates
                        .iter()
                        .filter(|g| island.contains(g))
                        .take(target_width)
                        .cloned()
                        .collect();
                    if members.len() == target_width {
                        let has_r0 = members.contains(rank0);
                        if has_r0 {
                            return Some(members);
                        }
                        if best.is_none() {
                            best = Some((false, members));
                        }
                    }
                }
                best.map(|(_, m)| m)
                    .or_else(|| Some(candidates.iter().take(target_width).cloned().collect()))
            }
        }
    }

    /// Plan a cooperative partial external arbiter yield.
    ///
    /// Computes the exact set of GPUs to drain (including extra GPUs dropped so impacted multi-GPU
    /// jobs land on a valid discrete Ulysses width, e.g. `[0, 1, 2, 3]` + `Yield([3])` -> shrink
    /// to `[0, 1]`, draining `[2, 3]`), or returns [`PartialYieldPlan::FullRelease`] when no valid
    /// non-zero width remains or an impacted solo job cannot resize.
    pub(super) fn plan_partial_yield(
        &self,
        lease_id: &str,
        requested_ordinals: &[u32],
    ) -> PartialYieldPlan {
        let Some(lease) = self
            .external_lease
            .as_ref()
            .filter(|l| l.lease_id == lease_id && self.external_lease_yielding.is_none())
        else {
            return PartialYieldPlan::NotActive;
        };
        let requested: BTreeSet<u32> = requested_ordinals
            .iter()
            .copied()
            .filter(|ord| {
                lease.gpu_indices.contains(ord) && !self.external_lease_yielding_gpus.contains(ord)
            })
            .collect();
        if requested.is_empty() {
            return PartialYieldPlan::NotActive;
        }
        let remaining_ordinals: BTreeSet<u32> = lease
            .gpu_indices
            .iter()
            .copied()
            .filter(|ord| !requested.contains(ord) && !self.external_lease_yielding_gpus.contains(ord))
            .collect();
        if remaining_ordinals.is_empty() {
            return PartialYieldPlan::FullRelease;
        }

        let mut draining = requested.clone();
        let mut impacted = Vec::new();
        let mut unaffected_count = 0usize;
        for (&jid, run) in &self.running {
            let touches_requested = run.gang_gpus.iter().any(|g| {
                self.gpus
                    .get(g)
                    .is_some_and(|r| requested.contains(&r.ordinal))
            });
            if touches_requested {
                impacted.push((jid, run));
            } else {
                unaffected_count += 1;
            }
        }

        for (jid, run) in impacted {
            if !self.running_job_is_yieldable_structurally(jid, run) {
                if unaffected_count == 0 {
                    return PartialYieldPlan::FullRelease;
                }
                continue;
            }
            let surviving_gpus: Vec<PhysicalGpuId> = run
                .gang_gpus
                .iter()
                .filter(|g| {
                    self.gpus
                        .get(*g)
                        .is_some_and(|r| remaining_ordinals.contains(&r.ordinal))
                })
                .cloned()
                .collect();
            let surviving_set: BTreeSet<PhysicalGpuId> = surviving_gpus.iter().cloned().collect();
            let target_w = self
                .effective_widths(&run.spec)
                .into_iter()
                .filter(|&w| {
                    w >= 1
                        && (w as usize) <= surviving_gpus.len()
                        && self.has_gang_subset_in(w as usize, &surviving_set)
                })
                .max();
            match target_w.and_then(|w| {
                self.pick_topology_subset_preserving_order(&surviving_gpus, w as usize)
            }) {
                Some(kept_gpus) => {
                    let kept_set: BTreeSet<&PhysicalGpuId> = kept_gpus.iter().collect();
                    for g in &run.gang_gpus {
                        if !kept_set.contains(g) {
                            if let Some(r) = self.gpus.get(g) {
                                draining.insert(r.ordinal);
                            }
                        }
                    }
                }
                None => {
                    // Before escalating to FullRelease, check whether `remaining_ordinals` as a
                    // whole (e.g. an idle sibling GPU in the lease) can still satisfy a valid
                    // width for this job with sufficient `leased_room` so it can pause and resume
                    // on surviving sibling GPU(s) instead of throwing away the whole lease.
                    let need_vram = least_vram(&run.spec);
                    let rem_capable: BTreeSet<PhysicalGpuId> = self
                        .gpus
                        .iter()
                        .filter(|(_, r)| {
                            remaining_ordinals.contains(&r.ordinal)
                                && !r.gpu_faulted
                                && r.leased_room(lease) >= need_vram
                        })
                        .map(|(g, _)| g.clone())
                        .collect();
                    let rem_vec: Vec<PhysicalGpuId> = rem_capable.iter().cloned().collect();
                    let fits_remaining = self.effective_widths(&run.spec).into_iter().any(|w| {
                        let wu = w as usize;
                        wu >= 1
                            && wu <= rem_capable.len()
                            && self.has_gang_subset_in(wu, &rem_capable)
                            && self.host_ram_fits_on_gpus(&run.spec, &rem_vec, wu)
                    });
                    if !fits_remaining && unaffected_count == 0 {
                        return PartialYieldPlan::FullRelease;
                    }
                }
            }
        }

        let left_after: usize = lease
            .gpu_indices
            .iter()
            .filter(|ord| !draining.contains(ord) && !self.external_lease_yielding_gpus.contains(ord))
            .count();
        if left_after == 0 {
            return PartialYieldPlan::FullRelease;
        }
        PartialYieldPlan::Partial {
            draining_ordinals: draining.into_iter().collect(),
        }
    }

    /// True iff no running job, suspended parent, pending comm bootstrap, or live/aborting NCCL
    /// communicator remains before a full external lease release or idle VRAM release.
    pub(super) fn is_drained_for_full_external_release(&self) -> bool {
        self.running.is_empty()
            && self.parent_suspended.is_empty()
            && self.pending_comm_inits.is_empty()
            && self.comms.is_empty()
    }

    /// True iff no running job, suspended parent, pending comm bootstrap, or live/aborting NCCL
    /// communicator holds any GPU whose ordinal is in `ordinals`.
    pub(super) fn are_ordinals_drained_for_partial_release(&self, ordinals: &[u32]) -> bool {
        let target: BTreeSet<u32> = ordinals.iter().copied().collect();
        let touches = |gpu: &PhysicalGpuId| {
            self.gpus
                .get(gpu)
                .is_some_and(|r| target.contains(&r.ordinal))
        };
        if self
            .running
            .values()
            .any(|run| run.gang_gpus.iter().any(&touches))
        {
            return false;
        }
        if self
            .parent_suspended
            .values()
            .any(|sp| touches(&sp.gpu))
        {
            return false;
        }
        if self
            .pending_comm_inits
            .iter()
            .any(|p| p.key.0.iter().any(&touches))
        {
            return false;
        }
        if self.comms.keys().any(|k| k.0.iter().any(&touches)) {
            return false;
        }
        true
    }

    /// Abort idle/obsolete NCCL communicators during full or partial external arbiter yields so
    /// their communicator VRAM is released before `Release`/`Released` or `PartialReleased` is
    /// sent.
    ///
    /// - Full external yield (`self.external_lease_yielding.is_some()`): once `self.running` is
    ///   empty (so no running parent can still call a multi-GPU child under `lease_lets_waiting`),
    ///   tears down all remaining pending/in-flight/`Ready` communicators unconditionally.
    /// - Partial external yield (`!self.external_lease_yielding_gpus.is_empty()`): aborts idle
    ///   `Ready` communicators spanning any draining GPU.
    fn abort_idle_comms_for_external_yield(&mut self, at: Tick, cmds: &mut Vec<Command>) {
        if self.external_lease_yielding.is_some() {
            if !self.running.is_empty() {
                return;
            }
            for p in std::mem::take(&mut self.pending_comm_inits) {
                self.release_paused_comm_wait(at, p.job_id, cmds);
            }
            let to_teardown: Vec<(CommKey, CommState)> = self
                .comms
                .iter()
                .filter(|(_, st)| !matches!(st, CommState::Aborting { .. }))
                .map(|(k, st)| (k.clone(), st.clone()))
                .collect();
            for (key, st) in to_teardown {
                if self.active_comm_init.as_ref() == Some(&key) {
                    self.active_comm_init = None;
                }
                match st {
                    CommState::Minting { waiting_jobs, .. } => {
                        self.comms.remove(&key);
                        self.comm_last_used.remove(&key);
                        for jid in waiting_jobs {
                            self.release_paused_comm_wait(at, jid, cmds);
                        }
                    }
                    CommState::Initializing {
                        comm_id,
                        comm_generation,
                        waiting_jobs,
                        ..
                    } => {
                        for jid in waiting_jobs {
                            self.release_paused_comm_wait(at, jid, cmds);
                        }
                        self.abort_comm_peers(
                            &key,
                            comm_id,
                            comm_generation,
                            None,
                            "external_arbiter_yield",
                            cmds,
                        );
                    }
                    CommState::Ready {
                        comm_id,
                        comm_generation,
                        ..
                    } => {
                        self.abort_comm_peers(
                            &key,
                            comm_id,
                            comm_generation,
                            None,
                            "external_arbiter_yield",
                            cmds,
                        );
                    }
                    CommState::Aborting { .. } => {}
                }
            }
            return;
        }
        if self.external_lease_yielding_gpus.is_empty() {
            return;
        }
        let yielding_gpus: BTreeSet<PhysicalGpuId> = self
            .gpus
            .iter()
            .filter(|(_, r)| self.external_lease_yielding_gpus.contains(&r.ordinal))
            .map(|(g, _)| g.clone())
            .collect();
        let stale_comms: Vec<(CommKey, u64, u64)> = self
            .comms
            .iter()
            .filter_map(|(k, st)| match *st {
                CommState::Ready {
                    comm_id,
                    comm_generation,
                    ..
                } if k.0.iter().any(|g| yielding_gpus.contains(g))
                    && !self.comm_is_in_use(k, comm_id, comm_generation) =>
                {
                    Some((k.clone(), comm_id, comm_generation))
                }
                _ => None,
            })
            .collect();
        for (key, cid, cgen) in stale_comms {
            self.abort_comm_peers(
                &key,
                cid,
                cgen,
                None,
                "external_arbiter_partial_yield",
                cmds,
            );
        }
    }

    /// Sum (`saturating_add`) of `CommState::Ready` VRAM bytes spanning `gpu`, optionally
    /// excluding one specific `(key, comm_id, comm_generation)` communicator.
    fn ready_nccl_comm_bytes(
        &self,
        gpu: &PhysicalGpuId,
        exclude: Option<(&CommKey, u64, u64)>,
    ) -> u64 {
        self.comms
            .iter()
            .filter(|(k, _)| k.0.contains(gpu))
            .filter_map(|(k, st)| match *st {
                CommState::Ready {
                    comm_id,
                    comm_generation,
                    comm_vram_bytes,
                } if exclude != Some((k, comm_id, comm_generation)) => Some(comm_vram_bytes),
                _ => None,
            })
            .fold(0u64, u64::saturating_add)
    }

    /// Recompute `GpuRecord.nccl_comm` on `gpu` from remaining `CommState::Ready` communicators.
    fn recount_gpu_nccl_comm(
        &mut self,
        gpu: &PhysicalGpuId,
        exclude: Option<(&CommKey, u64, u64)>,
    ) {
        let total = self.ready_nccl_comm_bytes(gpu, exclude);
        if let Some(r) = self.gpus.get_mut(gpu) {
            r.nccl_comm = total;
        }
    }

    /// Compute the [`ExternalLeaseRequestSpec`] for the highest-priority waiting (paused or queued)
    /// job when requesting a lease from an external GPU arbiter.
    ///
    /// - Both `min_vram_bytes` and `ideal_vram_bytes` include what the worker takes for itself
    ///   (`LEAST_VRAM_BYTES`) so granting `min_vram_bytes` yields enough
    ///   [`GpuRecord::leased_room`] to dispatch.
    /// - Reports elastic width range `min_gpus..=ideal_gpus` from `effective_widths`.
    /// - Because this client advertises `supports_vram_shrink: true`, does not artificially clamp
    ///   `ideal_vram_bytes` down to `Welcome.vram_share_bytes` (only caps at physical GPU total),
    ///   allowing solo tenants to burst to full resident speed and cooperatively shrink live via
    ///   `ServerMsg::ShrinkVram` when neighbors arrive while keeping `min_vram_bytes` at its
    ///   streaming floor.
    pub(super) fn external_lease_request_spec(&self) -> Option<ExternalLeaseRequestSpec> {
        let best = self.best_waiting_spec()?;
        let min_vram = best.needs_vram_bytes.unwrap_or(best.per_rank_vram_bytes);
        let base_ideal = best
            .effective_concurrent_vram_bytes()
            .max(best.bound_slots_vram_bytes)
            .max(min_vram);
        let widths = self.effective_widths(best);
        let min_gpus = widths.iter().copied().min().unwrap_or(1).max(1);
        let ideal_gpus = (self.desired_ideal_gpus(best) as u32).max(min_gpus);
        let largest = self
            .gpus
            .values()
            .map(|r| if r.total_vram > 0 { r.total_vram } else { u64::MAX })
            .max()
            .unwrap_or(u64::MAX);
        let with_worker = |needs: u64| needs.saturating_add(LEAST_VRAM_BYTES).min(largest.max(needs));
        let min_vram_bytes = with_worker(min_vram);
        let ideal_vram_bytes = base_ideal
            .saturating_add(LEAST_VRAM_BYTES)
            .min(largest)
            .max(min_vram_bytes);
        Some(ExternalLeaseRequestSpec {
            job_id: best.id,
            min_vram_bytes,
            ideal_vram_bytes,
            min_gpus,
            ideal_gpus,
            priority: best.priority,
        })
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
                    state_bytes: p.state_bytes,
                    next_step: p.next_step,
                    total_steps: p.total_steps,
                    yield_count: p.yield_count,
                    last_step_ms: p.last_step_ms,
                    last_width: p.last_width,
                    paused_at: p.paused_at,
                    grows_from: p.grows_from,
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
        for (jid, paused) in &self.paused {
            if Some(*jid) != exclude_job {
                total = total.saturating_add(paused.state_bytes);
            }
        }
        for (g, r) in &self.gpus {
            let idle_reclaimable = reset_idle_gpus.contains(g)
                && !self.has_suspended_parent_on_gpu(g)
                && matches!(r.state, GpuState::Healthy { .. } | GpuState::DrainingForGang { .. });
            if r.is_live() && r.nvml_free.is_some() && !active_gpus.contains(g) && !idle_reclaimable {
                total = total.saturating_add(r.host_used);
            }
        }
        total
            .saturating_add(self.files_excluding(exclude_job))
            .saturating_add(
                self.shared_slabs
                    .values()
                    .map(|(b, _)| *b)
                    .fold(0u64, u64::saturating_add),
            )
    }

    fn files_excluding(&self, job: Option<JobId>) -> u64 {
        self.files.iter().filter(|(id, _)| Some(**id) != job).map(|(_, bytes)| *bytes).fold(0, u64::saturating_add)
    }

    /// Whether the files of a run without a GPU fit beside everything that is in the computer's RAM now, but for what the workers of
    /// the idle GPUs `without` hold.
    pub(super) fn files_fit(&self, bytes: u64, without: &[PhysicalGpuId]) -> bool {
        self.files_excluding(None).saturating_add(bytes) <= self.files_room_bytes
            && (self.host_budget_limit_bytes == 0 || self.committed_host_ram_excluding(None, without).saturating_add(bytes) <= self.host_budget_limit_bytes)
    }

    /// The idle GPUs, of which a waiting job gets the first: it takes over what their workers hold in the computer's RAM.
    fn idle_by_ram(&self) -> Vec<PhysicalGpuId> {
        let mut idle: Vec<_> = self.gpus.iter().filter(|(_, r)| r.registered && matches!(r.state, GpuState::Healthy { .. })).collect();
        idle.sort_by_key(|(_, r)| std::cmp::Reverse(r.host_used));
        idle.into_iter().map(|(gpu, _)| gpu.clone()).collect()
    }

    /// The waiting jobs, paused ones too, that the idle GPUs have too little of the computer's RAM for while files are kept in it,
    /// each with its least number of GPUs.
    fn short_specs(&self, idle: &[PhysicalGpuId]) -> Vec<(&JobSpec, usize)> {
        let waiting = self.queued.values().map(|e| &e.spec).chain(self.paused.values().map(|p| &p.spec));
        waiting
            .filter(|spec| spec.files_bytes > 0 || !self.files.is_empty())
            .map(|spec| (spec, self.effective_widths(spec).into_iter().min().unwrap_or(1) as usize))
            .filter(|&(spec, width)| idle.get(..width).is_some_and(|gpus| !self.host_ram_fits_on_gpus(spec, gpus, width)))
            .collect()
    }

    pub(super) fn kept_off_idle_gpus(&self) -> BTreeSet<JobId> {
        self.short_specs(&self.idle_by_ram()).into_iter().map(|(spec, _)| spec.id).collect()
    }

    /// The idle GPUs whose workers make room in the computer's RAM if they let go of what they hold there: for one of `files`, of runs
    /// without a GPU, or for a job that is `kept_off_idle_gpus`, but for the GPUs it would get itself. None if it still wouldn't fit.
    pub(super) fn idle_that_make_room(&self, files: &[u64]) -> BTreeSet<PhysicalGpuId> {
        let idle = self.idle_by_ram();
        if files.iter().any(|&bytes| self.files_fit(bytes, &idle)) {
            return idle.into_iter().collect();
        }
        let short = self.short_specs(&idle).into_iter().filter(|&(spec, width)| self.host_ram_fits_on_gpus(spec, &idle, width));
        short.flat_map(|(_, width)| idle[width..].iter().cloned()).collect()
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

    /// Which waiting jobs get the GPU of which running one before that ends: `(waiting, running)`.
    pub(super) fn pauses(&self) -> BTreeSet<(JobId, JobId)> {
        let waiting = self.queued.values().map(|e| e.spec.priority).chain(self.paused.values().map(|p| p.spec.priority));
        let running = self.running.values().map(|run| run.spec.priority);
        if waiting.max().zip(running.min()).is_none_or(|(waiting, running)| waiting <= running) {
            return BTreeSet::new();
        }
        let (gpus, jobs, ctx) = self.picture();
        super::allocate::pauses(&gpus, &jobs, &ctx)
    }

    /// Authoritative per-GPU residency & yield-ETA overlays for Calcifer quoting and status frames.
    pub fn gpu_status_overlays(&self) -> BTreeMap<PhysicalGpuId, GpuStatusOverlay> {
        self.gpus
            .iter()
            .map(|(gpu, r)| {
                let tier2_yield_eta_ms = match &r.state {
                    GpuState::Busy { job_id, phase, yielding: false, .. }
                        if !phase.is_peak() =>
                    {
                        self.running.get(job_id).and_then(|run| {
                            if run.spec.priority == Priority::Interactive
                                || !self.running_job_is_yieldable_structurally(*job_id, run)
                            {
                                return None;
                            }
                            let runnable = self.running_to_runnable(*job_id, run);
                            super::allocate::worth_pausing(&runnable).then(|| r.last_step_ms.unwrap_or(DEFAULT_YIELD_ETA_MS))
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
                        others_told: false,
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
            Event::BootTopology {
                gpus,
                topology,
                host_budget_limit_bytes,
                external_lease_required,
            } => {
                *self = Self {
                    topology,
                    host_budget_limit_bytes,
                    external_lease_required,
                    ..Self::default()
                };
                for info in gpus {
                    if external_lease_required {
                        self.gpus
                            .insert(info.gpu.clone(), GpuRecord::unleased_from_info(&info));
                    } else {
                        self.gpus.insert(info.gpu.clone(), GpuRecord::from_info(&info));
                        cmds.push(Command::SpawnWorker {
                            gpu: info.gpu,
                            next_incarnation: 1,
                        });
                    }
                }
            }
            Event::WorkerRegistered { gpu, worker_incarnation, step_yield, nccl_version } => {
                let standalone_jid = self.standalone_job_on_gpu(&gpu);
                if let Some(r) = self
                    .gpus
                    .get_mut(&gpu)
                    .filter(|r| !r.is_unleased() && worker_incarnation >= r.incarnation)
                {
                    if worker_incarnation > r.incarnation {
                        (r.worker_reported, r.others) = (false, None);
                    }
                    (r.incarnation, r.registered, r.spawning, r.step_yield, r.nccl_version) =
                        (worker_incarnation, true, false, step_yield, nccl_version);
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
                    self.pump(at, &mut cmds);
                }
            }
            Event::WorkerLlmConcurrency { gpu, worker_incarnation, enabled } => {
                if let Some(r) = self
                    .gpus
                    .get_mut(&gpu)
                    .filter(|r| !r.is_unleased() && r.registered && r.incarnation == worker_incarnation)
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
                let actively_leased = self
                    .gpus
                    .get(&gpu)
                    .is_some_and(|r| self.gpu_actively_leased(r.ordinal));
                if let Some(r) = self.gpus.get_mut(&gpu) {
                    let was_faulted = r.gpu_faulted;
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
                        if self.external_lease_required && !actively_leased {
                            r.spawning = false;
                            r.state = GpuState::Out {
                                reason: UNLEASED_GPU_REASON.into(),
                            };
                        } else if was_faulted {
                            if !r.spawning {
                                r.incarnation = r.incarnation.saturating_add(1);
                                r.spawning = true;
                                cmds.push(Command::SpawnWorker {
                                    gpu: gpu.clone(),
                                    next_incarnation: r.incarnation,
                                });
                            }
                            r.state = GpuState::Out { reason: "spawning".into() };
                        }
                    }
                }
            }
            Event::ResidencyReport { gpu, worker_incarnation, residency } => {
                if let Some(r) = self
                    .gpus
                    .get_mut(&gpu)
                    .filter(|r| !r.is_unleased() && r.incarnation == worker_incarnation)
                {
                    (r.worker_reported, r.others) = (true, None);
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
                    self.pump(at, &mut cmds);
                }
            }
            Event::NvmlFreeUpdated { gpu, worker_incarnation, nvml_free_bytes, others_bytes, clear_reclaimable } => {
                if let Some(r) = self
                    .gpus
                    .get_mut(&gpu)
                    .filter(|r| !r.is_unleased() && r.incarnation == worker_incarnation)
                {
                    if let Some(free) = nvml_free_bytes {
                        (r.nvml_free, r.others) = (Some(free), others_bytes);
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
                    .filter(|r| !r.is_unleased() && r.incarnation == worker_incarnation)
                {
                    r.warm_models = warm_models.into_iter().filter(|m| !m.is_empty()).collect();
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
                                .saturating_add(spec.files_bytes)
                                <= self.host_budget_limit_bytes
                        });
                        if !widths.is_empty() && !fits_host_budget {
                            const MIB: u64 = 1 << 20;
                            let min_w = widths[0];
                            let required_bytes = spec
                                .per_rank_host_ram_bytes
                                .saturating_mul(u64::from(min_w))
                                .saturating_add(spec.shared_slab_bytes)
                                .saturating_add(spec.files_bytes);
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
                if !self.running.contains_key(&job_id) {
                    self.abort_waiting_job(at, job_id, &reason, &mut cmds);
                    self.pump_all(at, &mut cmds);
                }
            }
            Event::FilesRoom { bytes } => self.files_room_bytes = bytes,
            Event::FilesHeld { job_id, bytes } => drop(self.files.insert(job_id, bytes)),
            Event::FilesGone { job_id } => {
                if self.files.remove(&job_id).is_some() {
                    self.pump_all(at, &mut cmds);
                }
            }
            Event::HostRam { gone } => {
                if std::mem::replace(&mut self.ram_is_gone, gone) != gone {
                    self.pump_all(at, &mut cmds);
                }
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
                        if let (true, Some(ms)) = (is_rank0, step_ms) {
                            run.last_step_at = Some(at);
                            match &mut run.join {
                                Some(join) if join.first_step_at.is_none() => join.first_step_at = Some(at),
                                Some(Join { last_step_at, cold, first_step_at: Some(first) }) => {
                                    let cost = first.elapsed_since(*last_step_at).saturating_sub(ms);
                                    self.join_ms.insert((run.spec.model_key.clone(), *cold), cost);
                                    run.join = None;
                                }
                                _ => {}
                            }
                        }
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
            Event::JobPaused { job_id, state_bytes, next_step, total_steps } => {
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
                    } else {
                        let mut spec = run.spec;
                        if total_steps > 0 {
                            spec.total_steps = Some(u64::from(total_steps));
                        }
                        let grows_from =
                            run.last_step_at.filter(|_| run.yielding_expand_target.is_some()).map(|end| (end, run.gang_gpus));
                        self.paused.insert(
                            job_id,
                            PausedJob {
                                spec,
                                state_bytes,
                                next_step,
                                total_steps,
                                paused_at: at,
                                yield_count: run.yield_count.saturating_add(1),
                                last_step_ms,
                                last_width,
                                grows_from,
                            },
                        );
                    }
                    self.prune_fairness_state();
                    self.abort_idle_comms_for_external_yield(at, &mut cmds);
                    self.pump_all(at, &mut cmds);
                } else {
                    // Its worker's end was heard first and ended the job: whoever waits for it to go on is told, and its state goes.
                    cmds.push(Command::FailJob { job_id, reason: "its GPU worker ended as it paused".into() });
                }
            }
            Event::HoldOpened { hold, scope } => {
                self.holds.insert(hold, (scope, None));
            }
            Event::HoldClosed { hold } => {
                if self.holds.remove(&hold).is_some_and(|(_, kept)| kept.is_some()) {
                    self.pump_all(at, &mut cmds);
                }
            }
            Event::JobFinished { job_id, ok, detail } => {
                if let Some(run) = self.running.remove(&job_id) {
                    // Anyone less urgent would be barred from the GPU they keep.
                    if ok
                        && run.spec.priority == Priority::Interactive
                        && self.external_lease_yielding.is_none()
                        && self.lease_has_gpus(&run.gang_gpus)
                    {
                        for (_, kept) in self.holds.values_mut().filter(|(scope, _)| *scope == run.spec.scope_id) {
                            *kept = run.gang_gpus.first().cloned();
                        }
                    }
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
                    self.prune_fairness_state();
                    self.abort_idle_comms_for_external_yield(at, &mut cmds);
                    self.pump_all(at, &mut cmds);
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
                if self.external_lease_required && (!wj.iter().any(|&jid| self.lease_lets_waiting(jid)) || !self.lease_has_gpus(&key.0)) {
                    if self.active_comm_init.as_ref() == Some(&key) {
                        self.active_comm_init = None;
                    }
                    self.comms.remove(&key);
                    self.comm_last_used.remove(&key);
                    for jid in wj {
                        self.release_paused_comm_wait(at, jid, &mut cmds);
                    }
                    return cmds;
                }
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
                if ready_ranks.len() == key.len() {
                    let jobs = std::mem::take(waiting_jobs);
                    self.comms.insert(
                        key.clone(),
                        CommState::Ready { comm_id, comm_generation, comm_vram_bytes },
                    );
                    for g in &key.0 {
                        self.recount_gpu_nccl_comm(g, None);
                    }
                    self.touch_comm_used(&key);
                    if self.active_comm_init.as_ref() == Some(&key) {
                        self.active_comm_init = None;
                    }
                    let has_gpus = self.lease_has_gpus(&key.0);
                    for jid in jobs {
                        if has_gpus && self.lease_lets_waiting(jid) {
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
                        } else {
                            self.release_paused_comm_wait(at, jid, &mut cmds);
                        }
                    }
                    self.pump_all(at, &mut cmds);
                } else {
                    let ready_sum = self.ready_nccl_comm_bytes(&gpu, None);
                    if let Some(r) = self.gpus.get_mut(&gpu) {
                        r.nccl_comm = ready_sum.saturating_add(comm_vram_bytes);
                    }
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
                    let matched_init_abort = self
                        .aborting_init_gpus
                        .get(&gpu)
                        .is_some_and(|&ids| ids == (comm_id, comm_generation))
                        && self.aborting_init_gpus.remove(&gpu).is_some();
                    let mut should_pump = matched_init_abort;
                    let mut matched_abort_rank = false;
                    let abort_done = self.aborting_ranks.get_mut(&key).is_some_and(|(c, g, p)| {
                        (*c, *g) == (comm_id, comm_generation) && {
                            matched_abort_rank = p.remove(&gpu);
                            p.is_empty()
                        }
                    });
                    if abort_done {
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
                    let matched_ready = matches!(
                        self.comms.get(&key),
                        Some(CommState::Ready { comm_id: c, comm_generation: g, .. })
                            if (*c, *g) == (comm_id, comm_generation)
                    );
                    if matched_init_abort || matched_abort_rank || matched_ready {
                        self.recount_gpu_nccl_comm(&gpu, Some((&key, comm_id, comm_generation)));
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
            Event::ExternalArbiterConfigured { required } => {
                self.external_lease_required = required;
                if !required {
                    self.external_lease = None;
                    self.external_lease_yielding = None;
                    self.external_lease_yielding_gpus.clear();
                    for gpu in self.ordered_gpus() {
                        self.wake_unleased_gpu(&gpu, &mut cmds);
                    }
                    self.pump_all(at, &mut cmds);
                }
            }
            Event::ExternalLeaseGranted(lease) => {
                let granted_indices = lease.gpu_indices.clone();
                let usable = self
                    .grant_lacks_healthy_gpus_for_waiting(&lease, &BTreeSet::new())
                    .is_none();
                self.external_lease = Some(lease);
                self.external_lease_yielding = None;
                self.external_lease_yielding_gpus.clear();
                if usable {
                    for gpu in self.ordered_gpus() {
                        if self.gpus.get(&gpu).is_some_and(|r| granted_indices.contains(&r.ordinal)) {
                            self.wake_unleased_gpu(&gpu, &mut cmds);
                        }
                    }
                    self.pump_all(at, &mut cmds);
                }
            }
            Event::ExternalLeaseYieldRequested { lease_id, reason } => {
                if self
                    .external_lease
                    .as_ref()
                    .is_some_and(|l| l.lease_id == lease_id)
                {
                    self.external_lease_yielding = Some(lease_id);
                    self.holds.values_mut().for_each(|(_, kept)| *kept = None);
                    self.external_lease_yielding_gpus.clear();
                    // Drain/abort any pending or in-flight NCCL comm bootstraps so a late
                    // `NcclUniqueIdMinted` / `NcclCommReady` cannot dispatch onto a yielding lease.
                    // Not those of a job that a running one waits for.
                    let (kept, pending_inits): (VecDeque<_>, VecDeque<_>) =
                        std::mem::take(&mut self.pending_comm_inits).into_iter().partition(|p| self.lease_lets_waiting(p.job_id));
                    self.pending_comm_inits = kept;
                    for p in pending_inits {
                        self.release_paused_comm_wait(at, p.job_id, &mut cmds);
                    }
                    // Nor is a GPU kept free any more for one that has to wait: a parent takes its own back only while that's idle.
                    let drained: BTreeSet<JobId> = self.gpus.values().filter_map(|r| match r.state {
                        GpuState::DrainingForGang { target_job } if !self.lease_lets_waiting(target_job) => Some(target_job),
                        _ => None,
                    }).collect();
                    for job in drained {
                        self.release_drain_for(at, job);
                    }
                    let in_flight_comms: Vec<(CommKey, CommState)> = self
                        .comms
                        .iter()
                        .filter(|(_, st)| match st {
                            CommState::Minting { waiting_jobs, .. } | CommState::Initializing { waiting_jobs, .. } => {
                                !waiting_jobs.iter().any(|&jid| self.lease_lets_waiting(jid))
                            }
                            _ => false,
                        })
                        .map(|(k, st)| (k.clone(), st.clone()))
                        .collect();
                    for (key, st) in in_flight_comms {
                        if self.active_comm_init.as_ref() == Some(&key) {
                            self.active_comm_init = None;
                        }
                        match st {
                            CommState::Minting { waiting_jobs, .. } => {
                                self.comms.remove(&key);
                                self.comm_last_used.remove(&key);
                                for jid in waiting_jobs {
                                    self.release_paused_comm_wait(at, jid, &mut cmds);
                                }
                            }
                            CommState::Initializing {
                                comm_id,
                                comm_generation,
                                waiting_jobs,
                                ..
                            } => {
                                for jid in waiting_jobs {
                                    self.release_paused_comm_wait(at, jid, &mut cmds);
                                }
                                self.abort_comm_peers(
                                    &key,
                                    comm_id,
                                    comm_generation,
                                    None,
                                    "external_arbiter_yield",
                                    &mut cmds,
                                );
                            }
                            _ => {}
                        }
                    }
                    let to_yield: Vec<JobId> = self
                        .running
                        .iter()
                        .filter(|(&jid, run)| {
                            !self.is_job_yielding(jid)
                                && self.running_job_is_yieldable_structurally(jid, run)
                                && !self.called_by_running(&run.spec)
                        })
                        .map(|(&jid, _)| jid)
                        .collect();
                    for job_id in to_yield {
                        let Some(run) = self.running.get_mut(&job_id) else {
                            continue;
                        };
                        run.yielding_expand_target = None;
                        let gang_gpus = run.gang_gpus.clone();
                        let attempt_id = run.attempt_id;
                        for g in &gang_gpus {
                            if let Some(r) = self.gpus.get_mut(g) {
                                if let GpuState::Busy {
                                    job_id: jid,
                                    yielding,
                                    ..
                                } = &mut r.state
                                {
                                    if *jid == job_id {
                                        *yielding = true;
                                    }
                                }
                            }
                        }
                        if let Some(r0) = gang_gpus.first() {
                            if let Some(r) = self.gpus.get(r0).filter(|r| r.is_live()) {
                                cmds.push(Command::YieldWorkerJob {
                                    job_id,
                                    attempt_id,
                                    gpu: r0.clone(),
                                    worker_incarnation: r.incarnation,
                                    reason: format!("external_arbiter_yield: {reason}"),
                                });
                            }
                        }
                    }
                    // Abort cached idle NCCL communicators immediately when already idle so their
                    // VRAM is released before `Release`/`Released` is sent.
                    self.abort_idle_comms_for_external_yield(at, &mut cmds);
                    // What was kept for others is free now for those that go on.
                    self.pump_all(at, &mut cmds);
                }
            }
            Event::ExternalLeasePartialYieldRequested {
                lease_id,
                gpu_indices,
                reason,
            } => {
                let held_set: Option<BTreeSet<u32>> = self
                    .external_lease
                    .as_ref()
                    .filter(|l| l.lease_id == lease_id && self.external_lease_yielding.is_none())
                    .map(|l| l.gpu_indices.iter().copied().collect());
                if let Some(held) = held_set {
                    for ord in gpu_indices {
                        if held.contains(&ord) {
                            self.external_lease_yielding_gpus.insert(ord);
                        }
                    }
                    let draining_gpus: BTreeSet<PhysicalGpuId> = self
                        .gpus
                        .iter()
                        .filter(|(_, r)| self.external_lease_yielding_gpus.contains(&r.ordinal))
                        .map(|(g, _)| g.clone())
                        .collect();
                    for (_, kept) in self.holds.values_mut() {
                        if kept.as_ref().is_some_and(|g| draining_gpus.contains(g)) {
                            *kept = None;
                        }
                    }
                    let touches_draining = |gpus: &[PhysicalGpuId]| {
                        gpus.iter().any(|g| draining_gpus.contains(g))
                    };
                    // Abort/release pending and in-flight NCCL bootstraps touching draining GPUs.
                    let (kept, dropped): (VecDeque<_>, VecDeque<_>) =
                        std::mem::take(&mut self.pending_comm_inits)
                            .into_iter()
                            .partition(|p| !touches_draining(&p.key.0));
                    self.pending_comm_inits = kept;
                    for p in dropped {
                        self.release_paused_comm_wait(at, p.job_id, &mut cmds);
                    }
                    let drained: BTreeSet<JobId> = self
                        .gpus
                        .values()
                        .filter_map(|r| match r.state {
                            GpuState::DrainingForGang { target_job }
                                if self.external_lease_yielding_gpus.contains(&r.ordinal) =>
                            {
                                Some(target_job)
                            }
                            _ => None,
                        })
                        .collect();
                    for job in drained {
                        self.release_drain_for(at, job);
                    }
                    let in_flight_comms: Vec<(CommKey, CommState)> = self
                        .comms
                        .iter()
                        .filter(|(k, st)| {
                            matches!(st, CommState::Minting { .. } | CommState::Initializing { .. })
                                && touches_draining(&k.0)
                        })
                        .map(|(k, st)| (k.clone(), st.clone()))
                        .collect();
                    for (key, st) in in_flight_comms {
                        if self.active_comm_init.as_ref() == Some(&key) {
                            self.active_comm_init = None;
                        }
                        match st {
                            CommState::Minting { waiting_jobs, .. } => {
                                self.comms.remove(&key);
                                self.comm_last_used.remove(&key);
                                for jid in waiting_jobs {
                                    self.release_paused_comm_wait(at, jid, &mut cmds);
                                }
                            }
                            CommState::Initializing {
                                comm_id,
                                comm_generation,
                                waiting_jobs,
                                ..
                            } => {
                                for jid in waiting_jobs {
                                    self.release_paused_comm_wait(at, jid, &mut cmds);
                                }
                                self.abort_comm_peers(
                                    &key,
                                    comm_id,
                                    comm_generation,
                                    None,
                                    "external_arbiter_partial_yield",
                                    &mut cmds,
                                );
                            }
                            _ => {}
                        }
                    }
                    // Yield only running jobs holding at least one draining GPU; unaffected jobs
                    // keep running uninterrupted.
                    let to_yield: Vec<JobId> = self
                        .running
                        .iter()
                        .filter(|(&jid, run)| {
                            touches_draining(&run.gang_gpus)
                                && !self.is_job_yielding(jid)
                                && self.running_job_is_yieldable_structurally(jid, run)
                                && !self.called_by_running(&run.spec)
                        })
                        .map(|(&jid, _)| jid)
                        .collect();
                    for job_id in to_yield {
                        let Some(run) = self.running.get_mut(&job_id) else {
                            continue;
                        };
                        run.yielding_expand_target = None;
                        let gang_gpus = run.gang_gpus.clone();
                        let attempt_id = run.attempt_id;
                        for g in &gang_gpus {
                            if let Some(r) = self.gpus.get_mut(g) {
                                if let GpuState::Busy {
                                    job_id: jid,
                                    yielding,
                                    ..
                                } = &mut r.state
                                {
                                    if *jid == job_id {
                                        *yielding = true;
                                    }
                                }
                            }
                        }
                        if let Some(r0) = gang_gpus.first() {
                            if let Some(r) = self.gpus.get(r0).filter(|r| r.is_live()) {
                                cmds.push(Command::YieldWorkerJob {
                                    job_id,
                                    attempt_id,
                                    gpu: r0.clone(),
                                    worker_incarnation: r.incarnation,
                                    reason: format!("external_arbiter_partial_yield: {reason}"),
                                });
                            }
                        }
                    }
                    self.abort_idle_comms_for_external_yield(at, &mut cmds);
                    self.pump_all(at, &mut cmds);
                }
            }
            Event::ExternalLeasePartialReleased {
                lease_id,
                released_gpu_indices,
            } => {
                if self
                    .external_lease
                    .as_ref()
                    .is_some_and(|l| l.lease_id == lease_id)
                {
                    let released_set: BTreeSet<u32> =
                        released_gpu_indices.iter().copied().collect();
                    let released_gpus: BTreeSet<PhysicalGpuId> = self
                        .gpus
                        .iter()
                        .filter(|(_, r)| released_set.contains(&r.ordinal))
                        .map(|(g, _)| g.clone())
                        .collect();
                    let became_empty = if let Some(lease) = self.external_lease.as_mut() {
                        lease.gpu_indices.retain(|ord| !released_set.contains(ord));
                        for &ord in &released_set {
                            lease.gpu_vram_caps.remove(&ord);
                            self.external_lease_yielding_gpus.remove(&ord);
                        }
                        lease.sync_summary_cap();
                        lease.gpu_indices.is_empty()
                    } else {
                        false
                    };
                    if became_empty {
                        self.external_lease = None;
                        self.external_lease_yielding = None;
                        self.external_lease_yielding_gpus.clear();
                    }
                    for (_, kept) in self.holds.values_mut() {
                        if kept.as_ref().is_some_and(|g| released_gpus.contains(g)) {
                            *kept = None;
                        }
                    }
                    // Abort idle cached NCCL communicators spanning any released GPU so they do
                    // not retain VRAM on GPUs handed back to the external arbiter.
                    let stale_comms: Vec<(CommKey, u64, u64)> = self
                        .comms
                        .iter()
                        .filter_map(|(k, st)| match *st {
                            CommState::Ready {
                                comm_id,
                                comm_generation,
                                ..
                            } if k.0.iter().any(|g| released_gpus.contains(g))
                                && !self.comm_is_in_use(k, comm_id, comm_generation) =>
                            {
                                Some((k.clone(), comm_id, comm_generation))
                            }
                            _ => None,
                        })
                        .collect();
                    for (key, cid, cgen) in stale_comms {
                        self.abort_comm_peers(
                            &key,
                            cid,
                            cgen,
                            None,
                            "external_arbiter_partial_release",
                            &mut cmds,
                        );
                    }
                    // Mark ONLY the released GPU(s) back to unleased so nothing dispatches on
                    // them while unleased (surviving leased GPUs stay live/running untouched).
                    if self.external_lease_required {
                        for g in &released_gpus {
                            if let Some(r) = self.gpus.get_mut(g) {
                                if !r.gpu_faulted {
                                    r.registered = false;
                                    r.spawning = false;
                                    r.worker_reported = false;
                                    r.others = None;
                                    r.concurrent_llm = false;
                                    r.nvml_free = None;
                                    r.reclaimable = 0;
                                    r.pinned = 0;
                                    r.nccl_comm = 0;
                                    r.host_used = 0;
                                    r.warm_models.clear();
                                    r.remaining_ms = None;
                                    r.last_step_ms = None;
                                    r.state = GpuState::Out {
                                        reason: UNLEASED_GPU_REASON.into(),
                                    };
                                }
                            }
                        }
                    }
                    self.pump_all(at, &mut cmds);
                }
            }
            Event::ExternalLeaseExpanded {
                lease_id,
                gpu_indices,
                vram_cap_bytes,
            } => {
                let newly_added = if let Some(lease) = self.external_lease.as_mut().filter(|l| {
                    l.lease_id == lease_id
                        && self.external_lease_yielding.is_none()
                        && self.external_lease_yielding_gpus.is_empty()
                }) {
                    let prev_fallback = lease.vram_cap_bytes;
                    for &ord in &lease.gpu_indices {
                        lease.gpu_vram_caps.entry(ord).or_insert(prev_fallback);
                    }
                    let mut added = Vec::new();
                    for ord in gpu_indices {
                        if !lease.gpu_indices.contains(&ord) {
                            lease.gpu_indices.push(ord);
                            added.push(ord);
                        }
                        if vram_cap_bytes > 0 {
                            lease.gpu_vram_caps.insert(ord, vram_cap_bytes);
                        }
                    }
                    lease.gpu_indices.sort_unstable();
                    lease.gpu_indices.dedup();
                    lease.sync_summary_cap();
                    Some(added)
                } else {
                    None
                };
                if let Some(added) = newly_added {
                    for gpu in self.ordered_gpus() {
                        if self.gpus.get(&gpu).is_some_and(|r| added.contains(&r.ordinal)) {
                            self.wake_unleased_gpu(&gpu, &mut cmds);
                        }
                    }
                    self.pump_all(at, &mut cmds);
                }
            }
            Event::ExternalLeaseVramCapUpdated {
                lease_id,
                gpu_indices,
                vram_cap_bytes,
            } => {
                if vram_cap_bytes > 0 && self.external_lease_yielding.is_none() {
                    if let Some(lease) = self
                        .external_lease
                        .as_mut()
                        .filter(|l| l.lease_id == lease_id)
                    {
                        let yielding_gpus = &self.external_lease_yielding_gpus;
                        let targets: Vec<u32> = if gpu_indices.is_empty() {
                            lease
                                .gpu_indices
                                .iter()
                                .copied()
                                .filter(|ord| !yielding_gpus.contains(ord))
                                .collect()
                        } else {
                            gpu_indices
                                .into_iter()
                                .filter(|ord| {
                                    lease.gpu_indices.contains(ord) && !yielding_gpus.contains(ord)
                                })
                                .collect()
                        };
                        if !targets.is_empty() {
                            lease.set_gpu_vram_caps(&targets, vram_cap_bytes);
                            self.pump_all(at, &mut cmds);
                        }
                    }
                }
            }
            Event::ExternalLeaseReleased { lease_id } => {
                if self
                    .external_lease
                    .as_ref()
                    .is_some_and(|l| l.lease_id == lease_id)
                {
                    self.external_lease = None;
                    self.holds.values_mut().for_each(|(_, kept)| *kept = None);
                    self.external_lease_yielding_gpus.clear();
                }
                if self.external_lease_yielding.as_deref() == Some(lease_id.as_str()) {
                    self.external_lease_yielding = None;
                }
                if self.running.is_empty() {
                    let stale_comms: Vec<(CommKey, u64, u64)> = self
                        .comms
                        .iter()
                        .filter_map(|(k, st)| match *st {
                            CommState::Ready {
                                comm_id,
                                comm_generation,
                                ..
                            } if !self.comm_is_in_use(k, comm_id, comm_generation) => {
                                Some((k.clone(), comm_id, comm_generation))
                            }
                            _ => None,
                        })
                        .collect();
                    for (key, cid, cgen) in stale_comms {
                        self.abort_comm_peers(
                            &key,
                            cid,
                            cgen,
                            None,
                            "external_arbiter_release",
                            &mut cmds,
                        );
                    }
                }
                if !self.external_lease_required {
                    self.pump_all(at, &mut cmds);
                }
            }
        }
        cmds
    }

    pub(crate) fn live_inc(&self, gpu: &PhysicalGpuId, inc: u64) -> bool {
        self.gpus
            .get(gpu)
            .is_some_and(|r| r.registered && r.incarnation == inc)
    }
    fn wake_unleased_gpu(&mut self, gpu: &PhysicalGpuId, cmds: &mut Vec<Command>) {
        if let Some(r) = self.gpus.get_mut(gpu) {
            if r.is_unleased() && !r.gpu_faulted && !r.spawning {
                r.incarnation = r.incarnation.saturating_add(1);
                r.registered = false;
                r.spawning = true;
                r.state = GpuState::Out { reason: "spawning".into() };
                cmds.push(Command::SpawnWorker {
                    gpu: gpu.clone(),
                    next_incarnation: r.incarnation,
                });
            }
        }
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
        let Some((ordinal, cur_inc, was_unleased)) = self
            .gpus
            .get(&gpu)
            .map(|r| (r.ordinal, r.incarnation, r.is_unleased()))
        else {
            return;
        };
        if exited_inc.is_some_and(|inc| inc < cur_inc) {
            return;
        }
        if exited_inc.is_some() && was_unleased {
            return;
        }
        let should_respawn = exited_inc.is_some() && self.gpu_actively_leased(ordinal);
        let r = self.gpus.get_mut(&gpu).expect("checked");
        let dead_inc = r.incarnation;
        let respawn = if exited_inc.is_some() {
            (r.worker_reported, r.others) = (false, None);
            (
                r.registered,
                r.concurrent_llm,
                r.nvml_free,
                r.reclaimable,
                r.pinned,
                r.nccl_comm,
                r.host_used,
            ) = (false, false, None, 0, 0, 0, 0);
            r.warm_models.clear();
            if should_respawn {
                r.incarnation = r.incarnation.saturating_add(1);
                r.spawning = true;
                (r.state, r.remaining_ms, r.last_step_ms) =
                    (GpuState::Out { reason: reason.clone() }, None, None);
                Some(r.incarnation)
            } else {
                r.spawning = false;
                (r.remaining_ms, r.last_step_ms) = (None, None);
                if !r.gpu_faulted {
                    r.state = GpuState::Out {
                        reason: UNLEASED_GPU_REASON.into(),
                    };
                }
                None
            }
        } else {
            r.gpu_faulted = true;
            r.spawning = false;
            (r.state, r.remaining_ms, r.last_step_ms) =
                (GpuState::Out { reason: reason.clone() }, None, None);
            None
        };
        self.aborting_init_gpus.remove(&gpu);
        if exited_inc.is_some() {
            self.gpu_attached_slabs.remove(&gpu);
        }
        self.isolate_gpu_fault(at, &gpu, exited_inc.map(|_| dead_inc), &reason, cmds);
        self.abort_idle_comms_for_external_yield(at, cmds);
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
        if spec.files_bytes > 0 {
            self.files.insert(spec.id, spec.files_bytes);
        }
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
        if spec.files_bytes > 0 && self.files_excluding(Some(spec.id)).saturating_add(spec.files_bytes) > self.files_room_bytes {
            return false;
        }
        if self.host_budget_limit_bytes == 0 {
            return true;
        }
        let delta = slab_key_for(spec)
            .filter(|k| !self.shared_slabs.contains_key(k))
            .map_or(0, |_| spec.shared_slab_bytes);
        self.committed_host_ram_excluding(Some(spec.id), target_gpus)
            .saturating_add(spec.per_rank_host_ram_bytes.saturating_mul(w as u64))
            .saturating_add(delta)
            .saturating_add(spec.files_bytes)
            <= self.host_budget_limit_bytes
    }

    fn compute_dispatch_host_credit(&self, spec: &JobSpec, gang_gpus: &[PhysicalGpuId]) -> u64 {
        if self.host_budget_limit_bytes == 0 {
            return 0;
        }
        // As much again stays free for the files of the next run, which else waits until this one ends.
        let other = self.committed_host_ram_excluding(Some(spec.id), gang_gpus).saturating_add(spec.files_bytes.saturating_mul(2));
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

    /// What `gpu` has available, or had when the job on it was sent there.
    fn has_when_idle(&self, gpu: &PhysicalGpuId) -> u64 {
        match self.gpus.get(gpu) {
            Some(r) if matches!(r.state, GpuState::Busy { .. }) => r.had,
            _ => self.avail_vram_for_gpu(gpu),
        }
    }

    /// What an idle GPU must have available for `spec`: all it asks while enough GPUs have that, or had before the job on them;
    /// else as much as they have, down to the least it starts with, as waiting would bring no more.
    fn asks(&self, spec: &JobSpec) -> u64 {
        let least = least_vram(spec);
        let all = spec.per_rank_vram_bytes.max(least);
        let kept = self.kept_by_callers(spec);
        self.most_of(spec, &kept, |gpu, r| self.lease_room(gpu, r, match r {
            _ if r.gpu_faulted || r.total_vram < all => 0,
            _ if kept.is_empty() && self.has_suspended_parent_on_gpu(gpu) => all,
            _ => self.has_when_idle(gpu).min(all),
        })).max(least)
    }

    /// The GPUs that `spec`'s callers are parked on: those end only after it does.
    fn kept_by_callers(&self, spec: &JobSpec) -> BTreeSet<PhysicalGpuId> {
        self.parked_ancestors_of_caller(spec.caller_id).iter().filter_map(|id| Some(self.parent_suspended.get(id)?.gpu.clone())).collect()
    }

    /// The most that every GPU of some group `spec` can run on has, by what each `has`; 0: there is no such group. A gang takes no
    /// GPU that is `kept`.
    fn most_of(&self, spec: &JobSpec, kept: &BTreeSet<PhysicalGpuId>, has: impl Fn(&PhysicalGpuId, &GpuRecord) -> u64) -> u64 {
        let width = least_width(spec);
        let have: Vec<(&PhysicalGpuId, u64)> = self.gpus.iter().filter(|(gpu, _)| width == 1 || !kept.contains(*gpu)).map(|(gpu, r)| (gpu, has(gpu, r))).collect();
        let group = |least: u64| self.has_gang_subset_in(width, &have.iter().filter(|(_, has)| *has >= least).map(|(gpu, _)| (*gpu).clone()).collect());
        have.iter().map(|(_, has)| *has).filter(|has| group(*has)).max().unwrap_or(0)
    }

    /// The most `gpu` can have free for a job, were every other program gone; all of it while nobody can tell. On an idle one that
    /// is `kept`, what is free: its parked parent keeps the rest until the job ends.
    fn can_have(&self, gpu: &PhysicalGpuId, r: &GpuRecord, kept: &BTreeSet<PhysicalGpuId>) -> u64 {
        if kept.contains(gpu) && !matches!(r.state, GpuState::Busy { .. }) { return self.parked_gpu_free_vram(gpu) }
        let idle = matches!(r.state, GpuState::Healthy { .. } | GpuState::DrainingForGang { .. }) && !self.has_suspended_parent_on_gpu(gpu);
        let all = if r.total_vram > 0 { r.total_vram } else { u64::MAX };
        r.others.filter(|_| idle).map_or(all, |others| r.avail_vram().saturating_add(r.pinned).saturating_add(others).min(all))
    }

    /// Ends the jobs whose worker said they need more than their GPUs can have free, were every other program gone.
    fn fail_jobs_no_gpu_can_hold(&mut self, at: Tick, cmds: &mut Vec<Command>) -> bool {
        let waiting = self.queued.values().map(|e| &e.spec).chain(self.paused.values().map(|p| &p.spec));
        let ended: Vec<(JobId, String)> = waiting.filter_map(|spec| {
            let (needs, kept) = (spec.needs_vram_bytes?, self.kept_by_callers(spec));
            let most = self.most_of(spec, &kept, |gpu, r| self.can_have(gpu, r, &kept));
            let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
            (needs > most && !self.job_already_waiting_comm_init(spec.id))
                .then(|| (spec.id, format!("insufficient GPU memory: it needs {:.2} GiB free, and {:.2} GiB is the most it can get here. Make it smaller or shorter, or use a larger GPU, such as a rental.", gib(needs), gib(most))))
        }).collect();
        for (id, reason) in &ended {
            self.abort_waiting_job(at, *id, reason, cmds);
        }
        !ended.is_empty()
    }

    /// Waiting jobs that an idle GPU has too little memory for: the one with the most of those, what that is, and what the job asks.
    /// Another program's memory comes back without an event of ours.
    pub(super) fn short_of_memory(&self) -> BTreeMap<JobId, (PhysicalGpuId, u64, u64)> {
        let idle: Vec<(&PhysicalGpuId, u64, u64)> = self.gpus.iter()
            .filter(|(_, r)| r.registered && matches!(r.state, GpuState::Healthy { .. } | GpuState::DrainingForGang { .. }))
            .map(|(gpu, r)| (gpu, r.total_vram, self.avail_vram_for_gpu(gpu)))
            .collect();
        let waiting = self.queued.iter().map(|(id, e)| (id, &e.spec)).chain(self.paused.iter().map(|(id, p)| (id, &p.spec)));
        waiting.filter(|(id, _)| !self.job_already_waiting_comm_init(**id)).filter_map(|(id, spec)| {
            let asks = self.asks(spec);
            let (gpu, _, has) = idle.iter().filter(|(_, total, has)| *total >= asks && *has < asks).max_by_key(|(_, _, has)| *has)?;
            Some((*id, ((*gpu).clone(), *has, asks)))
        })
        .collect()
    }

    /// The jobs that wait only for the computer's RAM: a GPU would have them.
    pub(super) fn short_of_ram(&self, at: Tick) -> BTreeSet<JobId> {
        if self.queued.is_empty() && self.paused.is_empty() {
            return BTreeSet::new();
        }
        self.build_and_plan(at).short_of_ram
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
                    retained = retained.saturating_add(observed).saturating_add(self.files.get(&pid).copied().unwrap_or(0));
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
                .saturating_add(child_slab)
                .saturating_add(spec.files_bytes);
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
        let least = least_vram(spec);
        let blocked = |leased: bool| {
            let has = |gpu, r| if leased { self.lease_room(gpu, r, self.can_have(gpu, r, &parked_gpus)) } else { self.can_have(gpu, r, &parked_gpus) };
            let capable: BTreeSet<PhysicalGpuId> = self
                .gpus
                .iter()
                .filter(|(gpu, r)| !r.gpu_faulted && r.total_vram >= spec.per_rank_vram_bytes && has(gpu, r) >= least)
                .map(|(gpu, _)| gpu.clone())
                .collect();
            if !widths.contains(&1) {
                let capable = &capable - &parked_gpus;
                let fits = widths.iter().any(|&w| self.has_gang_subset_in(w as usize, &capable));
                return (!fits).then(|| "child gang requires a parked parent worker".to_owned());
            }
            capable.is_empty().then(|| {
                let first_gpu = parked_gpus.iter().next();
                let free = first_gpu.map_or(0, |g| self.parked_gpu_free_vram(g));
                let label = first_gpu.map_or_else(|| "unknown".to_owned(), ToString::to_string);
                format!(
                    "insufficient free VRAM on parked parent GPU {label}: child requires {least} B, only {free} B free while parent holds live VRAM"
                )
            })
        };
        match &self.external_lease {
            Some(lease) if blocked(false).is_none() => blocked(true).map(|_| {
                let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
                format!(
                    "the GPU lease is too small for a run that another one called: it needs {:.2} GiB on {} GPU(s), and the lease gives {:.2} GiB on {}, less what its caller holds",
                    gib(least), least_width(spec), gib(self.lease_rooms(lease).into_iter().max().unwrap_or(0)), lease.gpu_indices.len()
                )
            }),
            _ => blocked(false),
        }
    }

    fn child_blocked_by_parked_parent(&self, spec: &JobSpec) -> Option<String> {
        let parked: BTreeSet<JobId> = self
            .parked_ancestors_of_caller(spec.caller_id)
            .into_iter()
            .collect();
        self.child_blocked_by_parked_set(spec, &parked, parked.len() > 1)
    }

    fn fail_blocked_parked_children(&mut self, at: Tick, cmds: &mut Vec<Command>) -> bool {
        // Under a lease one that has paused is looked at too: what its caller holds may leave it no room to go on.
        let paused = self.paused.iter().filter(|_| self.external_lease.is_some()).map(|(id, p)| (id, &p.spec));
        let waiting = self.queued.iter().map(|(id, e)| (id, &e.spec)).chain(paused);
        if self.parent_suspended.is_empty() {
            return false;
        }
        let blocked: Vec<(JobId, String)> = waiting
            .filter(|(&id, _)| !self.job_already_waiting_comm_init(id))
            .filter_map(|(&id, spec)| self.child_blocked_by_parked_parent(spec).map(|reason| (id, reason)))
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
        let prio = c.priority;
        let non_int_wait = self.paused.values().any(|p| p.spec.id != c.id && p.spec.priority < Priority::Interactive)
            || self.queued.values().any(|e| {
                e.spec.id != c.id
                    && e.spec.priority < Priority::Interactive
                    && !self.job_already_waiting_comm_init(e.spec.id)
            });
        if prio == Priority::Interactive {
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
                && o.spec.priority == prio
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
        let state_bytes = resume.as_ref().map(|res| res.state_bytes);
        // Measured only when it goes on at once: opening a connection or waiting for a GPU isn't part of every join.
        let join = resume.as_ref().filter(|r| r.paused_at == at).and_then(|r| r.grows_from.as_ref()).and_then(|(end, had)| {
            let mut joining = gang_gpus.iter().filter(|g| !had.contains(g)).peekable();
            joining.peek()?;
            let cold = joining.any(|g| !self.gpus[g].warm_models.contains(&spec.model_key));
            Some(Join { last_step_at: *end, cold, first_step_at: None })
        });
        let (rem, init_step_ms, completed_steps, yield_count, resumed) =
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
                    (rem_ms, scaled_step, res.next_step, res.yield_count, true)
                }
                None => {
                    let rem_ms = spec
                        .estimated_one_gpu_ms
                        .map(|m| (m as f64 * scaling.at(world_size)).round() as u64);
                    (rem_ms, None, 0, 0, false)
                }
            };
        for (rank, gpu) in gang_gpus.iter().enumerate() {
            let had = self.has_when_idle(gpu);
            let r = self.gpus.get_mut(gpu).expect("valid gpu");
            r.had = had;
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
            let cap = self
                .external_lease
                .as_ref()
                .map(|l| l.vram_cap_for_gpu(r.ordinal))
                .filter(|&c| c > 0);
            let gpu_total = (r.total_vram > 0).then_some(r.total_vram);
            let vram_budget_bytes = match (cap, gpu_total) {
                (Some(c), Some(t)) => c.min(t),
                (Some(c), None) => c,
                (None, _) => spec.per_rank_vram_bytes,
            };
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
                vram_budget_bytes,
                resume_checkpoint: resumed && rank == 0,
            });
        }
        let coresident_on = match mode {
            DispatchMode::Exclusive => None,
            DispatchMode::MultiplexedCoresident => gang_gpus.first().cloned(),
        };
        let standalone_on_gpu = (gang_gpus.len() == 1)
            .then(|| gang_gpus[0].clone())
            .filter(|g| spec.uses_standalone_worker || self.has_suspended_parent_on_gpu(g));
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
                resumed_awaiting_progress: resumed,
                yielding_expand_target: None,
                state_bytes,
                last_step_at: None,
                join,
                kept_by_cost: false,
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
            if !self.lease_lets_waiting(p.job_id) {
                idx += 1;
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
                    && self.lease_lets(&e.spec)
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
                        && self.lease_has_gpus(std::slice::from_ref(g))
                        && !self.coresident_by_gpu.contains_key(g)
                        && spec.needs_vram_bytes.is_none_or(|needs| r.avail_vram() >= needs)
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
            priority: run.spec.priority,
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
            free_vram_bytes: run.spec.per_rank_vram_bytes,
            per_rank_host_ram_bytes: run.spec.per_rank_host_ram_bytes,
            paused_state_bytes: if yieldable { run.state_bytes.unwrap_or(PAUSED_STATE_ROOM_BYTES) } else { 0 },
            shared_slab_key: slab_key_for(&run.spec),
            shared_slab_bytes: run.spec.shared_slab_bytes,
            files_bytes: 0,
            preferred_gpus: run.spec.preferred_gpus.clone(),
            total_steps: run.spec.total_steps.map(|t| t.min(u64::from(u32::MAX)) as u32),
            join_ms: [false, true].map(|cold| self.join_ms.get(&(run.spec.model_key.clone(), cold)).copied()),
            yield_count: run.yield_count,
            skips: 0,
            waiting_comm_init: false,
            state: JobRunState::Running {
                current_gpus: run.gang_gpus.clone(),
                phase,
                yielding,
                yielding_expand_target: run.yielding_expand_target.clone(),
                step_ms: r0.and_then(|r| r.last_step_ms),
                remaining_ms: r0.and_then(|r| r.remaining_ms),
                completed_steps: run.completed_steps,
                yieldable,
            },
        }
    }

    /// What a waiting job's files still take: nothing more once they're held (a paused job's, one's that waits for its GPUs' link).
    fn files_wanted(&self, spec: &JobSpec) -> u64 {
        if self.files.contains_key(&spec.id) { 0 } else { spec.files_bytes }
    }

    fn build_and_plan(&self, at: Tick) -> super::allocate::AllocationPlan {
        let (gpus, jobs, ctx) = self.picture();
        plan_allocation(&gpus, &jobs, &ctx, at)
    }

    /// The GPUs, the jobs and the rest that the allocator decides on.
    fn picture(&self) -> (Vec<GpuSlot>, Vec<RunnableJob>, AllocationContext) {
        let mut fixed_host_ram_bytes = self.files_excluding(None);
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

        let largest = self.external_lease.as_ref().map(|lease| self.lease_rooms(lease).into_iter().max().unwrap_or(0));
        let leased = |bytes: u64, room: Option<u64>| room.map_or(bytes, |room| if bytes > 0 { bytes.min(room) } else { room });
        let gpu_slots: Vec<GpuSlot> = self
            .ordered_gpus()
            .into_iter()
            .filter_map(|g| {
                let r = &self.gpus[&g];
                if !r.is_live() || self.aborting_init_gpus.contains_key(&g) {
                    return None;
                }
                if self.external_lease.as_ref().is_some_and(|lease| {
                    !lease.gpu_indices.contains(&r.ordinal)
                        || self.external_lease_yielding_gpus.contains(&r.ordinal)
                }) {
                    return None;
                }
                let has_parked = self.has_suspended_parent_on_gpu(&g);
                let (idle, draining_for) = match r.state {
                    GpuState::Healthy { .. } => (true, None),
                    GpuState::DrainingForGang { target_job } => {
                        let comm_locked =
                            self.waiting_comm_key(target_job).is_some_and(|k| k.contains(&g));
                        (!comm_locked, Some(target_job))
                    }
                    _ => (false, None),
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
                    total_vram_bytes: leased(r.total_vram, self.external_lease.as_ref().map(|lease| r.leased_room(lease))),
                    avail_vram_bytes: self.lease_room(&g, r, self.has_when_idle(&g)),
                    step_yield: r.step_yield,
                    warm_models: r.warm_models.clone(),
                    has_parked_parent: has_parked,
                    idle,
                    draining_for,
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
        for (&jid, p) in self.paused.iter().filter(|(_, p)| self.lease_lets(&p.spec)) {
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
                priority: p.spec.priority,
                has_parked_gpu_ancestor: self.has_parked_gpu_ancestor(&p.spec),
                enqueued_at: p.spec.enqueued_at,
                model_key: p.spec.model_key.clone(),
                allowed_widths: p.spec.allowed_widths.clone(),
                is_gang_capable: p.spec.is_gang_capable,
                explicit_width: p.spec.explicit_width,
                workload_tokens: p.spec.workload_tokens,
                estimated_one_gpu_ms: remaining_one_gpu_ms,
                cold_load_ms: p.spec.cold_load_ms,
                per_rank_vram_bytes: leased(p.spec.per_rank_vram_bytes, largest),
                free_vram_bytes: self.asks(&p.spec),
                per_rank_host_ram_bytes: p.spec.per_rank_host_ram_bytes,
                paused_state_bytes: p.state_bytes,
                shared_slab_key: slab_key_for(&p.spec),
                shared_slab_bytes: p.spec.shared_slab_bytes,
                files_bytes: self.files_wanted(&p.spec),
                preferred_gpus: p.spec.preferred_gpus.clone(),
                total_steps: Some(p.total_steps).filter(|&t| t > 0).or_else(|| {
                    p.spec.total_steps.map(|t| t.min(u64::from(u32::MAX)) as u32)
                }),
                join_ms: [None; 2],
                yield_count: p.yield_count,
                skips: 0,
                waiting_comm_init: self.job_already_waiting_comm_init(jid),
                state: JobRunState::Paused {
                    next_step: p.next_step,
                    total_steps: p.total_steps,
                    paused_at: p.paused_at,
                },
            });
        }
        for (&jid, e) in self.queued.iter().filter(|(_, e)| self.lease_lets(&e.spec)) {
            jobs.push(RunnableJob {
                id: jid,
                priority: e.spec.priority,
                has_parked_gpu_ancestor: self.has_parked_gpu_ancestor(&e.spec),
                enqueued_at: e.spec.enqueued_at,
                model_key: e.spec.model_key.clone(),
                allowed_widths: e.spec.allowed_widths.clone(),
                is_gang_capable: e.spec.is_gang_capable,
                explicit_width: e.spec.explicit_width,
                workload_tokens: e.spec.workload_tokens,
                estimated_one_gpu_ms: e.spec.estimated_one_gpu_ms,
                cold_load_ms: e.spec.cold_load_ms,
                per_rank_vram_bytes: leased(e.spec.per_rank_vram_bytes, largest),
                free_vram_bytes: self.asks(&e.spec),
                per_rank_host_ram_bytes: e.spec.per_rank_host_ram_bytes,
                paused_state_bytes: 0,
                shared_slab_key: slab_key_for(&e.spec),
                shared_slab_bytes: e.spec.shared_slab_bytes,
                files_bytes: self.files_wanted(&e.spec),
                preferred_gpus: e.spec.preferred_gpus.clone(),
                total_steps: e.spec.total_steps.map(|t| t.min(u64::from(u32::MAX)) as u32),
                join_ms: [None; 2],
                yield_count: 0,
                skips: e.skips,
                waiting_comm_init: self.job_already_waiting_comm_init(jid),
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
            interactive_consecutive: self.interactive_consecutive,
            host_budget_limit_bytes: self.host_budget_limit_bytes,
            fixed_host_ram_bytes,
            fixed_slabs,
            files_room_bytes: self.files_room_bytes.saturating_sub(self.files_excluding(None)),
            ram_is_gone: self.ram_is_gone,
            ready_comms,
            aborting_comms,
            last_non_interactive_model: self.last_non_interactive_model.clone(),
            per_model_served: self.per_model_served.clone(),
            max_coalesce_batch: MAX_COALESCE_BATCH,
            max_starve_skips: MAX_STARVE_SKIPS,
            max_starve_age_ms: MAX_STARVE_AGE_MS,
            kept: self.holds.values().filter_map(|(_, kept)| kept.clone()).collect(),
        };
        (gpu_slots, jobs, alloc_ctx)
    }

    pub(super) fn pump(&mut self, at: Tick, cmds: &mut Vec<Command>) {
        loop {
            self.pump_parent_reacquires(cmds);
            if self.external_lease_required && self.external_lease.is_none() {
                return;
            }
            if self.fail_jobs_no_gpu_can_hold(at, cmds) || self.fail_blocked_parked_children(at, cmds) {
                continue;
            }
            if self.held_external_lease_wants_width_upgrade_for_waiting() {
                return;
            }
            let mut made_progress = false;
            let plan = self.build_and_plan(at);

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

            // A cost that keeps GPUs out isn't measured again, so with each such job it moves toward the estimate.
            for (job_id, (cold, estimate)) in plan.kept_by_cost {
                let Some(run) = self.running.get_mut(&job_id).filter(|run| !run.kept_by_cost) else { continue };
                run.kept_by_cost = true;
                if let Some(cost) = self.join_ms.get_mut(&(run.spec.model_key.clone(), cold)) {
                    *cost -= cost.saturating_sub(estimate).div_ceil(8);
                }
            }

            // Emit cooperative step-boundary yields to rank 0 ONLY.
            for yd in plan.yields {
                if yd.reason == YieldReason::ExpandIntoIdleGpus
                    && self.running.get(&yd.job_id).is_some_and(|run| {
                        self.external_lease_awaiting_spawning_gpus(&run.spec, yd.target_gpus.len())
                    })
                {
                    continue;
                }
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
                if self.external_lease_awaiting_spawning_gpus(&spec_for_check, gang.len()) {
                    continue;
                }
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
    use super::super::allocate::MAX_RESIZES_PER_JOB;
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
                    external_lease_required: false,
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
    fn job(id: u64, priority: Priority, model: &str, widths: Vec<u32>) -> JobSpec {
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
        let inc = c.gpus.get(&gpu(n)).map_or(1, |r| r.incarnation.max(1));
        let _ = c.apply(
            Tick(2),
            Event::ResidencyReport {
                gpu: gpu(n),
                worker_incarnation: inc,
                residency: GpuResidency {
                    gpu: gpu(n),
                    local_ordinal: n,
                    worker_incarnation: inc,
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
        let r0_inc = c.gpus.get(&gpus[0]).map_or(1, |r| r.incarnation.max(1));
        assert_eq!(
            c.apply(
                Tick(t),
                Event::NcclUniqueIdMinted {
                    comm_id: cid,
                    comm_generation: cgen,
                    gang_gpus: gpus.clone(),
                    unique_id_b64: "U".into(),
                    worker_incarnation: r0_inc,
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
                    let g_inc = c.gpus.get(g).map_or(1, |r| r.incarnation.max(1));
                    c.apply(
                        Tick(t + 1),
                        Event::NcclCommReady {
                            comm_id: cid,
                            comm_generation: cgen,
                            gang_gpus: gpus.clone(),
                            gpu: g.clone(),
                            worker_incarnation: g_inc,
                            comm_vram_bytes: 64 << 20,
                        },
                    )
                })
                .collect(),
        )
    }

    // --- Unified Scheduler Core E2E State-Machine Tests (`cr-497`) ---

    /// What a waiting job is told (cl-1607): a less urgent render pauses for it, but not in its last steps, not in its decode, and one
    /// that can't pause never.
    #[test]
    fn a_waiting_job_knows_whether_the_running_one_pauses() {
        let pauses = |yieldable, phase, remaining_ms, priority| {
            let mut c = boot(1, PairwiseTopology::SingleGpu, 24, 64);
            let _ = c.apply(Tick(10), Event::SubmitJob(JobSpec { total_steps: Some(20), yieldable, ..job(1, Priority::Normal, "h3", vec![1]) }));
            let _ = c.apply(Tick(11), Event::JobProgress { job_id: JobId(1), gpu: gpu(0), phase, step_ms: Some(1_500), remaining_ms: Some(remaining_ms) });
            assert!(c.pauses().is_empty(), "nobody waits");
            let _ = c.apply(Tick(12), Event::SubmitJob(job(2, priority, "q", vec![1])));
            (c.pauses().contains(&(JobId(2), JobId(1))), c.is_job_yielding(JobId(1)))
        };
        use {Priority::{Interactive, Normal}, StagePhase::{Denoise, Encode, PeakDecode}};
        assert_eq!(pauses(true, Encode, 30_000, Interactive), (true, true), "at a step to come");
        assert_eq!(pauses(true, Denoise, 27_000, Interactive), (true, true));
        assert_eq!(pauses(true, Denoise, 27_000, Normal), (false, false));
        assert_eq!(pauses(true, Denoise, 3_000, Interactive), (false, false));
        assert_eq!(pauses(true, PeakDecode, 9_000, Interactive), (false, false));
        assert_eq!(pauses(false, Denoise, 27_000, Interactive), (false, false));
    }

    #[test]
    fn unified_1gpu_regular_pause_high_resume_with_checkpoint() {
        let mut c = boot(1, PairwiseTopology::SingleGpu, 24, 64);
        let mut reg = job(1, Priority::Normal, "minimax-h3", vec![1]);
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
        // Interactive arrives -> emits YieldWorkerJob on rank 0 (GPU-0) fenced with `init_attempt`.
        let ycmds = c.apply(Tick(12), Event::SubmitJob(job(2, Priority::Interactive, "qwen35", vec![1])));
        assert!(ycmds.iter().any(|x| matches!(
            x,
            Command::YieldWorkerJob { job_id: JobId(1), attempt_id, gpu: g, .. }
                if *attempt_id == init_attempt && *g == gpu(0)
        )));
        assert!(c.is_job_yielding(JobId(1)));
        assert!(dispatched(&ycmds).is_empty());

        // Job 1 finishes current step and pauses -> Job 2 IMMEDIATELY dispatches on GPU-0!
        let pcmds = c.apply(
            Tick(13),
            Event::JobPaused {
                job_id: JobId(1),
                state_bytes: 20 << 20,
                next_step: 3,
                total_steps: 20,
            },
        );
        assert!(c.is_job_paused(JobId(1)) && c.paused_without_gpus(JobId(1)));
        assert_eq!(dispatched(&pcmds), vec![JobId(2)]);

        // Job 2 finishes -> Job 1 resumes seamlessly from its state with a strictly newer `attempt_id`!
        let rcmds = c.apply(Tick(20), Event::JobFinished { job_id: JobId(2), ok: true, detail: String::new() });
        assert!(rcmds.iter().any(|x| matches!(
            x,
            Command::DispatchGangRank { job_id: JobId(1), attempt_id, rank: 0, resume_checkpoint: true, .. }
                if *attempt_id > init_attempt
        )));
        assert!(!c.is_job_paused(JobId(1)));
    }

    #[test]
    fn a_job_whose_state_took_more_than_there_was_room_for_goes_on_and_isnt_paused_again() {
        let mut c = boot(1, PairwiseTopology::SingleGpu, 24, 8);
        let mut reg = job(1, Priority::Normal, "minimax-h3", vec![1]);
        (reg.total_steps, reg.per_rank_host_ram_bytes) = (Some(20), GIB);
        let _ = c.apply(Tick(10), Event::SubmitJob(reg));
        let step = |at: u64| (Tick(at), Event::JobProgress { job_id: JobId(1), gpu: gpu(0), phase: StagePhase::Denoise, step_ms: Some(1_500), remaining_ms: Some(27_000) });
        let (at, event) = step(11);
        let _ = c.apply(at, event);
        let mut chat = job(2, Priority::Interactive, "qwen35", vec![1]);
        chat.per_rank_host_ram_bytes = 7 * GIB;
        assert!(c.apply(Tick(12), Event::SubmitJob(chat)).iter().any(|x| matches!(x, Command::YieldWorkerJob { job_id: JobId(1), .. })));
        assert!(c.short_of_ram(Tick(12)).is_empty());

        let paused = c.apply(Tick(13), Event::JobPaused { job_id: JobId(1), state_bytes: 2 * GIB, next_step: 3, total_steps: 20 });
        assert_eq!(dispatched(&paused), vec![JobId(1)]);
        let (at, event) = step(10_000);
        assert!(!c.apply(at, event).iter().any(|x| matches!(x, Command::YieldWorkerJob { .. })));
        assert_eq!(c.short_of_ram(Tick(10_000)), BTreeSet::from([JobId(2)]));
        assert_eq!(dispatched(&c.apply(Tick(20_000), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() })), vec![JobId(2)]);
    }

    #[test]
    fn unified_4gpu_regular_shrinks_4_to_2_for_high_and_reexpands_2_to_4() {
        let mut c = boot(4, PairwiseTopology::NvSwitchFull, 48, 256);
        for i in 0..4 {
            warm(&mut c, i, "minimax-h3", 40);
        }
        let mut reg = job(1, Priority::Normal, "minimax-h3", vec![1, 2, 4]);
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

        // 2-GPU Interactive arrives -> Normal yields ONCE (sent ONLY to rank 0 GPU-0)!
        let ycmds = c.apply(Tick(20), Event::SubmitJob(job(2, Priority::Interactive, "high2", vec![2])));
        assert_eq!(
            ycmds.iter().filter(|x| matches!(x, Command::YieldWorkerJob { job_id: JobId(1), gpu: g, .. } if *g == gpu(0))).count(),
            1
        );

        // Normal pauses at step 4 -> Interactive gets [2, 3], Normal resumes on [0, 1] (keeping rank 0)!
        let pcmds = c.apply(
            Tick(25),
            Event::JobPaused {
                job_id: JobId(1),
                state_bytes: 20 << 20,
                next_step: 4,
                total_steps: 20,
            },
        );
        // Interactive mints comm [2, 3] first; Normal [0, 1] queues behind serialized comm init!
        let m_high: Vec<_> = pcmds.iter().filter(|x| matches!(x, Command::MintNcclUniqueId { .. })).cloned().collect();
        assert_eq!(m_high.len(), 1);
        assert!(c.is_job_paused(JobId(1)) && !c.paused_without_gpus(JobId(1)), "it goes on with fewer GPUs, and isn't said to be paused");
        let (_, _, after_high_comm) = finish_comm(&mut c, 26, &m_high);
        assert!(after_high_comm.iter().any(|x| matches!(x, Command::DispatchGangRank { job_id: JobId(2), gang_gpus, .. } if *gang_gpus == vec![gpu(2), gpu(3)])));
        let m_reg2: Vec<_> = after_high_comm.iter().filter(|x| matches!(x, Command::MintNcclUniqueId { .. })).cloned().collect();
        assert_eq!(m_reg2.len(), 1);
        let (_, _, after_reg2) = finish_comm(&mut c, 28, &m_reg2);
        assert!(after_reg2.iter().any(|x| matches!(
            x,
            Command::DispatchGangRank { job_id: JobId(1), rank: 0, gang_gpus, resume_checkpoint: true, .. }
                if *gang_gpus == vec![gpu(0), gpu(1)]
        )));
        assert!(after_reg2.iter().any(|x| matches!(
            x,
            Command::DispatchGangRank { job_id: JobId(1), rank: 1, resume_checkpoint: false, .. }
        )));

        // Normal completes 1 step on [0, 1] (satisfies MIN_RUN_STEPS_BEFORE_REPAUSE), then Interactive finishes!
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

        // Normal pauses at step 6 -> comm [0, 1, 2, 3] is ALREADY Ready -> dispatches IMMEDIATELY on 4 GPUs!
        let reexp = c.apply(
            Tick(45),
            Event::JobPaused {
                job_id: JobId(1),
                state_bytes: 20 << 20,
                next_step: 6,
                total_steps: 20,
            },
        );
        assert!(reexp.iter().any(|x| matches!(
            x,
            Command::DispatchGangRank { job_id: JobId(1), rank: 0, world_size: 4, resume_checkpoint: true, .. }
        )));
    }

    #[test]
    fn unified_4gpu_full_gang_pause_for_4gpu_high_and_resume() {
        let mut c = boot(4, PairwiseTopology::NvSwitchFull, 48, 256);
        let mut reg = job(1, Priority::Normal, "minimax-h3", vec![1, 2, 4]);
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
        // 4-GPU Interactive pauses entire 4-GPU Normal gang (`[0,1,2,3] -> []`).
        let y = c.apply(Tick(20), Event::SubmitJob(job(2, Priority::Interactive, "high4", vec![4])));
        assert!(y.iter().any(|x| matches!(x, Command::YieldWorkerJob { job_id: JobId(1), reason, .. } if reason == "pause_for_higher_priority")));
        let p = c.apply(
            Tick(25),
            Event::JobPaused { job_id: JobId(1), state_bytes: 20 << 20, next_step: 4, total_steps: 20 },
        );
        // Comm [0,1,2,3] is already cached Ready -> Interactive 4-GPU dispatches immediately!
        assert!(p.iter().any(|x| matches!(x, Command::DispatchGangRank { job_id: JobId(2), rank: 0, world_size: 4, .. })));
        assert!(c.is_job_paused(JobId(1)));
        // Interactive finishes -> Normal immediately resumes on all 4 GPUs!
        let r = c.apply(Tick(40), Event::JobFinished { job_id: JobId(2), ok: true, detail: String::new() });
        assert!(r.iter().any(|x| matches!(
            x,
            Command::DispatchGangRank { job_id: JobId(1), rank: 0, world_size: 4, resume_checkpoint: true, .. }
        )));
    }

    #[test]
    fn unified_2gpu_opportunistic_expand_1_to_2_and_flex_yield() {
        // 1. 2 GPUs: GPU 0 busy with short job, H3 starts on GPU 1, GPU 0 frees -> H3 expands [1] -> [0, 1].
        let mut c = boot(2, PairwiseTopology::NvSwitchFull, 48, 128);
        warm(&mut c, 0, "minimax-h3", 40);
        warm(&mut c, 1, "minimax-h3", 40);
        let mut blk = job(1, Priority::Normal, "img", vec![1]);
        blk.preferred_gpus = vec![gpu(0)];
        assert_eq!(dispatched(&c.apply(Tick(10), Event::SubmitJob(blk))), vec![JobId(1)]);
        let mut h3 = job(2, Priority::Normal, "minimax-h3", vec![1, 2]);
        (h3.total_steps, h3.workload_tokens) = (Some(20), 60_000);
        assert_eq!(dispatched(&c.apply(Tick(11), Event::SubmitJob(h3))), vec![JobId(2)]);
        let _ = c.apply(
            Tick(12),
            Event::JobProgress { job_id: JobId(2), gpu: gpu(1), phase: StagePhase::Denoise, step_ms: Some(2_000), remaining_ms: Some(36_000) },
        );
        let fin1 = c.apply(Tick(15), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() });
        assert!(fin1.iter().any(|x| matches!(x, Command::YieldWorkerJob { job_id: JobId(2), gpu: g, reason, .. } if *g == gpu(1) && reason == "expand_into_idle_gpus")));
        assert_eq!(c.gpu_state(&gpu(0)), Some(&GpuState::DrainingForGang { target_job: JobId(2) }));
        let p = c.apply(Tick(18), Event::JobPaused { job_id: JobId(2), state_bytes: 20 << 20, next_step: 2, total_steps: 20 });
        let (_, _, exp_d) = finish_comm(&mut c, 19, &p);
        assert!(exp_d.iter().any(|x| matches!(
            x,
            Command::DispatchGangRank { job_id: JobId(2), rank: 0, world_size: 2, resume_checkpoint: true, .. }
        )));

        // 2. Batch yields immediately for Normal, and Normal never shrinks for peer Normal!
        let mut f = boot(2, PairwiseTopology::NvSwitchFull, 48, 128);
        let mut flex = job(10, Priority::Batch, "batch", vec![1, 2]);
        flex.total_steps = Some(20);
        let mf = f.apply(Tick(10), Event::SubmitJob(flex));
        let _ = finish_comm(&mut f, 11, &mf);
        let _ = f.apply(
            Tick(12),
            Event::JobProgress { job_id: JobId(10), gpu: gpu(0), phase: StagePhase::Denoise, step_ms: Some(2_000), remaining_ms: Some(36_000) },
        );
        let y_flex = f.apply(Tick(15), Event::SubmitJob(job(11, Priority::Normal, "user", vec![1, 2])));
        assert!(y_flex.iter().any(|x| matches!(x, Command::YieldWorkerJob { job_id: JobId(10), .. })));
    }

    /// An H3 render alone on GPU 1 with 18 of 20 steps left, 2 s each, when GPU 0 becomes idle. Returns whether it is
    /// to take GPU 0 too.
    fn gpu_0_becomes_idle(c: &mut Core, at: u64, id: u64) -> bool {
        let mut other = job(id, Priority::Normal, "img", vec![1]);
        other.preferred_gpus = vec![gpu(0)];
        let _ = c.apply(Tick(at), Event::SubmitJob(other));
        let mut h3 = job(id + 1, Priority::Normal, "minimax-h3", vec![1, 2]);
        (h3.total_steps, h3.workload_tokens) = (Some(20), 60_000);
        assert_eq!(dispatched(&c.apply(Tick(at), Event::SubmitJob(h3))), vec![JobId(id + 1)]);
        step(c, at + 4_000, id + 1, 1, 2_000, 36_000);
        let _ = c.apply(Tick(at + 4_001), Event::JobFinished { job_id: JobId(id), ok: true, detail: String::new() });
        c.running[&JobId(id + 1)].yielding_expand_target.is_some()
    }
    fn step(c: &mut Core, at: u64, id: u64, rank_0: u32, step_ms: u64, remaining_ms: u64) {
        let (step_ms, remaining_ms) = (Some(step_ms), Some(remaining_ms));
        let _ = c.apply(Tick(at), Event::JobProgress { job_id: JobId(id), gpu: gpu(rank_0), phase: StagePhase::Denoise, step_ms, remaining_ms });
    }

    /// The render of [`gpu_0_becomes_idle`] goes on with both GPUs, whose first step ends `first` ms after its last one
    /// alone, and is done.
    fn joins(c: &mut Core, at: u64, id: u64, first: u64) {
        let paused = Event::JobPaused { job_id: JobId(id + 1), state_bytes: 20 << 20, next_step: 2, total_steps: 20 };
        let cmds = c.apply(Tick(at + 6_100), paused);
        if dispatched(&cmds).is_empty() {
            let _ = finish_comm(c, at + 6_200, &cmds);
        }
        step(c, at + 4_000 + first, id + 1, 0, 1_600, 17_000);
        step(c, at + 5_000 + first, id + 1, 0, 1_000, 16_000);
        done(c, at + 6_000 + first, id + 1);
    }
    fn done(c: &mut Core, at: u64, id: u64) {
        let _ = c.apply(Tick(at), Event::JobFinished { job_id: JobId(id), ok: true, detail: String::new() });
    }

    /// A card reserved for a render that is about to spread is idle until then: a run sent meanwhile takes it, and the render goes on
    /// alone (cr-597).
    #[test]
    fn a_run_takes_the_card_a_render_is_only_about_to_spread_to() {
        for (priority, starts) in [(Priority::Interactive, true), (Priority::Normal, true), (Priority::Batch, false)] {
            let mut c = boot(2, PairwiseTopology::NvSwitchFull, 48, 128);
            assert!(gpu_0_becomes_idle(&mut c, 10, 1));
            let sent = c.apply(Tick(4_500), Event::SubmitJob(job(5, priority, "img", vec![1])));
            assert_eq!(dispatched(&sent), if starts { vec![JobId(5)] } else { vec![] }, "{priority:?}");
            let cmds = c.apply(Tick(6_100), paused(2));
            assert_eq!(dispatched(&cmds), if starts { vec![JobId(2)] } else { vec![] }, "{priority:?}: alone at once, or first the two cards are connected");
        }
    }
    fn paused(id: u64) -> Event {
        Event::JobPaused { job_id: JobId(id), state_bytes: 20 << 20, next_step: 2, total_steps: 20 }
    }

    /// A render that has told of no step yet, and one that just goes on again, are asked at once: each does a step before it looks, and the ask
    /// waits for that one alone (cl-1950).
    #[test]
    fn a_render_is_asked_to_pause_before_it_tells_of_a_step() {
        let mut c = boot(1, PairwiseTopology::SingleGpu, 48, 128);
        let asked = |cmds: &[Command]| cmds.iter().any(|cmd| matches!(cmd, Command::YieldWorkerJob { job_id: JobId(1), .. }));
        let ended = |id: u64| Event::JobFinished { job_id: JobId(id), ok: true, detail: String::new() };
        let _ = c.apply(Tick(10), Event::SubmitJob(JobSpec { total_steps: Some(8), ..job(1, Priority::Normal, "minimax-h3", vec![1]) }));
        assert!(asked(&c.apply(Tick(20), Event::SubmitJob(job(2, Priority::Interactive, "qwen4", vec![1])))));
        assert_eq!(dispatched(&c.apply(Tick(49_000), paused(1))), vec![JobId(2)]);
        assert_eq!(dispatched(&c.apply(Tick(50_000), ended(2))), vec![JobId(1)]);
        assert!(asked(&c.apply(Tick(50_200), Event::SubmitJob(job(3, Priority::Interactive, "qwen4", vec![1])))));
        // Its film is being made of the last step: that isn't stopped.
        let _ = c.apply(Tick(99_000), paused(1));
        let _ = c.apply(Tick(100_000), ended(3));
        let _ = c.apply(Tick(100_100), Event::JobProgress { job_id: JobId(1), gpu: gpu(0), phase: StagePhase::PeakDecode, step_ms: None, remaining_ms: None });
        assert!(!asked(&c.apply(Tick(100_200), Event::SubmitJob(job(4, Priority::Interactive, "qwen4", vec![1])))));
    }

    /// A picture of 12 s in all has maybe 7 s of steps: it's asked only once those are known to be more (cl-1950).
    #[test]
    fn a_short_render_is_asked_to_pause_only_once_its_steps_are_known() {
        let asked = |cmds: &[Command]| cmds.iter().any(|cmd| matches!(cmd, Command::YieldWorkerJob { job_id: JobId(1), .. }));
        for (whole_ms, steps_ms, at_once, later) in [(Some(12_000), 7_000, false, false), (Some(15_000), 11_000, false, true), (Some(16_000), 11_000, true, false), (None, 11_000, true, false)] {
            let mut c = boot(1, PairwiseTopology::SingleGpu, 48, 128);
            let _ = c.apply(Tick(10), Event::SubmitJob(JobSpec { total_steps: Some(40), estimated_one_gpu_ms: whole_ms, ..job(1, Priority::Normal, "qwen-image-2", vec![1]) }));
            assert_eq!(asked(&c.apply(Tick(20), Event::SubmitJob(job(2, Priority::Interactive, "qwen4", vec![1])))), at_once, "{whole_ms:?} in all");
            let step = Event::JobProgress { job_id: JobId(1), gpu: gpu(0), phase: StagePhase::Denoise, step_ms: Some(steps_ms / 40), remaining_ms: Some(steps_ms) };
            assert_eq!(asked(&c.apply(Tick(3_000), step)), later, "{whole_ms:?} in all, {steps_ms} ms of steps");
        }
    }

    /// An ask of somebody whose project is scope 7.
    fn ask(id: u64) -> JobSpec {
        JobSpec { scope_id: ScopeId(7), ..job(id, Priority::Interactive, "qwen4", vec![1]) }
    }
    fn hold(open: bool) -> Event {
        if open { Event::HoldOpened { hold: 1, scope: ScopeId(7) } } else { Event::HoldClosed { hold: 1 } }
    }
    fn ended(id: u64, ok: bool) -> Event {
        Event::JobFinished { job_id: JobId(id), ok, detail: String::new() }
    }
    /// Render 1 is paused for ask 2 of an open hold.
    fn paused_for_a_message(render: JobSpec) -> Core {
        let mut c = boot(1, PairwiseTopology::SingleGpu, 48, 128);
        let _ = c.apply(Tick(2), Event::FilesRoom { bytes: 24 * GIB });
        assert_eq!(dispatched(&c.apply(Tick(10), Event::SubmitJob(JobSpec { total_steps: Some(20), ..render }))), [JobId(1)]);
        let step = Event::JobProgress { job_id: JobId(1), gpu: gpu(0), phase: StagePhase::Denoise, step_ms: Some(5_000), remaining_ms: Some(90_000) };
        let _ = c.apply(Tick(5_010), step);
        assert!(c.apply(Tick(5_020), hold(true)).is_empty());
        assert!(c.apply(Tick(5_030), Event::SubmitJob(ask(2))).iter().any(|cmd| matches!(cmd, Command::YieldWorkerJob { job_id: JobId(1), .. })));
        assert_eq!(dispatched(&c.apply(Tick(10_010), paused(1))), [JobId(2)]);
        c
    }

    #[test]
    fn a_render_is_paused_once_for_all_the_asks_of_a_message() {
        let mut c = paused_for_a_message(job(1, Priority::Normal, "minimax-h3", vec![1]));
        for next in 3..8 {
            let at = 10_000 * next;
            assert_eq!(dispatched(&c.apply(Tick(at), ended(next - 1, true))), [], "before ask {next}");
            assert_eq!(dispatched(&c.apply(Tick(at + 200), Event::SubmitJob(ask(next)))), [JobId(next)]);
        }
        assert_eq!(dispatched(&c.apply(Tick(90_000), ended(7, true))), []);
        assert_eq!(dispatched(&c.apply(Tick(90_100), hold(false))), [JobId(1)]);
    }

    /// Whatever ends a message, or keeps its next ask from starting, the render goes on.
    #[test]
    fn a_render_never_stays_paused_for_an_ask_that_does_not_come() {
        let render = || job(1, Priority::Normal, "minimax-h3", vec![1]);
        let mut c = paused_for_a_message(render());
        assert_eq!(dispatched(&c.apply(Tick(20_000), ended(2, false))), [JobId(1)], "the ask failed");

        let mut c = paused_for_a_message(render());
        assert_eq!(dispatched(&c.apply(Tick(11_000), hold(false))), [], "the ask itself goes on");
        assert_eq!(dispatched(&c.apply(Tick(20_000), ended(2, true))), [JobId(1)], "the caller has gone");

        let mut c = paused_for_a_message(render());
        let _ = c.apply(Tick(20_000), ended(2, true));
        assert_eq!(dispatched(&c.apply(Tick(20_100), hold(false))), [JobId(1)]);
        assert_eq!(dispatched(&c.apply(Tick(20_200), Event::SubmitJob(ask(3)))), [], "an ask on its way as the hold ended waits as any does");

        let mut c = paused_for_a_message(JobSpec { files_bytes: 20 * GIB, ..render() });
        let _ = c.apply(Tick(20_000), ended(2, true));
        let next = c.apply(Tick(20_200), Event::SubmitJob(JobSpec { files_bytes: 10 * GIB, ..ask(3) }));
        assert_eq!(dispatched(&next), [JobId(1)], "the ask needs what the render holds");
    }

    #[test]
    fn a_card_is_kept_for_its_own_project_and_taken_by_any_other_ask_meanwhile() {
        let render = || job(1, Priority::Normal, "minimax-h3", vec![1]);
        let of_another = |id| JobSpec { scope_id: ScopeId(8), ..ask(id) };
        let mut c = paused_for_a_message(render());
        let _ = c.apply(Tick(20_000), ended(2, true));
        assert_eq!(dispatched(&c.apply(Tick(20_100), Event::SubmitJob(of_another(3)))), [JobId(3)]);
        assert_eq!(dispatched(&c.apply(Tick(21_000), ended(3, true))), [], "it's still kept");
        // Somebody else's computer asks as `Normal` (`Keys::trusts`), a chat's question too.
        let guest = JobSpec { priority: Priority::Normal, ..of_another(4) };
        assert_eq!(dispatched(&c.apply(Tick(21_050), Event::SubmitJob(guest))), [], "it waits like a render, until the message is through");
        assert_eq!(dispatched(&c.apply(Tick(21_100), hold(false))), [JobId(1)]);
        assert_eq!(dispatched(&c.apply(Tick(90_000), ended(1, true))), [JobId(4)]);
    }

    #[test]
    fn only_an_interactive_ask_keeps_a_card() {
        let mut c = boot(1, PairwiseTopology::SingleGpu, 48, 128);
        let _ = c.apply(Tick(5), hold(true));
        let _ = c.apply(Tick(10), Event::SubmitJob(JobSpec { priority: Priority::Normal, ..ask(2) }));
        assert_eq!(dispatched(&c.apply(Tick(20), Event::SubmitJob(job(1, Priority::Normal, "minimax-h3", vec![1])))), []);
        assert_eq!(dispatched(&c.apply(Tick(10_000), ended(2, true))), [JobId(1)]);
    }

    /// Of two cards the render has one meanwhile, and takes the other back when the message is through.
    #[test]
    fn a_render_over_two_cards_goes_on_with_one_for_a_message() {
        let mut c = boot(2, PairwiseTopology::NvSwitchFull, 48, 128);
        let two = c.apply(Tick(10), Event::SubmitJob(JobSpec { total_steps: Some(20), ..job(1, Priority::Normal, "minimax-h3", vec![1, 2]) }));
        let _ = finish_comm(&mut c, 11, &two);
        let step = |at: u64| (Tick(at), Event::JobProgress { job_id: JobId(1), gpu: gpu(0), phase: StagePhase::Denoise, step_ms: Some(5_000), remaining_ms: Some(90_000) });
        let spreads = |cmds: &[Command]| cmds.iter().any(|cmd| matches!(cmd, Command::YieldWorkerJob { job_id: JobId(1), .. }));
        let (at, event) = step(5_010);
        let _ = c.apply(at, event);
        let _ = c.apply(Tick(5_020), hold(true));
        assert!(spreads(&c.apply(Tick(5_030), Event::SubmitJob(ask(2)))));
        let mut started = dispatched(&c.apply(Tick(10_010), paused(1)));
        started.sort();
        assert_eq!(started, [JobId(1), JobId(2)]);
        for next in 3..6 {
            let at = 10_000 * next;
            assert!(!spreads(&c.apply(Tick(at), ended(next - 1, true))), "before ask {next}");
            let (when, event) = step(at + 100);
            assert!(!spreads(&c.apply(when, event)));
            assert_eq!(dispatched(&c.apply(Tick(at + 200), Event::SubmitJob(ask(next)))), [JobId(next)]);
        }
        assert!(!spreads(&c.apply(Tick(60_000), ended(5, true))));
        assert!(spreads(&c.apply(Tick(60_100), hold(false))));
    }

    /// A job that needs both cards is sent before the render has spread, and after it a picture whose model no card holds: the render
    /// ends first, then the job has both.
    #[test]
    fn a_job_that_needs_both_cards_gets_them_after_the_render() {
        let mut c = boot(2, PairwiseTopology::NvSwitchFull, 48, 128);
        assert!(gpu_0_becomes_idle(&mut c, 10, 1));
        assert_eq!(dispatched(&c.apply(Tick(4_500), Event::SubmitJob(job(5, Priority::Normal, "wan", vec![2])))), vec![]);
        assert_eq!(dispatched(&c.apply(Tick(4_600), Event::SubmitJob(job(6, Priority::Normal, "flux2", vec![1])))), vec![]);
        let both = c.apply(Tick(6_100), paused(2));
        let _ = finish_comm(&mut c, 6_200, &both);
        assert_eq!(c.running[&JobId(2)].gang_gpus.len(), 2);
        let next = c.apply(Tick(40_000), Event::JobFinished { job_id: JobId(2), ok: true, detail: String::new() });
        let started = if dispatched(&next).is_empty() { finish_comm(&mut c, 40_100, &next).2 } else { next };
        assert_eq!(dispatched(&started), vec![JobId(5)]);
        assert_eq!(c.running[&JobId(5)].gang_gpus.len(), 2);
    }

    /// Pictures that come just then, one after the other: each costs the render at most one pause, and none while a picture has the card.
    #[test]
    fn a_render_is_paused_for_a_card_it_doesnt_get_only_so_often() {
        let mut c = boot(2, PairwiseTopology::NvSwitchFull, 48, 128);
        assert!(gpu_0_becomes_idle(&mut c, 10, 1));
        let (mut at, mut pauses) = (4_500, 0);
        for picture in 5..50 {
            assert_eq!(dispatched(&c.apply(Tick(at), Event::SubmitJob(job(picture, Priority::Normal, "img", vec![1])))), vec![JobId(picture)]);
            if c.running[&JobId(2)].yielding_expand_target.is_some() {
                pauses += 1;
                assert_eq!(dispatched(&c.apply(Tick(at + 1_000), paused(2))), vec![JobId(2)]);
            }
            step(&mut c, at + 3_000, 2, 1, 2_000, 36_000);
            assert!(c.running[&JobId(2)].yielding_expand_target.is_none(), "after {pauses} pauses");
            done(&mut c, at + 4_000, picture);
            at += 10_000;
        }
        assert_eq!(pauses, MAX_RESIZES_PER_JOB);
    }

    #[test]
    fn what_a_join_cost_decides_about_the_next_ones() {
        let mut c = boot(2, PairwiseTopology::NvSwitchFull, 48, 128);
        let (mut at, mut id) = (0, 1);
        // Renders until one takes GPU 0 too, whose first step with it then ends after `first` ms.
        let mut alone_before_a_join = |c: &mut Core, first: u64| {
            for alone in 0..100 {
                (at, id) = (at + 1_000_000, id + 2);
                if gpu_0_becomes_idle(c, at, id) {
                    joins(c, at, id, first);
                    return alone;
                }
                done(c, at + 40_000, id + 1);
            }
            panic!("no join in 100 renders, at {:?}", c.join_ms)
        };
        let h3 = ("minimax-h3".to_owned(), true);
        // The first time, the GPUs have to be connected, which isn't part of every join.
        assert_eq!(alone_before_a_join(&mut c, 22_000), 0);
        assert!(c.join_ms.is_empty());
        // 18 steps left can save 18 s at most, so after a join that cost 60 s the next renders stay alone, though not for good.
        assert_eq!(alone_before_a_join(&mut c, 61_000), 0);
        for _ in 0..3 {
            assert_eq!(c.join_ms[&h3], 60_000);
            let alone = alone_before_a_join(&mut c, 61_000);
            assert!((5..20).contains(&alone), "{alone} renders alone");
        }
        alone_before_a_join(&mut c, 9_000);
        assert_eq!(c.join_ms[&h3], 8_000);
        assert_eq!(alone_before_a_join(&mut c, 9_000), 0);
    }

    #[test]
    fn a_join_cost_counts_only_where_it_decides() {
        let h3 = |cold| ("minimax-h3".to_owned(), cold);
        // The only idle GPU goes to a render with more left, so it isn't its cost that keeps H3 from it.
        let mut c = boot(3, PairwiseTopology::NvSwitchFull, 48, 128);
        c.join_ms.insert(h3(true), 60_000);
        for (id, model) in [(1, "img"), (2, "minimax-h3"), (3, "wan")] {
            let mut render = job(id, Priority::Normal, model, vec![1]);
            (render.preferred_gpus, render.total_steps, render.workload_tokens) = (vec![gpu(id as u32 - 1)], Some(40), 60_000);
            assert_eq!(dispatched(&c.apply(Tick(100_000), Event::SubmitJob(render))), vec![JobId(id)]);
        }
        for (id, remaining_ms) in [(2, 36_000), (3, 70_000)] {
            let spec = &mut c.running.get_mut(&JobId(id)).unwrap().spec;
            (spec.is_gang_capable, spec.allowed_widths) = (true, vec![1, 2]);
            step(&mut c, 104_000, id, id as u32 - 1, 2_000, remaining_ms);
        }
        done(&mut c, 104_001, 1);
        assert!(c.running[&JobId(3)].yielding_expand_target.is_some());
        assert_eq!(c.join_ms[&h3(true)], 60_000);

        // Of two GPUs to join, only GPU 0 has the model loaded: that's a join that loads, whatever one without loading cost.
        let mut c = boot(4, PairwiseTopology::NvSwitchFull, 48, 256);
        warm(&mut c, 0, "minimax-h3", 40);
        c.join_ms.insert(h3(false), 60_000);
        for id in [1, 2] {
            let mut other = job(id, Priority::Normal, "img", vec![1]);
            other.preferred_gpus = vec![gpu(id as u32 - 1)];
            let _ = c.apply(Tick(100_000), Event::SubmitJob(other));
        }
        let mut render = job(3, Priority::Normal, "minimax-h3", vec![2, 4]);
        (render.total_steps, render.workload_tokens) = (Some(20), 60_000);
        let cmds = c.apply(Tick(100_000), Event::SubmitJob(render));
        let _ = finish_comm(&mut c, 100_001, &cmds);
        assert_eq!(c.running[&JobId(3)].gang_gpus, vec![gpu(2), gpu(3)]);
        step(&mut c, 104_000, 3, 2, 2_000, 36_000);
        done(&mut c, 104_001, 1);
        done(&mut c, 104_002, 2);
        assert!(c.running[&JobId(3)].yielding_expand_target.is_some());
    }

    #[test]
    fn unified_cancel_while_paused_and_gpu_fault_while_paused_recovery() {
        // 1. Cancel-while-paused emits FailJob cleanly and removes from paused pool.
        let mut c = boot(1, PairwiseTopology::SingleGpu, 24, 64);
        let mut reg = job(1, Priority::Normal, "h3", vec![1]);
        reg.total_steps = Some(20);
        let _ = c.apply(Tick(10), Event::SubmitJob(reg));
        let _ = c.apply(Tick(11), Event::JobProgress { job_id: JobId(1), gpu: gpu(0), phase: StagePhase::Denoise, step_ms: Some(2_000), remaining_ms: Some(36_000) });
        let _ = c.apply(Tick(12), Event::SubmitJob(job(2, Priority::Interactive, "q", vec![1])));
        let _ = c.apply(Tick(13), Event::JobPaused { job_id: JobId(1), state_bytes: 20 << 20, next_step: 2, total_steps: 20 });
        assert!(c.is_job_paused(JobId(1)));
        let cancel_cmds = c.apply(Tick(14), Event::CancelJob { job_id: JobId(1), reason: "user_cancel".into() });
        assert_eq!(cancel_cmds, vec![Command::FailJob { job_id: JobId(1), reason: "user_cancel".into() }]);
        assert!(!c.is_job_paused(JobId(1)));
        assert_eq!(c.paused_len(), 0);

        // 2. GPU fault while paused: 2-GPU job paused for 2-GPU Interactive; GPU 1 faults while paused;
        //    Interactive fails on GPU 1 fault, and paused Job 1 AUTOMATICALLY resumes on surviving GPU 0!
        let mut f = boot(2, PairwiseTopology::NvSwitchFull, 48, 128);
        let mut reg2 = job(10, Priority::Normal, "h3", vec![1, 2]);
        reg2.total_steps = Some(20);
        let m = f.apply(Tick(10), Event::SubmitJob(reg2));
        let _ = finish_comm(&mut f, 11, &m);
        let _ = f.apply(Tick(12), Event::JobProgress { job_id: JobId(10), gpu: gpu(0), phase: StagePhase::Denoise, step_ms: Some(2_000), remaining_ms: Some(36_000) });
        let _ = f.apply(Tick(15), Event::SubmitJob(job(11, Priority::Interactive, "h2", vec![2])));
        let _ = f.apply(Tick(18), Event::JobPaused { job_id: JobId(10), state_bytes: 20 << 20, next_step: 4, total_steps: 20 });
        assert!(f.is_job_paused(JobId(10)));
        let fault_cmds = f.apply(Tick(20), Event::GpuFault { gpu: gpu(1), reason: "xid_79".into() });
        assert!(fault_cmds.iter().any(|x| matches!(x, Command::FailJob { job_id: JobId(11), .. })));
        assert!(!fault_cmds.iter().any(|x| matches!(x, Command::FailJob { job_id: JobId(10), .. })), "paused job must survive GPU-1 fault");
        assert!(fault_cmds.iter().any(|x| matches!(
            x,
            Command::DispatchGangRank { job_id: JobId(10), gpu: g, world_size: 1, resume_checkpoint: true, .. }
                if *g == gpu(0)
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
            (6, 100, Priority::Normal, "h3"),
            (7, 101, Priority::Interactive, "q"),
            (8, 102, Priority::Interactive, "q"),
        ] {
            let _ = c.apply(Tick(t), Event::SubmitJob(job(id, p, m, vec![1])));
        }
        c.gpus.get_mut(&gpu(0)).unwrap().state = GpuState::Healthy { idle_since: Tick(9) };
        assert_eq!(dispatched(&c.apply(Tick(10), Event::GpuRecovered { gpu: gpu(1) })), vec![JobId(101), JobId(100)]);

        let mut bg = boot(1, PairwiseTopology::SingleGpu, 48, 64);
        for (t, id, p, m) in [
            (0, 1, Priority::Normal, "m"),
            (1, 2, Priority::Batch, "bg"),
            (120_001, 3, Priority::Interactive, "q"),
        ] {
            let _ = bg.apply(Tick(t), Event::SubmitJob(job(id, p, m, vec![1])));
        }
        assert_eq!(dispatched(&bg.apply(Tick(120_002), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() })), vec![JobId(2)]);

        let mut coal = boot(1, PairwiseTopology::SingleGpu, 48, 64);
        warm(&mut coal, 0, "A", 40);
        for (t, id, m) in [(10, 1, "A"), (11, 99, "B"), (12, 2, "A"), (13, 3, "A"), (14, 4, "A"), (15, 5, "A")] {
            let _ = coal.apply(Tick(t), Event::SubmitJob(job(id, Priority::Normal, m, vec![1])));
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
            let _ = age.apply(Tick(t), Event::SubmitJob(job(id, Priority::Normal, m, vec![1])));
        }
        assert_eq!(dispatched(&age.apply(Tick(60_020), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() })), vec![JobId(50)]);
    }

    #[test]
    fn gang_placement_islands_arbitrary_subsets_and_pro80_four_gpu_expansion() {
        let mut isl = boot(4, PairwiseTopology::NvLinkIslands { islands: vec![vec![gpu(0), gpu(1)], vec![gpu(2), gpu(3)]] }, 80, 128);
        let _ = isl.apply(Tick(5), Event::SubmitJob(job(1, Priority::Normal, "te", vec![1])));
        assert!(isl.apply(Tick(6), Event::SubmitJob(job(2, Priority::Normal, "h3", vec![2]))).iter().any(|c| matches!(c, Command::MintNcclUniqueId { gang_gpus, .. } if *gang_gpus == vec![gpu(2), gpu(3)])));
        for topo in [PairwiseTopology::NvSwitchFull, PairwiseTopology::PcieOnly] {
            let mut c = boot(4, topo, 80, 128);
            for (id, g) in [(1, gpu(0)), (2, gpu(3))] {
                let mut j = job(id, Priority::Normal, "x", vec![1]);
                j.preferred_gpus = vec![g];
                let _ = c.apply(Tick(5), Event::SubmitJob(j));
            }
            assert!(c.apply(Tick(6), Event::SubmitJob(job(3, Priority::Normal, "h3", vec![2]))).iter().any(|c| matches!(c, Command::MintNcclUniqueId { gang_gpus, .. } if *gang_gpus == vec![gpu(1), gpu(2)])));
        }
        let mut p80 = boot(4, PairwiseTopology::NvSwitchFull, 80, 128);
        for (i, m) in [(0, "minimax-h3"), (1, "minimax-h3"), (2, "qwen4"), (3, "qwen4")] {
            warm(&mut p80, i, m, 60);
        }
        let mut h3 = job(7, Priority::Normal, "minimax-h3", vec![1, 2, 4]);
        (h3.estimated_one_gpu_ms, h3.workload_tokens, h3.cold_load_ms) = (Some(120_000), 60_000, 5_000);
        assert!(p80.apply(Tick(10), Event::SubmitJob(h3)).iter().any(|c| matches!(c, Command::MintNcclUniqueId { gang_gpus, .. } if *gang_gpus == vec![gpu(0), gpu(1), gpu(2), gpu(3)])));
    }

    #[test]
    fn safe_gang_drain_barrier_never_starves_on_impossible_width4() {
        let mut c = boot(4, PairwiseTopology::NvSwitchFull, 24, 32);
        let _ = c.apply(Tick(5), Event::GpuFault { gpu: gpu(3), reason: "xid".into() });
        for (t, id, w) in [(6, 1, 1), (7, 2, 4)] {
            let _ = c.apply(Tick(t), Event::SubmitJob(job(id, Priority::Normal, "m", vec![w])));
        }
        assert!(!matches!(c.gpu_state(&gpu(1)), Some(GpuState::DrainingForGang { .. })));
        assert_eq!(dispatched(&c.apply(Tick(8), Event::SubmitJob(job(3, Priority::Batch, "s", vec![1])))), vec![JobId(3)]);
        let mut c2 = boot(2, PairwiseTopology::NvSwitchFull, 80, 32);
        for (t, id, w) in [(5, 1, 1), (6, 2, 2)] {
            let _ = c2.apply(Tick(t), Event::SubmitJob(job(id, Priority::Normal, "m", vec![w])));
        }
        assert_eq!(c2.gpu_state(&gpu(1)), Some(&GpuState::DrainingForGang { target_job: JobId(2) }));
        assert!(c2.apply(Tick(7), Event::SubmitJob(job(3, Priority::Normal, "w1", vec![1]))).is_empty());
        assert_eq!(dispatched(&c2.apply(Tick(8), Event::GpuFault { gpu: gpu(0), reason: "lost".into() })), vec![JobId(3)]);
    }

    #[test]
    fn lazy_comm_registry_caching_double_reserve_guard_and_init_failed_recovery() {
        for prio in [Priority::Interactive, Priority::Normal, Priority::Batch] {
            let mut g = boot(4, PairwiseTopology::NvSwitchFull, 80, 128);
            let mut j = job(1, prio, "h3", vec![2]);
            j.preferred_gpus = vec![gpu(0), gpu(1)];
            assert_eq!(g.apply(Tick(5), Event::SubmitJob(j)).len(), 1);
            warm(&mut g, 2, "q", 60);
            assert_eq!((g.gpu_state(&gpu(2)), g.gpu_state(&gpu(3))), (Some(&GpuState::Healthy { idle_since: Tick(1) }), Some(&GpuState::Healthy { idle_since: Tick(1) })));
        }
        let mut c = boot(4, PairwiseTopology::NvSwitchFull, 80, 128);
        let mut g1 = job(1, Priority::Normal, "h3", vec![2]);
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

        let (mut ga, mut gb) = (job(20, Priority::Normal, "h3", vec![2]), job(21, Priority::Normal, "h3", vec![2]));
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
            let mut j = job(id, Priority::Normal, "h3", vec![2]);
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
        let mut g4 = job(1, Priority::Normal, "h3", vec![4]);
        (g4.per_rank_host_ram_bytes, g4.shared_slab_key, g4.shared_slab_bytes) = (2 * GIB, Some("slab-h3".into()), 16 * GIB);
        let c1 = c.apply(Tick(10), Event::SubmitJob(g4));
        assert_eq!(c.reserved_host_ram_bytes(), 24 * GIB);
        let (_, _, disp) = finish_comm(&mut c, 11, &c1);
        assert_eq!(disp.iter().filter(|x| matches!(x, Command::AttachSharedSlab { slab_id, .. } if slab_id == "slab-h3")).count(), 4);
        let (mut j3, mut j4) = (job(3, Priority::Normal, "good", vec![1]), job(4, Priority::Normal, "good", vec![1]));
        (j3.shared_slab_key, j3.shared_slab_bytes, j4.shared_slab_key, j4.shared_slab_bytes) = (Some("slab-qwen".into()), 20 * GIB, Some("slab-qwen".into()), 20 * GIB);
        for (t, j) in [(13, job(2, Priority::Normal, "bad", vec![1])), (14, j3), (14, j4)] {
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
            (Tick(0), Event::BootTopology { gpus: vec![GpuDeviceInfo { gpu: gpu(0), ordinal: 0, total_vram_bytes: 80 * GIB }], topology: PairwiseTopology::SingleGpu, host_budget_limit_bytes: 64 * GIB, external_lease_required: false }),
            (Tick(1), Event::WorkerRegistered { gpu: gpu(0), worker_incarnation: 1, step_yield: true, nccl_version: 23203 }),
            (Tick(2), Event::SubmitJob(job(1, Priority::Normal, "m", vec![1]))),
            (Tick(3), Event::JobProgress { job_id: JobId(1), gpu: gpu(0), phase: StagePhase::Denoise, step_ms: Some(1_500), remaining_ms: Some(18_000) }),
            (Tick(4), Event::SubmitJob(job(2, Priority::Interactive, "q", vec![1]))),
            (Tick(5), Event::JobPaused { job_id: JobId(1), state_bytes: 20 << 20, next_step: 2, total_steps: 14 }),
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
        let mut g01 = job(1, Priority::Normal, "h3", vec![2]);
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

        let mut g02 = job(3, Priority::Normal, "h3", vec![2]);
        g02.preferred_gpus = vec![gpu(0), gpu(2)];
        let m2 = c.apply(Tick(30), Event::SubmitJob(g02));
        let (cid3, gen3, _) = finish_comm(&mut c, 31, &m2);
        let _ = c.apply(Tick(35), Event::JobFinished { job_id: JobId(3), ok: true, detail: String::new() });

        let mut g03 = job(4, Priority::Normal, "h3", vec![2]);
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
        let _ = c.apply(Tick(10), Event::SubmitJob(job(1, Priority::Normal, "m", vec![1])));
        let mut forced = job(2, Priority::Normal, "h3", vec![2]);
        (forced.workload_tokens, forced.explicit_width) = (1_024, true);
        let _ = c.apply(Tick(11), Event::SubmitJob(forced));
        assert_eq!(c.gpu_state(&gpu(1)), Some(&GpuState::DrainingForGang { target_job: JobId(2) }));
        let fin = c.apply(Tick(12), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() });
        assert!(fin.iter().any(|x| matches!(x, Command::MintNcclUniqueId { gang_gpus, .. } if *gang_gpus == vec![gpu(0), gpu(1)])));

        let mut c2 = boot(2, PairwiseTopology::NvSwitchFull, 80, 128);
        let _ = c2.apply(Tick(10), Event::SubmitJob(job(1, Priority::Normal, "m", vec![1])));
        let mut auto_j = job(2, Priority::Normal, "h3", vec![1, 2]);
        auto_j.workload_tokens = 1_024;
        let auto_disp = c2.apply(Tick(11), Event::SubmitJob(auto_j));
        assert_eq!(dispatched(&auto_disp), vec![JobId(2)]);
        assert!(!matches!(c2.gpu_state(&gpu(1)), Some(GpuState::DrainingForGang { .. })));

        let mut t = boot(1, PairwiseTopology::SingleGpu, 80, 64);
        assert!(!t.gpu_status_overlays()[&gpu(0)].telemetry_reported);
        let _ = t.apply(Tick(10), Event::SubmitJob(job(1, Priority::Normal, "h3", vec![1])));
        let _ = t.apply(Tick(11), Event::ResidencyReport { gpu: gpu(0), worker_incarnation: 1, residency: GpuResidency { gpu: gpu(0), local_ordinal: 0, worker_incarnation: 1, nvml_free_bytes: 0, varena_reclaimable_bytes: 0, host_ram_used_bytes: 8 * GIB, ..Default::default() } });
        let _ = t.apply(Tick(12), Event::WarmModelsUpdated { gpu: gpu(0), worker_incarnation: 1, warm_models: vec!["qwen4".into()] });
        let ov = &t.gpu_status_overlays()[&gpu(0)];
        assert_eq!((ov.telemetry_reported, ov.nvml_free_bytes, ov.varena_reclaimable_bytes, ov.host_ram_used_bytes, ov.tier1_capable, ov.warm_models.as_slice()), (true, 0, 0, 8 * GIB, false, &["qwen4".to_owned()][..]));
    }

    #[test]
    fn cr445_review_driver_refresh_is_not_worker_residency() {
        let mut core = boot(1, PairwiseTopology::SingleGpu, 16, 64);
        core.apply(Tick(10), Event::NvmlFreeUpdated { gpu: gpu(0), worker_incarnation: 1, nvml_free_bytes: Some(12 * GIB), others_bytes: None, clear_reclaimable: true });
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
        let mut j0 = job(1, Priority::Normal, "m", vec![1]);
        j0.preferred_gpus = vec![gpu(0)];
        let mut j2 = job(2, Priority::Normal, "m", vec![1]);
        j2.preferred_gpus = vec![gpu(2)];
        assert_eq!(dispatched(&c.apply(Tick(5), Event::SubmitJob(j0))), vec![JobId(1)]);
        assert_eq!(dispatched(&c.apply(Tick(6), Event::SubmitJob(j2))), vec![JobId(2)]);
        assert!(c.apply(Tick(7), Event::SubmitJob(job(3, Priority::Normal, "h3", vec![2]))).is_empty());
        assert_eq!(c.gpu_state(&gpu(1)), Some(&GpuState::DrainingForGang { target_job: JobId(3) }));
        let fin = c.apply(Tick(10), Event::JobFinished { job_id: JobId(2), ok: true, detail: String::new() });
        assert!(fin.iter().any(|x| matches!(x, Command::MintNcclUniqueId { gang_gpus, .. } if *gang_gpus == vec![gpu(2), gpu(3)])));
        assert_eq!(c.gpu_state(&gpu(1)), Some(&GpuState::Healthy { idle_since: Tick(10) }));
        let d4 = c.apply(Tick(11), Event::SubmitJob(job(4, Priority::Normal, "q", vec![1])));
        assert!(d4.iter().any(|x| matches!(x, Command::DispatchGangRank { job_id: JobId(4), gpu: g, .. } if *g == gpu(1))));
        let mint_cmd: Vec<Command> = fin.into_iter().filter(|x| matches!(x, Command::MintNcclUniqueId { .. })).collect();
        let _ = finish_comm(&mut c, 12, &mint_cmd);
        assert!(matches!(c.gpu_state(&gpu(2)), Some(GpuState::Busy { job_id: JobId(3), .. })));
        assert!(matches!(c.gpu_state(&gpu(3)), Some(GpuState::Busy { job_id: JobId(3), .. })));
    }

    #[test]
    fn p1_7_worker_registered_does_not_silently_clear_hardware_gpu_fault() {
        let mut c = Core::new();
        let _ = c.apply(Tick(0), Event::BootTopology { gpus: vec![GpuDeviceInfo { gpu: gpu(0), ordinal: 0, total_vram_bytes: 48 * GIB }], topology: PairwiseTopology::SingleGpu, host_budget_limit_bytes: 64 * GIB, external_lease_required: false });
        let _ = c.apply(Tick(1), Event::GpuFault { gpu: gpu(0), reason: "nvml_xid_79".into() });
        assert!(c.apply(Tick(2), Event::WorkerRegistered { gpu: gpu(0), worker_incarnation: 1, step_yield: true, nccl_version: 23203 }).is_empty());
        assert!(matches!(c.gpu_state(&gpu(0)), Some(GpuState::Out { reason }) if reason == "nvml_xid_79"));
        assert!(c.apply(Tick(3), Event::SubmitJob(job(1, Priority::Normal, "m", vec![1]))).is_empty());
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
        let mut qwen4 = job(10, Priority::Interactive, "qwen4-35b-a3b", vec![1]);
        qwen4.per_rank_vram_bytes = 24 * GIB;
        qwen4.per_rank_host_ram_bytes = 6 * GIB + 410 * MIB;
        assert_eq!(dispatched(&nagyunn.apply(Tick(3), Event::SubmitJob(qwen4))), vec![JobId(10)]);

        let mut pro46 = boot(1, PairwiseTopology::SingleGpu, 6, 24);
        let mut q8_32b = job(20, Priority::Interactive, "qwen-32b-q8", vec![1]);
        q8_32b.per_rank_vram_bytes = 4 * GIB;
        q8_32b.per_rank_host_ram_bytes = 37 * GIB + 512 * MIB;
        let fail_cmds = pro46.apply(Tick(4), Event::SubmitJob(q8_32b));
        assert!(fail_cmds.iter().any(|x| matches!(x, Command::FailJob { job_id: JobId(20), reason } if reason.contains("insufficient host RAM"))));

        let mut dual = boot(2, PairwiseTopology::PcieOnly, 32, 22);
        let mut bg = job(30, Priority::Normal, "flux2", vec![1]);
        bg.preferred_gpus = vec![gpu(1)];
        assert_eq!(dispatched(&dual.apply(Tick(5), Event::SubmitJob(bg))), vec![JobId(30)]);
        let _ = dual.apply(Tick(6), Event::ResidencyReport { gpu: gpu(1), worker_incarnation: 1, residency: GpuResidency { gpu: gpu(1), local_ordinal: 1, worker_incarnation: 1, nvml_free_bytes: 16 * GIB, host_ram_used_bytes: 16 * GIB, ..Default::default() } });
        let _ = dual.apply(Tick(7), Event::ResidencyReport { gpu: gpu(0), worker_incarnation: 1, residency: GpuResidency { gpu: gpu(0), local_ordinal: 0, worker_incarnation: 1, nvml_free_bytes: 28 * GIB, host_ram_used_bytes: 12 * GIB, ..Default::default() } });
        let mut llm7 = job(31, Priority::Normal, "qwen4", vec![1]);
        llm7.per_rank_host_ram_bytes = 7 * GIB;
        assert!(dual.apply(Tick(8), Event::SubmitJob(llm7)).is_empty());
        let drop_cmds = dual.apply(Tick(9), Event::ResidencyReport { gpu: gpu(1), worker_incarnation: 1, residency: GpuResidency { gpu: gpu(1), local_ordinal: 1, worker_incarnation: 1, nvml_free_bytes: 28 * GIB, host_ram_used_bytes: 2 * GIB, ..Default::default() } });
        assert_eq!(dispatched(&drop_cmds), vec![JobId(31)]);
    }

    #[test]
    fn cr422_aborting_init_peer_blocks_placement_and_overlapping_comm_mint() {
        let mut c = boot(2, PairwiseTopology::NvSwitchFull, 24, 64);
        let mut gang = job(1, Priority::Normal, "h3", vec![2]);
        gang.preferred_gpus = vec![gpu(0), gpu(1)];
        let m = c.apply(Tick(10), Event::SubmitJob(gang));
        let (cid, cgen) = match &m[0] { Command::MintNcclUniqueId { comm_id, comm_generation, .. } => (*comm_id, *comm_generation), o => panic!("{o:?}") };
        let _ = c.apply(Tick(11), Event::NcclUniqueIdMinted { comm_id: cid, comm_generation: cgen, gang_gpus: vec![gpu(0), gpu(1)], unique_id_b64: "U".into(), worker_incarnation: 1 });
        assert!(c.apply(Tick(12), Event::SubmitJob(job(2, Priority::Normal, "birefnet", vec![1]))).is_empty());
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
        let mut run2 = job(2, Priority::Normal, "flux3-klein", vec![1]);
        run2.per_rank_vram_bytes = 10_500 * MIB;
        let d2 = c.apply(Tick(10), Event::SubmitJob(run2));
        assert!(d2.iter().any(|cmd| matches!(cmd, Command::DispatchGangRank { job_id: JobId(2), gpu: g, .. } if *g == gpu(0))));
        let _ = c.apply(Tick(20), Event::JobFinished { job_id: JobId(2), ok: true, detail: String::new() });
        let _ = c.apply(Tick(21), rep(1, 1760 * MIB, 10_066 * MIB, 2 * GIB, Some("flux3-klein")));
        let mut run3 = job(3, Priority::Normal, "qwen-image-2.1", vec![1]);
        run3.per_rank_vram_bytes = 10_500 * MIB;
        assert_eq!(dispatched(&c.apply(Tick(22), Event::SubmitJob(run3))), vec![JobId(3)]);

        let mut s = boot(1, PairwiseTopology::SingleGpu, 12, 64);
        let _ = s.apply(Tick(5), rep(0, 1760 * MIB, 4000 * MIB, 3 * GIB, Some("flux3-klein")));
        let mut j5 = job(5, Priority::Normal, "qwen-image-2.1", vec![1]);
        j5.per_rank_vram_bytes = 10_500 * MIB;
        j5.needs_vram_bytes = Some(10_500 * MIB);
        assert!(s.short_of_memory().is_empty());
        assert!(s.apply(Tick(6), Event::SubmitJob(j5)).is_empty());
        assert_eq!(s.short_of_memory(), BTreeMap::from([(JobId(5), (gpu(0), 5760 * MIB, 10_500 * MIB))]));
        let d5 = s.apply(Tick(7), Event::NvmlFreeUpdated { gpu: gpu(0), worker_incarnation: 1, nvml_free_bytes: Some(7000 * MIB), others_bytes: None, clear_reclaimable: false });
        assert_eq!(dispatched(&d5), vec![JobId(5)]);
        assert!(s.short_of_memory().is_empty());
    }

    /// A job takes less than it asks only where waiting would bring no more, and never less than the least it starts with.
    #[test]
    fn a_job_takes_less_memory_only_when_waiting_brings_no_more() {
        let holds = |c: &mut Core, n: u32, free: u64| c.apply(Tick(2), Event::NvmlFreeUpdated { gpu: gpu(n), worker_incarnation: 1, nvml_free_bytes: Some(free), others_bytes: None, clear_reclaimable: false });
        let asking = |id: u64| JobSpec { per_rank_vram_bytes: 4 * GIB, ..job(id, Priority::Normal, "m", vec![1]) };
        let sent = |cmds: &[Command]| cmds.iter().find_map(|c| match c { Command::DispatchGangRank { gpu, .. } => Some(gpu.clone()), _ => None });

        let mut c = boot(1, PairwiseTopology::SingleGpu, 6, 64);
        holds(&mut c, 0, LEAST_VRAM_BYTES - 1);
        assert!(c.apply(Tick(3), Event::SubmitJob(asking(1))).is_empty(), "less than the least it starts with");
        assert_eq!(c.short_of_memory(), BTreeMap::from([(JobId(1), (gpu(0), LEAST_VRAM_BYTES - 1, LEAST_VRAM_BYTES))]));
        assert_eq!(sent(&holds(&mut c, 0, 2 * GIB)), Some(gpu(0)), "all the card has, and it never started");
        // The GPU is busy, and has more once that ends.
        holds(&mut c, 0, GIB);
        assert!(c.apply(Tick(4), Event::SubmitJob(asking(2))).is_empty());
        assert!(c.short_of_memory().is_empty());

        let mut c = boot(2, PairwiseTopology::PcieOnly, 6, 64);
        holds(&mut c, 0, 2 * GIB);
        assert_eq!(sent(&c.apply(Tick(3), Event::SubmitJob(asking(1)))), Some(gpu(1)), "the other GPU has room");
        holds(&mut c, 1, GIB);
        assert!(c.apply(Tick(4), Event::SubmitJob(asking(2))).is_empty(), "the other GPU has room once it ends");
        c.apply(Tick(5), Event::JobFinished { job_id: JobId(2), ok: true, detail: String::new() });
        c.apply(Tick(5), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() });

        let mut c = boot(2, PairwiseTopology::PcieOnly, 6, 64);
        holds(&mut c, 0, 2 * GIB);
        holds(&mut c, 1, 3 * GIB);
        assert_eq!(sent(&c.apply(Tick(3), Event::SubmitJob(asking(1)))), Some(gpu(1)), "the GPU with the most");

        // One that needs all it asks waits for that.
        let mut c = boot(1, PairwiseTopology::SingleGpu, 6, 64);
        holds(&mut c, 0, 3 * GIB);
        assert!(c.apply(Tick(3), Event::SubmitJob(JobSpec { needs_vram_bytes: Some(4 * GIB), ..asking(1) })).is_empty());
        assert_eq!(c.short_of_memory(), BTreeMap::from([(JobId(1), (gpu(0), 3 * GIB, 4 * GIB))]));
    }

    /// What a parked parent could give back isn't counted for another job: that one waits for free memory alone.
    #[test]
    fn a_job_short_of_memory_beside_a_parked_parent_starts_once_it_is_free() {
        for need in [8 * GIB, 9 * GIB] {
            let mut c = boot(1, PairwiseTopology::SingleGpu, 24, 64);
            let mut parent = job(1, Priority::Normal, "parent", vec![1]);
            parent.per_rank_vram_bytes = GIB;
            assert_eq!(dispatched(&c.apply(Tick(2), Event::SubmitJob(parent))), vec![JobId(1)]);
            let residency = GpuResidency { gpu: gpu(0), worker_incarnation: 1, nvml_free_bytes: 2 * GIB, varena_reclaimable_bytes: 6 * GIB, ..Default::default() };
            c.apply(Tick(3), Event::ResidencyReport { gpu: gpu(0), worker_incarnation: 1, residency });
            c.apply(Tick(4), Event::ParentGpuReleased { job_id: JobId(1), grant_token: "t".into() });
            let mut other = job(2, Priority::Normal, "other", vec![1]);
            other.per_rank_vram_bytes = need;
            other.needs_vram_bytes = Some(need);
            assert!(c.apply(Tick(5), Event::SubmitJob(other)).is_empty());
            assert_eq!(c.short_of_memory(), BTreeMap::from([(JobId(2), (gpu(0), 2 * GIB, need))]));
            let read = Event::NvmlFreeUpdated { gpu: gpu(0), worker_incarnation: 1, nvml_free_bytes: Some(need), others_bytes: None, clear_reclaimable: false };
            assert_eq!(dispatched(&c.apply(Tick(6), read)), vec![JobId(2)]);
        }
    }

    #[test]
    fn parked_rank_cannot_join_a_gang_even_with_a_warm_communicator() {
        for cached in [false, true] {
            let mut c = boot(2, PairwiseTopology::PcieOnly, 24, 64);
            if cached {
                let mint = c.apply(Tick(2), Event::SubmitJob(job(10, Priority::Normal, "warm", vec![2])));
                let (_, _, run) = finish_comm(&mut c, 3, &mint);
                assert_eq!(dispatched(&run), vec![JobId(10)]);
                c.apply(Tick(5), Event::JobFinished { job_id: JobId(10), ok: true, detail: String::new() });
            }
            c.apply(Tick(6), Event::SubmitJob(job(1, Priority::Normal, "parent", vec![1])));
            let release = c.apply(Tick(7), Event::ParentGpuReleased { job_id: JobId(1), grant_token: "t".into() });
            assert!(matches!(release.as_slice(), [Command::ParentGpuReleaseAck { ok: true, .. }]));
            let mut gang = job(2, Priority::Normal, "video", vec![2]);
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
        let mut p = job(1, Priority::Interactive, "qwen", vec![1]);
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

        let mut child = job(3, Priority::Normal, "child", vec![1]);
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
            let mut s = job(id, Priority::Interactive, "qwen35-9b", vec![1]);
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
        assert_eq!(dispatched(&c.apply(Tick(10), Event::SubmitJob(job(1, Priority::Normal, "bg-img", vec![1])))), vec![JobId(1)]);
        for i in 0..10u64 {
            let prio = if i < 5 { Priority::Batch } else { Priority::Normal };
            assert!(c.apply(Tick(20 + i), Event::SubmitJob(job(10 + i, prio, "bg-img", vec![1]))).is_empty());
        }
        assert_eq!(dispatched(&c.apply(Tick(70), Event::SubmitJob(job(100, Priority::Interactive, "int", vec![1])))), vec![]);
        assert_eq!(dispatched(&c.apply(Tick(80), Event::JobFinished { job_id: JobId(1), ok: true, detail: String::new() })), vec![JobId(100)]);

        // Hang 1: oversized grandchild of parked parent fails cleanly.
        let mut h1 = boot(1, PairwiseTopology::SingleGpu, 24, 64);
        let _ = h1.apply(Tick(1), Event::SubmitJob(job(1, Priority::Normal, "parent", vec![1])));
        let _ = h1.apply(Tick(2), Event::ResidencyReport { gpu: gpu(0), worker_incarnation: 1, residency: GpuResidency { gpu: gpu(0), worker_incarnation: 1, nvml_free_bytes: 6 * GIB, varena_pinned_bytes: 6 * GIB, varena_reclaimable_bytes: 12 * GIB, ..Default::default() } });
        let _ = h1.apply(Tick(3), Event::ParentGpuReleased { job_id: JobId(1), grant_token: "t-h1".into() });
        let mut gc = job(2, Priority::Normal, "big-gc", vec![1]);
        gc.caller_id = Some(JobId(1));
        gc.per_rank_vram_bytes = 10 * GIB;
        gc.needs_vram_bytes = Some(10 * GIB);
        assert!(h1.apply(Tick(4), Event::SubmitJob(gc)).iter().any(|x| matches!(x, Command::FailJob { job_id: JobId(2), reason } if reason.contains("insufficient GPU memory"))));

        // Hang 2: two parked parents holding 28/32 GiB host RAM break mutual deadlock cleanly.
        let mut h2 = boot(2, PairwiseTopology::PcieOnly, 24, 32);
        let mut p1 = job(1, Priority::Normal, "p1", vec![1]);
        p1.preferred_gpus = vec![gpu(0)];
        let mut p2 = job(2, Priority::Normal, "p2", vec![1]);
        p2.preferred_gpus = vec![gpu(1)];
        let _ = h2.apply(Tick(1), Event::SubmitJob(p1));
        let _ = h2.apply(Tick(2), Event::SubmitJob(p2));
        for n in 0..2u32 {
            let _ = h2.apply(Tick(3), Event::ResidencyReport { gpu: gpu(n), worker_incarnation: 1, residency: GpuResidency { gpu: gpu(n), local_ordinal: n, worker_incarnation: 1, nvml_free_bytes: 16 * GIB, host_ram_used_bytes: 14 * GIB, ..Default::default() } });
        }
        let _ = h2.apply(Tick(4), Event::ParentGpuReleased { job_id: JobId(1), grant_token: "t1".into() });
        let _ = h2.apply(Tick(5), Event::ParentGpuReleased { job_id: JobId(2), grant_token: "t2".into() });
        let mut c1 = job(10, Priority::Normal, "c1", vec![1]);
        (c1.caller_id, c1.per_rank_host_ram_bytes) = (Some(JobId(1)), 8 * GIB);
        assert!(h2.apply(Tick(6), Event::SubmitJob(c1)).is_empty());
        let mut c2 = job(20, Priority::Normal, "c2", vec![1]);
        (c2.caller_id, c2.per_rank_host_ram_bytes) = (Some(JobId(2)), 8 * GIB);
        assert!(h2.apply(Tick(7), Event::SubmitJob(c2)).iter().any(|x| matches!(x, Command::FailJob { job_id: JobId(20), reason } if reason.contains("insufficient host RAM"))));
        let _ = h2.apply(Tick(8), Event::ParentGpuReacquireRequested { job_id: JobId(2), grant_token: "t2".into() });
        assert_eq!(dispatched(&h2.apply(Tick(9), Event::JobFinished { job_id: JobId(2), ok: true, detail: String::new() })), vec![JobId(10)]);

        // Worker crash while parent parked holds GPU until standalone child drains.
        let mut cr = boot(1, PairwiseTopology::SingleGpu, 24, 64);
        let _ = cr.apply(Tick(1), Event::SubmitJob(job(1, Priority::Normal, "parent", vec![1])));
        let _ = cr.apply(Tick(2), Event::ParentGpuReleased { job_id: JobId(1), grant_token: "tok-crash".into() });
        let mut ch = job(2, Priority::Normal, "child", vec![1]);
        ch.caller_id = Some(JobId(1));
        assert_eq!(dispatched(&cr.apply(Tick(3), Event::SubmitJob(ch))), vec![JobId(2)]);
        assert!(cr.apply(Tick(4), Event::SubmitJob(job(3, Priority::Normal, "next", vec![1]))).is_empty());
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
        let mut reg = job(1, Priority::Normal, "qwen-image-2", vec![1]);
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
        let cmds = c.apply(Tick(20), Event::SubmitJob(job(2, Priority::Interactive, "qwen4", vec![1])));
        assert!(cmds.is_empty(), "non-yieldable job must never receive YieldWorkerJob: {cmds:?}");
        assert!(!c.is_job_yielding(JobId(1)));
    }

    #[test]
    fn external_arbiter_lease_gates_dispatch_caps_vram_filters_gpus_and_yields_via_resize_to_zero() {
        let mut c = boot(2, PairwiseTopology::NvSwitchFull, 24, 128);
        assert!(c.apply(Tick(5), Event::ExternalArbiterConfigured { required: true }).is_empty());

        // Job submitted without an active external lease stays queued (zero dispatches).
        let mut j1 = job(1, Priority::Normal, "h3", vec![1]);
        j1.per_rank_vram_bytes = 12 * GIB;
        j1.total_steps = Some(20);
        assert!(c.apply(Tick(10), Event::SubmitJob(j1)).is_empty());
        assert_eq!((c.queued_len(), c.running_len()), (1, 0));

        // Grant restricts to GPU ordinal 1 with an 8 GiB VRAM cap: job dispatches on GPU 1 with 8 GiB budget.
        let granted = c.apply(
            Tick(12),
            Event::ExternalLeaseGranted(ExternalGpuLease {
                lease_id: "lease-a".into(),
                gpu_indices: vec![1],
                vram_cap_bytes: 8 * GIB,
                time_slice_ms: 30_000,
                ..Default::default()
            }),
        );
        assert_eq!(granted.len(), 1);
        match &granted[0] {
            Command::DispatchGangRank {
                job_id,
                gpu: assigned_gpu,
                vram_budget_bytes,
                resume_checkpoint,
                ..
            } => {
                assert_eq!(*job_id, JobId(1));
                assert_eq!(*assigned_gpu, gpu(1));
                assert_eq!(*vram_budget_bytes, 8 * GIB);
                assert!(!*resume_checkpoint);
            }
            other => panic!("expected DispatchGangRank on gpu 1, got {other:?}"),
        }

        // External arbiter requests Yield -> Core emits YieldWorkerJob (Resize W -> 0).
        let ycmds = c.apply(
            Tick(20),
            Event::ExternalLeaseYieldRequested {
                lease_id: "lease-a".into(),
                reason: "preempt".into(),
            },
        );
        assert!(ycmds.iter().any(|cmd| matches!(
            cmd,
            Command::YieldWorkerJob { job_id: JobId(1), gpu: g, .. } if *g == gpu(1)
        )));
        assert!(c.is_job_yielding(JobId(1)));

        // Worker pauses cleanly at step 4/20: job stays parked in `paused` (does NOT re-dispatch while yielding/unleased).
        let pcmds = c.apply(
            Tick(22),
            Event::JobPaused {
                job_id: JobId(1),
                state_bytes: 32 << 20,
                next_step: 4,
                total_steps: 20,
            },
        );
        assert!(pcmds.is_empty(), "must not re-dispatch while yielding lease: {pcmds:?}");
        assert_eq!((c.paused_len(), c.running_len()), (1, 0));

        assert!(
            c.apply(Tick(23), Event::ExternalLeaseReleased { lease_id: "lease-a".into() })
                .is_empty()
        );
        assert_eq!(c.paused_len(), 1);

        // Next grant moves to GPU 0 with a 10 GiB cap: paused job resumes with checkpoint on GPU 0!
        let resumed = c.apply(
            Tick(30),
            Event::ExternalLeaseGranted(ExternalGpuLease {
                lease_id: "lease-b".into(),
                gpu_indices: vec![0],
                vram_cap_bytes: 10 * GIB,
                time_slice_ms: 30_000,
                ..Default::default()
            }),
        );
        assert!(resumed.iter().any(|cmd| matches!(
            cmd,
            Command::DispatchGangRank {
                job_id: JobId(1),
                gpu: g,
                vram_budget_bytes,
                resume_checkpoint: true,
                ..
            } if *g == gpu(0) && *vram_budget_bytes == 10 * GIB
        )));
    }

    #[test]
    fn external_arbiter_gates_nccl_comm_bootstrap_and_aborts_on_yield() {
        let mut c = boot(2, PairwiseTopology::NvSwitchFull, 24, 128);
        assert!(c.apply(Tick(1), Event::ExternalArbiterConfigured { required: true }).is_empty());
        assert!(
            c.apply(
                Tick(2),
                Event::ExternalLeaseGranted(ExternalGpuLease {
                    lease_id: "lease-2gpu".into(),
                    gpu_indices: vec![0, 1],
                    vram_cap_bytes: 16 * GIB,
                    time_slice_ms: 30_000,
                    ..Default::default()
                }),
            )
            .is_empty()
        );

        // 2-GPU gang job initiates NCCL minting on lease-2gpu.
        let mut gang = job(10, Priority::Normal, "h3", vec![2]);
        gang.explicit_width = true;
        let mint_cmds = c.apply(Tick(5), Event::SubmitJob(gang));
        let (cid, cgen, gang_gpus) = match &mint_cmds[0] {
            Command::MintNcclUniqueId { comm_id, comm_generation, gang_gpus, .. } => {
                (*comm_id, *comm_generation, gang_gpus.clone())
            }
            other => panic!("expected MintNcclUniqueId, got {other:?}"),
        };

        // Advance to Initializing via NcclUniqueIdMinted.
        let init_cmds = c.apply(
            Tick(6),
            Event::NcclUniqueIdMinted {
                comm_id: cid,
                comm_generation: cgen,
                gang_gpus: gang_gpus.clone(),
                unique_id_b64: "U-1".into(),
                worker_incarnation: 1,
            },
        );
        assert_eq!(init_cmds.len(), 2);

        // Yield arrives while comm is mid-Initializing -> MUST abort peers and keep job queued!
        let ycmds = c.apply(
            Tick(7),
            Event::ExternalLeaseYieldRequested {
                lease_id: "lease-2gpu".into(),
                reason: "preempt".into(),
            },
        );
        assert!(ycmds.iter().any(|cmd| matches!(cmd, Command::AbortNcclComm { .. })));
        assert_eq!(c.running_len(), 0);
        assert_eq!(c.queued_len(), 1);

        // Late NcclCommReady arriving during yield MUST NOT dispatch the job unleased (`P0-2`)!
        for g in &gang_gpus {
            let late = c.apply(
                Tick(8),
                Event::NcclCommReady {
                    comm_id: cid,
                    comm_generation: cgen,
                    gang_gpus: gang_gpus.clone(),
                    gpu: g.clone(),
                    worker_incarnation: 1,
                    comm_vram_bytes: 64 << 20,
                },
            );
            assert!(dispatched(&late).is_empty(), "must never dispatch on late NcclCommReady while yielding: {late:?}");
        }
        assert_eq!(c.running_len(), 0);
        assert_eq!(c.queued_len(), 1);
    }

    /// `n` GPUs of 24 GiB, the first `leased` of them leased with `cap_gib` each.
    fn leased(n: u32, leased: u32, cap_gib: u64) -> Core {
        let mut c = boot(n, PairwiseTopology::NvSwitchFull, 24, 128);
        let _ = c.apply(Tick(2), Event::ExternalArbiterConfigured { required: true });
        let _ = c.apply(Tick(3), grant("lease-a", leased, cap_gib));
        c
    }
    fn grant(lease_id: &str, gpus: u32, cap_gib: u64) -> Event {
        Event::ExternalLeaseGranted(ExternalGpuLease { lease_id: lease_id.into(), gpu_indices: (0..gpus).collect(), vram_cap_bytes: cap_gib * GIB, time_slice_ms: 0, ..Default::default() })
    }
    fn called_by(caller: u64, mut spec: JobSpec) -> JobSpec {
        spec.caller_id = Some(JobId(caller));
        spec
    }
    fn asked_back() -> Event {
        Event::ExternalLeaseYieldRequested { lease_id: "lease-a".into(), reason: "turn".into() }
    }
    fn parks(id: u64) -> Event {
        Event::ParentGpuReleased { job_id: JobId(id), grant_token: "t".into() }
    }
    fn ends(id: u64) -> Event {
        Event::JobFinished { job_id: JobId(id), ok: true, detail: String::new() }
    }
    fn asked_to_pause(cmds: &[Command]) -> Vec<JobId> {
        cmds.iter().filter_map(|cmd| if let Command::YieldWorkerJob { job_id, .. } = cmd { Some(*job_id) } else { None }).collect()
    }

    /// A lease of just what was asked for has room for the run and for what its worker takes.
    #[test]
    fn a_lease_of_the_least_asked_for_has_room_for_the_run() {
        const MIB: u64 = 1 << 20;
        let mut c = leased(1, 0, 0);
        let _ = c.apply(Tick(4), Event::ExternalLeaseReleased { lease_id: "lease-a".into() });
        let mut small = job(1, Priority::Normal, "birefnet", vec![1]);
        (small.per_rank_vram_bytes, small.needs_vram_bytes) = (1_203 * MIB, Some(1_203 * MIB));
        assert!(dispatched(&c.apply(Tick(5), Event::SubmitJob(small))).is_empty());
        let least = c.external_lease_request_spec().unwrap().min_vram_bytes;
        let of = |cap| Event::ExternalLeaseGranted(ExternalGpuLease { lease_id: "lease-b".into(), gpu_indices: vec![0], vram_cap_bytes: cap, time_slice_ms: 0, ..Default::default() });
        let mut short = c.clone();
        assert!(dispatched(&short.apply(Tick(6), of(least - MIB))).is_empty() && short.held_external_lease_insufficient_for_waiting());
        assert_eq!(dispatched(&c.apply(Tick(6), of(least))), [JobId(1)]);
        assert_eq!(least, 1_203 * MIB + LEAST_VRAM_BYTES);

        // One that needs nearly the whole GPU asks for no more than there is, and runs.
        let mut c = leased(1, 0, 0);
        let _ = c.apply(Tick(4), Event::ExternalLeaseReleased { lease_id: "lease-a".into() });
        let mut large = job(2, Priority::Normal, "h3", vec![1]);
        (large.per_rank_vram_bytes, large.needs_vram_bytes) = (24_269 * MIB, Some(24_269 * MIB));
        assert!(dispatched(&c.apply(Tick(5), Event::SubmitJob(large))).is_empty());
        let least = c.external_lease_request_spec().unwrap().min_vram_bytes;
        assert_eq!(least, 24 * GIB);
        assert_eq!(dispatched(&c.apply(Tick(6), of(least))), [JobId(2)]);

        // A limit above what a small GPU has is no room there: 11.8 GiB fit neither its 8 nor the 11.5 that 12 leave on the other.
        let mut c = leased(2, 2, 12);
        c.gpus.values_mut().find(|r| r.ordinal == 0).unwrap().total_vram = 8 * GIB;
        let mut between = job(3, Priority::Normal, "h3", vec![1]);
        (between.per_rank_vram_bytes, between.needs_vram_bytes) = (12_083 * MIB, Some(12_083 * MIB));
        assert!(dispatched(&c.apply(Tick(4), Event::SubmitJob(between))).is_empty());
        assert!(c.held_external_lease_insufficient_for_waiting());
    }

    /// The GPU is asked back while a run waits for one that it called: both end first, with what it calls after that, and nothing else starts.
    #[test]
    fn a_lease_asked_back_lets_a_parent_end_with_what_it_calls() {
        let mut c = leased(1, 1, 24);
        assert_eq!(dispatched(&c.apply(Tick(5), Event::SubmitJob(job(1, Priority::Normal, "parent", vec![1])))), [JobId(1)]);
        let _ = c.apply(Tick(6), parks(1));
        assert_eq!(dispatched(&c.apply(Tick(7), Event::SubmitJob(called_by(1, job(2, Priority::Normal, "a", vec![1]))))), [JobId(2)]);
        assert!(dispatched(&c.apply(Tick(8), Event::SubmitJob(called_by(1, job(3, Priority::Normal, "b", vec![1]))))).is_empty());
        assert!(dispatched(&c.apply(Tick(9), Event::SubmitJob(job(9, Priority::Interactive, "stranger", vec![1])))).is_empty());

        let cmds = c.apply(Tick(10), asked_back());
        assert!(asked_to_pause(&cmds).is_empty() && dispatched(&cmds).is_empty(), "{cmds:?}");
        assert_eq!(dispatched(&c.apply(Tick(11), ends(2))), [JobId(3)], "one that waited already");
        assert!(dispatched(&c.apply(Tick(12), Event::SubmitJob(called_by(1, job(4, Priority::Batch, "c", vec![1]))))).is_empty());
        assert_eq!(dispatched(&c.apply(Tick(13), ends(3))), [JobId(4)], "one that was called only then, before a more urgent stranger");
        assert!(dispatched(&c.apply(Tick(14), ends(4))).is_empty());
        let back = c.apply(Tick(15), Event::ParentGpuReacquireRequested { job_id: JobId(1), grant_token: "t".into() });
        assert!(matches!(back.as_slice(), [Command::ParentGpuReacquired { job_id: JobId(1), .. }]), "{back:?}");
        assert!(dispatched(&c.apply(Tick(16), ends(1))).is_empty());
        assert_eq!((c.running_len(), c.queued_len()), (0, 1));

        assert!(c.apply(Tick(17), Event::ExternalLeaseReleased { lease_id: "lease-a".into() }).is_empty());
        assert_eq!(dispatched(&c.apply(Tick(18), grant("lease-b", 1, 24))), [JobId(9)]);
    }

    /// Runs that wait while their GPU is out of service run once it's back, after its worker ended or a fault that passes: the lease is as
    /// large as before.
    #[test]
    fn a_gpu_that_comes_back_makes_no_lease_too_small() {
        let gone = [Event::WorkerExited { gpu: gpu(0), worker_incarnation: 1, reason: "sigsegv".into() }, Event::GpuFault { gpu: gpu(0), reason: "another program has it".into() }];
        let back = [Event::WorkerRegistered { gpu: gpu(0), worker_incarnation: 2, step_yield: true, nccl_version: 23203 }, Event::GpuRecovered { gpu: gpu(0) }];
        for (gone, back) in gone.into_iter().zip(back) {
            let mut c = leased(1, 1, 24);
            for id in 1..4 {
                let _ = c.apply(Tick(4 + id), Event::SubmitJob(job(id, Priority::Normal, "a", vec![1])));
            }
            let ended = c.apply(Tick(9), gone);
            assert!(ended.iter().any(|cmd| matches!(cmd, Command::FailJob { job_id: JobId(1), .. })), "{ended:?}");
            assert_eq!((c.running_len(), c.queued_len()), (0, 2));
            assert!(!c.held_external_lease_insufficient_for_waiting() && c.external_lease_request_spec().is_some_and(|r| r.ideal_gpus == 1));
            assert_eq!(dispatched(&c.apply(Tick(10), back)), [JobId(2)]);
            assert_eq!(dispatched(&c.apply(Tick(11), ends(2))), [JobId(3)]);
        }
    }

    /// A called run that had paused goes on once its caller lends its GPU, though the lease is being given back.
    #[test]
    fn a_lease_asked_back_lets_a_paused_call_go_on() {
        let mut c = leased(2, 2, 24);
        let long = |id, priority, model, on| { let mut spec = job(id, priority, model, vec![1]); (spec.total_steps, spec.yieldable, spec.preferred_gpus) = (Some(20), true, vec![gpu(on)]); spec };
        let mut parent = long(1, Priority::Normal, "parent", 0);
        parent.yieldable = false;
        let _ = c.apply(Tick(5), Event::SubmitJob(parent));
        assert_eq!(dispatched(&c.apply(Tick(6), Event::SubmitJob(called_by(1, long(2, Priority::Normal, "a", 1))))), [JobId(2)]);
        let _ = c.apply(Tick(6), Event::JobProgress { job_id: JobId(2), gpu: gpu(1), phase: StagePhase::Denoise, step_ms: Some(1_500), remaining_ms: Some(27_000) });
        assert_eq!(asked_to_pause(&c.apply(Tick(7), Event::SubmitJob(long(3, Priority::Interactive, "chat", 1)))), [JobId(2)]);
        assert_eq!(dispatched(&c.apply(Tick(8), Event::JobPaused { job_id: JobId(2), state_bytes: 1 << 20, next_step: 4, total_steps: 20 })), [JobId(3)]);
        assert_eq!(asked_to_pause(&c.apply(Tick(9), asked_back())), [JobId(3)]);
        assert!(dispatched(&c.apply(Tick(10), Event::JobPaused { job_id: JobId(3), state_bytes: 1 << 20, next_step: 1, total_steps: 20 })) == [JobId(2)], "the freed GPU goes to the call, not back to the chat");
        // One that runs while its caller does isn't asked: it would be needed at once.
        let mut c = leased(2, 2, 24);
        let _ = c.apply(Tick(5), Event::SubmitJob(long(1, Priority::Normal, "parent", 0)));
        let _ = c.apply(Tick(6), Event::SubmitJob(called_by(1, long(2, Priority::Normal, "a", 1))));
        assert_eq!(asked_to_pause(&c.apply(Tick(7), asked_back())), [JobId(1)]);
    }

    /// A called run on several GPUs gets them linked and starts while the lease is being given back, and a stranger's link is given up.
    #[test]
    fn a_lease_asked_back_lets_a_call_on_several_gpus_start() {
        let mut c = leased(3, 3, 24);
        let _ = c.apply(Tick(5), Event::SubmitJob(job(1, Priority::Normal, "parent", vec![1])));
        let _ = c.apply(Tick(6), parks(1));
        let gang = |id| { let mut spec = job(id, Priority::Normal, "gang", vec![2]); spec.explicit_width = true; spec };
        let mint = c.apply(Tick(7), Event::SubmitJob(called_by(1, gang(2))));
        let [Command::MintNcclUniqueId { comm_id, comm_generation, gang_gpus, .. }] = mint.as_slice() else { panic!("{mint:?}") };
        let (comm_id, comm_generation, gang_gpus) = (*comm_id, *comm_generation, gang_gpus.clone());
        assert!(c.apply(Tick(8), asked_back()).is_empty(), "its link isn't given up");
        let init = c.apply(Tick(9), Event::NcclUniqueIdMinted { comm_id, comm_generation, gang_gpus: gang_gpus.clone(), unique_id_b64: "U".into(), worker_incarnation: 1 });
        assert_eq!(init.len(), 2, "{init:?}");
        let ready = |g: &PhysicalGpuId| Event::NcclCommReady { comm_id, comm_generation, gang_gpus: gang_gpus.clone(), gpu: g.clone(), worker_incarnation: 1, comm_vram_bytes: 0 };
        let _ = c.apply(Tick(10), ready(&gang_gpus[0]));
        assert!(dispatched(&c.apply(Tick(11), ready(&gang_gpus[1]))).contains(&JobId(2)));
        // One called only now has to begin with its link.
        let _ = c.apply(Tick(12), ends(2));
        assert!(!c.apply(Tick(13), Event::SubmitJob(called_by(1, gang(3)))).is_empty());
        assert!(c.apply(Tick(14), Event::SubmitJob(gang(4))).is_empty());
    }

    /// A called run that the lease has no room for ends with the reason: its caller holds the lease and waits for it.
    #[test]
    fn a_call_too_large_for_the_lease_ends_with_the_reason() {
        let fails = |c: &mut Core, spec| c.apply(Tick(8), Event::SubmitJob(spec)).into_iter().find_map(|cmd| if let Command::FailJob { job_id: JobId(2), reason } = cmd { Some(reason) } else { None });
        let parked = |mut c: Core, holds_gib: u64| {
            let _ = c.apply(Tick(5), Event::SubmitJob(job(1, Priority::Normal, "parent", vec![1])));
            let _ = c.apply(Tick(6), Event::ResidencyReport { gpu: gpu(0), worker_incarnation: 1, residency: GpuResidency { gpu: gpu(0), worker_incarnation: 1, nvml_free_bytes: (24 - holds_gib) * GIB, varena_pinned_bytes: holds_gib * GIB, ..Default::default() } });
            let _ = c.apply(Tick(7), parks(1));
            c
        };
        let needs = |gib: u64| { let mut spec = called_by(1, job(2, Priority::Normal, "a", vec![1])); spec.needs_vram_bytes = Some(gib * GIB); spec };
        assert!(fails(&mut parked(leased(1, 1, 8), 2), needs(12)).is_some_and(|why| why.contains("lease is too small")));
        assert!(fails(&mut parked(leased(1, 1, 8), 3), needs(6)).is_some_and(|why| why.contains("lease is too small")), "its caller keeps 3 of the 8 GiB");
        assert!(fails(&mut parked(leased(1, 1, 8), 2), needs(6)).is_some_and(|why| why.contains("lease is too small")), "and its worker needs some for itself");
        assert!(fails(&mut parked(leased(1, 1, 8), 2), needs(5)).is_none());
        let mut gang = called_by(1, job(2, Priority::Normal, "a", vec![2]));
        gang.explicit_width = true;
        assert!(fails(&mut parked(leased(3, 2, 24), 2), gang.clone()).is_some_and(|why| why.contains("lease is too small")));
        assert!(fails(&mut parked(leased(3, 3, 24), 2), gang).is_none());
        // One that nobody waits for stays in line, for a larger lease.
        let mut c = leased(1, 1, 8);
        let mut alone = needs(12);
        alone.caller_id = None;
        assert!(c.apply(Tick(8), Event::SubmitJob(alone)).is_empty() && c.held_external_lease_insufficient_for_waiting());
    }

    #[test]
    fn external_lease_request_respects_bound_slots_vram_share_and_card_limit() {
        const MIB: u64 = 1 << 20;
        const CUDA: u64 = LEAST_VRAM_BYTES;
        let mut c = Core::new();
        let _ = c.apply(
            Tick(0),
            Event::BootTopology {
                gpus: vec![
                    GpuDeviceInfo { gpu: gpu(0), ordinal: 0, total_vram_bytes: 96 * GIB },
                    GpuDeviceInfo { gpu: gpu(1), ordinal: 1, total_vram_bytes: 96 * GIB },
                ],
                topology: PairwiseTopology::NvSwitchFull,
                host_budget_limit_bytes: 256 * GIB,
                external_lease_required: false,
            },
        );
        for ord in 0..2 {
            let _ = c.apply(
                Tick(1),
                Event::WorkerRegistered {
                    gpu: gpu(ord),
                    worker_incarnation: 1,
                    step_yield: true,
                    nccl_version: 22000,
                },
            );
        }
        let _ = c.apply(Tick(2), Event::ExternalArbiterConfigured { required: true });

        // 1. Quarter-card share (24 GiB on 96 GiB GPU): a 9315 MiB model stays compact so four
        //    co-resident tenants fit on one 96 GiB card while reserving worker CUDA overhead in
        //    both `min_vram_bytes` and `ideal_vram_bytes` (matching `GpuRecord::leased_room`).
        let steady = 9315 * MIB;
        let mut spec = job(10, Priority::Normal, "klein", vec![1]);
        spec.per_rank_vram_bytes = 4 * GIB;
        spec.concurrent_vram_bytes = steady;
        spec.bound_slots_vram_bytes = steady;
        let _ = c.apply(Tick(3), Event::SubmitJob(spec.clone()));
        let req = c
            .external_lease_request_spec()
            .expect("cold lease spec");
        assert_eq!(
            (req.job_id, req.min_vram_bytes, req.ideal_vram_bytes, req.min_gpus, req.ideal_gpus),
            (JobId(10), 4 * GIB + CUDA, steady + CUDA, 1, 1)
        );
        assert!(
            req.ideal_vram_bytes.saturating_mul(4) < 96 * GIB,
            "4 quarter-card shares must fit on one 96 GiB GPU (got {} MiB each)",
            req.ideal_vram_bytes / MIB
        );

        // Even once GPU 0 has the model warm, the worker's CUDA context remains accounted for
        // inside the arbiter cap so `leased_room(grant)` still matches model demand.
        let _ = c.apply(
            Tick(4),
            Event::WarmModelsUpdated {
                gpu: gpu(0),
                worker_incarnation: 1,
                warm_models: vec!["klein".into()],
            },
        );
        let warm_req = c
            .external_lease_request_spec()
            .expect("warm lease spec");
        assert_eq!((warm_req.min_vram_bytes, warm_req.ideal_vram_bytes), (4 * GIB + CUDA, steady + CUDA));

        // 2. Multi-GPU elastic gang (`allowed_widths = [1, 2]`): reports min_gpus=1, ideal_gpus=2.
        let mut gang = job(11, Priority::Interactive, "gang-model", vec![1, 2]);
        gang.per_rank_vram_bytes = 4 * GIB;
        gang.concurrent_vram_bytes = 12 * GIB;
        gang.bound_slots_vram_bytes = 12 * GIB;
        let _ = c.apply(Tick(5), Event::SubmitJob(gang));
        let gang_req = c.external_lease_request_spec().expect("gang lease spec");
        assert_eq!(
            (gang_req.min_vram_bytes, gang_req.ideal_vram_bytes, gang_req.min_gpus, gang_req.ideal_gpus),
            (4 * GIB + CUDA, 12 * GIB + CUDA, 1, 2)
        );

        // 2b. Flexible multi-width gang (`allowed_widths = [1, 2, 4, 8]`): reports min=1 AND ideal=8
        //     so an arbiter with only 1 GPU granted still accepts the request instead of rejecting.
        let mut flex = job(15, Priority::Interactive, "flex-gang", vec![1, 2, 4, 8]);
        flex.per_rank_vram_bytes = 4 * GIB;
        flex.concurrent_vram_bytes = 12 * GIB;
        flex.bound_slots_vram_bytes = 12 * GIB;
        let mut cf = Core::new();
        let _ = cf.apply(
            Tick(0),
            Event::BootTopology {
                gpus: (0..8)
                    .map(|ord| GpuDeviceInfo { gpu: gpu(ord), ordinal: ord, total_vram_bytes: 96 * GIB })
                    .collect(),
                topology: PairwiseTopology::NvSwitchFull,
                host_budget_limit_bytes: 512 * GIB,
                external_lease_required: true,
            },
        );
        let _ = cf.apply(Tick(1), Event::SubmitJob(flex));
        let flex_req = cf.external_lease_request_spec().expect("flex lease spec");
        assert_eq!((flex_req.min_gpus, flex_req.ideal_gpus), (1, 8));

        // 3. Elastic VRAM shrink client (`supports_vram_shrink: true`): does not artificially clamp
        //    `ideal_vram_bytes` down to a fixed fractional share — a 40 GiB model requests its
        //    full 40 GiB + CUDA ideal (capped only at physical GPU total) while keeping
        //    `min_vram_bytes` at its streaming floor (+ CUDA) so the external arbiter grants full
        //    speed when solo and shrinks live via `ShrinkVram` when neighbors arrive.
        let mut multi = job(12, Priority::Interactive, "multi-slot", vec![1]);
        multi.per_rank_vram_bytes = 6 * GIB;
        multi.concurrent_vram_bytes = 40 * GIB;
        multi.bound_slots_vram_bytes = 40 * GIB;
        let mut c2 = Core::new();
        let _ = c2.apply(
            Tick(0),
            Event::BootTopology {
                gpus: vec![GpuDeviceInfo { gpu: gpu(0), ordinal: 0, total_vram_bytes: 96 * GIB }],
                topology: PairwiseTopology::SingleGpu,
                host_budget_limit_bytes: 256 * GIB,
                external_lease_required: false,
            },
        );
        let _ = c2.apply(Tick(1), Event::ExternalArbiterConfigured { required: true });
        let _ = c2.apply(Tick(2), Event::SubmitJob(multi.clone()));
        let req2 = c2.external_lease_request_spec().unwrap();
        assert_eq!(
            (req2.min_vram_bytes, req2.ideal_vram_bytes),
            (6 * GIB + CUDA, 40 * GIB + CUDA),
            "supports_vram_shrink client must request true ideal_vram_bytes without artificial share clamp"
        );

        // On a smaller 24 GiB GPU, ideal is still clamped to physical GPU total.
        let mut small = Core::new();
        let _ = small.apply(
            Tick(0),
            Event::BootTopology {
                gpus: vec![GpuDeviceInfo { gpu: gpu(0), ordinal: 0, total_vram_bytes: 24 * GIB }],
                topology: PairwiseTopology::SingleGpu,
                host_budget_limit_bytes: 64 * GIB,
                external_lease_required: false,
            },
        );
        let _ = small.apply(Tick(1), Event::ExternalArbiterConfigured { required: true });
        let _ = small.apply(Tick(2), Event::SubmitJob(multi));
        assert_eq!(small.external_lease_request_spec().unwrap().ideal_vram_bytes, 24 * GIB);

        // A model-less GPU job (0 bound model bytes) still requests baseline worker overhead
        // (`LEAST_VRAM_BYTES`) so `min_vram_bytes` is non-zero and never rejected as invalid.
        let mut zero = Core::new();
        let _ = zero.apply(Tick(0), Event::ExternalArbiterConfigured { required: true });
        let mut z = job(13, Priority::Normal, "weightless", vec![1]);
        z.per_rank_vram_bytes = 0;
        z.concurrent_vram_bytes = 0;
        z.bound_slots_vram_bytes = 0;
        let _ = zero.apply(Tick(1), Event::SubmitJob(z));
        let z_req = zero.external_lease_request_spec().unwrap();
        assert_eq!((z_req.min_vram_bytes, z_req.ideal_vram_bytes), (CUDA, CUDA));
    }

    #[test]
    fn model_less_gpu_job_requests_worker_overhead_and_dispatches() {
        let mut c = leased(1, 0, 0);
        let _ = c.apply(Tick(4), Event::ExternalLeaseReleased { lease_id: "lease-a".into() });
        let mut z = job(1, Priority::Normal, "weightless-gpu", vec![1]);
        z.per_rank_vram_bytes = 0;
        z.concurrent_vram_bytes = 0;
        z.bound_slots_vram_bytes = 0;
        z.needs_vram_bytes = None;
        assert!(dispatched(&c.apply(Tick(5), Event::SubmitJob(z))).is_empty());

        let req = c.external_lease_request_spec().expect("lease spec");
        assert_eq!(
            (req.job_id, req.min_vram_bytes, req.ideal_vram_bytes, req.min_gpus, req.ideal_gpus),
            (JobId(1), LEAST_VRAM_BYTES, LEAST_VRAM_BYTES, 1, 1)
        );
        assert!(req.min_vram_bytes > 0, "model-less GPU job must request non-zero min_vram_bytes");

        let cmds = c.apply(
            Tick(6),
            Event::ExternalLeaseGranted(ExternalGpuLease {
                lease_id: "lease-zero".into(),
                gpu_indices: vec![0],
                vram_cap_bytes: req.min_vram_bytes,
                time_slice_ms: 0,
                ..Default::default()
            }),
        );
        assert_eq!(dispatched(&cmds), [JobId(1)]);
    }

    #[test]
    fn gpu_recovered_while_spawning_does_not_double_spawn() {
        let mut c = Core::new();
        let _ = c.apply(
            Tick(0),
            Event::BootTopology {
                gpus: vec![GpuDeviceInfo { gpu: gpu(0), ordinal: 0, total_vram_bytes: 24 * GIB }],
                topology: PairwiseTopology::SingleGpu,
                host_budget_limit_bytes: 64 * GIB,
                external_lease_required: true,
            },
        );
        let grant_cmds = c.apply(
            Tick(1),
            Event::ExternalLeaseGranted(ExternalGpuLease {
                lease_id: "lease-0".into(),
                gpu_indices: vec![0],
                vram_cap_bytes: 24 * GIB,
                time_slice_ms: 30_000,
                ..Default::default()
            }),
        );
        assert_eq!(
            grant_cmds,
            vec![Command::SpawnWorker { gpu: gpu(0), next_incarnation: 1 }]
        );

        // Spurious GpuRecovered while worker inc=1 is already spawning (and never faulted) MUST NOT
        // emit a second SpawnWorker or bump incarnation.
        assert!(c.apply(Tick(2), Event::GpuRecovered { gpu: gpu(0) }).is_empty());
        assert_eq!(c.gpus[&gpu(0)].incarnation, 1);

        // Mid-spawn GpuFault clears `spawning` so a subsequent GpuRecovered cleanly emits a fresh
        // SpawnWorker (inc=2) instead of stranding a ghost `spawning = true` flag forever (while
        // `Reactor::spawn_worker_async` deduplicates via `spawning_gpus` if inc=1 is still running).
        let _ = c.apply(Tick(3), Event::GpuFault { gpu: gpu(0), reason: "transient".into() });
        assert!(!c.gpus[&gpu(0)].spawning);
        assert_eq!(
            c.apply(Tick(4), Event::GpuRecovered { gpu: gpu(0) }),
            vec![Command::SpawnWorker { gpu: gpu(0), next_incarnation: 2 }]
        );
        assert_eq!(c.gpus[&gpu(0)].incarnation, 2);
    }

    #[test]
    fn external_lease_naming_faulted_gpu_is_flagged_for_immediate_release() {
        let mut c = Core::new();
        let _ = c.apply(
            Tick(0),
            Event::BootTopology {
                gpus: vec![
                    GpuDeviceInfo { gpu: gpu(0), ordinal: 0, total_vram_bytes: 24 * GIB },
                    GpuDeviceInfo { gpu: gpu(1), ordinal: 1, total_vram_bytes: 24 * GIB },
                ],
                topology: PairwiseTopology::NvSwitchFull,
                host_budget_limit_bytes: 128 * GIB,
                external_lease_required: true,
            },
        );
        let _ = c.apply(Tick(1), Event::GpuFault { gpu: gpu(0), reason: "xid 79".into() });
        let _ = c.apply(Tick(2), Event::SubmitJob(job(1, Priority::Normal, "m", vec![1])));
        // Granting only broken GPU 0 must NOT wake workers and MUST report faulted-lease reason.
        let grant_bad = c.apply(
            Tick(3),
            Event::ExternalLeaseGranted(ExternalGpuLease {
                lease_id: "lease-bad".into(),
                gpu_indices: vec![0],
                vram_cap_bytes: 24 * GIB,
                time_slice_ms: 30_000,
                ..Default::default()
            }),
        );
        assert!(grant_bad.is_empty());
        let why = c
            .held_external_lease_faulted_for_waiting(&BTreeSet::new())
            .expect("faulted lease must be flagged");
        assert!(why.contains("GPU 0") && why.contains("xid 79"), "{why}");
        assert!(
            c.held_external_lease_faulted_for_waiting(&BTreeSet::from([gpu(0)])).is_none(),
            "GPU with planned/active spawn retry must NOT be treated as permanently broken"
        );

        // Granting [0, 1] for a job that can run at width 1 succeeds on healthy GPU 1.
        let _ = c.apply(Tick(4), Event::ExternalLeaseReleased { lease_id: "lease-bad".into() });
        let grant_mixed = c.apply(
            Tick(5),
            Event::ExternalLeaseGranted(ExternalGpuLease {
                lease_id: "lease-mixed".into(),
                gpu_indices: vec![0, 1],
                vram_cap_bytes: 24 * GIB,
                time_slice_ms: 30_000,
                ..Default::default()
            }),
        );
        assert_eq!(
            grant_mixed,
            vec![Command::SpawnWorker { gpu: gpu(1), next_incarnation: 1 }]
        );
        assert!(c.held_external_lease_faulted_for_waiting(&BTreeSet::new()).is_none());

        // Regression: a GPU that faulted while `spawning` was true (e.g. non-retryable worker
        // startup failure) clears `spawning` and MUST still be rejected on a subsequent re-grant
        // when not in `retrying_or_spawning`.
        let _ = c.apply(Tick(6), Event::GpuFault { gpu: gpu(1), reason: "init failed".into() });
        assert!(c.gpus[&gpu(1)].gpu_faulted && !c.gpus[&gpu(1)].spawning);
        let _ = c.apply(Tick(7), Event::ExternalLeaseReleased { lease_id: "lease-mixed".into() });
        let regrant_bad = c.apply(
            Tick(8),
            Event::ExternalLeaseGranted(ExternalGpuLease {
                lease_id: "lease-regrant-bad".into(),
                gpu_indices: vec![1],
                vram_cap_bytes: 24 * GIB,
                time_slice_ms: 30_000,
                ..Default::default()
            }),
        );
        assert!(regrant_bad.is_empty());
        let why2 = c
            .held_external_lease_faulted_for_waiting(&BTreeSet::new())
            .expect("re-granted GPU faulted during spawn must be flagged");
        assert!(why2.contains("GPU 1") && why2.contains("init failed"), "{why2}");
    }

    #[test]
    fn boot_topology_external_lease_required_spawns_zero_workers_and_lazily_spawns_only_granted_gpus() {
        let gpus: Vec<GpuDeviceInfo> = (0..8)
            .map(|i| GpuDeviceInfo {
                gpu: gpu(i),
                ordinal: i,
                total_vram_bytes: 24 * GIB,
            })
            .collect();

        // 1. Non-arbiter boot still emits SpawnWorker for all GPUs (100% unchanged).
        let mut standalone = Core::new();
        let boot_standalone = standalone.apply(
            Tick(0),
            Event::BootTopology {
                gpus: gpus.clone(),
                topology: PairwiseTopology::NvSwitchFull,
                host_budget_limit_bytes: 256 * GIB,
                external_lease_required: false,
            },
        );
        assert_eq!(boot_standalone.len(), 8);
        for i in 0..8 {
            assert!(!standalone.is_gpu_unleased(&gpu(i)));
        }

        // 2. Arbiter-managed boot emits ZERO SpawnWorker commands and marks all GPUs unleased (NOT faulted).
        let mut c = Core::new();
        let boot_cmds = c.apply(
            Tick(0),
            Event::BootTopology {
                gpus,
                topology: PairwiseTopology::NvSwitchFull,
                host_budget_limit_bytes: 256 * GIB,
                external_lease_required: true,
            },
        );
        assert!(boot_cmds.is_empty(), "arbiter-managed boot must emit 0 SpawnWorker commands: {boot_cmds:?}");
        for i in 0..8 {
            assert!(c.is_gpu_unleased(&gpu(i)), "GPU {i} must start unleased");
            assert!(!c.gpus[&gpu(i)].gpu_faulted, "unleased GPU {i} must not be faulted");
            assert_eq!(c.gpus[&gpu(i)].incarnation, 0);
        }

        // Submitting a job before any lease keeps it queued with zero spawns and zero dispatches.
        let mut j1 = job(1, Priority::Normal, "h3", vec![1]);
        j1.total_steps = Some(20);
        assert!(c.apply(Tick(1), Event::SubmitJob(j1)).is_empty());
        assert_eq!((c.queued_len(), c.running_len()), (1, 0));

        // Stale WorkerRegistered / ResidencyReport on an unleased GPU is ignored.
        assert!(c.apply(Tick(2), Event::WorkerRegistered {
            gpu: gpu(3),
            worker_incarnation: 1,
            step_yield: true,
            nccl_version: 23203,
        }).is_empty());
        assert!(c.is_gpu_unleased(&gpu(3)));

        // Grant GPU [3]: emits SpawnWorker ONLY for GPU 3 (incarnation 1); GPUs 0,1,2,4,5,6,7 stay unleased!
        let grant3 = c.apply(
            Tick(5),
            Event::ExternalLeaseGranted(ExternalGpuLease {
                lease_id: "lease-3".into(),
                gpu_indices: vec![3],
                vram_cap_bytes: 16 * GIB,
                time_slice_ms: 30_000,
                ..Default::default()
            }),
        );
        assert_eq!(
            grant3,
            vec![Command::SpawnWorker {
                gpu: gpu(3),
                next_incarnation: 1,
            }]
        );
        assert!(!c.is_gpu_unleased(&gpu(3)));
        for i in [0, 1, 2, 4, 5, 6, 7] {
            assert!(c.is_gpu_unleased(&gpu(i)));
            assert_eq!(c.gpus[&gpu(i)].incarnation, 0);
        }

        // Once GPU 3's worker registers, queued job 1 dispatches immediately on GPU 3.
        let reg3 = c.apply(
            Tick(6),
            Event::WorkerRegistered {
                gpu: gpu(3),
                worker_incarnation: 1,
                step_yield: true,
                nccl_version: 23203,
            },
        );
        assert_eq!(dispatched(&reg3), vec![JobId(1)]);

        // Worker crash WHILE actively leased (non-yielding) MUST auto-respawn GPU 3 (incarnation 2)!
        let crash_leased = c.apply(
            Tick(7),
            Event::WorkerExited {
                gpu: gpu(3),
                worker_incarnation: 1,
                reason: "sigsegv".into(),
            },
        );
        assert!(
            crash_leased.iter().any(|cmd| matches!(
                cmd,
                Command::SpawnWorker { gpu: g, next_incarnation: 2 } if *g == gpu(3)
            )),
            "actively leased non-yielding GPU must auto-respawn on crash: {crash_leased:?}"
        );
        let _ = c.apply(
            Tick(8),
            Event::WorkerRegistered {
                gpu: gpu(3),
                worker_incarnation: 2,
                step_yield: true,
                nccl_version: 23203,
            },
        );

        // Submit job 2, run on GPU 3, then Yield -> JobPaused -> WorkerExited: MUST return unleased
        // with ZERO SpawnWorker!
        let mut j2 = job(2, Priority::Normal, "h3", vec![1]);
        j2.total_steps = Some(20);
        assert_eq!(dispatched(&c.apply(Tick(9), Event::SubmitJob(j2))), vec![JobId(2)]);
        let ycmds = c.apply(
            Tick(10),
            Event::ExternalLeaseYieldRequested {
                lease_id: "lease-3".into(),
                reason: "preempt".into(),
            },
        );
        assert_eq!(asked_to_pause(&ycmds), vec![JobId(2)]);
        assert!(c.apply(Tick(11), Event::JobPaused {
            job_id: JobId(2),
            state_bytes: 16 << 20,
            next_step: 5,
            total_steps: 20,
        }).is_empty());
        let exit_yielding = c.apply(
            Tick(12),
            Event::WorkerExited {
                gpu: gpu(3),
                worker_incarnation: 2,
                reason: "external_arbiter_yield".into(),
            },
        );
        assert!(
            !exit_yielding.iter().any(|cmd| matches!(cmd, Command::SpawnWorker { .. })),
            "yielding/unleased GPU must NOT auto-respawn on WorkerExited: {exit_yielding:?}"
        );
        assert!(c.is_gpu_unleased(&gpu(3)), "retired GPU 3 must return to unleased");
        assert!(!c.gpus[&gpu(3)].gpu_faulted, "retired GPU 3 must NOT be marked gpu_faulted");
        assert!(c.apply(Tick(13), Event::ExternalLeaseReleased { lease_id: "lease-3".into() }).is_empty());

        // Grant GPU [5]: spawns ONLY GPU 5 (incarnation 1), resumes paused job 2 on GPU 5!
        let grant5 = c.apply(
            Tick(14),
            Event::ExternalLeaseGranted(ExternalGpuLease {
                lease_id: "lease-5".into(),
                gpu_indices: vec![5],
                vram_cap_bytes: 16 * GIB,
                time_slice_ms: 30_000,
                ..Default::default()
            }),
        );
        assert_eq!(
            grant5,
            vec![Command::SpawnWorker {
                gpu: gpu(5),
                next_incarnation: 1,
            }]
        );
        let reg5 = c.apply(
            Tick(15),
            Event::WorkerRegistered {
                gpu: gpu(5),
                worker_incarnation: 1,
                step_yield: true,
                nccl_version: 23203,
            },
        );
        assert!(reg5.iter().any(|cmd| matches!(
            cmd,
            Command::DispatchGangRank { job_id: JobId(2), gpu: g, resume_checkpoint: true, .. } if *g == gpu(5)
        )));

        // Re-granting GPU [3] later bumps its incarnation cleanly (2 -> 3).
        let _ = c.apply(Tick(16), ends(2));
        let _ = c.apply(Tick(17), Event::ExternalLeaseYieldRequested { lease_id: "lease-5".into(), reason: "done".into() });
        assert!(c.apply(Tick(18), Event::WorkerExited { gpu: gpu(5), worker_incarnation: 1, reason: "retired".into() }).is_empty());
        let _ = c.apply(Tick(19), Event::ExternalLeaseReleased { lease_id: "lease-5".into() });
        let regrant3 = c.apply(
            Tick(20),
            Event::ExternalLeaseGranted(ExternalGpuLease {
                lease_id: "lease-3b".into(),
                gpu_indices: vec![3],
                vram_cap_bytes: 16 * GIB,
                time_slice_ms: 30_000,
                ..Default::default()
            }),
        );
        assert_eq!(
            regrant3,
            vec![Command::SpawnWorker {
                gpu: gpu(3),
                next_incarnation: 3,
            }]
        );

        // GPU 5 previously ran incarnation 1 and retired unleased; faulting it, granting a lease
        // while faulted, then recovering it while actively leased must emit SpawnWorker (inc 2).
        let _ = c.apply(Tick(21), Event::GpuFault { gpu: gpu(5), reason: "xid 79".into() });
        let grant_faulted_5 = c.apply(
            Tick(22),
            Event::ExternalLeaseGranted(ExternalGpuLease {
                lease_id: "lease-5-faulted".into(),
                gpu_indices: vec![5],
                vram_cap_bytes: 16 * GIB,
                time_slice_ms: 30_000,
                ..Default::default()
            }),
        );
        assert!(grant_faulted_5.is_empty(), "faulted GPU 5 must not spawn until recovered");
        let rec5 = c.apply(Tick(23), Event::GpuRecovered { gpu: gpu(5) });
        assert_eq!(
            rec5,
            vec![Command::SpawnWorker {
                gpu: gpu(5),
                next_incarnation: 2,
            }]
        );

        // Disabling external arbiter wakes all remaining non-faulted unleased GPUs.
        let _ = c.apply(Tick(24), Event::GpuFault { gpu: gpu(7), reason: "xid".into() });
        let fallback = c.apply(Tick(25), Event::ExternalArbiterConfigured { required: false });
        let spawned_ordinals: Vec<u32> = fallback
            .iter()
            .filter_map(|cmd| match cmd {
                Command::SpawnWorker { gpu: g, .. } => Some(c.gpus[g].ordinal),
                _ => None,
            })
            .collect();
        // GPUs 3 and 5 are already spawning (not unleased), GPU 7 is faulted; GPUs 0,1,2,4,6 wake.
        assert_eq!(spawned_ordinals, vec![0, 1, 2, 4, 6]);
        // Recovering GPU 7 when arbiter is disabled wakes GPU 7 too!
        let rec7 = c.apply(Tick(26), Event::GpuRecovered { gpu: gpu(7) });
        assert_eq!(
            rec7,
            vec![Command::SpawnWorker {
                gpu: gpu(7),
                next_incarnation: 1,
            }]
        );
    }

    #[test]
    fn multi_gpu_partial_yield_4_to_2_to_1_and_expand_back_to_4() {
        let mut c = boot(4, PairwiseTopology::NvSwitchFull, 96, 256);
        for i in 0..4 {
            warm(&mut c, i, "minimax-h3", 80);
        }
        let _ = c.apply(Tick(2), Event::ExternalArbiterConfigured { required: true });

        // Submit elastic multi-GPU job (`allowed_widths = [1, 2, 4]`) -> AcquireLease asks 1..=4.
        let mut h3 = job(1, Priority::Normal, "minimax-h3", vec![1, 2, 4]);
        (h3.total_steps, h3.workload_tokens, h3.estimated_one_gpu_ms) =
            (Some(20), 60_000, Some(120_000));
        assert!(c.apply(Tick(5), Event::SubmitJob(h3)).is_empty());
        let lease_req = c.external_lease_request_spec().unwrap();
        assert_eq!((lease_req.min_gpus, lease_req.ideal_gpus), (1, 4));

        // Arbiter grants [0, 1, 2, 3] -> job starts on all 4 GPUs.
        let m4 = c.apply(Tick(6), grant("lease-elastic", 4, 94));
        let (cid4, cgen4, d4) = finish_comm(&mut c, 7, &m4);
        assert_eq!(dispatched(&d4), vec![JobId(1)]);
        let _ = c.apply(
            Tick(10),
            Event::JobProgress {
                job_id: JobId(1),
                gpu: gpu(0),
                phase: StagePhase::Denoise,
                step_ms: Some(1_500),
                remaining_ms: Some(27_000),
            },
        );

        // Partial Yield([3]) arrives: discrete valid Ulysses width is 2 -> shrinks to [0, 1] and
        // releases [2, 3].
        assert_eq!(
            c.plan_partial_yield("lease-elastic", &[3]),
            PartialYieldPlan::Partial {
                draining_ordinals: vec![2, 3],
            }
        );
        let py_cmds = c.apply(
            Tick(12),
            Event::ExternalLeasePartialYieldRequested {
                lease_id: "lease-elastic".into(),
                gpu_indices: vec![2, 3],
                reason: "peer_arrived".into(),
            },
        );
        assert_eq!(asked_to_pause(&py_cmds), vec![JobId(1)]);
        assert!(!c.are_ordinals_drained_for_partial_release(&[2, 3]));

        // Job pauses at step 4/20 -> immediately begins resuming on [0, 1] while [2, 3] drain.
        let p_cmds = c.apply(
            Tick(14),
            Event::JobPaused {
                job_id: JobId(1),
                state_bytes: 20 << 20,
                next_step: 4,
                total_steps: 20,
            },
        );
        assert!(
            p_cmds.iter().any(|cmd| matches!(
                cmd,
                Command::AbortNcclComm { comm_id, comm_generation, .. }
                    if *comm_id == cid4 && *comm_generation == cgen4
            )),
            "stale 4-GPU comm must start aborting immediately upon JobPaused so [2, 3] are clean before PartialReleased"
        );
        assert!(
            !c.are_ordinals_drained_for_partial_release(&[2, 3]),
            "[2, 3] must wait for AbortNcclComm acks before PartialReleased"
        );
        let m2: Vec<_> = p_cmds
            .iter()
            .filter(|cmd| matches!(cmd, Command::MintNcclUniqueId { gang_gpus, .. } if *gang_gpus == vec![gpu(0), gpu(1)]))
            .cloned()
            .collect();
        assert_eq!(m2.len(), 1, "expected 2-GPU comm mint on [0, 1], got {p_cmds:?}");

        // Complete AbortNcclComm acks for all 4 ranks so [2, 3] drain cleanly with zero NCCL VRAM.
        for ord in 0..4 {
            let _ = c.apply(
                Tick(14),
                Event::NcclCommAborted {
                    comm_id: cid4,
                    comm_generation: cgen4,
                    gang_gpus: vec![gpu(0), gpu(1), gpu(2), gpu(3)],
                    gpu: gpu(ord),
                    worker_incarnation: 1,
                },
            );
        }
        assert!(
            c.are_ordinals_drained_for_partial_release(&[2, 3]),
            "[2, 3] must be drained once AbortNcclComm acks complete"
        );
        assert_eq!(c.gpu_status_overlays()[&gpu(2)].nccl_comm_bytes, 0);
        assert_eq!(c.gpu_status_overlays()[&gpu(3)].nccl_comm_bytes, 0);

        // Commit PartialReleased([2, 3]): leaves lease on [0, 1].
        let _ = c.apply(
            Tick(15),
            Event::ExternalLeasePartialReleased {
                lease_id: "lease-elastic".into(),
                released_gpu_indices: vec![2, 3],
            },
        );
        let (cid2, cgen2, d2) = finish_comm(&mut c, 17, &m2);
        assert!(d2.iter().any(|cmd| matches!(
            cmd,
            Command::DispatchGangRank { job_id: JobId(1), rank: 0, world_size: 2, resume_checkpoint: true, gang_gpus, .. }
                if *gang_gpus == vec![gpu(0), gpu(1)]
        )));
        assert_eq!(c.external_lease.as_ref().unwrap().gpu_indices, vec![0, 1]);

        // Complete 1 step on [0, 1], then partial Yield([1]) shrinks `2 -> 1` onto [0].
        let _ = c.apply(
            Tick(20),
            Event::JobProgress {
                job_id: JobId(1),
                gpu: gpu(0),
                phase: StagePhase::Denoise,
                step_ms: Some(2_500),
                remaining_ms: Some(35_000),
            },
        );
        assert_eq!(
            c.plan_partial_yield("lease-elastic", &[1]),
            PartialYieldPlan::Partial {
                draining_ordinals: vec![1],
            }
        );
        let py1 = c.apply(
            Tick(21),
            Event::ExternalLeasePartialYieldRequested {
                lease_id: "lease-elastic".into(),
                gpu_indices: vec![1],
                reason: "peer_arrived_2".into(),
            },
        );
        assert_eq!(asked_to_pause(&py1), vec![JobId(1)]);
        let p1 = c.apply(
            Tick(22),
            Event::JobPaused {
                job_id: JobId(1),
                state_bytes: 20 << 20,
                next_step: 6,
                total_steps: 20,
            },
        );
        assert!(p1.iter().any(|cmd| matches!(
            cmd,
            Command::AbortNcclComm { comm_id, comm_generation, .. }
                if *comm_id == cid2 && *comm_generation == cgen2
        )));
        assert!(p1.iter().any(|cmd| matches!(
            cmd,
            Command::DispatchGangRank { job_id: JobId(1), rank: 0, world_size: 1, resume_checkpoint: true, gang_gpus, .. }
                if *gang_gpus == vec![gpu(0)]
        )));
        for ord in 0..2 {
            let _ = c.apply(
                Tick(22),
                Event::NcclCommAborted {
                    comm_id: cid2,
                    comm_generation: cgen2,
                    gang_gpus: vec![gpu(0), gpu(1)],
                    gpu: gpu(ord),
                    worker_incarnation: 1,
                },
            );
        }
        assert!(c.are_ordinals_drained_for_partial_release(&[1]));
        let _ = c.apply(
            Tick(23),
            Event::ExternalLeasePartialReleased {
                lease_id: "lease-elastic".into(),
                released_gpu_indices: vec![1],
            },
        );
        assert_eq!(c.external_lease.as_ref().unwrap().gpu_indices, vec![0]);

        // Complete 1 step on [0] (satisfies MIN_RUN_STEPS_BEFORE_REPAUSE).
        let _ = c.apply(
            Tick(24),
            Event::JobProgress {
                job_id: JobId(1),
                gpu: gpu(0),
                phase: StagePhase::Denoise,
                step_ms: Some(4_500),
                remaining_ms: Some(58_000),
            },
        );

        // ExpandAvailable([1, 2, 3]) -> adds [1, 2, 3] back, lazily spawns workers on unleased
        // GPUs [1, 2, 3], and triggers ExpandIntoIdleGpus (`1 -> 4`) once workers register.
        let exp_cmds = c.apply(
            Tick(25),
            Event::ExternalLeaseExpanded {
                lease_id: "lease-elastic".into(),
                gpu_indices: vec![1, 2, 3],
                vram_cap_bytes: 94 * GIB,
            },
        );
        assert_eq!(c.external_lease.as_ref().unwrap().gpu_indices, vec![0, 1, 2, 3]);
        assert_eq!(
            exp_cmds,
            vec![
                Command::SpawnWorker { gpu: gpu(1), next_incarnation: 2 },
                Command::SpawnWorker { gpu: gpu(2), next_incarnation: 2 },
                Command::SpawnWorker { gpu: gpu(3), next_incarnation: 2 },
            ],
            "ExpandAvailable([1, 2, 3]) must lazily wake unleased GPUs [1, 2, 3]"
        );
        let mut expand_yield_seen = false;
        for ord in 1..=3 {
            let reg_cmds = c.apply(
                Tick(26),
                Event::WorkerRegistered {
                    gpu: gpu(ord),
                    worker_incarnation: 2,
                    step_yield: true,
                    nccl_version: 22000,
                },
            );
            if reg_cmds.iter().any(|cmd| matches!(
                cmd,
                Command::YieldWorkerJob { job_id: JobId(1), reason, .. }
                    if reason == "expand_into_idle_gpus"
            )) {
                expand_yield_seen = true;
            }
            warm(&mut c, ord, "minimax-h3", 80);
        }
        assert!(
            expand_yield_seen,
            "registering expanded GPUs [1, 2, 3] must trigger expand_into_idle_gpus"
        );

        // Job pauses at step 8 -> immediately re-mints & resumes on all 4 GPUs [0, 1, 2, 3].
        let p_exp = c.apply(
            Tick(28),
            Event::JobPaused {
                job_id: JobId(1),
                state_bytes: 20 << 20,
                next_step: 8,
                total_steps: 20,
            },
        );
        let m4_again: Vec<_> = p_exp
            .iter()
            .filter(|cmd| matches!(cmd, Command::MintNcclUniqueId { gang_gpus, .. } if gang_gpus.len() == 4))
            .cloned()
            .collect();
        assert_eq!(m4_again.len(), 1);
        let (_, _, d4_again) = finish_comm(&mut c, 29, &m4_again);
        assert!(d4_again.iter().any(|cmd| matches!(
            cmd,
            Command::DispatchGangRank { job_id: JobId(1), rank: 0, world_size: 4, resume_checkpoint: true, .. }
        )));

        // Verify fallback to FullRelease when no valid non-zero width remains (rigid `[2]` -> Yield([1])).
        let mut rigid = leased(2, 2, 24);
        let mut rj = job(2, Priority::Normal, "rigid2", vec![2]);
        rj.explicit_width = true;
        let mr = rigid.apply(Tick(5), Event::SubmitJob(rj));
        let _ = finish_comm(&mut rigid, 6, &mr);
        assert_eq!(
            rigid.plan_partial_yield("lease-a", &[1]),
            PartialYieldPlan::FullRelease,
            "rigid [2] job with Yield([1]) must fall back cleanly to FullRelease"
        );
    }

    /// Full external lease yield / `idle_vram_release` must abort all cached idle `Ready` NCCL
    /// communicators and report `is_drained_for_full_external_release() == false` until every rank
    /// completes `NcclCommAborted` (recounting `nccl_comm_bytes` to `0`).
    #[test]
    fn full_external_yield_and_idle_release_abort_cached_nccl_comms_before_drained() {
        let mut c = leased(2, 2, 24);
        let mut gang = job(10, Priority::Normal, "minimax-h3", vec![2]);
        gang.explicit_width = true;
        let mint_cmds = c.apply(Tick(5), Event::SubmitJob(gang));
        let (cid, cgen, gang_gpus) = match &mint_cmds[0] {
            Command::MintNcclUniqueId { comm_id, comm_generation, gang_gpus, .. } => {
                (*comm_id, *comm_generation, gang_gpus.clone())
            }
            other => panic!("expected MintNcclUniqueId, got {other:?}"),
        };
        let _ = c.apply(
            Tick(6),
            Event::NcclUniqueIdMinted {
                comm_id: cid,
                comm_generation: cgen,
                gang_gpus: gang_gpus.clone(),
                unique_id_b64: "U-abort-idle".into(),
                worker_incarnation: 1,
            },
        );
        let _ = c.apply(
            Tick(7),
            Event::NcclCommReady {
                comm_id: cid,
                comm_generation: cgen,
                gang_gpus: gang_gpus.clone(),
                gpu: gang_gpus[0].clone(),
                worker_incarnation: 1,
                comm_vram_bytes: 380 << 20,
            },
        );
        let disp = c.apply(
            Tick(8),
            Event::NcclCommReady {
                comm_id: cid,
                comm_generation: cgen,
                gang_gpus: gang_gpus.clone(),
                gpu: gang_gpus[1].clone(),
                worker_incarnation: 1,
                comm_vram_bytes: 380 << 20,
            },
        );
        assert_eq!(dispatched(&disp), vec![JobId(10)]);

        // Job completes cleanly, leaving the 2-GPU NCCL communicator cached (`Ready`, 380 MiB/GPU).
        let _ = c.apply(Tick(12), ends(10));
        assert_eq!(c.running_len(), 0);
        assert_eq!(c.gpu_status_overlays()[&gpu(0)].nccl_comm_bytes, 380 << 20);
        assert_eq!(c.gpu_status_overlays()[&gpu(1)].nccl_comm_bytes, 380 << 20);

        // Idle VRAM release (full ExternalLeaseYieldRequested) must emit AbortNcclComm for both
        // ranks and stay not drained until both NcclCommAborted acks arrive.
        let ycmds = c.apply(
            Tick(20),
            Event::ExternalLeaseYieldRequested {
                lease_id: "lease-a".into(),
                reason: "idle_vram_release".into(),
            },
        );
        let aborted_gpus: BTreeSet<PhysicalGpuId> = ycmds
            .iter()
            .filter_map(|cmd| match cmd {
                Command::AbortNcclComm { gpu, comm_id, comm_generation, .. }
                    if (*comm_id, *comm_generation) == (cid, cgen) =>
                {
                    Some(gpu.clone())
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            aborted_gpus,
            BTreeSet::from([gpu(0), gpu(1)]),
            "idle_vram_release must emit AbortNcclComm on every rank: {ycmds:?}"
        );
        assert!(
            !c.is_drained_for_full_external_release(),
            "must not report drained before NcclCommAborted acks arrive"
        );

        let _ = c.apply(
            Tick(21),
            Event::NcclCommAborted {
                comm_id: cid,
                comm_generation: cgen,
                gang_gpus: gang_gpus.clone(),
                gpu: gang_gpus[0].clone(),
                worker_incarnation: 1,
            },
        );
        assert!(
            !c.is_drained_for_full_external_release(),
            "must wait for rank 1 NcclCommAborted too"
        );
        let _ = c.apply(
            Tick(22),
            Event::NcclCommAborted {
                comm_id: cid,
                comm_generation: cgen,
                gang_gpus: gang_gpus.clone(),
                gpu: gang_gpus[1].clone(),
                worker_incarnation: 1,
            },
        );
        assert!(
            c.is_drained_for_full_external_release(),
            "must report drained once all NCCL comm abort acks return"
        );
        assert_eq!(c.gpu_status_overlays()[&gpu(0)].nccl_comm_bytes, 0);
        assert_eq!(c.gpu_status_overlays()[&gpu(1)].nccl_comm_bytes, 0);
    }

    /// A narrow 1-GPU idle lease acquired with `requested_ideal_gpus = 1` holds dispatch of a
    /// waiting 2-GPU elastic job so the shell can upgrade `[0] -> [0, 1]`, while a partial grant
    /// (`gpu_indices = [0]`, `requested_ideal_gpus = 2`) dispatches immediately at width 1 with
    /// zero thrash.
    #[test]
    fn narrow_idle_lease_holds_for_upgrade_and_partial_grant_dispatches_without_thrash() {
        let mut c = boot(2, PairwiseTopology::NvSwitchFull, 96, 256);
        let _ = c.apply(Tick(2), Event::ExternalArbiterConfigured { required: true });
        // Lease #1 acquired for a 1-GPU job (`requested_ideal_gpus = 1`).
        let _ = c.apply(
            Tick(3),
            Event::ExternalLeaseGranted(ExternalGpuLease {
                lease_id: "lease-1gpu".into(),
                gpu_indices: vec![0],
                vram_cap_bytes: 94 * GIB,
                requested_ideal_gpus: 1,
                ..Default::default()
            }),
        );

        // Submit elastic 2-GPU job (`allowed_widths = [1, 2, 4]` on 2-GPU container).
        let h3 = job(20, Priority::Normal, "minimax-h3", vec![1, 2, 4]);
        let cmds = c.apply(Tick(5), Event::SubmitJob(h3));
        assert!(
            cmds.is_empty(),
            "must hold 2-GPU job for narrow-lease upgrade instead of locking onto width 1: {cmds:?}"
        );
        assert!(c.held_external_lease_wants_width_upgrade_for_waiting());
        assert_eq!((c.queued_len(), c.running_len()), (1, 0));

        // Release narrow lease and simulate a busy host returning partial `[0]` for
        // `requested_ideal_gpus = 2`: must dispatch immediately at width 1 with zero thrash.
        let _ = c.apply(Tick(6), Event::ExternalLeaseReleased { lease_id: "lease-1gpu".into() });
        let partial = c.apply(
            Tick(7),
            Event::ExternalLeaseGranted(ExternalGpuLease {
                lease_id: "lease-partial".into(),
                gpu_indices: vec![0],
                vram_cap_bytes: 94 * GIB,
                requested_ideal_gpus: 2,
                ..Default::default()
            }),
        );
        assert!(
            !c.held_external_lease_wants_width_upgrade_for_waiting(),
            "partial grant matching requested_ideal_gpus must not re-trigger upgrade"
        );
        assert_eq!(dispatched(&partial), vec![JobId(20)]);
    }

    /// Canceling a running multi-GPU job mid-partial-yield (whether the worker replies with
    /// `JobFinished(canceled)` or races with a step-boundary `JobPaused`) must fail the job
    /// cleanly without re-queuing it, abort the stale 4-GPU NCCL communicator, wait for every
    /// `NcclCommAborted` ack before reporting drained, and leave `[0, 1]` clean for new work.
    #[test]
    fn job_canceled_during_partial_yield_drains_comms_and_releases_cleanly() {
        for pause_races_cancel in [false, true] {
            let mut c = boot(4, PairwiseTopology::NvSwitchFull, 96, 256);
            for i in 0..4 {
                warm(&mut c, i, "minimax-h3", 80);
            }
            let _ = c.apply(Tick(2), Event::ExternalArbiterConfigured { required: true });
            let _ = c.apply(Tick(3), grant("lease-cancel-py", 4, 94));

            let mut h3 = job(30, Priority::Normal, "minimax-h3", vec![1, 2, 4]);
            (h3.total_steps, h3.workload_tokens, h3.estimated_one_gpu_ms) =
                (Some(20), 60_000, Some(120_000));
            let m4 = c.apply(Tick(5), Event::SubmitJob(h3));
            let (cid4, cgen4, d4) = finish_comm(&mut c, 6, &m4);
            assert_eq!(dispatched(&d4), vec![JobId(30)]);
            let _ = c.apply(
                Tick(8),
                Event::JobProgress {
                    job_id: JobId(30),
                    gpu: gpu(0),
                    phase: StagePhase::Denoise,
                    step_ms: Some(1_500),
                    remaining_ms: Some(27_000),
                },
            );

            // Start partial yield draining [2, 3].
            let py_cmds = c.apply(
                Tick(10),
                Event::ExternalLeasePartialYieldRequested {
                    lease_id: "lease-cancel-py".into(),
                    gpu_indices: vec![2, 3],
                    reason: "peer_arrived".into(),
                },
            );
            assert_eq!(asked_to_pause(&py_cmds), vec![JobId(30)]);
            assert!(!c.are_ordinals_drained_for_partial_release(&[2, 3]));

            // User cancels the job before it finishes pausing.
            let cancel_cmds = c.apply(
                Tick(11),
                Event::CancelJob {
                    job_id: JobId(30),
                    reason: "user_canceled".into(),
                },
            );
            assert_eq!(
                cancel_cmds
                    .iter()
                    .filter(|cmd| matches!(cmd, Command::CancelWorkerJob { job_id: JobId(30), .. }))
                    .count(),
                4
            );

            // Worker completes either as JobFinished(canceled) or racing JobPaused.
            let term_cmds = if pause_races_cancel {
                c.apply(
                    Tick(12),
                    Event::JobPaused {
                        job_id: JobId(30),
                        state_bytes: 16 << 20,
                        next_step: 4,
                        total_steps: 20,
                    },
                )
            } else {
                c.apply(
                    Tick(12),
                    Event::JobFinished {
                        job_id: JobId(30),
                        ok: false,
                        detail: "canceled".into(),
                    },
                )
            };
            assert!(
                term_cmds.iter().any(|cmd| matches!(
                    cmd,
                    Command::FailJob { job_id: JobId(30), reason } if reason == "user_canceled"
                )),
                "canceled job must emit FailJob with cancel reason: {term_cmds:?}"
            );
            assert_eq!((c.running_len(), c.paused_len(), c.queued_len()), (0, 0, 0));
            let abort_ranks: BTreeSet<PhysicalGpuId> = term_cmds
                .iter()
                .filter_map(|cmd| match cmd {
                    Command::AbortNcclComm { gpu, comm_id, comm_generation, .. }
                        if (*comm_id, *comm_generation) == (cid4, cgen4) =>
                    {
                        Some(gpu.clone())
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(
                abort_ranks,
                BTreeSet::from([gpu(0), gpu(1), gpu(2), gpu(3)]),
                "stale 4-GPU comm must abort across all 4 ranks after cancel"
            );
            assert!(
                !c.are_ordinals_drained_for_partial_release(&[2, 3]),
                "must wait for NcclCommAborted acks before partial release"
            );

            for ord in 0..4 {
                let _ = c.apply(
                    Tick(13),
                    Event::NcclCommAborted {
                        comm_id: cid4,
                        comm_generation: cgen4,
                        gang_gpus: vec![gpu(0), gpu(1), gpu(2), gpu(3)],
                        gpu: gpu(ord),
                        worker_incarnation: 1,
                    },
                );
            }
            assert!(c.are_ordinals_drained_for_partial_release(&[2, 3]));

            let _ = c.apply(
                Tick(14),
                Event::ExternalLeasePartialReleased {
                    lease_id: "lease-cancel-py".into(),
                    released_gpu_indices: vec![2, 3],
                },
            );
            assert_eq!(c.external_lease.as_ref().unwrap().gpu_indices, vec![0, 1]);
            assert!(c.external_lease_yielding_gpus.is_empty());
            for ord in 0..4 {
                assert_eq!(c.gpu_status_overlays()[&gpu(ord)].nccl_comm_bytes, 0);
            }

            // Follow-up job dispatches cleanly on surviving [0, 1].
            let follow = job(31, Priority::Normal, "klein", vec![1]);
            assert_eq!(dispatched(&c.apply(Tick(15), Event::SubmitJob(follow))), vec![JobId(31)]);
        }
    }

    /// A worker dying during a partial yield — either mid-step before `JobPaused` or while
    /// `AbortNcclComm` is awaiting acks — must complete partial-yield drainage without hanging,
    /// respawn the dead worker, and leave the narrowed lease clean.
    #[test]
    fn worker_exited_during_partial_yield_recovers_without_hanging() {
        // Sub-case A: draining GPU 3 dies mid-step before JobPaused.
        {
            let mut c = boot(4, PairwiseTopology::NvSwitchFull, 96, 256);
            for i in 0..4 {
                warm(&mut c, i, "minimax-h3", 80);
            }
            let _ = c.apply(Tick(2), Event::ExternalArbiterConfigured { required: true });
            let _ = c.apply(Tick(3), grant("lease-die-midstep", 4, 94));

            let mut h3 = job(40, Priority::Normal, "minimax-h3", vec![1, 2, 4]);
            (h3.total_steps, h3.workload_tokens, h3.estimated_one_gpu_ms) =
                (Some(20), 60_000, Some(120_000));
            let m4 = c.apply(Tick(5), Event::SubmitJob(h3));
            let (cid4, cgen4, d4) = finish_comm(&mut c, 6, &m4);
            assert_eq!(dispatched(&d4), vec![JobId(40)]);
            let _ = c.apply(
                Tick(8),
                Event::JobProgress {
                    job_id: JobId(40),
                    gpu: gpu(0),
                    phase: StagePhase::Denoise,
                    step_ms: Some(1_500),
                    remaining_ms: Some(27_000),
                },
            );

            let py_cmds = c.apply(
                Tick(10),
                Event::ExternalLeasePartialYieldRequested {
                    lease_id: "lease-die-midstep".into(),
                    gpu_indices: vec![2, 3],
                    reason: "peer_arrived".into(),
                },
            );
            assert_eq!(asked_to_pause(&py_cmds), vec![JobId(40)]);

            // Worker on draining GPU 3 crashes mid-step.
            let die_cmds = c.apply(
                Tick(11),
                Event::WorkerExited {
                    gpu: gpu(3),
                    worker_incarnation: 1,
                    reason: "segfault".into(),
                },
            );
            assert!(die_cmds.iter().any(|cmd| matches!(cmd, Command::FailJob { job_id: JobId(40), .. })));
            assert!(
                !die_cmds.iter().any(|cmd| matches!(cmd, Command::SpawnWorker { .. })),
                "draining GPU 3 must NOT auto-respawn under lease-scoped workers: {die_cmds:?}"
            );
            assert!(c.is_gpu_unleased(&gpu(3)), "dead draining GPU 3 must transition to unleased");
            let abort_peers: BTreeSet<PhysicalGpuId> = die_cmds
                .iter()
                .filter_map(|cmd| match cmd {
                    Command::AbortNcclComm { gpu, comm_id, comm_generation, .. }
                        if (*comm_id, *comm_generation) == (cid4, cgen4) =>
                    {
                        Some(gpu.clone())
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(abort_peers, BTreeSet::from([gpu(0), gpu(1), gpu(2)]));
            assert!(!c.are_ordinals_drained_for_partial_release(&[2, 3]));

            for ord in 0..3 {
                let _ = c.apply(
                    Tick(12),
                    Event::NcclCommAborted {
                        comm_id: cid4,
                        comm_generation: cgen4,
                        gang_gpus: vec![gpu(0), gpu(1), gpu(2), gpu(3)],
                        gpu: gpu(ord),
                        worker_incarnation: 1,
                    },
                );
            }
            assert!(c.are_ordinals_drained_for_partial_release(&[2, 3]));
            let _ = c.apply(
                Tick(13),
                Event::ExternalLeasePartialReleased {
                    lease_id: "lease-die-midstep".into(),
                    released_gpu_indices: vec![2, 3],
                },
            );
            assert_eq!(c.external_lease.as_ref().unwrap().gpu_indices, vec![0, 1]);
            assert!(c.external_lease_yielding_gpus.is_empty());
            for ord in 0..4 {
                assert_eq!(c.gpu_status_overlays()[&gpu(ord)].nccl_comm_bytes, 0);
            }
        }

        // Sub-case B: Job already paused and is resuming on [0, 1], while draining GPU 3 dies
        // before sending its `NcclCommAborted` ack for the obsolete 4-GPU comm.
        {
            let mut c = boot(4, PairwiseTopology::NvSwitchFull, 96, 256);
            for i in 0..4 {
                warm(&mut c, i, "minimax-h3", 80);
            }
            let _ = c.apply(Tick(2), Event::ExternalArbiterConfigured { required: true });
            let _ = c.apply(Tick(3), grant("lease-die-aborting", 4, 94));

            let mut h3 = job(41, Priority::Normal, "minimax-h3", vec![1, 2, 4]);
            (h3.total_steps, h3.workload_tokens, h3.estimated_one_gpu_ms) =
                (Some(20), 60_000, Some(120_000));
            let m4 = c.apply(Tick(5), Event::SubmitJob(h3));
            let (cid4, cgen4, _) = finish_comm(&mut c, 6, &m4);
            let _ = c.apply(
                Tick(8),
                Event::JobProgress {
                    job_id: JobId(41),
                    gpu: gpu(0),
                    phase: StagePhase::Denoise,
                    step_ms: Some(1_500),
                    remaining_ms: Some(27_000),
                },
            );
            let _ = c.apply(
                Tick(10),
                Event::ExternalLeasePartialYieldRequested {
                    lease_id: "lease-die-aborting".into(),
                    gpu_indices: vec![2, 3],
                    reason: "peer_arrived".into(),
                },
            );
            let p_cmds = c.apply(
                Tick(12),
                Event::JobPaused {
                    job_id: JobId(41),
                    state_bytes: 20 << 20,
                    next_step: 4,
                    total_steps: 20,
                },
            );
            let m2: Vec<_> = p_cmds
                .iter()
                .filter(|cmd| matches!(cmd, Command::MintNcclUniqueId { gang_gpus, .. } if *gang_gpus == vec![gpu(0), gpu(1)]))
                .cloned()
                .collect();
            assert_eq!(m2.len(), 1);

            // Ranks 0, 1, 2 ack NcclCommAborted, leaving only rank 3 in aborting_ranks.
            for ord in 0..3 {
                let _ = c.apply(
                    Tick(13),
                    Event::NcclCommAborted {
                        comm_id: cid4,
                        comm_generation: cgen4,
                        gang_gpus: vec![gpu(0), gpu(1), gpu(2), gpu(3)],
                        gpu: gpu(ord),
                        worker_incarnation: 1,
                    },
                );
            }
            assert!(!c.are_ordinals_drained_for_partial_release(&[2, 3]));

            // Rank 3 worker dies instead of replying NcclCommAborted -> drain unblocks cleanly,
            // and paused Job 41 still finishes resuming on [0, 1]!
            let die3 = c.apply(
                Tick(14),
                Event::WorkerExited {
                    gpu: gpu(3),
                    worker_incarnation: 1,
                    reason: "ipc_eof".into(),
                },
            );
            assert!(
                !die3.iter().any(|cmd| matches!(cmd, Command::SpawnWorker { .. })),
                "draining GPU 3 must NOT auto-respawn under lease-scoped workers: {die3:?}"
            );
            assert!(c.is_gpu_unleased(&gpu(3)), "dead draining GPU 3 must transition to unleased");
            assert!(
                c.are_ordinals_drained_for_partial_release(&[2, 3]),
                "worker exit on aborting rank 3 must unblock partial-release drain"
            );
            let _ = c.apply(
                Tick(15),
                Event::ExternalLeasePartialReleased {
                    lease_id: "lease-die-aborting".into(),
                    released_gpu_indices: vec![2, 3],
                },
            );
            let (_, _, d2) = finish_comm(&mut c, 16, &m2);
            assert_eq!(dispatched(&d2), vec![JobId(41)]);
            assert_eq!(c.external_lease.as_ref().unwrap().gpu_indices, vec![0, 1]);
        }
    }

    /// `Event::NcclCommAborted` and `Event::NcclCommReady` maintain accurate per-GPU
    /// `nccl_comm_bytes`:
    /// (a) stale/duplicate `NcclCommAborted` for an older `(comm_id, comm_generation)` never
    ///     zeroes a replacement `Ready` communicator on the same gang;
    /// (b) an interleaved `NcclCommAborted` on rank 0 while a sibling communicator is
    ///     `Initializing` still yields accurate `nccl_comm_bytes` on every rank once `Ready`;
    /// (c) two coexisting `Ready` communicators on the same GPU sum via `saturating_add`.
    #[test]
    fn nccl_comm_recount_ignores_stale_abort_sums_coexisting_and_refreshes_all_ranks_on_ready() {
        const MIB: u64 = 1 << 20;

        // (a) Stale NcclCommAborted after replacement comm is Ready does NOT zero nccl_comm_bytes.
        {
            let mut c = boot(2, PairwiseTopology::NvSwitchFull, 96, 256);
            let mut g1 = job(1, Priority::Normal, "h3", vec![2]);
            g1.explicit_width = true;
            let m1 = c.apply(Tick(5), Event::SubmitJob(g1));
            let (cid1, cgen1, gpus01) = match &m1[0] {
                Command::MintNcclUniqueId { comm_id, comm_generation, gang_gpus, .. } => {
                    (*comm_id, *comm_generation, gang_gpus.clone())
                }
                other => panic!("expected MintNcclUniqueId, got {other:?}"),
            };
            let _ = c.apply(Tick(6), Event::NcclUniqueIdMinted { comm_id: cid1, comm_generation: cgen1, gang_gpus: gpus01.clone(), unique_id_b64: "U1".into(), worker_incarnation: 1 });
            let _ = c.apply(Tick(7), Event::NcclCommReady { comm_id: cid1, comm_generation: cgen1, gang_gpus: gpus01.clone(), gpu: gpus01[0].clone(), worker_incarnation: 1, comm_vram_bytes: 300 * MIB });
            let _ = c.apply(Tick(8), Event::NcclCommReady { comm_id: cid1, comm_generation: cgen1, gang_gpus: gpus01.clone(), gpu: gpus01[1].clone(), worker_incarnation: 1, comm_vram_bytes: 300 * MIB });
            let _ = c.apply(Tick(9), ends(1));

            // Invalidate & abort comm 1 cleanly.
            let _ = c.apply(Tick(10), Event::NcclCommInvalidated { comm_id: cid1, comm_generation: cgen1, gang_gpus: gpus01.clone(), reason: "reset".into() });
            for g in &gpus01 {
                let _ = c.apply(Tick(11), Event::NcclCommAborted { comm_id: cid1, comm_generation: cgen1, gang_gpus: gpus01.clone(), gpu: g.clone(), worker_incarnation: 1 });
            }
            assert_eq!(c.gpu_status_overlays()[&gpu(0)].nccl_comm_bytes, 0);

            // Replacement comm 2 on the same [0, 1] gang becomes Ready with 380 MiB.
            let mut g2 = job(2, Priority::Normal, "h3", vec![2]);
            g2.explicit_width = true;
            let m2 = c.apply(Tick(12), Event::SubmitJob(g2));
            let (cid2, cgen2) = match &m2[0] {
                Command::MintNcclUniqueId { comm_id, comm_generation, .. } => (*comm_id, *comm_generation),
                other => panic!("expected replacement MintNcclUniqueId, got {other:?}"),
            };
            assert_ne!((cid1, cgen1), (cid2, cgen2));
            let _ = c.apply(Tick(13), Event::NcclUniqueIdMinted { comm_id: cid2, comm_generation: cgen2, gang_gpus: gpus01.clone(), unique_id_b64: "U2".into(), worker_incarnation: 1 });
            let _ = c.apply(Tick(14), Event::NcclCommReady { comm_id: cid2, comm_generation: cgen2, gang_gpus: gpus01.clone(), gpu: gpus01[0].clone(), worker_incarnation: 1, comm_vram_bytes: 380 * MIB });
            let _ = c.apply(Tick(15), Event::NcclCommReady { comm_id: cid2, comm_generation: cgen2, gang_gpus: gpus01.clone(), gpu: gpus01[1].clone(), worker_incarnation: 1, comm_vram_bytes: 380 * MIB });
            assert_eq!(c.gpu_status_overlays()[&gpu(0)].nccl_comm_bytes, 380 * MIB);

            // Late/duplicate NcclCommAborted for obsolete (cid1, cgen1) MUST be ignored!
            let _ = c.apply(Tick(16), Event::NcclCommAborted { comm_id: cid1, comm_generation: cgen1, gang_gpus: gpus01.clone(), gpu: gpu(0), worker_incarnation: 1 });
            assert_eq!(
                c.gpu_status_overlays()[&gpu(0)].nccl_comm_bytes,
                380 * MIB,
                "stale NcclCommAborted for older (comm_id, comm_generation) must not zero replacement Ready comm"
            );
        }

        // (b) Interleaved NcclCommAborted while sibling comm is Initializing refreshes all ranks once Ready.
        {
            let mut c = boot(4, PairwiseTopology::NvSwitchFull, 96, 256);
            let mut g4 = job(10, Priority::Normal, "h3", vec![4]);
            g4.explicit_width = true;
            let m4 = c.apply(Tick(5), Event::SubmitJob(g4));
            let (cid4, cgen4, gpus4) = match &m4[0] {
                Command::MintNcclUniqueId { comm_id, comm_generation, gang_gpus, .. } => {
                    (*comm_id, *comm_generation, gang_gpus.clone())
                }
                other => panic!("expected 4-GPU MintNcclUniqueId, got {other:?}"),
            };
            let _ = c.apply(Tick(6), Event::NcclUniqueIdMinted { comm_id: cid4, comm_generation: cgen4, gang_gpus: gpus4.clone(), unique_id_b64: "U4".into(), worker_incarnation: 1 });
            for g in &gpus4 {
                let _ = c.apply(Tick(7), Event::NcclCommReady { comm_id: cid4, comm_generation: cgen4, gang_gpus: gpus4.clone(), gpu: g.clone(), worker_incarnation: 1, comm_vram_bytes: 400 * MIB });
            }
            let _ = c.apply(Tick(8), ends(10));

            // Start aborting [0, 1, 2, 3] AND start initializing sibling [0, 1] comm.
            let _ = c.apply(Tick(9), Event::NcclCommInvalidated { comm_id: cid4, comm_generation: cgen4, gang_gpus: gpus4.clone(), reason: "shrink".into() });
            let mut g2 = job(11, Priority::Normal, "h3", vec![2]);
            g2.explicit_width = true;
            g2.preferred_gpus = vec![gpu(0), gpu(1)];
            let m2 = c.apply(Tick(10), Event::SubmitJob(g2));
            let (cid2, cgen2, gpus2) = match &m2[0] {
                Command::MintNcclUniqueId { comm_id, comm_generation, gang_gpus, .. } => {
                    (*comm_id, *comm_generation, gang_gpus.clone())
                }
                other => panic!("expected 2-GPU MintNcclUniqueId, got {other:?}"),
            };
            let _ = c.apply(Tick(11), Event::NcclUniqueIdMinted { comm_id: cid2, comm_generation: cgen2, gang_gpus: gpus2.clone(), unique_id_b64: "U2".into(), worker_incarnation: 1 });
            // Rank 0 reports Ready for [0, 1] FIRST.
            let _ = c.apply(Tick(12), Event::NcclCommReady { comm_id: cid2, comm_generation: cgen2, gang_gpus: gpus2.clone(), gpu: gpus2[0].clone(), worker_incarnation: 1, comm_vram_bytes: 250 * MIB });
            // Interleaved NcclCommAborted for [0, 1, 2, 3] arrives on rank 0 while [0, 1] is still Initializing.
            let _ = c.apply(Tick(13), Event::NcclCommAborted { comm_id: cid4, comm_generation: cgen4, gang_gpus: gpus4.clone(), gpu: gpus2[0].clone(), worker_incarnation: 1 });
            // Rank 1 completes [0, 1] -> promotes to Ready; BOTH ranks must report 250 MiB!
            let _ = c.apply(Tick(14), Event::NcclCommReady { comm_id: cid2, comm_generation: cgen2, gang_gpus: gpus2.clone(), gpu: gpus2[1].clone(), worker_incarnation: 1, comm_vram_bytes: 250 * MIB });
            assert_eq!(c.gpu_status_overlays()[&gpus2[0]].nccl_comm_bytes, 250 * MIB);
            assert_eq!(c.gpu_status_overlays()[&gpus2[1]].nccl_comm_bytes, 250 * MIB);
        }

        // (c) Two coexisting Ready communicators on GPU 0 sum via saturating_add and decrement cleanly.
        {
            let mut c = boot(4, PairwiseTopology::NvSwitchFull, 96, 256);
            // Comm A on [0, 1] (200 MiB).
            let mut ga = job(20, Priority::Normal, "h3", vec![2]);
            ga.explicit_width = true;
            ga.preferred_gpus = vec![gpu(0), gpu(1)];
            let ma = c.apply(Tick(5), Event::SubmitJob(ga));
            let (cida, cgena, gpusa) = match &ma[0] {
                Command::MintNcclUniqueId { comm_id, comm_generation, gang_gpus, .. } => {
                    (*comm_id, *comm_generation, gang_gpus.clone())
                }
                other => panic!("expected comm A MintNcclUniqueId, got {other:?}"),
            };
            let _ = c.apply(Tick(6), Event::NcclUniqueIdMinted { comm_id: cida, comm_generation: cgena, gang_gpus: gpusa.clone(), unique_id_b64: "UA".into(), worker_incarnation: 1 });
            for g in &gpusa {
                let _ = c.apply(Tick(7), Event::NcclCommReady { comm_id: cida, comm_generation: cgena, gang_gpus: gpusa.clone(), gpu: g.clone(), worker_incarnation: 1, comm_vram_bytes: 200 * MIB });
            }
            let _ = c.apply(Tick(8), ends(20));

            // Comm B on [0, 1, 2, 3] (350 MiB), coexisting with Comm A on GPUs 0 and 1.
            let mut gb = job(21, Priority::Normal, "h3", vec![4]);
            gb.explicit_width = true;
            let mb = c.apply(Tick(9), Event::SubmitJob(gb));
            let (cidb, cgenb, gpusb) = match &mb[0] {
                Command::MintNcclUniqueId { comm_id, comm_generation, gang_gpus, .. } => {
                    (*comm_id, *comm_generation, gang_gpus.clone())
                }
                other => panic!("expected comm B MintNcclUniqueId, got {other:?}"),
            };
            let _ = c.apply(Tick(10), Event::NcclUniqueIdMinted { comm_id: cidb, comm_generation: cgenb, gang_gpus: gpusb.clone(), unique_id_b64: "UB".into(), worker_incarnation: 1 });
            for g in &gpusb {
                let _ = c.apply(Tick(11), Event::NcclCommReady { comm_id: cidb, comm_generation: cgenb, gang_gpus: gpusb.clone(), gpu: g.clone(), worker_incarnation: 1, comm_vram_bytes: 350 * MIB });
            }
            assert_eq!(c.gpu_status_overlays()[&gpu(0)].nccl_comm_bytes, 550 * MIB);
            assert_eq!(c.gpu_status_overlays()[&gpu(1)].nccl_comm_bytes, 550 * MIB);
            assert_eq!(c.gpu_status_overlays()[&gpu(2)].nccl_comm_bytes, 350 * MIB);
            let _ = c.apply(Tick(12), ends(21));

            // Abort Comm B -> GPUs 0 and 1 recount down to Comm A's 200 MiB, GPUs 2 and 3 to 0.
            let _ = c.apply(Tick(13), Event::NcclCommInvalidated { comm_id: cidb, comm_generation: cgenb, gang_gpus: gpusb.clone(), reason: "evict".into() });
            for g in &gpusb {
                let _ = c.apply(Tick(14), Event::NcclCommAborted { comm_id: cidb, comm_generation: cgenb, gang_gpus: gpusb.clone(), gpu: g.clone(), worker_incarnation: 1 });
            }
            assert_eq!(c.gpu_status_overlays()[&gpu(0)].nccl_comm_bytes, 200 * MIB);
            assert_eq!(c.gpu_status_overlays()[&gpu(1)].nccl_comm_bytes, 200 * MIB);
            assert_eq!(c.gpu_status_overlays()[&gpu(2)].nccl_comm_bytes, 0);
            assert_eq!(c.gpu_status_overlays()[&gpu(3)].nccl_comm_bytes, 0);
        }
    }

    /// A queued co-resident multiplexed LLM job must NOT be dispatched onto a GPU currently
    /// draining for a partial external arbiter yield (preventing `PartialReleased` starvation).
    #[test]
    fn multiplexed_coresident_job_does_not_dispatch_onto_partial_yield_draining_gpu() {
        let mut c = leased(2, 2, 24);
        for ord in 0..2 {
            let _ = c.apply(
                Tick(4),
                Event::WorkerLlmConcurrency {
                    gpu: gpu(ord),
                    worker_incarnation: 1,
                    enabled: true,
                },
            );
        }

        // Run a non-yieldable multiplexed LLM job on GPU 1 and keep GPU 0 busy with a different model.
        let mut other = job(50, Priority::Normal, "klein", vec![1]);
        other.yieldable = false;
        other.preferred_gpus = vec![gpu(0)];
        assert_eq!(dispatched(&c.apply(Tick(5), Event::SubmitJob(other))), vec![JobId(50)]);

        let mut llm1 = job(51, Priority::Interactive, "qwen4", vec![1]);
        llm1.yieldable = false;
        llm1.preferred_gpus = vec![gpu(1)];
        assert_eq!(dispatched(&c.apply(Tick(6), Event::SubmitJob(llm1))), vec![JobId(51)]);

        // Request partial yield draining GPU 1; llm1 is non-yieldable so GPU 1 stays Busy(yielding=false).
        let _ = c.apply(
            Tick(7),
            Event::ExternalLeasePartialYieldRequested {
                lease_id: "lease-a".into(),
                gpu_indices: vec![1],
                reason: "peer_arrived".into(),
            },
        );
        assert!(!c.are_ordinals_drained_for_partial_release(&[1]));

        // Submitting a second same-model multiplexed LLM job must NOT co-reside onto draining GPU 1.
        let mut llm2 = job(52, Priority::Interactive, "qwen4", vec![1]);
        llm2.yieldable = false;
        llm2.preferred_gpus = vec![gpu(1)];
        let d = c.apply(Tick(8), Event::SubmitJob(llm2));
        assert!(
            dispatched(&d).is_empty(),
            "queued multiplexed LLM job must not co-reside onto a partial-yield draining GPU: {d:?}"
        );
        assert_eq!(c.queued_len(), 1);

        // Once llm1 finishes, GPU 1 drains cleanly without llm2 jumping onto it!
        let _ = c.apply(Tick(9), ends(51));
        assert!(
            c.are_ordinals_drained_for_partial_release(&[1]),
            "GPU 1 must drain cleanly once llm1 completes"
        );
    }

    /// `external_lease_awaiting_spawning_gpus` MUST NOT over-block waiting jobs when spawning
    /// GPUs cannot actually produce a strictly wider valid gang (3-GPU lease for `[1, 2, 4]`,
    /// sibling GPUs busy with another job, NVLink island mismatch, insufficient heterogeneous
    /// lease VRAM cap, or non-retryable spawn fault -> recovery), and cold
    /// `external_lease_request_spec` clamps `ideal_gpus` via `desired_ideal_gpus`.
    #[test]
    fn external_lease_awaiting_spawning_gpus_handles_3gpu_busy_island_vram_and_fault_recovery() {
        // 1. 3-GPU lease [0, 1, 2] with allowed_widths = [1, 2, 4]: GPUs 0 & 1 live, GPU 2
        //    spawning -> cannot reach width 4, so dispatches IMMEDIATELY at width 2!
        {
            let mut c = Core::new();
            let _ = c.apply(
                Tick(0),
                Event::BootTopology {
                    gpus: (0..4)
                        .map(|i| GpuDeviceInfo { gpu: gpu(i), ordinal: i, total_vram_bytes: 96 * GIB })
                        .collect(),
                    topology: PairwiseTopology::NvSwitchFull,
                    host_budget_limit_bytes: 256 * GIB,
                    external_lease_required: true,
                },
            );
            let _ = c.apply(Tick(1), Event::SubmitJob(job(1, Priority::Normal, "h3", vec![1, 2, 4])));
            let _ = c.apply(
                Tick(2),
                Event::ExternalLeaseGranted(ExternalGpuLease {
                    lease_id: "lease-3gpu".into(),
                    gpu_indices: vec![0, 1, 2],
                    vram_cap_bytes: 48 * GIB,
                    time_slice_ms: 15_000,
                    requested_ideal_gpus: 4,
                    ..Default::default()
                }),
            );
            // Only GPU 0 registered -> still awaits GPU 1 to reach width 2.
            assert!(c.apply(Tick(3), Event::WorkerRegistered {
                gpu: gpu(0), worker_incarnation: 1, step_yield: true, nccl_version: 22000,
            }).is_empty());
            // GPU 1 registers while GPU 2 is still spawning -> dispatches (mints comm) at width 2!
            let reg1 = c.apply(Tick(4), Event::WorkerRegistered {
                gpu: gpu(1), worker_incarnation: 1, step_yield: true, nccl_version: 22000,
            });
            assert!(
                reg1.iter().any(|cmd| matches!(
                    cmd,
                    Command::MintNcclUniqueId { gang_gpus, .. } if gang_gpus.len() == 2
                )),
                "3-GPU lease with [0, 1] live and GPU 2 spawning must immediately launch width 2: {reg1:?}"
            );
        }

        // 2. Busy GPUs running another job: 4-GPU lease [0, 1, 2, 3], GPUs 0 & 1 busy with
        //    Job 10, GPU 2 live idle, GPU 3 spawning, waiting Job 11 has allowed_widths = [1, 4].
        //    Since GPUs 0 & 1 are busy with another job, {2, 3} cannot form width 4 -> dispatches
        //    Job 11 immediately on GPU 2 at width 1!
        {
            let mut c = Core::new();
            let _ = c.apply(
                Tick(0),
                Event::BootTopology {
                    gpus: (0..4)
                        .map(|i| GpuDeviceInfo { gpu: gpu(i), ordinal: i, total_vram_bytes: 96 * GIB })
                        .collect(),
                    topology: PairwiseTopology::NvSwitchFull,
                    host_budget_limit_bytes: 256 * GIB,
                    external_lease_required: true,
                },
            );
            let _ = c.apply(
                Tick(1),
                Event::ExternalLeaseGranted(ExternalGpuLease {
                    lease_id: "lease-busy".into(),
                    gpu_indices: vec![0, 1, 2, 3],
                    vram_cap_bytes: 48 * GIB,
                    time_slice_ms: 15_000,
                    requested_ideal_gpus: 4,
                    ..Default::default()
                }),
            );
            for ord in 0..3 {
                let _ = c.apply(Tick(2), Event::WorkerRegistered {
                    gpu: gpu(ord), worker_incarnation: 1, step_yield: true, nccl_version: 22000,
                });
            }
            let mut blocker = job(10, Priority::Interactive, "blocker", vec![2]);
            blocker.explicit_width = true;
            blocker.yieldable = false;
            blocker.preferred_gpus = vec![gpu(0), gpu(1)];
            let m = c.apply(Tick(3), Event::SubmitJob(blocker));
            let (_, _, d) = finish_comm(&mut c, 4, &m);
            assert_eq!(dispatched(&d), vec![JobId(10)]);

            let mut j11 = job(11, Priority::Normal, "w14", vec![1, 4]);
            j11.yieldable = false;
            let d11 = c.apply(Tick(6), Event::SubmitJob(j11));
            assert_eq!(
                dispatched(&d11),
                vec![JobId(11)],
                "Job 11 must dispatch immediately on GPU 2 at width 1 when [0, 1] are busy: {d11:?}"
            );
        }

        // 3. NVLink island mismatch: islands [[0, 1], [2, 3]], lease [0, 2], GPU 0 live, GPU 2
        //    spawning -> {0, 2} has no width-2 island -> dispatches immediately on GPU 0 at width 1!
        //    Also check cold external_lease_request_spec clamps ideal_gpus when GPU 3 is faulted.
        {
            let mut c = Core::new();
            let _ = c.apply(
                Tick(0),
                Event::BootTopology {
                    gpus: (0..4)
                        .map(|i| GpuDeviceInfo { gpu: gpu(i), ordinal: i, total_vram_bytes: 96 * GIB })
                        .collect(),
                    topology: PairwiseTopology::NvLinkIslands {
                        islands: vec![
                            vec![gpu(0), gpu(1)],
                            vec![gpu(2), gpu(3)],
                        ],
                    },
                    host_budget_limit_bytes: 256 * GIB,
                    external_lease_required: true,
                },
            );
            let _ = c.apply(Tick(1), Event::GpuFault { gpu: gpu(3), reason: "xid 79".into() });
            let _ = c.apply(Tick(1), Event::SubmitJob(job(20, Priority::Normal, "h3", vec![1, 2, 4])));
            let req = c.external_lease_request_spec().unwrap();
            assert_eq!(
                (req.min_gpus, req.ideal_gpus),
                (1, 2),
                "faulted GPU 3 on 4-GPU node must clamp cold AcquireLease ideal_gpus to 2"
            );
            let _ = c.apply(Tick(1), Event::GpuRecovered { gpu: gpu(3) });

            let _ = c.apply(
                Tick(2),
                Event::ExternalLeaseGranted(ExternalGpuLease {
                    lease_id: "lease-cross-island".into(),
                    gpu_indices: vec![0, 2],
                    vram_cap_bytes: 48 * GIB,
                    time_slice_ms: 15_000,
                    requested_ideal_gpus: 4,
                    ..Default::default()
                }),
            );
            let reg0 = c.apply(Tick(3), Event::WorkerRegistered {
                gpu: gpu(0), worker_incarnation: 1, step_yield: true, nccl_version: 22000,
            });
            assert_eq!(
                dispatched(&reg0),
                vec![JobId(20)],
                "cross-island [0, 2] cannot form width-2 gang; must dispatch immediately on GPU 0"
            );
        }

        // 4. Heterogeneous lease VRAM cap: [63 GiB, 4 GiB], job needs 12 GiB -> spawning GPU 1
        //    cannot fit 12 GiB, so GPU 0 dispatches immediately at width 1!
        {
            let mut c = Core::new();
            let _ = c.apply(
                Tick(0),
                Event::BootTopology {
                    gpus: (0..2)
                        .map(|i| GpuDeviceInfo { gpu: gpu(i), ordinal: i, total_vram_bytes: 96 * GIB })
                        .collect(),
                    topology: PairwiseTopology::NvSwitchFull,
                    host_budget_limit_bytes: 256 * GIB,
                    external_lease_required: true,
                },
            );
            let mut big = job(30, Priority::Normal, "big", vec![1, 2]);
            big.per_rank_vram_bytes = 12 * GIB;
            big.needs_vram_bytes = Some(12 * GIB);
            let _ = c.apply(Tick(1), Event::SubmitJob(big));

            let mut caps = BTreeMap::new();
            caps.insert(0, 63 * GIB);
            caps.insert(1, 4 * GIB);
            let _ = c.apply(
                Tick(2),
                Event::ExternalLeaseGranted(ExternalGpuLease {
                    lease_id: "lease-het-vram".into(),
                    gpu_indices: vec![0, 1],
                    vram_cap_bytes: 4 * GIB,
                    gpu_vram_caps: caps,
                    time_slice_ms: 15_000,
                    requested_ideal_gpus: 2,
                    ..Default::default()
                }),
            );
            let reg0 = c.apply(Tick(3), Event::WorkerRegistered {
                gpu: gpu(0), worker_incarnation: 1, step_yield: true, nccl_version: 22000,
            });
            assert_eq!(
                dispatched(&reg0),
                vec![JobId(30)],
                "spawning GPU 1 with 4 GiB cap cannot fit 12 GiB job; must dispatch immediately on GPU 0"
            );
        }

        // 5. Non-retryable spawn failure (GpuFault) clears `spawning`, immediately unblocking
        //    dispatch on healthy sibling GPU 0, and subsequent GpuRecovered emits SpawnWorker(inc 2).
        {
            let mut c = Core::new();
            let _ = c.apply(
                Tick(0),
                Event::BootTopology {
                    gpus: (0..2)
                        .map(|i| GpuDeviceInfo { gpu: gpu(i), ordinal: i, total_vram_bytes: 96 * GIB })
                        .collect(),
                    topology: PairwiseTopology::NvSwitchFull,
                    host_budget_limit_bytes: 256 * GIB,
                    external_lease_required: true,
                },
            );
            let _ = c.apply(Tick(1), Event::SubmitJob(job(40, Priority::Normal, "h3", vec![1, 2])));
            let _ = c.apply(
                Tick(2),
                Event::ExternalLeaseGranted(ExternalGpuLease {
                    lease_id: "lease-fault-rec".into(),
                    gpu_indices: vec![0, 1],
                    vram_cap_bytes: 48 * GIB,
                    time_slice_ms: 15_000,
                    requested_ideal_gpus: 2,
                    ..Default::default()
                }),
            );
            // GPU 0 registers while GPU 1 is still spawning -> waits briefly.
            assert!(c.apply(Tick(3), Event::WorkerRegistered {
                gpu: gpu(0), worker_incarnation: 1, step_yield: true, nccl_version: 22000,
            }).is_empty());
            // GPU 1 fails startup -> GpuFault clears `spawning`, immediately dispatching Job 40 on GPU 0!
            let fault1 = c.apply(Tick(4), Event::GpuFault {
                gpu: gpu(1), reason: "worker initialization failed".into(),
            });
            assert!(!c.gpus[&gpu(1)].spawning);
            assert_eq!(dispatched(&fault1), vec![JobId(40)]);
            // Subsequent GpuRecovered cleanly emits SpawnWorker(inc 2) with zero ghost-spawning stall.
            let rec1 = c.apply(Tick(5), Event::GpuRecovered { gpu: gpu(1) });
            assert_eq!(
                rec1,
                vec![Command::SpawnWorker { gpu: gpu(1), next_incarnation: 2 }]
            );
        }
    }

    /// When a 1-GPU yieldable job runs on the yielded GPU (`[1]`) while a sibling GPU (`[0]`) in
    /// the lease is idle with enough `leased_room`, `plan_partial_yield` MUST keep GPU 0 alive
    /// (`Partial { draining_ordinals: [1] }`) so the job pauses and resumes on GPU 0 instead of
    /// over-escalating to `FullRelease` — while still returning `FullRelease` if GPU 0 lacks room.
    #[test]
    fn plan_partial_yield_keeps_idle_sibling_gpu_when_1gpu_job_runs_on_yielded_gpu() {
        let mut c = leased(2, 2, 48);
        let mut j = job(60, Priority::Normal, "solo-movable", vec![1]);
        j.yieldable = true;
        j.total_steps = Some(20);
        j.per_rank_vram_bytes = 12 * GIB;
        j.needs_vram_bytes = Some(12 * GIB);
        j.preferred_gpus = vec![gpu(1)];
        assert_eq!(dispatched(&c.apply(Tick(5), Event::SubmitJob(j))), vec![JobId(60)]);
        assert!(matches!(c.gpu_state(&gpu(0)), Some(GpuState::Healthy { .. })));
        assert!(matches!(c.gpu_state(&gpu(1)), Some(GpuState::Busy { job_id: JobId(60), .. })));

        // GPU 0 has 48 GiB leased room (>= 12 GiB) -> Partial([1]), NOT FullRelease!
        assert_eq!(
            c.plan_partial_yield("lease-a", &[1]),
            PartialYieldPlan::Partial {
                draining_ordinals: vec![1],
            }
        );

        // If GPU 0's cap is only 4 GiB (< 12 GiB needed), remaining GPU 0 cannot run Job 60 -> FullRelease.
        let mut tight = c.clone();
        tight.external_lease.as_mut().unwrap().gpu_vram_caps.insert(0, 4 * GIB);
        assert_eq!(
            tight.plan_partial_yield("lease-a", &[1]),
            PartialYieldPlan::FullRelease
        );

        // Verify the full move: PartialYield([1]) pauses Job 60 off GPU 1 and resumes it on GPU 0.
        let py = c.apply(
            Tick(10),
            Event::ExternalLeasePartialYieldRequested {
                lease_id: "lease-a".into(),
                gpu_indices: vec![1],
                reason: "peer_arrived".into(),
            },
        );
        assert_eq!(asked_to_pause(&py), vec![JobId(60)]);
        let paused = c.apply(
            Tick(12),
            Event::JobPaused {
                job_id: JobId(60),
                state_bytes: 16 << 20,
                next_step: 4,
                total_steps: 20,
            },
        );
        assert!(
            paused.iter().any(|cmd| matches!(
                cmd,
                Command::DispatchGangRank { job_id: JobId(60), gpu: g, resume_checkpoint: true, .. }
                    if *g == gpu(0)
            )),
            "paused 1-GPU job must resume on surviving sibling GPU 0: {paused:?}"
        );
        assert!(c.are_ordinals_drained_for_partial_release(&[1]));
    }

    #[test]
    fn live_vram_cap_update_updates_per_gpu_caps_and_unblocks_waiting_on_expand() {
        let mut c = leased(2, 2, 94);
        // Shrink GPU 0 to 47 GiB while GPU 1 stays at 94 GiB.
        assert!(c
            .apply(
                Tick(5),
                Event::ExternalLeaseVramCapUpdated {
                    lease_id: "lease-a".into(),
                    gpu_indices: vec![0],
                    vram_cap_bytes: 47 * GIB,
                },
            )
            .is_empty());
        let lease = c.external_lease.as_ref().unwrap();
        assert_eq!(lease.vram_cap_for_gpu(0), 47 * GIB);
        assert_eq!(lease.vram_cap_for_gpu(1), 94 * GIB);
        assert_eq!(lease.vram_cap_bytes, 47 * GIB);

        // Shrink GPU 1 to 10 GiB too, then submit a job needing 16 GiB (stays queued until ExpandVram).
        let _ = c.apply(
            Tick(6),
            Event::ExternalLeaseVramCapUpdated {
                lease_id: "lease-a".into(),
                gpu_indices: vec![0, 1],
                vram_cap_bytes: 10 * GIB,
            },
        );
        let mut big = job(3, Priority::Normal, "big", vec![1]);
        big.per_rank_vram_bytes = 16 * GIB;
        big.needs_vram_bytes = Some(16 * GIB);
        assert!(c.apply(Tick(7), Event::SubmitJob(big)).is_empty());
        assert_eq!((c.queued_len(), c.running_len()), (1, 0));

        // ExpandVram raises GPU 0 back to 94 GiB -> job dispatches immediately on GPU 0.
        let d = c.apply(
            Tick(8),
            Event::ExternalLeaseVramCapUpdated {
                lease_id: "lease-a".into(),
                gpu_indices: vec![0],
                vram_cap_bytes: 94 * GIB,
            },
        );
        assert_eq!(dispatched(&d), vec![JobId(3)]);
    }
}
