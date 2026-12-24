//! Pure deterministic value types for `Engine::NodeScheduler` (`cl-1443`, `cl-1444`).
//! ZERO I/O, ZERO `Instant`, ZERO `HashMap` (`BTreeMap`/`BTreeSet`/`VecDeque` only).

use std::collections::BTreeSet;
use api::machine::{InterconnectClass, RequestPriority};
use executor_api::{AttemptId, GangControlStamp, GpuResidency, JobId, PhysicalGpuId, ScopeId, StagePhase};
use serde::{Deserialize, Serialize};

/// Monotonic millisecond tick supplied by the shell or WAL replay harness.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Tick(pub u64);
impl Tick { pub fn elapsed_since(self, earlier: Tick) -> u64 { self.0.saturating_sub(earlier.0) } }

/// Static hardware identity of one physical GPU discovered at boot.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GpuDeviceInfo { pub gpu: PhysicalGpuId, pub ordinal: u32, pub total_vram_bytes: u64 }

/// Exact pairwise GPU interconnect topology (NOT a flat whole-node class).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PairwiseTopology { #[default] SingleGpu, PcieOnly, NvSwitchFull, NvLinkIslands { islands: Vec<Vec<PhysicalGpuId>> } }
impl PairwiseTopology {
    pub fn to_interconnect_class(&self) -> InterconnectClass {
        match self {
            Self::SingleGpu | Self::PcieOnly => InterconnectClass::PcieFast,
            Self::NvSwitchFull => InterconnectClass::NvSwitchFull,
            Self::NvLinkIslands { islands } => InterconnectClass::NvLinkIslands { island_size: islands.iter().map(|i| i.len() as u32).max().unwrap_or(1) },
        }
    }
}
/// Authoritative per-GPU lifecycle state unifying lost, faulted, and foreign GPUs in `Out`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GpuState {
    Healthy { idle_since: Tick },
    Busy { job_id: JobId, gang_gpus: Vec<PhysicalGpuId>, phase: StagePhase },
    DrainingForGang { target_job: JobId },
    StagingForExpand { target_job: JobId },
    Suspended { victim_job_id: JobId, lending_gpu: PhysicalGpuId, borrower_job_id: Option<JobId> },
    Out { reason: String },
}
impl Default for GpuState { fn default() -> Self { Self::Out { reason: "spawning".into() } } }
/// Per-GPU live residency & preemption overlay exported for Calcifer quoting and status frames.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GpuStatusOverlay {
    pub gpu: PhysicalGpuId, pub tier1_capable: bool, pub tier2_yield_eta_ms: Option<u64>,
    pub nvml_free_bytes: u64, pub varena_reclaimable_bytes: u64, pub varena_pinned_bytes: u64,
    pub nccl_comm_bytes: u64, pub warm_models: Vec<String>,
    #[serde(default)] pub telemetry_reported: bool,
    /// A residency report from this worker, distinct from a driver-only refresh.
    #[serde(default)] pub worker_reported: bool,
    #[serde(default)] pub busy: bool,
    #[serde(default)] pub host_ram_used_bytes: u64,
}
/// Canonical sorted GPU UUID tuple identifying a lazy per-gang NCCL communicator (`cl-1444`).
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct CommKey(pub Vec<PhysicalGpuId>);
impl CommKey {
    pub fn new(mut gpus: Vec<PhysicalGpuId>) -> Self { gpus.sort(); gpus.dedup(); Self(gpus) }
    pub fn contains(&self, gpu: &PhysicalGpuId) -> bool { self.0.binary_search(gpu).is_ok() }
    pub fn rank0(&self) -> Option<&PhysicalGpuId> { self.0.first() }
    pub fn len(&self) -> usize { self.0.len() }
    pub fn is_empty(&self) -> bool { self.0.is_empty() }
}
/// Lifecycle state of one cached per-gang NCCL communicator (`cl-1444`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CommState {
    Minting { comm_id: u64, comm_generation: u64, waiting_jobs: Vec<JobId> },
    Initializing { comm_id: u64, comm_generation: u64, ready_ranks: BTreeSet<PhysicalGpuId>, waiting_jobs: Vec<JobId> },
    Ready { comm_id: u64, comm_generation: u64, comm_vram_bytes: u64 },
    Aborting { comm_id: u64, comm_generation: u64 },
}
impl CommState {
    pub fn ids(&self) -> (u64, u64) {
        match *self { Self::Minting { comm_id, comm_generation, .. } | Self::Initializing { comm_id, comm_generation, .. } | Self::Ready { comm_id, comm_generation, .. } | Self::Aborting { comm_id, comm_generation } => (comm_id, comm_generation) }
    }
}
/// Priority class ordered lowest -> highest (`Background < Normal < Interactive < Child`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobPriority { Background, #[default] Normal, Interactive, Child }
impl JobPriority {
    /// Scheduling priority class when a job does NOT have a parked GPU parent awaiting it.
    /// Legacy `JobPriority::Child` collapses to `Normal` so unparked workflow children never
    /// jump ahead of interactive renders (`GEMINI-NEXT-11` §4 #4).
    pub const fn scheduling_class(self) -> Self {
        match self {
            Self::Child => Self::Normal,
            other => other,
        }
    }
    pub fn to_request_priority(self) -> RequestPriority {
        match self { Self::Child | Self::Interactive => RequestPriority::Interactive, Self::Normal => RequestPriority::Background, Self::Background => RequestPriority::Speculative }
    }
    pub fn is_non_interactive(self) -> bool { matches!(self, Self::Normal | Self::Background) }
}

fn default_true() -> bool { true }

/// Complete deterministic scheduling specification for one submitted job (`cl-1443`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct JobSpec {
    pub id: JobId, pub scope_id: ScopeId, pub caller_id: Option<JobId>,
    pub priority: JobPriority, pub enqueued_at: Tick, pub model_key: String,
    pub allowed_widths: Vec<u32>, pub estimated_one_gpu_ms: Option<u64>,
    pub workload_tokens: usize, pub cold_load_ms: u64,
    pub per_rank_vram_bytes: u64,
    /// Uncapped per-rank VRAM demand (weights + KV cache / activation & runtime overhead)
    /// required before Tier-1 co-residency or Tier-2 preemption/borrowing may admit this job
    /// onto a busy or yielded GPU (`#5158`, `B5`). When `0`, falls back to `per_rank_vram_bytes`;
    /// when larger, a down-clamped exclusive placement estimate MUST NOT authorize Tier-1 or
    /// Tier-2 borrowing.
    #[serde(default)] pub concurrent_vram_bytes: u64,
    pub per_rank_host_ram_bytes: u64,
    #[serde(default)] pub per_rank_host_ram_credit_bytes: u64,
    pub shared_slab_key: Option<String>, pub shared_slab_bytes: u64,
    pub preferred_gpus: Vec<PhysicalGpuId>, pub is_gang_capable: bool,
    /// True when this job can execute via an independent standalone worker process while
    /// borrowing a busy or suspended GPU (so the permanent worker is not deadlocked).
    #[serde(default)] pub independent_borrower_path: bool,
    /// True when this job ALWAYS executes via a standalone worker even on an idle `Exclusive`
    /// GPU (custom-GPU `.wasm` workers); native Strassen interactive jobs stay `false` so idle
    /// GPUs reuse their warm permanent worker while borrowed/co-resident GPUs run standalone.
    #[serde(default)] pub exclusive_standalone_path: bool,
    #[serde(default)] pub explicit_width: bool,
    /// True when this job targets a native Strassen LLM construction capable of sharing one
    /// persistent worker (`WorkerLlmHost`) concurrently across multiple active chats (`cr-445`).
    #[serde(default)] pub shared_llm_model: bool,
    /// Opt-in flag enabling elastic mid-run gang scaling (`cr-468`, defaults `false` until Phase 2/3).
    #[serde(default)] pub elastic_gang_capable: bool,
    /// Optional total denoising step count for elastic cost-benefit gating (`cr-468`).
    #[serde(default)] pub total_steps: Option<u64>,
    /// Optional override for warm (VRAM/shared-host) expand attach latency in ms (`cr-468`).
    #[serde(default)] pub est_attach_warm_ms: Option<u64>,
    /// Optional override for cold expand attach latency in ms (`cr-468`).
    #[serde(default)] pub est_attach_cold_ms: Option<u64>,
}
impl JobSpec {
    /// Maximum optional per-rank host-RAM credit ceiling (`>= per_rank_host_ram_bytes`).
    pub fn effective_host_ram_credit_bytes(&self) -> u64 {
        self.per_rank_host_ram_credit_bytes.max(self.per_rank_host_ram_bytes)
    }

    /// Effective uncapped per-rank VRAM demand required before Tier-1 co-residency or Tier-2
    /// preemption/borrowing may admit this job onto a busy or yielded GPU (`#5158`, `B5`). Never
    /// lower than `per_rank_vram_bytes`.
    pub fn effective_concurrent_vram_bytes(&self) -> u64 {
        self.concurrent_vram_bytes.max(self.per_rank_vram_bytes)
    }
}

/// Pure input events processed by [`super::Core::apply`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Event {
    BootTopology { gpus: Vec<GpuDeviceInfo>, topology: PairwiseTopology, host_budget_limit_bytes: u64 },
    WorkerRegistered { gpu: PhysicalGpuId, worker_incarnation: u64, step_yield: bool, nccl_version: i32, #[serde(default)] can_serve_concurrent_borrower: bool },
    /// Advertises whether a registered permanent worker supports concurrent same-model shared-LLM
    /// multiplexing (`Hello.concurrent_llm > 0`, `cr-445`).
    WorkerLlmConcurrency { gpu: PhysicalGpuId, worker_incarnation: u64, enabled: bool },
    WorkerExited { gpu: PhysicalGpuId, worker_incarnation: u64, reason: String },
    GpuFault { gpu: PhysicalGpuId, reason: String },
    GpuRecovered { gpu: PhysicalGpuId },
    ResidencyReport { gpu: PhysicalGpuId, worker_incarnation: u64, residency: GpuResidency },
    /// Update live driver free VRAM (without overwriting newer worker residency report fields)
    /// and/or clear stale reclaimable/warm residency after a confirmed idle eviction.
    NvmlFreeUpdated { gpu: PhysicalGpuId, worker_incarnation: u64, nvml_free_bytes: Option<u64>, #[serde(default)] clear_reclaimable: bool },
    WarmModelsUpdated { gpu: PhysicalGpuId, worker_incarnation: u64, warm_models: Vec<String> },
    SubmitJob(JobSpec),
    PlanFailed { job_id: JobId, reason: String },
    CancelJob { job_id: JobId, reason: String },
    JobProgress { job_id: JobId, gpu: PhysicalGpuId, phase: StagePhase, step_ms: Option<u64>, remaining_ms: Option<u64> },
    JobFinished { job_id: JobId, ok: bool, detail: String },
    NcclUniqueIdMinted { comm_id: u64, comm_generation: u64, gang_gpus: Vec<PhysicalGpuId>, unique_id_b64: String, worker_incarnation: u64 },
    NcclCommReady { comm_id: u64, comm_generation: u64, gang_gpus: Vec<PhysicalGpuId>, gpu: PhysicalGpuId, worker_incarnation: u64, comm_vram_bytes: u64 },
    NcclInitFailed { comm_id: u64, comm_generation: u64, gang_gpus: Vec<PhysicalGpuId>, gpu: PhysicalGpuId, worker_incarnation: u64, detail: String },
    NcclCommInvalidated { comm_id: u64, comm_generation: u64, gang_gpus: Vec<PhysicalGpuId>, reason: String },
    NcclCommAborted { comm_id: u64, comm_generation: u64, gang_gpus: Vec<PhysicalGpuId>, gpu: PhysicalGpuId, worker_incarnation: u64 },
    // D2.5 cross-process 8-step gang preemption extension points (`cl-1445`).
    GangStepStopped { stamp: GangControlStamp, gpu: PhysicalGpuId, step_idx: u64, #[serde(default = "default_true")] collectives_drained: bool },
    AckYielded { stamp: GangControlStamp, gpu: PhysicalGpuId, freed_vram_bytes: u64, post_reclaim_free_bytes: u64 },
    AckNotYieldable { stamp: GangControlStamp, gpu: PhysicalGpuId, eta_ms: Option<u64>, reason: String },
    LenderRestored { stamp: GangControlStamp, gpu: PhysicalGpuId, ok: bool, registration_valid: bool },
    GangResumed { stamp: GangControlStamp, gpu: PhysicalGpuId, step_idx: u64 },
    // Voluntary single-GPU parent suspension while awaiting child runs (`cr-434` Item 5).
    ParentGpuReleased { job_id: JobId, grant_token: String },
    ParentGpuReacquireRequested { job_id: JobId, grant_token: String },
    // Elastic mid-run gang scaling protocol events (`cr-468`).
    ExpandRankStaged { stamp: GangControlStamp, gpu: PhysicalGpuId, ready: bool, detail: Option<String> },
    GangReconfigStopped { stamp: GangControlStamp, gpu: PhysicalGpuId, step_idx: u64, #[serde(default = "default_true")] collectives_drained: bool },
    GangReconfigResumed { stamp: GangControlStamp, gpu: PhysicalGpuId, step_idx: u64, new_world_size: u32 },
    GangReconfigRejected { stamp: GangControlStamp, gpu: PhysicalGpuId, reason: String },
}

/// Pure side-effect commands emitted by [`super::Core::apply`] to the imperative shell.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Command {
    SpawnWorker { gpu: PhysicalGpuId, next_incarnation: u64 },
    MintNcclUniqueId { gpu: PhysicalGpuId, worker_incarnation: u64, comm_id: u64, comm_generation: u64, gang_gpus: Vec<PhysicalGpuId> },
    InitNcclComm { gpu: PhysicalGpuId, worker_incarnation: u64, comm_id: u64, comm_generation: u64, gang_gpus: Vec<PhysicalGpuId>, rank: u32, world_size: u32, ordered_physical_ranks: Vec<u32>, unique_id_b64: String },
    AbortNcclComm { gpu: PhysicalGpuId, worker_incarnation: u64, comm_id: u64, comm_generation: u64, gang_gpus: Vec<PhysicalGpuId>, reason: String },
    AttachSharedSlab { gpu: PhysicalGpuId, worker_incarnation: u64, slab_id: String, byte_len: u64 },
    DetachSharedSlab { gpu: PhysicalGpuId, worker_incarnation: u64, slab_id: String },
    DispatchGangRank { job_id: JobId, attempt_id: AttemptId, scope_id: ScopeId, gpu: PhysicalGpuId, worker_incarnation: u64, rank: u32, world_size: u32, gang_gpus: Vec<PhysicalGpuId>, comm_id: Option<u64>, comm_generation: Option<u64>, host_ram_credit_bytes: u64, vram_budget_bytes: u64 },
    CancelWorkerJob { job_id: JobId, gpu: PhysicalGpuId, worker_incarnation: u64, reason: String },
    SuspendGang { stamp: GangControlStamp, job_id: JobId, gpu: PhysicalGpuId, worker_incarnation: u64, lending_gpu: PhysicalGpuId, is_lender: bool, reason: String },
    YieldLenderVram { stamp: GangControlStamp, job_id: JobId, gpu: PhysicalGpuId, worker_incarnation: u64, lending_gpu: PhysicalGpuId, step_idx: u64 },
    RestoreLender { stamp: GangControlStamp, job_id: JobId, gpu: PhysicalGpuId, worker_incarnation: u64, lending_gpu: PhysicalGpuId, host_ram_credit_bytes: u64 },
    ResumeGang { stamp: GangControlStamp, job_id: JobId, gpu: PhysicalGpuId, worker_incarnation: u64, step_idx: u64 },
    StageExpandRank { stamp: GangControlStamp, job_id: JobId, attempt_id: AttemptId, scope_id: ScopeId, gpu: PhysicalGpuId, worker_incarnation: u64, target_gpus: Vec<PhysicalGpuId>, target_comm_id: Option<u64>, target_comm_gen: Option<u64>, vram_budget_bytes: u64, host_ram_credit_bytes: u64 },
    CancelExpandStage { stamp: GangControlStamp, job_id: JobId, gpu: PhysicalGpuId, worker_incarnation: u64, reason: String },
    ReconfigGang { stamp: GangControlStamp, job_id: JobId, gpu: PhysicalGpuId, worker_incarnation: u64, target_gpus: Vec<PhysicalGpuId>, new_rank: u32, new_world_size: u32, target_comm_id: Option<u64>, target_comm_gen: Option<u64>, detach: bool },
    ParentGpuReleaseAck { job_id: JobId, ok: bool, detail: String },
    ParentGpuReacquired { job_id: JobId, gpu: PhysicalGpuId, worker_incarnation: u64, grant_token: String },
    ParentGpuReacquireFailed { job_id: JobId, grant_token: String, reason: String },
    FailJob { job_id: JobId, reason: String },
    CompleteJob { job_id: JobId },
}
