//! Pure deterministic value types for `Engine::NodeScheduler` (`cl-1443`, `cl-1444`, `cr-497`).
//! ZERO I/O, ZERO `Instant`, ZERO `HashMap` (`BTreeMap`/`BTreeSet`/`VecDeque` only).

use std::collections::BTreeSet;
use std::path::PathBuf;

use api::machine::{InterconnectClass, RequestPriority};
use executor_api::{AttemptId, GpuResidency, JobId, PhysicalGpuId, ScopeId, StagePhase};
use serde::{Deserialize, Serialize};

/// Monotonic millisecond tick supplied by the shell or WAL replay harness.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Tick(pub u64);
impl Tick {
    pub fn elapsed_since(self, earlier: Tick) -> u64 {
        self.0.saturating_sub(earlier.0)
    }
}

/// Static hardware identity of one physical GPU discovered at boot.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GpuDeviceInfo {
    pub gpu: PhysicalGpuId,
    pub ordinal: u32,
    pub total_vram_bytes: u64,
}

/// Exact pairwise GPU interconnect topology (NOT a flat whole-node class).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PairwiseTopology {
    #[default]
    SingleGpu,
    PcieOnly,
    NvSwitchFull,
    NvLinkIslands {
        islands: Vec<Vec<PhysicalGpuId>>,
    },
}
impl PairwiseTopology {
    pub fn to_interconnect_class(&self) -> InterconnectClass {
        match self {
            Self::SingleGpu | Self::PcieOnly => InterconnectClass::PcieFast,
            Self::NvSwitchFull => InterconnectClass::NvSwitchFull,
            Self::NvLinkIslands { islands } => InterconnectClass::NvLinkIslands {
                island_size: islands.iter().map(|i| i.len() as u32).max().unwrap_or(1),
            },
        }
    }
}

/// Authoritative per-GPU lifecycle state (`cr-497`).
/// Every GPU is strictly `Healthy`, `Busy { yielding: false }`, `Busy { yielding: true }`,
/// `DrainingForGang`, `PrewarmingFor`, or `Out`. No job holds a GPU while paused (`Paused` holds `0` GPUs).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GpuState {
    Healthy {
        idle_since: Tick,
    },
    Busy {
        job_id: JobId,
        gang_gpus: Vec<PhysicalGpuId>,
        phase: StagePhase,
        #[serde(default)]
        yielding: bool,
    },
    DrainingForGang {
        target_job: JobId,
    },
    /// Soft reservation while pre-warming `model_key` onto this idle joining GPU ahead of
    /// expanding running job `job_id` (`cr-497`). Immediately preemptible by higher-priority work.
    PrewarmingFor {
        job_id: JobId,
        model_key: String,
        #[serde(default)]
        prewarm_id: u64,
        #[serde(default)]
        started_at: Tick,
    },
    Out {
        reason: String,
    },
}
impl Default for GpuState {
    fn default() -> Self {
        Self::Out {
            reason: "spawning".into(),
        }
    }
}

/// Per-GPU live residency & yield-ETA overlay exported for Calcifer quoting and status frames.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GpuStatusOverlay {
    pub gpu: PhysicalGpuId,
    pub tier1_capable: bool,
    pub tier2_yield_eta_ms: Option<u64>,
    pub nvml_free_bytes: u64,
    pub varena_reclaimable_bytes: u64,
    pub varena_pinned_bytes: u64,
    pub nccl_comm_bytes: u64,
    pub warm_models: Vec<String>,
    #[serde(default)]
    pub telemetry_reported: bool,
    /// A residency report from this worker, distinct from a driver-only refresh.
    #[serde(default)]
    pub worker_reported: bool,
    #[serde(default)]
    pub busy: bool,
    #[serde(default)]
    pub host_ram_used_bytes: u64,
}

/// Canonical sorted GPU UUID tuple identifying a lazy per-gang NCCL communicator (`cl-1444`).
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct CommKey(pub Vec<PhysicalGpuId>);
impl CommKey {
    pub fn new(mut gpus: Vec<PhysicalGpuId>) -> Self {
        gpus.sort();
        gpus.dedup();
        Self(gpus)
    }
    pub fn contains(&self, gpu: &PhysicalGpuId) -> bool {
        self.0.binary_search(gpu).is_ok()
    }
    pub fn rank0(&self) -> Option<&PhysicalGpuId> {
        self.0.first()
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// Lifecycle state of one cached per-gang NCCL communicator (`cl-1444`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CommState {
    Minting {
        comm_id: u64,
        comm_generation: u64,
        waiting_jobs: Vec<JobId>,
    },
    Initializing {
        comm_id: u64,
        comm_generation: u64,
        ready_ranks: BTreeSet<PhysicalGpuId>,
        waiting_jobs: Vec<JobId>,
    },
    Ready {
        comm_id: u64,
        comm_generation: u64,
        comm_vram_bytes: u64,
    },
    Aborting {
        comm_id: u64,
        comm_generation: u64,
    },
}
impl CommState {
    pub fn ids(&self) -> (u64, u64) {
        match *self {
            Self::Minting { comm_id, comm_generation, .. }
            | Self::Initializing { comm_id, comm_generation, .. }
            | Self::Ready { comm_id, comm_generation, .. }
            | Self::Aborting { comm_id, comm_generation } => (comm_id, comm_generation),
        }
    }
}

/// Unified 3-tier scheduler priority ordered highest -> lowest (`High < Regular < Flex`, `cr-497`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Priority {
    /// Interactive latency-sensitive work (chat, PE, fast edits). Can shrink or pause `Regular` and `Flex`.
    High = 0,
    /// Standard user renders. Can shrink or pause `Flex`; FIFO finish-first within `Regular`.
    #[default]
    Regular = 1,
    /// Low-priority batch/speculative fill. Always yields first to `High` and `Regular`.
    Flex = 2,
}

/// Priority class ordered lowest -> highest (`Background < Normal < Interactive < Child`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobPriority {
    Background,
    #[default]
    Normal,
    Interactive,
    Child,
}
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

    /// Map onto the unified 3-tier scheduler priority (`High` / `Regular` / `Flex`).
    pub const fn to_tier(self) -> Priority {
        match self {
            Self::Interactive => Priority::High,
            Self::Normal | Self::Child => Priority::Regular,
            Self::Background => Priority::Flex,
        }
    }

    pub fn to_request_priority(self) -> RequestPriority {
        match self {
            Self::Child | Self::Interactive => RequestPriority::Interactive,
            Self::Normal => RequestPriority::Background,
            Self::Background => RequestPriority::Speculative,
        }
    }

    pub fn is_non_interactive(self) -> bool {
        matches!(self, Self::Normal | Self::Background)
    }
}

const fn default_true() -> bool {
    true
}

/// Complete deterministic scheduling specification for one submitted job (`cl-1443`, `cr-497`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct JobSpec {
    pub id: JobId,
    pub scope_id: ScopeId,
    pub caller_id: Option<JobId>,
    pub priority: JobPriority,
    pub enqueued_at: Tick,
    pub model_key: String,
    pub allowed_widths: Vec<u32>,
    pub estimated_one_gpu_ms: Option<u64>,
    pub workload_tokens: usize,
    pub cold_load_ms: u64,
    pub per_rank_vram_bytes: u64,
    /// Uncapped per-rank VRAM demand (weights + KV cache / activation & runtime overhead).
    #[serde(default)]
    pub concurrent_vram_bytes: u64,
    pub per_rank_host_ram_bytes: u64,
    #[serde(default)]
    pub per_rank_host_ram_credit_bytes: u64,
    pub shared_slab_key: Option<String>,
    pub shared_slab_bytes: u64,
    pub preferred_gpus: Vec<PhysicalGpuId>,
    pub is_gang_capable: bool,
    #[serde(default)]
    pub explicit_width: bool,
    /// Execution concurrency mode declared by the target entrypoint (`Exclusive` vs
    /// `Multiplexed`, replacing the legacy `shared_llm_model` boolean, `cl-1499`).
    #[serde(default)]
    pub concurrency: api::ConcurrencyMode,
    /// True ONLY when this job's entrypoint supports cooperative between-step checkpoint yield
    /// (`Command::Yield` -> `terminal == "paused"` -> `Invoke.resume_checkpoint`, `cr-497`).
    /// Unmigrated models set `false` so `NodeScheduler` never sends `Command::Yield` or latches
    /// `Busy { yielding: true }` on them.
    #[serde(default = "default_true")]
    pub yieldable: bool,
    /// Optional total denoising step count for yield/expansion gating (`cr-497`).
    #[serde(default)]
    pub total_steps: Option<u64>,
    /// Optional override for warm (VRAM/shared-host) expand attach latency in ms.
    #[serde(default)]
    pub est_attach_warm_ms: Option<u64>,
    /// Optional override for cold expand attach latency in ms.
    #[serde(default)]
    pub est_attach_cold_ms: Option<u64>,
}
impl Default for JobSpec {
    fn default() -> Self {
        Self {
            id: JobId::default(),
            scope_id: ScopeId::default(),
            caller_id: None,
            priority: JobPriority::default(),
            enqueued_at: Tick::default(),
            model_key: String::new(),
            allowed_widths: Vec::new(),
            estimated_one_gpu_ms: None,
            workload_tokens: 0,
            cold_load_ms: 0,
            per_rank_vram_bytes: 0,
            concurrent_vram_bytes: 0,
            per_rank_host_ram_bytes: 0,
            per_rank_host_ram_credit_bytes: 0,
            shared_slab_key: None,
            shared_slab_bytes: 0,
            preferred_gpus: Vec::new(),
            is_gang_capable: false,
            explicit_width: false,
            concurrency: api::ConcurrencyMode::Exclusive,
            yieldable: true,
            total_steps: None,
            est_attach_warm_ms: None,
            est_attach_cold_ms: None,
        }
    }
}
impl JobSpec {
    /// Whether this job's entrypoint supports cooperative multiplexed co-residency atop one
    /// shared worker instance (`ConcurrencyMode::Multiplexed`, `cl-1499`).
    #[inline]
    pub fn is_multiplexed(&self) -> bool {
        self.concurrency == api::ConcurrencyMode::Multiplexed
    }

    /// Maximum optional per-rank host-RAM credit ceiling (`>= per_rank_host_ram_bytes`).
    pub fn effective_host_ram_credit_bytes(&self) -> u64 {
        self.per_rank_host_ram_credit_bytes
            .max(self.per_rank_host_ram_bytes)
    }

    /// Effective uncapped per-rank VRAM demand (never lower than `per_rank_vram_bytes`).
    pub fn effective_concurrent_vram_bytes(&self) -> u64 {
        self.concurrent_vram_bytes.max(self.per_rank_vram_bytes)
    }
}

/// Deterministically paused job holding `0` GPUs and a minimal step-boundary checkpoint (`cr-497`).
/// Hashed into [`super::Core::state_hash`] and persisted in WAL snapshots.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PausedJob {
    pub spec: JobSpec,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_path: Option<PathBuf>,
    pub next_step: u32,
    pub total_steps: u32,
    pub paused_at: Tick,
    pub yield_count: u32,
    #[serde(default)]
    pub last_step_ms: Option<u64>,
    #[serde(default)]
    pub last_width: u32,
}

/// Pure input events processed by [`super::Core::apply`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Event {
    BootTopology {
        gpus: Vec<GpuDeviceInfo>,
        topology: PairwiseTopology,
        host_budget_limit_bytes: u64,
    },
    WorkerRegistered {
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        step_yield: bool,
        nccl_version: i32,
    },
    /// Advertises whether a registered permanent worker supports concurrent same-model shared-LLM
    /// multiplexing (`Hello.concurrent_llm > 0`, `cr-445`).
    WorkerLlmConcurrency {
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        enabled: bool,
    },
    WorkerExited {
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        reason: String,
    },
    GpuFault {
        gpu: PhysicalGpuId,
        reason: String,
    },
    GpuRecovered {
        gpu: PhysicalGpuId,
    },
    ResidencyReport {
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        residency: GpuResidency,
    },
    /// Update live driver free VRAM (without overwriting newer worker residency report fields)
    /// and/or clear stale reclaimable/warm residency after a confirmed idle eviction.
    NvmlFreeUpdated {
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        nvml_free_bytes: Option<u64>,
        #[serde(default)]
        clear_reclaimable: bool,
    },
    WarmModelsUpdated {
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        warm_models: Vec<String>,
    },
    SubmitJob(JobSpec),
    PlanFailed {
        job_id: JobId,
        reason: String,
    },
    CancelJob {
        job_id: JobId,
        reason: String,
    },
    JobProgress {
        job_id: JobId,
        gpu: PhysicalGpuId,
        phase: StagePhase,
        step_ms: Option<u64>,
        remaining_ms: Option<u64>,
    },
    /// Emitted by the shell when all ranks of a yielding job exit cleanly with `terminal == "paused"` (`cr-497`).
    JobPaused {
        job_id: JobId,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        checkpoint_path: Option<PathBuf>,
        next_step: u32,
        total_steps: u32,
    },
    JobFinished {
        job_id: JobId,
        ok: bool,
        detail: String,
    },
    /// Emitted when an overlapped joining-GPU `Command::Prewarm` completes (`cr-497`).
    PrewarmCompleted {
        job_id: JobId,
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        model_key: String,
        #[serde(default)]
        prewarm_id: u64,
    },
    /// Emitted when an overlapped joining-GPU `Command::Prewarm` fails (OOM or transient error);
    /// clears the pending prewarm while keeping `job_id` running uninterrupted (`cr-497`).
    PrewarmFailed {
        job_id: JobId,
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        model_key: String,
        #[serde(default)]
        prewarm_id: u64,
        reason: String,
    },
    NcclUniqueIdMinted {
        comm_id: u64,
        comm_generation: u64,
        gang_gpus: Vec<PhysicalGpuId>,
        unique_id_b64: String,
        worker_incarnation: u64,
    },
    NcclCommReady {
        comm_id: u64,
        comm_generation: u64,
        gang_gpus: Vec<PhysicalGpuId>,
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        comm_vram_bytes: u64,
    },
    NcclInitFailed {
        comm_id: u64,
        comm_generation: u64,
        gang_gpus: Vec<PhysicalGpuId>,
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        detail: String,
    },
    NcclCommInvalidated {
        comm_id: u64,
        comm_generation: u64,
        gang_gpus: Vec<PhysicalGpuId>,
        reason: String,
    },
    NcclCommAborted {
        comm_id: u64,
        comm_generation: u64,
        gang_gpus: Vec<PhysicalGpuId>,
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
    },
    // Voluntary single-GPU parent suspension while awaiting child runs (`cr-434` Item 5).
    ParentGpuReleased {
        job_id: JobId,
        grant_token: String,
    },
    ParentGpuReacquireRequested {
        job_id: JobId,
        grant_token: String,
    },
}

/// Pure side-effect commands emitted by [`super::Core::apply`] to the imperative shell.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Command {
    SpawnWorker {
        gpu: PhysicalGpuId,
        next_incarnation: u64,
    },
    MintNcclUniqueId {
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        comm_id: u64,
        comm_generation: u64,
        gang_gpus: Vec<PhysicalGpuId>,
    },
    InitNcclComm {
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        comm_id: u64,
        comm_generation: u64,
        gang_gpus: Vec<PhysicalGpuId>,
        rank: u32,
        world_size: u32,
        ordered_physical_ranks: Vec<u32>,
        unique_id_b64: String,
    },
    AbortNcclComm {
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        comm_id: u64,
        comm_generation: u64,
        gang_gpus: Vec<PhysicalGpuId>,
        reason: String,
    },
    AttachSharedSlab {
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        slab_id: String,
        byte_len: u64,
    },
    DetachSharedSlab {
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        slab_id: String,
    },
    DispatchGangRank {
        job_id: JobId,
        attempt_id: AttemptId,
        scope_id: ScopeId,
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        rank: u32,
        world_size: u32,
        gang_gpus: Vec<PhysicalGpuId>,
        comm_id: Option<u64>,
        comm_generation: Option<u64>,
        host_ram_credit_bytes: u64,
        vram_budget_bytes: u64,
        /// Step-boundary checkpoint path passed on rank 0 when resuming a paused job (`cr-497`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        resume_checkpoint: Option<PathBuf>,
    },
    /// Send `Command::Yield` to rank 0 so the gang pauses cleanly at the next step boundary (`cr-497`).
    YieldWorkerJob {
        job_id: JobId,
        /// Monotonic attempt fencing ID matching `DispatchGangRank.attempt_id` (`cr-497`).
        #[serde(default)]
        attempt_id: AttemptId,
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        reason: String,
    },
    CancelWorkerJob {
        job_id: JobId,
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        reason: String,
    },
    /// Dispatch out-of-band `Command::Prewarm` onto an idle joining GPU while `job_id` continues
    /// stepping uninterrupted on its current gang (`cr-497`).
    PrewarmWorker {
        job_id: JobId,
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        model_key: String,
        #[serde(default)]
        prewarm_id: u64,
    },
    /// Cancel an in-flight joining-GPU `Command::Prewarm` and drop retained prewarm slabs (`cr-497`).
    CancelPrewarmWorker {
        job_id: JobId,
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        model_key: String,
        #[serde(default)]
        prewarm_id: u64,
        reason: String,
    },
    ParentGpuReleaseAck {
        job_id: JobId,
        ok: bool,
        detail: String,
    },
    ParentGpuReacquired {
        job_id: JobId,
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        grant_token: String,
    },
    ParentGpuReacquireFailed {
        job_id: JobId,
        grant_token: String,
        reason: String,
    },
    FailJob {
        job_id: JobId,
        reason: String,
    },
    CompleteJob {
        job_id: JobId,
    },
}
