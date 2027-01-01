//! Pure deterministic value types for `Engine::NodeScheduler` (`cl-1443`, `cl-1444`, `cr-497`).
//! ZERO I/O, ZERO `Instant`, ZERO `HashMap` (`BTreeMap`/`BTreeSet`/`VecDeque` only).

use std::collections::{BTreeMap, BTreeSet};

use api::machine::InterconnectClass;
pub use api::machine::Priority;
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
/// `DrainingForGang`, or `Out`. No job holds a GPU while paused (`Paused` holds `0` GPUs).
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
    /// The driver says what other programs hold.
    #[serde(default)]
    pub others_told: bool,
    /// A residency report from this worker, distinct from a driver-only refresh.
    #[serde(default)]
    pub worker_reported: bool,
    #[serde(default)]
    pub busy: bool,
    #[serde(default)]
    pub host_ram_used_bytes: u64,
}

/// One GPU's memory as the driver told it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FreeMemory {
    /// Just before the driver was asked.
    pub(crate) asked: std::time::Instant,
    pub(crate) free: u64,
    pub(crate) used: u64,
    /// What other programs than its worker hold; none: the driver doesn't list the worker.
    pub(crate) others: Option<u64>,
}

impl FreeMemory {
    /// `read` as a card of `limit` bytes would tell it, of which the worker holds `ours`. What the worker holds counts toward the
    /// limit, and what others hold beyond it brings nothing back.
    pub(crate) fn of(asked: std::time::Instant, read: &platform::gpu::Reading, ours: Option<u64>, limit: Option<u64>) -> Self {
        let left = limit.filter(|&limit| limit > 0).unwrap_or(read.total).min(read.total).saturating_sub(ours.unwrap_or(0));
        let free = read.free.min(left);
        Self { asked, free, used: read.used.min(left - free), others: ours.map(|ours| read.used.saturating_sub(ours).min(left - free)) }
    }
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

const fn default_true() -> bool {
    true
}

/// Complete deterministic scheduling specification for one submitted job (`cl-1443`, `cr-497`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct JobSpec {
    pub id: JobId,
    pub scope_id: ScopeId,
    pub caller_id: Option<JobId>,
    pub priority: Priority,
    pub enqueued_at: Tick,
    pub model_key: String,
    pub allowed_widths: Vec<u32>,
    pub estimated_one_gpu_ms: Option<u64>,
    pub workload_tokens: usize,
    pub cold_load_ms: u64,
    /// What each of its GPUs has for it, as long as one in service may.
    pub per_rank_vram_bytes: u64,
    /// What each of its GPUs must have for it: its worker said so, once one refused it for less. None: it starts with less than the
    /// above where waiting would bring no more.
    #[serde(default)]
    pub needs_vram_bytes: Option<u64>,
    /// Uncapped per-rank VRAM demand (weights + KV cache / activation & runtime overhead).
    #[serde(default)]
    pub concurrent_vram_bytes: u64,
    /// Total GPU-resident encoded + activation VRAM across all bound slots in the plan
    /// (including bound `on_demand` pipeline components such as text encoders or upsamplers).
    /// Used when sizing external GPU arbiter lease requests without altering non-arbiter
    /// local scheduling (`per_rank_vram_bytes` / `concurrent_vram_bytes`).
    #[serde(default)]
    pub bound_slots_vram_bytes: u64,
    pub per_rank_host_ram_bytes: u64,
    #[serde(default)]
    pub per_rank_host_ram_credit_bytes: u64,
    pub shared_slab_key: Option<String>,
    pub shared_slab_bytes: u64,
    /// What its run's files take of the computer's RAM, whatever its width, from its start until `Event::FilesGone`.
    #[serde(default)]
    pub files_bytes: u64,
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
    /// True when this job executes inside an independent standalone worker process outside the
    /// permanent worker pool, so permanent-worker crashes do not clear its GPU occupancy.
    #[serde(default)]
    pub uses_standalone_worker: bool,
}
impl Default for JobSpec {
    fn default() -> Self {
        Self {
            id: JobId::default(),
            scope_id: ScopeId::default(),
            caller_id: None,
            priority: Priority::default(),
            enqueued_at: Tick::default(),
            model_key: String::new(),
            allowed_widths: Vec::new(),
            estimated_one_gpu_ms: None,
            workload_tokens: 0,
            cold_load_ms: 0,
            per_rank_vram_bytes: 0,
            needs_vram_bytes: None,
            concurrent_vram_bytes: 0,
            bound_slots_vram_bytes: 0,
            per_rank_host_ram_bytes: 0,
            per_rank_host_ram_credit_bytes: 0,
            shared_slab_key: None,
            shared_slab_bytes: 0,
            files_bytes: 0,
            preferred_gpus: Vec::new(),
            is_gang_capable: false,
            explicit_width: false,
            concurrency: api::ConcurrencyMode::Exclusive,
            yieldable: true,
            total_steps: None,
            uses_standalone_worker: false,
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

/// Deterministically paused job holding `0` GPUs and a minimal step-boundary checkpoint, in memory (`cr-497`).
/// Hashed into [`super::Core::state_hash`] and persisted in WAL snapshots.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PausedJob {
    pub spec: JobSpec,
    /// Computer RAM its state takes until it goes on.
    #[serde(default)]
    pub state_bytes: u64,
    pub next_step: u32,
    pub total_steps: u32,
    pub paused_at: Tick,
    pub yield_count: u32,
    #[serde(default)]
    pub last_step_ms: Option<u64>,
    #[serde(default)]
    pub last_width: u32,
    /// Set when it paused to get more GPUs: when its last step ended, and the GPUs it had.
    #[serde(default)]
    pub grows_from: Option<(Tick, Vec<PhysicalGpuId>)>,
}

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

/// External GPU lease granted by an external coordinator (`--gpu-arbiter-socket`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExternalGpuLease {
    pub lease_id: String,
    pub gpu_indices: Vec<u32>,
    /// Minimum / default per-GPU VRAM cap across held GPUs.
    pub vram_cap_bytes: u64,
    /// Optional per-GPU VRAM cap overrides keyed by container-local GPU ordinal.
    /// When absent for a held GPU ordinal, `vram_cap_bytes` applies.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub gpu_vram_caps: BTreeMap<u32, u64>,
    pub time_slice_ms: u64,
    /// The `ideal_gpus` requested when acquiring this lease (`0` = unspecified/legacy, never
    /// triggers automatic narrow-lease upgrade; `> 0` enables one-shot upgrade when a waiting
    /// multi-GPU job desires more GPUs than previously requested while preventing thrash if
    /// the arbiter only granted a partial width on a busy host).
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub requested_ideal_gpus: u32,
}

impl ExternalGpuLease {
    /// Effective VRAM cap for container-local GPU `ordinal`.
    pub fn vram_cap_for_gpu(&self, ordinal: u32) -> u64 {
        self.gpu_vram_caps
            .get(&ordinal)
            .copied()
            .unwrap_or(self.vram_cap_bytes)
    }

    /// Update the per-GPU VRAM cap for `ordinal` and refresh the summary `vram_cap_bytes`.
    pub fn set_gpu_vram_cap(&mut self, ordinal: u32, cap_bytes: u64) {
        self.set_gpu_vram_caps(&[ordinal], cap_bytes);
    }

    /// Update the per-GPU VRAM cap for `ordinals`, preserving existing caps on untouched GPUs,
    /// and refresh the summary `vram_cap_bytes`.
    pub fn set_gpu_vram_caps(&mut self, ordinals: &[u32], cap_bytes: u64) {
        let fallback = self.vram_cap_bytes;
        for &ord in &self.gpu_indices {
            self.gpu_vram_caps.entry(ord).or_insert(fallback);
        }
        for &ord in ordinals {
            self.gpu_vram_caps.insert(ord, cap_bytes);
        }
        self.sync_summary_cap();
    }

    /// Recompute `vram_cap_bytes` as the minimum cap across all currently held `gpu_indices`.
    pub fn sync_summary_cap(&mut self) {
        if let Some(min_cap) = self
            .gpu_indices
            .iter()
            .map(|&ord| self.vram_cap_for_gpu(ord))
            .min()
        {
            self.vram_cap_bytes = min_cap;
        }
    }
}

/// Pure input events processed by [`super::Core::apply`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Event {
    BootTopology {
        gpus: Vec<GpuDeviceInfo>,
        topology: PairwiseTopology,
        host_budget_limit_bytes: u64,
        /// When true (`--gpu-arbiter-socket`), GPUs boot unleased with zero permanent workers
        /// spawned until an external lease is granted.
        #[serde(default)]
        external_lease_required: bool,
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
        /// What other programs hold; none: the driver doesn't say.
        #[serde(default)]
        others_bytes: Option<u64>,
        #[serde(default)]
        clear_reclaimable: bool,
    },
    WarmModelsUpdated {
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        warm_models: Vec<String>,
    },
    SubmitJob(JobSpec),
    /// More of `scope`'s interactive jobs come one after another: between two of them their GPU stays free of less urgent work, until
    /// `HoldClosed`.
    HoldOpened { hold: u64, scope: ScopeId },
    HoldClosed { hold: u64 },
    /// The folder in memory that runs' files are kept in has room for `bytes`.
    FilesRoom { bytes: u64 },
    /// A run without a GPU keeps files of `bytes` in memory from now on.
    FilesHeld { job_id: JobId, bytes: u64 },
    /// A run's folder in memory is gone.
    FilesGone { job_id: JobId },
    /// Other programs have the last of the computer's RAM: what runs pauses at its next step, and nothing starts until there is some.
    HostRam { gone: bool },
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
        #[serde(default)]
        state_bytes: u64,
        next_step: u32,
        total_steps: u32,
    },
    JobFinished {
        job_id: JobId,
        ok: bool,
        detail: String,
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
    // External GPU lease arbiter lifecycle (`--gpu-arbiter-socket`, `cr-721`).
    ExternalArbiterConfigured {
        required: bool,
    },
    ExternalLeaseGranted(ExternalGpuLease),
    ExternalLeaseYieldRequested {
        lease_id: String,
        reason: String,
    },
    /// Partial-GPU yield: marks `gpu_indices` draining and triggers step-boundary
    /// `Resize(W -> K')` off them while keeping remaining GPUs active.
    ExternalLeasePartialYieldRequested {
        lease_id: String,
        gpu_indices: Vec<u32>,
        reason: String,
    },
    /// Commits a partial-GPU release, removing `released_gpu_indices` from the active lease and
    /// aborting any idle NCCL communicators spanning them.
    ExternalLeasePartialReleased {
        lease_id: String,
        released_gpu_indices: Vec<u32>,
    },
    /// Opportunistic multi-GPU lease expansion (`ServerMsg::ExpandAvailable`).
    ExternalLeaseExpanded {
        lease_id: String,
        gpu_indices: Vec<u32>,
        vram_cap_bytes: u64,
    },
    /// Live per-GPU VRAM cap update (`ServerMsg::ShrinkVram` / `ExpandVram`).
    ExternalLeaseVramCapUpdated {
        lease_id: String,
        gpu_indices: Vec<u32>,
        vram_cap_bytes: u64,
    },
    ExternalLeaseReleased {
        lease_id: String,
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
        /// Rank 0 gets a paused job's state to go on from (`cr-497`).
        #[serde(default)]
        resume_checkpoint: bool,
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
