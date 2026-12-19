//! Pure deterministic types for `Engine::NodeScheduler` (`cl-1443`, `cl-1444`, `cl-1445`).
//!
//! Invariants:
//! - `BTreeMap` / `BTreeSet` ONLY (zero `HashMap`/`HashSet` iteration nondeterminism).
//! - Explicit monotonic [`Tick`] timestamps (zero `Instant::now()`).
//! - Zero CUDA / zero `libnccl` / zero I/O.

use std::collections::{BTreeMap, BTreeSet};

pub use executor_api::{AttemptId, GangControlStamp, JobId, PhysicalGpuId, ScopeId, StagePhase};
use serde::{Deserialize, Serialize};

/// Deterministic JSON serde adapter for `BTreeMap<K, V>` whose keys are composite structs/tuples
/// (which `serde_json` forbids as JSON object keys). Serializes in canonical sorted order.
pub(crate) mod btreemap_vec {
    use std::collections::BTreeMap;

    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub(crate) fn serialize<K, V, S>(map: &BTreeMap<K, V>, serializer: S) -> Result<S::Ok, S::Error>
    where
        K: Serialize,
        V: Serialize,
        S: Serializer,
    {
        let entries: Vec<(&K, &V)> = map.iter().collect();
        entries.serialize(serializer)
    }

    pub(crate) fn deserialize<'de, K, V, D>(deserializer: D) -> Result<BTreeMap<K, V>, D::Error>
    where
        K: Deserialize<'de> + Ord,
        V: Deserialize<'de>,
        D: Deserializer<'de>,
    {
        let entries = Vec::<(K, V)>::deserialize(deserializer)?;
        Ok(entries.into_iter().collect())
    }
}

/// Monotonic scheduler clock in milliseconds (deterministic replay input; never `Instant::now()`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Tick(pub u64);

impl Tick {
    pub fn saturating_add_ms(self, ms: u64) -> Self {
        Self(self.0.saturating_add(ms))
    }

    pub fn saturating_sub_ms(self, earlier: Tick) -> u64 {
        self.0.saturating_sub(earlier.0)
    }
}

/// Scheduler priority tier (`cl-1443`): `Interactive > Normal > Background`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Priority {
    /// Speculative/low-priority background preparation.
    Background = 0,
    /// Standard generation/render job.
    #[default]
    Normal = 1,
    /// Live user-blocked interactive request (`qwen4/ask`, prompt enhancer, caption).
    Interactive = 2,
}

impl Priority {
    pub fn is_interactive(self) -> bool {
        matches!(self, Self::Interactive)
    }
}

impl From<api::machine::RequestPriority> for Priority {
    fn from(value: api::machine::RequestPriority) -> Self {
        match value {
            api::machine::RequestPriority::Speculative => Self::Background,
            api::machine::RequestPriority::Background => Self::Normal,
            api::machine::RequestPriority::Interactive => Self::Interactive,
        }
    }
}

/// Unified fault evidence replacing the 5 legacy fault maps (`cl-1443`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FaultEvidence {
    WorkerEof {
        pid: Option<u32>,
        detail: String,
    },
    DeviceFault {
        code: String,
        detail: String,
    },
    RestoreFailed {
        job_id: JobId,
        detail: String,
    },
    CollectiveSkew {
        step_idx: u64,
        detail: String,
    },
    ExternalOccupancy {
        detail: String,
    },
}

/// Single authoritative health state per physical GPU (`cl-1443`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum GpuState {
    Healthy,
    Out(FaultEvidence),
}

impl GpuState {
    pub fn is_healthy(&self) -> bool {
        matches!(self, Self::Healthy)
    }
}

/// Pairwise GPU-to-GPU interconnect link class measured at boot (`cl-1444`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinkClass {
    Shm = 0,
    PcieCrossRoot = 1,
    PcieSameSwitch = 2,
    NvLink = 3,
    NvSwitch = 4,
}

impl LinkClass {
    pub fn score(self) -> u64 {
        match self {
            Self::Shm => 1,
            Self::PcieCrossRoot => 10,
            Self::PcieSameSwitch => 50,
            Self::NvLink => 200,
            Self::NvSwitch => 500,
        }
    }
}

/// Symmetric pairwise physical GPU topology matrix keyed by canonical `PhysicalGpuId` pairs.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TopologyMatrix {
    #[serde(with = "btreemap_vec")]
    pub links: BTreeMap<(PhysicalGpuId, PhysicalGpuId), LinkClass>,
}

impl TopologyMatrix {
    pub fn set_link(&mut self, a: PhysicalGpuId, b: PhysicalGpuId, class: LinkClass) {
        if a == b {
            return;
        }
        let pair = if a < b { (a, b) } else { (b, a) };
        self.links.insert(pair, class);
    }

    pub fn link_between(&self, a: &PhysicalGpuId, b: &PhysicalGpuId) -> LinkClass {
        if a == b {
            return LinkClass::NvSwitch;
        }
        let pair = if a < b {
            (a.clone(), b.clone())
        } else {
            (b.clone(), a.clone())
        };
        self.links
            .get(&pair)
            .copied()
            .unwrap_or(LinkClass::PcieSameSwitch)
    }

    /// Aggregate link quality score for a candidate physical GPU set (higher is better).
    /// Scores bottleneck link first so NVLink/NVSwitch islands strictly beat PCIe/SHM crossings.
    pub fn group_score(&self, gpus: &[PhysicalGpuId]) -> (u64, u64) {
        if gpus.len() <= 1 {
            return (LinkClass::NvSwitch.score(), LinkClass::NvSwitch.score());
        }
        let mut min_score = u64::MAX;
        let mut sum_score = 0u64;
        for i in 0..gpus.len() {
            for j in (i + 1)..gpus.len() {
                let s = self.link_between(&gpus[i], &gpus[j]).score();
                min_score = min_score.min(s);
                sum_score = sum_score.saturating_add(s);
            }
        }
        (if min_score == u64::MAX { 0 } else { min_score }, sum_score)
    }
}

/// Canonical communicator cache key: exact sorted, deduplicated physical GPU UUID set
/// (`cl-1444`, Owner decision D2 2026-12-18).
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CommKey(pub Vec<PhysicalGpuId>);

impl CommKey {
    pub fn new(mut gpus: Vec<PhysicalGpuId>) -> Self {
        gpus.sort();
        gpus.dedup();
        Self(gpus)
    }

    pub fn rank0(&self) -> Option<&PhysicalGpuId> {
        self.0.first()
    }

    pub fn contains(&self, gpu: &PhysicalGpuId) -> bool {
        self.0.iter().any(|g| g == gpu)
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn as_slice(&self) -> &[PhysicalGpuId] {
        &self.0
    }
}

/// Lifecycle state of one cached per-gang NCCL communicator (`cl-1444`, Owner decision D2).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum CommState {
    Initializing {
        awaiting_unique_id: bool,
        unique_id_b64: Option<String>,
        ready_ranks: BTreeSet<PhysicalGpuId>,
        pending_job: Option<JobId>,
    },
    Ready {
        captured_collectives_valid: bool,
    },
    Aborting {
        surviving_targets: BTreeSet<PhysicalGpuId>,
        aborted_ranks: BTreeSet<PhysicalGpuId>,
    },
}

/// One entry in the on-first-use per-gang NCCL communicator registry (`cl-1444`, D2).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommEntry {
    pub key: CommKey,
    pub comm_generation: u64,
    pub member_incarnations: BTreeMap<PhysicalGpuId, u64>,
    pub state: CommState,
    /// Per-GPU VRAM debited by this communicator (`ncclCommMemStats`, `var-047`).
    pub comm_vram_bytes: u64,
    pub last_used_tick: Tick,
}

impl CommEntry {
    pub fn is_ready(&self) -> bool {
        matches!(self.state, CommState::Ready { .. })
    }
}

/// Single node-wide host-RAM credit ledger derived from node + cgroup limits
/// (`cl-1443`, Owner decision D2 2026-12-18 — replaces per-worker `(50% RAM)/N` static splits).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostRamBudget {
    pub total_budget_bytes: u64,
    pub reserved_by_job: BTreeMap<JobId, u64>,
}

impl HostRamBudget {
    pub fn new(total_budget_bytes: u64) -> Self {
        Self {
            total_budget_bytes,
            reserved_by_job: BTreeMap::new(),
        }
    }

    pub fn reserved_bytes(&self) -> u64 {
        self.reserved_by_job.values().copied().fold(0u64, u64::saturating_add)
    }

    pub fn available_bytes(&self) -> u64 {
        self.total_budget_bytes.saturating_sub(self.reserved_bytes())
    }

    pub fn can_reserve(&self, bytes: u64) -> bool {
        self.available_bytes() >= bytes
    }

    pub fn reserve(&mut self, job_id: JobId, bytes: u64) -> bool {
        if bytes == 0 {
            self.reserved_by_job.insert(job_id, 0);
            return true;
        }
        if !self.can_reserve(bytes) {
            return false;
        }
        self.reserved_by_job.insert(job_id, bytes);
        true
    }

    pub fn release(&mut self, job_id: JobId) -> u64 {
        self.reserved_by_job.remove(&job_id).unwrap_or(0)
    }
}

/// Authoritative per-physical-GPU state tracked inside `Core` (`cl-1443`, `cl-1444`, `var-047`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuRecord {
    pub gpu: PhysicalGpuId,
    pub local_ordinal: u32,
    pub worker_incarnation: u64,
    pub state: GpuState,
    pub vram_capacity_bytes: u64,
    pub nvml_free_bytes: u64,
    pub varena_reclaimable_bytes: u64,
    pub varena_pinned_bytes: u64,
    /// Total VRAM debited by live NCCL communicators touching this GPU (`var-047`).
    pub nccl_comm_bytes: u64,
    pub host_ram_credit_bytes: u64,
    pub host_ram_used_bytes: u64,
    pub resident_vram_models: BTreeSet<String>,
    pub resident_ram_models: BTreeSet<String>,
    /// Primary single-GPU or gang job occupying this GPU.
    pub active_job: Option<JobId>,
    /// Tier 1 in-process co-resident interactive job (strictly 1-GPU non-peak renders only).
    pub tier1_cotenant: Option<JobId>,
    /// Tier 2 suspended-lender borrower job holding an RAII `SuspendLease`.
    pub tier2_borrower: Option<JobId>,
    /// Earliest tick when Tier 2 preemption may retry this GPU after `AckNotYieldable { eta_ms }`.
    pub not_yieldable_until: Tick,
}

impl GpuRecord {
    pub fn new(
        gpu: PhysicalGpuId,
        local_ordinal: u32,
        worker_incarnation: u64,
        vram_capacity_bytes: u64,
    ) -> Self {
        Self {
            gpu,
            local_ordinal,
            worker_incarnation,
            state: GpuState::Healthy,
            vram_capacity_bytes,
            nvml_free_bytes: vram_capacity_bytes,
            varena_reclaimable_bytes: 0,
            varena_pinned_bytes: 0,
            nccl_comm_bytes: 0,
            host_ram_credit_bytes: 0,
            host_ram_used_bytes: 0,
            resident_vram_models: BTreeSet::new(),
            resident_ram_models: BTreeSet::new(),
            active_job: None,
            tier1_cotenant: None,
            tier2_borrower: None,
            not_yieldable_until: Tick(0),
        }
    }

    pub fn is_idle(&self) -> bool {
        self.state.is_healthy()
            && self.active_job.is_none()
            && self.tier1_cotenant.is_none()
            && self.tier2_borrower.is_none()
    }

    /// Effective usable VRAM capacity after debiting live NCCL communicator allocations (`var-047`).
    pub fn effective_capacity_bytes(&self) -> u64 {
        self.vram_capacity_bytes.saturating_sub(self.nccl_comm_bytes)
    }

    /// Effective free + reclaimable VRAM for Tier 1 co-residency checks (never exceeds capacity).
    pub fn tier1_available_bytes(&self) -> u64 {
        self.nvml_free_bytes
            .saturating_add(self.varena_reclaimable_bytes)
            .min(self.effective_capacity_bytes())
    }
}

/// Which preemption tier granted a job its GPU lease (`cl-1443`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DispatchTier {
    /// Tier 0: idle GPU(s).
    Tier0Free,
    /// Tier 1: in-process co-residency alongside a 1-GPU non-peak render (0 ms pause).
    Tier1CoResident,
    /// Tier 2: RAII `SuspendLease` on a suspended gang/render's `lending_gpu`.
    Tier2SuspendLease,
}

/// Submitted job descriptor owned by `Core` (`cl-1443`, `cl-1445`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobSpec {
    pub job_id: JobId,
    pub scope_id: ScopeId,
    /// Active parent job ID for child calls (children always dispatch first to prevent deadlock).
    pub parent_job_id: Option<JobId>,
    pub priority: Priority,
    pub model_key: String,
    /// Required GPU width (`1..=N`; arbitrary free sets supported under Option B, `cl-1444`).
    pub width: usize,
    /// Working VRAM footprint required per GPU.
    pub vram_need_bytes: u64,
    /// Additional KV cache growth reserve for interactive LLM/VLM admission (`cl-1445`).
    pub kv_growth_bytes: u64,
    /// Reserve for upcoming peak decode phase (`cl-1445`).
    pub upcoming_decode_reserve_bytes: u64,
    /// Reserve that must remain available for victim restoration (`cl-1445`).
    pub restoration_reserve_bytes: u64,
    /// Host RAM credit requested from the single node-wide host budget (`cl-1443`, D2).
    pub host_ram_need_bytes: u64,
    /// True for interactive LLM/VLM calls eligible for Tier 1 co-residency / Tier 2 preemption.
    pub tier1_eligible: bool,
    /// Optional explicit preferred lending GPU (used to target non-final ranks deterministically).
    pub preferred_lending_gpu: Option<PhysicalGpuId>,
    pub enqueued_at: Tick,
}

impl JobSpec {
    pub fn new(job_id: JobId, scope_id: ScopeId, priority: Priority, model_key: impl Into<String>, width: usize) -> Self {
        Self {
            job_id,
            scope_id,
            parent_job_id: None,
            priority,
            model_key: model_key.into(),
            width: width.max(1),
            vram_need_bytes: 0,
            kv_growth_bytes: 0,
            upcoming_decode_reserve_bytes: 0,
            restoration_reserve_bytes: 0,
            host_ram_need_bytes: 0,
            tier1_eligible: priority.is_interactive() && width <= 1,
            preferred_lending_gpu: None,
            enqueued_at: Tick(0),
        }
    }
}

/// Active running job record inside `Core`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveJob {
    pub spec: JobSpec,
    pub attempt_id: AttemptId,
    pub gpus: Vec<PhysicalGpuId>,
    pub worker_incarnations: BTreeMap<PhysicalGpuId, u64>,
    pub comm_generation: u64,
    pub phase: StagePhase,
    pub last_step_idx: u64,
    pub substep_counter: u64,
    pub started_at: Tick,
    pub tier: DispatchTier,
    /// For Tier 2 borrowers: the victim job whose `lending_gpu` is being borrowed.
    pub borrowed_from_victim: Option<JobId>,
}

/// Committed durable outcome of a cross-process gang preemption round (`cl-1445`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommittedRoundOutcome {
    Resumed,
    Cancelled,
}

/// Explicit 8-step cross-process gang preemption state machine (`cl-1445`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "phase", rename_all = "snake_case")]
pub enum PreemptPhase {
    /// Steps 1-2: `SuspendGang` sent to EVERY rank; collecting `GangStepStopped` with matching `step_idx`.
    SuspendingRanks {
        stopped_ranks: BTreeMap<PhysicalGpuId, u64>,
        agreed_step_idx: Option<u64>,
    },
    /// Step 3: All ranks stopped at `step_idx`; `YieldLenderVram` sent ONLY to `lending_gpu`.
    AwaitingLenderYield { step_idx: u64 },
    /// Steps 4-5: Fresh grant verified on `lending_gpu`; interactive borrower active under `SuspendLease`.
    BorrowerActive {
        step_idx: u64,
        borrower_job: JobId,
        freed_vram_bytes: u64,
        post_reclaim_free_bytes: u64,
    },
    /// Step 6: Borrower drained; `RestoreLender` sent ONLY to `lending_gpu`.
    RestoringLender { step_idx: u64 },
    /// Step 7: `LenderRestored { ok: true }` committed; `ResumeGang` sent to EVERY rank.
    ResumingRanks {
        step_idx: u64,
        resumed_ranks: BTreeSet<PhysicalGpuId>,
    },
}

/// In-flight cross-process gang preemption round keyed by `victim_job` (`cl-1445`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreemptRound {
    pub victim_job: JobId,
    pub victim_attempt: AttemptId,
    pub group_generation: u64,
    pub pause_epoch: u64,
    pub gang_gpus: Vec<PhysicalGpuId>,
    pub member_incarnations: BTreeMap<PhysicalGpuId, u64>,
    pub lending_gpu: PhysicalGpuId,
    pub pending_borrower: Option<JobId>,
    pub committed_outcome: Option<CommittedRoundOutcome>,
    pub phase: PreemptPhase,
}

impl PreemptRound {
    pub fn stamp_for(&self, gpu: &PhysicalGpuId) -> Option<GangControlStamp> {
        let worker_incarnation = *self.member_incarnations.get(gpu)?;
        Some(GangControlStamp {
            job_id: self.victim_job,
            attempt_id: self.victim_attempt,
            worker_incarnation,
            group_generation: self.group_generation,
            pause_epoch: self.pause_epoch,
        })
    }

    pub fn matches_stamp(&self, gpu: &PhysicalGpuId, stamp: &GangControlStamp) -> bool {
        self.stamp_for(gpu).as_ref() == Some(stamp)
    }
}

/// Pending gang communicator initialization serialized one gang at a time (`cl-1444`, D2).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingCommInit {
    pub key: CommKey,
    pub job_id: JobId,
    pub requested_at: Tick,
}

/// Immutable configuration for [`crate::scheduler::Core`] (persisted to SQLite replay header).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreConfig {
    pub max_interactive_consecutive: usize,
    pub background_starve_age_ms: u64,
    pub max_coalesce_batch: usize,
    pub max_starve_skips: usize,
    pub max_starve_age_ms: u64,
    pub tier1_safety_margin_bytes: u64,
    pub max_comms_per_gpu: usize,
    pub node_host_ram_budget_bytes: u64,
    pub auto_respawn_workers: bool,
}

impl Default for CoreConfig {
    fn default() -> Self {
        Self {
            max_interactive_consecutive: 4,
            background_starve_age_ms: 120_000,
            max_coalesce_batch: 4,
            max_starve_skips: 4,
            max_starve_age_ms: 60_000,
            tier1_safety_margin_bytes: 2 << 30,
            max_comms_per_gpu: 8,
            node_host_ram_budget_bytes: 64 << 30,
            auto_respawn_workers: true,
        }
    }
}

/// Pure deterministic input event to `Core::apply(&mut self, at: Tick, ev: Event)` (`cl-1443`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum Event {
    WorkerRegistered {
        gpu: PhysicalGpuId,
        local_ordinal: u32,
        worker_incarnation: u64,
        vram_capacity_bytes: u64,
    },
    TopologyLink {
        gpu_a: PhysicalGpuId,
        gpu_b: PhysicalGpuId,
        link: LinkClass,
    },
    SubmitJob(JobSpec),
    /// Per-run preparation error isolated strictly to `job_id` — NEVER stalls other scopes/runs (`cl-1443`).
    PlanFailed {
        job_id: JobId,
        scope_id: ScopeId,
        code: String,
        reason: String,
    },
    CancelJob {
        job_id: JobId,
    },
    JobProgress {
        job_id: JobId,
        attempt_id: AttemptId,
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        phase: StagePhase,
        step_idx: u64,
        substep_counter: u64,
    },
    JobFinished {
        job_id: JobId,
        attempt_id: AttemptId,
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        ok: bool,
        detail: String,
    },
    ResidencyUpdated {
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        nvml_free_bytes: u64,
        varena_reclaimable_bytes: u64,
        varena_pinned_bytes: u64,
        nccl_comm_bytes: u64,
        host_ram_used_bytes: u64,
        vram_models: BTreeSet<String>,
        ram_models: BTreeSet<String>,
    },
    NcclUniqueIdMinted {
        gang_gpus: CommKey,
        comm_generation: u64,
        rank0_gpu: PhysicalGpuId,
        worker_incarnation: u64,
        unique_id_b64: String,
    },
    NcclCommReady {
        gang_gpus: CommKey,
        comm_generation: u64,
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        comm_vram_bytes: u64,
    },
    NcclCommAborted {
        gang_gpus: CommKey,
        comm_generation: u64,
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
    },
    GangStepStopped {
        stamp: GangControlStamp,
        gpu: PhysicalGpuId,
        step_idx: u64,
        collectives_drained: bool,
    },
    AckNotYieldable {
        stamp: GangControlStamp,
        gpu: PhysicalGpuId,
        reason: String,
        eta_ms: u64,
    },
    AckYielded {
        stamp: GangControlStamp,
        gpu: PhysicalGpuId,
        freed_vram_bytes: u64,
        post_reclaim_free_bytes: u64,
    },
    LenderRestored {
        stamp: GangControlStamp,
        gpu: PhysicalGpuId,
        ok: bool,
        registration_valid: bool,
        error: Option<String>,
    },
    GangResumed {
        stamp: GangControlStamp,
        gpu: PhysicalGpuId,
        step_idx: u64,
    },
    WorkerExited {
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        evidence: FaultEvidence,
    },
    GpuFault {
        gpu: PhysicalGpuId,
        worker_incarnation: u64,
        evidence: FaultEvidence,
    },
    Tick,
}

/// Pure deterministic command emitted by `Core::apply(&mut self, at: Tick, ev: Event)` (`cl-1443`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum Command {
    SpawnWorker {
        gpu: PhysicalGpuId,
        next_incarnation: u64,
    },
    MintNcclUniqueId {
        gang_gpus: CommKey,
        comm_generation: u64,
        rank0_gpu: PhysicalGpuId,
        worker_incarnation: u64,
    },
    InitNcclComm {
        gang_gpus: CommKey,
        comm_generation: u64,
        target_gpu: PhysicalGpuId,
        rank: u32,
        world_size: u32,
        unique_id_b64: String,
        worker_incarnation: u64,
    },
    AbortNcclComm {
        gang_gpus: CommKey,
        comm_generation: u64,
        target_gpu: PhysicalGpuId,
        worker_incarnation: u64,
        reason: String,
    },
    EvictNcclComm {
        gang_gpus: CommKey,
        comm_generation: u64,
        target_gpu: PhysicalGpuId,
        worker_incarnation: u64,
    },
    DispatchJob {
        job_id: JobId,
        attempt_id: AttemptId,
        scope_id: ScopeId,
        gpus: Vec<PhysicalGpuId>,
        worker_incarnations: BTreeMap<PhysicalGpuId, u64>,
        comm_generation: u64,
        vram_budget_bytes: u64,
        host_ram_credit_bytes: u64,
        tier: DispatchTier,
    },
    CancelWorkerJob {
        job_id: JobId,
        attempt_id: AttemptId,
        target_gpu: PhysicalGpuId,
        worker_incarnation: u64,
    },
    FailJob {
        job_id: JobId,
        scope_id: ScopeId,
        code: String,
        reason: String,
    },
    CompleteJob {
        job_id: JobId,
        scope_id: ScopeId,
        ok: bool,
        detail: String,
    },
    SuspendGang {
        stamp: GangControlStamp,
        target_gpu: PhysicalGpuId,
        lending_gpu: PhysicalGpuId,
        is_lender: bool,
        reason: String,
    },
    YieldLenderVram {
        stamp: GangControlStamp,
        lending_gpu: PhysicalGpuId,
        step_idx: u64,
    },
    RestoreLender {
        stamp: GangControlStamp,
        lending_gpu: PhysicalGpuId,
        host_ram_credit_bytes: u64,
    },
    ResumeGang {
        stamp: GangControlStamp,
        target_gpu: PhysicalGpuId,
        step_idx: u64,
    },
    CommitRoundOutcome {
        job_id: JobId,
        attempt_id: AttemptId,
        pause_epoch: u64,
        outcome: CommittedRoundOutcome,
    },
}

impl Command {
    pub fn name(&self) -> &'static str {
        match self {
            Self::SpawnWorker { .. } => "spawn_worker",
            Self::MintNcclUniqueId { .. } => "mint_nccl_unique_id",
            Self::InitNcclComm { .. } => "init_nccl_comm",
            Self::AbortNcclComm { .. } => "abort_nccl_comm",
            Self::EvictNcclComm { .. } => "evict_nccl_comm",
            Self::DispatchJob { .. } => "dispatch_job",
            Self::CancelWorkerJob { .. } => "cancel_worker_job",
            Self::FailJob { .. } => "fail_job",
            Self::CompleteJob { .. } => "complete_job",
            Self::SuspendGang { .. } => "suspend_gang",
            Self::YieldLenderVram { .. } => "yield_lender_vram",
            Self::RestoreLender { .. } => "restore_lender",
            Self::ResumeGang { .. } => "resume_gang",
            Self::CommitRoundOutcome { .. } => "commit_round_outcome",
        }
    }
}
