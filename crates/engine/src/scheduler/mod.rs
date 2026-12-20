//! Pure deterministic `Engine::NodeScheduler` functional core (`core.rs`, `types.rs`),
//! single-threaded Option B imperative reactor shell (`shell.rs`), and the single node-wide
//! host-RAM budget ledger (`host_budget.rs`).

pub mod core;
pub mod event_log;
pub mod host_budget;
pub(crate) mod leases;
pub mod preempt;
pub(crate) mod shell;
pub mod types;

pub use self::core::Core;
pub use self::event_log::{
    BootBoundary, CoreSnapshot, EventRecord, MAX_WAL_EVENTS, ReplayMismatch, ReplayReport,
    SCHEDULER_WAL_FILE, SchedulerEventLog, replay_from,
};
pub use self::host_budget::{
    HostMemoryBudget, HostRamBudget, SharedHostPoolError, SharedHostWeightPool, SharedSlabLease,
    SharedWeightSlabEntry,
};
pub use self::preempt::{AbortingRound, PreemptPhase, PreemptRound, SuspendLease};
pub use self::types::{
    CommKey, CommState, Command, Event, GpuDeviceInfo, GpuState, GpuStatusOverlay, JobPriority,
    JobSpec, PairwiseTopology, Tick,
};
pub use executor_api::{AttemptId, JobId, PhysicalGpuId, ScopeId, StagePhase};
