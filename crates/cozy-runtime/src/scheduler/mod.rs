//! Pure deterministic `Engine::NodeScheduler` functional core (`core.rs`, `allocate.rs`, `types.rs`),
//! single-threaded Option B imperative reactor shell (`shell.rs`), and the single node-wide
//! host-RAM budget ledger (`host_budget.rs`).

pub mod allocate;
pub mod core;
pub mod event_log;
pub mod host_budget;
pub(crate) mod leases;
#[cfg(test)]
mod memory_tests;
pub(crate) mod shell;
pub mod types;

pub use self::allocate::{
    AllocationContext, AllocationPlan, BATCH_STARVE_AGE_MS, EXPAND_HYSTERESIS_MS, GpuSlot,
    JobRunState, MAX_CONSECUTIVE_INTERACTIVE, MAX_RESIZES_PER_JOB, MIN_RESIDENCY_MS,
    MIN_RUN_STEPS_BEFORE_REPAUSE, MIN_YIELD_REMAINING_STEPS, PAUSE_MIN_REMAINING_MS,
    RunnableJob, YieldDecision, YieldReason, plan_allocation,
};
pub use self::core::Core;
pub use self::event_log::{
    BootBoundary, CoreSnapshot, EventRecord, MAX_WAL_EVENTS, ReplayMismatch, ReplayReport,
    SCHEDULER_WAL_FILE, SchedulerEventLog, replay_from,
};
pub use self::host_budget::{
    HostMemoryBudget, HostRamBudget, SharedHostPoolError, SharedHostWeightPool, SharedSlabLease,
    SharedWeightSlabEntry,
};
pub use self::types::{
    CommKey, CommState, Command, Event, ExternalGpuLease, GpuDeviceInfo, GpuState,
    GpuStatusOverlay, JobSpec, PairwiseTopology, PausedJob, Priority, Tick,
};
pub use executor_api::{AttemptId, JobId, PhysicalGpuId, ScopeId, StagePhase};
