//! Pure deterministic `Engine::NodeScheduler` functional core (`core.rs`, `types.rs`),
//! GPU slot/lane allocation (`allocation.rs`), and the single node-wide host-RAM budget
//! ledger (`host_budget.rs`).

pub(crate) mod allocation;
pub mod core;
pub mod host_budget;
pub mod types;

#[allow(unused_imports)]
pub(crate) use self::allocation::*;
pub use self::core::Core;
pub use self::host_budget::{
    HostMemoryBudget, HostRamBudget, SharedHostPoolError, SharedHostWeightPool, SharedSlabLease,
    SharedWeightSlabEntry,
};
pub use self::types::{
    CommKey, CommState, Command, Event, GpuDeviceInfo, GpuState, GpuStatusOverlay, JobPriority,
    JobSpec, PairwiseTopology, Tick,
};
pub use executor_api::{AttemptId, JobId, PhysicalGpuId, ScopeId, StagePhase};
