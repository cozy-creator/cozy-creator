//! GPU slot/lane allocation, priority-fair queueing (`allocation.rs`), and the single
//! node-wide host-RAM budget ledger (`host_budget.rs`).

pub(crate) mod allocation;
pub mod host_budget;

#[allow(unused_imports)]
pub(crate) use self::allocation::*;
pub use self::host_budget::{
    HostMemoryBudget, HostRamBudget, SharedHostPoolError, SharedHostWeightPool, SharedSlabLease,
    SharedWeightSlabEntry,
};
pub use executor_api::{JobId, ScopeId};
