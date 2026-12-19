//! Single `Engine::NodeScheduler` authority (`cl-1443`, `cl-1444`, `cl-1445`, Owner decision D2).
//!
//! Architecture:
//! - **Functional Core (`core.rs`, `types.rs`):** Pure deterministic `Core::apply(at, ev) -> Vec<Command>`
//!   using `BTreeMap`/`BTreeSet` ONLY (zero I/O, zero `Instant::now()`, zero CUDA/libnccl).
//! - **Replay Log (`event_log.rs`):** Append-only SQLite `(seq, tick, event)` journal +
//!   `cozy machine replay <from-seq>` deterministic CPU replay.
//! - **Imperative Shell (`shell.rs`):** Manages `N` permanent per-GPU pure-executor workers with
//!   concurrent cross-worker multiplexing & EOF recovery.
//! - **Unified Slot & Queue Authority (`allocation.rs`):** Replaces the deleted `gpu_allocation.rs`
//!   and `queue.rs` with the exact same per-committed-slot fairness invariant (`cl-1445`).

pub mod allocation;
pub mod core;
pub mod event_log;
pub mod shell;
pub mod types;

#[cfg(test)]
mod tests;

pub use self::core::Core;
pub use self::event_log::{LoggedEvent, ReplayOutput, SchedulerEventLog, replay_cli, replay_from_path};
pub use self::shell::{GpuOverlay, NodeScheduler, WorkerHandle, WorkerInboxEvent};
pub use self::types::*;
