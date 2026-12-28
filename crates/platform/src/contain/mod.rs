//! An executor's containment and the host's memory, moved from Engine (`scope.rs`,
//! `host_memory.rs`, `host_pressure.rs`). A scope is a cgroup or token on Linux and a Job Object
//! on Windows; elsewhere a scope and a pressure trigger answer `Unsupported`, and host memory
//! reads as unreadable (-1).
#[cfg(feature = "seams-core")]
use sha2::{Digest, Sha256};
#[cfg(feature = "seams-core")]
use std::path::Path;

pub mod host_memory;
#[cfg(feature = "seams-core")]
pub mod host_pressure;
#[cfg(feature = "seams-core")]
#[cfg_attr(target_os = "linux", path = "scope.rs")]
#[cfg_attr(windows, path = "scope_windows.rs")]
#[cfg_attr(not(any(target_os = "linux", windows)), path = "scope_unsupported.rs")]
mod scope;

#[cfg(feature = "seams-core")]
pub use scope::{
    Budget, STALL, Scope, all_stuck, apart, budget, contain, follow, may_swap, on_stuck, pid_in_namespace, stay_in_ram, stuck,
};

/// What the kernel accounts for a contained machine, for varena to size its limit from
/// (`varena::ledger::host::machine`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MachineFacts {
    /// The computer: physical memory, or less where a limit above the machine's own is.
    pub computer: u64,
    /// What it has available outside the machine's cgroups.
    pub outside: u64,
    /// What the machine and its executors hold that the kernel cannot take back (page cache aside).
    pub held: u64,
    /// What the machine's own processes use (`machine/memory.current`).
    pub own: u64,
}

/// A killed process stuck in the kernel (Linux `D`: a driver after an Xid, a hung network
/// filesystem), no killed process having moved for [`STALL`]. It acts on its kill only once that
/// wait ends, and nothing waits on it meanwhile.
#[cfg(feature = "seams-core")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stuck {
    pub pid: u32,
    pub command: String,
    /// The kernel function it sleeps in; empty when the kernel hides it.
    pub wchan: String,
    /// When it was killed (first waited on).
    pub since_unix_ms: i64,
    /// Its resident host bytes then.
    pub resident_bytes: u64,
}

/// Runtime `child_env.EXECUTOR_SCOPE_ENV`: one complete inherited environment entry.
#[cfg(feature = "seams-core")]
pub(crate) const TOKEN_ENV: &str = "COZY_EXECUTOR_SCOPE";

/// Opaque, stable per state root, so a machine only ever sweeps its own scopes.
#[cfg(feature = "seams-core")]
pub fn namespace(state: &Path) -> String {
    let path = state.canonicalize().unwrap_or_else(|_| state.to_path_buf());
    hex::encode(Sha256::digest(path.as_os_str().as_encoded_bytes()))[..16].to_string()
}
