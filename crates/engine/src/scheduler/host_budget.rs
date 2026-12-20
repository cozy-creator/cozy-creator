//! Single node-wide host-RAM budget ledger (`HostRamBudget`).
//!
//! Coordinates concurrent multi-GPU standalone LLM host-RAM leases (`residency.rs`) and
//! `Invoke.host_ram_credit_bytes` credits (`gpu_service.rs`, enforced in `cozy-runtime` /
//! `varena::PinnedHostBudget`) under a single mutex with zero SQLite or CUDA state.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use executor_api::{JobId, ScopeId};

struct BudgetState {
    total_budget_bytes: u64,
    reserved_by_job: BTreeMap<JobId, u64>,
    scope_ids: BTreeMap<Option<String>, ScopeId>,
    next_scope_id: u32,
}

/// Node-wide host-RAM credit ledger shared across GPU lanes.
pub struct HostRamBudget {
    next_job_id: AtomicU64,
    state: Mutex<BudgetState>,
}

impl HostRamBudget {
    /// Default node-wide host-RAM budget ceiling derived from node + cgroup limits.
    /// Reserves 25% for OS / page cache / Engine and shares 75% dynamically across workers.
    pub fn default_node_host_budget_bytes() -> u64 {
        let total_host = platform::contain::host_memory::limit().unwrap_or(64 << 30);
        total_host.saturating_mul(3) / 4
    }

    /// Create a new host-RAM budget ledger with ceiling `total_budget_bytes`.
    pub fn new(total_budget_bytes: u64) -> Self {
        let mut scope_ids = BTreeMap::new();
        scope_ids.insert(None, ScopeId(0));
        Self {
            next_job_id: AtomicU64::new(1),
            state: Mutex::new(BudgetState {
                total_budget_bytes,
                reserved_by_job: BTreeMap::new(),
                scope_ids,
                next_scope_id: 1,
            }),
        }
    }

    /// Total node-wide host-RAM budget ceiling in bytes.
    pub fn total_budget_bytes(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .total_budget_bytes
    }

    /// Total host RAM currently reserved by active leases.
    pub fn reserved_bytes(&self) -> u64 {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state
            .reserved_by_job
            .values()
            .copied()
            .fold(0u64, u64::saturating_add)
    }

    /// Unreserved host RAM currently available within the node ceiling.
    pub fn available_bytes(&self) -> u64 {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let reserved = state
            .reserved_by_job
            .values()
            .copied()
            .fold(0u64, u64::saturating_add);
        state.total_budget_bytes.saturating_sub(reserved)
    }

    /// Allocate a machine-global monotonic [`JobId`].
    pub fn alloc_job_id(&self) -> JobId {
        JobId(self.next_job_id.fetch_add(1, Ordering::Relaxed))
    }

    /// Atomically reserve `bytes` for `job_id` if doing so stays within the budget ceiling.
    pub fn reserve(&self, job_id: JobId, bytes: u64) -> bool {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if bytes == 0 {
            state.reserved_by_job.insert(job_id, 0);
            return true;
        }
        let other_reserved = state
            .reserved_by_job
            .iter()
            .filter(|&(&id, _)| id != job_id)
            .map(|(_, &b)| b)
            .fold(0u64, u64::saturating_add);
        if state.total_budget_bytes.saturating_sub(other_reserved) < bytes {
            return false;
        }
        state.reserved_by_job.insert(job_id, bytes);
        true
    }

    /// Unconditionally record a host-RAM reservation for `job_id`.
    ///
    /// Used when zero other heavy LLM instances exist on the node so a sole run on a tight-RAM
    /// host never deadlocks while still debiting `available_bytes()` against concurrent siblings.
    pub fn force_reserve(&self, job_id: JobId, bytes: u64) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.reserved_by_job.insert(job_id, bytes);
    }

    /// Release `job_id`'s host-RAM reservation, returning the previously reserved byte count.
    pub fn release(&self, job_id: JobId) -> u64 {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.reserved_by_job.remove(&job_id).unwrap_or(0)
    }

    /// Resolve or assign a deterministic machine-local [`ScopeId`] for a vault/project scope.
    pub fn scope_id_for(&self, scope: Option<&str>) -> ScopeId {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let key = scope.map(ToOwned::to_owned);
        if let Some(&existing) = state.scope_ids.get(&key) {
            return existing;
        }
        let assigned = ScopeId(state.next_scope_id);
        state.next_scope_id = state.next_scope_id.saturating_add(1);
        state.scope_ids.insert(key, assigned);
        assigned
    }

    /// Override the node-wide host-RAM budget ceiling in deterministic unit tests.
    #[cfg(test)]
    pub(crate) fn set_budget_bytes(&self, bytes: u64) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.total_budget_bytes = bytes;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    #[test]
    fn alloc_job_id_is_monotonic_starting_at_one() {
        let budget = HostRamBudget::new(48 * GIB);
        assert_eq!(budget.alloc_job_id(), JobId(1));
        assert_eq!(budget.alloc_job_id(), JobId(2));
        assert_eq!(budget.alloc_job_id(), JobId(3));
    }

    #[test]
    fn scope_id_for_is_stable_and_zero_for_none() {
        let budget = HostRamBudget::new(48 * GIB);
        assert_eq!(budget.scope_id_for(None), ScopeId(0));
        let alpha = budget.scope_id_for(Some("proj-alpha"));
        let beta = budget.scope_id_for(Some("proj-beta"));
        assert_eq!(alpha, ScopeId(1));
        assert_eq!(beta, ScopeId(2));
        assert_eq!(budget.scope_id_for(Some("proj-alpha")), alpha);
        assert_eq!(budget.scope_id_for(None), ScopeId(0));
    }

    #[test]
    fn reserve_release_and_ceiling_enforcement() {
        let budget = HostRamBudget::new(48 * GIB);
        let j1 = budget.alloc_job_id();
        let j2 = budget.alloc_job_id();
        let j3 = budget.alloc_job_id();

        assert_eq!(budget.total_budget_bytes(), 48 * GIB);
        assert_eq!(budget.reserved_bytes(), 0);
        assert_eq!(budget.available_bytes(), 48 * GIB);

        assert!(budget.reserve(j1, 32 * GIB));
        assert_eq!(budget.reserved_bytes(), 32 * GIB);
        assert_eq!(budget.available_bytes(), 16 * GIB);

        // Exceeds remaining 16 GiB ceiling (and u64::MAX must not overflow).
        assert!(!budget.reserve(j2, 20 * GIB));
        assert!(!budget.reserve(j2, u64::MAX));
        assert_eq!(budget.reserved_bytes(), 32 * GIB);

        // Exact remaining boundary and zero-byte reservations succeed.
        assert!(budget.reserve(j2, 16 * GIB));
        assert!(budget.reserve(j3, 0));
        assert_eq!(budget.reserved_bytes(), 48 * GIB);
        assert_eq!(budget.available_bytes(), 0);

        // Releasing restores availability and returns released bytes.
        assert_eq!(budget.release(j1), 32 * GIB);
        assert_eq!(budget.release(j1), 0);
        assert_eq!(budget.reserved_bytes(), 16 * GIB);
        assert_eq!(budget.available_bytes(), 32 * GIB);
    }

    #[test]
    fn force_reserve_debits_available_bytes_without_deadlocking_sole_job() {
        let budget = HostRamBudget::new(24 * GIB);
        let sole = budget.alloc_job_id();
        let sibling = budget.alloc_job_id();

        assert!(!budget.reserve(sole, 26 * GIB));
        budget.force_reserve(sole, 26 * GIB);
        assert_eq!(budget.reserved_bytes(), 26 * GIB);
        assert_eq!(budget.available_bytes(), 0);
        assert!(!budget.reserve(sibling, 1));

        assert_eq!(budget.release(sole), 26 * GIB);
        assert_eq!(budget.available_bytes(), 24 * GIB);
        assert!(budget.reserve(sibling, 24 * GIB));
    }

    #[test]
    fn set_budget_bytes_updates_ceiling_and_default_is_nonzero() {
        assert!(HostRamBudget::default_node_host_budget_bytes() > 0);
        let budget = HostRamBudget::new(32 * GIB);
        let j1 = budget.alloc_job_id();
        assert!(budget.reserve(j1, 20 * GIB));
        budget.set_budget_bytes(64 * GIB);
        assert_eq!(budget.total_budget_bytes(), 64 * GIB);
        assert_eq!(budget.available_bytes(), 44 * GIB);
    }
}
