//! Single node-wide host-RAM budget ledger (`HostRamBudget`).
//!
//! Coordinates concurrent multi-GPU standalone LLM host-RAM leases (`residency.rs`) and
//! `Invoke.host_ram_credit_bytes` credits (`gpu_service.rs`, enforced in `cozy-runtime` /
//! `varena::PinnedHostBudget`) under a single mutex with zero SQLite or CUDA state.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use executor_api::{JobId, ScopeId};

/// RAII handle owning a single host-RAM reservation (`JobId`) in [`HostRamBudget`].
///
/// Automatically releases its reserved bytes on drop (completion, cancellation,
/// admission refusal, session eviction, or worker EOF/crash).
#[derive(Debug)]
pub struct HostRamGrant {
    budget: Arc<HostRamBudget>,
    job_id: JobId,
    granted_bytes: u64,
    active: bool,
}

impl HostRamGrant {
    /// Machine-global [`JobId`] backing this reservation in [`HostRamBudget`].
    pub fn job_id(&self) -> JobId {
        self.job_id
    }

    /// Exact non-overlapping host-RAM bytes currently reserved by this grant (`0..=total_budget`).
    pub fn granted_bytes(&self) -> u64 {
        if self.active { self.granted_bytes } else { 0 }
    }

    /// Atomically resize this grant up to `desired_bytes`, bounded by remaining budget.
    pub fn resize_up_to(&mut self, desired_bytes: u64) -> u64 {
        self.resize_up_to_or_force_sole(desired_bytes, false)
    }

    /// Atomically resize this grant up to `desired_bytes` (or force-reserve when
    /// `allow_force_if_sole` is true and no other active/retained reservations exist).
    pub(crate) fn resize_up_to_or_force_sole(
        &mut self,
        desired_bytes: u64,
        allow_force_if_sole: bool,
    ) -> u64 {
        if !self.active {
            self.job_id = self.budget.alloc_job_id();
            self.active = true;
        }
        let granted = self.budget.reserve_up_to_or_force_sole(
            self.job_id,
            desired_bytes,
            allow_force_if_sole,
        );
        self.granted_bytes = granted;
        granted
    }

    /// Atomically absorb `donor` (e.g. a reused idle session's retained lease or a retired
    /// sibling LLM's lease) into `self` under one [`HostRamBudget`] lock and resize to
    /// `target_bytes`, eliminating both double-charging and TOCTOU release windows.
    pub(crate) fn absorb(
        &mut self,
        mut donor: HostRamGrant,
        target_bytes: u64,
        allow_force_if_sole: bool,
    ) -> u64 {
        if !self.active {
            self.job_id = self.budget.alloc_job_id();
            self.active = true;
        }
        let donor_id = if donor.active && Arc::ptr_eq(&self.budget, &donor.budget) {
            donor.active = false;
            donor.granted_bytes = 0;
            Some(donor.job_id)
        } else {
            drop(donor);
            None
        };
        let granted = self.budget.absorb_and_resize(
            donor_id,
            self.job_id,
            target_bytes,
            allow_force_if_sole,
        );
        self.granted_bytes = granted;
        granted
    }

    /// Atomically hand off `retained_bytes` from this active grant into a new retained-cache
    /// [`HostRamGrant`], releasing any excess active bytes immediately with zero gap.
    /// Returns `None` when `retained_bytes == 0` (releasing the entire active grant).
    pub(crate) fn split_retained(
        &mut self,
        retained_bytes: u64,
        allow_force_if_sole: bool,
    ) -> Option<HostRamGrant> {
        if !self.active {
            return None;
        }
        self.active = false;
        self.granted_bytes = 0;
        if retained_bytes == 0 {
            self.budget.release(self.job_id);
            return None;
        }
        let (new_id, granted) =
            self.budget
                .transfer_to_new_id(self.job_id, retained_bytes, allow_force_if_sole)?;
        Some(HostRamGrant {
            budget: Arc::clone(&self.budget),
            job_id: new_id,
            granted_bytes: granted,
            active: true,
        })
    }
}

impl Drop for HostRamGrant {
    fn drop(&mut self) {
        if self.active {
            self.budget.release(self.job_id);
            self.active = false;
            self.granted_bytes = 0;
        }
    }
}

struct BudgetState {
    total_budget_bytes: u64,
    reserved_by_job: BTreeMap<JobId, u64>,
    scope_ids: BTreeMap<Option<String>, ScopeId>,
    next_scope_id: u32,
}

/// Node-wide host-RAM credit ledger shared across GPU lanes.
#[derive(Debug)]
pub struct HostRamBudget {
    next_job_id: AtomicU64,
    state: Mutex<BudgetState>,
}

impl std::fmt::Debug for BudgetState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BudgetState")
            .field("total_budget_bytes", &self.total_budget_bytes)
            .field("active_leases", &self.reserved_by_job.len())
            .finish()
    }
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

    /// Currently reserved bytes for `job_id` (0 if absent).
    pub fn reserved_bytes_for(&self, job_id: JobId) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reserved_by_job
            .get(&job_id)
            .copied()
            .unwrap_or(0)
    }

    /// Atomically reserve up to `desired_bytes` for `job_id` from remaining node budget,
    /// returning the exact granted bytes (`0..=available`).
    ///
    /// Guarantees the sum of all reservations never exceeds `total_budget_bytes` across
    /// concurrent Strassen and LLM workers.
    pub fn reserve_up_to(&self, job_id: JobId, desired_bytes: u64) -> u64 {
        self.reserve_up_to_or_force_sole(job_id, desired_bytes, false)
    }

    pub(crate) fn reserve_up_to_or_force_sole(
        &self,
        job_id: JobId,
        desired_bytes: u64,
        allow_force_if_sole: bool,
    ) -> u64 {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let other_reserved = state
            .reserved_by_job
            .iter()
            .filter(|&(&id, _)| id != job_id)
            .map(|(_, &b)| b)
            .fold(0u64, u64::saturating_add);
        let available = state.total_budget_bytes.saturating_sub(other_reserved);
        let granted = if allow_force_if_sole && other_reserved == 0 && desired_bytes > available {
            desired_bytes
        } else {
            desired_bytes.min(available)
        };
        state.reserved_by_job.insert(job_id, granted);
        granted
    }

    /// Atomically allocate a [`JobId`] and carve up to `desired_bytes` into an RAII [`HostRamGrant`].
    pub fn grant_up_to(self: &Arc<Self>, desired_bytes: u64) -> HostRamGrant {
        let job_id = self.alloc_job_id();
        let granted_bytes = self.reserve_up_to(job_id, desired_bytes);
        HostRamGrant {
            budget: Arc::clone(self),
            job_id,
            granted_bytes,
            active: true,
        }
    }

    /// Atomically allocate a [`JobId`] and reserve exactly `bytes` into an RAII [`HostRamGrant`]
    /// if `bytes` fits within remaining budget (or if `allow_force_if_sole` is true and zero
    /// other reservations exist). Returns `None` without modifying the ledger when insufficient.
    pub fn try_grant_exact(
        self: &Arc<Self>,
        bytes: u64,
        allow_force_if_sole: bool,
    ) -> Option<HostRamGrant> {
        self.try_grant_exact_for_lane(bytes, allow_force_if_sole, None)
    }

    /// Variant of [`Self::try_grant_exact`] that excludes `exempt_job_id` (an idle same-lane
    /// retained lease that the caller is about to absorb) when checking whether no other
    /// reservations exist for `allow_force_if_sole`.
    pub(crate) fn try_grant_exact_for_lane(
        self: &Arc<Self>,
        bytes: u64,
        allow_force_if_sole: bool,
        exempt_job_id: Option<JobId>,
    ) -> Option<HostRamGrant> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let total_reserved = state
            .reserved_by_job
            .values()
            .copied()
            .fold(0u64, u64::saturating_add);
        let available = state.total_budget_bytes.saturating_sub(total_reserved);
        if bytes > available {
            let other_reserved = state
                .reserved_by_job
                .iter()
                .filter(|&(&id, _)| Some(id) != exempt_job_id)
                .map(|(_, &b)| b)
                .fold(0u64, u64::saturating_add);
            if !(allow_force_if_sole && other_reserved == 0) {
                return None;
            }
        }
        let job_id = self.alloc_job_id();
        state.reserved_by_job.insert(job_id, bytes);
        Some(HostRamGrant {
            budget: Arc::clone(self),
            job_id,
            granted_bytes: bytes,
            active: true,
        })
    }

    pub(crate) fn absorb_and_resize(
        &self,
        donor_job_id: Option<JobId>,
        receiver_job_id: JobId,
        target_bytes: u64,
        allow_force_if_sole: bool,
    ) -> u64 {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(donor_id) = donor_job_id {
            if donor_id != receiver_job_id {
                state.reserved_by_job.remove(&donor_id);
            }
        }
        let other_reserved = state
            .reserved_by_job
            .iter()
            .filter(|&(&id, _)| id != receiver_job_id)
            .map(|(_, &b)| b)
            .fold(0u64, u64::saturating_add);
        let available = state.total_budget_bytes.saturating_sub(other_reserved);
        let granted = if allow_force_if_sole && other_reserved == 0 && target_bytes > available {
            target_bytes
        } else {
            target_bytes.min(available)
        };
        state.reserved_by_job.insert(receiver_job_id, granted);
        granted
    }

    pub(crate) fn transfer_to_new_id(
        &self,
        from_job_id: JobId,
        new_bytes: u64,
        allow_force_if_sole: bool,
    ) -> Option<(JobId, u64)> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.reserved_by_job.remove(&from_job_id);
        let other_reserved = state
            .reserved_by_job
            .values()
            .copied()
            .fold(0u64, u64::saturating_add);
        let available = state.total_budget_bytes.saturating_sub(other_reserved);
        let granted = if allow_force_if_sole && other_reserved == 0 && new_bytes > available {
            new_bytes
        } else {
            new_bytes.min(available)
        };
        if granted == 0 {
            return None;
        }
        let to_job_id = self.alloc_job_id();
        state.reserved_by_job.insert(to_job_id, granted);
        Some((to_job_id, granted))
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

    #[test]
    fn reserve_up_to_and_raii_grants_never_exceed_budget_across_overlapping_workers() {
        let budget = Arc::new(HostRamBudget::new(48 * GIB));

        // Two overlapping Strassen workers each desire 20 GiB -> both receive disjoint slices.
        let g1 = budget.grant_up_to(20 * GIB);
        let g2 = budget.grant_up_to(20 * GIB);
        assert_eq!(g1.granted_bytes(), 20 * GIB);
        assert_eq!(g2.granted_bytes(), 20 * GIB);
        assert_eq!(budget.reserved_bytes(), 40 * GIB);
        assert_eq!(budget.available_bytes(), 8 * GIB);

        // A third LLM consumes the remaining 8 GiB balance exactly.
        let llm = budget
            .try_grant_exact(8 * GIB, false)
            .expect("8 GiB LLM must fit in remaining balance");
        assert_eq!(llm.granted_bytes(), 8 * GIB);
        assert_eq!(budget.reserved_bytes(), 48 * GIB);
        assert_eq!(budget.available_bytes(), 0);

        // A fourth concurrent Strassen worker receives an explicit 0-byte grant, never overlapping.
        let g4 = budget.grant_up_to(16 * GIB);
        assert_eq!(g4.granted_bytes(), 0);
        assert_eq!(budget.reserved_bytes(), 48 * GIB);
        assert!(
            g1.granted_bytes() + g2.granted_bytes() + llm.granted_bytes() + g4.granted_bytes()
                <= budget.total_budget_bytes()
        );

        // Dropping grants on completion/cancel/loss restores budget immediately.
        drop(g4);
        drop(llm);
        assert_eq!(budget.reserved_bytes(), 40 * GIB);
        assert_eq!(budget.available_bytes(), 8 * GIB);
        drop(g1);
        drop(g2);
        assert_eq!(budget.reserved_bytes(), 0);
        assert_eq!(budget.available_bytes(), 48 * GIB);
    }

    #[test]
    fn concurrent_grant_up_to_threads_never_overcommit_budget() {
        let budget = Arc::new(HostRamBudget::new(48 * GIB));
        let barrier = Arc::new(std::sync::Barrier::new(8));
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let budget = Arc::clone(&budget);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    let grant = budget.grant_up_to(12 * GIB);
                    let granted = grant.granted_bytes();
                    assert!(budget.reserved_bytes() <= budget.total_budget_bytes());
                    barrier.wait();
                    granted
                })
            })
            .collect();
        let total_granted: u64 = handles.into_iter().map(|h| h.join().unwrap()).sum();
        assert_eq!(total_granted, 48 * GIB);
        assert_eq!(budget.reserved_bytes(), 0);
        assert_eq!(budget.available_bytes(), 48 * GIB);
    }

    #[test]
    fn absorb_and_split_retained_preserve_ceiling_without_double_charge_or_gap() {
        let budget = Arc::new(HostRamBudget::new(48 * GIB));

        // Active 24 GiB grant transitions to a 12 GiB retained idle cache cleanly.
        let mut active = budget.grant_up_to(24 * GIB);
        assert_eq!(budget.reserved_bytes(), 24 * GIB);
        let retained = active
            .split_retained(12 * GIB, false)
            .expect("retained cache lease");
        assert_eq!(active.granted_bytes(), 0);
        assert_eq!(retained.granted_bytes(), 12 * GIB);
        assert_eq!(budget.reserved_bytes(), 12 * GIB);
        assert_eq!(budget.available_bytes(), 36 * GIB);
        drop(active);
        assert_eq!(budget.reserved_bytes(), 12 * GIB);

        // Next job on same lane reserves only the 12 GiB delta, then atomically absorbs retained.
        let mut next = budget.grant_up_to(12 * GIB);
        assert_eq!(budget.reserved_bytes(), 24 * GIB);
        let merged = next.absorb(retained, 24 * GIB, false);
        assert_eq!(merged, 24 * GIB);
        assert_eq!(next.granted_bytes(), 24 * GIB);
        assert_eq!(budget.reserved_bytes(), 24 * GIB);
        assert_eq!(budget.available_bytes(), 24 * GIB);

        // Splitting with 0 retained releases the entire grant cleanly.
        assert!(next.split_retained(0, false).is_none());
        assert_eq!(budget.reserved_bytes(), 0);
        assert_eq!(budget.available_bytes(), 48 * GIB);
    }

    #[test]
    fn try_grant_exact_for_lane_force_allows_sole_same_lane_retained_but_blocks_siblings() {
        let budget = Arc::new(HostRamBudget::new(24 * GIB));

        // Retained warm lease on the sole lane holds 12 GiB; next same-lane job needs 44 GiB
        // (delta = 32 GiB > remaining 12 GiB). Exempting its own retained lease allows force-sole.
        let retained = budget
            .try_grant_exact(12 * GIB, false)
            .expect("initial retained lease");
        assert!(
            budget.try_grant_exact(32 * GIB, true).is_none(),
            "without exempting the same-lane retained lease, try_grant_exact treats it as another holder"
        );
        let mut delta = budget
            .try_grant_exact_for_lane(32 * GIB, true, Some(retained.job_id()))
            .expect("sole lane force-grant must succeed when only its own retained lease exists");
        assert_eq!(delta.granted_bytes(), 32 * GIB);
        assert_eq!(budget.reserved_bytes(), 44 * GIB);

        // Atomically absorbing the retained lease keeps total reserved at 44 GiB with zero gap.
        assert_eq!(delta.absorb(retained, 44 * GIB, true), 44 * GIB);
        assert_eq!(budget.reserved_bytes(), 44 * GIB);
        drop(delta);
        assert_eq!(budget.reserved_bytes(), 0);

        // When a sibling reservation ALSO exists, force-sole must STILL be refused.
        let retained2 = budget.try_grant_exact(8 * GIB, false).unwrap();
        let sibling = budget.try_grant_exact(8 * GIB, false).unwrap();
        assert!(
            budget
                .try_grant_exact_for_lane(36 * GIB, true, Some(retained2.job_id()))
                .is_none(),
            "force-sole must fail when any non-exempt sibling reservation exists"
        );
        drop(sibling);
        drop(retained2);
        assert_eq!(budget.reserved_bytes(), 0);
    }
}
