//! Single node-wide host-RAM budget ledger (`HostRamBudget`).
//!
//! Coordinates concurrent multi-GPU standalone LLM host-RAM leases (`residency.rs`) and
//! `Invoke.host_ram_credit_bytes` credits (`gpu_service.rs`, enforced in `cozy-runtime` /
//! `varena::PinnedHostBudget`) under a single mutex with zero SQLite or CUDA state.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use executor_api::{JobId, ScopeId};
use platform::shm::{SharedSlab, SharedSlabRo};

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
    /// Default node-wide host-RAM budget ceiling: 75% of the computer's RAM, or of a container's.
    /// Where a machine has put itself in a limit, not of that: other programs' share is off it already, and it moves with what they
    /// hold, while this is asked for once. Workers go by the live limit themselves (`varena::compute_lock_limit_bytes`).
    pub fn default_node_host_budget_bytes() -> u64 {
        let total_host = platform::contain::host_memory::computer().unwrap_or(64 << 30);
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

// --------------------------------------------------------------------------- Shared Host Weight Pool (tfs-316, var-047)

#[derive(Debug)]
pub enum SharedHostPoolError {
    HostBudgetExhausted { requested_bytes: u64, reserved_bytes: u64, pinned_bytes: u64, limit_bytes: u64 },
    InvalidLength(usize),
    Platform(platform::Error),
    Fill(String),
}
impl fmt::Display for SharedHostPoolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::HostBudgetExhausted { requested_bytes, reserved_bytes, pinned_bytes, limit_bytes } =>
                write!(f, "host budget exhausted: need {requested_bytes} B, reserved {reserved_bytes}/{limit_bytes} B (pinned {pinned_bytes} B)"),
            Self::InvalidLength(n) => write!(f, "invalid shared slab length {n}"),
            Self::Platform(e) => write!(f, "shared memory error: {e}"),
            Self::Fill(msg) => write!(f, "shared slab fill failed: {msg}"),
        }
    }
}
impl std::error::Error for SharedHostPoolError {}
impl From<platform::Error> for SharedHostPoolError { fn from(e: platform::Error) -> Self { Self::Platform(e) } }

/// One immutable sealed weight slab cached in [`HostMemoryBudget`].
#[derive(Debug)]
pub struct SharedWeightSlabEntry {
    pub key: String, pub digest: String, pub byte_len: u64,
    slab: Arc<SharedSlabRo>, refcount: usize, last_used_seq: u64,
}

/// Single machine-wide host memory ledger for [`SharedHostWeightPool`] (`tfs-316`, `var-047`).
#[derive(Debug)]
pub struct HostMemoryBudget {
    pub limit_bytes: u64, pub reserved_bytes: u64, pub slabs: HashMap<String, SharedWeightSlabEntry>,
    clock: u64, alloc_count: u64, eviction_count: u64, ram_budget: Option<(Arc<HostRamBudget>, JobId)>,
}

impl HostMemoryBudget {
    pub fn new(limit_bytes: u64) -> Self {
        Self { limit_bytes, reserved_bytes: 0, slabs: HashMap::new(), clock: 0, alloc_count: 0, eviction_count: 0, ram_budget: None }
    }
    pub fn pinned_bytes(&self) -> u64 { self.slabs.values().filter(|e| e.refcount > 0).map(|e| e.byte_len).fold(0, u64::saturating_add) }
    fn effective_limit(&self) -> u64 {
        self.ram_budget.as_ref().map_or(self.limit_bytes, |(b, id)| self.limit_bytes.min(b.available_bytes().saturating_add(b.reserved_bytes_for(*id))))
    }
    fn sync_ram_budget(&self) {
        if let Some((b, id)) = &self.ram_budget {
            if self.reserved_bytes == 0 { let _ = b.release(*id); } else { let _ = b.reserve(*id, self.reserved_bytes); }
        }
    }
}

/// RAII worker lease pinning one sealed weight slab in [`SharedHostWeightPool`].
#[derive(Debug)]
pub struct SharedSlabLease {
    pool: Arc<Mutex<HostMemoryBudget>>, key: String, digest: String, byte_len: u64, slab: Arc<SharedSlabRo>,
}
impl SharedSlabLease {
    pub fn key(&self) -> &str { &self.key }
    pub fn digest(&self) -> &str { &self.digest }
    pub fn byte_len(&self) -> u64 { self.byte_len }
    pub fn slab(&self) -> &SharedSlabRo { &self.slab }
    pub fn export_ro_handle(&self) -> Result<platform::handles::Owned, SharedHostPoolError> { Ok(self.slab.export_ro_handle()?) }
    pub fn map_ro(&self) -> Result<SharedSlabRo, SharedHostPoolError> {
        let len = usize::try_from(self.byte_len).map_err(|_| SharedHostPoolError::InvalidLength(usize::MAX))?;
        Ok(SharedSlabRo::from_handle(self.export_ro_handle()?, len)?)
    }
    pub fn send_to_worker(&self, stream: &platform::ipc::LocalStream) -> Result<(), SharedHostPoolError> { Ok(platform::shm::send_slab_fd(stream, &self.slab)?) }
}
impl Drop for SharedSlabLease {
    fn drop(&mut self) {
        let mut st = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        st.clock = st.clock.saturating_add(1);
        let seq = st.clock;
        if let Some(e) = st.slabs.get_mut(&self.key) { e.refcount = e.refcount.saturating_sub(1); e.last_used_seq = seq; }
    }
}

/// Single-owner machine-wide pool of sealed read-only shared host weight slabs (`tfs-316`, `var-047`).
#[derive(Clone, Debug)]
pub struct SharedHostWeightPool { inner: Arc<Mutex<HostMemoryBudget>> }

impl SharedHostWeightPool {
    pub fn new(limit_bytes: u64) -> Self { Self { inner: Arc::new(Mutex::new(HostMemoryBudget::new(limit_bytes))) } }
    pub fn with_host_ram_budget(limit_bytes: u64, budget: Arc<HostRamBudget>) -> Self {
        let mut inner = HostMemoryBudget::new(limit_bytes);
        inner.ram_budget = Some((Arc::clone(&budget), budget.alloc_job_id()));
        Self { inner: Arc::new(Mutex::new(inner)) }
    }
    pub fn get_or_load_slab<F: FnOnce(&mut [u8]) -> Result<(), String>>(&self, key: &str, byte_len: usize, fill_fn: F) -> Result<SharedSlabLease, SharedHostPoolError> {
        self.get_or_load_slab_with_digest(key, key, byte_len, fill_fn)
    }
    pub fn get_or_load_slab_with_digest<F: FnOnce(&mut [u8]) -> Result<(), String>>(&self, key: &str, digest: &str, byte_len: usize, fill_fn: F) -> Result<SharedSlabLease, SharedHostPoolError> {
        if byte_len == 0 { return Err(SharedHostPoolError::InvalidLength(0)); }
        let byte_len_u64 = byte_len as u64;
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = st.slabs.get_mut(key) {
            if entry.byte_len != byte_len_u64 { return Err(SharedHostPoolError::Fill(format!("cached slab {key:?} length {} != {byte_len_u64}", entry.byte_len))); }
            entry.refcount += 1;
            let (slab, digest) = (Arc::clone(&entry.slab), entry.digest.clone());
            st.clock = st.clock.saturating_add(1);
            let seq = st.clock;
            if let Some(e) = st.slabs.get_mut(key) { e.last_used_seq = seq; }
            return Ok(SharedSlabLease { pool: Arc::clone(&self.inner), key: key.to_owned(), digest, byte_len: byte_len_u64, slab });
        }
        let (effective_limit, pinned_bytes) = (st.effective_limit(), st.pinned_bytes());
        if byte_len_u64 > effective_limit || pinned_bytes.saturating_add(byte_len_u64) > effective_limit {
            return Err(SharedHostPoolError::HostBudgetExhausted { requested_bytes: byte_len_u64, reserved_bytes: st.reserved_bytes, pinned_bytes, limit_bytes: effective_limit });
        }
        if st.reserved_bytes.saturating_add(byte_len_u64) > effective_limit {
            let mut victims: Vec<(u64, String)> = st.slabs.iter().filter(|(_, e)| e.refcount == 0).map(|(k, e)| (e.last_used_seq, k.clone())).collect();
            victims.sort_by_key(|(seq, _)| *seq);
            for (_, vk) in victims {
                if st.reserved_bytes.saturating_add(byte_len_u64) <= effective_limit { break; }
                if let Some(ev) = st.slabs.remove(&vk) { st.reserved_bytes = st.reserved_bytes.saturating_sub(ev.byte_len); st.eviction_count += 1; }
            }
            st.sync_ram_budget();
        }
        let mut rw = SharedSlab::create(key, byte_len)?;
        fill_fn(rw.as_mut_slice()).map_err(SharedHostPoolError::Fill)?;
        let ro = Arc::new(rw.seal()?);
        st.clock = st.clock.saturating_add(1);
        let seq = st.clock;
        st.reserved_bytes = st.reserved_bytes.saturating_add(byte_len_u64);
        st.alloc_count += 1;
        st.slabs.insert(key.to_owned(), SharedWeightSlabEntry { key: key.to_owned(), digest: digest.to_owned(), byte_len: byte_len_u64, slab: Arc::clone(&ro), refcount: 1, last_used_seq: seq });
        st.sync_ram_budget();
        Ok(SharedSlabLease { pool: Arc::clone(&self.inner), key: key.to_owned(), digest: digest.to_owned(), byte_len: byte_len_u64, slab: ro })
    }
    pub fn evict_unused(&self) -> u64 {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<String> = st.slabs.iter().filter(|(_, e)| e.refcount == 0).map(|(k, _)| k.clone()).collect();
        let mut freed = 0u64;
        for k in keys { if let Some(ev) = st.slabs.remove(&k) { st.reserved_bytes = st.reserved_bytes.saturating_sub(ev.byte_len); st.eviction_count += 1; freed += ev.byte_len; } }
        st.sync_ram_budget();
        freed
    }
    pub fn limit_bytes(&self) -> u64 { self.inner.lock().unwrap_or_else(|e| e.into_inner()).limit_bytes }
    pub fn reserved_bytes(&self) -> u64 { self.inner.lock().unwrap_or_else(|e| e.into_inner()).reserved_bytes }
    pub fn pinned_bytes(&self) -> u64 { self.inner.lock().unwrap_or_else(|e| e.into_inner()).pinned_bytes() }
    pub fn available_bytes(&self) -> u64 { let st = self.inner.lock().unwrap_or_else(|e| e.into_inner()); st.effective_limit().saturating_sub(st.reserved_bytes) }
    pub fn slab_count(&self) -> usize { self.inner.lock().unwrap_or_else(|e| e.into_inner()).slabs.len() }
    pub fn alloc_count(&self) -> u64 { self.inner.lock().unwrap_or_else(|e| e.into_inner()).alloc_count }
    pub fn eviction_count(&self) -> u64 { self.inner.lock().unwrap_or_else(|e| e.into_inner()).eviction_count }
    pub fn contains(&self, key: &str) -> bool { self.inner.lock().unwrap_or_else(|e| e.into_inner()).slabs.contains_key(key) }
    pub fn refcount_of(&self, key: &str) -> usize { self.inner.lock().unwrap_or_else(|e| e.into_inner()).slabs.get(key).map_or(0, |e| e.refcount) }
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

    #[test]
    fn shared_host_weight_pool_deduplicates_4mib_slab_across_4_workers() {
        const FOUR_MIB: usize = 4 * 1024 * 1024;
        let pool = SharedHostWeightPool::new(16 * 1024 * 1024);
        let fill_calls = std::sync::atomic::AtomicUsize::new(0);
        let (mut leases, mut views) = (Vec::new(), Vec::new());
        for _ in 0..4 {
            let lease = pool.get_or_load_slab("model-w0", FOUR_MIB, |buf| {
                fill_calls.fetch_add(1, Ordering::Relaxed);
                for (i, b) in buf.iter_mut().enumerate() { *b = ((i * 73) ^ (i >> 8) ^ 0xA5) as u8; }
                Ok(())
            }).unwrap();
            let (tx, rx) = platform::ipc::pair().unwrap();
            lease.send_to_worker(&tx).unwrap();
            views.push(platform::shm::recv_slab_fd(&rx).unwrap());
            leases.push(lease);
        }
        assert_eq!((fill_calls.load(Ordering::Relaxed), pool.alloc_count(), pool.slab_count()), (1, 1, 1));
        assert_eq!((pool.reserved_bytes(), pool.pinned_bytes(), pool.refcount_of("model-w0")), (FOUR_MIB as u64, FOUR_MIB as u64, 4));
        let expected = leases[0].slab().as_slice();
        for i in 0..4 {
            assert_eq!(views[i].as_slice(), expected);
            for j in (i + 1)..4 { assert_ne!(views[i].as_ptr(), views[j].as_ptr()); }
        }
        drop(leases);
        assert_eq!((pool.refcount_of("model-w0"), pool.pinned_bytes(), pool.reserved_bytes()), (0, 0, FOUR_MIB as u64));
    }

    #[test]
    fn shared_host_weight_pool_lru_eviction_and_pinned_exhaustion() {
        const FOUR_MIB: usize = 4 * 1024 * 1024;
        let ram = Arc::new(HostRamBudget::new(8 * 1024 * 1024));
        let pool = SharedHostWeightPool::with_host_ram_budget(8 * 1024 * 1024, Arc::clone(&ram));
        let lease_a = pool.get_or_load_slab("slab-a", FOUR_MIB, |b| { b.fill(0x11); Ok(()) }).unwrap();
        let lease_b = pool.get_or_load_slab("slab-b", FOUR_MIB, |b| { b.fill(0x22); Ok(()) }).unwrap();
        assert_eq!((pool.reserved_bytes(), ram.reserved_bytes()), ((2 * FOUR_MIB) as u64, (2 * FOUR_MIB) as u64));
        assert!(matches!(pool.get_or_load_slab("slab-c", FOUR_MIB, |_| Ok(())), Err(SharedHostPoolError::HostBudgetExhausted { .. })));
        assert_eq!(pool.eviction_count(), 0);
        drop(lease_a);
        let lease_c = pool.get_or_load_slab("slab-c", FOUR_MIB, |b| { b.fill(0x33); Ok(()) }).unwrap();
        assert_eq!(pool.eviction_count(), 1);
        assert!(!pool.contains("slab-a") && pool.contains("slab-b") && pool.contains("slab-c"));
        assert_eq!((lease_b.slab().as_slice()[0], lease_c.slab().as_slice()[0]), (0x22, 0x33));
        drop((lease_b, lease_c));
        assert_eq!(pool.evict_unused(), (2 * FOUR_MIB) as u64);
        assert_eq!((pool.reserved_bytes(), ram.reserved_bytes()), (0, 0));
    }
}
