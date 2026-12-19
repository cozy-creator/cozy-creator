//! Scheduler-issued node-wide host-memory credit budget (`tfs-316`).
//!
//! Permanent GPU workers cannot each assume an independent per-process host RAM default
//! without multiplying host memory usage across the node. The scheduler owns ONE
//! [`HostMemoryBudget`] sized against `min(node_limit, cgroup_limit) - safety_headroom` and
//! issues RAII [`HostCreditLease`] grants across:
//! - [`HostCreditKind::PinnedCache`]: pinned host weight caches (`varena::PinnedHostCache`)
//! - [`HostCreditKind::DirectStagingWindow`]: bounded [`crate::DirectReader`] staging rings
//! - [`HostCreditKind::PageableWorkingState`]: pageable CPU working buffers & KV/scratch state
//!
//! Replacement overlap is charged explicitly: swapping an existing buffer of size `old` for a
//! new buffer of size `new` requires `current_used + new <= effective_cap` while both coexist
//! until the retirement fence completes and the old [`HostCreditLease`] is dropped.
//!
//! `O_DIRECT` reads bypass the OS page cache and are NEVER counted as shared OS page-cache hits.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, Mutex};

use crate::direct::DirectReadStats;

/// Physical node and container cgroup host-memory bounds enforced by [`HostMemoryBudget`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostMemoryLimits {
    /// Total node host RAM available to Cozy processes.
    pub node_limit_bytes: u64,
    /// Optional container/cgroup limit (e.g. cgroup v2 `memory.max`).
    /// When `Some(cap)`, the effective ceiling is `min(node_limit_bytes, cap)`.
    pub cgroup_limit_bytes: Option<u64>,
    /// Mandatory safety headroom kept unallocated below the effective ceiling.
    pub safety_headroom_bytes: u64,
}

impl HostMemoryLimits {
    /// Effective allocatable host-memory ceiling:
    /// `min(node_limit_bytes, cgroup_limit_bytes.unwrap_or(u64::MAX)) - safety_headroom_bytes`.
    pub const fn effective_cap_bytes(self) -> u64 {
        let ceiling = match self.cgroup_limit_bytes {
            Some(cgroup) if cgroup < self.node_limit_bytes => cgroup,
            _ => self.node_limit_bytes,
        };
        ceiling.saturating_sub(self.safety_headroom_bytes)
    }

    /// Read Linux cgroup v2 `memory.max` if present and finite (`"max"` returns `None`).
    pub fn detect_cgroup_limit_bytes() -> Option<u64> {
        #[cfg(target_os = "linux")]
        {
            let raw = std::fs::read_to_string("/sys/fs/cgroup/memory.max").ok()?;
            let trimmed = raw.trim();
            if trimmed.is_empty() || trimmed == "max" {
                return None;
            }
            trimmed.parse::<u64>().ok()
        }
        #[cfg(not(target_os = "linux"))]
        {
            None
        }
    }
}

/// Classification of host memory charged against [`HostMemoryBudget`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HostCreditKind {
    /// Page-locked host weight cache entries (e.g. `varena::PinnedHostCache`).
    PinnedCache,
    /// Bounded [`crate::DirectReader`] staging ring windows.
    DirectStagingWindow,
    /// Pageable working state (CPU embeddings, scratch tensors, KV offload).
    PageableWorkingState,
}

/// Breakdown of allocated host credits by category.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HostCreditBreakdown {
    pub pinned_cache_bytes: u64,
    pub direct_staging_bytes: u64,
    pub pageable_working_bytes: u64,
}

impl HostCreditBreakdown {
    /// Aggregate bytes currently charged across all three classes.
    pub const fn total_bytes(self) -> u64 {
        self.pinned_cache_bytes
            .saturating_add(self.direct_staging_bytes)
            .saturating_add(self.pageable_working_bytes)
    }

    fn slot_mut(&mut self, kind: HostCreditKind) -> &mut u64 {
        match kind {
            HostCreditKind::PinnedCache => &mut self.pinned_cache_bytes,
            HostCreditKind::DirectStagingWindow => &mut self.direct_staging_bytes,
            HostCreditKind::PageableWorkingState => &mut self.pageable_working_bytes,
        }
    }
}

/// Structured denial returned when acquiring host memory credits would exceed the node/cgroup cap.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostBudgetDenied {
    pub worker_id: String,
    pub kind: HostCreditKind,
    pub requested_bytes: u64,
    pub available_bytes: u64,
    pub effective_cap_bytes: u64,
    pub breakdown: HostCreditBreakdown,
}

impl fmt::Display for HostBudgetDenied {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "host memory credit denied for worker {:?} ({:?}): requested {} B, available {} B of {} B cap \
             (pinned={} B, staging={} B, pageable={} B)",
            self.worker_id,
            self.kind,
            self.requested_bytes,
            self.available_bytes,
            self.effective_cap_bytes,
            self.breakdown.pinned_cache_bytes,
            self.breakdown.direct_staging_bytes,
            self.breakdown.pageable_working_bytes,
        )
    }
}

impl std::error::Error for HostBudgetDenied {}

/// Point-in-time observability snapshot of [`HostMemoryBudget`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostBudgetSnapshot {
    pub limits: HostMemoryLimits,
    pub effective_cap_bytes: u64,
    pub breakdown: HostCreditBreakdown,
    pub total_allocated_bytes: u64,
    pub peak_allocated_bytes: u64,
    pub available_bytes: u64,
    pub active_leases: usize,
    pub per_worker_bytes: BTreeMap<String, u64>,
    /// Cumulative bytes read via `O_DIRECT` (never counted as shared OS page-cache hits).
    pub direct_io_bytes_read: u64,
    /// Cumulative bytes read via buffered OS I/O.
    pub buffered_io_bytes_read: u64,
    /// Cumulative bytes explicitly attributed to shared OS page-cache hits (never `O_DIRECT`).
    pub shared_page_cache_hit_bytes: u64,
}

struct ActiveGrant {
    worker_id: String,
    kind: HostCreditKind,
    bytes: u64,
}

struct BudgetInner {
    limits: HostMemoryLimits,
    breakdown: HostCreditBreakdown,
    peak_allocated_bytes: u64,
    next_lease_id: u64,
    grants: BTreeMap<u64, ActiveGrant>,
    per_worker_bytes: BTreeMap<String, u64>,
    direct_io_bytes_read: u64,
    buffered_io_bytes_read: u64,
    shared_page_cache_hit_bytes: u64,
}

impl BudgetInner {
    fn effective_cap(&self) -> u64 {
        self.limits.effective_cap_bytes()
    }

    fn total_allocated(&self) -> u64 {
        self.breakdown.total_bytes()
    }

    fn available(&self) -> u64 {
        self.effective_cap().saturating_sub(self.total_allocated())
    }

    fn acquire(
        &mut self,
        worker_id: String,
        kind: HostCreditKind,
        bytes: u64,
    ) -> Result<u64, HostBudgetDenied> {
        let cap = self.effective_cap();
        let current = self.total_allocated();
        let next_total = current.checked_add(bytes);
        if next_total.is_none_or(|t| t > cap) {
            return Err(HostBudgetDenied {
                worker_id,
                kind,
                requested_bytes: bytes,
                available_bytes: cap.saturating_sub(current),
                effective_cap_bytes: cap,
                breakdown: self.breakdown,
            });
        }
        let next_total = next_total.expect("checked_add succeeded");
        *self.breakdown.slot_mut(kind) += bytes;
        self.peak_allocated_bytes = self.peak_allocated_bytes.max(next_total);
        let id = self.next_lease_id;
        self.next_lease_id = self.next_lease_id.wrapping_add(1).max(1);
        *self.per_worker_bytes.entry(worker_id.clone()).or_default() += bytes;
        self.grants.insert(
            id,
            ActiveGrant {
                worker_id,
                kind,
                bytes,
            },
        );
        Ok(id)
    }

    fn release(&mut self, lease_id: u64) {
        let Some(grant) = self.grants.remove(&lease_id) else {
            return;
        };
        let slot = self.breakdown.slot_mut(grant.kind);
        *slot = slot.saturating_sub(grant.bytes);
        if let Some(worker_total) = self.per_worker_bytes.get_mut(&grant.worker_id) {
            *worker_total = worker_total.saturating_sub(grant.bytes);
            if *worker_total == 0 {
                self.per_worker_bytes.remove(&grant.worker_id);
            }
        }
    }
}

/// Scheduler-owned aggregate host-memory credit controller (`tfs-316`).
///
/// Cloneable handle sharing the same underlying atomic accounting state so the node scheduler,
/// `varena` host cache, and `DirectReader` workers coordinate against one node/cgroup limit.
#[derive(Clone)]
pub struct HostMemoryBudget {
    inner: Arc<Mutex<BudgetInner>>,
}

impl fmt::Debug for HostMemoryBudget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let snap = self.snapshot();
        f.debug_struct("HostMemoryBudget")
            .field("effective_cap_bytes", &snap.effective_cap_bytes)
            .field("total_allocated_bytes", &snap.total_allocated_bytes)
            .field("available_bytes", &snap.available_bytes)
            .field("active_leases", &snap.active_leases)
            .finish()
    }
}

impl HostMemoryBudget {
    /// Create a new host-memory credit budget enforcing `limits`.
    pub fn new(limits: HostMemoryLimits) -> Self {
        Self {
            inner: Arc::new(Mutex::new(BudgetInner {
                limits,
                breakdown: HostCreditBreakdown::default(),
                peak_allocated_bytes: 0,
                next_lease_id: 1,
                grants: BTreeMap::new(),
                per_worker_bytes: BTreeMap::new(),
                direct_io_bytes_read: 0,
                buffered_io_bytes_read: 0,
                shared_page_cache_hit_bytes: 0,
            })),
        }
    }

    /// Update live node/cgroup limits (e.g., when cgroup pressure changes).
    /// Existing leases remain valid; new acquisitions respect the updated cap immediately.
    pub fn update_limits(&self, limits: HostMemoryLimits) {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.limits = limits;
    }

    /// Atomically acquire `bytes` of `kind` credit for `worker_id`.
    ///
    /// Fails loudly with [`HostBudgetDenied`] if aggregate usage across all workers and credit
    /// classes would exceed `limits.effective_cap_bytes()`.
    pub fn try_acquire(
        &self,
        worker_id: impl Into<String>,
        kind: HostCreditKind,
        bytes: u64,
    ) -> Result<HostCreditLease, HostBudgetDenied> {
        let worker_id = worker_id.into();
        let lease_id = {
            let mut inner = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            inner.acquire(worker_id.clone(), kind, bytes)?
        };
        Ok(HostCreditLease {
            budget: Arc::clone(&self.inner),
            lease_id: Some(lease_id),
            worker_id,
            kind,
            bytes,
        })
    }

    /// Acquire credits for a replacement allocation of `new_bytes` while `replacing` is still
    /// resident (pre-retirement fence).
    ///
    /// Both `replacing.bytes()` AND `new_bytes` are charged concurrently until the caller
    /// completes its retirement fence and drops `replacing` (`tfs-316`).
    pub fn try_acquire_replacement(
        &self,
        worker_id: impl Into<String>,
        kind: HostCreditKind,
        replacing: &HostCreditLease,
        new_bytes: u64,
    ) -> Result<HostCreditLease, HostBudgetDenied> {
        let worker_id = worker_id.into();
        let lease_id = {
            let mut inner = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            debug_assert!(
                replacing
                    .lease_id
                    .is_some_and(|id| inner.grants.contains_key(&id)),
                "replacement must reference an active live HostCreditLease"
            );
            inner.acquire(worker_id.clone(), kind, new_bytes)?
        };
        Ok(HostCreditLease {
            budget: Arc::clone(&self.inner),
            lease_id: Some(lease_id),
            worker_id,
            kind,
            bytes: new_bytes,
        })
    }

    /// Record I/O telemetry from [`crate::DirectReader`].
    ///
    /// Invariant (`tfs-316`): `stats.direct_io_bytes` (`O_DIRECT`) bypasses the kernel page
    /// cache and MUST NEVER increment `shared_page_cache_hit_bytes`.
    pub fn record_read_stats(&self, stats: &DirectReadStats) {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.direct_io_bytes_read = inner
            .direct_io_bytes_read
            .saturating_add(stats.direct_io_bytes);
        inner.buffered_io_bytes_read = inner
            .buffered_io_bytes_read
            .saturating_add(stats.buffered_io_bytes);
        // Intentionally NEVER credit `stats.direct_io_bytes` to `shared_page_cache_hit_bytes`.
    }

    /// Record verified shared OS page-cache hit bytes (only for explicitly buffered non-direct
    /// reads, never for `O_DIRECT`).
    pub fn record_buffered_page_cache_hit(&self, bytes: u64, was_direct_io: bool) {
        if was_direct_io || bytes == 0 {
            return;
        }
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.shared_page_cache_hit_bytes =
            inner.shared_page_cache_hit_bytes.saturating_add(bytes);
    }

    /// Capture an exact point-in-time snapshot of budget usage and telemetry.
    pub fn snapshot(&self) -> HostBudgetSnapshot {
        let inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let effective_cap_bytes = inner.effective_cap();
        let total_allocated_bytes = inner.total_allocated();
        HostBudgetSnapshot {
            limits: inner.limits,
            effective_cap_bytes,
            breakdown: inner.breakdown,
            total_allocated_bytes,
            peak_allocated_bytes: inner.peak_allocated_bytes,
            available_bytes: inner.available(),
            active_leases: inner.grants.len(),
            per_worker_bytes: inner.per_worker_bytes.clone(),
            direct_io_bytes_read: inner.direct_io_bytes_read,
            buffered_io_bytes_read: inner.buffered_io_bytes_read,
            shared_page_cache_hit_bytes: inner.shared_page_cache_hit_bytes,
        }
    }
}

/// RAII lease representing scheduler-granted host-memory credits (`tfs-316`).
///
/// Credits are released automatically on [`Drop`] (or explicitly via [`Self::release`]).
#[must_use = "dropping HostCreditLease immediately releases the host-memory credits"]
pub struct HostCreditLease {
    budget: Arc<Mutex<BudgetInner>>,
    lease_id: Option<u64>,
    worker_id: String,
    kind: HostCreditKind,
    bytes: u64,
}

impl fmt::Debug for HostCreditLease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostCreditLease")
            .field("lease_id", &self.lease_id)
            .field("worker_id", &self.worker_id)
            .field("kind", &self.kind)
            .field("bytes", &self.bytes)
            .finish()
    }
}

impl HostCreditLease {
    /// Worker identifier owning this credit lease.
    pub fn worker_id(&self) -> &str {
        &self.worker_id
    }

    /// Credit classification charged by this lease.
    pub fn kind(&self) -> HostCreditKind {
        self.kind
    }

    /// Bytes charged by this lease.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Explicitly release these credits back to the scheduler budget.
    pub fn release(mut self) {
        if let Some(id) = self.lease_id.take() {
            let mut inner = self
                .budget
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            inner.release(id);
        }
    }
}

impl Drop for HostCreditLease {
    fn drop(&mut self) {
        if let Some(id) = self.lease_id.take() {
            let mut inner = self
                .budget
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            inner.release(id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    #[test]
    fn enforces_node_and_cgroup_cap_across_pinned_staging_and_pageable() {
        // Node has 512 MiB, cgroup caps at 256 MiB, safety headroom is 32 MiB => 224 MiB cap.
        let budget = HostMemoryBudget::new(HostMemoryLimits {
            node_limit_bytes: 512 * MIB,
            cgroup_limit_bytes: Some(256 * MIB),
            safety_headroom_bytes: 32 * MIB,
        });
        assert_eq!(budget.snapshot().effective_cap_bytes, 224 * MIB);

        let w1_pinned = budget
            .try_acquire("worker-1", HostCreditKind::PinnedCache, 100 * MIB)
            .unwrap();
        let w1_staging = budget
            .try_acquire("worker-1", HostCreditKind::DirectStagingWindow, 32 * MIB)
            .unwrap();
        let w2_staging = budget
            .try_acquire("worker-2", HostCreditKind::DirectStagingWindow, 32 * MIB)
            .unwrap();
        let w2_pageable = budget
            .try_acquire("worker-2", HostCreditKind::PageableWorkingState, 40 * MIB)
            .unwrap();

        let snap = budget.snapshot();
        assert_eq!(snap.breakdown.pinned_cache_bytes, 100 * MIB);
        assert_eq!(snap.breakdown.direct_staging_bytes, 64 * MIB);
        assert_eq!(snap.breakdown.pageable_working_bytes, 40 * MIB);
        assert_eq!(snap.total_allocated_bytes, 204 * MIB);
        assert_eq!(snap.available_bytes, 20 * MIB);
        assert_eq!(snap.per_worker_bytes.get("worker-1"), Some(&(132 * MIB)));
        assert_eq!(snap.per_worker_bytes.get("worker-2"), Some(&(72 * MIB)));

        // Requesting 21 MiB exceeds the remaining 20 MiB and MUST fail loudly.
        let denied = budget
            .try_acquire("worker-3", HostCreditKind::PinnedCache, 21 * MIB)
            .unwrap_err();
        assert_eq!(denied.requested_bytes, 21 * MIB);
        assert_eq!(denied.available_bytes, 20 * MIB);
        assert_eq!(denied.effective_cap_bytes, 224 * MIB);

        // Dropping worker-2's staging window frees 32 MiB immediately -> 21 MiB now succeeds.
        drop(w2_staging);
        let w3_pinned = budget
            .try_acquire("worker-3", HostCreditKind::PinnedCache, 21 * MIB)
            .unwrap();
        assert_eq!(budget.snapshot().total_allocated_bytes, 193 * MIB);

        drop(w1_pinned);
        drop(w1_staging);
        drop(w2_pageable);
        drop(w3_pinned);
        let final_snap = budget.snapshot();
        assert_eq!(final_snap.total_allocated_bytes, 0);
        assert_eq!(final_snap.active_leases, 0);
        assert!(final_snap.per_worker_bytes.is_empty());
        assert_eq!(final_snap.peak_allocated_bytes, 204 * MIB);
    }

    #[test]
    fn accounts_for_replacement_overlap_until_old_lease_retires() {
        // Effective cap = 128 MiB.
        let budget = HostMemoryBudget::new(HostMemoryLimits {
            node_limit_bytes: 128 * MIB,
            cgroup_limit_bytes: None,
            safety_headroom_bytes: 0,
        });

        let old_entry = budget
            .try_acquire("worker-1", HostCreditKind::PinnedCache, 80 * MIB)
            .unwrap();

        // Replacing 80 MiB with 60 MiB requires 80 + 60 = 140 MiB peak overlap -> DENIED!
        let denied = budget
            .try_acquire_replacement(
                "worker-1",
                HostCreditKind::PinnedCache,
                &old_entry,
                60 * MIB,
            )
            .unwrap_err();
        assert_eq!(denied.available_bytes, 48 * MIB);

        // Replacing 80 MiB with 48 MiB requires 80 + 48 = 128 MiB peak overlap -> ALLOWED!
        let new_entry = budget
            .try_acquire_replacement(
                "worker-1",
                HostCreditKind::PinnedCache,
                &old_entry,
                48 * MIB,
            )
            .unwrap();
        let peak_snap = budget.snapshot();
        assert_eq!(peak_snap.total_allocated_bytes, 128 * MIB);
        assert_eq!(peak_snap.available_bytes, 0);
        assert_eq!(peak_snap.peak_allocated_bytes, 128 * MIB);

        // Retirement fence completes -> old entry drops -> only 48 MiB stays charged.
        old_entry.release();
        let after_retire = budget.snapshot();
        assert_eq!(after_retire.total_allocated_bytes, 48 * MIB);
        assert_eq!(after_retire.available_bytes, 80 * MIB);
        assert_eq!(after_retire.peak_allocated_bytes, 128 * MIB);
        drop(new_entry);
    }

    #[test]
    fn direct_io_reads_are_never_counted_as_shared_os_page_cache_hits() {
        let budget = HostMemoryBudget::new(HostMemoryLimits {
            node_limit_bytes: 256 * MIB,
            cgroup_limit_bytes: None,
            safety_headroom_bytes: 0,
        });

        let stats = DirectReadStats {
            bytes_from_disk: 72 * MIB,
            bytes_from_patches: 0,
            direct_io_bytes: 72 * MIB,
            buffered_io_bytes: 0,
            windows_submitted: 5,
        };
        budget.record_read_stats(&stats);
        // Even if a caller mistakenly passes direct_io=true to page-cache accounting, it is ignored.
        budget.record_buffered_page_cache_hit(72 * MIB, true);

        let snap = budget.snapshot();
        assert_eq!(snap.direct_io_bytes_read, 72 * MIB);
        assert_eq!(snap.buffered_io_bytes_read, 0);
        assert_eq!(
            snap.shared_page_cache_hit_bytes, 0,
            "O_DIRECT reads MUST NEVER be counted as shared OS page-cache hits"
        );

        // Only explicitly buffered non-direct hits increment shared_page_cache_hit_bytes.
        budget.record_buffered_page_cache_hit(4 * MIB, false);
        assert_eq!(budget.snapshot().shared_page_cache_hit_bytes, 4 * MIB);
    }
}
