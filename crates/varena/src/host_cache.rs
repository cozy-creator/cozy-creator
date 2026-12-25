//! Host-RAM pinned-memory budget authority (`PinnedHostBudget`).
//!
//! Bounds process-wide pinned host-RAM reservations by `min(70% of RAM, RAM - os_floor)` and
//! live `MemAvailable` / cgroup headroom via [`crate::ledger::host`].
#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use crate::ledger::host as host_ledger;

/// Default fraction of total host RAM eligible for pinned weight caching (`70%`).
pub const DEFAULT_HOST_CACHE_PCT: u64 = 70;

/// Host-RAM OS headroom floor (`8 GiB`) reserved on hosts with `>= 32 GiB` total RAM.
pub const HOST_OS_FLOOR_STANDARD_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// Host-RAM OS headroom floor (`4 GiB`) reserved on low-RAM hosts (`< 32 GiB` total RAM).
pub const HOST_OS_FLOOR_SMALL_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Threshold (`32 GiB`) separating the 4 GiB and 8 GiB OS headroom floors.
pub const HOST_OS_FLOOR_THRESHOLD_BYTES: u64 = 32 * 1024 * 1024 * 1024;

/// Conservative fallback cap when total host RAM cannot be queried from the OS (`12 GiB`).
pub const FALLBACK_HOST_CACHE_BUDGET_BYTES: usize = 12 * 1024 * 1024 * 1024;

/// Compute the deterministic host-cache byte ceiling:
/// `min(70% * total_ram, total_ram - os_floor)` where `os_floor = 8 GiB` on `>= 32 GiB` hosts
/// and `4 GiB` on `< 32 GiB` hosts.
pub fn compute_host_cache_limit_bytes(
    total_ram_bytes: Option<u64>,
    env_override_mib: Option<&str>,
) -> usize {
    if let Some(raw) = env_override_mib
        && let Ok(mib) = raw.trim().parse::<u64>()
    {
        return usize::try_from(mib.saturating_mul(1024 * 1024)).unwrap_or(usize::MAX);
    }
    let Some(total) = total_ram_bytes.filter(|&t| t > 0) else {
        return FALLBACK_HOST_CACHE_BUDGET_BYTES;
    };
    let os_floor = if total >= HOST_OS_FLOOR_THRESHOLD_BYTES {
        HOST_OS_FLOOR_STANDARD_BYTES
    } else {
        HOST_OS_FLOOR_SMALL_BYTES
    };
    let pct_cap = ((total as u128) * (DEFAULT_HOST_CACHE_PCT as u128) / 100) as u64;
    let floor_cap = total.saturating_sub(os_floor);
    usize::try_from(pct_cap.min(floor_cap)).unwrap_or(usize::MAX)
}

/// Detect total host RAM from `varena::ledger::host::budget()` (with `/proc/meminfo` fallback).
pub fn detect_total_host_ram_bytes() -> Option<u64> {
    let b = host_ledger::budget();
    if b.total > 0
        && let Ok(total) = u64::try_from(b.total)
    {
        return Some(total);
    }
    #[cfg(target_os = "linux")]
    {
        let raw = std::fs::read_to_string("/proc/meminfo").ok()?;
        for line in raw.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                let kib = rest.split_whitespace().next()?.parse::<u64>().ok()?;
                return Some(kib.saturating_mul(1024));
            }
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Pure check whether `admission_bytes` (live `MemAvailable`/cgroup minus OS reserve) allows
/// pinning `bytes`.
#[inline]
pub fn host_admission_allows(admission_bytes: i64, bytes: usize) -> bool {
    if bytes == 0 || admission_bytes == i64::MAX {
        return true;
    }
    if admission_bytes <= 0 {
        return false;
    }
    (admission_bytes as u64) >= (bytes as u64)
}

/// Live `MemAvailable`/cgroup admission check for pinning `bytes`.
#[inline]
pub fn live_host_admission_allows(bytes: usize) -> bool {
    let now = host_ledger::budget();
    host_admission_allows(host_ledger::admission(&now), bytes)
}

/// What page-locked RAM is for, in the order it's given out: a later kind gives way when an earlier one needs room, and
/// none pushes out its own kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum PinnedFor {
    /// What has nowhere else to go: experts beside the card, tensors that had to leave it, the rings all copies pass through.
    Needed,
    /// Token tables read from RAM.
    Tables,
    /// Copies of weights that are on the disk too.
    WeightCopies,
}

/// Holds page-locked RAM it can do without. Called without any of the budget's locks held.
pub trait GivesBack: Send + Sync {
    /// The most it could give back now, without what someone else still holds.
    fn could_give(&self) -> usize;
    /// Frees `bytes` or more if it can, what's of least use first.
    fn give_back(&self, bytes: usize);
}

/// Atomic byte-budget tracker for pinned host memory.
pub struct PinnedHostBudget {
    limit_bytes: AtomicUsize,
    used_bytes: AtomicUsize,
    holders: Mutex<Vec<(PinnedFor, Weak<dyn GivesBack>)>>,
}

impl std::fmt::Debug for PinnedHostBudget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PinnedHostBudget({} of {} bytes)", self.used_bytes(), self.limit_bytes())
    }
}

/// RAII reservation crediting `bytes` back to [`PinnedHostBudget`] on drop.
#[derive(Debug)]
pub struct PinnedHostReservation {
    budget: Arc<PinnedHostBudget>,
    bytes: usize,
}

impl PinnedHostReservation {
    #[inline]
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for PinnedHostReservation {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.budget
                .used_bytes
                .fetch_sub(self.bytes, Ordering::AcqRel);
        }
    }
}

impl PinnedHostBudget {
    /// Create a budget with an explicit byte limit.
    pub fn with_limit(limit_bytes: usize) -> Arc<Self> {
        Arc::new(Self {
            limit_bytes: AtomicUsize::new(limit_bytes),
            used_bytes: AtomicUsize::new(0),
            holders: Mutex::default(),
        })
    }

    /// `holder` gives room back when an earlier kind needs it.
    pub fn lend(&self, kind: PinnedFor, holder: Weak<dyn GivesBack>) {
        let mut holders = self.holders.lock().unwrap_or_else(|e| e.into_inner());
        holders.retain(|(_, h)| h.strong_count() > 0);
        holders.push((kind, holder));
    }

    /// Who gives way to `kind`, the last kind first.
    fn later_than(&self, kind: PinnedFor) -> Vec<Arc<dyn GivesBack>> {
        let mut later: Vec<_> = {
            let holders = self.holders.lock().unwrap_or_else(|e| e.into_inner());
            holders.iter().filter(|(k, _)| *k > kind).filter_map(|(k, h)| Some((*k, h.upgrade()?))).collect()
        };
        later.sort_by_key(|(k, _)| std::cmp::Reverse(*k));
        later.into_iter().map(|(_, h)| h).collect()
    }

    /// Below zero while more is taken than the limit or the machine now allows.
    fn free_now(&self) -> i64 {
        let [limit, used] = [self.limit_bytes(), self.used_bytes()].map(|n| i64::try_from(n).unwrap_or(i64::MAX));
        (limit - used).min(host_ledger::admission(&host_ledger::budget()))
    }

    /// How much has to be given back before `bytes` are free.
    pub fn missing(&self, bytes: usize) -> usize {
        let missing = i64::try_from(bytes).unwrap_or(i64::MAX).saturating_sub(self.free_now());
        usize::try_from(missing).unwrap_or(0)
    }

    /// The most [`Self::reserve`] could get: what's free, and what later kinds could give back. Takes nothing.
    pub fn available(&self, kind: PinnedFor) -> usize {
        let later = self.later_than(kind).iter().fold(0, |all, h| h.could_give().saturating_add(all));
        usize::try_from(self.free_now().saturating_add(i64::try_from(later).unwrap_or(i64::MAX))).unwrap_or(0)
    }

    /// Reserves `bytes`. If they aren't free, later kinds give back what's missing, the last kind first; if even that
    /// wouldn't be enough, nothing is given back.
    pub fn reserve(
        self: &Arc<Self>,
        kind: PinnedFor,
        bytes: usize,
    ) -> Option<(PinnedHostReservation, host_ledger::HostPinReservation)> {
        let got = self.try_reserve_live_for_alloc(bytes);
        if got.is_some() || self.available(kind) < bytes {
            return got;
        }
        self.later_than(kind).iter().find_map(|holder| {
            holder.give_back(self.missing(bytes));
            self.try_reserve_live_for_alloc(bytes)
        })
    }

    /// Like [`Self::reserve`], for RAM that counts against the limit without being page-locked itself.
    pub fn charge(self: &Arc<Self>, kind: PinnedFor, bytes: usize) -> Option<PinnedHostReservation> {
        self.try_reserve(bytes).or_else(|| Some(self.reserve(kind, bytes)?.0))
    }

    #[inline]
    pub fn limit_bytes(&self) -> usize {
        self.limit_bytes.load(Ordering::Acquire)
    }

    /// Dynamically update the pinned host-RAM byte ceiling (for example, to enforce
    /// Engine scheduler `host_ram_credit_bytes` ceilings per worker).
    ///
    /// Lowering the ceiling below current `used_bytes()` leaves existing reservations intact
    /// while blocking new non-zero reservations until `used_bytes()` drops below the new ceiling.
    #[inline]
    pub fn set_limit_bytes(&self, limit: usize) {
        self.limit_bytes.store(limit, Ordering::Release);
    }

    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.used_bytes.load(Ordering::Acquire)
    }

    #[inline]
    pub fn remaining_bytes(&self) -> usize {
        self.limit_bytes().saturating_sub(self.used_bytes())
    }

    /// Atomically reserve `bytes` if `used + bytes <= limit`.
    pub fn try_reserve(self: &Arc<Self>, bytes: usize) -> Option<PinnedHostReservation> {
        if bytes == 0 {
            return Some(PinnedHostReservation {
                budget: Arc::clone(self),
                bytes: 0,
            });
        }
        let ok = self
            .used_bytes
            .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                let next = cur.checked_add(bytes)?;
                (next <= self.limit_bytes.load(Ordering::Acquire)).then_some(next)
            })
            .is_ok();
        ok.then(|| PinnedHostReservation {
            budget: Arc::clone(self),
            bytes,
        })
    }

    /// Reserve `bytes` if BOTH `used + bytes <= limit` AND `admission_bytes` permits `bytes`.
    pub fn try_reserve_admitted(
        self: &Arc<Self>,
        bytes: usize,
        admission_bytes: i64,
    ) -> Option<PinnedHostReservation> {
        if !host_admission_allows(admission_bytes, bytes) {
            return None;
        }
        self.try_reserve(bytes)
    }

    /// Reserve `bytes` against BOTH this budget and live `MemAvailable`/cgroup admission.
    pub fn try_reserve_live(self: &Arc<Self>, bytes: usize) -> Option<PinnedHostReservation> {
        let now = host_ledger::budget();
        self.try_reserve_admitted(bytes, host_ledger::admission(&now))
    }

    /// Reserve `bytes` against BOTH this budget AND the cross-process host pin reservation guard.
    fn try_reserve_live_for_alloc(
        self: &Arc<Self>,
        bytes: usize,
    ) -> Option<(PinnedHostReservation, host_ledger::HostPinReservation)> {
        let host_guard = host_ledger::try_reserve_pin(bytes as u64, 0)?;
        let Some(budget_guard) = self.try_reserve(bytes) else {
            drop(host_guard);
            return None;
        };
        Some((budget_guard, host_guard))
    }
}

/// Process-wide default [`PinnedHostBudget`] sized to `min(70% RAM, RAM - os_floor)`.
pub fn global_pinned_host_budget() -> &'static Arc<PinnedHostBudget> {
    static BUDGET: OnceLock<Arc<PinnedHostBudget>> = OnceLock::new();
    BUDGET.get_or_init(|| {
        let limit = compute_host_cache_limit_bytes(detect_total_host_ram_bytes(), None);
        PinnedHostBudget::with_limit(limit)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: usize = 1024 * 1024;

    /// Reservations of 1 MiB each, given back one by one.
    struct Holder(Mutex<Vec<PinnedHostReservation>>);

    impl Holder {
        fn new(budget: &Arc<PinnedHostBudget>, kind: PinnedFor, mib: usize) -> Arc<Self> {
            let holder = Arc::new(Self(Mutex::new((0..mib).map(|_| budget.try_reserve(MIB).unwrap()).collect())));
            let lent: Arc<dyn GivesBack> = holder.clone();
            budget.lend(kind, Arc::downgrade(&lent));
            holder
        }

        fn mib(&self) -> usize {
            self.could_give() / MIB
        }
    }

    impl GivesBack for Holder {
        fn could_give(&self) -> usize {
            self.0.lock().unwrap().len() * MIB
        }

        fn give_back(&self, bytes: usize) {
            let mut held = self.0.lock().unwrap();
            let left = held.len().saturating_sub(bytes.div_ceil(MIB));
            held.truncate(left);
        }
    }

    #[test]
    fn page_locked_ram_goes_to_the_earlier_kind_and_nothing_leaves_in_vain() {
        let budget = PinnedHostBudget::with_limit(10 * MIB);
        let tables = Holder::new(&budget, PinnedFor::Tables, 4);
        let copies = Holder::new(&budget, PinnedFor::WeightCopies, 4);
        let held = || (tables.mib(), copies.mib());
        let available = |kind| budget.available(kind) / MIB;
        assert_eq!([PinnedFor::Needed, PinnedFor::Tables, PinnedFor::WeightCopies].map(available), [10, 6, 2]);

        // More than could ever be free: nobody gives anything back.
        assert!(budget.reserve(PinnedFor::WeightCopies, 3 * MIB).is_none());
        assert!(budget.reserve(PinnedFor::Tables, 7 * MIB).is_none());
        assert!(budget.reserve(PinnedFor::Needed, 11 * MIB).is_none());
        assert_eq!(held(), (4, 4));

        // The last kind first, and only what's missing.
        let table = budget.reserve(PinnedFor::Tables, 3 * MIB).unwrap();
        assert_eq!(held(), (4, 3));
        // With the limit now below what's taken, that comes back as well.
        budget.set_limit_bytes(8 * MIB);
        assert_eq!(available(PinnedFor::Needed), 5);
        let expert = budget.reserve(PinnedFor::Needed, 4 * MIB).unwrap();
        assert_eq!(held(), (1, 0));
        assert_eq!((budget.used_bytes(), available(PinnedFor::Needed)), (8 * MIB, 1));

        // A holder that's gone is neither asked nor counted.
        drop((table, expert, tables));
        assert_eq!((budget.used_bytes(), available(PinnedFor::Needed)), (0, 8));
    }

    #[test]
    fn set_limit_bytes_enforces_updated_ceilings() {
        let budget = PinnedHostBudget::with_limit(8 * MIB);
        assert_eq!(budget.limit_bytes(), 8 * MIB);
        assert_eq!(budget.remaining_bytes(), 8 * MIB);

        let r1 = budget.try_reserve(4 * MIB).expect("4 MiB fits in 8 MiB");
        let r2 = budget.try_reserve(3 * MIB).expect("7 MiB fits in 8 MiB");
        assert_eq!(budget.used_bytes(), 7 * MIB);
        assert_eq!(budget.remaining_bytes(), MIB);

        // Lower ceiling below current usage: remaining saturates to 0 and new reservations fail.
        budget.set_limit_bytes(5 * MIB);
        assert_eq!(budget.limit_bytes(), 5 * MIB);
        assert_eq!(budget.remaining_bytes(), 0);
        assert!(budget.try_reserve(1).is_none());

        // Dropping r1 leaves 3 MiB used -> 2 MiB available under updated 5 MiB ceiling.
        drop(r1);
        assert_eq!(budget.used_bytes(), 3 * MIB);
        assert_eq!(budget.remaining_bytes(), 2 * MIB);
        assert!(budget.try_reserve(3 * MIB).is_none());
        let r3 = budget.try_reserve(2 * MIB).expect("5 MiB fits in updated 5 MiB");
        assert_eq!(budget.used_bytes(), 5 * MIB);
        assert!(budget.try_reserve(1).is_none());

        // Raising ceiling immediately opens headroom for larger reservations.
        budget.set_limit_bytes(10 * MIB);
        assert_eq!(budget.limit_bytes(), 10 * MIB);
        assert_eq!(budget.remaining_bytes(), 5 * MIB);
        let r4 = budget.try_reserve(5 * MIB).expect("10 MiB fits in raised 10 MiB");
        assert_eq!(budget.used_bytes(), 10 * MIB);
        assert!(budget.try_reserve(1).is_none());

        // Zero ceiling blocks any non-zero reservation while permitting zero-byte reservations.
        drop((r2, r3, r4));
        budget.set_limit_bytes(0);
        assert_eq!(budget.used_bytes(), 0);
        assert!(budget.try_reserve(1).is_none());
        let r0 = budget.try_reserve(0).expect("zero-byte reservation succeeds at 0 limit");
        assert_eq!(r0.bytes(), 0);
    }
}
