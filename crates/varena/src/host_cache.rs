//! Host-RAM pinned-memory budget authority (`PinnedHostBudget`).
//!
//! Bounds process-wide pinned host-RAM reservations by `min(70% of RAM, RAM - os_floor)` and
//! live `MemAvailable` / cgroup headroom via [`crate::ledger::host`].
#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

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

/// What a computer with `ram` bytes can page-lock when nothing else runs on it. Unlike the budget, it doesn't follow
/// what other programs hold.
pub fn most_pinned_bytes(ram: Option<u64>) -> usize {
    compute_host_cache_limit_bytes(ram.map(|ram| ram.saturating_sub(host_ledger::idle_reserve(ram))), None)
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

/// The most that may be pinned on this machine: the same each time, whatever else is in its RAM. [`global_pinned_host_budget`] can be lower.
pub fn most_pinned_host_bytes() -> u64 {
    compute_host_cache_limit_bytes(platform::contain::host_memory::computer(), None) as u64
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

/// How much of `bytes` the machine has no RAM for right now, less the OS reserve.
pub fn live_host_shortage(bytes: u64) -> u64 {
    let room = host_ledger::admission(&host_ledger::budget());
    if room == i64::MAX { 0 } else { bytes.saturating_add_signed(room.saturating_neg()) }
}

/// Whether the machine has enough RAM for what is in it right now, less the OS reserve.
pub fn live_host_ram_suffices() -> bool {
    host_ledger::admission(&host_ledger::budget()) >= 0
}

/// RAM that other programs need back.
#[derive(Debug, Default)]
struct Owed {
    bytes: usize,
    needed: usize,
    /// A graph has run since it was asked for.
    waited: bool,
}

/// So much more than it takes has to be free before anything returns to RAM that was given back: what other programs take and give
/// all the time shouldn't move it.
const BEYOND_A_RETURN: usize = 1 << 30;

/// Atomic byte-budget tracker for pinned host memory.
#[derive(Debug)]
pub struct PinnedHostBudget {
    limit_bytes: AtomicUsize,
    /// Page-locked.
    locked_bytes: AtomicUsize,
    /// See [`Self::try_reserve_unlocked`].
    unlocked_bytes: AtomicUsize,
    owed: Mutex<Owed>,
    /// Some was given back, and nothing could return since.
    given: AtomicBool,
}

/// RAII reservation crediting `bytes` back to [`PinnedHostBudget`] on drop.
#[derive(Debug)]
pub struct PinnedHostReservation {
    budget: Arc<PinnedHostBudget>,
    bytes: usize,
    locked: bool,
}

impl PinnedHostReservation {
    #[inline]
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for PinnedHostReservation {
    fn drop(&mut self) {
        let held = if self.locked { &self.budget.locked_bytes } else { &self.budget.unlocked_bytes };
        held.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

impl PinnedHostBudget {
    /// Create a budget with an explicit byte limit.
    pub fn with_limit(limit_bytes: usize) -> Arc<Self> {
        Arc::new(Self {
            limit_bytes: AtomicUsize::new(limit_bytes),
            locked_bytes: AtomicUsize::new(0),
            unlocked_bytes: AtomicUsize::new(0),
            owed: Mutex::default(),
            given: AtomicBool::new(false),
        })
    }

    fn owed(&self) -> MutexGuard<'_, Owed> {
        self.owed.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Other programs should have `bytes` of the RAM held here, and have to have `needed` of them. What is held gives it back
    /// between two graphs. Each ask replaces the one before.
    pub fn owe(&self, bytes: usize, needed: usize) {
        *self.owed() = Owed { bytes: bytes.max(needed), needed, waited: false };
    }

    /// What is still to be given back, and how much of it even where a run gets many times slower.
    pub fn owed_bytes(&self) -> (usize, usize) {
        let owed = self.owed();
        (owed.bytes, owed.needed)
    }

    /// Counts what was given back for it.
    pub fn gave_back(&self, bytes: usize) {
        if bytes > 0 {
            self.given.store(true, Ordering::Release);
        }
        let mut owed = self.owed();
        owed.bytes = owed.bytes.saturating_sub(bytes);
        owed.needed = owed.needed.saturating_sub(bytes);
    }

    /// Whether the computer has room for `bytes` of what a run can do without and would take again by itself, as experts and merged
    /// weights. After anything was given back it has to be [`BEYOND_A_RETURN`] more, once.
    pub fn may_return(&self, bytes: usize) -> bool {
        self.may_return_to(host_ledger::admission(&host_ledger::budget()), bytes)
    }

    fn may_return_to(&self, admission_bytes: i64, bytes: usize) -> bool {
        let beyond = if self.given.load(Ordering::Acquire) { BEYOND_A_RETURN } else { 0 };
        let found = bytes == 0 || host_admission_allows(admission_bytes, bytes.saturating_add(beyond));
        if found && bytes > 0 {
            self.given.store(false, Ordering::Release);
        }
        found
    }

    /// A graph begins. Once a whole one has gone by with an ask, it's void: everything held had its turn. Whoever asked sees what
    /// came back by what is held, and asks again.
    pub fn next_graph(&self) {
        let mut owed = self.owed();
        if std::mem::replace(&mut owed.waited, true) {
            *owed = Owed::default();
        }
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

    /// All that is held, page-locked or not.
    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.locked_bytes.load(Ordering::Acquire) + self.unlocked_bytes.load(Ordering::Acquire)
    }

    /// What may still be page-locked.
    #[inline]
    pub fn remaining_bytes(&self) -> usize {
        self.limit_bytes().saturating_sub(self.locked_bytes.load(Ordering::Acquire))
    }

    /// Room for RAM that isn't page-locked: what the limit leaves beside all that is held, or what the machine has `free` above its
    /// reserve, if that's more.
    pub fn unlocked_room(&self, free: i64) -> usize {
        let free = usize::try_from(free.max(0)).unwrap_or(usize::MAX);
        self.limit_bytes().saturating_sub(self.used_bytes()).max(free)
    }

    /// Reserves `bytes` that aren't page-locked, such as a saved chat, in the [room for them](Self::unlocked_room). They take nothing
    /// from what may be locked. Within the limit the machine isn't asked what's `free`: what they replace often leaves a moment later.
    pub fn try_reserve_unlocked(self: &Arc<Self>, bytes: usize, free: impl FnOnce() -> i64) -> Option<PinnedHostReservation> {
        if bytes > self.unlocked_room(0) && bytes > self.unlocked_room(free()) {
            return None;
        }
        self.unlocked_bytes.fetch_add(bytes, Ordering::AcqRel);
        Some(PinnedHostReservation { budget: Arc::clone(self), bytes, locked: false })
    }

    /// Atomically reserve `bytes` to be page-locked if with those that are they keep to the limit.
    pub fn try_reserve(self: &Arc<Self>, bytes: usize) -> Option<PinnedHostReservation> {
        if bytes == 0 {
            return Some(PinnedHostReservation {
                budget: Arc::clone(self),
                bytes: 0,
                locked: true,
            });
        }
        let ok = self
            .locked_bytes
            .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                let next = cur.checked_add(bytes)?;
                (next <= self.limit_bytes.load(Ordering::Acquire)).then_some(next)
            })
            .is_ok();
        ok.then(|| PinnedHostReservation {
            budget: Arc::clone(self),
            bytes,
            locked: true,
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
    pub fn try_reserve_live_for_alloc(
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

type Told = Arc<dyn Fn() + Send + Sync>;
static WHEN_SLOWER: Mutex<Option<Told>> = Mutex::new(None);

/// `told` is called whenever [`runs_slow_down`]; the latest replaces any earlier.
pub fn when_runs_slow_down(told: Option<Told>) {
    *WHEN_SLOWER.lock().unwrap_or_else(PoisonError::into_inner) = told;
}

/// What runs gave RAM back that it needs to be fast.
pub fn runs_slow_down() {
    let told = WHEN_SLOWER.lock().unwrap_or_else(PoisonError::into_inner).clone();
    if let Some(told) = told {
        told();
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

    #[test]
    fn an_idle_computer_can_lock_seventy_percent_of_what_its_reserve_leaves() {
        const GIB: u64 = 1 << 30;
        for (ram, reserve) in [(32, 8), (64, 16), (128, 16)] {
            assert_eq!(most_pinned_bytes(Some(ram * GIB)) as u64, (ram - reserve) * GIB * 70 / 100, "{ram} GiB");
        }
    }

    #[test]
    fn what_others_need_is_owed_until_it_is_given_back_or_a_whole_graph_went_by() {
        let budget = PinnedHostBudget::with_limit(8 * MIB);
        budget.owe(5 * MIB, 3 * MIB);
        budget.gave_back(2 * MIB);
        assert_eq!(budget.owed_bytes(), (3 * MIB, MIB));
        budget.next_graph();
        assert_eq!(budget.owed_bytes(), (3 * MIB, MIB), "within the first one");
        budget.next_graph();
        assert_eq!(budget.owed_bytes(), (0, 0));
        budget.owe(MIB, 0);
        budget.next_graph();
        budget.gave_back(5 * MIB);
        assert_eq!(budget.owed_bytes(), (0, 0));
    }

    #[test]
    fn what_was_given_back_returns_once_there_is_a_gib_more_than_it_takes() {
        let budget = PinnedHostBudget::with_limit(8 * MIB);
        let returns = |free: usize, bytes: usize| budget.may_return_to((free * MIB) as i64, bytes * MIB);
        assert!(returns(300, 300) && !returns(299, 300), "nothing was given back yet");
        budget.gave_back(0);
        assert!(returns(300, 300));
        budget.gave_back(300 * MIB);
        assert!(!returns(300, 300) && !returns(1323, 300) && returns(1324, 300));
        assert!(returns(100, 100), "the next one needs no more than itself");
    }

    #[test]
    fn what_is_not_locked_takes_nothing_from_what_may_be() {
        let budget = PinnedHostBudget::with_limit(8 * MIB);
        let unlocked = |mib: usize, free: usize| budget.try_reserve_unlocked(mib * MIB, || (free * MIB) as i64);
        let within = unlocked(5, 0).expect("within the limit the machine isn't asked");
        let locked = budget.try_reserve(8 * MIB).expect("all of the limit may still be locked");
        assert_eq!((budget.used_bytes(), budget.remaining_bytes()), (13 * MIB, 0));
        assert!(unlocked(3, 2).is_none());
        let beside = unlocked(3, 3).expect("the machine has it");
        assert!(budget.try_reserve(1).is_none(), "what the machine has free may not all be locked");
        drop(locked);
        assert_eq!((budget.used_bytes(), budget.remaining_bytes(), budget.unlocked_room(0)), (8 * MIB, 8 * MIB, 0));
        drop((within, beside));
        assert_eq!((budget.used_bytes(), budget.unlocked_room(-1)), (0, 8 * MIB));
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
