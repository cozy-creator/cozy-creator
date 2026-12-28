//! Host RAM is varena's (Paul 11-07, REVIEW #3): one number for what a machine's processes may
//! hold, sized here from what the kernel accounts, with the computer's reserve for programs
//! outside cozy left out. Its clients draw on it and keep no budget of their own: weight pages,
//! spilled retained state and spares (a tier's [`Budget::room`]), the page cache a read or a
//! read-ahead fills ([`Budget::cache`]), a predicted request's weights staged in the page cache
//! ahead of its load (Engine's `stage`: up to [`Budget::room`], clean cache, so never held and the
//! first the kernel takes back), and staging and every process's own memory, which the
//! kernel charges and [`Budget::held`] counts. A contained machine's `memory.max` is this number
//! ([`machine`]): Engine writes it and sizes nothing. Idle clients give pages back through the
//! host's ledger page, and every client looks again as the kernel's figures move.
use platform::contain::{MachineFacts, host_memory};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(target_os = "linux")]
use std::sync::Arc;

const GIB: u64 = 1 << 30;
/// What the machine's own processes may grow by under the tightest number.
pub const MACHINE_ROOM: u64 = GIB;
/// The least a contained machine's processes keep free for growth between looks.
const LEAST_HEADROOM: u64 = 512 << 20;
/// With less than this left to other programs, runs stop if nothing gives RAM back.
pub const LAST_ROOM: u64 = GIB;

/// Kept free of `total` past page-locked pages: a sixteenth (varena's GPU rule), at least [`LEAST_HEADROOM`].
pub(crate) fn headroom(total: u64) -> u64 {
    (total / 16).max(LEAST_HEADROOM)
}

/// How much of `reserve` other programs have to have free, even if a run gets many times slower for it. The rest is given back
/// only where that costs little. Well above [`LAST_ROOM`], so that a run has the time to get slower before it's stopped.
pub fn needed(reserve: u64) -> u64 {
    (reserve / 4).max(2 * LAST_ROOM)
}

/// What stays free for programs outside cozy to grow into: a quarter of the memory in play for
/// cozy (what it holds plus what is available), from 4 to 16 GiB, plus what free swap is short of a
/// quarter of the swap (a full swap takes nothing those programs push out). What they hold now is
/// theirs already and is never counted again: a desktop holding half of a 62 GiB laptop leaves the
/// margin of a 31 GiB one. Live: both move.
pub fn reserve(in_play: u64) -> u64 {
    let (swap, free) = host_memory::swap();
    idle_reserve(in_play) + (swap / 4).saturating_sub(free)
}

/// The reserve of a computer with `ram` bytes on which nothing else runs.
pub(crate) fn idle_reserve(ram: u64) -> u64 {
    (ram / 4).clamp(4 * GIB, 16 * GIB)
}

/// A contained machine's number and the reserve kept outside it: what it holds that the kernel
/// cannot take back plus what the computer has available outside it, less the reserve. Never more
/// than the computer less the reserve, never less than its own processes plus [`MACHINE_ROOM`].
///
/// When programs outside grow into the reserve the kernel would kill inside the machine at that
/// number. So it follows what the machine holds down, with room for what its calls grow by
/// (`grows`), and Engine has the executors give memory back meanwhile. If none of them can and
/// others have less than [`LAST_ROOM`], Engine stops what runs: the kernel could take Engine with it.
pub fn machine(facts: &MachineFacts, grows: u64) -> (u64, u64) {
    let in_play = facts.held + facts.outside;
    let reserve = reserve(in_play);
    let fair = in_play.saturating_sub(reserve).min(facts.computer.saturating_sub(reserve));
    let held = facts.held + grows.max(LEAST_HEADROOM);
    (fair.max(held).max(facts.own + MACHINE_ROOM), reserve)
}

/// In-process serialization lock for atomic host pending-pin checks (`RS-10`).
static HOST_RESERVE_LOCK: Mutex<()> = Mutex::new(());
/// Process-local fallback pending-pin counter when the shared host ledger page is unavailable.
static LOCAL_PENDING_PIN: AtomicU64 = AtomicU64::new(0);

#[cfg(target_os = "linux")]
struct HostLedgerHandle {
    pid: u32,
    table: Arc<super::Table>,
    pin_slot: Option<usize>,
}

#[cfg(target_os = "linux")]
static HOST_LEDGER: Mutex<Option<HostLedgerHandle>> = Mutex::new(None);

#[cfg(target_os = "linux")]
fn host_ledger() -> Option<(Arc<super::Table>, Option<usize>)> {
    let pid = std::process::id();
    let mut guard = HOST_LEDGER.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(ref mut handle) = *guard
        && handle.pid == pid
    {
        if handle.pin_slot.is_none() {
            handle.pin_slot = handle.table.claim_pin_slot();
        }
        return Some((Arc::clone(&handle.table), handle.pin_slot));
    }
    let table = Arc::new(super::Table::open_host().ok()?);
    let pin_slot = table.claim_pin_slot();
    *guard = Some(HostLedgerHandle {
        pid,
        table: Arc::clone(&table),
        pin_slot,
    });
    Some((table, pin_slot))
}

/// What this process holds that the kernel cannot take back, page-locked memory with it; 0 where unreadable. Without it the
/// [`reserve`] would shrink with every byte an executor takes, and other programs would be left less than their quarter.
fn cozy_held() -> u64 {
    host_memory::resident(std::process::id()).map_or(0, |now| now.anon)
}

/// Total in-flight pinned host-RAM bytes currently reserved across all live processes (`RS-10`).
fn pending_pin_bytes() -> u64 {
    let local = LOCAL_PENDING_PIN.load(Ordering::Acquire);
    #[cfg(target_os = "linux")]
    {
        let shared = host_ledger().map_or(0, |(table, _)| table.pending_pin_total());
        shared.saturating_add(local)
    }
    #[cfg(not(target_os = "linux"))]
    {
        local
    }
}

/// RAII reservation of `bytes` of in-flight pinned host RAM against the shared host ledger (`RS-10`).
///
/// Held across `cuMemHostAlloc` so concurrent threads and sibling `cozy-runtime` processes
/// observe each other's in-flight pin commitments before the OS kernel updates
/// `MemAvailable` / cgroup `memory.current`. Released automatically on `Drop` (and reaped
/// automatically via OFD lock release if the owning process crashes).
#[must_use]
pub struct HostPinReservation {
    bytes: u64,
    #[cfg(target_os = "linux")]
    ledger: Option<(Arc<super::Table>, usize)>,
}

impl HostPinReservation {
    /// Bytes reserved by this guard.
    #[inline]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    fn empty() -> Self {
        Self {
            bytes: 0,
            #[cfg(target_os = "linux")]
            ledger: None,
        }
    }
}

impl Drop for HostPinReservation {
    fn drop(&mut self) {
        if self.bytes == 0 {
            return;
        }
        #[cfg(target_os = "linux")]
        if let Some((ref table, slot)) = self.ledger {
            table.sub_pending_pin(slot, self.bytes);
            return;
        }
        let _ = LOCAL_PENDING_PIN.try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
            Some(cur.saturating_sub(self.bytes))
        });
    }
}

/// Atomically verify that live host admission permits pinning `bytes` (preserving `safety_floor`
/// additional headroom) AND record `bytes` as an in-flight pending pin in the shared cross-process
/// host ledger before returning (`RS-10`).
///
/// Serialized across threads in this process via `HOST_RESERVE_LOCK` and across sibling processes
/// (`cozy-runtime` workers) via an OFD lock on the shared host ledger file. Dead PIDs'
/// stale reservations are reaped before checking admission.
pub fn try_reserve_pin(bytes: u64, safety_floor: u64) -> Option<HostPinReservation> {
    if bytes == 0 {
        return Some(HostPinReservation::empty());
    }
    let _in_proc = HOST_RESERVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let needed = bytes.saturating_add(safety_floor);

    #[cfg(target_os = "linux")]
    if let Some((table, pin_slot)) = host_ledger() {
        return table.with_pin_reserve_lock(|| {
            table.reap_pending_pins();
            let now = budget();
            let avail = admission_with_pending(&now, table.held(), table.pending_pin_total());
            if avail != i64::MAX && (avail <= 0 || (avail as u64) < needed) {
                return None;
            }
            if let Some(slot) = pin_slot {
                table.add_pending_pin(slot, bytes);
                Some(HostPinReservation {
                    bytes,
                    ledger: Some((Arc::clone(&table), slot)),
                })
            } else {
                LOCAL_PENDING_PIN.fetch_add(bytes, Ordering::AcqRel);
                Some(HostPinReservation {
                    bytes,
                    ledger: None,
                })
            }
        });
    }

    let now = budget();
    let avail = admission(&now);
    if avail != i64::MAX && (avail <= 0 || (avail as u64) < needed) {
        return None;
    }
    LOCAL_PENDING_PIN.fetch_add(bytes, Ordering::AcqRel);
    Some(HostPinReservation {
        bytes,
        #[cfg(target_os = "linux")]
        ledger: None,
    })
}

#[cfg(target_os = "linux")]
fn admission_with_pending(now: &Budget, ledger_held: u64, shared_pending: u64) -> i64 {
    if now.total <= 0 {
        return i64::MAX;
    }
    let ledger = i64::try_from(ledger_held).unwrap_or(i64::MAX);
    let pending = i64::try_from(
        shared_pending.saturating_add(LOCAL_PENDING_PIN.load(Ordering::Acquire)),
    )
    .unwrap_or(i64::MAX);
    now.total
        .saturating_sub(now.held.max(ledger))
        .saturating_sub(pending)
        .saturating_sub(now.headroom)
}

/// What the machine's one host admission leaves under `now` (var-030 W5, `RS-10`): the number less
/// every executor's holdings (the kernel's charge, or the host ledger page's sum where that is
/// more), any in-flight pending-pin reservations across processes, and the headroom. Negative: over
/// it. Unreadable figures (`total <= 0`) are unbounded, `i64::MAX`. Pins are admitted against it,
/// and a read keeps its bytes in the page cache only within it (TensorFS `io::cold`), so the cache
/// never holds what admission has promised to pins (cl-1318).
pub fn admission(now: &Budget) -> i64 {
    if now.total <= 0 {
        return i64::MAX;
    }
    let ledger = i64::try_from(cozy_held()).unwrap_or(i64::MAX);
    let pending = i64::try_from(pending_pin_bytes()).unwrap_or(i64::MAX);
    now.total
        .saturating_sub(now.held.max(ledger))
        .saturating_sub(pending)
        .saturating_sub(now.headroom)
}

/// The number as one process sees it, from the tightest limit on its path.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Budget {
    /// What that limit's processes may hold in all. Contained, the limit is the number; elsewhere
    /// it is the computer less the reserve.
    pub total: i64,
    /// What they hold that the kernel cannot take back: all it charges less clean page cache.
    pub held: i64,
    /// All it charges, page cache included.
    pub charged: i64,
    /// Kept free past pinned pages where the kernel enforces the number, for what a call grows by
    /// before a client looks again: a sixteenth of it (varena's GPU rule), at least 512 MiB.
    /// Elsewhere the reserve is the slack, and nothing kills at the number.
    pub headroom: i64,
    pub reserve: i64,
}

impl Budget {
    /// What pinned pages may still take, past `headroom`. Negative: give some back.
    pub fn room(&self) -> i64 {
        self.total - self.held - self.headroom
    }

    /// What the page cache may still fill: memory nothing holds within the number. Past it a
    /// cached read displaces other cache, a store larger than memory its own earlier bytes.
    pub fn cache(&self) -> i64 {
        self.total - self.charged
    }
}

fn budget_from_memory(
    memory: host_memory::HostMemory,
    computer: Option<u64>,
    held_by_cozy: u64,
) -> Budget {
    if memory.available < 0 || memory.bound <= 0 {
        return Budget::default();
    }
    let in_play = u64::try_from(memory.available + memory.active).unwrap_or(0) + held_by_cozy;
    let reserve = i64::try_from(reserve(in_play)).unwrap_or(i64::MAX);
    let computer = computer
        .and_then(|c| i64::try_from(c).ok())
        .unwrap_or(memory.bound);
    let (total, headroom, bound) = if memory.bound < computer {
        (
            memory.bound,
            headroom(memory.bound as u64) as i64,
            memory.bound,
        )
    } else {
        (computer - reserve, 0, computer)
    };
    // Keep `held` and `charged` on the same coordinate basis as `total` (`bound`): inside a
    // container whose `memory.max < MemTotal`, host `MemAvailable` can be tighter than container
    // room (`memory.bound == MemTotal > computer`), and subtracting host-basis `held` from
    // container-basis `total` would falsely subtract `(MemTotal - container_max)` from admission.
    let held = (bound - memory.available - memory.active).max(0);
    let charged = if memory.bound > bound {
        let free = (memory.bound - memory.charged).max(0);
        (bound - free).max(0)
    } else {
        memory.charged
    };
    Budget { total, held, charged, headroom, reserve }
}

/// The number now, for this process. Unreadable: no room at all. Uncontained, the memory in play is
/// what the host has available plus what this process holds.
pub fn budget() -> Budget {
    budget_from_memory(host_memory::read(), host_memory::computer(), cozy_held())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_an_executor_holds_takes_nothing_from_the_reserve() {
        let ram = 32 * GIB;
        let at = |held: u64| {
            let left = (ram - held) as i64;
            let now = host_memory::HostMemory { available: left, mem_available: left, bound: ram as i64, ..Default::default() };
            budget_from_memory(now, Some(ram), held)
        };
        assert!(at(0).reserve >= 8 * GIB as i64);
        for held in [8 * GIB, 20 * GIB] {
            assert_eq!((at(held).total, at(held).reserve), (at(0).total, at(0).reserve), "{held}");
        }
        #[cfg(target_os = "linux")]
        {
            let before = cozy_held();
            let held = std::hint::black_box(vec![1u8; 256 << 20]);
            assert!(cozy_held() >= before + (200 << 20), "{} after {before}", cozy_held());
            drop(held);
        }
    }

    #[test]
    fn budget_multitenant_container_preserves_available_room_and_cache() {
        // Multi-tenant container: host MemTotal 504 GiB, MemAvailable 231 GiB, MemFree 122 GiB,
        // container memory.max 242 GiB (room 240 GiB > MemAvailable so `read()` picks host).
        let mem = host_memory::HostMemory {
            available: 231 * GIB as i64,
            shmem: 0,
            mem_available: 231 * GIB as i64,
            bound: 504 * GIB as i64,
            active: 0,
            charged: (504 - 122) * GIB as i64,
        };
        let b = budget_from_memory(mem, Some(242 * GIB), 0);
        assert_eq!(b.total, 242 * GIB as i64 - b.reserve);
        assert_eq!(b.room(), 231 * GIB as i64 - b.reserve);
        assert_eq!(b.cache(), 122 * GIB as i64 - b.reserve);
        assert!(b.room() > 200 * GIB as i64);
        assert!(admission(&b) > 200 * GIB as i64);
    }

    #[test]
    fn budget_room_and_cache() {
        let b = Budget {
            total: 32 * GIB as i64,
            held: 10 * GIB as i64,
            charged: 14 * GIB as i64,
            headroom: 2 * GIB as i64,
            reserve: 4 * GIB as i64,
        };
        assert_eq!(b.room(), 20 * GIB as i64);
        assert_eq!(b.cache(), 18 * GIB as i64);

        let over = Budget { total: 8 * GIB as i64, held: 9 * GIB as i64, charged: 10 * GIB as i64, headroom: GIB as i64, reserve: 0 };
        assert_eq!(over.room(), -2 * GIB as i64);
        assert_eq!(over.cache(), -2 * GIB as i64);
    }

    #[test]
    fn admission_unbounded_when_unreadable() {
        assert_eq!(admission(&Budget::default()), i64::MAX);
        assert_eq!(admission(&Budget { total: -1, held: 100, charged: 100, headroom: 10, reserve: 0 }), i64::MAX);
    }

    #[test]
    fn admission_respects_held_and_headroom() {
        let now = Budget {
            total: 64 * GIB as i64,
            held: 50 * GIB as i64,
            charged: 52 * GIB as i64,
            headroom: 2 * GIB as i64,
            reserve: 4 * GIB as i64,
        };
        assert!(admission(&now) <= 12 * GIB as i64);
    }

    #[test]
    fn reserve_has_expected_clamp_bounds() {
        let low = reserve(0);
        let high = reserve(1024 * GIB);
        assert!(low >= 4 * GIB);
        assert!(high >= 16 * GIB);
        assert_eq!(high - low, 12 * GIB);
    }

    #[test]
    fn machine_honors_computer_cap_and_own_floor() {
        let tight = MachineFacts {
            computer: 8 * GIB,
            outside: 2 * GIB,
            held: 1 * GIB,
            own: 6 * GIB,
        };
        let (max, res) = machine(&tight, 0);
        assert!(res >= 4 * GIB);
        assert_eq!(max, tight.own + MACHINE_ROOM);

        let roomy = MachineFacts {
            computer: 64 * GIB,
            outside: 50 * GIB,
            held: 10 * GIB,
            own: 512 << 20,
        };
        let (max, res) = machine(&roomy, 0);
        assert!(max <= roomy.computer.saturating_sub(res));
        assert!(max >= roomy.own + MACHINE_ROOM);
    }

    #[test]
    fn the_limit_never_falls_below_what_is_held_and_grows() {
        for outside in [4 * GIB, GIB / 2, 0] {
            let facts = MachineFacts { computer: 31 * GIB, outside, held: 16 * GIB, own: GIB };
            assert_eq!(machine(&facts, GIB).0, 17 * GIB);
        }
    }
}
