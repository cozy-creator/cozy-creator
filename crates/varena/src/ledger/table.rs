// LEGACY(cr-401): Cross-process shared-memory GPU ledger retained only while `crates/llm`
// and `crates/engine` reference `varena::ledger::Table`; delete once `cr-401` retires sidecars.
//! One page of atomics per GPU, shared by every process on it: what each holds, who asked for
//! memory, who answered. Advisory: only the driver decides whether an allocation succeeds, and
//! nothing here promises bytes, so nothing can be counted twice. The worst an ask can do is
//! over-trim, which costs a refill.
//!
//! All zero is the valid start, and every word is written alone, so there is nothing to
//! initialize and nothing a dying writer can tear. A row is alive while its owner's OFD lock
//! is held; the kernel drops it when the process's last descriptor closes.
#![allow(unsafe_code)]

use std::fs::{self, OpenOptions};
use std::io;
use std::os::fd::{IntoRawFd, RawFd};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::Once;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicIsize, AtomicPtr, AtomicU64, Ordering::{AcqRel, Acquire, Relaxed, Release}};
use std::time::{Duration, Instant};

const ROWS: usize = 32;
const PAGE: usize = 4096;
/// Cross-process OFD lock byte serializing atomic host pending-pin reservation checks (`RS-10`).
const PIN_MUTEX_BYTE: usize = ROWS + 3;
/// Base OFD lock byte for per-process host pending-pin liveness slots (`PIN_LOCK_BASE..PIN_LOCK_BASE+ROWS`).
const PIN_LOCK_BASE: usize = ROWS + 4;
/// Between asks, while its holdings move or it samples: how often a donor republishes.
const CADENCE: Duration = Duration::from_millis(500);
/// How often a waiter rechecks what no futex wake can report: a killed peer.
const TICK: Duration = Duration::from_millis(50);
const REFUSED: u64 = u64::MAX;
/// Asking for less just means asking again: every small allocation of a full card would cost a
/// round trip through every peer.
const SMALLEST_ASK: u64 = 512 << 20;

#[derive(Default)]
#[repr(C)]
struct Words {
    /// Owner's pid; 0 is a free row. Nonzero with no lock held means its owner died.
    pid: AtomicU64,
    /// Physical bytes the owner has mapped, and the part not in use.
    held: AtomicU64,
    idle: AtomicU64,
    /// Bytes the owner is asking for now; 0 once it stops asking.
    want: AtomicU64,
    /// The last generation this row answered.
    answered: AtomicU64,
    /// CLOCK_MONOTONIC ns of its last request end, and the requests in flight.
    last_use: AtomicU64,
    running: AtomicU64,
    /// `released + 1` when peers could not help and it waits on the supervisor; `REFUSED` once
    /// the supervisor has nothing to end.
    short: AtomicU64,
    /// Bytes it has given back for asks, cumulative.
    donated: AtomicU64,
    /// Rung by every ask and by its own request beginning: its donor waits on it.
    bell: AtomicU64,
}

/// Per-process in-flight pinned host-RAM reservation slot (`RS-10`).
///
/// Liveness is guarded by an OFD lock on byte `PIN_LOCK_BASE + index`, independent of donor rows,
/// so crashing/SIGKILL'd processes are reaped automatically without affecting donor `generation`
/// accounting.
#[derive(Default)]
#[repr(C)]
struct PendingPinSlot {
    pid: AtomicU64,
    bytes: AtomicU64,
}

#[repr(C)]
struct Page {
    /// Bumped by every ask, which rings each live row's bell.
    generation: AtomicU64,
    /// Bumped by every answer, release and death; askers and the supervisor wait on it.
    answers: AtomicU64,
    /// Bytes given back, plus one per death: any change is a reason to retry the driver.
    released: AtomicU64,
    rows: [Words; ROWS],
    /// Dedicated per-row outside-wait flag (nonzero ONLY while inside `WaitingGuard`, never set
    /// by routine `ask()` / `ask_idle_peers()`; `RB-6`). Placed after `rows` to stay ABI-compatible
    /// with `v1` pages.
    outside_waiting: [AtomicU64; ROWS],
    /// `CLOCK_MONOTONIC` ns when each row was claimed, used for deterministic wait-cycle tie-breaks
    /// (`RB-6`).
    row_started_ns: [AtomicU64; ROWS],
    /// Per-process in-flight pinned host-RAM reservations for atomic cross-process admission (`RS-10`).
    pin_slots: [PendingPinSlot; ROWS],
}
const _: () = assert!(size_of::<Page>() <= PAGE);

/// A row this process owns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Row(usize);

/// Snapshot of another live Cozy process holding memory on the same GPU (`cr-364`, `RB-6`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PeerHolder {
    pub pid: u32,
    pub held: u64,
    pub idle: u64,
    pub running: bool,
    /// True ONLY when this peer is in `outside_gave` (`WaitingGuard`), never during routine `ask()`.
    pub waiting: bool,
    /// `CLOCK_MONOTONIC` ns when this peer claimed its ledger row (0 if unknown / legacy peer).
    pub started_ns: u64,
}

/// What an allocator does after an ask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Recovery {
    /// Memory came back, or may be coming: try the driver again and ask again if refused.
    Retry,
    /// Nothing more can come: try once more, then report out of memory.
    Final,
}

/// What a donor's next look between asks is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Look {
    /// The card is short: a program taking what was given waits on the next give (`TICK`).
    Short,
    /// What it samples has no event, as other programs on a shared card (`CADENCE`).
    Sample,
    /// Nothing of its own: once its holdings hold still out of a request, an ask or a request wakes it.
    Nothing,
}

/// A process's side of asks. Called only on its one donor thread, with no allocator lock held.
pub trait Donor {
    /// Physical bytes held and the part not in use now. No driver call.
    fn holdings(&mut self) -> (u64, u64);
    /// Give back about `bytes` of idle memory, without waiting on memory in use.
    /// Returns the bytes actually released.
    fn trim(&mut self, bytes: u64) -> u64;
    /// At each look between asks, its holdings just published.
    fn tick(&mut self, table: &Table, row: Row, idle: u64) -> Look;
}

/// One shared ledger page mapped for the lifetime of its [`Table`].
struct MappedPage(std::ptr::NonNull<Page>);
// SAFETY: every field in `Page` is an atomic shared across processes.
unsafe impl Send for MappedPage {}
// SAFETY: every field in `Page` is an atomic shared across processes.
unsafe impl Sync for MappedPage {}
impl std::ops::Deref for MappedPage {
    type Target = Page;
    fn deref(&self) -> &Page {
        // SAFETY: valid for the lifetime of `MappedPage`, unmapped only in `Drop`.
        unsafe { self.0.as_ref() }
    }
}
impl Drop for MappedPage {
    fn drop(&mut self) {
        // SAFETY: mapped by `Table::open_named` with length `PAGE`.
        unsafe { libc::munmap(self.0.as_ptr().cast(), PAGE) };
    }
}

/// One process's view of one GPU's page.
pub struct Table {
    page: MappedPage,
    fd: RawFd,
    pid: u32,
    own: AtomicIsize,
    own_pin_slot: AtomicIsize,
}

impl Drop for Table {
    fn drop(&mut self) {
        if self.fd >= 0 && self.pid == std::process::id() {
            let pin_slot = self.own_pin_slot.swap(-1, AcqRel);
            if pin_slot >= 0 {
                let idx = pin_slot as usize;
                self.page.pin_slots[idx].bytes.store(0, Release);
                self.page.pin_slots[idx].pid.store(0, Release);
                self.unlock(PIN_LOCK_BASE + idx);
            }
            hold_descriptors();
            unregister_descriptor_locked(self.fd);
            // SAFETY: owned descriptor opened in `Table::open_named` in this process, closed once
            // here; in a forked child `fork_child` already closed it and `self.pid != process::id()`,
            // so a reused fd in the child is never closed.
            unsafe { libc::close(self.fd) };
            release_descriptors();
        }
    }
}

/// The canonical directory, private to this effective UID.
fn directory() -> io::Result<PathBuf> {
    private("/dev/shm")
}

/// `<root>/cozy-varena-<uid>`, made private to this effective UID.
fn private(root: &str) -> io::Result<PathBuf> {
    // SAFETY: geteuid takes no arguments and cannot fail.
    let uid = unsafe { libc::geteuid() };
    let path = PathBuf::from(format!("{root}/cozy-varena-{uid}"));
    match fs::DirBuilder::new().mode(0o700).create(&path) {
        Err(error) if error.kind() != io::ErrorKind::AlreadyExists => return Err(error),
        _ => {}
    }
    let found = fs::symlink_metadata(&path)?;
    if !found.is_dir() || found.uid() != uid || found.mode() & 0o7777 != 0o700 {
        return Err(io::Error::new(io::ErrorKind::PermissionDenied, format!("{} is not this user's private directory", path.display())));
    }
    Ok(path)
}

/// The most bytes a process running model set `set` on this GPU held outside its own books (its
/// context, kernel modules, local memory, libraries' handles), as each measured it: None before any
/// did. In this user's directory under /var/tmp, so a reboot keeps it.
pub fn out_of_books(uuid: &[u8; 16], set: u64) -> Option<u64> {
    learned("out-of-books", uuid, set)
}

/// Records `bytes` held outside one process's books on this GPU running `set`, kept if the most yet.
/// Two writers racing may lose one figure; the next boundary of either writes it again.
pub fn held_out_of_books(uuid: &[u8; 16], set: u64, bytes: u64) -> io::Result<()> {
    learn("out-of-books", uuid, set, bytes)
}

/// The most a process's bytes outside its books grew on this GPU in its first completed request of one
/// code path (`work`, a model set's): the libraries and kernels that path loads. None before any did.
pub fn first_growth(uuid: &[u8; 16], work: u64) -> Option<u64> {
    learned("first-growth", uuid, work)
}

/// Records one first completed request's growth, kept if the most yet.
pub fn grew_first(uuid: &[u8; 16], work: u64, bytes: u64) -> io::Result<()> {
    learn("first-growth", uuid, work, bytes)
}

fn learned(kind: &str, uuid: &[u8; 16], key: u64) -> Option<u64> {
    let dir = private("/var/tmp").ok()?;
    learned_in(&dir, kind, uuid, key)
}

fn learned_in(dir: &Path, kind: &str, uuid: &[u8; 16], key: u64) -> Option<u64> {
    fs::read_to_string(learned_path_in(dir, kind, uuid, key)).ok()?.trim().parse().ok()
}

fn staged_path(path: &Path) -> PathBuf {
    static STAGE_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = STAGE_SEQ.fetch_add(1, Relaxed);
    path.with_extension(format!("{}-{seq}", std::process::id()))
}

fn learn(kind: &str, uuid: &[u8; 16], key: u64, bytes: u64) -> io::Result<()> {
    let dir = private("/var/tmp")?;
    learn_in(&dir, kind, uuid, key, bytes)
}

fn learn_in(dir: &Path, kind: &str, uuid: &[u8; 16], key: u64, bytes: u64) -> io::Result<()> {
    if learned_in(dir, kind, uuid, key).is_some_and(|most| most >= bytes) {
        return Ok(());
    }
    let path = learned_path_in(dir, kind, uuid, key);
    let staged = staged_path(&path);
    if let Err(error) = fs::write(&staged, bytes.to_string()) {
        let _ = fs::remove_file(&staged);
        return Err(error);
    }
    if let Err(error) = fs::rename(&staged, &path) {
        let _ = fs::remove_file(&staged);
        return Err(error);
    }
    Ok(())
}

fn learned_path_in(dir: &Path, kind: &str, uuid: &[u8; 16], key: u64) -> PathBuf {
    let name: String = uuid.iter().map(|byte| format!("{byte:02x}")).collect();
    dir.join(format!("{kind}-{name}-{key:016x}"))
}

/// A `GPU-…` or `MIG-…` name's 16 bytes, as CUDA reports them.
pub fn parse_uuid(name: &str) -> Option<[u8; 16]> {
    let (kind, rest) = name.split_once('-')?;
    if kind != "GPU" && kind != "MIG" { return None; }
    let hex: Vec<u8> = rest.bytes().filter(|byte| *byte != b'-').collect();
    if hex.len() != 32 { return None; }
    let mut out = [0; 16];
    for (byte, pair) in out.iter_mut().zip(hex.chunks(2)) {
        *byte = u8::from_str_radix(std::str::from_utf8(pair).ok()?, 16).ok()?;
    }
    Some(out)
}

impl Table {
    pub fn open(uuid: &[u8; 16]) -> io::Result<Self> {
        let name: String = uuid.iter().map(|byte| format!("{byte:02x}")).collect();
        Self::open_named(&name)
    }

    /// The host's page: every process's pinned host memory, asked for and given back as a GPU's is.
    pub fn open_host() -> io::Result<Self> {
        Self::open_named("host")
    }

    fn open_named(name: &str) -> io::Result<Self> {
        // The layout version is in the name: peers of another layout simply do not meet.
        let path = directory()?.join(format!("v1-{name}"));
        let open = || OpenOptions::new().read(true).write(true).create(true).truncate(false).mode(0o600)
            .custom_flags(libc::O_CLOEXEC | libc::O_NOFOLLOW).open(&path);
        // The mapping gets its own description: a mapping keeps its description alive, in a forked
        // child too, and a description that held the locks would keep a dead owner's row alive.
        let mapped = open()?;
        mapped.set_len(PAGE as u64)?;
        // SAFETY: a fresh shared mapping of an open file of this size, valid until `MappedPage::drop`.
        let mapping = unsafe { libc::mmap(std::ptr::null_mut(), PAGE, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, std::os::fd::AsRawFd::as_raw_fd(&mapped), 0) };
        if mapping == libc::MAP_FAILED { return Err(io::Error::last_os_error()); }
        // SAFETY: page-aligned, zero-initialized by the kernel or by peers' atomics, valid until
        // `MappedPage::drop`, and every field is an atomic.
        let page = MappedPage(std::ptr::NonNull::new(mapping.cast::<Page>()).expect("non-null mmap"));
        arm_fork_hooks();
        let fd = loop {
            let fork_gen = FORK_GEN.load(Acquire);
            let file = open()?;
            let raw = file.into_raw_fd();
            if register_descriptor_if_same_gen(raw, fork_gen) {
                break raw;
            }
            // A concurrent `fork()` ran while `open()` was in flight; close this description so
            // we never acquire an OFD lock on a description the forked child may have inherited.
            // SAFETY: `raw` is exclusively owned here and was never registered or shared.
            unsafe { libc::close(raw) };
        };
        Ok(Self {
            page,
            fd,
            pid: std::process::id(),
            own: AtomicIsize::new(-1),
            own_pin_slot: AtomicIsize::new(-1),
        })
    }

    fn lock_command(&self, command: i32, kind: i32, byte: usize) -> io::Result<i16> {
        if self.pid != std::process::id() {
            return Err(io::Error::other("ledger table inherited across fork"));
        }
        // SAFETY: zero is valid for flock; OFD locks require l_pid 0.
        let mut lock: libc::flock = unsafe { std::mem::zeroed() };
        lock.l_type = kind as i16;
        lock.l_whence = libc::SEEK_SET as i16;
        lock.l_start = byte as i64;
        lock.l_len = 1;
        // SAFETY: a live descriptor and a valid flock.
        if unsafe { libc::fcntl(self.fd, command, &mut lock) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(lock.l_type)
    }
    fn lock(&self, byte: usize) -> bool {
        self.lock_command(libc::F_OFD_SETLK, libc::F_WRLCK, byte).is_ok()
    }
    fn lock_blocking(&self, byte: usize) -> bool {
        loop {
            match self.lock_command(libc::F_OFD_SETLKW, libc::F_WRLCK, byte) {
                Ok(_) => return true,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => return false,
            }
        }
    }
    fn unlock(&self, byte: usize) {
        let _ = self.lock_command(libc::F_OFD_SETLK, libc::F_UNLCK, byte);
    }
    /// Another description holds this byte. A failed check counts as held: never bury on doubt.
    fn held_elsewhere(&self, byte: usize) -> bool {
        self.lock_command(libc::F_OFD_GETLK, libc::F_WRLCK, byte)
            .map_or(true, |kind| kind != libc::F_UNLCK as i16)
    }

    /// Take a free or dead row. None when the table is full: this process then only asks nobody.
    pub fn claim(&self) -> Option<Row> {
        (0..ROWS).find(|&index| self.lock(index + 1)).map(|index| {
            self.clear(index);
            let now = now_ns().max(1);
            let row = &self.page.rows[index];
            row.answered.store(self.page.generation.load(Acquire), Release);
            row.last_use.store(now, Release);
            self.page.row_started_ns[index].store(now, Release);
            row.pid.store(u64::from(std::process::id()), Release);
            self.own.store(index as isize, Release);
            Row(index)
        })
    }

    /// Give the row up: this process keeps running with no cooperation.
    pub fn leave(&self, row: Row) {
        self.own.store(-1, Release);
        self.clear(row.0);
        self.unlock(row.0 + 1);
    }

    /// Reset a row whose lock we hold, telling everyone if a dead owner left it.
    fn clear(&self, index: usize) {
        let row = &self.page.rows[index];
        let held = row.held.swap(0, AcqRel);
        if row.pid.swap(0, AcqRel) != 0 {
            self.release(held.max(1));
        }
        for word in [
            &row.idle,
            &row.want,
            &row.running,
            &row.short,
            &row.donated,
            &self.page.outside_waiting[index],
            &self.page.row_started_ns[index],
        ] {
            word.store(0, Release);
        }
    }

    /// A process has fully exited, by its parent's word: what it held is the driver's again.
    pub fn exited(&self) {
        self.release(1);
    }

    fn release(&self, bytes: u64) {
        self.page.released.fetch_add(bytes, AcqRel);
        self.changed();
    }
    fn changed(&self) {
        self.page.answers.fetch_add(1, AcqRel);
        wake(&self.page.answers);
    }

    /// Free every row whose owner is gone. A row still locked, even by a process already dying,
    /// is simply not reapable yet: never an error for anyone else.
    pub fn reap(&self) {
        let own = self.own.load(Acquire);
        for (index, row) in self.page.rows.iter().enumerate() {
            if index as isize != own && row.pid.load(Acquire) != 0 && !self.held_elsewhere(index + 1) && self.lock(index + 1) {
                self.clear(index);
                self.unlock(index + 1);
            }
        }
    }

    pub fn publish(&self, row: Row, held: u64, idle: u64) {
        let row = &self.page.rows[row.0];
        row.held.store(held, Release);
        row.idle.store(idle, Release);
    }

    /// Its donor looks again while it runs.
    pub fn request_begin(&self, row: Row) {
        let row = &self.page.rows[row.0];
        row.running.fetch_add(1, AcqRel);
        ring(&row.bell);
    }

    pub fn running(&self, row: Row) -> bool {
        self.page.rows[row.0].running.load(Acquire) != 0
    }

    pub fn request_end(&self, row: Row) {
        let row = &self.page.rows[row.0];
        row.last_use.store(now_ns(), Release);
        let _ = row.running.try_update(AcqRel, Acquire, |running| running.checked_sub(1));
        ring(&row.bell);
    }

    /// Wake this row's donor thread so it republishes updated holdings promptly.
    pub fn poke(&self, row: Row) {
        ring(&self.page.rows[row.0].bell);
    }

    /// Bytes idle in every row but `row`.
    pub fn idle_elsewhere(&self, row: Row) -> u64 {
        self.page.rows.iter().enumerate().filter(|(index, words)| *index != row.0 && words.pid.load(Acquire) != 0)
            .map(|(_, words)| words.idle.load(Acquire)).sum()
    }

    /// Bytes idle on this GPU, across every row.
    pub fn idle(&self) -> u64 {
        self.page.rows.iter().filter(|row| row.pid.load(Acquire) != 0).map(|row| row.idle.load(Acquire)).sum()
    }

    /// What every live row holds: the card's use less this is not ours.
    pub fn held(&self) -> u64 {
        self.page.rows.iter().filter(|row| row.pid.load(Acquire) != 0).map(|row| row.held.load(Acquire)).sum()
    }

    /// What every other live row holds: peers' memory, which may come back.
    pub fn held_elsewhere_bytes(&self, row: Row) -> u64 {
        self.page.rows.iter().enumerate().filter(|(index, words)| *index != row.0 && words.pid.load(Acquire) != 0)
            .map(|(_, words)| words.held.load(Acquire)).sum()
    }

    /// What process `pid` holds on this GPU, and of it what is idle; None when it has no live row.
    pub fn holdings(&self, pid: u32) -> Option<(u64, u64)> {
        let row = self.page.rows.iter().find(|row| row.pid.load(Acquire) == u64::from(pid) && pid != 0)?;
        Some((row.held.load(Acquire), row.idle.load(Acquire)))
    }

    /// The pids in live rows: on this GPU, but not foreign.
    pub fn pids(&self) -> Vec<u32> {
        self.page.rows.iter().map(|row| row.pid.load(Acquire) as u32).filter(|pid| *pid != 0).collect()
    }

    /// Snapshot of every other live Cozy holder on this GPU (reaping dead rows first).
    pub fn peer_holders(&self, self_row: Row) -> Vec<PeerHolder> {
        self.reap();
        self.page
            .rows
            .iter()
            .enumerate()
            .filter_map(|(index, words)| {
                if index == self_row.0 {
                    return None;
                }
                let pid = words.pid.load(Acquire) as u32;
                if pid == 0 {
                    return None;
                }
                Some(PeerHolder {
                    pid,
                    held: words.held.load(Acquire),
                    idle: words.idle.load(Acquire),
                    running: words.running.load(Acquire) != 0,
                    waiting: self.page.outside_waiting[index].load(Acquire) != 0,
                    started_ns: self.page.row_started_ns[index].load(Acquire),
                })
            })
            .collect()
    }

    /// `CLOCK_MONOTONIC` ns when `row` was claimed (for deterministic wait-cycle tie-breaks; `RB-6`).
    pub fn row_started_ns(&self, row: Row) -> u64 {
        self.page.row_started_ns[row.0].load(Acquire)
    }

    /// Publish or clear that `row` is waiting for `bytes` outside its own reclaim levers so peer
    /// waiters can detect wait cycles immediately (`design/liveness.md` §2 Rule 2, `cr-364`, `RB-6`).
    ///
    /// Uses the dedicated `outside_waiting` word — never overloading `words.want` so routine
    /// `ask()` / `ask_idle_peers()` calls never trigger false wait cycles.
    pub fn set_waiting(&self, row: Row, bytes: u64) {
        self.page.outside_waiting[row.0].store(bytes, Release);
    }

    /// Claim one per-process pending-pin slot on the host ledger page (`RS-10`), independent of
    /// donor rows. Idempotent per `Table`.
    pub fn claim_pin_slot(&self) -> Option<usize> {
        let existing = self.own_pin_slot.load(Acquire);
        if existing >= 0 {
            return Some(existing as usize);
        }
        (0..ROWS)
            .find(|&index| self.lock(PIN_LOCK_BASE + index))
            .map(|index| {
                let slot = &self.page.pin_slots[index];
                slot.bytes.store(0, Release);
                slot.pid.store(u64::from(std::process::id()), Release);
                self.own_pin_slot.store(index as isize, Release);
                index
            })
    }

    /// Reap pending-pin slots whose owning processes exited or crashed (`RS-10`).
    pub fn reap_pending_pins(&self) {
        let own = self.own_pin_slot.load(Acquire);
        for (index, slot) in self.page.pin_slots.iter().enumerate() {
            if index as isize != own
                && slot.pid.load(Acquire) != 0
                && !self.held_elsewhere(PIN_LOCK_BASE + index)
                && self.lock(PIN_LOCK_BASE + index)
            {
                slot.bytes.store(0, Release);
                slot.pid.store(0, Release);
                self.unlock(PIN_LOCK_BASE + index);
            }
        }
    }

    /// Total in-flight pinned host-RAM reservation bytes across all live processes (`RS-10`).
    pub fn pending_pin_total(&self) -> u64 {
        self.page
            .pin_slots
            .iter()
            .filter(|slot| slot.pid.load(Acquire) != 0)
            .map(|slot| slot.bytes.load(Acquire))
            .fold(0u64, u64::saturating_add)
    }

    /// Atomically add `bytes` to this process's pending-pin slot (`RS-10`).
    pub fn add_pending_pin(&self, slot: usize, bytes: u64) {
        if slot < ROWS && bytes > 0 {
            self.page.pin_slots[slot].bytes.fetch_add(bytes, AcqRel);
        }
    }

    /// Atomically subtract `bytes` (saturating at 0) from this process's pending-pin slot (`RS-10`).
    pub fn sub_pending_pin(&self, slot: usize, bytes: u64) {
        if slot < ROWS && bytes > 0 {
            let _ = self.page.pin_slots[slot]
                .bytes
                .try_update(AcqRel, Acquire, |cur| Some(cur.saturating_sub(bytes)));
        }
    }

    /// Run `f` under the cross-process OFD write lock on `PIN_MUTEX_BYTE` (`RS-10`).
    pub fn with_pin_reserve_lock<R>(&self, f: impl FnOnce() -> R) -> R {
        struct PinMutexGuard<'a> {
            table: &'a Table,
            locked: bool,
        }
        impl Drop for PinMutexGuard<'_> {
            fn drop(&mut self) {
                if self.locked {
                    self.table.unlock(PIN_MUTEX_BYTE);
                }
            }
        }
        let locked = self.lock_blocking(PIN_MUTEX_BYTE);
        let _guard = PinMutexGuard { table: self, locked };
        f()
    }

    /// Ask every donor to work out its share of `bytes`. The want stays up until cleared.
    pub fn ask(&self, row: Row, bytes: u64) -> u64 {
        self.page.rows[row.0].want.store(bytes, Release);
        let generation = self.page.generation.fetch_add(1, AcqRel) + 1;
        // A row claimed after its pid is read here owes no earlier generation (`claim`).
        for words in self.page.rows.iter().filter(|words| words.pid.load(Acquire) != 0) {
            ring(&words.bell);
        }
        generation
    }

    pub fn stop_asking(&self, row: Row) {
        let row = &self.page.rows[row.0];
        row.want.store(0, Release);
        row.short.store(0, Release);
    }

    /// This row's part of the largest want: idle processes first, oldest use first, then
    /// processes in a request. Every donor sorts the same way, so shares rarely overlap, and
    /// an overlap only over-trims.
    fn share(&self, me: Row) -> u64 {
        let live = || self.page.rows.iter().enumerate().filter(|(_, row)| row.pid.load(Acquire) != 0);
        let mut left = live().map(|(_, row)| row.want.load(Acquire)).max().unwrap_or(0);
        let mut order: Vec<_> = live().map(|(index, row)| (row.running.load(Acquire) != 0, row.last_use.load(Acquire), index)).collect();
        order.sort_unstable();
        for (_, _, index) in order {
            let take = left.min(self.page.rows[index].idle.load(Acquire));
            if index == me.0 { return take; }
            left -= take;
        }
        0
    }

    /// A process's one donor thread. Trims when asked and answers every generation. Between asks it
    /// republishes while in a request, after one or an ask until two looks find its holdings the
    /// same, and while its donor samples; else it waits on its bell. Never returns.
    pub fn serve(&self, row: Row, donor: &mut impl Donor) {
        let words = &self.page.rows[row.0];
        let mut answered = words.answered.load(Acquire);
        let mut sample = Some(Instant::now());
        // The holdings at the last look out of any request.
        let mut last = None;
        loop {
            // Read before the generation: an ask bumps it, then rings.
            let bell = words.bell.load(Acquire);
            let generation = self.page.generation.load(Acquire);
            if generation != answered {
                self.reap();
                let (held, idle) = donor.holdings();
                self.publish(row, held, idle);
                let share = self.share(row);
                let released = if share == 0 { 0 } else { donor.trim(share) };
                let (held, idle) = donor.holdings();
                self.publish(row, held, idle);
                let words = &self.page.rows[row.0];
                words.donated.fetch_add(released, AcqRel);
                words.answered.store(generation, Release);
                if released != 0 { self.page.released.fetch_add(released, AcqRel); }
                self.changed();
                answered = generation;
                sample.get_or_insert_with(|| Instant::now() + CADENCE);
                continue;
            }
            let now = Instant::now();
            let running = self.running(row);
            if running && sample.is_none() {
                sample = Some(now);
            }
            match sample {
                Some(at) if now >= at => {
                    let holdings = donor.holdings();
                    self.publish(row, holdings.0, holdings.1);
                    let still = if running { last = None; false } else { last.replace(holdings) == Some(holdings) };
                    sample = match donor.tick(self, row, holdings.1) {
                        Look::Short => Some(now + TICK),
                        Look::Nothing if still => None,
                        Look::Sample | Look::Nothing => Some(now + CADENCE),
                    };
                }
                _ => wait(&words.bell, bell, sample.map(|at| at - now)),
            }
        }
    }

    /// The allocating thread, holding no lock: ask and wait until memory comes back or nothing
    /// more can. `deadline` bounds waiting on peers that stopped answering. Each `Retry` is real
    /// progress, so a caller may give the next call a fresh deadline.
    pub fn recover(&self, row: Row, bytes: u64, deadline: Instant) -> Recovery {
        let result = self.recover_inner(row, bytes, deadline);
        self.stop_asking(row);
        result
    }

    fn recover_inner(&self, row: Row, bytes: u64, mut deadline: Instant) -> Recovery {
        let page = &*self.page;
        let before = page.released.load(Acquire);
        let bytes = bytes.max(SMALLEST_ASK);
        let peer_patience = deadline.saturating_duration_since(Instant::now());
        let mut generation = self.ask(row, bytes);
        let mut supervisor = false;
        let mut idle = u64::MAX;
        let mut prev_peer_held = self.held_elsewhere_bytes(row);
        loop {
            let seen = page.answers.load(Acquire);
            self.reap();
            if page.released.load(Acquire) != before { return Recovery::Retry; }
            let now = Instant::now();
            // Cr-364: while a peer's published `held` bytes are actively falling (e.g. moving an
            // 8 GB sidecar to host RAM over PCIe), keep waiting rather than escalating to `end_idle`.
            let current_peer_held = self.held_elsewhere_bytes(row);
            if current_peer_held < prev_peer_held {
                prev_peer_held = current_peer_held;
                deadline = now + peer_patience;
            }
            if supervisor {
                // Another thread of this process finishing its own recovery clears the row's word.
                let short = &page.rows[row.0].short;
                let _ = short.compare_exchange(0, before + 1, AcqRel, Acquire);
                // Cr-364: judge supervisor liveness by its OFD lock byte 0 (`held_elsewhere(0)`),
                // never a magic 30 s `SUPERVISOR_ANSWER` clock. Standalone processes with no
                // supervisor return `Recovery::Final` immediately instead of paying 30 s.
                if short.load(Acquire) == REFUSED || !self.held_elsewhere(0) {
                    return Recovery::Final;
                }
            } else {
                let live = || page.rows.iter().enumerate().filter(|(_, words)| words.pid.load(Acquire) != 0);
                let answered = live().all(|(_, words)| words.answered.load(Acquire) >= generation);
                let peers = || live().filter(|(index, _)| *index != row.0);
                let left = peers().map(|(_, words)| words.idle.load(Acquire)).sum::<u64>();
                let finishing = peers().any(|(_, words)| words.running.load(Acquire) != 0 && words.idle.load(Acquire) != 0);
                if answered && now < deadline && left != 0 && (finishing || left != idle) {
                    // A running peer may be finishing a stream. An idle one that answered with the same
                    // figure twice has nothing more to give, however long this asks.
                    idle = left;
                    wait(&page.answers, seen, Some(TICK));
                    generation = self.ask(row, bytes);
                    continue;
                }
                if answered || now >= deadline {
                    if !self.held_elsewhere(0) { return Recovery::Final; }
                    page.rows[row.0].short.store(before + 1, Release);
                    self.changed();
                    supervisor = true;
                    continue;
                }
            }
            let limit = if supervisor { TICK } else { TICK.min(deadline.saturating_duration_since(now)) };
            wait(&page.answers, seen, Some(limit));
        }
    }

    /// Another process is in a request.
    pub fn peers_running(&self, row: Row) -> bool {
        self.page.rows.iter().enumerate().any(|(index, words)| index != row.0 && words.pid.load(Acquire) != 0
            && words.running.load(Acquire) != 0)
    }

    /// Another process holds idle memory and is in no request: nothing is about to use it.
    pub fn peers_idle(&self, row: Row) -> bool {
        self.page.rows.iter().enumerate().any(|(index, words)| index != row.0 && words.pid.load(Acquire) != 0
            && words.running.load(Acquire) == 0 && words.idle.load(Acquire) != 0)
    }

    /// Before this process evicts its own weights: one ask, and whether memory came back. Nothing
    /// final hangs on it, so no re-asking and no supervisor. Keeps waiting while peers' published
    /// `held` bytes are actively falling (cr-364).
    pub fn ask_idle_peers(&self, row: Row, bytes: u64, mut deadline: Instant) -> bool {
        let before = self.page.released.load(Acquire);
        let peer_patience = deadline.saturating_duration_since(Instant::now());
        let mut prev_peer_held = self.held_elsewhere_bytes(row);
        let generation = self.ask(row, bytes.max(SMALLEST_ASK));
        let gave = loop {
            let seen = self.page.answers.load(Acquire);
            self.reap();
            if self.page.released.load(Acquire) != before { break true; }
            let live = |words: &Words| words.pid.load(Acquire) != 0;
            let now = Instant::now();
            let current_peer_held = self.held_elsewhere_bytes(row);
            if current_peer_held < prev_peer_held {
                prev_peer_held = current_peer_held;
                deadline = now + peer_patience;
            }
            if now >= deadline || self.page.rows.iter().all(|words| !live(words) || words.answered.load(Acquire) >= generation) {
                break false;
            }
            wait(&self.page.answers, seen, Some(TICK.min(deadline - now)));
        };
        self.stop_asking(row);
        gave
    }

    /// Engine's ask for a process in no row (an executor older than the ledger) about to use this
    /// GPU: every donor gives back all it holds idle. A borrowed row, which answers other asks with
    /// nothing meanwhile, waits until each donor has answered or `deadline`. Needs its own `Table`:
    /// the supervisor's would reap the row. The bytes given back; None with no free row.
    pub fn ask_all_idle(&self, deadline: Instant) -> Option<u64> {
        let row = self.claim()?;
        let before = self.page.released.load(Acquire);
        let generation = self.ask(row, u64::MAX);
        loop {
            let seen = self.page.answers.load(Acquire);
            self.reap();
            self.page.rows[row.0].answered.store(self.page.generation.load(Acquire), Release);
            let now = Instant::now();
            let waiting = self.page.rows.iter().any(|words| words.pid.load(Acquire) != 0 && words.answered.load(Acquire) < generation);
            if !waiting || now >= deadline { break; }
            wait(&self.page.answers, seen, Some(TICK.min(deadline - now)));
        }
        let given = self.page.released.load(Acquire) - before;
        self.leave(row);
        Some(given)
    }

    /// Wakes a sleeping supervisor (`supervise_until`) so it observes a stop flag immediately.
    pub fn wake_supervisor(&self) {
        self.changed();
    }

    /// Engine's side, for this GPU. While the table's supervisor byte is held, an asker that
    /// peers could not help waits for `end_idle`: it ends an idle process, or says there is none.
    /// Only an exit returns a CUDA context. `end_idle` returns None when the service is gone.
    /// An asker's own process is never the one ended: its exit can't give it room. It wakes for
    /// an ask (`changed`) and an exit its service reports (`exited`); a row whose process died
    /// unreported is reaped by the next of them.
    pub fn supervise(&self, end_idle: impl FnMut(&[u32]) -> Option<bool>) {
        self.supervise_until(&AtomicBool::new(false), end_idle);
    }

    /// Like [`Table::supervise`], but returns cleanly and releases the supervisor lock byte once
    /// `stop` becomes `true` (paired with [`Table::wake_supervisor`]).
    pub fn supervise_until(&self, stop: &AtomicBool, mut end_idle: impl FnMut(&[u32]) -> Option<bool>) {
        if !self.lock(0) { return; } // Another engine on this GPU has it.
        struct SupervisorLock<'a>(&'a Table);
        impl Drop for SupervisorLock<'_> {
            fn drop(&mut self) {
                self.0.unlock(0);
            }
        }
        let _supervisor = SupervisorLock(self);
        loop {
            let seen = self.page.answers.load(Acquire);
            if stop.load(Acquire) {
                return;
            }
            self.reap();
            let released = self.page.released.load(Acquire);
            let is_short = |row: &&Words| row.pid.load(Acquire) != 0 && row.short.load(Acquire) == released + 1;
            let askers: Vec<u32> = self.page.rows.iter().filter(is_short).map(|row| row.pid.load(Acquire) as u32).collect();
            if !askers.is_empty() {
                match end_idle(&askers) {
                    Some(true) => {
                        self.reap();
                        self.release(1);
                    }
                    Some(false) => {
                        for row in self.page.rows.iter().filter(is_short) {
                            let _ = row.short.compare_exchange(released + 1, REFUSED, AcqRel, Acquire);
                        }
                        self.changed();
                    }
                    None => return,
                }
                continue;
            }
            wait(&self.page.answers, seen, None);
        }
    }
}

fn now_ns() -> u64 {
    let mut time = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: valid output; CLOCK_MONOTONIC is shared by every process of one boot.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut time) };
    time.tv_sec as u64 * 1_000_000_000 + time.tv_nsec as u64
}

// Futex words are the low half of a little-endian u64.
const _: () = assert!(cfg!(target_endian = "little"), "futex wait assumes little-endian u64");
fn wait(word: &AtomicU64, seen: u64, timeout: Option<Duration>) {
    let time = timeout.map(|timeout| libc::timespec { tv_sec: timeout.as_secs() as i64, tv_nsec: i64::from(timeout.subsec_nanos()) });
    let time = time.as_ref().map_or(std::ptr::null(), |time| time as *const libc::timespec);
    // SAFETY: a live, aligned shared word, and a timeout or none. The kernel compares and sleeps atomically; any return is fine.
    unsafe { libc::syscall(libc::SYS_futex, word.as_ptr().cast::<u32>(), libc::FUTEX_WAIT, seen as u32, time, 0usize, 0u32) };
}

fn ring(bell: &AtomicU64) {
    bell.fetch_add(1, AcqRel);
    wake(bell);
}

fn wake(word: &AtomicU64) {
    // SAFETY: a live, aligned shared word.
    unsafe { libc::syscall(libc::SYS_futex, word.as_ptr().cast::<u32>(), libc::FUTEX_WAKE, i32::MAX, 0usize, 0usize, 0u32) };
}

// A forked child must not keep a parent's locks alive past its death: it closes the copies,
// which never unlocks the parent's. `exec` is covered by O_CLOEXEC.
// Stored as a growable singly-linked list of 64-fd chunks so there is no silent 64-fd cap, while
// remaining allocation-free and async-signal-safe to traverse in `fork_child`.
struct FdChunk {
    fds: [AtomicI32; 64],
    next: AtomicPtr<FdChunk>,
}

impl FdChunk {
    const fn empty() -> Self {
        Self {
            fds: [const { AtomicI32::new(-1) }; 64],
            next: AtomicPtr::new(std::ptr::null_mut()),
        }
    }
}

static FIRST_FDS: FdChunk = FdChunk::empty();
static OPENING: AtomicBool = AtomicBool::new(false);
static FORK_GEN: AtomicU64 = AtomicU64::new(0);

fn hold_descriptors() {
    while OPENING.swap(true, Acquire) { std::hint::spin_loop(); }
}
fn release_descriptors() {
    OPENING.store(false, Release);
}

fn find_free_slot_locked() -> Option<&'static AtomicI32> {
    let mut current: *const FdChunk = &FIRST_FDS;
    while !current.is_null() {
        // SAFETY: `FIRST_FDS` is `'static` and heap chunks are appended once and never freed.
        let chunk = unsafe { &*current };
        if let Some(slot) = chunk.fds.iter().find(|slot| slot.load(Relaxed) < 0) {
            return Some(slot);
        }
        current = chunk.next.load(Acquire);
    }
    None
}

fn append_chunk_locked(new_chunk: *mut FdChunk) {
    let mut current: *const FdChunk = &FIRST_FDS;
    loop {
        // SAFETY: `FIRST_FDS` is `'static` and heap chunks are appended once and never freed.
        let chunk = unsafe { &*current };
        let next = chunk.next.load(Acquire);
        if next.is_null() {
            chunk.next.store(new_chunk, Release);
            return;
        }
        current = next;
    }
}

fn register_descriptor_if_same_gen(fd: RawFd, expected_gen: u64) -> bool {
    hold_descriptors();
    if FORK_GEN.load(Acquire) != expected_gen {
        release_descriptors();
        return false;
    }
    if let Some(slot) = find_free_slot_locked() {
        slot.store(fd, Relaxed);
        release_descriptors();
        return true;
    }
    release_descriptors();
    // Allocate a new chunk outside the spinlock so `fork_prepare` never contends on the allocator.
    let new_chunk = Box::into_raw(Box::new(FdChunk::empty()));
    hold_descriptors();
    append_chunk_locked(new_chunk);
    if FORK_GEN.load(Acquire) != expected_gen {
        release_descriptors();
        return false;
    }
    // SAFETY: `new_chunk` was just allocated and linked; slot 0 is unused while we hold the lock.
    unsafe { &*new_chunk }.fds[0].store(fd, Relaxed);
    release_descriptors();
    true
}

fn unregister_descriptor_locked(fd: RawFd) {
    let mut current: *const FdChunk = &FIRST_FDS;
    while !current.is_null() {
        // SAFETY: `FIRST_FDS` is `'static` and heap chunks are appended once and never freed.
        let chunk = unsafe { &*current };
        for slot in &chunk.fds {
            if slot.compare_exchange(fd, -1, Relaxed, Relaxed).is_ok() {
                return;
            }
        }
        current = chunk.next.load(Acquire);
    }
}

extern "C" fn fork_prepare() { hold_descriptors(); }
extern "C" fn fork_parent() {
    FORK_GEN.fetch_add(1, Release);
    release_descriptors();
}
extern "C" fn fork_child() {
    let mut current: *const FdChunk = &FIRST_FDS;
    while !current.is_null() {
        // SAFETY: `FIRST_FDS` is `'static` and heap chunks are appended once and never freed;
        // `fork_prepare` serialized writers before `fork()`.
        let chunk = unsafe { &*current };
        for slot in &chunk.fds {
            let fd = slot.swap(-1, Relaxed);
            // SAFETY: an inherited table descriptor, closed once in the child.
            if fd >= 0 { unsafe { libc::close(fd) }; }
        }
        current = chunk.next.load(Acquire);
    }
    release_descriptors();
}

fn arm_fork_hooks() {
    static ARMED: Once = Once::new();
    // SAFETY: the handlers only touch atomics and close descriptors. A registration failure
    // (ENOMEM) costs only that a forked child can delay a dead parent's row being freed.
    ARMED.call_once(|| { unsafe { libc::pthread_atfork(Some(fork_prepare), Some(fork_parent), Some(fork_child)) }; });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_uuid_accepts_gpu_and_mig() {
        let gpu = parse_uuid("GPU-01234567-89ab-cdef-0123-456789abcdef").unwrap();
        assert_eq!(gpu, [0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef]);

        let mig = parse_uuid("MIG-fedcba98-7654-3210-fedc-ba9876543210").unwrap();
        assert_eq!(mig, [0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10, 0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10]);
    }

    #[test]
    fn parse_uuid_rejects_invalid_inputs() {
        assert_eq!(parse_uuid("CPU-01234567-89ab-cdef-0123-456789abcdef"), None);
        assert_eq!(parse_uuid("GPU-short"), None);
        assert_eq!(parse_uuid("GPU-zzzzzzzz-89ab-cdef-0123-456789abcdef"), None);
        assert_eq!(parse_uuid("no-prefix"), None);
    }

    #[test]
    fn page_fits_single_os_page() {
        assert!(size_of::<Page>() <= PAGE);
    }

    fn dummy_table(fd: RawFd) -> Table {
        // SAFETY: anonymous private zero-filled mapping of length `PAGE`, unmapped cleanly by `MappedPage::drop`.
        let mapping = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                PAGE,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(mapping, libc::MAP_FAILED, "anonymous mmap for dummy_table failed");
        let page = MappedPage(std::ptr::NonNull::new(mapping.cast::<Page>()).expect("non-null mmap"));
        Table {
            page,
            fd,
            pid: std::process::id(),
            own: AtomicIsize::new(-1),
            own_pin_slot: AtomicIsize::new(-1),
        }
    }

    fn temp_test_dir(name: &str) -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Relaxed);
        let dir = std::env::temp_dir().join(format!("varena-ledger-test-{name}-{}-{id}", std::process::id()));
        fs::create_dir_all(&dir).expect("create test dir");
        dir
    }

    #[test]
    fn held_elsewhere_fails_closed_on_fcntl_error() {
        // Invalid fd triggers EBADF in fcntl(F_OFD_GETLK): must count as held, never bury on doubt.
        let table = dummy_table(-1);
        assert!(table.held_elsewhere(1));
    }

    #[test]
    fn held_elsewhere_reflects_ofd_lock_state() {
        let dir = temp_test_dir("ofd-lock");
        let path = dir.join("lockfile");
        let f1 = OpenOptions::new().read(true).write(true).create(true).truncate(false).open(&path).expect("open f1");
        f1.set_len(PAGE as u64).expect("set_len");
        let f2 = OpenOptions::new().read(true).write(true).open(&path).expect("open f2");

        let t1 = dummy_table(f1.into_raw_fd());
        let t2 = dummy_table(f2.into_raw_fd());

        assert!(!t1.held_elsewhere(1), "unlocked byte must not report held");
        assert!(t2.lock(1), "second description should acquire OFD lock");
        assert!(t1.held_elsewhere(1), "first description must observe lock held by second");
        assert!(!t2.held_elsewhere(1), "lock owner's own description does not conflict with itself");
        t2.unlock(1);
        assert!(!t1.held_elsewhere(1), "unlocked byte must clear after unlock");

        drop(t2);
        drop(t1);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn staged_path_is_unique_across_calls() {
        let base = PathBuf::from("/var/tmp/out-of-books-00112233445566778899aabbccddeeff-0000000000000001");
        let a = staged_path(&base);
        let b = staged_path(&base);
        assert_ne!(a, b);
        assert!(a.to_string_lossy().contains(&std::process::id().to_string()));
        assert!(b.to_string_lossy().contains(&std::process::id().to_string()));
    }

    #[test]
    fn learn_concurrent_threads_no_collision() {
        let dir = temp_test_dir("learn-concurrent");
        let uuid = [0xab; 16];
        let key = 42u64;
        let threads = 8usize;
        let iters = 40u64;
        std::thread::scope(|scope| {
            for t in 0..threads {
                let dir = &dir;
                scope.spawn(move || {
                    for i in 1..=iters {
                        let value = (t as u64) * 1000 + i;
                        learn_in(dir, "out-of-books", &uuid, key, value)
                            .expect("concurrent learn_in must not collide on temp file");
                    }
                });
            }
        });
        let final_val = learned_in(&dir, "out-of-books", &uuid, key).expect("learned value readable");
        assert!(final_val >= 1);
        let leftover: Vec<_> = fs::read_dir(&dir)
            .expect("read test dir")
            .filter_map(|entry| entry.ok())
            .filter(|entry| entry.path().extension().is_some())
            .collect();
        assert!(leftover.is_empty(), "no staged temp files should remain: {leftover:?}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_uuid_valid_and_invalid() {
        let parsed = parse_uuid("GPU-01234567-89ab-cdef-0123-456789abcdef").expect("valid GPU uuid");
        assert_eq!(parsed, [0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef]);
        assert!(parse_uuid("MIG-01234567-89ab-cdef-0123-456789abcdef").is_some());
        assert!(parse_uuid("CPU-01234567-89ab-cdef-0123-456789abcdef").is_none());
        assert!(parse_uuid("GPU-short").is_none());
    }

    #[test]
    fn post_fork_table_skips_close_and_lock_ops_for_foreign_pid() {
        let mut fds = [-1i32; 2];
        // SAFETY: valid 2-element fd array for pipe().
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
        let read_fd = fds[0];
        let write_fd = fds[1];

        // Construct a Table whose recorded PID differs from the current process (simulating a
        // forked child whose `fork_child` closed the inherited fd and another open() reused it).
        let mut inherited = dummy_table(read_fd);
        inherited.pid = std::process::id().wrapping_add(1);

        // Lock operations must refuse to touch the unrelated reused fd (and fail closed on held_elsewhere).
        assert!(!inherited.lock(1));
        assert!(inherited.held_elsewhere(1));

        // Dropping the inherited Table MUST NOT close `read_fd`.
        drop(inherited);

        // SAFETY: `read_fd` must still be an open valid descriptor.
        assert_ne!(unsafe { libc::fcntl(read_fd, libc::F_GETFD) }, -1, "Table::drop closed reused fd after fork");
        // SAFETY: clean up our test pipe descriptors.
        unsafe {
            libc::close(read_fd);
            libc::close(write_fd);
        }
    }

    #[test]
    fn fd_registry_grows_past_64_entries_and_unregisters_cleanly() {
        let base_fd = 100_000i32;
        let count = 80usize;
        let fork_gen = FORK_GEN.load(Acquire);
        for i in 0..count {
            assert!(register_descriptor_if_same_gen(base_fd + i as i32, fork_gen));
        }

        // Verify all 80 fds are present in the chunk chain (proving growth beyond the initial 64-slot chunk).
        hold_descriptors();
        let mut found = 0usize;
        let mut cur: *const FdChunk = &FIRST_FDS;
        while !cur.is_null() {
            // SAFETY: static/leaked chunk chain protected by `hold_descriptors`.
            let chunk = unsafe { &*cur };
            for slot in &chunk.fds {
                let v = slot.load(Relaxed);
                if v >= base_fd && v < base_fd + count as i32 {
                    found += 1;
                }
            }
            cur = chunk.next.load(Acquire);
        }
        assert_eq!(found, count);

        for i in 0..count {
            unregister_descriptor_locked(base_fd + i as i32);
        }
        release_descriptors();

        // Stale fork generation must reject registration so caller closes & retries open().
        assert!(!register_descriptor_if_same_gen(base_fd + 999, fork_gen.wrapping_add(1)));
    }
}
