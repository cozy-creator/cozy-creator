//! Live host memory: what this process can still allocate before its tightest limit. Read on
//! every decision, never cached: a budget fixed at boot describes a machine nobody else is on.
//! Linux ports Runtime `proctree.host_memory` (cgroup v1 and v2, every parent, and
//! `MemAvailable`); macOS reads the VM statistics, Windows the global memory status.
use std::io;

#[cfg_attr(target_os = "linux", path = "host_memory_linux.rs")]
#[cfg_attr(target_os = "macos", path = "host_memory_macos.rs")]
#[cfg_attr(windows, path = "host_memory_windows.rs")]
mod sys;

#[cfg(all(target_os = "linux", feature = "seams-core"))]
pub(crate) use sys::{cgroups, events, number};

/// The memory this process can still allocate now, and the figures that bound it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "seams-core", derive(serde::Serialize))]
pub struct HostMemory {
    /// Bytes left before the tightest limit on this process's cgroup path, or the host's
    /// available memory when that is tighter. -1: unreadable (never 0).
    pub available: i64,
    /// Shared memory (memfd/tmpfs) charged where that limit is: host pages and sealed layouts.
    /// 0 where weights are never held in shared memory (macOS, Windows).
    pub shmem: i64,
    /// The host's available memory (`MemAvailable` on Linux), for the record; -1 when unreadable.
    pub mem_available: i64,
    /// The limit `available` is measured against: the tightest cgroup's, else physical memory.
    pub bound: i64,
    /// Clean active page cache charged where that limit is, left out of `available`: the kernel
    /// takes it back under pressure once it has aged it. 0 where `available` is the host's own.
    pub active: i64,
    /// All that limit charges, page cache included (the host's: `MemTotal − MemFree`).
    pub charged: i64,
}

impl HostMemory {
    /// `available`, with the clean active cache counted in, as `MemAvailable` counts the host's: a checkpoint read twice fills a container with active pages, and nothing is short (cr-514).
    pub fn room(&self) -> i64 {
        if self.available < 0 {
            return -1;
        }
        let room = self.available + self.active;
        if self.mem_available < 0 { room } else { room.min(self.mem_available) }
    }
}

/// Physical memory; -1 when unreadable.
pub fn total() -> i64 {
    sys::total()
}

/// The computer the machine runs on: physical memory, or less where a limit above the machine's
/// own cgroups is (a container's, a unit's `MemoryMax`); never the limit the machine sets itself.
pub fn computer() -> Option<u64> {
    if let Some(ram) = pretended() {
        return Some(ram);
    }
    #[cfg(target_os = "linux")]
    return sys::computer();
    #[cfg(not(target_os = "linux"))]
    u64::try_from(total()).ok().filter(|&n| n > 0)
}

/// What the computer has available outside the machine's own cgroups: `MemAvailable`, or less
/// where a limit above them has less room (Linux); elsewhere the live budget. -1 when unreadable.
pub fn available_outside() -> i64 {
    #[cfg(target_os = "linux")]
    return sys::available_outside();
    #[cfg(not(target_os = "linux"))]
    read().available
}

/// (swap, the part free); 0 where unreadable.
pub fn swap() -> (u64, u64) {
    sys::swap()
}

/// Where this process's memory can go beside RAM, by what its cgroups and the host allow now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Swap {
    /// Nowhere: its cgroups allow no swap (v2), or the host has none.
    Off,
    /// Compressed, in RAM.
    Zram,
    /// To a disk.
    Disk,
    Unknown,
}

pub fn swaps_to() -> Swap {
    #[cfg(target_os = "linux")]
    return sys::swaps_to();
    #[cfg(not(target_os = "linux"))]
    Swap::Unknown
}

/// The host stalling on memory now: PSI's `some avg10` above this (a tenth of the last 10 s with a
/// task waiting on memory). Paul's laptop, swap full all day on 11-06, sampled at most 3.7.
pub const STALLED: f32 = 10.0;

/// How much this process waits on memory: PSI `some avg10`, percent, the most of the system's
/// and of each limited cgroup v2 on its path (a limit stalls only what is under it). Limit events
/// are no measure: page cache filling a limit counts one per reclaim. 0 where unreadable.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "seams-core", derive(serde::Serialize))]
pub struct Stall {
    pub some_avg10: f32,
}

impl Stall {
    pub fn pressed(&self) -> bool {
        self.some_avg10 > STALLED
    }
}

pub fn stall() -> Stall {
    sys::stall()
}

/// The most this process's memory can reach: physical memory, or less where a limit on it is
/// (Linux: the tightest cgroup on its path, `memory.max` and a set `memory.high`, v1's
/// `memory.limit_in_bytes`). What is sized to the host (a host table, the RAM a policy may swap
/// to) is sized from this, never from physical memory: past it the kernel kills. None when
/// unreadable.
pub fn limit() -> Option<u64> {
    if let Some(ram) = pretended() {
        return Some(ram);
    }
    let physical = u64::try_from(total()).ok().filter(|&n| n > 0);
    physical.into_iter().chain(sys::limit()).min()
}

/// The live budget: the tightest of the host's available memory and, on Linux, every cgroup
/// on this process's path.
pub fn read() -> HostMemory {
    let mut now = sys::read();
    if let Some(ram) = pretended() {
        // What the program holds that takes up the rest isn't this computer's.
        now.charged = (now.charged - (now.bound - ram as i64)).max(0);
        now.bound = ram as i64;
    }
    now
}

/// THROWAWAY, for measuring in a container: the RAM of the computer that it's taken for, in bytes, from a file. Another program holds the rest.
fn pretended() -> Option<u64> {
    std::fs::read_to_string("/tmp/cozy-computer").ok()?.trim().parse().ok()
}


/// One process's resident and proportional set sizes: Linux's PSS counts a shared sealed layout
/// once across every process that maps it; macOS gives its physical footprint and Windows its
/// private commit there, with no shared part.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "seams-core", derive(serde::Serialize))]
pub struct ProcessMemory {
    pub rss: u64,
    pub pss: u64,
    pub pss_shmem: u64,
}

/// Reads `pid`'s [`ProcessMemory`] now.
pub fn process(pid: u32) -> io::Result<ProcessMemory> {
    sys::process(pid)
}

/// One process's resident bytes now that are in no file. Linux and Windows; elsewhere `Unsupported`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Resident {
    pub anon: u64,
}

/// Reads `pid`'s [`Resident`] now.
pub fn resident(pid: u32) -> io::Result<Resident> {
    sys::resident(pid)
}
