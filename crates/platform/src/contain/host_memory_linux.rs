//! Linux: `/proc/meminfo`, every cgroup on this process's path, and `smaps_rollup`.
use super::{HostMemory, ProcessMemory, Swap};
use std::{
    fs,
    io::{self, BufRead},
    path::{Path, PathBuf},
};

/// The host's `MemTotal`; -1 when unreadable.
pub(super) fn total() -> i64 {
    meminfo("MemTotal")
}

pub(crate) fn meminfo(field: &str) -> i64 {
    let Ok(file) = fs::File::open("/proc/meminfo") else {
        return -1;
    };
    for line in io::BufReader::new(file).lines().map_while(Result::ok) {
        if let Some(rest) = line.strip_prefix(field).and_then(|r| r.strip_prefix(':')) {
            return rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse::<i64>().ok())
                .map_or(-1, |kib| kib * 1024);
        }
    }
    -1
}

struct MemInfo {
    mem_total: i64,
    mem_free: i64,
    mem_available: i64,
    shmem: i64,
    swap_total: i64,
    swap_free: i64,
}

fn parse_meminfo(text: &str) -> MemInfo {
    let mut info = MemInfo {
        mem_total: -1,
        mem_free: -1,
        mem_available: -1,
        shmem: -1,
        swap_total: -1,
        swap_free: -1,
    };
    for line in text.lines() {
        let Some((key, rest)) = line.split_once(':') else {
            continue;
        };
        let target = match key {
            "MemTotal" => &mut info.mem_total,
            "MemFree" => &mut info.mem_free,
            "MemAvailable" => &mut info.mem_available,
            "Shmem" => &mut info.shmem,
            "SwapTotal" => &mut info.swap_total,
            "SwapFree" => &mut info.swap_free,
            _ => continue,
        };
        if let Some(kib) = rest.split_whitespace().next().and_then(|v| v.parse::<i64>().ok()) {
            *target = kib.saturating_mul(1024);
        }
    }
    info
}

fn read_meminfo() -> MemInfo {
    match fs::read_to_string("/proc/meminfo") {
        Ok(text) => parse_meminfo(&text),
        Err(_) => parse_meminfo(""),
    }
}

/// (`SwapTotal`, `SwapFree`); 0 where unreadable.
pub(super) fn swap() -> (u64, u64) {
    let info = read_meminfo();
    (
        u64::try_from(info.swap_total).unwrap_or(0),
        u64::try_from(info.swap_free).unwrap_or(0),
    )
}

pub(super) fn swaps_to() -> Swap {
    let path = cgroups().map(|(path, _, _)| path).unwrap_or_default();
    let zram = |name: &str| match fs::read_to_string(format!("/sys/block/{name}/backing_dev")) {
        // A kernel that can't put a disk behind it.
        Err(error) if error.kind() == io::ErrorKind::NotFound => Path::new("/sys/block").join(name).exists(),
        disk => disk.is_ok_and(|disk| disk.trim() == "none"),
    };
    swaps_by(&path, fs::read_to_string("/proc/swaps"), rustix::system::sysinfo().totalswap != 0, zram)
}

/// With cgroup v1 no limit keeps the host's kernel from swapping a cgroup out when the host itself runs short. `/proc/swaps` may be a
/// container's own, empty though the host `has_any`. `in_ram`: whether the zram device of a name has no disk behind it.
fn swaps_by(path: &[PathBuf], swaps: io::Result<String>, has_any: bool, in_ram: impl Fn(&str) -> bool) -> Swap {
    if path.iter().any(|cgroup| number(&cgroup.join("memory.swap.max")) == Some(0)) {
        return Swap::Off;
    }
    let Ok(swaps) = swaps else { return Swap::Unknown };
    let to: Vec<&str> = swaps.lines().skip(1).filter_map(|line| line.split_whitespace().next()).collect();
    let zram = |to: &&str| to.strip_prefix("/dev/").is_some_and(|name| name.starts_with("zram") && in_ram(name));
    match to.as_slice() {
        [] if has_any => Swap::Unknown,
        [] => Swap::Off,
        to if to.iter().all(zram) => Swap::Zram,
        _ => Swap::Disk,
    }
}

pub(super) fn stall() -> super::Stall {
    let avg10 = |path: &Path| -> Option<f32> {
        let text = fs::read_to_string(path).ok()?;
        let some = text.lines().find(|line| line.starts_with("some "))?;
        some.split_whitespace().find_map(|field| field.strip_prefix("avg10="))?.parse().ok()
    };
    let limited = match cgroups() {
        Some((path, limits, "memory.current")) => path
            .into_iter()
            .filter(|cgroup| tightest(std::slice::from_ref(cgroup), limits).is_some())
            .map(|cgroup| cgroup.join("memory.pressure"))
            .collect(),
        _ => vec![],
    };
    let some_avg10 = std::iter::once(PathBuf::from("/proc/pressure/memory"))
        .chain(limited)
        .filter_map(|path| avg10(&path))
        .fold(0.0, f32::max);
    super::Stall { some_avg10 }
}

/// The sum of `names`' counts in a `memory.events`.
#[cfg(feature = "seams-core")]
pub(crate) fn events(text: &str, names: &[&str]) -> u64 {
    text.lines()
        .filter_map(|line| line.split_once(' '))
        .filter(|(name, _)| names.contains(name))
        .filter_map(|(_, count)| count.trim().parse::<u64>().ok())
        .sum()
}

pub(crate) fn number(path: &Path) -> Option<u64> {
    let text = fs::read_to_string(path).ok()?;
    parse_cgroup_number(&text)
}

fn parse_cgroup_number(text: &str) -> Option<u64> {
    let text = text.trim();
    // cgroup v2 spells "unlimited" `max`; v1 a page-rounded value near LONG_MAX.
    // 0 is a valid explicit limit (and valid memory.current).
    text.parse::<u64>().ok().filter(|&n| n < (1 << 60))
}

/// (reclaimable, active, `shmem`) from a cgroup's `memory.stat`: the page cache the kernel gives
/// back before it OOM-kills is its inactive file pages less those still dirty or under writeback
/// (active ones may not go in time, dirty ones wait on the disk); active is the clean active file
/// pages beside it; v1 states its subtree's under `total_`.
fn stat(cgroup: &Path) -> Option<(u64, u64, u64)> {
    let text = fs::read_to_string(cgroup.join("memory.stat")).ok()?;
    let row = |names: &[&str]| -> u64 {
        let find = |key: &str| {
            text.lines().find_map(|l| {
                l.strip_prefix(key)
                    .and_then(|r| r.strip_prefix(' '))
                    .and_then(|v| v.trim().parse().ok())
            })
        };
        names.iter().find_map(|name| find(&format!("total_{name}")).or_else(|| find(name))).unwrap_or(0)
    };
    let unwritten = row(&["file_dirty", "dirty"]) + row(&["file_writeback", "writeback"]);
    let inactive = row(&["inactive_file"]);
    let active = row(&["active_file"]).saturating_sub(unwritten.saturating_sub(inactive));
    Some((inactive.saturating_sub(unwritten), active, row(&["shmem"])))
}

/// A process's memory cgroup and every parent up to the controller root, innermost first, with
/// the limit files and the usage file of its version.
pub(crate) type Cgroups = (Vec<PathBuf>, &'static [&'static str], &'static str);

/// This process's [`Cgroups`].
pub(crate) fn cgroups() -> Option<Cgroups> {
    let memberships = fs::read_to_string("/proc/self/cgroup").ok()?;
    cgroups_in(Path::new("/sys/fs/cgroup"), &memberships, || fs::read_to_string("/proc/self/mountinfo").ok())
}

/// The [`Cgroups`] of `memberships` (a `/proc/<pid>/cgroup`) under the cgroup mount `root`;
/// v1's memory controller is found in `mounts` (a `/proc/<pid>/mountinfo`).
fn cgroups_in(root: &Path, memberships: &str, mounts: impl FnOnce() -> Option<String>) -> Option<Cgroups> {
    let (leaf, top, limits, usage): (PathBuf, PathBuf, &[&str], &str) =
        if root.join("cgroup.controllers").is_file() {
            let relative = memberships.lines().find_map(|l| l.strip_prefix("0::"))?;
            (
                root.join(relative.trim_start_matches('/')),
                root.to_path_buf(),
                &["memory.high", "memory.max"],
                "memory.current",
            )
        } else {
            let relative = memberships.lines().find_map(|l| {
                let mut fields = l.splitn(3, ':');
                let (_, names, path) = (fields.next()?, fields.next()?, fields.next()?);
                names.split(',').any(|n| n == "memory").then_some(path)
            })?;
            // The memory controller's mount: its root (mountinfo field 4) is the part of the
            // membership path the mount hides (a container sees its own cgroup at the mount).
            let mounts = mounts()?;
            let (mount_root, point) = mounts.lines().find_map(|l| {
                let fields: Vec<&str> = l.split(' ').collect();
                let dash = fields.iter().position(|f| *f == "-")?;
                (fields.get(dash + 1) == Some(&"cgroup")
                    && fields.get(dash + 3)?.split(',').any(|o| o == "memory"))
                .then(|| (fields[3].to_string(), PathBuf::from(fields[4])))
            })?;
            let inside = relative
                .strip_prefix(mount_root.trim_end_matches('/'))
                .unwrap_or(relative);
            (
                point.join(inside.trim_start_matches('/')),
                point,
                &["memory.limit_in_bytes"],
                "memory.usage_in_bytes",
            )
        };
    let mut path = Vec::new();
    let mut at = Some(leaf.as_path());
    while let Some(cgroup) = at {
        path.push(cgroup.to_path_buf());
        if cgroup == top {
            break;
        }
        at = cgroup.parent().filter(|p| p.starts_with(&top));
    }
    Some((path, limits, usage))
}

/// The tightest limit set on any cgroup of `path`: None where none is.
fn tightest(path: &[PathBuf], limits: &[&str]) -> Option<u64> {
    path.iter().flat_map(|cgroup| limits.iter().filter_map(|name| number(&cgroup.join(name)))).min()
}

/// The tightest cgroup limit on this process's path.
pub(super) fn limit() -> Option<u64> {
    cgroups().and_then(|(path, limits, _)| tightest(&path, limits))
}

/// The live budget: the tightest of every cgroup on this process's path (each `memory.high`
/// and `memory.max`, less what that cgroup uses and cannot give back; inactive page cache is
/// reclaimable; a missing limit file is no limit, and a limit whose use is unreadable is all
/// room) and the host's `MemAvailable`.
pub(super) fn read() -> HostMemory {
    let info = read_meminfo();
    let mem_available = info.mem_available;
    let charged = if info.mem_total >= 0 && info.mem_free >= 0 {
        info.mem_total.saturating_sub(info.mem_free).max(0)
    } else {
        0
    };
    let mut best = HostMemory {
        available: mem_available,
        shmem: info.shmem.max(0),
        mem_available,
        bound: info.mem_total,
        active: 0,
        charged,
    };
    let Some((path, limits, usage)) = cgroups() else {
        return best;
    };
    for cgroup in path {
        let Some(bound) = tightest(std::slice::from_ref(&cgroup), limits) else {
            continue;
        };
        let used = number(&cgroup.join(usage)).unwrap_or(0);
        let (cache, active, shmem) = stat(&cgroup).unwrap_or((0, 0, 0));
        let room = bound.saturating_sub(used.saturating_sub(cache)) as i64;
        if best.available < 0 || room < best.available {
            best = HostMemory {
                available: room,
                shmem: shmem as i64,
                mem_available,
                bound: bound as i64,
                active: active as i64,
                charged: used as i64,
            };
        }
    }
    best
}

/// A cgroup of a machine's own containment (`cozy-<namespace>`, `cozy-executor-…`) or below one:
/// its limits are the machine's, never the computer's.
fn ours(cgroup: &Path) -> bool {
    cgroup.components().any(|c| {
        let name = c.as_os_str().to_string_lossy();
        name.starts_with("cozy-executor-")
            || name.strip_prefix("cozy-").is_some_and(|ns| ns.len() == 16 && ns.bytes().all(|b| b.is_ascii_hexdigit()))
    })
}

/// The computer this machine runs on: physical memory, or less where a limit above the machine's
/// own cgroups is (a container, a unit's `MemoryMax`). None when unreadable.
pub(crate) fn computer() -> Option<u64> {
    let physical = u64::try_from(total()).ok().filter(|&n| n > 0);
    let limits = cgroups().and_then(|(path, limits, _)| {
        let theirs: Vec<PathBuf> = path.into_iter().filter(|cgroup| !ours(cgroup)).collect();
        tightest(&theirs, limits)
    });
    physical.into_iter().chain(limits).min()
}

/// What the computer has available outside this machine's own cgroups: `MemAvailable`, or less
/// where a limit above them has less room. -1 when unreadable.
pub(crate) fn available_outside() -> i64 {
    let mut available = meminfo("MemAvailable");
    let Some((path, limits, usage)) = cgroups() else {
        return available;
    };
    for room in path.iter().filter(|cgroup| !ours(cgroup)).filter_map(|cgroup| room(cgroup, limits, usage)) {
        if available < 0 || room < available {
            available = room;
        }
    }
    available
}

/// [`HostMemory::room`] of `cgroup`'s own limit; None without one.
fn room(cgroup: &Path, limits: &[&str], usage: &str) -> Option<i64> {
    let bound = limits.iter().filter_map(|name| number(&cgroup.join(name))).min()?;
    let used = number(&cgroup.join(usage)).unwrap_or(0);
    let (inactive, active, _) = stat(cgroup).unwrap_or((0, 0, 0));
    Some(bound.saturating_sub(used.saturating_sub(inactive.saturating_add(active))) as i64)
}

/// `/proc/<pid>/status`'s `RssAnon` and `RssShmem`. RAM that a process had CUDA lock is in the first, RAM that CUDA gave it
/// locked in the second.
pub(super) fn resident(pid: u32) -> io::Result<super::Resident> {
    let text = fs::read_to_string(format!("/proc/{pid}/status"))?;
    let field = |name: &str| {
        text.lines()
            .find_map(|l| l.strip_prefix(name)?.strip_prefix(':')?.split_whitespace().next()?.parse::<u64>().ok())
            .map(|kib| kib * 1024)
            .ok_or_else(|| io::Error::other(format!("no {name} in /proc/{pid}/status")))
    };
    Ok(super::Resident { anon: field("RssAnon")? + field("RssShmem")? })
}

pub(super) fn process(pid: u32) -> io::Result<ProcessMemory> {
    let text = fs::read_to_string(format!("/proc/{pid}/smaps_rollup"))?;
    let field = |name: &str| {
        text.lines()
            .find_map(|l| {
                l.strip_prefix(name)?
                    .strip_prefix(':')?
                    .split_whitespace()
                    .next()?
                    .parse::<u64>()
                    .ok()
            })
            .map_or(0, |kib| kib * 1024)
    };
    Ok(ProcessMemory {
        rss: field("Rss"),
        pss: field("Pss"),
        pss_shmem: field("Pss_Shmem"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// CUDA locks RAM as shared memory.
    #[test]
    fn a_process_holds_its_shared_memory_too() {
        let held = || resident(std::process::id()).unwrap().anon;
        let before = held();
        let mut shared = crate::shm::SharedSlab::create("held", 64 << 20).unwrap();
        shared.as_mut_slice().fill(1);
        let more = held().saturating_sub(before);
        assert!(more >= 48 << 20, "{more}");
    }

    /// By a rental whose host swaps to a file and whose container may not, and by hosts without such a limit.
    #[test]
    fn what_a_cgroup_and_a_host_allow_says_where_memory_can_go() {
        let dir = tempfile::tempdir().unwrap();
        let (own, top) = (dir.path().join("own"), dir.path().to_path_buf());
        fs::create_dir(&own).unwrap();
        let limit = |max: &str| fs::write(own.join("memory.swap.max"), max).unwrap();
        let swaps = |of: &[&str]| -> io::Result<String> {
            Ok(std::iter::once("Filename Type Size Used Priority".to_owned()).chain(of.iter().map(|at| format!("{at} file 8388604 545612 -2"))).collect::<Vec<_>>().join("\n"))
        };
        let gone = || io::Error::from(io::ErrorKind::NotFound);
        let to = |swaps, has_any, in_ram: &[&str]| swaps_by(&[own.clone(), top.clone()], swaps, has_any, |name| in_ram.contains(&name));
        for unlimited in [None, Some("max\n")] {
            if let Some(max) = unlimited { limit(max); }
            assert_eq!(to(swaps(&["/swap.img"]), true, &[]), Swap::Disk);
            assert_eq!(to(swaps(&["/dev/zram0", "/swap.img"]), true, &["zram0"]), Swap::Disk);
            assert_eq!(to(swaps(&["/dev/zram0", "/dev/zram1"]), true, &["zram0"]), Swap::Disk);
            assert_eq!(to(swaps(&["/dev/zram0", "/dev/zram1"]), true, &["zram0", "zram1"]), Swap::Zram);
            assert_eq!(to(swaps(&[]), false, &[]), Swap::Off);
            assert_eq!(to(swaps(&[]), true, &[]), Swap::Unknown);
            assert_eq!(to(Err(gone()), false, &[]), Swap::Unknown);
        }
        limit("0\n");
        assert_eq!(to(swaps(&["/swap.img"]), true, &[]), Swap::Off);
        assert_eq!(to(Err(gone()), true, &[]), Swap::Off);
    }

    #[test]
    fn parse_cgroup_number_accepts_zero_and_rejects_max() {
        assert_eq!(parse_cgroup_number("0\n"), Some(0));
        assert_eq!(parse_cgroup_number("4096\n"), Some(4096));
        assert_eq!(parse_cgroup_number("max\n"), None);
        assert_eq!(parse_cgroup_number(&format!("{}\n", 1u64 << 60)), None);
        assert_eq!(parse_cgroup_number(""), None);
    }

    /// Two rented pods as cr-514 found them: a checkpoint's clean pages fill the limit, and nothing is short.
    #[test]
    fn page_cache_that_fills_a_container_is_room() {
        const GB: u64 = 1_000_000_000;
        let dir = std::env::temp_dir().join(format!("cozy-cgroup-room-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let room = |max: u64, current: u64, active: u64, inactive: u64, shmem: u64| {
            let write = |name: &str, text: String| fs::write(dir.join(name), text).unwrap();
            write("memory.max", format!("{max}\n"));
            write("memory.current", format!("{current}\n"));
            write("memory.stat", format!("file_mapped {shmem}\nfile_dirty 0\nfile_writeback 0\ninactive_file {inactive}\nactive_file {active}\nshmem {shmem}\n"));
            super::room(&dir, &["memory.high", "memory.max"], "memory.current").unwrap() as u64
        };
        // All but what the kernel can't take back: 174.3 - 167.4 - 4.7 of 183.2 GB, and 30.9 - 13.4 - 11.2 of 31.0.
        assert_eq!(room(1832 * GB / 10, 1743 * GB / 10, 1674 * GB / 10, 47 * GB / 10, 0), 181 * GB);
        assert_eq!(room(310 * GB / 10, 309 * GB / 10, 134 * GB / 10, 112 * GB / 10, 0), 247 * GB / 10);
        // CUDA's pinned copies are `shmem`, which `file_mapped` counts too: in use, and once.
        assert_eq!(room(64 * GB, 61 * GB, 26 * GB, 2 * GB, 28 * GB), 31 * GB);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn parse_meminfo_single_pass_handles_complete_and_missing_fields() {
        let sample = "\
MemTotal:       16384000 kB
MemFree:         4096000 kB
MemAvailable:    8192000 kB
Shmem:            128000 kB
SwapTotal:       2048000 kB
SwapFree:        1024000 kB
";
        let info = parse_meminfo(sample);
        assert_eq!(info.mem_total, 16_384_000 * 1024);
        assert_eq!(info.mem_free, 4_096_000 * 1024);
        assert_eq!(info.mem_available, 8_192_000 * 1024);
        assert_eq!(info.shmem, 128_000 * 1024);
        assert_eq!(info.swap_total, 2_048_000 * 1024);
        assert_eq!(info.swap_free, 1_024_000 * 1024);

        let partial = "MemTotal: 1000 kB\n";
        let info = parse_meminfo(partial);
        assert_eq!(info.mem_total, 1000 * 1024);
        assert_eq!(info.mem_free, -1);
        let charged = if info.mem_total >= 0 && info.mem_free >= 0 {
            info.mem_total.saturating_sub(info.mem_free).max(0)
        } else {
            0
        };
        assert_eq!(charged, 0);
    }
}
