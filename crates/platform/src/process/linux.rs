//! Linux: births from `/proc`, exact handles by pidfd (Engine `process.rs`).
#![allow(unsafe_code)]
use super::{Birth, State, unix};
use rustix::{
    io::Errno,
    process::{
        Pid, PidfdFlags, Signal, getpid, getppid, pidfd_open, pidfd_send_signal, set_child_subreaper,
        set_parent_process_death_signal, setpriority_process,
    },
    thread::{disable_transparent_huge_pages, gettid, transparent_huge_pages_are_disabled},
};
use std::{
    fs, io,
    os::{fd::{AsFd, OwnedFd}, unix::process::CommandExt as _},
    process::Command,
    time::Duration,
};

#[derive(Debug)]
pub(super) struct Handle(pub(super) OwnedFd);

pub(super) fn birth(pid: u32) -> io::Result<Birth> {
    Ok(Birth {
        pid,
        boot_id: boot_id()?,
        start_ticks: stat(pid)?.start_ticks,
    })
}

pub(super) fn state(birth: &Birth) -> io::Result<State> {
    const PF_EXITING: u64 = 0x4;
    if boot_id()? != birth.boot_id {
        return Ok(State::Gone);
    }
    let stat = match stat(birth.pid) {
        Ok(stat) => stat,
        Err(error) if gone(&error) => return Ok(State::Gone),
        Err(error) => return Err(error),
    };
    if stat.start_ticks != birth.start_ticks || stat.exited() {
        return Ok(State::Gone);
    }
    if stat.flags & PF_EXITING != 0 || sigkill_pending(birth.pid)? {
        return Ok(State::Dying);
    }
    Ok(match stat.state {
        'T' | 't' => State::Stopped,
        _ => State::Live,
    })
}

pub(super) fn open(birth: &Birth) -> io::Result<Option<Handle>> {
    if boot_id()? != birth.boot_id {
        return Ok(None);
    }
    let pid = Pid::from_raw(birth.pid as i32).ok_or_else(|| io::Error::from(io::ErrorKind::InvalidInput))?;
    let pidfd = match pidfd_open(pid, PidfdFlags::empty()) {
        Ok(pidfd) => pidfd,
        // ESRCH: reaped. EINVAL: a leader already exiting (its threads tearing down).
        Err(Errno::SRCH | Errno::INVAL) => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    // Read after opening: the pidfd now pins whichever task holds the PID.
    match stat(birth.pid) {
        Ok(stat) if stat.start_ticks == birth.start_ticks => Ok(Some(Handle(pidfd))),
        Ok(_) => Ok(None),
        Err(error) if gone(&error) => Ok(None),
        Err(error) => Err(error),
    }
}

pub(super) fn pause(handle: &Handle, paused: bool) -> io::Result<()> {
    Ok(pidfd_send_signal(&handle.0, if paused { Signal::STOP } else { Signal::CONT })?)
}

pub(super) fn kill(handle: &Handle, birth: &Birth) -> io::Result<()> {
    // A group's number is not reused while a member lives, so a group this birth leads is its own.
    let leads_group = stat(birth.pid)
        .is_ok_and(|stat| stat.start_ticks == birth.start_ticks && stat.pgrp as u32 == birth.pid);
    unix::signaled(pidfd_send_signal(&handle.0, Signal::KILL), birth.pid)?;
    if leads_group {
        unix::signal_group(birth.pid)?;
    }
    Ok(())
}

pub(super) fn wait(handle: &Handle, period: Option<Duration>) -> io::Result<bool> {
    unix::readable(handle.0.as_fd(), period)
}

pub(super) fn background_thread() {
    // All act on the calling thread alone: Linux keeps nice and the I/O class per thread.
    let _ = setpriority_process(Some(gettid()), 19);
    // SAFETY: ioprio_set takes scalars; IOPRIO_WHO_PROCESS 0 is the caller. rustix has no ioprio_set.
    unsafe { libc::syscall(libc::SYS_ioprio_set, 1, 0, 3 << 13) };
}

pub(super) fn background_process() {
    let _ = setpriority_process(Some(gettid()), 10);
    // SAFETY: as in `background_thread`; the best-effort class (2) at its lowest level (7).
    unsafe { libc::syscall(libc::SYS_ioprio_set, 1, 0, (2 << 13) | 7) };
}

pub(super) fn set_name(name: &str) -> crate::Result<()> {
    let name = std::ffi::CString::new(name)
        .map_err(|error| crate::Error::os("name this process")(io::Error::new(io::ErrorKind::InvalidInput, error)))?;
    // The kernel copies at most 16 bytes.
    rustix::thread::set_name(&name).map_err(|error| crate::Error::os("name this process")(error.into()))
}

pub(super) fn parent_of(pid: u32) -> io::Result<u32> {
    Ok(stat(pid)?.ppid)
}

/// Every process with its parent.
pub(super) fn parents() -> Vec<(u32, u32)> {
    let Ok(entries) = fs::read_dir("/proc") else {
        return vec![];
    };
    entries
        .flatten()
        .filter_map(|entry| entry.file_name().to_str()?.parse::<u32>().ok())
        .filter_map(|pid| Some((pid, stat(pid).ok()?.ppid)))
        .collect()
}

pub(super) fn group_members(leader: &Birth) -> Vec<Birth> {
    let Ok(boot) = boot_id() else {
        return vec![];
    };
    if boot != leader.boot_id {
        return vec![];
    }
    let Ok(entries) = fs::read_dir("/proc") else {
        return vec![];
    };
    entries
        .flatten()
        .filter_map(|entry| entry.file_name().to_str()?.parse::<u32>().ok())
        .filter(|pid| *pid != leader.pid)
        .filter_map(|pid| {
            let stat = stat(pid).ok()?;
            (stat.pgrp as u32 == leader.pid && stat.start_ticks >= leader.start_ticks).then(|| {
                Birth {
                    pid,
                    boot_id: boot.clone(),
                    start_ticks: stat.start_ticks,
                }
            })
        })
        .collect()
}

/// Owed is the time its live threads waited runnable for a CPU (`schedstat` run delay): busy
/// cores or a container's spent CPU quota slow a working process, never still it.
pub(super) fn meter(pid: u32) -> Option<(u64, u64)> {
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let fields: Vec<_> = stat.rsplit_once(") ")?.1.split_whitespace().collect();
    let ticks = fields.get(11)?.parse::<u64>().ok()? + fields.get(12)?.parse::<u64>().ok()?;
    let hertz = rustix::param::clock_ticks_per_second().max(1);
    let waited: u64 = fs::read_dir(format!("/proc/{pid}/task"))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|task| fs::read_to_string(task.path().join("schedstat")).ok())
        .filter_map(|line| line.split_whitespace().nth(1)?.parse::<u64>().ok())
        .sum();
    let cpu = ticks
        .saturating_mul(1_000_000_000 / hertz)
        .saturating_add(waited);
    let moved = fs::read_to_string(format!("/proc/{pid}/io"))
        .ok()
        .and_then(|io| {
            io.lines()
                .filter_map(|line| line.split_once(": "))
                .filter(|(name, _)| {
                    matches!(*name, "rchar" | "wchar" | "read_bytes" | "write_bytes")
                })
                .map(|(_, value)| value.trim().parse::<u64>().ok())
                .sum::<Option<u64>>()
        });
    Some((cpu, moved.unwrap_or(0)))
}

/// The switch is a process's own and passed on at `exec`, so this one has it for as long as the start takes. Set in the child instead, the
/// start would need a `fork`, which copies this process's page tables, and a worker's are large.
pub(super) fn spawn_without_huge_pages(cmd: &mut std::process::Command) -> io::Result<std::process::Child> {
    static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    // Where the kernel or a sandbox doesn't have the switch, the start goes on without it.
    let switched = transparent_huge_pages_are_disabled() == Ok(false) && disable_transparent_huge_pages(true).is_ok();
    let child = cmd.spawn();
    if switched {
        let _ = disable_transparent_huge_pages(false);
    }
    child
}

/// `rchar`.
pub(super) fn written_bytes(pid: u32) -> Option<u64> {
    fs::read_to_string(format!("/proc/{pid}/io"))
        .ok()?
        .lines()
        .find_map(|line| line.strip_prefix("wchar: "))?
        .trim()
        .parse()
        .ok()
}

pub(super) fn become_subreaper() -> crate::Result<()> {
    set_child_subreaper(Some(getpid())).map_err(|error| crate::Error::os("become a subreaper")(error.into()))
}

pub(super) fn die_with_parent(parent: u32) -> crate::Result<bool> {
    arm(parent, Signal::KILL).map_err(crate::Error::os("die with the parent"))
}

pub(super) fn end_with_this_process(command: &mut Command) -> io::Result<()> {
    if gettid() != getpid() {
        return Err(io::Error::other("only what the main thread starts ends with the process"));
    }
    end_with_this_thread(command, Signal::TERM);
    Ok(())
}

fn end_with_this_thread(command: &mut Command, signal: Signal) {
    let parent = getpid().as_raw_nonzero().get() as u32;
    // SAFETY: `arm` is async-signal-safe, and the error made here doesn't allocate.
    unsafe {
        command.pre_exec(move || if arm(parent, signal)? { Ok(()) } else { Err(Errno::SRCH.into()) });
    }
}

/// See `super::spawn_tied`.
pub(super) fn spawn_tied(command: &mut Command) -> io::Result<(std::process::Child, ())> {
    end_with_this_thread(command, Signal::KILL);
    Ok((command.spawn()?, ()))
}

/// The one place that arms a parent-death signal: `signal` comes once the thread that forked this process ends. `false` if `parent` was
/// gone before. Async-signal-safe: rustix makes these syscalls itself, and nothing allocates, not an error either.
fn arm(parent: u32, signal: Signal) -> io::Result<bool> {
    set_parent_process_death_signal(Some(signal))?;
    Ok(Pid::as_raw(getppid()) as u32 == parent)
}

/// Exited, a zombie included, or gone altogether.
pub(super) fn exited(pid: u32) -> bool {
    match stat(pid) {
        Ok(stat) => stat.exited(),
        Err(error) => gone(&error),
    }
}

pub(super) fn in_kernel(pid: u32) -> Option<String> {
    let tid = fs::read_dir(format!("/proc/{pid}/task")).ok()?.flatten().find(|task| {
        let stat = fs::read_to_string(task.path().join("stat")).unwrap_or_default();
        stat.rsplit_once(") ").is_some_and(|(_, rest)| rest.starts_with('D'))
    })?;
    let wchan = fs::read_to_string(tid.path().join("wchan")).unwrap_or_default();
    Some(if wchan == "0" { String::new() } else { wchan })
}

pub(super) fn threads(pid: u32) -> Vec<super::Thread> {
    let Ok(tasks) = fs::read_dir(format!("/proc/{pid}/task")) else { return vec![] };
    let mut threads: Vec<super::Thread> = (tasks.flatten())
        .filter_map(|task| {
            let tid = task.file_name().to_str()?.parse().ok()?;
            let stat = fs::read_to_string(task.path().join("stat")).ok()?;
            let (head, rest) = stat.rsplit_once(") ")?;
            let state = rest.chars().next()?;
            let name = head.split_once(" (")?.1.to_owned();
            let wchan = fs::read_to_string(task.path().join("wchan")).unwrap_or_default();
            let wchan = if wchan == "0" { String::new() } else { wchan.trim().to_owned() };
            (!matches!(state, 'Z' | 'X')).then_some(super::Thread { tid, name, state, wchan })
        })
        .collect();
    threads.sort_by_key(|thread| thread.tid);
    threads
}

pub(super) fn current_tid() -> u32 {
    gettid().as_raw_nonzero().get() as u32
}

pub(super) fn thread_meter(pid: u32, tid: u32) -> Option<(u64, u64)> {
    let task_dir = format!("/proc/{pid}/task/{tid}");
    let stat = fs::read_to_string(format!("{task_dir}/stat")).ok()?;
    let fields: Vec<_> = stat.rsplit_once(") ")?.1.split_whitespace().collect();
    let ticks = fields.get(11)?.parse::<u64>().ok()? + fields.get(12)?.parse::<u64>().ok()?;
    let hertz = rustix::param::clock_ticks_per_second().max(1);
    let waited = fs::read_to_string(format!("{task_dir}/schedstat"))
        .ok()
        .and_then(|line| line.split_whitespace().nth(1)?.parse::<u64>().ok())
        .unwrap_or(0);
    let cpu = ticks
        .saturating_mul(1_000_000_000 / hertz)
        .saturating_add(waited);
    let moved = fs::read_to_string(format!("{task_dir}/io"))
        .ok()
        .and_then(|io| {
            io.lines()
                .filter_map(|line| line.split_once(": "))
                .filter(|(name, _)| {
                    matches!(*name, "rchar" | "wchar" | "read_bytes" | "write_bytes")
                })
                .map(|(_, value)| value.trim().parse::<u64>().ok())
                .sum::<Option<u64>>()
        });
    Some((cpu, moved.unwrap_or(0)))
}

pub(super) fn thread_info(pid: u32, tid: u32) -> Option<super::Thread> {
    let task_dir = format!("/proc/{pid}/task/{tid}");
    let stat = fs::read_to_string(format!("{task_dir}/stat")).ok()?;
    let (head, rest) = stat.rsplit_once(") ")?;
    let state = rest.chars().next()?;
    let name = head.split_once(" (")?.1.to_owned();
    let wchan = fs::read_to_string(format!("{task_dir}/wchan")).unwrap_or_default();
    let wchan = if wchan == "0" { String::new() } else { wchan.trim().to_owned() };
    (!matches!(state, 'Z' | 'X')).then_some(super::Thread { tid, name, state, wchan })
}

pub(super) fn boot_id() -> io::Result<String> {
    Ok(fs::read_to_string("/proc/sys/kernel/random/boot_id")?
        .trim()
        .into())
}

/// `/proc/<pid>` vanished: ENOENT, or ESRCH when the process was reaped mid-read.
pub(super) fn gone(error: &io::Error) -> bool {
    error.kind() == io::ErrorKind::NotFound || error.raw_os_error() == Some(libc::ESRCH)
}

struct Stat {
    state: char,
    ppid: u32,
    pgrp: i32,
    /// The kernel's PF_* flags.
    flags: u64,
    threads: u64,
    start_ticks: u64,
}

impl Stat {
    /// Its last thread is gone, its memory and files with it: what a pidfd says. A leader that
    /// exits first shows `Z` while the others still hold them.
    fn exited(&self) -> bool {
        matches!(self.state, 'Z' | 'X') && self.threads <= 1
    }
}

fn stat(pid: u32) -> io::Result<Stat> {
    let record = fs::read_to_string(format!("/proc/{pid}/stat"))?;
    let (_, suffix) = record
        .rsplit_once(") ")
        .ok_or_else(|| io::Error::other("invalid process stat"))?;
    let fields: Vec<_> = suffix.split_whitespace().collect();
    let field = |index: usize| {
        fields
            .get(index)
            .copied()
            .ok_or_else(|| io::Error::other("process stat is truncated"))
    };
    Ok(Stat {
        state: field(0)?.chars().next().unwrap_or('?'),
        ppid: field(1)?.parse().map_err(io::Error::other)?,
        pgrp: field(2)?.parse().map_err(io::Error::other)?,
        flags: field(6)?.parse().map_err(io::Error::other)?,
        threads: field(17)?.parse().map_err(io::Error::other)?,
        start_ticks: field(19)?.parse().map_err(io::Error::other)?,
    })
}

fn sigkill_pending(pid: u32) -> io::Result<bool> {
    let status = match fs::read_to_string(format!("/proc/{pid}/status")) {
        Ok(status) => status,
        Err(error) if gone(&error) => return Ok(true),
        Err(error) => return Err(error),
    };
    let kill = 1u64 << (libc::SIGKILL - 1);
    Ok(status
        .lines()
        .filter_map(|line| {
            line.strip_prefix("SigPnd:")
                .or_else(|| line.strip_prefix("ShdPnd:"))
        })
        .filter_map(|mask| u64::from_str_radix(mask.trim(), 16).ok())
        .any(|mask| mask & kill != 0))
}
