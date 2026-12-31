//! Executor process lifetimes: groups and reaping. The OS half (births, exact handles, groups)
//! is `platform::process`. Nothing here judges progress: a process ends when it exits, or when
//! its caller kills it (a cancel, an owner restart, a launch that never reached authored code).
use platform::process::{Birth, Exact, State, group_members};
use std::{
    fs::File,
    io,
    process::{Child, ExitStatus},
    time::Duration,
};

/// Whether a member of `leader`'s group born before `before` (start ticks) still lives: a
/// previous machine's follower, killed with its leader, until its exit is observed.
pub(crate) fn group_outlives(leader: &Birth, before: u64) -> bool {
    group_members(leader)
        .iter()
        .any(|member| member.start_ticks < before && member.state().is_ok_and(|state| state != State::Gone))
}

/// How often a wait on a killed process samples its leaving (`platform::contain::all_stuck`): never a deadline.
const SAMPLE: Duration = Duration::from_millis(100);

/// A killed process stuck in the kernel (D state, no killed process moving for
/// `platform::contain::STALL`): shown in the machine's status (`platform::contain::stuck`), not
/// waited on. Its own thread reaps it once it exits.
#[derive(Debug)]
pub(crate) struct Stuck(pub u32);
impl std::fmt::Display for Stuck {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "pid {} was killed and is stuck in the kernel (D state, nothing moving for {} s): it holds what \
            it held, GPU memory included, until it exits", self.0, platform::contain::STALL.as_secs())
    }
}
impl std::error::Error for Stuck {}

/// Wait for this exact process to exit (its caller closed its channel, or `killed` it), then reap
/// it. Then its scope: whatever outlived it (a `setsid` daemon) is killed and counted, and the
/// scope is removed. A killed one stuck in the kernel ends the wait with [`Stuck`]; one leaving
/// slowly (a CUDA process's driver teardown) is waited on, its time logged.
pub(crate) fn reap(exact: &Exact, child: Option<Child>, killed: bool) -> io::Result<Reaped> {
    if !killed {
        exact.wait()?;
    }
    let began = std::time::Instant::now();
    while killed && !exact.wait_for(SAMPLE)? {
        if platform::contain::all_stuck(std::slice::from_ref(exact.birth())) {
            let (exact, pid) = (exact.try_clone()?, exact.birth().pid);
            std::thread::Builder::new().name(format!("stuck-{pid}")).spawn(move || {
                if exact.wait().is_ok() {
                    let _ = child.map(|mut child| child.wait());
                    let _ = exact.scope().map(|scope| scope.end());
                }
            })?;
            return Err(io::Error::other(Stuck(pid)));
        }
    }
    if killed && began.elapsed() >= Duration::from_secs(1) {
        tracing::info!("pid {} exited {:.1} s after its kill", exact.birth().pid, began.elapsed().as_secs_f64());
    }
    let status = match child {
        Some(mut child) => child.wait()?,
        None => ExitStatus::default(),
    };
    // Read before its scope goes.
    let oom_killed = exact.scope().is_some_and(|scope| scope.oom_killed());
    let stragglers = match exact.scope() {
        Some(scope) => scope.end()?,
        None => 0,
    };
    Ok(Reaped { status, stragglers, oom_killed })
}

/// How a process ended: its status, and how many of its descendants were still alive in its
/// scope and were killed after it.
#[derive(Debug)]
pub(crate) struct Reaped {
    pub status: ExitStatus,
    pub stragglers: usize,
    /// Its scope saw the kernel's OOM killer end a member: the cause when it died by SIGKILL.
    pub oom_killed: bool,
}

/// `reap` the killed leader, then every member left in its group (followers die with their leader
/// by parent-death signal; one still alive is killed).
pub(crate) fn reap_group(exact: &Exact, child: Option<Child>) -> io::Result<Reaped> {
    // With a scope the leader's reap already ended its followers (they share it).
    let reaped = reap(exact, child, true)?;
    for member in group_members(exact.birth()) {
        if let Some(member) = Exact::open(&member)? {
            let _ = member.kill();
            reap(&member, None, true)?;
        }
    }
    Ok(reaped)
}

/// The last bytes of a log, for a failure reason.
pub(crate) fn tail(path: &std::path::Path) -> String {
    tail_from(path, 0, MESSAGE_TAIL)
}

/// The stderr a failure message quotes; a triage bundle keeps [`crate::triage::MAX_STDERR`].
pub(crate) const MESSAGE_TAIL: u64 = 2 << 10;

/// The last `limit` bytes written at or after byte `from`.
pub(crate) fn tail_from(path: &std::path::Path, from: u64, limit: u64) -> String {
    tail_range(path, from, u64::MAX, limit)
}

/// The last `limit` bytes written in `[from, end)`.
pub(crate) fn tail_range(path: &std::path::Path, from: u64, end: u64, limit: u64) -> String {
    let Ok(mut file) = File::open(path) else {
        return String::new();
    };
    use std::io::{Read, Seek};
    let length = file.metadata().map(|m| m.len()).unwrap_or(0).min(end);
    if length <= from {
        return String::new();
    }
    let start = length.saturating_sub(limit).max(from);
    if file.seek(io::SeekFrom::Start(start)).is_err() {
        return String::new();
    }
    let mut bytes = Vec::new();
    let _ = file.take(length - start).read_to_end(&mut bytes);
    String::from_utf8_lossy(&bytes).trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tail_range_excludes_bytes_appended_after_end_offset() {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("stderr.log");
        let (req_a, req_b) = ("req-A line 1\nreq-A line 2\n", "req-B SECRET line\n");
        std::fs::write(&log, format!("{req_a}{req_b}")).unwrap();
        let end_a = req_a.len() as u64;
        assert_eq!((tail_range(&log, 0, end_a, 4096), tail_range(&log, end_a, end_a, 4096)), (req_a.trim().into(), String::new()));
        assert_eq!(tail_range(&log, 0, end_a, 13), "req-A line 2");
        assert!(!tail_range(&log, 0, end_a, 4096).contains("SECRET"));
    }
}
