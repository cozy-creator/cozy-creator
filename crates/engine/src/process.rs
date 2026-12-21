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
    record_executor_pid(exact.birth().pid);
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

/// Where executor cores land (cr-275): `core_pattern`'s existing directory and filename template.
#[cfg(target_os = "linux")]
static CORES: std::sync::OnceLock<(std::path::PathBuf, String)> = std::sync::OnceLock::new();

#[cfg(target_os = "linux")]
const MAX_TRACKED_EXECUTOR_PIDS: usize = 1024;

#[cfg(target_os = "linux")]
static SPAWNED_EXECUTOR_PIDS: std::sync::LazyLock<
    std::sync::Mutex<(std::collections::VecDeque<u32>, std::collections::HashSet<u32>)>,
> = std::sync::LazyLock::new(|| {
    std::sync::Mutex::new((
        std::collections::VecDeque::with_capacity(64),
        std::collections::HashSet::with_capacity(64),
    ))
});

/// Records an executor PID spawned by this machine so [`kept_core`] only prunes core files
/// produced by our own executors and never touches another program's core files.
pub(crate) fn record_executor_pid(pid: u32) {
    #[cfg(target_os = "linux")]
    {
        let mut guard = SPAWNED_EXECUTOR_PIDS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.1.insert(pid) {
            guard.0.push_back(pid);
            while guard.0.len() > MAX_TRACKED_EXECUTOR_PIDS {
                if let Some(evicted) = guard.0.pop_front() {
                    guard.1.remove(&evicted);
                }
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = pid;
}

#[cfg(target_os = "linux")]
enum CoreToken {
    Literal(String),
    Pid,
    Wildcard,
}

#[cfg(target_os = "linux")]
fn parse_core_template(template: &str) -> Vec<CoreToken> {
    let mut tokens = Vec::new();
    let mut lit = String::new();
    let mut chars = template.chars();
    while let Some(ch) = chars.next() {
        if ch == '%' {
            match chars.next() {
                Some('%') => lit.push('%'),
                Some('p' | 'P') => {
                    if !lit.is_empty() {
                        tokens.push(CoreToken::Literal(std::mem::take(&mut lit)));
                    }
                    tokens.push(CoreToken::Pid);
                }
                Some(_) => {
                    if !lit.is_empty() {
                        tokens.push(CoreToken::Literal(std::mem::take(&mut lit)));
                    }
                    tokens.push(CoreToken::Wildcard);
                }
                None => lit.push('%'),
            }
        } else {
            lit.push(ch);
        }
    }
    if !lit.is_empty() {
        tokens.push(CoreToken::Literal(lit));
    }
    tokens
}

#[cfg(target_os = "linux")]
fn match_core_tokens(tokens: &[CoreToken], s: &str, captured_pid: Option<u32>) -> Option<u32> {
    let Some((first, rest)) = tokens.split_first() else {
        return s.is_empty().then_some(captured_pid).flatten();
    };
    match first {
        CoreToken::Literal(lit) => {
            let tail = s.strip_prefix(lit.as_str())?;
            match_core_tokens(rest, tail, captured_pid)
        }
        CoreToken::Pid => {
            let digits_end = s.bytes().take_while(u8::is_ascii_digit).count();
            if digits_end == 0 {
                return None;
            }
            for len in (1..=digits_end).rev() {
                if let Ok(pid) = s[..len].parse::<u32>() {
                    if captured_pid.is_none_or(|prev| prev == pid) {
                        if let Some(found) = match_core_tokens(rest, &s[len..], Some(pid)) {
                            return Some(found);
                        }
                    }
                }
            }
            None
        }
        CoreToken::Wildcard => {
            for (idx, _) in s.char_indices().chain(std::iter::once((s.len(), '\0'))) {
                if let Some(found) = match_core_tokens(rest, &s[idx..], captured_pid) {
                    return Some(found);
                }
            }
            None
        }
    }
}

#[cfg(target_os = "linux")]
fn core_filename_pid(template: &str, filename: &str) -> Option<u32> {
    let tokens = parse_core_template(template);
    if tokens.iter().any(|t| matches!(t, CoreToken::Pid)) {
        return match_core_tokens(&tokens, filename, None);
    }
    // Linux `core_uses_pid = 1` appends `.<pid>` to a literal template with no `%` specifiers.
    if !template.contains('%') {
        let tail = filename.strip_prefix(template)?.strip_prefix('.')?;
        if !tail.is_empty() && tail.bytes().all(|b| b.is_ascii_digit()) {
            return tail.parse::<u32>().ok();
        }
    }
    None
}

/// Executor cores kept, once at start. Never creates system `core_pattern` directories; caps
/// `RLIMIT_CORE` at half the free space on an existing `core_pattern` directory (at most 32 GiB),
/// only ever lowering the soft limit so a host that disables cores keeps them disabled.
pub(crate) fn keep_cores() {
    #[cfg(target_os = "linux")]
    {
        use rustix::process::{Resource, getrlimit, setrlimit};
        let pattern = std::fs::read_to_string("/proc/sys/kernel/core_pattern").unwrap_or_default();
        let target = std::path::Path::new(pattern.trim());
        let place = target.parent().zip(target.file_name()).filter(|(dir, _)| {
            target.is_absolute() && !dir.to_string_lossy().contains('%')
        });
        let mut free = None;
        if let Some((dir, name)) = place {
            if dir.is_dir() {
                free = rustix::fs::statvfs(dir)
                    .ok()
                    .map(|disk| disk.f_bavail * disk.f_frsize);
                let _ = CORES.set((dir.to_path_buf(), name.to_string_lossy().into_owned()));
            }
        }
        let cap: u64 = free.map_or(32 << 30, |free| (free / 2).min(32 << 30));
        let mut limit = getrlimit(Resource::Core);
        if limit.current.is_none_or(|current| current > cap) {
            limit.current = Some(cap);
            let _ = setrlimit(Resource::Core, limit);
        }
        tracing::info!(target: crate::config::MACHINE,
            "executor cores: core_pattern {}, at most {} MiB each",
            pattern.trim(),
            getrlimit(Resource::Core).current.map_or(u64::MAX, |bytes| bytes >> 20)
        );
    }
}

/// After an executor died by a fatal signal: when it left a core, older cores matching PIDs
/// spawned by this machine are pruned (leaving other services' cores untouched) and the newest
/// executor core is logged.
pub(crate) fn kept_core(status: &ExitStatus) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::ExitStatusExt;
        if !status.core_dumped() {
            return;
        }
        let Some((dir, template)) = CORES.get().filter(|(_, template)| !template.is_empty()) else {
            return tracing::warn!(target: crate::config::MACHINE, "an executor left a core where core_pattern sends it");
        };
        let spawned = SPAWNED_EXECUTOR_PIDS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .1
            .clone();
        let mut cores: Vec<(std::time::SystemTime, std::path::PathBuf)> = std::fs::read_dir(dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|entry| {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                core_filename_pid(template, &name).is_some_and(|pid| spawned.contains(&pid))
            })
            .filter_map(|entry| Some((entry.metadata().ok()?.modified().ok()?, entry.path())))
            .collect();
        cores.sort();
        let Some((_, newest)) = cores.pop() else {
            return tracing::warn!(target: crate::config::MACHINE, "an executor left a core where core_pattern sends it");
        };
        for (_, old) in cores {
            let _ = std::fs::remove_file(old);
        }
        tracing::warn!("an executor left its core at {} (the newest only is kept)", newest.display());
    }
    #[cfg(not(target_os = "linux"))]
    let _ = status;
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
