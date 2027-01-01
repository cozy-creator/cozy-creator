//! Processes named by their birth, never by a bare PID, and process trees ended whole.
//! Nothing here kills because time passed: callers decide from what they measured.
#![allow(unsafe_code)]
use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    ffi::OsString,
    fs::OpenOptions,
    io,
    path::Path,
    process::{Child, Command, ExitStatus},
    sync::Arc,
    time::Duration,
};

#[cfg_attr(target_os = "linux", path = "linux.rs")]
#[cfg_attr(target_os = "macos", path = "macos.rs")]
#[cfg_attr(windows, path = "windows.rs")]
mod sys;
#[cfg(unix)]
mod unix;
#[cfg(windows)]
use sys as tree;
#[cfg(unix)]
use unix as tree;

/// How a process ended, as a refusal says it (`exited with code 2`, `was killed by signal 9 (SIGKILL)`), and whether a
/// signal ended it.
pub fn ended(status: &ExitStatus) -> (String, bool) {
    #[cfg(unix)]
    if let Some(signal) = std::os::unix::process::ExitStatusExt::signal(status) {
        let name = match signal {
            1 => " (SIGHUP)",
            2 => " (SIGINT)",
            6 => " (SIGABRT)",
            7 => " (SIGBUS)",
            9 => " (SIGKILL)",
            11 => " (SIGSEGV)",
            15 => " (SIGTERM)",
            _ => "",
        };
        return (format!("was killed by signal {signal}{name}"), true);
    }
    match status.code() {
        Some(code) => (format!("exited with code {code}"), false),
        None => (format!("ended: {status}"), false),
    }
}

/// A failed tool's last meaningful line on stderr: its last that is no hint or warning, without uv's decoration, cut to 400
/// characters.
pub fn last_line(said: &str) -> Option<String> {
    let line = said.lines().rev()
        .map(|line| line.trim_start_matches(|c: char| c.is_whitespace() || "×╰─▶│".contains(c)).trim_end())
        .find(|line| !line.is_empty() && !["hint:", "help:", "warning:"].iter().any(|prefix| line.starts_with(prefix)))?;
    Some(match line.char_indices().nth(400) {
        Some((cut, _)) => format!("{}…", &line[..cut]),
        None => line.to_owned(),
    })
}

/// `said`'s last `lines` lines that aren't blank, for a log.
pub fn tail(said: &str, lines: usize) -> String {
    let kept: Vec<&str> = said.lines().filter(|line| !line.trim().is_empty()).collect();
    kept[kept.len().saturating_sub(lines)..].join("\n")
}

/// Returns the current Windows user's clean login environment block via `CreateEnvironmentBlock`
/// (`bInherit = FALSE`), matching what the HKCU `Run` key receives at logon without any shell
/// overrides. Returns `None` on non-Windows or if the OS call fails.
pub fn login_environment() -> Option<BTreeMap<String, String>> {
    #[cfg(windows)]
    {
        sys::login_environment()
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// One process incarnation: no other process ever has the same birth. The field names are
/// Engine's journal `ProcessBirth`, so a machine reads its journal across an update.
/// `start_ticks` is the OS's start stamp: clock ticks since boot (Linux), microseconds since the
/// epoch (macOS) or a FILETIME (Windows). Only Linux's restarts at boot, so only Linux needs
/// `boot_id`; it is empty elsewhere.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Birth {
    pub pid: u32,
    pub boot_id: String,
    pub start_ticks: u64,
}

/// What a [`Birth`] is doing now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    /// Exited (a zombie included) or never this birth.
    Gone,
    Live,
    /// Stopped or traced-stopped: it cannot release what it holds until continued.
    Stopped,
    /// Exiting or with SIGKILL pending: it still holds its files a moment longer.
    Dying,
}

impl Birth {
    /// The birth of the process that has `pid` now; an exited child not yet reaped has one too.
    pub fn of(pid: u32) -> Result<Birth> {
        sys::birth(pid).map_err(Error::os("read a process's birth"))
    }

    /// This process's birth.
    pub fn own() -> Result<Birth> {
        Self::of(std::process::id())
    }

    pub fn state(&self) -> Result<State> {
        sys::state(self).map_err(Error::os("read a process's state"))
    }

    /// Exited (a zombie included) or never this birth: `state() == Gone`.
    pub fn ended(&self) -> Result<bool> {
        Ok(self.state()? == State::Gone)
    }
}

/// Where a thread of it sleeps uninterruptibly (Linux `D`: mid-fsync, a hung mount): its wait
/// channel, empty when the kernel hides it. Until that wait ends it acts on no signal, SIGKILL
/// included. `None`: no thread does, or the OS cannot say (macOS, Windows).
pub fn in_kernel(pid: u32) -> Option<String> {
    sys::in_kernel(pid)
}

/// One live thread of a process: its id, name, state (`R`, `S`, `D`, …) and wait channel (empty when the kernel hides it).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Thread {
    pub tid: u32,
    pub name: String,
    pub state: char,
    pub wchan: String,
}

/// A process's threads that haven't exited, a zombie leader's left out (Linux); none once it exited, or elsewhere.
pub fn threads(pid: u32) -> Vec<Thread> {
    sys::threads(pid)
}

/// Calling thread's Linux kernel TID (`gettid`); `0` on non-Linux (`cl-1415` / RB-4).
pub fn current_tid() -> u32 {
    sys::current_tid()
}

/// Single-thread CPU nanoseconds (used + runnable wait delay) and bytes moved for `tid` inside
/// `pid` (`/proc/<pid>/task/<tid>/stat`, Linux only; `None` elsewhere or when the thread exited).
pub fn thread_meter(pid: u32, tid: u32) -> Option<(u64, u64)> {
    sys::thread_meter(pid, tid)
}

/// Single-thread live state and wait channel for `tid` inside `pid` (Linux only; `None` elsewhere
/// or once the thread exited).
pub fn thread_info(pid: u32, tid: u32) -> Option<Thread> {
    sys::thread_info(pid, tid)
}

/// This kernel's boot. Page cache and process starts belong to a boot.
pub fn boot_id() -> Result<String> {
    sys::boot_id().map_err(Error::os("read the boot id"))
}

/// Raises the soft descriptor limit as far as the OS lets a process; once is enough.
pub fn raise_fd_limit() {
    #[cfg(unix)]
    unix::raise_fd_limit();
}

/// The soft descriptor limit, or `None` where the table has no practical limit (Windows'
/// handle table) or the limit is infinite.
pub fn fd_limit() -> Option<u64> {
    #[cfg(unix)]
    return unix::fd_limit();
    #[cfg(windows)]
    None
}

/// The process's or the system's descriptor table is full.
pub fn fd_table_full(error: &io::Error) -> bool {
    #[cfg(unix)]
    let full = [libc::EMFILE, libc::ENFILE];
    // ERROR_TOO_MANY_OPEN_FILES, WSAEMFILE.
    #[cfg(windows)]
    let full = [4, 10024];
    error
        .raw_os_error()
        .is_some_and(|code| full.contains(&code))
}

/// Names this process for `ps` and `top` by its role (`calcifer`, `engine`). It names the calling
/// thread, so call it from the main thread before others start; Linux keeps 15 bytes. macOS and
/// Windows can rename only threads, not a process: `Unsupported`.
pub fn set_name(name: &str) -> Result<()> {
    sys::set_name(name)
}

/// The calling thread at the lowest CPU and I/O priority (nice 19, the idle I/O class), for
/// background work nothing waits on. Elsewhere it keeps its priority.
pub fn background_thread() {
    sys::background_thread()
}

/// This process behind the computer's own programs, for a machine that shares it: nice 10 and the
/// lowest best-effort I/O level on Linux (the calling thread's, so call it before any other thread
/// starts: every thread and child after inherits it), nice 10 on macOS, below normal on Windows.
pub fn background_process() {
    sys::background_process()
}

/// A handle naming exactly one birth (a pidfd, a kqueue on its exit, a process HANDLE): its kill
/// and its exit never reach a process that reused the PID.
#[derive(Debug)]
pub struct Exact {
    birth: Birth,
    handle: sys::Handle,
    /// The process's own containment scope: a kill reaches every descendant.
    scope: Option<Arc<crate::contain::Scope>>,
}

impl Exact {
    /// `None` when that birth has been reaped (on Windows: has exited) or its PID names another
    /// process now.
    pub fn open(birth: &Birth) -> Result<Option<Exact>> {
        let handle = sys::open(birth).map_err(Error::os("open a process handle"))?;
        Ok(handle.map(|handle| Exact {
            birth: birth.clone(),
            handle,
            scope: None,
        }))
    }

    pub fn birth(&self) -> &Birth {
        &self.birth
    }

    /// Windows executable identity read through this exact process handle, never its argv.
    #[cfg(windows)]
    pub fn executable(&self) -> Result<std::path::PathBuf> {
        sys::executable(&self.handle).map_err(Error::os("read a process executable"))
    }

    pub fn scope(&self) -> Option<&Arc<crate::contain::Scope>> {
        self.scope.as_ref()
    }

    pub fn with_scope(mut self, scope: Option<Arc<crate::contain::Scope>>) -> Self {
        self.scope = scope;
        self
    }

    pub fn try_clone(&self) -> Result<Self> {
        Ok(Self {
            birth: self.birth.clone(),
            handle: sys::Handle(
                self.handle
                    .0
                    .try_clone()
                    .map_err(Error::os("clone a process handle"))?,
            ),
            scope: self.scope.clone(),
        })
    }

    /// The handle as a file a caller keeps: readable (Unix) or signaled (Windows) once it exits.
    pub fn into_file(self) -> std::fs::File {
        self.handle.0.into()
    }

    /// SIGKILL this birth, its scope when it has one, and the process group it still leads
    /// (TerminateProcess on Windows).
    pub fn kill(&self) -> Result<()> {
        if let Some(scope) = &self.scope {
            scope.kill()?;
        }
        sys::kill(&self.handle, &self.birth).map_err(Error::os("kill a process"))
    }

    /// Stops it where it is, or lets it go on.
    #[cfg(target_os = "linux")]
    pub fn pause(&self, paused: bool) -> Result<()> {
        sys::pause(&self.handle, paused).map_err(Error::os("pause a process"))
    }

    pub fn ended(&self) -> bool {
        matches!(sys::wait(&self.handle, Some(Duration::ZERO)), Ok(true))
    }

    /// Blocks until this process has exited. No deadline: exit is the only answer.
    pub fn wait(&self) -> Result<()> {
        sys::wait(&self.handle, None)
            .map(drop)
            .map_err(Error::os("wait for a process"))
    }

    /// Whether it exited within `sample`: a sampling period, never a verdict.
    pub fn wait_for(&self, sample: Duration) -> Result<bool> {
        sys::wait(&self.handle, Some(sample)).map_err(Error::os("wait for a process"))
    }
}

#[cfg(windows)]
impl std::os::windows::io::AsHandle for Exact {
    /// Signaled once the process has exited, for a caller's own wait set.
    fn as_handle(&self) -> std::os::windows::io::BorrowedHandle<'_> {
        std::os::windows::io::AsHandle::as_handle(&self.handle.0)
    }
}

#[cfg(unix)]
impl std::os::fd::AsFd for Exact {
    /// Readable once the process has exited, for a caller's own poll set.
    fn as_fd(&self) -> std::os::fd::BorrowedFd<'_> {
        std::os::fd::AsFd::as_fd(&self.handle.0)
    }
}

/// The process that started `pid`, or that adopted it when its parent ended.
pub fn parent_of(pid: u32) -> Result<u32> {
    sys::parent_of(pid).map_err(Error::os("read a process's parent"))
}

/// Every process descended from `pid` (children, theirs, and so on), read now. Empty where
/// nothing could be read.
///
/// A child counts only if it started no earlier than its parent: Windows keeps the parent id a
/// process was created with, which goes stale when that parent exits, so a long-lived process
/// whose first parent once had this pid (Explorer, a browser) would otherwise read as its child.
/// One whose start, or its parent's, can't be read isn't counted.
pub(crate) fn descendants(pid: u32) -> Vec<u32> {
    let table = sys::parents();
    let start = |pid: u32| Birth::of(pid).ok().map(|birth| birth.start_ticks);
    let mut tree = vec![(pid, start(pid))];
    let mut at = 0;
    while at < tree.len() {
        let (parent, parent_start) = tree[at];
        if let Some(parent_start) = parent_start {
            let children = table.iter().filter(|(child, p)| *p == parent && *child != parent).map(|(child, _)| *child);
            let born_after: Vec<_> = children
                .filter(|child| !tree.iter().any(|(known, _)| known == child))
                .map(|child| (child, start(child)))
                .filter(|(_, child_start)| child_start.is_some_and(|child_start| child_start >= parent_start))
                .collect();
            tree.extend(born_after);
        }
        at += 1;
    }
    tree.remove(0);
    tree.into_iter().map(|(pid, _)| pid).collect()
}

/// `pid` and every process it started, as handles that outlive their PIDs: what to wait on before
/// removing their files (Windows refuses to remove a file a process still holds as it exits).
pub fn tree(pid: u32) -> Vec<Exact> {
    std::iter::once(pid)
        .chain(descendants(pid))
        .filter_map(|pid| Birth::of(pid).ok())
        .filter_map(|birth| Exact::open(&birth).ok().flatten())
        .collect()
}

/// Ends each of `tree` that still runs and waits until it has exited.
pub fn end_tree(tree: &[Exact]) -> Result<()> {
    for process in tree {
        if !process.ended() {
            // One that exits meanwhile refuses the kill; its wait answers at once.
            let _ = process.kill();
        }
        process.wait()?;
    }
    Ok(())
}

/// Every process in `leader`'s process group born with or after it: a leader's followers. A
/// group number is not reused while a member lives. Windows, which has no groups: its descendants.
pub fn group_members(leader: &Birth) -> Vec<Birth> {
    sys::group_members(leader)
}

/// CPU nanoseconds used or owed (time runnable but waiting for a CPU) and bytes moved, the
/// measure of a process's progress. `None`: unreadable, which decides nothing.
pub fn meter(pid: u32) -> Option<(u64, u64)> {
    sys::meter(pid)
}

/// Starts `cmd` with huge pages switched off for it and for what it starts. Asking for them can take the kernel minutes where free memory is
/// in small pieces, and it clears room for them at once (cr-656). Only Linux has the switch.
pub fn spawn_without_huge_pages(cmd: &mut std::process::Command) -> io::Result<std::process::Child> {
    #[cfg(target_os = "linux")]
    return sys::spawn_without_huge_pages(cmd);
    #[cfg(not(target_os = "linux"))]
    return cmd.spawn();
}

/// The bytes a process has written: what an install lands (its downloads, unpacked wheels).
/// `None`: unreadable.
pub fn written_bytes(pid: u32) -> Option<u64> {
    sys::written_bytes(pid)
}

/// A process this error was about is gone: its record vanished, or it was reaped mid-read.
pub fn gone(error: &io::Error) -> bool {
    error.kind() == io::ErrorKind::NotFound || sys::gone(error)
}

/// Orphans of this process's descendants reparent to it, which must then reap them (a pod's
/// stable parent, PID 1 or not). Linux only.
pub fn become_subreaper() -> Result<()> {
    sys::become_subreaper()
}

/// In a child just forked from `parent`: SIGKILL arrives when the parent dies. `false` when the
/// parent was already gone before this call armed it (the child then has no parent to serve).
/// Linux's parent-death signal; a thread watching the parent's exit on macOS (it ends at an
/// exec); Windows answers `Unsupported`.
pub fn die_with_parent(parent: u32) -> Result<bool> {
    sys::die_with_parent(parent)
}

/// The program `command` starts is told to end (SIGTERM) once this process has (Linux). Linux goes by the thread that starts it, so
/// this is for the main one, which lasts as long as its process and must start it too; any other gets an error.
#[cfg(target_os = "linux")]
pub fn end_with_this_process(command: &mut Command) -> Result<()> {
    sys::end_with_this_process(command).map_err(Error::os("have a program end with this process"))
}

/// Starts `command`, which is killed once this process has ended, however that ends, or the thread that calls this: whoever starts it waits for
/// it there. What's answered beside the child is held as long as that runs. macOS has nothing of the kind for a program of somebody else's:
/// there it goes on.
#[cfg(feature = "seams-core")]
pub fn spawn_tied(command: &mut Command) -> io::Result<(std::process::Child, Tie)> {
    sys::spawn_tied(command).map(|(child, tie)| (child, Tie(tie)))
}

/// See [`spawn_tied`].
#[cfg(feature = "seams-core")]
#[cfg(windows)]
pub struct Tie(#[allow(dead_code)] crate::contain::Scope);
#[cfg(feature = "seams-core")]
#[cfg(not(windows))]
pub struct Tie(#[allow(dead_code)] ());

/// Descriptors a process hands itself across an exec (Unix): the slots [`hand_on_exec`] fills
/// and [`take_handed`] reads. After [`reserve_handed`] no owner in this process holds one.
#[cfg(unix)]
pub(crate) const HANDED: std::ops::RangeInclusive<std::os::fd::RawFd> = 3..=5;

/// First thing in a process that hands descriptors on (Unix): every closed [`HANDED`] slot is
/// held on `/dev/null`, so no file this process opens lands on one. Refused once a second
/// thread exists.
#[cfg(unix)]
pub fn reserve_handed() -> Result<()> {
    unix::reserve_handed().map_err(Error::os("reserve the handed descriptors"))
}

/// A copy of descriptor `fd` as its parent handed it (Unix), close-on-exec; `None` when it is
/// not open. The slot itself is left as it was.
#[cfg(unix)]
pub fn take_handed(fd: std::os::fd::RawFd) -> Option<std::fs::File> {
    unix::take_handed(fd)
}

/// `fd` at slot `at` of [`HANDED`] for the program this process execs next (Unix): inheritable
/// there. Refused for any other slot, or before [`reserve_handed`].
#[cfg(unix)]
pub fn hand_on_exec(fd: &impl std::os::fd::AsRawFd, at: std::os::fd::RawFd) -> Result<()> {
    unix::hand_on_exec(fd, at).map_err(Error::os("hand on a descriptor"))
}

/// The child `command` starts keeps `fds` open across its exec (Unix); run after
/// [`inherit_nothing`]. A descriptor not open then fails the spawn.
#[cfg(unix)]
pub fn keep_open(command: &mut Command, fds: Vec<std::os::fd::RawFd>) {
    unix::keep_open(command, fds)
}

/// Which side of a [`fork`] this is.
#[cfg(unix)]
pub enum Forked {
    Child,
    Parent(u32),
}

/// Forks this process (Unix), refused unless it has one thread: the child continues with
/// nothing another thread held, so anything may run in it.
#[cfg(unix)]
pub fn fork() -> Result<Forked> {
    unix::fork().map_err(Error::os("fork"))
}

/// A SIGCHLD stays pending for `sigwait` while blocked (Unix). macOS discards one nothing catches,
/// blocked or not, so it gets a handler that does nothing; elsewhere there is nothing to do.
#[cfg(unix)]
pub fn keep_sigchld() -> Result<()> {
    unix::keep_sigchld().map_err(Error::os("catch SIGCHLD"))
}

/// This machine's glibc version, as `gnu_get_libc_version` says it.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
pub fn glibc_version() -> String {
    unix::glibc_version()
}

#[cfg(windows)]
pub use sys::dll_directory;
#[cfg(windows)]
pub(crate) use sys::command_line;
#[cfg(windows)]
pub(crate) use sys::job;
#[cfg(unix)]
pub use unix::{SupervisorSignals, Woken, cloexec_from, leaving, unblock_signals};

/// A child inherits no descriptor its spawner does not hand on explicitly. Unix closes every
/// one past stdio at exec (run it before any other `pre_exec`, which then clear close-on-exec on
/// what they hand on); a Windows child inherits only handles marked inheritable, which std never
/// marks, so there is nothing to do.
pub fn inherit_nothing(command: &mut Command) {
    #[cfg(unix)]
    unix::inherit_nothing(command);
    #[cfg(windows)]
    let _ = command;
}

/// `command` leads its own process group (Unix), so the group ends together. A Windows tree is
/// a Job Object, which only [`spawn`] gives it: nothing to do here.
pub fn own_group(command: &mut Command) -> &mut Command {
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(command, 0);
    command
}

/// A process and everything it starts, the spawner's: dropping the `Tree` ends it, and on Windows
/// so does the spawner's death. Its own process group (Unix) or Job Object (Windows, created
/// suspended and resumed only once the job holds it, so nothing ever runs outside it). The seam
/// sets the command's process group and, on Windows, its creation flags.
#[derive(Debug)]
pub struct Tree {
    child: Child,
    group: tree::Group,
    reaped: bool,
}

/// Starts `command` as the leader of a new [`Tree`].
pub fn spawn(mut command: Command) -> Result<Tree> {
    let (child, group) = tree::spawn(&mut command).map_err(Error::os("spawn"))?;
    Ok(Tree {
        child,
        group,
        reaped: false,
    })
}

/// Starts `command` detached from the caller's session/console/job while preserving its configured
/// stdio pipes (e.g. for secret/token handoff and readiness acknowledgment).
pub fn spawn_detached_piped(command: &mut Command) -> Result<Child> {
    tree::spawn_detached_piped(command).map_err(Error::os("spawn detached"))
}

/// Blocks OS session-exit signals (`SIGTERM`, `SIGHUP`, `SIGINT` on Unix; no-op on Windows) so a
/// detached supervisor can catch them deterministically on a dedicated [`wait_session_exit`]
/// thread. Must be called before spawning any threads.
pub fn block_session_signals() -> Result<()> {
    tree::block_session_signals().map_err(Error::os("block session signals"))
}

/// Guard returned by [`wait_session_exit`]. Dropping it signals the OS (on Windows, inside the
/// `SetConsoleCtrlHandler` callback) that teardown has finished so the OS does not kill the
/// supervisor mid-unmount.
pub struct SessionExitGuard(#[allow(dead_code)] tree::SessionExitGuard);

/// Blocks until the OS signals session termination (`SIGTERM`/`SIGHUP`/`SIGINT` on Unix;
/// `CTRL_LOGOFF_EVENT`/`CTRL_SHUTDOWN_EVENT` on Windows) and returns a [`SessionExitGuard`] that
/// should be dropped only after teardown completes.
pub fn wait_session_exit() -> Result<SessionExitGuard> {
    tree::wait_session_exit()
        .map(SessionExitGuard)
        .map_err(Error::os("wait for session exit"))
}

/// Resets the child's signal mask to empty before `exec` (Unix) so children spawned by a process
/// that called [`block_session_signals`] still receive signals normally. No-op on Windows.
pub fn reset_child_signals(command: &mut Command) {
    #[cfg(unix)]
    unix::reset_child_signals(command);
    #[cfg(windows)]
    let _ = command;
}

/// The calling process's effective user ID (Unix).
#[cfg(unix)]
pub fn effective_uid() -> u32 {
    rustix::process::geteuid().as_raw()
}

/// A process that outlives its spawner: its own session (Unix); no console, out of the spawner's
/// job when allowed (Windows). It reads null and appends stdout and stderr to `log` (null without
/// one), and inherits nothing else: a caller reading the spawner's output to its end, as
/// `out=$(cozy status)` does, gets that end when the spawner exits. It starts in the home folder,
/// never the one its spawner was in, which it would hold (on Windows, as a folder no one can rename).
pub fn detach(program: &Path, args: &[OsString], log: Option<&Path>) -> Result<Detached> {
    detach_with_env(program, args, log, None)
}

/// Like [`detach`], but replaces the child's environment with `environment` when `Some` (clearing
/// any inherited shell variables first).
pub fn detach_with_env(
    program: &Path,
    args: &[OsString],
    log: Option<&Path>,
    environment: Option<&BTreeMap<String, String>>,
) -> Result<Detached> {
    let log = log
        .map(|path| {
            let opened = OpenOptions::new().create(true).append(true).open(path);
            opened.map_err(Error::io("open log", path))
        })
        .transpose()?;
    let home = std::env::home_dir().filter(|home| home.is_dir()).unwrap_or_else(std::env::temp_dir);
    let child = tree::detach(program, args, log, &home, environment).map_err(Error::os("spawn"))?;
    Ok(Detached(child))
}

/// A process [`detach`] started; dropping this leaves it running.
#[derive(Debug)]
pub struct Detached(tree::Detached);

impl Detached {
    pub fn pid(&self) -> u32 {
        self.0.pid()
    }

    pub fn try_wait(&mut self) -> Result<Option<ExitStatus>> {
        self.0.try_wait().map_err(Error::os("wait for a process"))
    }

    /// Its exit: what a spawner that outlives it reaps, so no zombie stays behind (Unix).
    pub fn wait(&mut self) -> Result<ExitStatus> {
        self.0.wait().map_err(Error::os("wait for a process"))
    }
}

impl Tree {
    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    /// Ends every process in the tree. On Unix the group is reached while its leader is unreaped
    /// (its zombie keeps the group's number); after `wait`, members that outlived the leader are
    /// for a containment scope to end.
    pub fn kill(&self) -> Result<()> {
        if cfg!(unix) && self.reaped {
            return Ok(());
        }
        tree::kill_group(&self.group, &self.child).map_err(Error::os("kill a process tree"))
    }

    /// The leader's exit.
    pub fn wait(&mut self) -> Result<ExitStatus> {
        let status = self.child.wait().map_err(Error::os("wait for a process"))?;
        self.reaped = true;
        Ok(status)
    }

}

impl Drop for Tree {
    fn drop(&mut self) {
        let _ = self.kill();
    }
}

const MAX_ETXTBSY_RETRIES: usize = 20;
const ETXTBSY_RETRY_BACKOFF: Duration = Duration::from_millis(5);

fn retry_on_etxtbsy_with_backoff<T>(
    backoff: Duration,
    mut op: impl FnMut() -> io::Result<T>,
) -> io::Result<T> {
    for attempt in 0..=MAX_ETXTBSY_RETRIES {
        match op() {
            Ok(out) => return Ok(out),
            Err(err)
                if err.kind() == io::ErrorKind::ExecutableFileBusy
                    && attempt < MAX_ETXTBSY_RETRIES =>
            {
                if !backoff.is_zero() {
                    std::thread::sleep(backoff);
                }
            }
            Err(err) => return Err(err),
        }
    }
    unreachable!()
}

/// Executes a freshly staged binary (`cmd.output()`), retrying transient Linux `ETXTBSY`
/// (`ExecutableFileBusy`) caused by a concurrent thread forking a subprocess before `O_CLOEXEC`
/// closes the staging file descriptor.
pub fn run_staged_command(cmd: &mut Command) -> io::Result<std::process::Output> {
    retry_on_etxtbsy_with_backoff(ETXTBSY_RETRY_BACKOFF, || cmd.output())
}

/// Spawns a freshly staged binary (`cmd.spawn()`), retrying transient Linux `ETXTBSY`
/// (`ExecutableFileBusy`) caused by a concurrent thread forking a subprocess before `O_CLOEXEC`
/// closes the staging file descriptor.
pub fn spawn_staged_command(cmd: &mut Command) -> io::Result<Child> {
    retry_on_etxtbsy_with_backoff(ETXTBSY_RETRY_BACKOFF, || cmd.spawn())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    #[test]
    fn huge_pages_are_off_for_what_is_started_and_not_for_this_process() {
        let of = |status: &str| status.lines().find_map(|line| line.strip_prefix("THP_enabled:")).unwrap().trim().to_owned();
        let own = || of(&std::fs::read_to_string("/proc/self/status").unwrap());
        let before = own();
        let mut cmd = std::process::Command::new("sh");
        cmd.args(["-c", "grep THP_enabled /proc/self/status; true"]).stdout(std::process::Stdio::piped());
        let out = spawn_without_huge_pages(&mut cmd).unwrap().wait_with_output().unwrap();
        assert_eq!((of(&String::from_utf8(out.stdout).unwrap()), own()), ("0".to_owned(), before));
    }

    #[test]
    fn retry_on_etxtbsy_recovers_transient_busy_and_bounds_exhaustion() {
        let mut attempts = 0usize;
        let value = retry_on_etxtbsy_with_backoff(Duration::ZERO, || {
            attempts += 1;
            if attempts < 4 {
                Err(io::Error::new(io::ErrorKind::ExecutableFileBusy, "busy"))
            } else {
                Ok("ok")
            }
        })
        .expect("transient ETXTBSY should recover");
        assert_eq!(value, "ok");
        assert_eq!(attempts, 4);

        // Non-ETXTBSY errors fail immediately without retrying.
        let mut other_attempts = 0usize;
        let err = retry_on_etxtbsy_with_backoff::<()>(Duration::ZERO, || {
            other_attempts += 1;
            Err(io::Error::new(io::ErrorKind::NotFound, "missing"))
        })
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
        assert_eq!(other_attempts, 1);

        // Persistent ETXTBSY stops after MAX_ETXTBSY_RETRIES + 1 total attempts.
        let mut busy_attempts = 0usize;
        let err = retry_on_etxtbsy_with_backoff::<()>(Duration::ZERO, || {
            busy_attempts += 1;
            Err(io::Error::new(io::ErrorKind::ExecutableFileBusy, "stuck"))
        })
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::ExecutableFileBusy);
        assert_eq!(busy_attempts, MAX_ETXTBSY_RETRIES + 1);
    }
}
