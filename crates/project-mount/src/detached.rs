//! Detached login-session-scoped vault mount supervisor (`ROLE_DETACHED`).
//!
//! Unlike the parent-bound `ROLE` supervisor used for temporary/staging/conversion mounts, a
//! detached supervisor survives Calcifer restarts (`watchexec`, `cozy update`, `SIGTERM`, crash),
//! serves an authenticated local control RPC (`ATTACH`, `STATUS`, `TOUCH`, `REAUTH`, `LOCK`,
//! `END`), self-enforces idle and hard deadlines even while Calcifer is down, and tears down
//! cleanly on explicit lock, deadline expiry, or OS user logout/shutdown.
//!
//! No plaintext key material is ever written to disk, argv, or environment variables.
use std::{
    fmt,
    fs,
    io::{self, BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use sha2::{Digest, Sha256};
use zeroize::Zeroizing;

use super::{
    CONTROL_ACK, Error, OwnedChild, Provider, Result, STARTUP_SAMPLE, ViewGuard, Words,
    acknowledge, helper_view, io_error, sys, validate_secret,
};

pub(crate) const ROLE_DETACHED: &str = "__cozy_vault_supervisor";
pub(crate) const RPC_TIMEOUT: Duration = Duration::from_secs(2);
const MAX_RPC_LINE: usize = 4096;
const MAX_RPC_CONCURRENCY: usize = 16;
/// Deadman grace after a deadline expires while a controller is still attached, giving Calcifer
/// (> `LOCK_FORCE = 60s`) room to drain and lock cleanly before the supervisor forces unmount.
const CONTROLLER_GRACE: Duration = Duration::from_secs(65);
/// Re-check interval while an orphaned active run still holds open files inside the mount
/// waiting for Calcifer to restart and re-attach (cl-1377: resolution, never a kill deadline).
const WORK_IN_USE_RECHECK: Duration = Duration::from_secs(5);
/// Minimum grace before inspecting open files after a controller exits while active work was held.
const CONTROLLER_RESTART_MIN_GRACE: Duration = Duration::from_secs(30);
/// Retry window for clean unmount when a deadline expires while Calcifer is down and idle.
const BUSY_RETRY_WINDOW: Duration = Duration::from_secs(5);
const BUSY_RETRY_INTERVAL: Duration = Duration::from_secs(1);

/// True when any live process other than this supervisor currently holds an open file descriptor
/// or working directory inside `view` (Linux `/proc`). Used to honour work in progress across a
/// slow Calcifer restart instead of unmounting under a running job (cl-1377).
#[cfg(target_os = "linux")]
fn mount_in_use(view: &Path) -> bool {
    let Ok(canonical_view) = fs::canonicalize(view) else {
        return false;
    };
    let own_pid = std::process::id();
    let Ok(proc_entries) = fs::read_dir("/proc") else {
        return false;
    };
    for entry in proc_entries.flatten() {
        let Some(pid) = entry
            .file_name()
            .to_str()
            .and_then(|s| s.parse::<u32>().ok())
        else {
            continue;
        };
        if pid == own_pid {
            continue;
        }
        let proc_dir = entry.path();
        if fs::read_link(proc_dir.join("cwd"))
            .is_ok_and(|target| target.starts_with(&canonical_view))
        {
            return true;
        }
        if let Ok(fds) = fs::read_dir(proc_dir.join("fd")) {
            for fd in fds.flatten() {
                if fs::read_link(fd.path())
                    .is_ok_and(|target| target.starts_with(&canonical_view))
                {
                    return true;
                }
            }
        }
    }
    false
}

#[cfg(not(target_os = "linux"))]
fn mount_in_use(_view: &Path) -> bool {
    false
}

pub(crate) const HELD_NOTHING: u8 = 0;
pub(crate) const HELD_WAITING: u8 = 1;
pub(crate) const HELD_WORKING: u8 = 2;

/// Configuration for a detached login-session-scoped mount supervisor.
#[derive(Clone)]
pub struct SessionControl {
    pub mount_nonce: String,
    pub runtime: PathBuf,
    pub socket_path: PathBuf,
    pub record_path: PathBuf,
    pub ctl_token: Zeroizing<String>,
    pub idle_timeout_s: u64,
    pub idle_deadline_ms: Option<i64>,
    pub hard_deadline_ms: Option<i64>,
    pub systemd_scope: bool,
}

impl fmt::Debug for SessionControl {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SessionControl")
            .field("mount_nonce", &self.mount_nonce)
            .field("runtime", &self.runtime)
            .field("socket_path", &self.socket_path)
            .field("record_path", &self.record_path)
            .field("ctl_token", &"[REDACTED]")
            .field("idle_timeout_s", &self.idle_timeout_s)
            .field("idle_deadline_ms", &self.idle_deadline_ms)
            .field("hard_deadline_ms", &self.hard_deadline_ms)
            .field("systemd_scope", &self.systemd_scope)
            .finish()
    }
}

/// Parameters required to adopt a still-running detached mount supervisor after a Calcifer restart.
#[derive(Clone)]
pub struct AdoptedMount {
    pub backing: PathBuf,
    pub view: PathBuf,
    pub runtime: PathBuf,
    pub socket_path: PathBuf,
    pub record_path: PathBuf,
    pub ctl_token: Zeroizing<String>,
    pub supervisor_birth: platform::process::Birth,
}

impl fmt::Debug for AdoptedMount {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AdoptedMount")
            .field("backing", &self.backing)
            .field("view", &self.view)
            .field("runtime", &self.runtime)
            .field("socket_path", &self.socket_path)
            .field("record_path", &self.record_path)
            .field("ctl_token", &"[REDACTED]")
            .field("supervisor_birth", &self.supervisor_birth)
            .finish()
    }
}

/// Snapshot reported by a detached supervisor on `ATTACH` and `STATUS`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SupervisorStatus {
    pub mounted: bool,
    pub idle_deadline_ms: Option<i64>,
    pub hard_deadline_ms: Option<i64>,
    pub held: u8,
    pub supervisor_pid: u32,
}

/// Internal RPC handle kept by a [`super::Mounted`] attached to a detached supervisor.
pub(crate) struct DetachedControl {
    pub(crate) socket_path: PathBuf,
    pub(crate) record_path: PathBuf,
    pub(crate) ctl_token: Zeroizing<String>,
}

/// Computes the local control IPC path for a detached mount supervisor.
///
/// On Unix, Unix domain socket paths (`sun_path`) are capped (~104 bytes on macOS, 108 on Linux).
/// When `<vault_mounts_dir>/<mount_nonce>.sock` exceeds 96 bytes, falls back to a private `0o700`
/// directory `/tmp/cozy-vault-<euid>/` verified to be a real directory owned by the effective UID.
pub fn control_socket_path(vault_mounts_dir: &Path, mount_nonce: &str) -> Result<PathBuf> {
    if mount_nonce.is_empty()
        || mount_nonce.len() > 64
        || !mount_nonce.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Err(Error::Invalid("invalid vault mount nonce"));
    }
    let candidate = vault_mounts_dir.join(format!("{mount_nonce}.sock"));
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
        if candidate.as_os_str().as_bytes().len() > 96 {
            let euid = platform::process::effective_uid();
            let dir = PathBuf::from(format!("/tmp/cozy-vault-{euid}"));
            match fs::symlink_metadata(&dir) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() || !meta.is_dir() {
                        return Err(Error::Invalid(
                            "fallback vault socket directory is not a real directory",
                        ));
                    }
                    if meta.uid() != euid {
                        return Err(Error::Invalid(
                            "fallback vault socket directory is owned by another user",
                        ));
                    }
                    if meta.mode() & 0o077 != 0 {
                        fs::set_permissions(&dir, fs::Permissions::from_mode(0o700))
                            .map_err(io_error("protect fallback vault socket directory"))?;
                    }
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => {
                    let mut builder = fs::DirBuilder::new();
                    builder.mode(0o700);
                    match builder.create(&dir) {
                        Ok(()) => {}
                        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {}
                        Err(err) => {
                            return Err(io_error("create fallback vault socket directory")(err));
                        }
                    }
                    let meta = fs::symlink_metadata(&dir)
                        .map_err(io_error("verify fallback vault socket directory"))?;
                    if meta.file_type().is_symlink() || !meta.is_dir() || meta.uid() != euid {
                        return Err(Error::Invalid(
                            "fallback vault socket directory failed ownership check",
                        ));
                    }
                    if meta.mode() & 0o077 != 0 {
                        fs::set_permissions(&dir, fs::Permissions::from_mode(0o700))
                            .map_err(io_error("protect fallback vault socket directory"))?;
                    }
                }
                Err(error) => return Err(io_error("inspect fallback vault socket directory")(error)),
            }
            return Ok(dir.join(format!("{mount_nonce}.sock")));
        }
    }
    Ok(candidate)
}

pub(crate) fn validate_ctl_token(token: &str) -> Result<()> {
    if token.len() != 64 || !token.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(Error::Invalid("invalid supervisor control token"));
    }
    Ok(())
}

fn token_digest(token: &str) -> [u8; 32] {
    Sha256::digest(token.as_bytes()).into()
}

fn token_matches(expected: &[u8; 32], presented: &str) -> bool {
    let presented: [u8; 32] = Sha256::digest(presented.as_bytes()).into();
    presented
        .iter()
        .zip(expected)
        .fold(0u8, |diff, (a, b)| diff | (a ^ b))
        == 0
}

pub(crate) fn fmt_opt_ms(value: Option<i64>) -> String {
    value.map_or_else(|| "none".to_owned(), |v| v.to_string())
}

fn parse_opt_ms(word: &str) -> Option<Option<i64>> {
    if word == "none" {
        Some(None)
    } else {
        word.parse::<i64>().ok().map(Some)
    }
}

fn fmt_boot_id(boot_id: &str) -> &str {
    if boot_id.is_empty() { "-" } else { boot_id }
}

fn parse_boot_id(word: &str) -> String {
    if word == "-" {
        String::new()
    } else {
        word.to_owned()
    }
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}

fn ms_to_system_time(ms: i64) -> SystemTime {
    if ms <= 0 {
        UNIX_EPOCH
    } else {
        UNIX_EPOCH + Duration::from_millis(ms as u64)
    }
}

fn min_opt(a: Option<i64>, b: Option<i64>) -> Option<i64> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (x, y) => x.or(y),
    }
}

fn effective_deadline_ms(
    controller_alive: bool,
    held: u8,
    idle_deadline_ms: Option<i64>,
    hard_deadline_ms: Option<i64>,
) -> Option<i64> {
    if controller_alive {
        match held {
            HELD_WORKING => None,
            HELD_WAITING => hard_deadline_ms,
            _ => min_opt(idle_deadline_ms, hard_deadline_ms),
        }
    } else {
        min_opt(idle_deadline_ms, hard_deadline_ms)
    }
}

fn parse_status_fields(fields: &str) -> Result<SupervisorStatus> {
    let mut mounted = None;
    let mut idle_deadline_ms = None;
    let mut hard_deadline_ms = None;
    let mut held = None;
    let mut supervisor_pid = None;
    for pair in fields.split_whitespace() {
        let Some((key, val)) = pair.split_once('=') else {
            return Err(Error::Invalid("malformed supervisor status response"));
        };
        match key {
            "mounted" => {
                mounted = match val {
                    "0" => Some(false),
                    "1" => Some(true),
                    _ => return Err(Error::Invalid("malformed supervisor status response")),
                };
            }
            "idle" => {
                idle_deadline_ms = Some(
                    parse_opt_ms(val)
                        .ok_or(Error::Invalid("malformed supervisor status response"))?,
                );
            }
            "hard" => {
                hard_deadline_ms = Some(
                    parse_opt_ms(val)
                        .ok_or(Error::Invalid("malformed supervisor status response"))?,
                );
            }
            "held" => {
                let h = val
                    .parse::<u8>()
                    .ok()
                    .filter(|&h| h <= HELD_WORKING)
                    .ok_or(Error::Invalid("malformed supervisor status response"))?;
                held = Some(h);
            }
            "pid" => {
                supervisor_pid = Some(
                    val.parse::<u32>()
                        .map_err(|_| Error::Invalid("malformed supervisor status response"))?,
                );
            }
            _ => {}
        }
    }
    Ok(SupervisorStatus {
        mounted: mounted.ok_or(Error::Invalid("malformed supervisor status response"))?,
        idle_deadline_ms: idle_deadline_ms
            .ok_or(Error::Invalid("malformed supervisor status response"))?,
        hard_deadline_ms: hard_deadline_ms
            .ok_or(Error::Invalid("malformed supervisor status response"))?,
        held: held.ok_or(Error::Invalid("malformed supervisor status response"))?,
        supervisor_pid: supervisor_pid
            .ok_or(Error::Invalid("malformed supervisor status response"))?,
    })
}

fn format_status(status: &SupervisorStatus) -> String {
    format!(
        "OK mounted={} idle={} hard={} held={} pid={}",
        if status.mounted { 1 } else { 0 },
        fmt_opt_ms(status.idle_deadline_ms),
        fmt_opt_ms(status.hard_deadline_ms),
        status.held,
        status.supervisor_pid,
    )
}

fn read_bounded_line(
    stream: &mut platform::ipc::LocalStream,
) -> io::Result<Option<Zeroizing<String>>> {
    let mut reader = BufReader::new(stream.take((MAX_RPC_LINE + 1) as u64));
    let mut line = Zeroizing::new(String::new());
    let n = reader.read_line(&mut line)?;
    if n == 0 {
        return Ok(None);
    }
    if line.len() > MAX_RPC_LINE || !line.ends_with('\n') {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "control RPC line exceeded maximum length or lacked terminator",
        ));
    }
    while line.ends_with('\n') || line.ends_with('\r') {
        line.pop();
    }
    Ok(Some(line))
}

fn rpc_call(
    socket_path: &Path,
    ctl_token: &str,
    command: &str,
    read_timeout: Duration,
) -> Result<String> {
    let mut stream = platform::ipc::connect(socket_path)?;
    stream
        .set_read_timeout(Some(read_timeout))
        .map_err(io_error("configure supervisor control timeout"))?;
    stream
        .set_write_timeout(Some(RPC_TIMEOUT))
        .map_err(io_error("configure supervisor control timeout"))?;
    let wire = Zeroizing::new(format!("{ctl_token} {command}\n"));
    stream
        .write_all(wire.as_bytes())
        .and_then(|()| stream.flush())
        .map_err(io_error("send supervisor control request"))?;
    let reply = read_bounded_line(&mut stream)
        .map_err(io_error("read supervisor control response"))?
        .ok_or(Error::Invalid(
            "the mount supervisor closed its control connection without replying",
        ))?;
    Ok((*reply).clone())
}

impl DetachedControl {
    pub(crate) fn attach(&self, birth: &platform::process::Birth) -> Result<SupervisorStatus> {
        let cmd = format!(
            "ATTACH {} {} {}",
            birth.pid,
            birth.start_ticks,
            fmt_boot_id(&birth.boot_id)
        );
        let reply = rpc_call(&self.socket_path, &self.ctl_token, &cmd, RPC_TIMEOUT)?;
        let fields = reply
            .strip_prefix("OK ")
            .ok_or(Error::Invalid("supervisor refused ATTACH"))?;
        parse_status_fields(fields)
    }

    pub(crate) fn status(&self) -> Result<SupervisorStatus> {
        let reply = rpc_call(&self.socket_path, &self.ctl_token, "STATUS", RPC_TIMEOUT)?;
        let fields = reply
            .strip_prefix("OK ")
            .ok_or(Error::Invalid("supervisor refused STATUS"))?;
        parse_status_fields(fields)
    }

    pub(crate) fn touch(
        &self,
        idle_deadline_ms: Option<i64>,
        hard_deadline_ms: Option<i64>,
        held: u8,
    ) -> Result<()> {
        let cmd = format!(
            "TOUCH {} {} {}",
            fmt_opt_ms(idle_deadline_ms),
            fmt_opt_ms(hard_deadline_ms),
            held.min(HELD_WORKING)
        );
        let reply = rpc_call(&self.socket_path, &self.ctl_token, &cmd, RPC_TIMEOUT)?;
        if reply == "OK" {
            Ok(())
        } else {
            Err(Error::Invalid("supervisor refused TOUCH"))
        }
    }

    pub(crate) fn reauth(
        &self,
        idle_timeout_s: u64,
        idle_deadline_ms: Option<i64>,
        hard_deadline_ms: Option<i64>,
    ) -> Result<()> {
        let cmd = format!(
            "REAUTH {} {} {}",
            idle_timeout_s,
            fmt_opt_ms(idle_deadline_ms),
            fmt_opt_ms(hard_deadline_ms)
        );
        let reply = rpc_call(&self.socket_path, &self.ctl_token, &cmd, RPC_TIMEOUT)?;
        if reply == "OK" {
            Ok(())
        } else {
            Err(Error::Invalid("supervisor refused REAUTH"))
        }
    }

    pub(crate) fn lock(&self, view: &Path, timeout: Duration) -> Result<()> {
        let reply = rpc_call(&self.socket_path, &self.ctl_token, "LOCK", timeout)?;
        if reply == "OK" {
            return Ok(());
        }
        if reply == "ERR busy" {
            return Err(Error::Busy(view.to_path_buf()));
        }
        Err(Error::Invalid("supervisor refused LOCK"))
    }

    pub(crate) fn end(&self, timeout: Duration) -> Result<()> {
        let reply = rpc_call(&self.socket_path, &self.ctl_token, "END", timeout)?;
        if reply == "OK" {
            Ok(())
        } else {
            Err(Error::Invalid("supervisor refused END"))
        }
    }
}

/// Backend operations implemented by both `securefs` (Linux/Windows) and native `apfs` (macOS).
pub(crate) trait DetachedBackend {
    fn view(&self) -> Option<&Path> {
        None
    }
    fn is_mounted(&mut self) -> Result<bool>;
    fn try_unmount(&mut self) -> Result<()>;
    fn force_teardown(&mut self);
    fn check_exited(&mut self) -> Result<bool>;
}

pub(crate) struct DetachedLoopConfig {
    pub(crate) listener: platform::ipc::LocalListener,
    pub(crate) token_digest: [u8; 32],
    pub(crate) parent: platform::process::Exact,
    pub(crate) child_pid: Option<u32>,
    pub(crate) idle_timeout_s: u64,
    pub(crate) idle_deadline_ms: Option<i64>,
    pub(crate) hard_deadline_ms: Option<i64>,
    pub(crate) guard: ViewGuard,
    pub(crate) socket_path: PathBuf,
    pub(crate) record_path: PathBuf,
    /// When `true` (production), spawns a `wait_session_exit()` thread for OS logout/shutdown.
    /// Unit tests set `false` so they do not leak process-global signal/console handlers.
    pub(crate) watch_os_exit: bool,
}

enum RpcRequest {
    Attach(platform::process::Birth),
    Status,
    Touch {
        idle_deadline_ms: Option<i64>,
        hard_deadline_ms: Option<i64>,
        held: u8,
    },
    Reauth {
        idle_timeout_s: u64,
        idle_deadline_ms: Option<i64>,
        hard_deadline_ms: Option<i64>,
    },
    Lock,
    End,
}

struct PendingRpc {
    request: RpcRequest,
    reply: mpsc::SyncSender<String>,
    flushed: mpsc::Receiver<()>,
}

enum Event {
    Rpc(PendingRpc),
    ControllerExited(u64),
    Alarm,
    OsExit(Option<platform::process::SessionExitGuard>),
    ChildExited,
    Mounts,
}

fn parse_rpc(line: &str, expected_digest: &[u8; 32]) -> std::result::Result<RpcRequest, &'static str> {
    let mut parts = line.split_whitespace();
    let presented = parts.next().ok_or("bad_request")?;
    if !token_matches(expected_digest, presented) {
        return Err("unauthorized");
    }
    let verb = parts.next().ok_or("bad_request")?;
    match verb {
        "ATTACH" => {
            let pid = parts
                .next()
                .and_then(|s| s.parse::<u32>().ok())
                .ok_or("bad_request")?;
            let start_ticks = parts
                .next()
                .and_then(|s| s.parse::<u64>().ok())
                .ok_or("bad_request")?;
            let boot_id = parts.next().map(parse_boot_id).ok_or("bad_request")?;
            if parts.next().is_some() {
                return Err("bad_request");
            }
            Ok(RpcRequest::Attach(platform::process::Birth {
                pid,
                boot_id,
                start_ticks,
            }))
        }
        "STATUS" => {
            if parts.next().is_some() {
                return Err("bad_request");
            }
            Ok(RpcRequest::Status)
        }
        "TOUCH" => {
            let idle = parts.next().and_then(parse_opt_ms).ok_or("bad_request")?;
            let hard = parts.next().and_then(parse_opt_ms).ok_or("bad_request")?;
            let held = parts
                .next()
                .and_then(|s| s.parse::<u8>().ok())
                .filter(|&h| h <= HELD_WORKING)
                .ok_or("bad_request")?;
            if parts.next().is_some() {
                return Err("bad_request");
            }
            Ok(RpcRequest::Touch {
                idle_deadline_ms: idle,
                hard_deadline_ms: hard,
                held,
            })
        }
        "REAUTH" => {
            let idle_timeout_s = parts
                .next()
                .and_then(|s| s.parse::<u64>().ok())
                .ok_or("bad_request")?;
            let idle = parts.next().and_then(parse_opt_ms).ok_or("bad_request")?;
            let hard = parts.next().and_then(parse_opt_ms).ok_or("bad_request")?;
            if parts.next().is_some() {
                return Err("bad_request");
            }
            Ok(RpcRequest::Reauth {
                idle_timeout_s,
                idle_deadline_ms: idle,
                hard_deadline_ms: hard,
            })
        }
        "LOCK" => {
            if parts.next().is_some() {
                return Err("bad_request");
            }
            Ok(RpcRequest::Lock)
        }
        "END" => {
            if parts.next().is_some() {
                return Err("bad_request");
            }
            Ok(RpcRequest::End)
        }
        _ => Err("unknown_command"),
    }
}

struct DetachedCleanup {
    socket_path: PathBuf,
    record_path: PathBuf,
}

impl DetachedCleanup {
    fn clean_now(&self) {
        let _ = fs::remove_file(&self.socket_path);
        let _ = fs::remove_file(&self.record_path);
    }
}

impl Drop for DetachedCleanup {
    fn drop(&mut self) {
        self.clean_now();
    }
}

pub(crate) fn run_detached_loop(
    config: DetachedLoopConfig,
    backend: &mut dyn DetachedBackend,
) -> Result<()> {
    let DetachedLoopConfig {
        listener,
        token_digest,
        parent,
        child_pid,
        mut idle_timeout_s,
        mut idle_deadline_ms,
        mut hard_deadline_ms,
        guard,
        socket_path,
        record_path,
        watch_os_exit,
    } = config;
    let cleanup = DetachedCleanup {
        socket_path,
        record_path,
    };
    let (tx, rx) = mpsc::channel::<Event>();
    let shutdown = Arc::new(AtomicBool::new(false));

    // OS session-exit watcher (SIGTERM/SIGHUP/SIGINT on Unix; CTRL_LOGOFF/CTRL_SHUTDOWN on Windows).
    if watch_os_exit {
        let tx = tx.clone();
        thread::spawn(move || {
            let guard = platform::process::wait_session_exit().ok();
            let _ = tx.send(Event::OsExit(guard));
        });
    }

    // Initial controller-exit watcher (generation 1).
    let mut controller_gen: u64 = 1;
    let mut controller_alive = true;
    {
        let tx = tx.clone();
        thread::spawn(move || {
            let _ = parent.wait();
            let _ = tx.send(Event::ControllerExited(1));
        });
    }

    // Optional securefs child-exit watcher.
    if let Some(pid) = child_pid {
        let exact = platform::process::Birth::of(pid)
            .and_then(|birth| platform::process::Exact::open(&birth))?;
        let tx = tx.clone();
        thread::spawn(move || {
            if let Some(exact) = exact {
                let _ = exact.wait();
            }
            let _ = tx.send(Event::ChildExited);
        });
    }

    // Kernel mount-table change watcher (Linux/macOS).
    if let Ok(changes) = platform::mounts::Changes::new() {
        let tx = tx.clone();
        thread::spawn(move || {
            while changes.wait().is_ok() && tx.send(Event::Mounts).is_ok() {}
        });
    }

    // Alarm thread backed by `platform::alarm::Alarm` (handles suspend & wall-clock jumps).
    let alarm = Arc::new(platform::alarm::Alarm::new()?);
    let alarm_state: Arc<Mutex<(u64, Option<SystemTime>)>> = Arc::new(Mutex::new((0, None)));
    {
        let alarm = alarm.clone();
        let alarm_state = alarm_state.clone();
        let shutdown = shutdown.clone();
        let tx = tx.clone();
        thread::spawn(move || {
            loop {
                if shutdown.load(Ordering::Acquire) {
                    return;
                }
                let (seen_gen, target) = *alarm_state.lock().unwrap_or_else(PoisonError::into_inner);
                match alarm.wait(target) {
                    Ok(true) => {
                        {
                            let mut state = alarm_state.lock().unwrap_or_else(PoisonError::into_inner);
                            if state.0 == seen_gen {
                                state.1 = None;
                            }
                        }
                        if tx.send(Event::Alarm).is_err() {
                            return;
                        }
                    }
                    Ok(false) => {
                        if shutdown.load(Ordering::Acquire) {
                            return;
                        }
                    }
                    Err(_) => {
                        thread::sleep(Duration::from_secs(1));
                        if tx.send(Event::Alarm).is_err() {
                            return;
                        }
                    }
                }
            }
        });
    }

    // Control RPC accept loop.
    {
        let tx = tx.clone();
        let shutdown = shutdown.clone();
        let in_flight = Arc::new(AtomicUsize::new(0));
        thread::spawn(move || {
            while !shutdown.load(Ordering::Acquire) {
                let Ok(stream) = listener.accept() else {
                    if shutdown.load(Ordering::Acquire) {
                        break;
                    }
                    thread::sleep(Duration::from_millis(50));
                    continue;
                };
                if in_flight.fetch_add(1, Ordering::AcqRel) >= MAX_RPC_CONCURRENCY {
                    in_flight.fetch_sub(1, Ordering::AcqRel);
                    let mut stream = stream;
                    let _ = stream.set_write_timeout(Some(RPC_TIMEOUT));
                    let _ = stream.write_all(b"ERR busy\n");
                    continue;
                }
                let tx = tx.clone();
                let in_flight = in_flight.clone();
                thread::spawn(move || {
                    struct Active(Arc<AtomicUsize>);
                    impl Drop for Active {
                        fn drop(&mut self) {
                            self.0.fetch_sub(1, Ordering::AcqRel);
                        }
                    }
                    let _active = Active(in_flight);
                    let mut stream = stream;
                    let _ = stream.set_read_timeout(Some(RPC_TIMEOUT));
                    let _ = stream.set_write_timeout(Some(RPC_TIMEOUT));
                    let line = match read_bounded_line(&mut stream) {
                        Ok(Some(line)) => line,
                        Ok(None) => return,
                        Err(_) => {
                            let _ = stream.write_all(b"ERR bad_request\n");
                            return;
                        }
                    };
                    let request = match parse_rpc(&line, &token_digest) {
                        Ok(request) => request,
                        Err(code) => {
                            let _ = stream.write_all(format!("ERR {code}\n").as_bytes());
                            return;
                        }
                    };
                    let (reply_tx, reply_rx) = mpsc::sync_channel::<String>(1);
                    let (flushed_tx, flushed_rx) = mpsc::sync_channel::<()>(1);
                    if tx
                        .send(Event::Rpc(PendingRpc {
                            request,
                            reply: reply_tx,
                            flushed: flushed_rx,
                        }))
                        .is_err()
                    {
                        let _ = stream.write_all(b"ERR exiting\n");
                        return;
                    }
                    if let Ok(reply) = reply_rx.recv() {
                        let _ = stream.write_all(format!("{reply}\n").as_bytes());
                        let _ = stream.flush();
                        let _ = flushed_tx.send(());
                    }
                });
            }
        });
    }

    let mut held: u8 = HELD_NOTHING;
    let mut work_held_on_controller_exit = false;
    let mut grace_until: Option<SystemTime> = None;

    let arm = |alarm: &platform::alarm::Alarm,
               alarm_state: &Mutex<(u64, Option<SystemTime>)>,
               next: Option<SystemTime>| {
        let mut state = alarm_state.lock().unwrap_or_else(PoisonError::into_inner);
        state.0 = state.0.wrapping_add(1);
        state.1 = next;
        drop(state);
        alarm.wake();
    };

    let compute_next_alarm = |controller_alive: bool,
                              held: u8,
                              idle_deadline_ms: Option<i64>,
                              hard_deadline_ms: Option<i64>,
                              grace_until: Option<SystemTime>|
     -> Option<SystemTime> {
        if let Some(grace) = grace_until {
            return Some(grace);
        }
        effective_deadline_ms(controller_alive, held, idle_deadline_ms, hard_deadline_ms)
            .map(ms_to_system_time)
    };

    // Arm initial alarm before entering the event loop.
    arm(
        &alarm,
        &alarm_state,
        compute_next_alarm(
            controller_alive,
            held,
            idle_deadline_ms,
            hard_deadline_ms,
            grace_until,
        ),
    );

    loop {
        let Ok(event) = rx.recv() else {
            backend.force_teardown();
            let _ = guard.seal();
            cleanup.clean_now();
            shutdown.store(true, Ordering::Release);
            alarm.wake();
            return Ok(());
        };
        match event {
            Event::ChildExited => {
                if backend.check_exited()? {
                    backend.force_teardown();
                    let _ = guard.seal();
                    cleanup.clean_now();
                    shutdown.store(true, Ordering::Release);
                    alarm.wake();
                    return Ok(());
                }
            }
            Event::Mounts => {
                if !backend.is_mounted().unwrap_or(true) || backend.check_exited()? {
                    backend.force_teardown();
                    let _ = guard.seal();
                    cleanup.clean_now();
                    shutdown.store(true, Ordering::Release);
                    alarm.wake();
                    return Ok(());
                }
            }
            Event::OsExit(os_exit_guard) => {
                backend.force_teardown();
                let _ = guard.seal();
                cleanup.clean_now();
                shutdown.store(true, Ordering::Release);
                alarm.wake();
                // Drop guard AFTER teardown + seal + cleanup so Windows csrss.exe waits for us.
                drop(os_exit_guard);
                return Ok(());
            }
            Event::ControllerExited(generation) => {
                if generation != controller_gen {
                    continue;
                }
                let prev_held = held;
                controller_alive = false;
                grace_until = None;
                if prev_held == HELD_WORKING && idle_timeout_s > 0 {
                    let refreshed = now_ms().saturating_add(
                        i64::try_from(idle_timeout_s)
                            .unwrap_or(i64::MAX)
                            .saturating_mul(1000),
                    );
                    idle_deadline_ms = Some(match hard_deadline_ms {
                        Some(hard) => refreshed.min(hard),
                        None => refreshed,
                    });
                }
                held = HELD_NOTHING;
                // Cl-1377: if active/queued work was holding the session when Calcifer exited,
                // honour work in progress until a controller re-attaches OR the work finishes
                // releasing open files in the mount (never unmount under an active run at 30 s).
                if prev_held != HELD_NOTHING {
                    work_held_on_controller_exit = true;
                    let eff = effective_deadline_ms(
                        controller_alive,
                        held,
                        idle_deadline_ms,
                        hard_deadline_ms,
                    );
                    let min_grace_ms = now_ms().saturating_add(
                        i64::try_from(CONTROLLER_RESTART_MIN_GRACE.as_millis()).unwrap_or(i64::MAX),
                    );
                    if eff.is_some_and(|dl| dl < min_grace_ms) {
                        grace_until = Some(SystemTime::now() + CONTROLLER_RESTART_MIN_GRACE);
                    }
                } else {
                    work_held_on_controller_exit = false;
                }
                arm(
                    &alarm,
                    &alarm_state,
                    compute_next_alarm(
                        controller_alive,
                        held,
                        idle_deadline_ms,
                        hard_deadline_ms,
                        grace_until,
                    ),
                );
            }
            Event::Alarm => {
                let eff = effective_deadline_ms(
                    controller_alive,
                    held,
                    idle_deadline_ms,
                    hard_deadline_ms,
                );
                let Some(deadline_ms) = eff else {
                    grace_until = None;
                    arm(&alarm, &alarm_state, None);
                    continue;
                };
                if now_ms() < deadline_ms {
                    // Not yet reached (e.g. clock adjusted or woken early): re-arm.
                    grace_until = None;
                    arm(&alarm, &alarm_state, Some(ms_to_system_time(deadline_ms)));
                    continue;
                }
                if let Some(target) = grace_until {
                    if SystemTime::now() < target {
                        arm(&alarm, &alarm_state, Some(target));
                        continue;
                    }
                } else if controller_alive {
                    let target = SystemTime::now() + CONTROLLER_GRACE;
                    grace_until = Some(target);
                    arm(&alarm, &alarm_state, Some(target));
                    continue;
                }
                if controller_alive {
                    // Deadman grace elapsed without Calcifer locking: force teardown.
                    backend.force_teardown();
                    let _ = guard.seal();
                    cleanup.clean_now();
                    shutdown.store(true, Ordering::Release);
                    alarm.wake();
                    return Ok(());
                }
                // No controller attached and deadline elapsed: if active work was holding this
                // mount when Calcifer exited, keep it mounted while processes still hold open
                // files in the mount (or clean unmount reports Busy) so a slow Calcifer restart
                // never unmounts under a running job (cl-1377).
                if work_held_on_controller_exit
                    && backend.view().is_some_and(mount_in_use)
                {
                    let next = SystemTime::now() + WORK_IN_USE_RECHECK;
                    grace_until = Some(next);
                    arm(&alarm, &alarm_state, Some(next));
                    continue;
                }
                let began = Instant::now();
                let mut unmounted = false;
                let mut busy_under_work = false;
                loop {
                    match backend.try_unmount() {
                        Ok(()) => {
                            unmounted = true;
                            break;
                        }
                        Err(Error::Busy(_)) if work_held_on_controller_exit => {
                            busy_under_work = true;
                            break;
                        }
                        Err(Error::Busy(_)) if began.elapsed() < BUSY_RETRY_WINDOW => {
                            thread::sleep(BUSY_RETRY_INTERVAL);
                        }
                        Err(_) => break,
                    }
                }
                if busy_under_work {
                    let next = SystemTime::now() + WORK_IN_USE_RECHECK;
                    grace_until = Some(next);
                    arm(&alarm, &alarm_state, Some(next));
                    continue;
                }
                if !unmounted {
                    backend.force_teardown();
                }
                let _ = guard.seal();
                cleanup.clean_now();
                shutdown.store(true, Ordering::Release);
                alarm.wake();
                return Ok(());
            }
            Event::Rpc(pending) => match pending.request {
                RpcRequest::Attach(birth) => {
                    match platform::process::Exact::open(&birth) {
                        Ok(Some(exact)) => {
                            controller_gen = controller_gen.wrapping_add(1);
                            let generation = controller_gen;
                            controller_alive = true;
                            work_held_on_controller_exit = false;
                            grace_until = None;
                            let tx = tx.clone();
                            thread::spawn(move || {
                                let _ = exact.wait();
                                let _ = tx.send(Event::ControllerExited(generation));
                            });
                            arm(
                                &alarm,
                                &alarm_state,
                                compute_next_alarm(
                                    controller_alive,
                                    held,
                                    idle_deadline_ms,
                                    hard_deadline_ms,
                                    grace_until,
                                ),
                            );
                            let status = SupervisorStatus {
                                mounted: backend.is_mounted().unwrap_or(false),
                                idle_deadline_ms,
                                hard_deadline_ms,
                                held,
                                supervisor_pid: std::process::id(),
                            };
                            let _ = pending.reply.send(format_status(&status));
                        }
                        Ok(None) => {
                            let _ = pending.reply.send("ERR controller_gone".to_owned());
                        }
                        Err(_) => {
                            let _ = pending.reply.send("ERR attach_failed".to_owned());
                        }
                    }
                }
                RpcRequest::Status => {
                    let status = SupervisorStatus {
                        mounted: backend.is_mounted().unwrap_or(false),
                        idle_deadline_ms,
                        hard_deadline_ms,
                        held,
                        supervisor_pid: std::process::id(),
                    };
                    let _ = pending.reply.send(format_status(&status));
                }
                RpcRequest::Touch {
                    idle_deadline_ms: next_idle,
                    hard_deadline_ms: next_hard,
                    held: next_held,
                } => {
                    idle_deadline_ms = next_idle;
                    hard_deadline_ms = next_hard;
                    held = next_held;
                    let eff = effective_deadline_ms(
                        controller_alive,
                        held,
                        idle_deadline_ms,
                        hard_deadline_ms,
                    );
                    if eff.is_none_or(|ms| now_ms() < ms) {
                        grace_until = None;
                    }
                    arm(
                        &alarm,
                        &alarm_state,
                        compute_next_alarm(
                            controller_alive,
                            held,
                            idle_deadline_ms,
                            hard_deadline_ms,
                            grace_until,
                        ),
                    );
                    let _ = pending.reply.send("OK".to_owned());
                }
                RpcRequest::Reauth {
                    idle_timeout_s: next_idle_s,
                    idle_deadline_ms: next_idle,
                    hard_deadline_ms: next_hard,
                } => {
                    idle_timeout_s = next_idle_s;
                    idle_deadline_ms = next_idle;
                    hard_deadline_ms = next_hard;
                    held = HELD_NOTHING;
                    grace_until = None;
                    arm(
                        &alarm,
                        &alarm_state,
                        compute_next_alarm(
                            controller_alive,
                            held,
                            idle_deadline_ms,
                            hard_deadline_ms,
                            grace_until,
                        ),
                    );
                    let _ = pending.reply.send("OK".to_owned());
                }
                RpcRequest::Lock => match backend.try_unmount() {
                    Ok(()) => {
                        let _ = guard.seal();
                        cleanup.clean_now();
                        shutdown.store(true, Ordering::Release);
                        alarm.wake();
                        let _ = pending.reply.send("OK".to_owned());
                        let _ = pending.flushed.recv_timeout(Duration::from_secs(1));
                        return Ok(());
                    }
                    Err(Error::Busy(_)) => {
                        let _ = pending.reply.send("ERR busy".to_owned());
                    }
                    Err(_) => {
                        let _ = pending.reply.send("ERR unmount_failed".to_owned());
                    }
                },
                RpcRequest::End => {
                    backend.force_teardown();
                    let _ = guard.seal();
                    cleanup.clean_now();
                    shutdown.store(true, Ordering::Release);
                    alarm.wake();
                    let _ = pending.reply.send("OK".to_owned());
                    let _ = pending.flushed.recv_timeout(Duration::from_secs(1));
                    return Ok(());
                }
            },
        }
    }
}

struct SecurefsBackend {
    child: OwnedChild,
    provider: Provider,
    view: PathBuf,
}

impl DetachedBackend for SecurefsBackend {
    fn view(&self) -> Option<&Path> {
        Some(&self.view)
    }

    fn is_mounted(&mut self) -> Result<bool> {
        self.child.identity.is_current(&self.provider, &self.view)
    }

    fn try_unmount(&mut self) -> Result<()> {
        if self.is_mounted()? {
            self.provider.unmount(&self.view)?;
        }
        // After clean unmount, securefs should exit promptly on its own; wait briefly before killing.
        let began = Instant::now();
        while began.elapsed() < CONTROL_ACK {
            if self
                .child
                .child
                .try_wait()
                .map_err(io_error("read securefs status"))?
                .is_some()
            {
                self.child.identity.cleanup_dead(&self.view);
                return Ok(());
            }
            thread::sleep(Duration::from_millis(50));
        }
        let _ = self.child.child.kill();
        let _ = self.child.child.wait();
        self.child.identity.cleanup_dead(&self.view);
        Ok(())
    }

    fn force_teardown(&mut self) {
        self.child
            .identity
            .unmount_if_current(&self.provider, &self.view, Duration::from_secs(2));
        let _ = self.child.child.kill();
        let _ = self.child.child.wait();
        self.child.identity.cleanup_dead(&self.view);
    }

    fn check_exited(&mut self) -> Result<bool> {
        Ok(self
            .child
            .child
            .try_wait()
            .map_err(io_error("read securefs status"))?
            .is_some())
    }
}

/// Entrypoint for `ROLE_DETACHED` (`__cozy_vault_supervisor`).
pub(crate) fn supervise_detached(arguments: &[std::ffi::OsString]) -> Result<()> {
    platform::private_exec::disable_project_parent_dumps().map_err(|_| {
        Error::Invalid("cannot protect filesystem unlock material from process dumps")
    })?;
    // Block SIGTERM/SIGHUP/SIGINT BEFORE spawning any threads so only wait_session_exit receives them.
    platform::process::block_session_signals()?;
    if arguments.len() != 13 {
        return Err(Error::Invalid("invalid detached vault supervisor arguments"));
    }
    let number = |index: usize| {
        arguments[index]
            .to_str()
            .and_then(|value| value.parse::<u64>().ok())
            .ok_or(Error::Invalid("invalid detached vault supervisor argument"))
    };
    let provider = Provider::from_path(PathBuf::from(&arguments[0]))?;
    let backing = PathBuf::from(&arguments[1]);
    let view = PathBuf::from(&arguments[2]);
    let runtime = PathBuf::from(&arguments[3]);
    let socket_path = PathBuf::from(&arguments[4]);
    let record_path = PathBuf::from(&arguments[5]);
    let pid = u32::try_from(number(6)?)
        .map_err(|_| Error::Invalid("invalid detached vault supervisor parent"))?;
    let birth = platform::process::Birth {
        pid,
        start_ticks: number(7)?,
        boot_id: parse_boot_id(&arguments[8].to_string_lossy()),
    };
    let parent = platform::process::Exact::open(&birth)?.ok_or(Error::Invalid(
        "the filesystem controller has already exited",
    ))?;
    let idle_timeout_s = number(9)?;
    let idle_deadline_ms = arguments[10]
        .to_str()
        .and_then(parse_opt_ms)
        .ok_or(Error::Invalid("invalid detached vault idle deadline"))?;
    let hard_deadline_ms = arguments[11]
        .to_str()
        .and_then(parse_opt_ms)
        .ok_or(Error::Invalid("invalid detached vault hard deadline"))?;
    let read_only = arguments[12] == "1";

    // Read <43-byte-secret>\n then <64-hex-ctl_token>\n from stdin (never argv/env).
    let mut input = io::stdin();
    let mut secret = Zeroizing::new(vec![0u8; 44]);
    input
        .read_exact(&mut secret)
        .map_err(io_error("read filesystem unlock material"))?;
    if secret[43] != b'\n' {
        return Err(Error::Invalid("invalid filesystem unlock material"));
    }
    validate_secret(&secret[..43])?;
    let mut token_buf = Zeroizing::new(vec![0u8; 65]);
    input
        .read_exact(&mut token_buf)
        .map_err(io_error("read supervisor control token"))?;
    if token_buf[64] != b'\n' {
        return Err(Error::Invalid("invalid supervisor control token"));
    }
    let ctl_token = Zeroizing::new(
        String::from_utf8(token_buf[..64].to_vec())
            .map_err(|_| Error::Invalid("invalid supervisor control token"))?,
    );
    drop(token_buf);
    validate_ctl_token(&ctl_token)?;
    let digest = token_digest(&ctl_token);
    drop(ctl_token);
    drop(input);

    // Hold exclusive supervisor.lock for our entire lifetime so retire_orphaned_views skips us.
    let supervisor_lock = platform::lock::LockFile::new(runtime.join("supervisor.lock"));
    let _held_lock = supervisor_lock
        .try_lock(platform::lock::Kind::Exclusive)?
        .ok_or_else(|| Error::Busy(view.clone()))?;

    let guard = ViewGuard::prepare(&view)?;

    // Bind local control listener before mounting so readiness guarantees RPC is immediately reachable.
    if let Some(socket_dir) = socket_path.parent() {
        platform::durable::private_dir(socket_dir)?;
        sys::verify_socket_dir(socket_dir)?;
    }
    let _ = fs::remove_file(&socket_path);
    let listener = platform::ipc::LocalListener::bind(&socket_path)?;
    sys::protect_socket(&socket_path);

    if sys::is_native(&provider.ext) {
        return sys::serve_detached_native(sys::NativeDetachedRequest {
            provider,
            backing,
            view,
            secret,
            parent,
            guard,
            read_only,
            listener,
            token_digest: digest,
            idle_timeout_s,
            idle_deadline_ms,
            hard_deadline_ms,
            socket_path,
            record_path,
        });
    }

    let mut command = provider.command("mount");
    // Child securefs must NOT inherit our blocked session signal mask.
    platform::process::reset_child_signals(&mut command);
    sys::configure_securefs_mount(&mut command)?;
    if read_only {
        command.args(["-o", "ro"]);
    }
    command.arg(&backing).arg(helper_view(&view));
    let mut child = OwnedChild {
        child: command
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .map_err(io_error("start securefs"))?,
        view: view.clone(),
        identity: sys::ChildIdentity::default(),
    };
    let mut provider_input = child
        .child
        .stdin
        .take()
        .ok_or(Error::Invalid("securefs stdin is unavailable"))?;
    provider_input
        .write_all(&secret)
        .map_err(io_error("unlock securefs"))?;
    drop(provider_input);
    drop(secret);

    let words = child.child.stderr.take().map(Words::listen);
    let child_pid = child.child.id();
    // Multiplex child exit and kernel mount changes on a single channel so early securefs
    // failures fail immediately with their real stderr instead of hanging in `changes.wait()`.
    enum StartupEvent {
        ChildExited,
        Mounts,
    }
    let (startup_tx, startup_rx) = mpsc::channel::<StartupEvent>();
    let startup_done = Arc::new(AtomicBool::new(false));
    {
        let exact = platform::process::Birth::of(child_pid)
            .and_then(|birth| platform::process::Exact::open(&birth))?;
        let tx = startup_tx.clone();
        thread::spawn(move || {
            if let Some(exact) = exact {
                let _ = exact.wait();
            }
            let _ = tx.send(StartupEvent::ChildExited);
        });
    }
    let has_mounts = if let Ok(changes) = platform::mounts::Changes::new() {
        let tx = startup_tx.clone();
        let done = startup_done.clone();
        thread::spawn(move || {
            while !done.load(Ordering::Acquire) && changes.wait().is_ok() {
                if tx.send(StartupEvent::Mounts).is_err() {
                    break;
                }
            }
        });
        true
    } else {
        false
    };
    drop(startup_tx);

    loop {
        if let Some(status) = child
            .child
            .try_wait()
            .map_err(io_error("read securefs status"))?
        {
            startup_done.store(true, Ordering::Release);
            let _ = fs::remove_file(&socket_path);
            let said = words.as_ref().map_or_else(Vec::new, Words::said);
            return Err(provider.failure_said("mount", status, &said));
        }
        if provider.is_mounted(&view).unwrap_or(false) {
            child.identity.capture(&provider, &view)?;
            guard.seal()?;
            if let Some(words) = &words {
                words.forget();
            }
            startup_done.store(true, Ordering::Release);
            break;
        }
        let next = if has_mounts {
            startup_rx.recv().map_err(|_| false)
        } else {
            startup_rx
                .recv_timeout(STARTUP_SAMPLE)
                .map_err(|e| e == mpsc::RecvTimeoutError::Timeout)
        };
        if matches!(next, Err(false)) {
            startup_done.store(true, Ordering::Release);
            let _ = fs::remove_file(&socket_path);
            return Err(Error::NotReady);
        }
    }
    drop(startup_rx);

    acknowledge()?;

    let mut backend = SecurefsBackend {
        child,
        provider,
        view,
    };
    run_detached_loop(
        DetachedLoopConfig {
            listener,
            token_digest: digest,
            parent,
            child_pid: Some(child_pid),
            idle_timeout_s,
            idle_deadline_ms,
            hard_deadline_ms,
            guard,
            socket_path,
            record_path,
            watch_os_exit: true,
        },
        &mut backend,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockBackend {
        mounted: Arc<AtomicBool>,
        busy: Arc<AtomicBool>,
        unmounted: Arc<AtomicBool>,
        forced: Arc<AtomicBool>,
    }

    impl DetachedBackend for MockBackend {
        fn is_mounted(&mut self) -> Result<bool> {
            Ok(self.mounted.load(Ordering::Acquire))
        }
        fn try_unmount(&mut self) -> Result<()> {
            if self.busy.load(Ordering::Acquire) {
                return Err(Error::Busy(PathBuf::from("/mock/view")));
            }
            self.unmounted.store(true, Ordering::Release);
            self.mounted.store(false, Ordering::Release);
            Ok(())
        }
        fn force_teardown(&mut self) {
            self.forced.store(true, Ordering::Release);
            self.mounted.store(false, Ordering::Release);
        }
        fn check_exited(&mut self) -> Result<bool> {
            Ok(false)
        }
    }

    fn fresh_token() -> Zeroizing<String> {
        let mut raw = [0u8; 32];
        getrandom::fill(&mut raw).unwrap();
        let mut s = String::with_capacity(64);
        for b in raw {
            use std::fmt::Write as _;
            let _ = write!(&mut s, "{b:02x}");
        }
        Zeroizing::new(s)
    }

    #[test]
    fn rpc_auth_status_touch_reauth_lock_busy_and_clean_exit() {
        let dir = std::env::temp_dir().join(format!("cozy-rpc-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let view = dir.join("view");
        let socket_path = dir.join("ctl.sock");
        let record_path = dir.join("rec.json");
        fs::write(&record_path, b"{}").unwrap();
        let guard = ViewGuard::for_test(&view).unwrap();
        let listener = platform::ipc::LocalListener::bind(&socket_path).unwrap();
        let token = fresh_token();
        let digest = token_digest(&token);
        let parent = platform::process::Exact::open(&platform::process::Birth::own().unwrap())
            .unwrap()
            .unwrap();

        let mounted = Arc::new(AtomicBool::new(true));
        let busy = Arc::new(AtomicBool::new(true));
        let unmounted = Arc::new(AtomicBool::new(false));
        let forced = Arc::new(AtomicBool::new(false));

        let mut backend = MockBackend {
            mounted: mounted.clone(),
            busy: busy.clone(),
            unmounted: unmounted.clone(),
            forced: forced.clone(),
        };
        let sock_clone = socket_path.clone();
        let rec_clone = record_path.clone();
        let handle = thread::spawn(move || {
            run_detached_loop(
                DetachedLoopConfig {
                    listener,
                    token_digest: digest,
                    parent,
                    child_pid: None,
                    idle_timeout_s: 600,
                    idle_deadline_ms: Some(now_ms() + 600_000),
                    hard_deadline_ms: None,
                    guard,
                    socket_path: sock_clone,
                    record_path: rec_clone,
                    watch_os_exit: false,
                },
                &mut backend,
            )
            .unwrap();
        });

        let ctl = DetachedControl {
            socket_path: socket_path.clone(),
            record_path: record_path.clone(),
            ctl_token: token.clone(),
        };

        // Wrong token must be rejected.
        let bad_token = fresh_token();
        let reply = rpc_call(&socket_path, &bad_token, "STATUS", RPC_TIMEOUT).unwrap();
        assert_eq!(reply, "ERR unauthorized");

        // Valid STATUS succeeds.
        let st = ctl.status().unwrap();
        assert!(st.mounted);
        assert_eq!(st.held, HELD_NOTHING);
        assert_eq!(st.supervisor_pid, std::process::id());

        // TOUCH updates deadlines & held state.
        let new_idle = Some(now_ms() + 120_000);
        let new_hard = Some(now_ms() + 300_000);
        ctl.touch(new_idle, new_hard, HELD_WORKING).unwrap();
        let st2 = ctl.status().unwrap();
        assert_eq!(st2.idle_deadline_ms, new_idle);
        assert_eq!(st2.hard_deadline_ms, new_hard);
        assert_eq!(st2.held, HELD_WORKING);

        // REAUTH resets held and updates deadlines.
        let reauth_idle = Some(now_ms() + 900_000);
        ctl.reauth(900, reauth_idle, None).unwrap();
        let st3 = ctl.status().unwrap();
        assert_eq!(st3.idle_deadline_ms, reauth_idle);
        assert_eq!(st3.hard_deadline_ms, None);
        assert_eq!(st3.held, HELD_NOTHING);

        // LOCK while busy returns Error::Busy without tearing down.
        let err = ctl.lock(&view, Duration::from_secs(2)).unwrap_err();
        assert!(matches!(err, Error::Busy(_)));
        assert!(mounted.load(Ordering::Acquire));

        // LOCK once free succeeds, removes socket & record, and exits loop cleanly.
        busy.store(false, Ordering::Release);
        ctl.lock(&view, Duration::from_secs(2)).unwrap();
        handle.join().unwrap();
        assert!(unmounted.load(Ordering::Acquire));
        assert!(!forced.load(Ordering::Acquire));
        assert!(!socket_path.exists());
        assert!(!record_path.exists());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&view, fs::Permissions::from_mode(0o700));
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn self_enforces_deadline_when_controller_exits() {
        let dir = std::env::temp_dir().join(format!("cozy-deadline-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let view = dir.join("view");
        let socket_path = dir.join("ctl.sock");
        let record_path = dir.join("rec.json");
        fs::write(&record_path, b"{}").unwrap();
        let guard = ViewGuard::for_test(&view).unwrap();
        let listener = platform::ipc::LocalListener::bind(&socket_path).unwrap();
        let token = fresh_token();
        let digest = token_digest(&token);

        // Spawn a short-lived dummy controller child whose exit simulates Calcifer dying.
        let mut dummy = std::process::Command::new(if cfg!(windows) { "cmd" } else { "sh" });
        if cfg!(windows) {
            dummy.args(["/C", "exit 0"]);
        } else {
            dummy.args(["-c", "sleep 0.1"]);
        }
        let mut dummy_child = dummy.spawn().unwrap();
        let parent = platform::process::Birth::of(dummy_child.id())
            .and_then(|b| platform::process::Exact::open(&b))
            .unwrap()
            .unwrap();

        let mounted = Arc::new(AtomicBool::new(true));
        let unmounted = Arc::new(AtomicBool::new(false));
        let forced = Arc::new(AtomicBool::new(false));
        let mut backend = MockBackend {
            mounted: mounted.clone(),
            busy: Arc::new(AtomicBool::new(false)),
            unmounted: unmounted.clone(),
            forced: forced.clone(),
        };

        let deadline_ms = now_ms() + 300;
        let sock_clone = socket_path.clone();
        let rec_clone = record_path.clone();
        let handle = thread::spawn(move || {
            run_detached_loop(
                DetachedLoopConfig {
                    listener,
                    token_digest: digest,
                    parent,
                    child_pid: None,
                    idle_timeout_s: 1,
                    idle_deadline_ms: Some(deadline_ms),
                    hard_deadline_ms: Some(deadline_ms),
                    guard,
                    socket_path: sock_clone,
                    record_path: rec_clone,
                    watch_os_exit: false,
                },
                &mut backend,
            )
            .unwrap();
        });

        let _ = dummy_child.wait();
        // Loop must self-unmount once dummy controller exits and 300ms deadline elapses.
        handle.join().unwrap();
        assert!(unmounted.load(Ordering::Acquire));
        assert!(!mounted.load(Ordering::Acquire));
        assert!(!socket_path.exists());
        assert!(!record_path.exists());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&view, fs::Permissions::from_mode(0o700));
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn attach_replaces_controller_refreshes_idle_on_working_exit_and_end_forces_teardown() {
        let dir = std::env::temp_dir().join(format!("cozy-attach-end-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let view = dir.join("view");
        let socket_path = dir.join("ctl.sock");
        let record_path = dir.join("rec.json");
        fs::write(&record_path, b"{}").unwrap();
        let guard = ViewGuard::for_test(&view).unwrap();
        let listener = platform::ipc::LocalListener::bind(&socket_path).unwrap();
        let token = fresh_token();
        let digest = token_digest(&token);

        // Initial controller child that exits shortly after we mark HELD_WORKING.
        let mut child1 = if cfg!(windows) {
            let mut c = std::process::Command::new("cmd");
            c.args(["/C", "ping -n 2 127.0.0.1 >nul"]);
            c.spawn().unwrap()
        } else {
            std::process::Command::new("sh")
                .args(["-c", "sleep 0.2"])
                .spawn()
                .unwrap()
        };
        let parent = platform::process::Birth::of(child1.id())
            .and_then(|b| platform::process::Exact::open(&b))
            .unwrap()
            .unwrap();

        let mounted = Arc::new(AtomicBool::new(true));
        let forced = Arc::new(AtomicBool::new(false));
        let mut backend = MockBackend {
            mounted: mounted.clone(),
            busy: Arc::new(AtomicBool::new(true)),
            unmounted: Arc::new(AtomicBool::new(false)),
            forced: forced.clone(),
        };

        let hard_dl = now_ms() + 600_000;
        let old_idle_dl = now_ms() + 10_000;
        let sock_clone = socket_path.clone();
        let rec_clone = record_path.clone();
        let handle = thread::spawn(move || {
            run_detached_loop(
                DetachedLoopConfig {
                    listener,
                    token_digest: digest,
                    parent,
                    child_pid: None,
                    idle_timeout_s: 300,
                    idle_deadline_ms: Some(old_idle_dl),
                    hard_deadline_ms: Some(hard_dl),
                    guard,
                    socket_path: sock_clone,
                    record_path: rec_clone,
                    watch_os_exit: false,
                },
                &mut backend,
            )
            .unwrap();
        });

        let ctl = DetachedControl {
            socket_path: socket_path.clone(),
            record_path: record_path.clone(),
            ctl_token: token,
        };

        // Mark Working before child1 exits.
        ctl.touch(Some(old_idle_dl), Some(hard_dl), HELD_WORKING).unwrap();
        let _ = child1.wait();

        // Wait until supervisor observes child1 exit: held must clear to 0 and idle_deadline_ms
        // must refresh forward (~300s from now, capped by hard_dl).
        let wait_began = Instant::now();
        let refreshed = loop {
            let st = ctl.status().unwrap();
            if st.held == HELD_NOTHING {
                break st;
            }
            assert!(
                wait_began.elapsed() < Duration::from_secs(5),
                "supervisor did not observe ControllerExited"
            );
            thread::sleep(Duration::from_millis(25));
        };
        assert!(
            refreshed.idle_deadline_ms.unwrap() > old_idle_dl + 60_000,
            "Working controller exit must refresh idle_deadline_ms"
        );
        assert!(refreshed.idle_deadline_ms.unwrap() <= hard_dl);

        // New controller attaches via ATTACH.
        let attached = ctl.attach(&platform::process::Birth::own().unwrap()).unwrap();
        assert!(attached.mounted);
        assert_eq!(attached.supervisor_pid, std::process::id());

        // END forces teardown even while backend is busy.
        ctl.end(Duration::from_secs(2)).unwrap();
        handle.join().unwrap();
        assert!(forced.load(Ordering::Acquire));
        assert!(!mounted.load(Ordering::Acquire));
        assert!(!socket_path.exists());
        assert!(!record_path.exists());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&view, fs::Permissions::from_mode(0o700));
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn controller_exit_while_working_past_hard_deadline_grants_restart_grace_for_attach() {
        let dir = std::env::temp_dir().join(format!("cozy-grace-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let view = dir.join("view");
        let socket_path = dir.join("ctl.sock");
        let record_path = dir.join("rec.json");
        fs::write(&record_path, b"{}").unwrap();
        let guard = ViewGuard::for_test(&view).unwrap();
        let listener = platform::ipc::LocalListener::bind(&socket_path).unwrap();
        let token = fresh_token();
        let digest = token_digest(&token);

        let mut child1 = if cfg!(windows) {
            let mut c = std::process::Command::new("cmd");
            c.args(["/C", "ping -n 2 127.0.0.1 >nul"]);
            c.spawn().unwrap()
        } else {
            std::process::Command::new("sh")
                .args(["-c", "sleep 0.15"])
                .spawn()
                .unwrap()
        };
        let parent = platform::process::Birth::of(child1.id())
            .and_then(|b| platform::process::Exact::open(&b))
            .unwrap()
            .unwrap();

        let mounted = Arc::new(AtomicBool::new(true));
        let unmounted = Arc::new(AtomicBool::new(false));
        let mut backend = MockBackend {
            mounted: mounted.clone(),
            busy: Arc::new(AtomicBool::new(false)),
            unmounted: unmounted.clone(),
            forced: Arc::new(AtomicBool::new(false)),
        };

        // Hard deadline is already in the past while active work (HELD_WORKING) holds the session.
        let past_hard = now_ms() - 5_000;
        let sock_clone = socket_path.clone();
        let rec_clone = record_path.clone();
        let handle = thread::spawn(move || {
            run_detached_loop(
                DetachedLoopConfig {
                    listener,
                    token_digest: digest,
                    parent,
                    child_pid: None,
                    idle_timeout_s: 300,
                    idle_deadline_ms: Some(past_hard),
                    hard_deadline_ms: Some(past_hard),
                    guard,
                    socket_path: sock_clone,
                    record_path: rec_clone,
                    watch_os_exit: false,
                },
                &mut backend,
            )
            .unwrap();
        });

        let ctl = DetachedControl {
            socket_path: socket_path.clone(),
            record_path: record_path.clone(),
            ctl_token: token,
        };
        ctl.touch(Some(past_hard), Some(past_hard), HELD_WORKING).unwrap();
        let _ = child1.wait();

        // Wait past ControllerExited + brief restart interval (~300ms): mount MUST stay alive
        // under CONTROLLER_RESTART_GRACE (30s) rather than tearing down immediately.
        let wait_began = Instant::now();
        loop {
            let st = ctl.status().unwrap();
            if st.held == HELD_NOTHING {
                assert!(st.mounted);
                break;
            }
            assert!(wait_began.elapsed() < Duration::from_secs(5));
            thread::sleep(Duration::from_millis(25));
        }
        thread::sleep(Duration::from_millis(250));
        assert!(mounted.load(Ordering::Acquire), "mount must survive restart grace window");
        assert!(!unmounted.load(Ordering::Acquire));

        // Restarted controller can ATTACH cleanly and re-hold the active run.
        let attached = ctl.attach(&platform::process::Birth::own().unwrap()).unwrap();
        assert!(attached.mounted);
        ctl.touch(Some(now_ms() + 60_000), None, HELD_WORKING).unwrap();

        // Explicit LOCK cleans up the test thread.
        ctl.lock(&view, Duration::from_secs(2)).unwrap();
        handle.join().unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&view, fs::Permissions::from_mode(0o700));
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn control_socket_path_falls_back_when_sun_path_exceeds_96_bytes() {
        let deep = PathBuf::from(format!(
            "/tmp/{}/vault-mounts",
            "a".repeat(80)
        ));
        let nonce = "0123456789abcdef0123456789abcdef";
        let resolved = control_socket_path(&deep, nonce).unwrap();
        let euid = platform::process::effective_uid();
        assert_eq!(
            resolved,
            PathBuf::from(format!("/tmp/cozy-vault-{euid}/{nonce}.sock"))
        );
        assert!(resolved.to_string_lossy().len() <= 96);
    }
}
