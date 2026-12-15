//! Native Rust device-executor control seam (`cozy-runtime` / `cozy-llama`).
use platform::process::{Birth, Exact};
use crate::{
    execution::open_artifact,
    launch_identity::Seal,
    process::{reap_group, tail},
    seam,
};
pub(crate) use executor_api::{
    Answer, Binding, ByteGrant, CallInterface, CallProgress, Cancel, CheckpointItem,
    Command, Construction, Event, Fork, Frame, Hello, InputFile, InputMetadata, Invoke, Kind, Load,
    Map, MemoSettings, ModelNeed, ModelPrefetch, OpenLane, Outcome, Output, PrepareRequest,
    Preview, Publish, Request, SavedFile, StageMemoStore, Start, RESULT_DOCUMENT,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use platform::ipc::{LocalListener, LocalStream};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    process::{Child, ExitStatus, Stdio},
    sync::{Arc, Mutex, OnceLock, atomic::{AtomicBool, Ordering}},
    time::{Duration, Instant},
};
#[cfg(unix)]
use std::os::unix::process::ExitStatusExt;

#[derive(Clone, Debug)]
pub(crate) struct ExecutorConfig {
    /// Native Rust executor (`cozy-runtime` / `cozy-llama`).
    pub native: crate::native_executor::NativeExecutor,
    pub root: PathBuf,
    pub socket: PathBuf,
    /// Explicitly configured locations. Credentials never enter this child.
    pub environment: BTreeMap<String, String>,
    pub seal: Seal,
    pub generation_hold: Option<Arc<File>>,
    /// Give the executor its own scope in this namespace: a cgroup when the host delegates
    /// one, else a token its descendants inherit.
    pub cgroup_namespace: Option<String>,
    /// Delete executor `stdout.log` / `stderr.log` and root directory immediately on exit
    /// (zero-trace mode).
    pub ephemeral_logs: bool,
}

/// A refusal of one executor request, its detail bounded.
pub(crate) fn refused(seq: u64, code: &str, detail: impl Into<String>) -> Answer {
    Answer::refused(seq, code, crate::triage::ends(&detail.into(), 1024))
}

/// The run a command executes and the spool its executor reads and writes.
fn spool(command: &Command) -> Option<(&str, &Path)> {
    match command {
        Command::Invoke(invoke) => Some((invoke.request_id.as_str(), invoke.spool.as_path())),
        _ => None,
    }
}

pub(crate) trait Services {
    fn progress(&mut self, _: &Frame) {}
    fn request(
        &mut self,
        frame: &Frame,
        descriptor: Option<File>,
    ) -> io::Result<(Answer, Option<File>)> {
        drop(descriptor);
        Ok((Answer::unavailable(frame.seq), None))
    }
}

pub(crate) struct Baseline;
impl Services for Baseline {}

/// The executor's seam for frames sent outside any command's exchange, under the lock every
/// command and answer is written with. Gone with the executor.
#[derive(Clone)]
pub(crate) struct Line(std::sync::Weak<Mutex<LocalStream>>);
impl Line {
    /// Sends `command`, answered by nothing; false once the executor is gone.
    pub(crate) fn send(&self, command: &Command) -> bool {
        let Some(writer) = self.0.upgrade() else {
            return false;
        };
        let bytes = command_bytes(command);
        bytes.and_then(|bytes| seam::write_body(&mut writer.lock().unwrap(), &bytes)).is_ok()
    }

    /// Shuts down ONLY this lane's IPC stream without killing the underlying OS process.
    pub(crate) fn shutdown(&self) {
        if let Some(writer) = self.0.upgrade() {
            let _ = writer.lock().unwrap().shutdown(std::net::Shutdown::Both);
        }
    }
}

struct QueuedPreparation {
    command: PrepareRequest,
    reply: Option<Frame>,
    canceled: bool,
    promoted: bool,
}

#[derive(Default)]
struct LookaheadState {
    current: String,
    queued: Option<QueuedPreparation>,
    retire: bool,
}

/// One actual next request on this exact executor. The existing exchange remains its only reader.
#[derive(Clone)]
pub(crate) struct Lookahead {
    line: Line,
    state: Arc<Mutex<LookaheadState>>,
}

impl Lookahead {
    pub(crate) fn current(&self) -> String {
        self.state.lock().unwrap().current.clone()
    }

    pub(crate) fn pending(&self, request: &str) -> bool {
        let state = self.state.lock().unwrap();
        !state.retire && state.queued.as_ref().is_some_and(|q|
            !q.canceled && !q.promoted && q.command.request_id == request)
    }

    pub(crate) fn queued(&self) -> Option<String> {
        self.state.lock().unwrap().queued.as_ref()
            .filter(|q| !q.canceled).map(|q| q.command.request_id.clone())
    }

    pub(crate) fn active(&self) -> bool {
        let state = self.state.lock().unwrap();
        !state.retire && !state.current.is_empty()
    }

    /// Update the queue's one assignment. No GPU work or Invoke is sent here.
    pub(crate) fn offer(&self, command: Option<PrepareRequest>, current: &str, public_run: Option<&str>) {
        let mut state = self.state.lock().unwrap();
        if state.retire || state.current != current {
            return; // The exact executor has advanced to another invocation since the offer.
        }
        if let Some(queued) = &mut state.queued {
            // Ordinary dispatch owns it now. A queued-hint cancel must never cancel the
            // active request; its existing exact-process cancellation handle is in charge.
            if queued.promoted {
                return;
            }
            if !queued.canceled && command.as_ref() == Some(&queued.command) {
                return;
            }
            if !queued.canceled {
                queued.canceled = true;
                self.line.send(&Command::Cancel(Cancel { request_id: queued.command.request_id.clone() }));
                tracing::info!(request = %queued.command.request_id, "request lookahead canceled");
            }
            // At most one outstanding reply. A canceled in-flight preparation is drained by
            // the normal reader, or its idle executor is retired before another request uses it.
            if queued.reply.is_none() {
                state.retire = true;
                return;
            }
            state.queued = None;
            // Mux's request-ID cancel mark remains until Invoke. Retire only after the
            // current call ends, rather than let a later re-offer inherit that stale mark.
            state.retire = true;
            return;
        }
        let Some(command) = command.filter(|c| !state.current.is_empty() && c.request_id != state.current) else { return };
        let request = command.request_id.clone();
        state.queued = Some(QueuedPreparation { command: command.clone(), reply: None, canceled: false, promoted: false });
        if self.line.send(&Command::PrepareRequest(command)) {
            tracing::info!(current = %state.current, request = %request, run = public_run.unwrap_or_default(), "request lookahead sent");
        } else {
            state.queued = None;
        }
    }

    pub(crate) fn invoking(&self, request: &str) -> Invoking {
        self.state.lock().unwrap().current = request.into();
        Invoking(self.state.clone())
    }
}

pub(crate) struct Invoking(Arc<Mutex<LookaheadState>>);
impl Drop for Invoking {
    fn drop(&mut self) {
        self.0.lock().unwrap().current.clear();
    }
}

/// Reusing this idle process would wait for an abandoned preparation. Nothing was invoked.
#[derive(Debug)]
pub(crate) struct AbandonedPreparation;
impl std::fmt::Display for AbandonedPreparation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("idle executor has an abandoned queued preparation")
    }
}
impl std::error::Error for AbandonedPreparation {}

/// Environment variable overriding the no-progress silence watchdog (in seconds) for executor
/// commands.
pub(crate) const ENV_EXEC_SILENCE_TIMEOUT_S: &str = "COZY_EXEC_SILENCE_TIMEOUT_S";
/// Default silence window (20 minutes) before a silent executor is considered wedged and stopped.
const DEFAULT_EXEC_SILENCE_TIMEOUT_S: u64 = 20 * 60;
/// Minimum allowed configured silence window (60 seconds) so cold loads are not prematurely killed.
const MIN_EXEC_SILENCE_TIMEOUT_S: u64 = 60;

fn parse_silence_timeout(raw: Option<&str>) -> Duration {
    let secs = raw
        .and_then(|value| value.trim().parse::<u64>().ok())
        .filter(|secs| *secs > 0)
        .map_or(DEFAULT_EXEC_SILENCE_TIMEOUT_S, |secs| {
            secs.max(MIN_EXEC_SILENCE_TIMEOUT_S)
        });
    Duration::from_secs(secs)
}

fn exec_silence_timeout() -> Duration {
    parse_silence_timeout(std::env::var(ENV_EXEC_SILENCE_TIMEOUT_S).ok().as_deref())
}

/// Environment variable configuring the hard wall-clock execution watchdog (seconds) for
/// process-isolated custom-GPU-kernel `.wasm` workers (`cozy __cozy_wasm_gpu_worker`, `#4591`).
pub(crate) const ENV_CUSTOM_KERNEL_WATCHDOG_S: &str = "COZY_WASM_GPU_KERNEL_WATCHDOG_S";
/// Default hard wall-clock execution watchdog (5 minutes) for isolated custom-GPU-kernel workers.
const DEFAULT_CUSTOM_KERNEL_WATCHDOG_S: u64 = 5 * 60;
/// Minimum allowed configured custom-kernel watchdog (5 seconds).
const MIN_CUSTOM_KERNEL_WATCHDOG_S: u64 = 5;

fn parse_custom_kernel_watchdog_timeout(raw: Option<&str>) -> Duration {
    let secs = raw
        .and_then(|value| value.trim().parse::<u64>().ok())
        .filter(|secs| *secs > 0)
        .map_or(DEFAULT_CUSTOM_KERNEL_WATCHDOG_S, |secs| {
            secs.max(MIN_CUSTOM_KERNEL_WATCHDOG_S)
        });
    Duration::from_secs(secs)
}

pub(crate) fn custom_kernel_watchdog_timeout() -> Duration {
    parse_custom_kernel_watchdog_timeout(std::env::var(ENV_CUSTOM_KERNEL_WATCHDOG_S).ok().as_deref())
}

/// Hard execution watchdog fired on a process-isolated custom-GPU-kernel `.wasm` worker
/// (`cozy __cozy_wasm_gpu_worker`), immediately terminating the child process with `SIGKILL`
/// to reset its dedicated GPU context and reclaim 100% of its VRAM without disturbing sibling
/// `cozy-runtime` or `cozy-llama` processes (`#4591`).
#[derive(Debug)]
pub(crate) struct CustomKernelWatchdogTimeout {
    pub(crate) timeout: Duration,
    pub(crate) pid: u32,
}
impl std::fmt::Display for CustomKernelWatchdogTimeout {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "This run stopped because its isolated custom GPU kernel worker (pid {}) exceeded the {} s hard execution watchdog and was terminated with SIGKILL to reclaim GPU memory.",
            self.pid,
            self.timeout.as_secs()
        )
    }
}
impl std::error::Error for CustomKernelWatchdogTimeout {}

/// The executor emitted no progress, request, or reply frame within the silence window and was
/// terminated to prevent an indefinite stall.
#[derive(Debug)]
pub(crate) struct ExecutorSilenceTimeout {
    pub(crate) timeout: Duration,
}
impl std::fmt::Display for ExecutorSilenceTimeout {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let secs = self.timeout.as_secs();
        if secs >= 60 && secs.is_multiple_of(60) {
            let minutes = secs / 60;
            write!(
                f,
                "This run stopped because the executor made no progress for {minutes} minutes. Try running it again, or check the machine logs if it repeats."
            )
        } else {
            write!(
                f,
                "This run stopped because the executor made no progress for {secs} seconds. Try running it again, or check the machine logs if it repeats."
            )
        }
    }
}
impl std::error::Error for ExecutorSilenceTimeout {}

/// `command`'s wire bytes. Only the typed TensorFS options may carry supplied access: the bytes
/// keep the token, every other field is scanned.
fn command_bytes(command: &Command) -> io::Result<Vec<u8>> {
    let mut value = serde_json::to_value(command)?;
    let bytes = serde_json::to_vec(&value)?;
    if let (true, Some(options)) = (
        match command {
            Command::Load(load) => load.tensorfs.is_some(),
            Command::Invoke(invoke) => invoke.tensorfs.is_some(),
            _ => false,
        },
        value.get_mut("tensorfs").and_then(Value::as_object_mut),
    ) {
        options.remove("token");
    }
    scan(&value)?;
    Ok(bytes)
}

#[derive(Default)]
struct LaneStreamRegistryInner {
    next_token: u64,
    streams: BTreeMap<u64, LocalStream>,
}

/// Token-keyed registry of active lane streams attached to a shared node-wide `cozy-runtime`
/// daemon so:
/// - unexpected daemon exit shuts down every attached lane stream immediately via ONE exit watcher,
/// - closing a lane unregisters and drops its cloned stream handle immediately (zero FD/handle leak).
#[derive(Clone, Default)]
struct LaneStreamRegistry(Arc<Mutex<LaneStreamRegistryInner>>);

impl LaneStreamRegistry {
    fn register(&self, stream: LocalStream) -> u64 {
        let mut inner = self.0.lock().unwrap_or_else(|e| e.into_inner());
        inner.next_token = inner.next_token.saturating_add(1);
        let token = inner.next_token;
        inner.streams.insert(token, stream);
        token
    }

    fn unregister(&self, token: u64) {
        let removed = self
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .streams
            .remove(&token);
        drop(removed);
    }

    fn shutdown_all(&self) {
        let streams = std::mem::take(
            &mut self.0.lock().unwrap_or_else(|e| e.into_inner()).streams,
        );
        for (_, stream) in streams {
            let _ = stream.shutdown(std::net::Shutdown::Both);
        }
    }

    fn len(&self) -> usize {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).streams.len()
    }
}

pub(crate) struct DeviceExecutor {
    child: Option<Child>,
    /// Forked from an import-only executor (`fork/1`), which is its parent and reaps it.
    forked: bool,
    /// Attached as an additional concurrent lane on a shared node-wide `cozy-runtime` daemon
    /// (`Command::OpenLane`). Dropping/terminating a lane closes ONLY its lane IPC socket and
    /// never kills the shared node daemon process.
    lane_attached: bool,
    /// Attached lane streams registered on a node-wide daemon's control connection.
    lane_streams: LaneStreamRegistry,
    /// Registration token of this lane inside the parent daemon's [`LaneStreamRegistry`] so
    /// closing this lane immediately drops its registered stream FD/handle.
    lane_registration: Option<(LaneStreamRegistry, u64)>,
    exact: Exact,
    /// Read here; written only through `writer`, which a `Line` shares.
    stream: LocalStream,
    writer: Arc<Mutex<LocalStream>>,
    pub birth: Birth,
    pub hello: Hello,
    root: PathBuf,
    /// Directory containing the OS process's real `stderr.log` (equals `root` for standalone
    /// executors, or the shared daemon control root for `lane_attached` handles so crash triage
    /// captures the daemon's real stderr!).
    stderr_root: PathBuf,
    socket: PathBuf,
    _generation_hold: Option<Arc<File>>,
    retained: Vec<Box<dyn Send>>,
    cancellation: Cancellation,
    /// Where its stderr stood when the request it serves began.
    log_from: u64,
    /// The stderr of the call it serves, in that call's scratch (`Invoke.scratch`, cl-984).
    call_log: Option<PathBuf>,
    memo: Option<Arc<crate::memo::Memo>>,
    lookahead: Arc<Mutex<LookaheadState>>,
    ephemeral_logs: bool,
}

/// A cancel ends the call. An invoke alone in its process (`stoppable`) that has reported a step is
/// asked to stop (cl-1154): `ctx.progress` is a cancellation point, so it stops at its next step or
/// model call and replies with what it measured, as a failure does, and its executor stays, its
/// weights warm. Otherwise its executor is killed (its exact process and scope), as it is when the
/// call asked shows it doesn't stop: it reports a second step since, or stays silent twice as long as
/// it ever was before (a halted call, which only a kill ends: cl-663). A killed executor's locally
/// owned GPU weights are released on its exit; a replacement reloads them. A cancel for a call it no
/// longer serves does nothing.
#[derive(Clone)]
pub(crate) struct Cancellation {
    /// One invocation only. Disabling waits for an in-flight delivery before session reuse.
    enabled: Arc<Mutex<bool>>,
    exact: Arc<Exact>,
    /// The call it serves ("" while idle in the pool).
    serving: Arc<Mutex<String>>,
    /// A cancel killed it.
    killed: Arc<AtomicBool>,
    /// Its seam, once it connected.
    line: Arc<OnceLock<Line>>,
    stopping: Arc<Mutex<Stopping>>,
    /// True when this cancellation belongs to a lane attached to a shared node-wide daemon:
    /// always sends cooperative `Command::Cancel` first so cancelling one GPU lane never kills
    /// sibling GPU lanes running in the same daemon process.
    lane_attached: bool,
}
/// Maximum wall-clock grace after asking an executor to cancel before force-stopping it,
/// regardless of how long prior steps took or whether non-terminal frames keep arriving.
const MAX_CANCEL_GRACE: Duration = Duration::from_secs(10);
/// Default silence grace when an invocation has not yet measured a prior inter-frame gap.
const DEFAULT_CANCEL_GRACE: Duration = Duration::from_secs(5);

/// The invoke that may be asked to stop: whether it reported a step, whether it was asked and the
/// steps it reported since, when it was last heard from and the longest it was silent.
#[derive(Default)]
struct Stopping {
    request: String,
    stepped: bool,
    asked: bool,
    asked_at: Option<Instant>,
    since: u32,
    heard: Option<Instant>,
    longest: Duration,
}
/// While it lives, its call's invoke may be asked to stop on a cancel.
pub(crate) struct Stoppable(Arc<Mutex<Stopping>>);
impl Drop for Stoppable {
    fn drop(&mut self) {
        *self.0.lock().unwrap() = Stopping::default();
    }
}
impl Cancellation {
    /// It serves `request` from now on ("": none); false once a cancel killed it.
    pub(crate) fn serve(&self, request: &str) -> bool {
        *self.serving.lock().unwrap() = request.into();
        !self.killed.load(Ordering::Acquire)
    }
    pub(crate) fn cancel(&self, request: &str) -> io::Result<()> {
        let enabled = self.enabled.lock().unwrap_or_else(|error| error.into_inner());
        if !*enabled { return Ok(()); }
        let serving = self.serving.lock().unwrap();
        if *serving != request || self.killed.load(Ordering::Acquire) {
            return Ok(());
        }
        let mut stopping = self.stopping.lock().unwrap();
        if (stopping.request == request && stopping.stepped) || self.lane_attached {
            if stopping.asked {
                return Ok(());
            }
            if self.line.get().is_some_and(|line| line.send(&Command::Cancel(Cancel { request_id: request.into() }))) {
                let now = Instant::now();
                stopping.request = request.into();
                stopping.asked = true;
                stopping.asked_at = Some(now);
                // Measure post-cancel silence from the moment cancellation was requested rather
                // than inheriting pre-cancel silence (e.g. an LLM prompt-encoding phase).
                stopping.heard = Some(now);
                let (this, request) = (self.clone(), request.to_owned());
                drop(stopping);
                drop(serving);
                std::thread::Builder::new().name("cancel-watch".into()).spawn(move || this.watch(&request))?;
                return Ok(());
            }
        }
        // Release BOTH `stopping` and `serving` before calling `self.kill()`, which locks
        // `self.serving` on `lane_attached` handles.
        drop(stopping);
        drop(serving);
        self.kill()
    }
    fn kill(&self) -> io::Result<()> {
        self.killed.store(true, Ordering::Release);
        if self.lane_attached {
            // NEVER SIGKILL the shared node-wide daemon OS process from a single lane's
            // Cancellation! Send one final cooperative Cancel and shut down ONLY this lane's
            // IPC stream so sibling GPU lanes in the same daemon remain completely undisturbed.
            if let Some(line) = self.line.get() {
                let req = self.serving.lock().unwrap().clone();
                if !req.is_empty() {
                    let _ = line.send(&Command::Cancel(Cancel { request_id: req }));
                }
                line.shutdown();
            }
            return Ok(());
        }
        self.exact.kill().map_err(io::Error::from)
    }
    /// Compute remaining wait time before force-stopping a cancelled call, bounded by both:
    /// 1. Silence deadline: `(longest * 2).clamp(default_grace, max_grace)` since `heard.max(asked_at)`
    ///    so cooperative cancellation always gets at least `default_grace` (never sub-second on
    ///    quick startup stage frames or 0ms after pre-cancel silence) and never exceeds `max_grace`.
    /// 2. Absolute wall-clock deadline: `max_grace` from `asked_at` (never reset by incoming
    ///    non-terminal frames).
    /// Returns `None` once either deadline has expired.
    fn cancel_wait_remaining(
        stopping: &mut Stopping,
        now: Instant,
        default_grace: Duration,
        max_grace: Duration,
    ) -> Option<Duration> {
        let asked_at = *stopping.asked_at.get_or_insert(now);
        let wall_left = max_grace.checked_sub(now.saturating_duration_since(asked_at))?;
        if wall_left.is_zero() {
            return None;
        }
        let heard = (*stopping.heard.get_or_insert(now)).max(asked_at);
        let min_grace = default_grace.min(max_grace);
        let silence_limit = stopping.longest.saturating_mul(2).clamp(min_grace, max_grace);
        let silence_left = silence_limit.checked_sub(now.saturating_duration_since(heard))?;
        if silence_left.is_zero() {
            return None;
        }
        Some(wall_left.min(silence_left))
    }
    /// Until its call replies: killed once silent past its capped silence grace OR once
    /// `MAX_CANCEL_GRACE` elapses since cancellation was requested (whichever comes first).
    fn watch(&self, request: &str) {
        self.watch_with_bounds(request, DEFAULT_CANCEL_GRACE, MAX_CANCEL_GRACE);
    }
    fn watch_with_bounds(&self, request: &str, default_grace: Duration, max_grace: Duration) {
        loop {
            let left = {
                if self.killed.load(Ordering::Acquire) {
                    return;
                }
                let mut stopping = self.stopping.lock().unwrap();
                if stopping.request != request || !stopping.asked {
                    return;
                }
                let now = Instant::now();
                let Some(left) = Self::cancel_wait_remaining(&mut stopping, now, default_grace, max_grace) else {
                    let elapsed = stopping
                        .asked_at
                        .map(|t| now.saturating_duration_since(t))
                        .unwrap_or_default();
                    let silent = stopping
                        .heard
                        .map(|t| now.saturating_duration_since(t))
                        .unwrap_or_default();
                    tracing::warn!(
                        %request,
                        ?elapsed,
                        ?silent,
                        lane_attached = self.lane_attached,
                        "a call asked to stop exceeded cancel grace deadline: stopping"
                    );
                    drop(stopping);
                    let _ = self.kill();
                    return;
                };
                left
            };
            std::thread::sleep(left);
        }
    }
    /// A frame of the call it serves. A step (`ctx.progress`: a timed count, no unit) shows it reaches
    /// cancellation points; a second one after it was asked to stop shows it doesn't stop (the first may
    /// have been on its way), so it is killed.
    fn heard(&self, frame: &Frame) {
        let mut stopping = self.stopping.lock().unwrap();
        if stopping.request.is_empty() || !(frame.request_id.is_empty() || frame.request_id == stopping.request) {
            return;
        }
        let now = Instant::now();
        if let Some(heard) = stopping.heard.replace(now) {
            stopping.longest = stopping.longest.max(now - heard);
        }
        let step = frame.event == Some(Event::Progress) && frame.position.is_some() && frame.total.is_some()
            && frame.unit.is_empty() && frame.call_request.is_none() && frame.step_ms.is_some_and(|ms| ms > 0.0);
        if !step {
            return;
        }
        stopping.stepped = true;
        if !stopping.asked {
            return;
        }
        stopping.since += 1;
        if stopping.since >= 2 {
            let request = stopping.request.clone();
            // Drop `stopping` before calling `self.kill()` so `kill()` can acquire `self.serving`
            // without inverting `cancel()`'s `serving -> stopping` lock order (AB-BA deadlock).
            drop(stopping);
            tracing::warn!(%request, "a call asked to stop reported two steps since: killed");
            let _ = self.kill();
        }
    }

    /// No clone of this invocation can kill this executor after it returns to the pool.
    pub(crate) fn disable(&self) {
        *self.enabled.lock().unwrap_or_else(|error| error.into_inner()) = false;
    }
}

pub(crate) enum Forked {
    Ready(Box<DeviceExecutor>),
    /// No process was made; the configuration is free for a spawn.
    Refused(Box<ExecutorConfig>, String),
    /// The parent's channel failed (it died): no process was made, and it forks no more.
    Lost(Box<ExecutorConfig>, String),
}

/// An exit status from its code.
fn exit_status(code: i32) -> ExitStatus {
    #[cfg(unix)]
    return ExitStatus::from_raw(code);
    #[cfg(windows)]
    return std::os::windows::process::ExitStatusExt::from_raw(code as u32);
}

/// A forked executor's wait status while it is its parent's zombie (`/proc` `exit_code`).
/// Windows forks nothing, so there is none.
#[cfg(windows)]
fn zombie_status(_: &Birth) -> Option<ExitStatus> {
    None
}

/// A forked executor's wait status while it is its parent's zombie (`/proc` `exit_code`).
#[cfg(unix)]
fn zombie_status(birth: &Birth) -> Option<ExitStatus> {
    let stat = fs::read_to_string(format!("/proc/{}/stat", birth.pid)).ok()?;
    let fields: Vec<&str> = stat.rsplit_once(')')?.1.split_whitespace().collect();
    let start: u64 = fields.get(19)?.parse().ok()?;
    let code: i32 = fields.get(49)?.parse().ok()?;
    (fields.first() == Some(&"Z") && start == birth.start_ticks).then(|| exit_status(code))
}

/// The executor's root and listening socket, and the sealed environment it starts with.
fn endpoint(config: &ExecutorConfig) -> io::Result<(LocalListener, BTreeMap<String, String>)> {
    fs::create_dir_all(&config.root)?;
    platform::durable::set_mode(&config.root, 0o700)?;
    let listener = LocalListener::bind(&config.socket)?;
    // A Unix socket is a file whose mode and owner admit the executor; a Windows pipe's own
    // access list admits only this user.
    #[cfg(unix)]
    platform::durable::set_mode(&config.socket, 0o600)?;
    Ok((listener, config.seal.environment(&config.environment)))
}

/// Where an executor dials the listener at `root/name`. A Unix socket path has a short limit
/// (`sun_path`: 104 bytes on macOS); past it, the socket lives in this user's private directory
/// under /tmp, named by the hash of the path it stands for. Private filesystem roots
/// also use that directory: userspace encrypted filesystems may not support sockets.
/// No message bytes are stored in the socket inode. A Windows pipe takes any path.
#[cfg_attr(target_os = "linux", allow(dead_code))]
pub(crate) fn socket_path(root: &Path, name: &str) -> io::Result<PathBuf> {
    let natural = root.join(name);
    #[cfg(unix)]
    if natural.as_os_str().len() > 100 || crate::private_io::is_private_path(root) {
        use std::os::unix::fs::MetadataExt;
        let dir = PathBuf::from(format!("/tmp/cozy-{}", crate::launch_identity::euid()));
        platform::durable::private_dir(&dir)?;
        let metadata = fs::symlink_metadata(&dir)?;
        if !metadata.is_dir() || metadata.uid() != crate::launch_identity::euid() {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "the short socket directory belongs to another user",
            ));
        }
        let digest = tensorfs::sha256::hex_digest(natural.as_os_str().as_encoded_bytes());
        return Ok(dir.join(&digest[..24]));
    }
    Ok(natural)
}

/// The executor's containment scope, when its config names one. No scopes on this OS (macOS,
/// Windows until its Job Object backend): none, and the executor's tree ends by its group.
fn scope(config: &ExecutorConfig) -> io::Result<Option<Arc<platform::contain::Scope>>> {
    let Some(namespace) = &config.cgroup_namespace else {
        return Ok(None);
    };
    match platform::contain::Scope::create(namespace) {
        Ok(scope) => Ok(Some(Arc::new(scope))),
        Err(error) if error.is_unsupported() => Ok(None),
        Err(error) => Err(error.into()),
    }
}

fn parent_of(pid: u32) -> io::Result<u32> {
    Ok(platform::process::parent_of(pid)?)
}

/// The executor's end of the channel is gone: a write broke or no reply came.
pub(crate) fn channel_lost(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::BrokenPipe | io::ErrorKind::ConnectionReset | io::ErrorKind::UnexpectedEof
    )
}

/// The executor exited before it connected: no authored code ran. Deterministic causes
/// (an SDK without this module, a broken environment) fail the run with this evidence.
#[derive(Debug)]
pub(crate) struct EndedBeforeStart {
    pub status: ExitStatus,
    pub stderr_tail: String,
}
impl std::fmt::Display for EndedBeforeStart {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "executor exited before connecting ({})", self.status)
    }
}
impl std::error::Error for EndedBeforeStart {}

/// How an executor ended: its status, and the descendants killed after it.
pub(crate) type Ended = crate::process::Reaped;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct AssetBinding {
    pub output_id: String,
    pub asset_ref: String,
    pub name: String,
    pub kind: String,
    pub media_type: String,
    pub length: u64,
}

/// Rows a run keeps, and the characters of each of their texts.
const MAX_ADJUSTMENTS: usize = 64;
const MAX_ADJUSTMENT_TEXT: usize = 512;

/// The invoke reply's adjustment rows. They are advisory: a malformed row is skipped with a
/// warning and never fails the run.
pub(crate) fn adjustments(id: &str, reply: &Frame) -> Vec<crate::journal::Adjustment> {
    let rows = match &reply.adjustments {
        Value::Null => return vec![],
        Value::Array(rows) => rows,
        other => {
            let other = crate::triage::ends(&other.to_string(), 200);
            tracing::warn!("run {id}: adjustments skipped: not a list: {other}");
            return vec![];
        }
    };
    if rows.len() > MAX_ADJUSTMENTS {
        tracing::warn!("run {id}: {} adjustment rows; the first {MAX_ADJUSTMENTS} are kept", rows.len());
    }
    let clip = |text: &mut String| *text = crate::triage::ends(text, MAX_ADJUSTMENT_TEXT);
    rows.iter()
        .take(MAX_ADJUSTMENTS)
        .filter_map(|row| match crate::journal::Adjustment::deserialize(row) {
            Ok(mut row) => {
                for text in [&mut row.field, &mut row.requested, &mut row.applied, &mut row.reason, &mut row.source] {
                    clip(text);
                }
                Some(row)
            }
            Err(error) => {
                let row = crate::triage::ends(&row.to_string(), 200);
                tracing::warn!("run {id}: adjustment row skipped ({error}): {row}");
                None
            }
        })
        .collect()
}

pub(crate) fn postprocess(
    spool: &Path,
    reply: &Frame,
) -> io::Result<(Value, Vec<AssetBinding>)> {
    let result = read_result(spool, reply)?;
    // A tree is held as its manifest and member files; native executors encode every other output directly.
    // Custody (`Engine::managed_result`) reads each bound file once, hashing as it copies.
    let (trees, files): (Vec<_>, Vec<_>) =
        reply.outputs.iter().cloned().partition(|o| o.kind == "tree");
    let reply = &Frame {
        outputs: files,
        ..reply.clone()
    };
    if !reply.frames.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "legacy Python frame-codec is retired; native executors must encode output assets directly",
        ));
    }
    let mut bindings = bind(spool, reply)?;
    for tree in &trees {
        bindings.push(tree_binding(spool, tree)?);
    }
    Ok((result, bindings))
}
enum TreeSource { Manifest(String), Directory(String) }
fn tree_source(reference: &str) -> io::Result<TreeSource> {
    if let Some(hex) = reference.strip_prefix("sha256:")
        .filter(|hex| hex.len() == 64 && hex.bytes().all(|byte| byte.is_ascii_hexdigit())) {
        return Ok(TreeSource::Manifest(format!("sha256-{hex}")));
    }
    match reference.rsplitn(3, '/').collect::<Vec<_>>().as_slice() {
        [name, "tree", _] => Ok(TreeSource::Directory(format!("tree-{name}"))),
        _ => Err(io::Error::new(io::ErrorKind::InvalidData, "output tree: its reference names no spool directory")),
    }
}

/// An output tree as the machine holds it: each regular file of its spool directory linked as
/// the spool's `sha256-<hex>`, and a manifest naming them by path (`api::tree`), which the
/// output binds to. A tree forwarded from a child (`sha256:<manifest>`) is already both.
fn tree_binding(spool: &Path, output: &Output) -> io::Result<AssetBinding> {
    let invalid = |why: &str| io::Error::new(io::ErrorKind::InvalidData, format!("output tree: {why}"));
    let hash = |path: &Path| -> io::Result<(String, u64)> {
        let mut file = open_artifact(spool, path)?;
        let mut hash = tensorfs::sha256::Sha256::new();
        let length = io::copy(&mut file, &mut HashWriter(&mut hash))?;
        Ok((tensorfs::sha256::hex(&hash.finish()), length))
    };
    let name = match tree_source(&output.asset_ref)? {
        TreeSource::Manifest(name) => name,
        TreeSource::Directory(directory) => {
            let mut files = std::collections::BTreeMap::new();
            for name in api::tree::walk(&spool.join(&directory), false).map_err(|e| invalid(&e.to_string()))?.into_keys() {
                let member = Path::new(&directory).join(&name);
                let (sha, length) = hash(&member)?;
                match fs::hard_link(spool.join(&member), spool.join(format!("sha256-{sha}"))) {
                    Err(error) if error.kind() != io::ErrorKind::AlreadyExists => return Err(error),
                    _ => (),
                }
                files.insert(name, tensorfs::format::ObjectRef { sha256: sha, length });
            }
            if files.is_empty() {
                return Err(invalid("it holds no file"));
            }
            let manifest = crate::trees::document(&files);
            let name = format!("{directory}-manifest");
            fs::write(spool.join(&name), manifest)?;
            name
        }
    };
    let mut bytes = Vec::new();
    open_artifact(spool, Path::new(&name))?.read_to_end(&mut bytes)?;
    let files = crate::trees::parse(&bytes).map_err(|e| invalid(&e.to_string()))?;
    let mut content = 0;
    for object in files.values() {
        let member = format!("sha256-{}", object.sha256);
        if open_artifact(spool, Path::new(&member))?.metadata()?.len() != object.length {
            return Err(invalid("a member differs from its manifest"));
        }
        content += object.length;
    }
    if output.size_bytes.is_some_and(|size| size != content) {
        return Err(invalid("its files differ from the size the SDK reported"));
    }
    Ok(AssetBinding {
        output_id: output.output_id.clone(),
        asset_ref: output.asset_ref.clone(),
        name,
        kind: "tree".into(),
        media_type: api::tree::MEDIA.into(),
        length: bytes.len() as u64,
    })
}

struct HashWriter<'a>(&'a mut tensorfs::sha256::Sha256);
impl Write for HashWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.update(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// The spool file an output's reference names: a file a child returned, which this run hands
/// on as its own (`jobs::grant`), else `<kind>-<name>`.
fn spool_name(reference: &str) -> io::Result<String> {
    if let Some(hex) = (reference.strip_prefix("sha256:"))
        .filter(|h| h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit()))
    {
        return Ok(format!("sha256-{hex}"));
    }
    match reference.rsplitn(3, '/').collect::<Vec<_>>().as_slice() {
        [name, kind, _] if !name.is_empty() && !name.contains(['/', '\0']) && *name != "." && *name != ".." => {
            Ok(format!("{kind}-{name}"))
        }
        _ => Err(io::Error::new(io::ErrorKind::InvalidData, "SDK output has no owned spool binding")),
    }
}

/// Binds every output to its spool file.
fn bind(spool: &Path, reply: &Frame) -> io::Result<Vec<AssetBinding>> {
    let invalid = |detail: &str| io::Error::new(io::ErrorKind::InvalidData, detail.to_string());
    let mut total = 0u64;
    let mut bindings = vec![];
    for output in &reply.outputs {
        let name = spool_name(&output.asset_ref)?;
        // Its bytes are read once, by custody; here only their length is bound.
        let length = open_artifact(spool, Path::new(&name))?.metadata()?.len();
        if output.size_bytes.is_some_and(|n| n != length) {
            return Err(invalid("SDK output bytes changed before custody"));
        }
        total += length;
        if reply.max_output_bytes.is_some_and(|limit| total > limit) {
            return Err(invalid(
                "encoded output exceeds the authored aggregate allowance",
            ));
        }
        bindings.push(AssetBinding {
            output_id: output.output_id.clone(),
            asset_ref: output.asset_ref.clone(),
            name,
            kind: output.kind.clone(),
            media_type: output.media_type.clone(),
            length,
        });
    }
    Ok(bindings)
}

impl DeviceExecutor {

    pub(crate) fn spawn_owned(
        config: ExecutorConfig,
        launcher: &crate::child_launcher::ChildLauncher,
        on_birth: impl FnOnce(&Birth, &Cancellation) -> io::Result<()>,
    ) -> io::Result<Self> {
        Self::spawn_internal(config, Some(launcher), on_birth)
    }
    fn spawn_internal(
        config: ExecutorConfig,
        launcher: Option<&crate::child_launcher::ChildLauncher>,
        on_birth: impl FnOnce(&Birth, &Cancellation) -> io::Result<()>,
    ) -> io::Result<Self> {
        let (listener, environment) = endpoint(&config)?;
        let scope = scope(&config)?;
        let mut command = crate::launch_identity::native_command(config.native.binary())?;
        command
            .args(config.native.spawn_args(&config.socket, &config.root))
            .env_clear()
            .envs(&environment)
            .envs(scope.as_deref().and_then(platform::contain::Scope::environment))
            .current_dir(&config.root);
        command
            .stdin(Stdio::null())
            .stdout(File::create(config.root.join("stdout.log"))?)
            .stderr(File::create(config.root.join("stderr.log"))?);
        // Any executor may hold an encrypted project's call (cl-984): none writes a core.
        #[cfg(unix)]
        platform::private_exec::limit_cores(&mut command).map_err(io::Error::from)?;
        // Its generation and kernel namespace stay held while it lives, past this machine's death.
        crate::launch_identity::inherit(
            &mut command,
            &[
                config.generation_hold.as_ref(),
                config.seal.kernel_hold.as_ref(),
            ],
        );
        let child = match launcher {
            Some(launcher) => launcher.spawn(command)?,
            None => command.spawn()?,
        };
        // Move the native executor child into its containment scope immediately after spawn.
        let child = match scope.as_deref().map(|scope| scope.adopt(child.id())) {
            Some(Err(error)) => {
                let mut child = child;
                let _ = child.kill();
                let _ = child.wait();
                return Err(error.into());
            }
            _ => child,
        };
        let launched = Unready {
            pid: child.id(),
            parent: std::process::id(),
            child: Some(child),
            exact: None,
            birth: None,
            scope,
        };
        Self::connect(config, listener, launched, on_birth)
    }

    /// An executor forked from this import-only one (`fork/1`), its imports done. It dials
    /// its own seam and is checked exactly as a spawned one is, with this process as its
    /// parent. Refused (no process exists) gives the configuration back for a spawn.
    pub(crate) fn fork(
        &mut self,
        config: ExecutorConfig,
        on_birth: impl FnOnce(&Birth, &Cancellation) -> io::Result<()>,
    ) -> io::Result<Forked> {
        let (listener, environment) = endpoint(&config)?;
        let scope = scope(&config)?;
        let mut forked = environment.clone();
        if let Some((name, token)) = scope.as_deref().and_then(platform::contain::Scope::environment) {
            forked.insert(name.into(), token.into());
        }
        let reply = self.command(
            &Command::Fork(Fork {
                socket: config.socket.clone(),
                root: config.root.clone(),
                environment: forked,
            }),
            &mut Baseline,
        );
        let pid = match reply {
            Ok(reply) if reply.ok && reply.hello.pid != 0 => reply.hello.pid,
            refused => {
                drop(listener);
                fs::remove_file(&config.socket)?;
                // A child the parent made before its channel failed carries the token too.
                if let Err(error) = scope.as_deref().map_or(Ok(0), platform::contain::Scope::end) {
                    tracing::warn!("refused fork's scope not ended: {error}");
                }
                return Ok(match refused {
                    Ok(reply) => Forked::Refused(
                        Box::new(config),
                        format!("{}: {}", reply.code, reply.detail),
                    ),
                    Err(error) => Forked::Lost(Box::new(config), error.to_string()),
                });
            }
        };
        // A fork starts in its parent's cgroup: move it into its own before it dials, so
        // ending it never touches the import-only parent. A token came with its environment.
        if let Some(scope) = &scope {
            scope.adopt(pid)?;
        }
        let launched = Unready {
            pid,
            parent: self.birth.pid,
            child: None,
            exact: None,
            birth: None,
            scope,
        };
        Self::connect(config, listener, launched, on_birth)
            .map(|executor| Forked::Ready(Box::new(executor)))
    }

    /// Wait for the launched process to dial or end, prove the connection is that process,
    /// and take its Hello. Until then every early return kills and reaps it: nothing
    /// authored has run, so no measurement is needed to end it.
    fn connect(
        config: ExecutorConfig,
        listener: LocalListener,
        mut unready: Unready,
        on_birth: impl FnOnce(&Birth, &Cancellation) -> io::Result<()>,
    ) -> io::Result<Self> {
        let pid = unready.pid;
        let birth = Birth::of(pid)?;
        let exact = Exact::open(&birth)?
            .ok_or_else(|| io::Error::other("launched executor has no exact birth"))?
            .with_scope(unready.scope.clone());
        unready.exact = Some(exact.try_clone()?);
        unready.birth = Some(birth.clone());
        if unready.child.is_none() && parent_of(pid)? != unready.parent {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "forked executor is not a child of the process it was forked from",
            ));
        }
        let cancellation = Cancellation {
            enabled: Arc::new(Mutex::new(true)),
            exact: Arc::new(exact.try_clone()?),
            serving: Arc::default(),
            killed: Arc::default(),
            line: Arc::default(),
            stopping: Arc::default(),
            lane_attached: false,
        };
        on_birth(&birth, &cancellation)?;
        // Wait for connection OR observed process death. No elapsed-time startup kill.
        let Some(stream) = listener.accept_unless(&exact)? else {
            let status = unready.ended()?;
            return Err(io::Error::other(EndedBeforeStart {
                status,
                stderr_tail: tail(&config.root.join("stderr.log")),
            }));
        };
        let credential = platform::handles::peer(&stream)?;
        if credential.pid != pid
            || credential.uid != crate::launch_identity::euid()
            || credential.gid != crate::launch_identity::egid()
        {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "device executor connection differs from launched process",
            ));
        }
        let parent = unready.parent;
        let lane_streams = LaneStreamRegistry::default();
        let stderr_root = config.root.clone();
        let mut executor = Self {
            child: None,
            forked: unready.child.is_none(),
            lane_attached: false,
            lane_streams: lane_streams.clone(),
            lane_registration: None,
            exact,
            writer: Arc::new(Mutex::new(stream.try_clone()?)),
            stream,
            birth,
            hello: Hello::default(),
            root: config.root,
            stderr_root,
            socket: config.socket,
            _generation_hold: config.generation_hold,
            retained: Vec::new(),
            cancellation,
            log_from: 0,
            call_log: None,
            memo: None,
            lookahead: Arc::default(),
            ephemeral_logs: config.ephemeral_logs,
        };
        end_channel_at_exit(executor.exact.try_clone()?, executor.stream.try_clone()?, lane_streams)?;
        let _ = executor.cancellation.line.set(executor.line());
        let hello = executor.command(&Command::Hello, &mut Baseline)?;
        let (mismatched, unreported) = config.seal.mismatches(&hello.hello.sealed);
        if !unreported.is_empty() {
            tracing::warn!("executor {pid} (Runtime {}) does not report sealed names {unreported:?}: it is older than this machine", hello.hello.runtime_version);
        }
        if !hello.ok
            || hello.hello.pid != executor.birth.pid
            || hello.hello.ppid != parent
            || hello.hello.pgid != executor.birth.pid
            || !mismatched.is_empty()
        {
            return Err(io::Error::other(format!(
                "stock executor hello did not identify the launched, sealed process \
                 (pid {}, parent {}, group {}; differing sealed names {mismatched:?})",
                hello.hello.pid, hello.hello.ppid, hello.hello.pgid
            )));
        }
        if let Some(relative) = unready.scope.as_deref().and_then(|s| s.cgroup_relative()) {
            let member = fs::read_to_string(format!("/proc/{}/cgroup", executor.birth.pid))?;
            if !member.lines().any(|line| line == format!("0::{relative}")) {
                return Err(io::Error::other("executor is outside its own cgroup"));
            }
        }
        // Proven: the executor now owns the child; the launch guard no longer kills it.
        executor.child = unready.child.take();
        unready.exact = None;
        unready.pid = 0;
        executor.hello = hello.hello;
        Ok(executor)
    }

    /// Open an additional concurrent `executor-api` lane connection on this multi-lane node-wide
    /// `cozy-runtime` daemon (`Command::OpenLane`, Phase 3 `#4346`).
    ///
    /// The returned [`DeviceExecutor`] shares the daemon's OS process (`birth` & `exact`) with
    /// `lane_attached = true`: dropping or terminating it closes ONLY its lane socket and leaves
    /// the shared node daemon and all sibling GPU lanes undisturbed.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_lane(
        &mut self,
        root: PathBuf,
        socket: PathBuf,
        lane_id: &str,
        devices: &str,
        daemon_seal: &Seal,
        generation_hold: Option<Arc<File>>,
        on_birth: impl FnOnce(&Birth, &Cancellation) -> io::Result<()>,
    ) -> io::Result<Self> {
        fs::create_dir_all(&root)?;
        platform::durable::set_mode(&root, 0o700)?;
        let listener = LocalListener::bind(&socket)?;
        #[cfg(unix)]
        platform::durable::set_mode(&socket, 0o600)?;

        let reply = self.command(
            &Command::OpenLane(OpenLane {
                socket: socket.clone(),
                lane_id: lane_id.to_owned(),
                devices: devices.to_owned(),
            }),
            &mut Baseline,
        );
        match reply {
            Ok(reply) if reply.ok => {}
            Ok(reply) => {
                drop(listener);
                let _ = fs::remove_file(&socket);
                return Err(io::Error::other(format!(
                    "node daemon refused open_lane ({}): {}",
                    reply.code, reply.detail
                )));
            }
            Err(err) => {
                drop(listener);
                let _ = fs::remove_file(&socket);
                return Err(err);
            }
        }

        let Some(stream) = listener.accept_unless_timeout(&self.exact, Duration::from_secs(10)).map_err(|err| {
            let _ = fs::remove_file(&socket);
            io::Error::from(err)
        })? else {
            drop(listener);
            let _ = fs::remove_file(&socket);
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "node daemon exited before connecting to opened lane socket",
            ));
        };
        let credential = platform::handles::peer(&stream)?;
        if credential.pid != self.birth.pid
            || credential.uid != crate::launch_identity::euid()
            || credential.gid != crate::launch_identity::egid()
        {
            let _ = fs::remove_file(&socket);
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "opened lane connection differs from node daemon process",
            ));
        }

        let exact = self.exact.try_clone()?;
        let cancellation = Cancellation {
            enabled: Arc::new(Mutex::new(true)),
            exact: Arc::new(exact.try_clone()?),
            serving: Arc::default(),
            killed: Arc::default(),
            line: Arc::default(),
            stopping: Arc::default(),
            lane_attached: true,
        };
        let token = self.lane_streams.register(stream.try_clone()?);
        let mut lane = Self {
            child: None,
            forked: false,
            lane_attached: true,
            lane_streams: LaneStreamRegistry::default(),
            lane_registration: Some((self.lane_streams.clone(), token)),
            exact,
            writer: Arc::new(Mutex::new(stream.try_clone()?)),
            stream,
            birth: self.birth.clone(),
            hello: Hello::default(),
            root,
            stderr_root: self.stderr_root.clone(),
            socket,
            _generation_hold: generation_hold,
            retained: Vec::new(),
            cancellation,
            log_from: 0,
            call_log: None,
            memo: None,
            lookahead: Arc::default(),
            ephemeral_logs: self.ephemeral_logs,
        };
        let _ = lane.cancellation.line.set(lane.line());

        let hello = lane.command(&Command::Hello, &mut Baseline)?;
        let (mismatched, _) = daemon_seal.mismatches(&hello.hello.sealed);
        if !hello.ok
            || hello.hello.pid != self.birth.pid
            || hello.hello.pgid != self.birth.pid
            || !mismatched.is_empty()
        {
            return Err(io::Error::other(format!(
                "node daemon lane hello did not identify the sealed daemon process \
                 (pid {}, group {}; differing sealed names {mismatched:?})",
                hello.hello.pid, hello.hello.pgid
            )));
        }
        lane.hello = hello.hello;
        on_birth(&lane.birth, &lane.cancellation)?;
        Ok(lane)
    }

    /// True when this executor handle is an attached lane on a shared node-wide `cozy-runtime`
    /// daemon (closing/terminating it closes only the lane socket, never the shared daemon PID).
    pub(crate) fn is_lane_attached(&self) -> bool {
        self.lane_attached
    }

    /// True while the underlying OS process has not exited.
    pub(crate) fn is_alive(&self) -> bool {
        !self.exact.ended()
    }
    /// The machine tier this executor's memoized stages look up and store in (`None` in zero-trace mode).
    pub(crate) fn keep_memo(&mut self, memo: Option<Arc<crate::memo::Memo>>) {
        self.memo = memo;
    }
    pub(crate) fn root_path(&self) -> &Path {
        &self.root
    }
    /// A request begins: an executor serves many submitters, so a failure quotes only the
    /// stderr written from here on.
    pub(crate) fn begin_request(&mut self) {
        self.log_from = fs::metadata(self.stderr_root.join("stderr.log")).map_or(0, |m| m.len());
        self.call_log = None;
    }
    /// The call it serves runs in `scratch` (`Invoke.scratch`), its output there.
    pub(crate) fn scratch_call(&mut self, scratch: &Path) {
        self.call_log = Some(scratch.join("stderr.log"));
    }
    /// The end of the stderr of the request it serves (its whole life before the first), as
    /// much as its triage bundle keeps.
    pub(crate) fn stderr_tail(&self) -> String {
        match &self.call_log {
            Some(log) => crate::process::tail_from(log, 0, crate::triage::MAX_STDERR),
            None => crate::process::tail_from(&self.stderr_root.join("stderr.log"), self.log_from, crate::triage::MAX_STDERR),
        }
    }

    pub(crate) fn registered_lane_stream_count(&self) -> usize {
        self.lane_streams.len()
    }
    pub(crate) fn line(&self) -> Line {
        Line(Arc::downgrade(&self.writer))
    }
    /// What tells this executor a client watches call `request`'s previews (`Command::Preview`);
    /// none for an executor that makes no previews.
    pub(crate) fn previews(&self, request: &str) -> Option<crate::execution::PreviewWatch> {
        let (line, request) = (self.line(), request.to_owned());
        (self.hello.previews > 0).then(|| -> crate::execution::PreviewWatch {
            Arc::new(move |for_ms| line.send(&Command::Preview(Preview { request_id: request.clone(), for_ms })))
        })
    }
    pub(crate) fn lookahead(&self) -> Lookahead {
        Lookahead { line: self.line(), state: self.lookahead.clone() }
    }
    pub(crate) fn abandoned_lookahead(&self) -> bool {
        self.lookahead.lock().unwrap().retire
    }
    pub(crate) fn cancellation(&self) -> Cancellation {
        Cancellation { enabled: Arc::new(Mutex::new(true)), ..self.cancellation.clone() }
    }
    /// Until it is dropped, a cancel may ask `request`'s invoke to stop instead of killing it.
    pub(crate) fn stoppable(&self, request: &str) -> Stoppable {
        let heard = Some(Instant::now());
        *self.cancellation.stopping.lock().unwrap() = Stopping { request: request.into(), heard, ..Stopping::default() };
        Stoppable(self.cancellation.stopping.clone())
    }
    /// A cancel killed it.
    pub(crate) fn killed(&self) -> bool {
        self.cancellation.killed.load(Ordering::Acquire)
    }
    /// It goes back to its pool, serving no call; false when a cancel killed it meanwhile.
    pub(crate) fn idle(&self) -> bool {
        self.cancellation.serve("")
    }

    pub(crate) fn observer_pidfd(&self) -> io::Result<File> {
        Ok(self.exact.try_clone()?.into_file())
    }

    /// Retain a source/resource until this exact receiver exits, including owner-handle loss.
    /// Observer lifetimes must never own the DeviceExecutor handle.
    pub(crate) fn retain_until_exit(&mut self, resource: impl Send + 'static) {
        self.retained.push(Box::new(resource));
    }

    /// One command, answered: it ends with its reply, or when the executor ends (a cancel kills
    /// it, which closes the channel).
    pub(crate) fn command(
        &mut self,
        command: &Command,
        services: &mut impl Services,
    ) -> io::Result<Frame> {
        let result = self.exchange(command, services);
        // Whatever the run was computing when its exchange ended, its waiters compute themselves.
        if let (Some(memo), Some((run, _))) = (&self.memo, spool(command)) {
            memo.release(run);
        }
        result
    }

    /// One command bounded by a **hard wall-clock execution watchdog** (`hard_deadline`).
    ///
    /// Unlike the cooperative silence timeout (which resets on progress frames), `hard_deadline`
    /// cannot be extended by progress spam or a hung GPU kernel. On expiry, parent Engine sends
    /// immediate `SIGKILL` (`self.exact.kill()`) to tear down the isolated child's dedicated
    /// CUDA/Metal context and reclaim 100% of its VRAM (`#4591`).
    pub(crate) fn command_with_hard_deadline(
        &mut self,
        command: &Command,
        services: &mut impl Services,
        hard_deadline: Duration,
    ) -> io::Result<Frame> {
        let result =
            self.exchange_with_deadlines(command, services, exec_silence_timeout(), Some(hard_deadline));
        if let (Some(memo), Some((run, _))) = (&self.memo, spool(command)) {
            memo.release(run);
        }
        result
    }

    fn exchange(
        &mut self,
        command: &Command,
        services: &mut impl Services,
    ) -> io::Result<Frame> {
        self.exchange_with_deadlines(command, services, exec_silence_timeout(), None)
    }

    #[cfg(test)]
    fn exchange_with_timeout(
        &mut self,
        command: &Command,
        services: &mut impl Services,
        silence_timeout: Duration,
    ) -> io::Result<Frame> {
        self.exchange_with_deadlines(command, services, silence_timeout, None)
    }

    fn exchange_with_deadlines(
        &mut self,
        command: &Command,
        services: &mut impl Services,
        silence_timeout: Duration,
        hard_deadline: Option<Duration>,
    ) -> io::Result<Frame> {
        let result = self.exchange_inner(command, services, silence_timeout, hard_deadline);
        let _ = self.stream.set_read_timeout(None);
        result
    }

    fn hard_watchdog_timed_out(
        &self,
        request: Option<&str>,
        command_name: &str,
        hard_deadline: Duration,
    ) -> io::Error {
        let pid = self.birth.pid;
        tracing::warn!(
            request = request.unwrap_or(""),
            command = command_name,
            pid,
            watchdog_ms = hard_deadline.as_millis() as u64,
            "isolated custom GPU kernel worker exceeded hard execution watchdog; sending SIGKILL"
        );
        self.cancellation.killed.store(true, Ordering::Release);
        let _ = self.exact.kill();
        let _ = self.stream.shutdown(std::net::Shutdown::Both);
        io::Error::new(
            io::ErrorKind::TimedOut,
            CustomKernelWatchdogTimeout {
                timeout: hard_deadline,
                pid,
            },
        )
    }

    fn silence_timed_out(
        &self,
        request: Option<&str>,
        command_name: &str,
        silence_timeout: Duration,
    ) -> io::Error {
        tracing::warn!(
            request = request.unwrap_or(""),
            command = command_name,
            silent_s = silence_timeout.as_secs(),
            lane_attached = self.lane_attached,
            "executor produced no progress or reply frames within silence watchdog; stopping"
        );
        let _ = self.cancellation.kill();
        io::Error::new(
            io::ErrorKind::TimedOut,
            ExecutorSilenceTimeout {
                timeout: silence_timeout,
            },
        )
    }

    fn exchange_inner(
        &mut self,
        command: &Command,
        services: &mut impl Services,
        silence_timeout: Duration,
        hard_deadline: Option<Duration>,
    ) -> io::Result<Frame> {
        let request = match command {
            Command::PrepareRequest(c) => Some(c.request_id.as_str()),
            Command::Invoke(c) => Some(c.request_id.as_str()),
            Command::Map(c) if !c.request_id.is_empty() => Some(c.request_id.as_str()),
            _ => None,
        };
        let mut sent = false;
        if let Command::PrepareRequest(command) = command {
            let mut state = self.lookahead.lock().unwrap();
            if state.retire {
                return Err(io::Error::other(AbandonedPreparation));
            }
            if let Some(queued) = &mut state.queued {
                if queued.canceled || &queued.command != command {
                    return Err(io::Error::other(AbandonedPreparation));
                }
                queued.promoted = true;
                if let Some(reply) = queued.reply.take() {
                    state.queued = None;
                    tracing::info!(request = %command.request_id, "request lookahead reused");
                    return Ok(reply);
                }
                sent = true;
            }
        }
        if !sent {
            let bytes = command_bytes(command)?;
            seam::write_body(&mut self.writer.lock().unwrap(), &bytes)?;
        }
        let started = Instant::now();
        let mut last_activity = Instant::now();
        loop {
            let hard_remaining = match hard_deadline {
                Some(limit) => match limit.checked_sub(started.elapsed()).filter(|r| !r.is_zero()) {
                    Some(rem) => Some(rem),
                    None => {
                        return Err(self.hard_watchdog_timed_out(request, command.name(), limit));
                    }
                },
                None => None,
            };
            let silence_remaining = match silence_timeout
                .checked_sub(last_activity.elapsed())
                .filter(|remaining| !remaining.is_zero())
            {
                Some(rem) => rem,
                None => {
                    return Err(self.silence_timed_out(request, command.name(), silence_timeout));
                }
            };
            let remaining = match hard_remaining {
                Some(hard_rem) => silence_remaining.min(hard_rem),
                None => silence_remaining,
            };
            self.stream.set_read_timeout(Some(remaining))?;
            let frame = match read_frame(&mut self.stream) {
                Ok(Some(frame)) => frame,
                Ok(None) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "stock executor EOF before reply",
                    ));
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error)
                    if matches!(
                        error.kind(),
                        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                    ) =>
                {
                    if let Some(limit) = hard_deadline {
                        if started.elapsed() >= limit {
                            return Err(
                                self.hard_watchdog_timed_out(request, command.name(), limit)
                            );
                        }
                        if silence_timeout
                            .checked_sub(last_activity.elapsed())
                            .is_some_and(|rem| !rem.is_zero())
                        {
                            // Kernel socket timer rounded early before `hard_deadline` while
                            // silence budget remains; loop and re-check cleanly.
                            continue;
                        }
                    }
                    return Err(self.silence_timed_out(request, command.name(), silence_timeout));
                }
                Err(error) => return Err(error),
            };
            self.cancellation.heard(&frame);
            let pending = request != Some(frame.request_id.as_str())
                && self.lookahead.lock().unwrap().queued.as_ref()
                    .is_some_and(|queued| queued.command.request_id == frame.request_id);
            let outside = pending
                || request.is_some_and(|id| !frame.request_id.is_empty() && frame.request_id != id);
            match frame.event {
                Some(Event::Request) if !frame.malformed.is_empty() => {
                    refuse_malformed(&mut self.writer.lock().unwrap(), &frame)?
                }
                Some(Event::Progress) if !frame.malformed.is_empty() => (),
                Some(Event::Progress) if outside => (),
                Some(Event::Progress) => {
                    last_activity = Instant::now();
                    services.progress(&frame);
                }
                Some(Event::Request) if outside => {
                    // A queued preflight has no current attempt's spool or child-call grants.
                    last_activity = Instant::now();
                    self.answer(&frame, &mut Baseline)?;
                }
                Some(Event::Request)
                    if matches!(frame.request, Some(Request::StageMemoLookup(_) | Request::StageMemoStore(_))) =>
                {
                    last_activity = Instant::now();
                    let answer = match (&self.memo, spool(command)) {
                        (Some(memo), Some((run, spool))) => memo.answer(run, spool, frame.seq, frame.request.as_ref().expect("a memo request")),
                        _ => Answer::unavailable(frame.seq),
                    };
                    write_frame(&mut self.writer.lock().unwrap(), &answer)?;
                }
                Some(Event::Request) => {
                    last_activity = Instant::now();
                    self.answer(&frame, services)?;
                }
                Some(Event::Unknown) => (),
                None if frame.reply == command.name() && request.is_none_or(|id|
                    frame.request_id == id
                ) => {
                    if sent {
                        self.lookahead.lock().unwrap().queued = None;
                        tracing::info!(request = %frame.request_id, "request lookahead reused");
                    }
                    return Ok(frame);
                }
                None if frame.reply == "prepare_request" => {
                    last_activity = Instant::now();
                    let mut state = self.lookahead.lock().unwrap();
                    let Some(queued) = state.queued.as_mut().filter(|q| q.command.request_id == frame.request_id) else {
                        return Err(io::Error::other(format!(
                            "unexpected queued preparation reply (reply_request_id={:?}, expected_request_id={:?}, ok={}, code={:?}, detail={:?})",
                            frame.request_id,
                            request.unwrap_or(""),
                            frame.ok,
                            frame.code,
                            frame.detail,
                        )));
                    };
                    tracing::info!(request = %frame.request_id, ok = frame.ok, "request lookahead ready");
                    if queued.canceled {
                        state.queued = None;
                    } else {
                        queued.reply = Some(frame);
                    }
                }
                None => return Err(io::Error::other(format!(
                    "out-of-order stock executor reply (reply={:?}, expected={:?}, reply_request_id={:?}, expected_request_id={:?}, ok={}, code={:?}, detail={:?})",
                    frame.reply,
                    command.name(),
                    frame.request_id,
                    request.unwrap_or(""),
                    frame.ok,
                    frame.code,
                    frame.detail,
                ))),
            }
        }
    }

    fn answer(&mut self, frame: &Frame, services: &mut impl Services) -> io::Result<()> {
        let descriptor = match frame.descriptor {
            true => Some(File::from(platform::handles::recv_fd(&self.stream)?)),
            false => None,
        };
        let (mut answer, descriptor) = services.request(frame, descriptor)?;
        answer.event = "answer".into();
        answer.seq = frame.seq;
        answer.descriptor = descriptor.is_some();
        let mut writer = self.writer.lock().unwrap();
        write_frame(&mut writer, &answer)?;
        if let Some(descriptor) = descriptor {
            platform::handles::send_fd(&writer, &descriptor)?;
        }
        Ok(())
    }

    /// Its Start's `memo`: the tiers its stage memo serves, when this machine memoizes.
    pub(crate) fn memo_settings(&self) -> Option<MemoSettings> {
        self.memo.as_ref().map(|_| MemoSettings { process_bytes: -1, entry_bytes: crate::memo::ENTRY_BYTES })
    }

    /// Kills the executor now; its reap follows (`terminate`), on this thread or another.
    pub(crate) fn kill(&self) -> io::Result<()> {
        self.exact.kill().map_err(io::Error::from)
    }

    /// Ends the executor: closes its channel, kills it (nothing waits on it to stop by itself),
    /// reaps it and releases what it held. Blocks until it is gone.
    ///
    /// For a `lane_attached` handle on a shared node-wide daemon, closes ONLY the lane stream and
    /// cleans up its socket/retained holds without killing the shared daemon process.
    pub(crate) fn terminate(mut self) -> io::Result<Ended> {
        let parts = self.parts();
        parts.end()
    }

    /// Gracefully ends the executor by closing its channel first and waiting up to `grace` for it
    /// to run cleanup/teardown (e.g. shutting down a detached shared `cozy-llama` sidecar) before
    /// falling back to `SIGKILL` + `reap_group`.
    pub(crate) fn terminate_gracefully(mut self, grace: Duration) -> io::Result<Ended> {
        let parts = self.parts();
        parts.end_with_grace(grace)
    }

    fn parts(&mut self) -> Ending {
        let _ = self.stream.shutdown(std::net::Shutdown::Both);
        if let Some((registry, token)) = self.lane_registration.take() {
            registry.unregister(token);
        }
        if !self.lane_attached {
            self.lane_streams.shutdown_all();
        }
        Ending {
            exact: self.exact.try_clone().map_err(io::Error::from),
            child: self.child.take(),
            forked: std::mem::take(&mut self.forked),
            lane_attached: std::mem::take(&mut self.lane_attached),
            retained: std::mem::take(&mut self.retained),
            socket: std::mem::take(&mut self.socket),
            ephemeral_root: self.ephemeral_logs.then(|| std::mem::take(&mut self.root)),
        }
    }
}

#[cfg(test)]
impl DeviceExecutor {
    /// Builds a minimal `DeviceExecutor` backed by a real child process and optional `retained`
    /// drop hooks, for unit tests that exercise `Zygote` lifecycle and teardown ordering.
    pub(crate) fn stub_for_test(child: Child, mut retained: Vec<Box<dyn Send>>) -> io::Result<Self> {
        let birth = Birth::of(child.id())?;
        let exact = Exact::open(&birth)?
            .ok_or_else(|| io::Error::other("test child has no exact birth"))?;
        let (stream, peer) = platform::ipc::pair()?;
        retained.push(Box::new(peer));
        let writer = Arc::new(Mutex::new(stream.try_clone()?));
        let cancellation = Cancellation {
            enabled: Arc::new(Mutex::new(true)),
            exact: Arc::new(exact.try_clone()?),
            serving: Arc::default(),
            killed: Arc::default(),
            line: Arc::default(),
            stopping: Arc::default(),
            lane_attached: false,
        };
        Ok(Self {
            child: Some(child),
            forked: false,
            lane_attached: false,
            lane_streams: LaneStreamRegistry::default(),
            lane_registration: None,
            exact,
            stream,
            writer,
            birth,
            hello: Hello::default(),
            root: PathBuf::new(),
            stderr_root: PathBuf::new(),
            socket: PathBuf::new(),
            _generation_hold: None,
            retained,
            cancellation,
            log_from: 0,
            call_log: None,
            memo: None,
            lookahead: Arc::default(),
            ephemeral_logs: false,
        })
    }
}

/// A launched process before its Hello proves it: dropped, it is killed (and reaped by its
/// parent: this machine, or the executor it was forked from).
struct Unready {
    /// 0 once the executor owns the process.
    pid: u32,
    /// The process it must be a child of: this machine, or the executor it was forked from.
    parent: u32,
    child: Option<Child>,
    exact: Option<Exact>,
    birth: Option<Birth>,
    /// Its own scope, ended with it if it never becomes an executor.
    scope: Option<Arc<platform::contain::Scope>>,
}
impl Unready {
    /// Its exit status, once the process is seen to have exited.
    fn ended(&mut self) -> io::Result<ExitStatus> {
        match self.child.as_mut() {
            Some(child) => child.wait(),
            None => Ok(self
                .birth
                .as_ref()
                .and_then(zombie_status)
                .unwrap_or_else(|| exit_status(0))),
        }
    }
}
impl Drop for Unready {
    fn drop(&mut self) {
        if self.pid == 0 {
            return;
        }
        let exact = self.exact.take().or_else(|| {
            Birth::of(self.pid)
                .ok()
                .and_then(|birth| Exact::open(&birth).ok().flatten())
        });
        if let Some(exact) = &exact {
            let _ = exact.kill();
        }
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if let Some(scope) = self.scope.take() {
            let _ = scope.end();
        }
    }
}

/// The executor's exit ends its channel at once, and whatever it left in its scope: a child it
/// forked (a data loader's worker) can hold the socket open past it, and a read would then never
/// see the end. The command waiting on it returns, and the run fails with the exit's status.
fn end_channel_at_exit(
    exact: Exact,
    stream: LocalStream,
    lane_streams: LaneStreamRegistry,
) -> io::Result<()> {
    std::thread::Builder::new().name(format!("exit-{}", exact.birth().pid)).spawn(move || {
        if exact.wait().is_ok() {
            let _ = exact.kill();
            let _ = stream.shutdown(std::net::Shutdown::Both);
            lane_streams.shutdown_all();
        }
    })?;
    Ok(())
}

/// Everything an executor's teardown must hold until its exit is observed.
struct Ending {
    exact: io::Result<Exact>,
    child: Option<Child>,
    forked: bool,
    lane_attached: bool,
    retained: Vec<Box<dyn Send>>,
    socket: PathBuf,
    ephemeral_root: Option<PathBuf>,
}
impl Ending {
    fn end(self) -> io::Result<Ended> {
        self.end_with_grace(Duration::ZERO)
    }

    fn end_with_grace(mut self, grace: Duration) -> io::Result<Ended> {
        if self.lane_attached {
            if !self.socket.as_os_str().is_empty() {
                let _ = fs::remove_file(&self.socket);
            }
            drop(std::mem::take(&mut self.retained));
            if let Some(root) = self.ephemeral_root.take().filter(|p| !p.as_os_str().is_empty()) {
                let _ = fs::remove_dir_all(&root);
            }
            // If the shared node-wide daemon OS process itself actually crashed/exited, preserve
            // its real exit status and cgroup `oom_killed` evidence for triage instead of
            // fabricating a clean exit(0).
            if let Ok(exact) = &self.exact {
                if exact.ended() {
                    let oom_killed = exact.scope().is_some_and(|scope| scope.oom_killed());
                    let status = zombie_status(exact.birth()).unwrap_or_else(|| exit_status(1));
                    return Ok(Ended {
                        status,
                        stragglers: 0,
                        oom_killed,
                    });
                }
            }
            return Ok(Ended {
                status: exit_status(0),
                stragglers: 0,
                oom_killed: false,
            });
        }
        let exact = match &self.exact {
            Ok(exact) => exact,
            Err(error) => {
                // An unobservable receiver is not authority to release its sources.
                std::mem::forget(std::mem::take(&mut self.retained));
                return Err(io::Error::other(format!(
                    "executor exit unobservable: {error}"
                )));
            }
        };
        let exited_gracefully = if !grace.is_zero() {
            exact.wait_for(grace).unwrap_or(false)
        } else {
            false
        };
        if !exited_gracefully {
            let _ = exact.kill();
        }
        // Followers (degree > 1) stay in the leader's group and are ended too.
        let mut ended = match reap_group(exact, self.child.take()) {
            Ok(ended) => ended,
            Err(error) => {
                // Stuck in the kernel: what it retains goes once it exits, if ever.
                let retained = std::mem::take(&mut self.retained);
                match exact.try_clone() {
                    Ok(exact) => {
                        let pid = exact.birth().pid;
                        let kept = std::thread::Builder::new().name(format!("retained-{pid}")).spawn(move || {
                            if exact.wait().is_ok() {
                                drop(retained);
                            } else {
                                std::mem::forget(retained);
                            }
                        });
                        if let Err(spawn) = kept {
                            tracing::warn!("pid {pid}'s retained sources went before its exit: {spawn}");
                        }
                    }
                    Err(_) => std::mem::forget(retained),
                }
                return Err(error);
            }
        };
        if self.forked {
            ended.status = zombie_status(exact.birth()).unwrap_or(ended.status);
        }
        if !self.socket.as_os_str().is_empty() {
            let _ = fs::remove_file(&self.socket);
        }
        drop(std::mem::take(&mut self.retained));
        if let Some(root) = self.ephemeral_root.take().filter(|p| !p.as_os_str().is_empty()) {
            let _ = fs::remove_file(root.join("stdout.log"));
            let _ = fs::remove_file(root.join("stderr.log"));
            let _ = fs::remove_dir_all(&root);
        }
        Ok(ended)
    }
}

/// Dropping the handle ends the executor before returning: whoever releases its slot or
/// reservation next does so after its exit, on every path including early returns.
impl Drop for DeviceExecutor {
    fn drop(&mut self) {
        if self.child.is_none()
            && !self.forked
            && !self.lane_attached
            && self.retained.is_empty()
        {
            return;
        }
        if let Err(error) = self.parts().end() {
            tracing::warn!("executor teardown: {error}");
        }
    }
}

pub(crate) fn read_result(spool: &Path, reply: &Frame) -> io::Result<Value> {
    if !reply.ok
        || reply
            .outcome
            .as_ref()
            .is_none_or(|outcome| outcome.terminal != "succeeded")
    {
        return Err(io::Error::other(
            "stock invocation has no successful typed outcome",
        ));
    }
    if !reply.quiescent || !reply.poisoned.is_empty() {
        return Err(io::Error::other(
            "stock invocation did not settle quiescent",
        ));
    }
    let reference = reply
        .result_ref
        .as_ref()
        .ok_or_else(|| io::Error::other("stock invocation has no retained result reference"))?;
    let mut bytes = Vec::new();
    open_artifact(spool, Path::new(RESULT_DOCUMENT))?.read_to_end(&mut bytes)?;
    if bytes.len() as u64 != reference.length
        || format!("sha256:{}", tensorfs::sha256::hex_digest(&bytes)) != reference.digest
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "spooled result identity differs from executor reference",
        ));
    }
    serde_json::from_slice(&bytes).map_err(io::Error::other)
}
fn write_frame(
    stream: &mut LocalStream,
    value: &impl Serialize,
) -> io::Result<()> {
    let value = serde_json::to_value(value)?;
    scan(&value)?;
    seam::write_body(stream, &serde_json::to_vec(&value)?)
}
/// SDK control framing shared with the CPU source-qualification receiver.
pub(crate) fn read_frame(stream: &mut LocalStream) -> io::Result<Option<Frame>> {
    seam::read_body(stream)?.map(|bytes| decode_frame(&bytes)).transpose()
}

/// Every field of a frame is optional, and the Runtime spells an absent one as null as often as
/// it leaves it out (`call_request`, run 5257): a null field reads as absent.
fn decode_frame(bytes: &[u8]) -> io::Result<Frame> {
    let mut fields: serde_json::Map<String, Value> =
        serde_json::from_slice(bytes).map_err(io::Error::other)?;
    fields.retain(|_, value| !value.is_null());
    let event = match fields.get("event").and_then(Value::as_str) {
        Some("request") => Some(Event::Request),
        Some("progress") => Some(Event::Progress),
        _ => None,
    };
    let seq = fields.get("seq").and_then(Value::as_u64);
    let descriptor = fields.get("descriptor").and_then(Value::as_bool).unwrap_or(false);
    let reply = fields.get("reply").and_then(Value::as_str).unwrap_or_default().to_owned();
    let request = (event == Some(Event::Request)).then(|| Request::decode(Value::Object(fields.clone())));
    let frame: Result<Frame, _> = serde_path_to_error::deserialize(Value::Object(fields));
    let frame = match (frame, request) {
        (Ok(_), Some(Err(why))) => Err(why),
        (Ok(frame), request) => Ok(Frame { request: request.and_then(Result::ok), ..frame }),
        (Err(error), _) => Err(error.to_string()),
    };
    frame.or_else(|error| match (event, seq) {
        (Some(Event::Request), Some(seq)) => Ok(Frame {
            event,
            seq,
            descriptor,
            malformed: error.clone(),
            ..Frame::default()
        }),
        (Some(Event::Progress), _) => Ok(Frame {
            event,
            malformed: error,
            ..Frame::default()
        }),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("executor_reply_malformed: the executor's `{reply}` reply: {error}"),
        )),
    })
}

/// A request this machine cannot decode is refused alone, under its own sequence number,
/// after the fd it announced is taken off the socket: the executor's call goes on.
fn refuse_malformed(
    stream: &mut LocalStream,
    frame: &Frame,
) -> io::Result<()> {
    if frame.descriptor {
        drop(platform::handles::recv_fd(stream)?);
    }
    let answer = refused(frame.seq, "malformed_request", frame.malformed.clone());
    write_frame(stream, &answer)
}
fn scan(value: &Value) -> io::Result<()> {
    match value {
        Value::Object(fields) => {
            for (name, value) in fields {
                if ["token", "credential", "authorization", "secret", "jwt"]
                    .contains(&name.to_lowercase().as_str())
                {
                    return Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        "credential cannot cross device executor seam",
                    ));
                }
                scan(value)?;
            }
        }
        Value::Array(values) => {
            for value in values {
                scan(value)?;
            }
        }
        _ => (),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancel_wait_remaining_caps_long_step_and_ignores_non_step_resets() {
        let t0 = Instant::now();

        // 1. A 300s prior step MUST be capped at `MAX_CANCEL_GRACE` (10s), never 600s.
        let mut long_stopping = Stopping {
            request: "req-long".into(),
            stepped: true,
            asked: true,
            asked_at: Some(t0),
            since: 0,
            heard: Some(t0),
            longest: Duration::from_secs(300),
        };
        assert_eq!(
            Cancellation::cancel_wait_remaining(
                &mut long_stopping,
                t0,
                DEFAULT_CANCEL_GRACE,
                MAX_CANCEL_GRACE
            ),
            Some(MAX_CANCEL_GRACE)
        );
        assert_eq!(
            Cancellation::cancel_wait_remaining(
                &mut long_stopping,
                t0 + MAX_CANCEL_GRACE,
                DEFAULT_CANCEL_GRACE,
                MAX_CANCEL_GRACE
            ),
            None
        );

        // 2. Continuous non-step frames resetting `heard = now` MUST NOT extend past `asked_at + MAX_CANCEL_GRACE`.
        let mut chatty_stopping = Stopping {
            request: "req-chatty".into(),
            stepped: true,
            asked: true,
            asked_at: Some(t0),
            since: 0,
            heard: Some(t0 + Duration::from_secs(9)),
            longest: Duration::from_millis(500),
        };
        assert_eq!(
            Cancellation::cancel_wait_remaining(
                &mut chatty_stopping,
                t0 + Duration::from_secs(9) + Duration::from_millis(500),
                DEFAULT_CANCEL_GRACE,
                MAX_CANCEL_GRACE
            ),
            Some(Duration::from_millis(500))
        );
        chatty_stopping.heard = Some(t0 + MAX_CANCEL_GRACE);
        assert_eq!(
            Cancellation::cancel_wait_remaining(
                &mut chatty_stopping,
                t0 + MAX_CANCEL_GRACE,
                DEFAULT_CANCEL_GRACE,
                MAX_CANCEL_GRACE
            ),
            None,
            "wall-clock cap from asked_at must fire even when heard == now"
        );

        // 3. Zero prior `longest` uses `DEFAULT_CANCEL_GRACE` (5s), never 60s.
        let mut zero_stopping = Stopping {
            request: "req-zero".into(),
            stepped: false,
            asked: true,
            asked_at: Some(t0),
            since: 0,
            heard: Some(t0),
            longest: Duration::ZERO,
        };
        assert_eq!(
            Cancellation::cancel_wait_remaining(
                &mut zero_stopping,
                t0,
                DEFAULT_CANCEL_GRACE,
                MAX_CANCEL_GRACE
            ),
            Some(DEFAULT_CANCEL_GRACE)
        );

        // 4. Pre-cancel silence (e.g. 6s elapsed since `"encoding prompt"` before cancel was
        //    asked) MUST still grant the full `DEFAULT_CANCEL_GRACE` (never 0ms).
        let t_cancel = t0 + Duration::from_secs(6);
        let mut pre_silent = Stopping {
            request: "req-presilent".into(),
            stepped: false,
            asked: true,
            asked_at: Some(t_cancel),
            since: 0,
            heard: Some(t0),
            longest: Duration::ZERO,
        };
        assert_eq!(
            Cancellation::cancel_wait_remaining(
                &mut pre_silent,
                t_cancel,
                DEFAULT_CANCEL_GRACE,
                MAX_CANCEL_GRACE
            ),
            Some(DEFAULT_CANCEL_GRACE),
            "pre-cancel silence must not eat into post-cancel cooperative grace"
        );

        // 5. Quick 10ms startup stage frames (`longest = 10ms`) MUST be floored to
        //    `DEFAULT_CANCEL_GRACE` (5s), never 20ms (< 150ms LLM poll / 2s LLM cancel grace).
        let mut quick_stages = Stopping {
            request: "req-quick".into(),
            stepped: false,
            asked: true,
            asked_at: Some(t0),
            since: 0,
            heard: Some(t0),
            longest: Duration::from_millis(10),
        };
        assert_eq!(
            Cancellation::cancel_wait_remaining(
                &mut quick_stages,
                t0,
                DEFAULT_CANCEL_GRACE,
                MAX_CANCEL_GRACE
            ),
            Some(DEFAULT_CANCEL_GRACE),
            "quick startup stage frames must not shrink cooperative grace below DEFAULT_CANCEL_GRACE"
        );
    }

    #[test]
    fn lane_attached_cancel_and_heard_kill_do_not_deadlock() {
        let birth = Birth::own().expect("own birth");
        let exact = Arc::new(Exact::open(&birth).expect("open own").expect("exact"));

        // 1. `cancel()` on a `lane_attached` handle whose IPC stream is closed (send fails ->
        //    falls through to `self.kill()`): MUST NOT self-deadlock on `self.serving`.
        {
            let (engine_stream, exec_stream) = platform::ipc::pair().expect("ipc pair");
            drop(exec_stream); // Force `line.send(&Command::Cancel)` to fail with BrokenPipe.
            let writer = Arc::new(Mutex::new(engine_stream));
            let line = Line(Arc::downgrade(&writer));
            let line_lock = Arc::new(OnceLock::new());
            let _ = line_lock.set(line);

            let cancellation = Cancellation {
                enabled: Arc::new(Mutex::new(true)),
                exact: Arc::clone(&exact),
                serving: Arc::new(Mutex::new("req-broken-lane".into())),
                killed: Arc::new(AtomicBool::new(false)),
                line: line_lock,
                stopping: Arc::new(Mutex::new(Stopping {
                    request: "req-broken-lane".into(),
                    stepped: false,
                    asked: false,
                    asked_at: None,
                    since: 0,
                    heard: Some(Instant::now() - Duration::from_secs(6)),
                    longest: Duration::from_millis(10),
                })),
                lane_attached: true,
            };

            cancellation
                .cancel("req-broken-lane")
                .expect("cancel on broken lane must fall through to kill without deadlock");
            assert!(cancellation.killed.load(Ordering::Acquire));
            drop(writer);
        }

        // 2. `heard()` hitting `since >= 2` on a `lane_attached` handle: MUST drop `stopping`
        //    before calling `self.kill()` (avoiding AB-BA lock inversion with `cancel()`).
        {
            let (engine_stream, mut exec_stream) = platform::ipc::pair().expect("ipc pair");
            let writer = Arc::new(Mutex::new(engine_stream));
            let line = Line(Arc::downgrade(&writer));
            let line_lock = Arc::new(OnceLock::new());
            let _ = line_lock.set(line);

            let cancellation = Cancellation {
                enabled: Arc::new(Mutex::new(true)),
                exact: Arc::clone(&exact),
                serving: Arc::new(Mutex::new("req-two-steps".into())),
                killed: Arc::new(AtomicBool::new(false)),
                line: line_lock,
                stopping: Arc::new(Mutex::new(Stopping {
                    request: "req-two-steps".into(),
                    stepped: true,
                    asked: true,
                    asked_at: Some(Instant::now()),
                    since: 1,
                    heard: Some(Instant::now()),
                    longest: Duration::from_millis(50),
                })),
                lane_attached: true,
            };

            let step_frame = Frame {
                event: Some(Event::Progress),
                request_id: "req-two-steps".into(),
                position: Some(2),
                total: Some(10),
                step_ms: Some(12.5),
                ..Frame::default()
            };
            cancellation.heard(&step_frame);
            assert!(cancellation.killed.load(Ordering::Acquire));

            let mut saw_eof = false;
            for _ in 0..4 {
                match executor_api::read_frame(&mut exec_stream) {
                    Ok(Some(_)) => {}
                    Ok(None) | Err(_) => {
                        saw_eof = true;
                        break;
                    }
                }
            }
            assert!(saw_eof, "heard() kill must shut down the lane stream cleanly");
            drop(writer);
        }

        // 3. `cancel()` resets `stopping.heard` to `now` so pre-cancel silence never triggers
        //    instant 0ms escalation.
        {
            let (engine_stream, _exec_stream) = platform::ipc::pair().expect("ipc pair");
            let writer = Arc::new(Mutex::new(engine_stream));
            let line = Line(Arc::downgrade(&writer));
            let line_lock = Arc::new(OnceLock::new());
            let _ = line_lock.set(line);

            let old_heard = Instant::now() - Duration::from_secs(6);
            let cancellation = Cancellation {
                enabled: Arc::new(Mutex::new(true)),
                exact: Arc::clone(&exact),
                serving: Arc::new(Mutex::new("req-reset-heard".into())),
                killed: Arc::new(AtomicBool::new(false)),
                line: line_lock,
                stopping: Arc::new(Mutex::new(Stopping {
                    request: "req-reset-heard".into(),
                    stepped: false,
                    asked: false,
                    asked_at: None,
                    since: 0,
                    heard: Some(old_heard),
                    longest: Duration::from_millis(10),
                })),
                lane_attached: true,
            };

            cancellation.cancel("req-reset-heard").expect("cancel ok");
            {
                let st = cancellation.stopping.lock().unwrap();
                let asked_at = st.asked_at.expect("asked_at stamped");
                let heard = st.heard.expect("heard stamped");
                assert!(
                    heard >= asked_at,
                    "cancel() must reset stopping.heard to >= asked_at (not keep 6s-old pre-cancel heard)"
                );
            }
            *cancellation.stopping.lock().unwrap() = Stopping::default();
            drop(writer);
        }
    }

    #[test]
    fn cancellation_watch_escalates_with_long_step_and_continuous_non_step_frames() {
        let birth = Birth::own().expect("own birth");
        let exact = Arc::new(Exact::open(&birth).expect("open own").expect("exact"));

        // Case A: `stopping.longest = 300s` + continuous non-step frames arriving every 20ms after
        // cancel -> `watch_with_bounds` MUST still escalate to `kill()` within `max_grace`.
        {
            let (engine_stream, mut exec_stream) = platform::ipc::pair().expect("ipc pair");
            let writer = Arc::new(Mutex::new(engine_stream));
            let line = Line(Arc::downgrade(&writer));
            let line_lock = Arc::new(OnceLock::new());
            let _ = line_lock.set(line);

            let cancellation = Cancellation {
                enabled: Arc::new(Mutex::new(true)),
                exact: Arc::clone(&exact),
                serving: Arc::new(Mutex::new("req-bounded".into())),
                killed: Arc::new(AtomicBool::new(false)),
                line: line_lock,
                stopping: Arc::new(Mutex::new(Stopping {
                    request: "req-bounded".into(),
                    stepped: true,
                    asked: true,
                    asked_at: Some(Instant::now()),
                    since: 0,
                    heard: Some(Instant::now()),
                    longest: Duration::from_secs(300),
                })),
                lane_attached: true,
            };

            let stop_pumper = Arc::new(AtomicBool::new(false));
            let pumper_flag = Arc::clone(&stop_pumper);
            let pumper_cancel = cancellation.clone();
            let pumper = std::thread::spawn(move || {
                let non_step = Frame {
                    event: Some(Event::Progress),
                    request_id: "req-bounded".into(),
                    stage: "expanding prompt".into(),
                    ..Frame::default()
                };
                while !pumper_flag.load(Ordering::Acquire) {
                    pumper_cancel.heard(&non_step);
                    std::thread::sleep(Duration::from_millis(20));
                }
            });

            let t0 = Instant::now();
            cancellation.watch_with_bounds(
                "req-bounded",
                Duration::from_millis(120),
                Duration::from_millis(250),
            );
            let elapsed = t0.elapsed();
            stop_pumper.store(true, Ordering::Release);
            pumper.join().unwrap();

            assert!(
                cancellation.killed.load(Ordering::Acquire),
                "watch must escalate to kill() despite continuous non-step frames and longest=300s"
            );
            assert!(
                elapsed >= Duration::from_millis(200) && elapsed < Duration::from_secs(2),
                "expected bounded wall-clock escalation around 250ms, took {elapsed:?}"
            );

            // `kill()` on a lane-attached Cancellation sends a final Cancel and shuts down the
            // lane stream (EOF) without killing the process.
            let mut saw_cancel = false;
            let mut saw_eof = false;
            for _ in 0..4 {
                match executor_api::read_frame(&mut exec_stream) {
                    Ok(Some(raw)) => {
                        if let Ok(Command::Cancel(c)) = Command::decode(&raw) {
                            if c.request_id == "req-bounded" {
                                saw_cancel = true;
                            }
                        }
                    }
                    Ok(None) | Err(_) => {
                        saw_eof = true;
                        break;
                    }
                }
            }
            assert!(saw_cancel, "lane_attached kill must emit final Cancel");
            assert!(saw_eof, "lane_attached kill must shut down the lane stream");
            drop(writer);
        }

        // Case B: `Cancellation::cancel` records `asked_at` and sends cooperative `Command::Cancel`.
        {
            let (engine_stream, mut exec_stream) = platform::ipc::pair().expect("ipc pair");
            let writer = Arc::new(Mutex::new(engine_stream));
            let line = Line(Arc::downgrade(&writer));
            let line_lock = Arc::new(OnceLock::new());
            let _ = line_lock.set(line);

            let cancellation = Cancellation {
                enabled: Arc::new(Mutex::new(true)),
                exact: Arc::clone(&exact),
                serving: Arc::new(Mutex::new("req-cancel-api".into())),
                killed: Arc::new(AtomicBool::new(false)),
                line: line_lock,
                stopping: Arc::new(Mutex::new(Stopping {
                    request: "req-cancel-api".into(),
                    stepped: true,
                    asked: false,
                    asked_at: None,
                    since: 0,
                    heard: Some(Instant::now()),
                    longest: Duration::from_secs(300),
                })),
                lane_attached: true,
            };

            cancellation.cancel("req-cancel-api").expect("cancel ok");
            {
                let st = cancellation.stopping.lock().unwrap();
                assert!(st.asked);
                assert!(st.asked_at.is_some(), "cancel() must stamp asked_at");
                assert_eq!(st.longest, Duration::from_secs(300));
            }
            let raw = executor_api::read_frame(&mut exec_stream)
                .expect("read")
                .expect("cancel frame");
            let cmd = Command::decode(&raw).expect("decode Cancel");
            assert!(matches!(cmd, Command::Cancel(c) if c.request_id == "req-cancel-api"));
            // Mark finished so the spawned watch thread exits promptly.
            *cancellation.stopping.lock().unwrap() = Stopping::default();
            drop(writer);
        }
    }

    fn lane_executor_for_exchange_test(request_id: &str) -> (DeviceExecutor, LocalStream) {
        let birth = Birth::own().expect("own birth");
        let exact = Exact::open(&birth).expect("open own").expect("exact");
        let cancel_exact = Arc::new(exact.try_clone().expect("clone exact"));
        let (engine_stream, exec_stream) = platform::ipc::pair().expect("ipc pair");
        let writer_stream = engine_stream.try_clone().expect("clone stream");
        let writer = Arc::new(Mutex::new(writer_stream));
        let line_lock = Arc::new(OnceLock::new());
        let _ = line_lock.set(Line(Arc::downgrade(&writer)));
        let cancellation = Cancellation {
            enabled: Arc::new(Mutex::new(true)),
            exact: cancel_exact,
            serving: Arc::new(Mutex::new(request_id.to_owned())),
            killed: Arc::new(AtomicBool::new(false)),
            line: line_lock,
            stopping: Arc::new(Mutex::new(Stopping::default())),
            lane_attached: true,
        };
        let executor = DeviceExecutor {
            child: None,
            forked: false,
            lane_attached: true,
            lane_streams: LaneStreamRegistry::default(),
            lane_registration: None,
            exact,
            stream: engine_stream,
            writer,
            birth,
            hello: Hello::default(),
            root: PathBuf::new(),
            stderr_root: PathBuf::new(),
            socket: PathBuf::new(),
            _generation_hold: None,
            retained: vec![],
            cancellation,
            log_from: 0,
            call_log: None,
            memo: None,
            lookahead: Arc::new(Mutex::new(LookaheadState::default())),
            ephemeral_logs: false,
        };
        (executor, exec_stream)
    }

    #[test]
    fn parse_silence_timeout_defaults_floors_and_overrides() {
        assert_eq!(
            parse_silence_timeout(None),
            Duration::from_secs(DEFAULT_EXEC_SILENCE_TIMEOUT_S)
        );
        assert_eq!(
            parse_silence_timeout(Some("")),
            Duration::from_secs(DEFAULT_EXEC_SILENCE_TIMEOUT_S)
        );
        assert_eq!(
            parse_silence_timeout(Some("0")),
            Duration::from_secs(DEFAULT_EXEC_SILENCE_TIMEOUT_S)
        );
        assert_eq!(
            parse_silence_timeout(Some("not-a-number")),
            Duration::from_secs(DEFAULT_EXEC_SILENCE_TIMEOUT_S)
        );
        assert_eq!(
            parse_silence_timeout(Some("5")),
            Duration::from_secs(MIN_EXEC_SILENCE_TIMEOUT_S)
        );
        assert_eq!(
            parse_silence_timeout(Some("1800")),
            Duration::from_secs(1800)
        );
    }

    #[test]
    fn exchange_kills_silent_executor_after_silence_timeout() {
        let (mut executor, mut exec_stream) = lane_executor_for_exchange_test("req-silent");
        let cmd = Command::Map(Map {
            request_id: "req-silent".into(),
            ..Map::default()
        });
        let err = executor
            .exchange_with_timeout(&cmd, &mut Baseline, Duration::from_millis(80))
            .expect_err("silent executor must time out");
        assert_eq!(err.kind(), io::ErrorKind::TimedOut);
        let timeout = err
            .get_ref()
            .and_then(|inner| inner.downcast_ref::<ExecutorSilenceTimeout>())
            .expect("typed ExecutorSilenceTimeout");
        assert_eq!(timeout.timeout, Duration::from_millis(80));
        assert!(executor.killed(), "silence timeout must kill the wedged executor");

        // Drain the initial Map command and confirm the lane stream was shut down after kill.
        let _ = executor_api::read_frame(&mut exec_stream);
        let mut saw_eof = false;
        for _ in 0..4 {
            match executor_api::read_frame(&mut exec_stream) {
                Ok(Some(_)) => {}
                Ok(None) | Err(_) => {
                    saw_eof = true;
                    break;
                }
            }
        }
        assert!(saw_eof, "lane stream must close on silence timeout");
    }

    #[test]
    fn exchange_resets_silence_watchdog_on_progress_frames_and_succeeds() {
        let (mut executor, mut exec_stream) = lane_executor_for_exchange_test("req-progress");
        let cmd = Command::Map(Map {
            request_id: "req-progress".into(),
            ..Map::default()
        });

        let peer = std::thread::spawn(move || {
            let _ = executor_api::read_frame(&mut exec_stream).expect("read command");
            for step in 1..=3 {
                std::thread::sleep(Duration::from_millis(50));
                let progress = serde_json::json!({
                    "event": "progress",
                    "request_id": "req-progress",
                    "stage": format!("step-{step}"),
                });
                seam::write_body(&mut exec_stream, &serde_json::to_vec(&progress).unwrap())
                    .expect("write progress");
            }
            std::thread::sleep(Duration::from_millis(50));
            let reply = serde_json::json!({
                "reply": "map",
                "request_id": "req-progress",
                "ok": true,
            });
            seam::write_body(&mut exec_stream, &serde_json::to_vec(&reply).unwrap())
                .expect("write reply");
        });

        // Total duration (~200ms) exceeds the 120ms silence window, yet each gap (~50ms) resets it.
        let reply = executor
            .exchange_with_timeout(&cmd, &mut Baseline, Duration::from_millis(120))
            .expect("progress frames must reset silence watchdog");
        peer.join().unwrap();
        assert!(reply.ok);
        assert!(!executor.killed());
    }

    #[test]
    fn exchange_ignores_unknown_frames_for_silence_watchdog() {
        let (mut executor, mut exec_stream) = lane_executor_for_exchange_test("req-unknown");
        let cmd = Command::Map(Map {
            request_id: "req-unknown".into(),
            ..Map::default()
        });

        let peer = std::thread::spawn(move || {
            let _ = executor_api::read_frame(&mut exec_stream);
            for _ in 0..8 {
                std::thread::sleep(Duration::from_millis(25));
                let noise = serde_json::json!({
                    "event": "bogus_event",
                    "request_id": "req-unknown",
                });
                if seam::write_body(&mut exec_stream, &serde_json::to_vec(&noise).unwrap()).is_err() {
                    break;
                }
            }
        });

        let err = executor
            .exchange_with_timeout(&cmd, &mut Baseline, Duration::from_millis(100))
            .expect_err("unknown events must not reset silence watchdog");
        peer.join().unwrap();
        assert_eq!(err.kind(), io::ErrorKind::TimedOut);
        assert!(executor.killed());
    }

    #[test]
    fn parse_custom_kernel_watchdog_timeout_defaults_floors_and_overrides() {
        assert_eq!(
            parse_custom_kernel_watchdog_timeout(None),
            Duration::from_secs(DEFAULT_CUSTOM_KERNEL_WATCHDOG_S)
        );
        assert_eq!(
            parse_custom_kernel_watchdog_timeout(Some("0")),
            Duration::from_secs(DEFAULT_CUSTOM_KERNEL_WATCHDOG_S)
        );
        assert_eq!(
            parse_custom_kernel_watchdog_timeout(Some("1")),
            Duration::from_secs(MIN_CUSTOM_KERNEL_WATCHDOG_S)
        );
        assert_eq!(
            parse_custom_kernel_watchdog_timeout(Some("45")),
            Duration::from_secs(45)
        );
    }

    #[cfg(unix)]
    #[test]
    fn custom_kernel_hard_watchdog_sigkills_hung_child_without_disturbing_sibling() {
        // Spawn a real isolated child OS process representing a hung custom-GPU-kernel worker,
        // plus an independent sibling OS process representing `cozy-runtime` / `cozy-llama`.
        let child = std::process::Command::new("sleep")
            .arg("60")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn hung child");
        let mut sibling = std::process::Command::new("sleep")
            .arg("60")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn sibling");

        let child_pid = child.id();
        let birth = Birth::of(child_pid).expect("child birth");
        let exact = Exact::open(&birth).expect("open child").expect("exact");
        let cancel_exact = Arc::new(exact.try_clone().expect("clone exact"));
        let (engine_stream, mut exec_stream) = platform::ipc::pair().expect("ipc pair");
        let writer_stream = engine_stream.try_clone().expect("clone stream");
        let writer = Arc::new(Mutex::new(writer_stream));
        let line_lock = Arc::new(OnceLock::new());
        let _ = line_lock.set(Line(Arc::downgrade(&writer)));
        let cancellation = Cancellation {
            enabled: Arc::new(Mutex::new(true)),
            exact: cancel_exact,
            serving: Arc::new(Mutex::new("req-hung-kernel".into())),
            killed: Arc::new(AtomicBool::new(false)),
            line: line_lock,
            stopping: Arc::new(Mutex::new(Stopping::default())),
            lane_attached: false,
        };
        let mut executor = DeviceExecutor {
            child: Some(child),
            forked: false,
            lane_attached: false,
            lane_streams: LaneStreamRegistry::default(),
            lane_registration: None,
            exact,
            stream: engine_stream,
            writer,
            birth,
            hello: Hello {
                runtime_version: "cozy-wasm-gpu-worker/0.29.0".into(),
                ..Hello::default()
            },
            root: PathBuf::new(),
            stderr_root: PathBuf::new(),
            socket: PathBuf::new(),
            _generation_hold: None,
            retained: vec![],
            cancellation,
            log_from: 0,
            call_log: None,
            memo: None,
            lookahead: Arc::new(Mutex::new(LookaheadState::default())),
            ephemeral_logs: false,
        };

        // Even if the peer emits frequent progress frames (which would reset a silence watchdog),
        // the hard wall-clock watchdog MUST still fire and SIGKILL the isolated child!
        let peer = std::thread::spawn(move || {
            let _ = executor_api::read_frame(&mut exec_stream);
            for step in 1..=20 {
                std::thread::sleep(Duration::from_millis(25));
                let progress = serde_json::json!({
                    "event": "progress",
                    "request_id": "req-hung-kernel",
                    "stage": format!("hung-gpu-step-{step}"),
                });
                if seam::write_body(&mut exec_stream, &serde_json::to_vec(&progress).unwrap())
                    .is_err()
                {
                    break;
                }
            }
        });

        let cmd = Command::Map(Map {
            request_id: "req-hung-kernel".into(),
            ..Map::default()
        });
        let err = executor
            .command_with_hard_deadline(&cmd, &mut Baseline, Duration::from_millis(120))
            .expect_err("hung isolated worker must hit hard watchdog");
        let _ = peer.join();

        assert_eq!(err.kind(), io::ErrorKind::TimedOut);
        let watchdog = err
            .get_ref()
            .and_then(|inner| inner.downcast_ref::<CustomKernelWatchdogTimeout>())
            .expect("typed CustomKernelWatchdogTimeout");
        assert_eq!(watchdog.pid, child_pid);
        assert_eq!(watchdog.timeout, Duration::from_millis(120));
        assert!(executor.killed(), "hard watchdog must mark executor killed");

        // Reap the isolated child and confirm it was killed by SIGKILL.
        let ended = executor.terminate().expect("reap sigkilled child");
        assert_eq!(
            ended.status.signal(),
            Some(libc::SIGKILL),
            "hard watchdog must terminate isolated custom-kernel child with SIGKILL"
        );

        // Confirm the independent sibling process was completely undisturbed, then clean it up.
        assert!(
            sibling.try_wait().expect("check sibling").is_none(),
            "sibling process (cozy-runtime / cozy-llama) must remain undisturbed"
        );
        let _ = sibling.kill();
        let _ = sibling.wait();
    }
}
