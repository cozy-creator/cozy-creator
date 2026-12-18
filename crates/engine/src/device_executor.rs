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
    Command, Construction, Event, Frame, Hello, InputFile, InputMetadata, Invoke, Kind, Load,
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
    /// Verified provisioned sidecar directory passed to Strassen executors on argv (`--sidecar` /
    /// `--metallib`) instead of via `STRASSEN_SIDECAR_PATH` / `STRASSEN_METALLIB_PATH` (`cl-1379`).
    pub sidecar_dir: Option<PathBuf>,
    /// Verified `cozy-llama` binary path passed to Strassen executors on argv (`--llm-bin`)
    /// instead of via `COZY_NATIVE_LLM_BIN` (`cl-1379`).
    pub llm_bin: Option<PathBuf>,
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
    /// Tier 2 cooperative step-boundary yield status (`xs-262`).
    fn yielded(&mut self, _: &Frame) {}
    /// Returns `true` while this call is legitimately paused at a Tier 2 step boundary waiting
    /// for `Command::Resume`, suppressing liveness stall false-positives (`xs-262`).
    fn is_yielded(&self) -> bool {
        false
    }
    /// Evidence-based liveness verdict for the active command (`design/liveness.md` §2, xs-254).
    fn liveness(&mut self, _: &platform::liveness::Report) {}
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
    #[cfg(test)]
    pub(crate) fn closed() -> Self {
        Self(std::sync::Weak::new())
    }

    /// Sends `command`, answered by nothing; false once the executor is gone.
    pub(crate) fn send(&self, command: &Command) -> bool {
        let Some(writer) = self.0.upgrade() else {
            return false;
        };
        let bytes = command_bytes(command);
        bytes.and_then(|bytes| seam::write_body(&mut writer.lock().unwrap(), &bytes)).is_ok()
    }

    /// Shuts down ONLY this lane's IPC stream without killing the underlying OS process.
    #[allow(dead_code)]
    pub(crate) fn shutdown(&self) {
        if let Some(writer) = self.0.upgrade() {
            let _ = writer.lock().unwrap().shutdown(std::net::Shutdown::Both);
        }
    }

    /// Half-closes ONLY the Engine -> executor write direction of this lane's IPC stream so the
    /// daemon lane observes EOF, cancels any active work, and replies with `Event::Quiesced`/EOF
    /// once its GPU execution lease is released (`cl-1415` / RB-5).
    pub(crate) fn shutdown_write(&self) {
        if let Some(writer) = self.0.upgrade() {
            let _ = writer.lock().unwrap().shutdown(std::net::Shutdown::Write);
        }
    }
}

struct QueuedPreparation {
    scope: Option<String>,
    command: PrepareRequest,
    reply: Option<Frame>,
    canceled: bool,
    promoted: bool,
}

#[derive(Default)]
struct LookaheadState {
    current: Option<crate::sealed_vault::RunKey>,
    queued: Option<QueuedPreparation>,
    retire: bool,
    /// Private project scopes ever sent to this executor via lookahead or direct
    /// `PrepareRequest` so `close_project_namespace` closes any idle session holding them
    /// (`cl-1416` / RB-3).
    touched_projects: std::collections::BTreeSet<String>,
}

/// One actual next request on this exact executor. The existing exchange remains its only reader.
#[derive(Clone)]
pub(crate) struct Lookahead {
    line: Line,
    state: Arc<Mutex<LookaheadState>>,
}

impl Lookahead {
    pub(crate) fn current(&self) -> Option<crate::sealed_vault::RunKey> {
        self.state.lock().unwrap().current.clone()
    }

    pub(crate) fn pending(&self, key: &crate::sealed_vault::RunKey) -> bool {
        let state = self.state.lock().unwrap();
        !state.retire && state.queued.as_ref().is_some_and(|q| {
            !q.canceled && !q.promoted && q.scope == key.scope && q.command.request_id == key.id
        })
    }

    pub(crate) fn queued(&self) -> Option<crate::sealed_vault::RunKey> {
        self.state.lock().unwrap().queued.as_ref()
            .filter(|q| !q.canceled)
            .map(|q| crate::sealed_vault::RunKey::new(q.scope.clone(), &q.command.request_id))
    }

    pub(crate) fn active(&self) -> bool {
        let state = self.state.lock().unwrap();
        !state.retire && state.current.is_some()
    }

    /// Update the queue's one assignment. No GPU work or Invoke is sent here.
    pub(crate) fn offer(
        &self,
        command: Option<(Option<String>, PrepareRequest)>,
        current: Option<&crate::sealed_vault::RunKey>,
        public_run: Option<&str>,
    ) {
        let mut state = self.state.lock().unwrap();
        if state.retire || state.current.as_ref() != current {
            return; // The exact executor has advanced to another invocation since the offer.
        }
        if let Some(queued) = &mut state.queued {
            // Ordinary dispatch owns it now. A queued-hint cancel must never cancel the
            // active request; its existing exact-process cancellation handle is in charge.
            if queued.promoted {
                return;
            }
            if !queued.canceled
                && command
                    .as_ref()
                    .is_some_and(|(scope, cmd)| *scope == queued.scope && *cmd == queued.command)
            {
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
        let Some(cur) = state.current.as_ref() else { return };
        // Keep the bare wire-ID guard (`c.request_id != cur.id`) because wire
        // `PrepareRequest.request_id` is still bare `record.id`.
        let Some((scope, command)) = command.filter(|(_, c)| c.request_id != cur.id) else { return };
        let current_label = cur.to_string();
        let request = command.request_id.clone();
        let touched_scope = command
            .project_scope
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .or_else(|| scope.clone());
        state.queued = Some(QueuedPreparation { scope, command: command.clone(), reply: None, canceled: false, promoted: false });
        if self.line.send(&Command::PrepareRequest(command)) {
            if let Some(touched) = touched_scope {
                state.touched_projects.insert(touched);
            }
            tracing::info!(current = %current_label, request = %request, run = public_run.unwrap_or_default(), "request lookahead sent");
        } else {
            state.queued = None;
        }
    }

    pub(crate) fn invoking(&self, request: crate::sealed_vault::RunKey) -> Invoking {
        self.state.lock().unwrap().current = Some(request);
        Invoking(self.state.clone())
    }
}

pub(crate) struct Invoking(Arc<Mutex<LookaheadState>>);
impl Drop for Invoking {
    fn drop(&mut self) {
        self.0.lock().unwrap().current = None;
    }
}

/// Reusing this idle process would wait for an abandoned preparation. Nothing was invoked.
#[derive(Debug)]
pub(crate) struct AbandonedPreparation;
impl std::fmt::Display for AbandonedPreparation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("The idle model worker had an abandoned queued job and could not be reused.")
    }
}
impl std::error::Error for AbandonedPreparation {}

/// Owner decision (2026-12-16, Q19): "We don't want a buggy kernel to bill forever, ideally we
/// have some safeguard. But I also don't like magic-number timeouts."
///
/// Both the 20-minute frame-silence kill and the magic 5-minute whole-invoke SIGKILL watchdog
/// on custom `.wasm` GPU kernels are removed (cl-1376). Executors are supervised on OS/GPU
/// evidence via [`platform::liveness`]: progressing or GPU-busy executors are never killed by a
/// silence clock, `busy_without_progress` is surfaced loudly in status/events, and isolated
/// custom-kernel `.wasm` workers receive immediate `SIGKILL` on user cancel (never waiting for
/// the GPU).
///
/// Returned when an executor stops on named liveness evidence (`hung`, `flat`, `driver_fault`,
/// `stuck_in_kernel`).
#[derive(Debug)]
pub(crate) struct ExecutorStalled {
    pub(crate) pid: u32,
    pub(crate) report: platform::liveness::Report,
}
impl std::fmt::Display for ExecutorStalled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let evidence = self
            .report
            .evidence
            .map_or("flat", platform::liveness::Evidence::as_str);
        write!(
            f,
            "Ended: {evidence}. Executor pid {} stalled ({}). Outputs so far are kept.",
            self.pid,
            self.report.summary()
        )
    }
}
impl std::error::Error for ExecutorStalled {}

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

    fn has_other(&self, exclude_token: Option<u64>) -> bool {
        let inner = self.0.lock().unwrap_or_else(|e| e.into_inner());
        match exclude_token {
            Some(excluded) => inner.streams.keys().any(|&tok| tok != excluded),
            None => !inner.streams.is_empty(),
        }
    }
}

/// Non-blocking read-only view of a shared node-wide daemon's attached lane registry so
/// supervision (`reap_draining_node_daemons`, `retire_poisoned_node_daemon`) can inspect active
/// lane counts without locking the daemon's control IPC mutex.
#[derive(Clone)]
pub(crate) struct LaneRegistryHandle(LaneStreamRegistry);

impl LaneRegistryHandle {
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    pub(crate) fn has_other(&self, exclude_token: Option<u64>) -> bool {
        self.0.has_other(exclude_token)
    }
}

pub(crate) struct DeviceExecutor {
    child: Option<Child>,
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
    /// Owner decision (2026-12-16, Q19): when true (isolated custom-GPU-kernel `.wasm` worker),
    /// user cancel sends immediate `SIGKILL` without waiting for cooperative cancel grace or GPU.
    immediate_kill_on_cancel: Arc<AtomicBool>,
}
/// Maximum wall-clock grace after asking an executor to cancel before force-stopping it,
/// regardless of how long prior steps took or whether non-terminal frames keep arriving.
const MAX_CANCEL_GRACE: Duration = Duration::from_secs(10);
/// Default silence grace when an invocation has not yet measured a prior inter-frame gap.
const DEFAULT_CANCEL_GRACE: Duration = Duration::from_secs(5);
/// Bounded wall-clock grace for a `lane_attached` handle to acknowledge quiescence
/// (`Event::Quiesced` or server-side EOF) after half-close before Engine declares the lane hung
/// and escalates daemon retirement (`cl-1415` / RB-5).
const LANE_QUIESCE_GRACE: Duration = Duration::from_secs(10);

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
        // Owner decision (2026-12-16, Q19): isolated custom-GPU-kernel `.wasm` workers receive
        // immediate SIGKILL on user cancel (never waiting for the GPU or cancel grace).
        if self.immediate_kill_on_cancel.load(Ordering::Acquire) && !self.lane_attached {
            drop(serving);
            return self.kill();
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
                line.shutdown_write();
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
        let detail = self
            .stderr_tail
            .lines()
            .map(str::trim)
            .find(|line| !line.is_empty());
        match detail {
            Some(line) => {
                let snippet = crate::triage::ends(line, 240);
                write!(
                    formatter,
                    "Model worker exited during startup ({}): {snippet}",
                    self.status
                )
            }
            None => write!(
                formatter,
                "Model worker exited during startup ({})",
                self.status
            ),
        }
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
        _ => Err(io::Error::new(io::ErrorKind::InvalidData, "The model returned an invalid output folder reference.")),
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
                return Err(invalid("the output folder contains no files"));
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
            return Err(invalid("a file in the output folder did not match its manifest"));
        }
        content += object.length;
    }
    if output.size_bytes.is_some_and(|size| size != content) {
        return Err(invalid("the output folder size did not match what the model reported"));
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
        _ => Err(io::Error::new(io::ErrorKind::InvalidData, "The model returned an invalid output file reference.")),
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
            return Err(invalid("An output file changed size before it could be saved."));
        }
        total += length;
        if reply.max_output_bytes.is_some_and(|limit| total > limit) {
            return Err(invalid(
                "The generated outputs exceed the maximum allowed size.",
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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct LlmCliCaps {
    tensorfs_store: bool,
    local_origins: bool,
}

fn parse_llm_cli_caps(help_output: &str) -> LlmCliCaps {
    LlmCliCaps {
        tensorfs_store: help_output.contains("--tensorfs-store"),
        local_origins: help_output.contains("--local-origins"),
    }
}

/// Probes `<binary> --help` (cached per `(path, len, mtime)`) so Engine only passes
/// `--tensorfs-store` / `--local-origins` on argv when the installed `cozy-llama` binary
/// actually supports them, falling back to `TENSORFS_HOME` / `TENSORFS_LOCAL_ORIGINS` env vars
/// for older `cozy-llama` builds across rolling upgrades.
fn llm_cli_caps(binary: &Path, environment: &BTreeMap<String, String>) -> LlmCliCaps {
    type CacheKey = (PathBuf, u64, Option<std::time::SystemTime>);
    static CACHE: OnceLock<Mutex<std::collections::HashMap<CacheKey, LlmCliCaps>>> =
        OnceLock::new();

    let key = fs::metadata(binary)
        .ok()
        .map(|meta| (binary.to_path_buf(), meta.len(), meta.modified().ok()));
    let cache = CACHE.get_or_init(|| Mutex::new(std::collections::HashMap::new()));
    if let Some(ref k) = key {
        if let Some(&caps) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(k) {
            return caps;
        }
    }

    let mut cmd = std::process::Command::new(binary);
    cmd.arg("--help")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env_clear();
    for (name, value) in environment {
        let keep = if cfg!(windows) {
            name.eq_ignore_ascii_case("PATH")
                || name.eq_ignore_ascii_case("SYSTEMROOT")
                || name.eq_ignore_ascii_case("WINDIR")
        } else if cfg!(target_os = "macos") {
            name == "DYLD_LIBRARY_PATH" || name == "PATH"
        } else {
            name == "LD_LIBRARY_PATH" || name == "PATH"
        };
        if keep {
            cmd.env(name, value);
        }
    }
    let output = match cmd.output() {
        Ok(out) => out,
        Err(err) => {
            tracing::warn!(
                binary = %binary.display(),
                "could not probe cozy-llama CLI flags via --help; omitting optional argv flags: {err}"
            );
            return LlmCliCaps::default();
        }
    };
    let mut combined = String::from_utf8_lossy(&output.stdout).into_owned();
    if !output.stderr.is_empty() {
        combined.push('\n');
        combined.push_str(&String::from_utf8_lossy(&output.stderr));
    }
    let caps = parse_llm_cli_caps(&combined);
    let looks_like_help = output.status.success()
        || combined.contains("Usage:")
        || combined.contains("--connect")
        || combined.contains("--listen");
    if looks_like_help {
        if let Some(k) = key {
            cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(k, caps);
        }
    }
    caps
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
        let (listener, mut environment) = endpoint(&config)?;
        let scope = scope(&config)?;
        let mut command = crate::launch_identity::native_command(config.native.binary())?;
        let mut args = config.native.spawn_args(&config.socket, &config.root);
        // Pass Cozy's own paths and origins on argv instead of environment variables (`cl-1379`, `cl-1380`).
        // For `cozy-llama`, probe `--help` (cached) so older `cozy-llama` binaries that predate
        // `--tensorfs-store` / `--local-origins` do not crash mid-rollout.
        match &config.native {
            crate::native_executor::NativeExecutor::Llm(_) => {
                let caps = llm_cli_caps(config.native.binary(), &environment);
                if let Some(store) = &config.seal.tensorfs_home {
                    if caps.tensorfs_store {
                        args.push("--tensorfs-store".into());
                        args.push(store.as_os_str().to_os_string());
                    } else {
                        environment.insert(
                            "TENSORFS_HOME".into(),
                            store.to_string_lossy().into_owned(),
                        );
                    }
                }
                let origins = config.seal.local_origins();
                if !origins.is_empty() {
                    let joined = origins.join(",");
                    if caps.local_origins {
                        args.push("--local-origins".into());
                        args.push(joined.into());
                    } else {
                        environment.insert("TENSORFS_LOCAL_ORIGINS".into(), joined);
                    }
                }
            }
            _ => {
                if let Some(sidecar_dir) = &config.sidecar_dir {
                    if cfg!(target_os = "macos") {
                        args.push("--metallib".into());
                    } else {
                        args.push("--sidecar".into());
                    }
                    args.push(sidecar_dir.as_os_str().to_os_string());
                }
                if let Some(llm_bin) = &config.llm_bin {
                    args.push("--llm-bin".into());
                    args.push(llm_bin.as_os_str().to_os_string());
                }
                args.push("--home".into());
                args.push(config.seal.home.as_os_str().to_os_string());
                args.push("--kernel-cache".into());
                args.push(config.seal.kernels.as_os_str().to_os_string());
                if let Some(store) = &config.seal.tensorfs_home {
                    args.push("--tensorfs-store".into());
                    args.push(store.as_os_str().to_os_string());
                }
                let origins = config.seal.local_origins();
                if !origins.is_empty() {
                    args.push("--local-origins".into());
                    args.push(origins.join(",").into());
                }
            }
        }
        // Bind single-node intra-process NCCL bootstrap/proxy sockets strictly to loopback so
        // multi-GPU cliques never open unauthenticated listeners on LAN/public interfaces (`cr-395`).
        environment.insert("NCCL_SOCKET_IFNAME".into(), "lo".into());
        command
            .args(&args)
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
        // Prevent spawned executors from gaining privileges via setuid/setgid or file caps
        // (`PR_SET_NO_NEW_PRIVS` on Linux; `cl-1416` / RB-12).
        platform::private_exec::no_new_privs(&mut command).map_err(io::Error::from)?;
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
        crate::process::record_executor_pid(child.id());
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
        let cancellation = Cancellation {
            enabled: Arc::new(Mutex::new(true)),
            exact: Arc::new(exact.try_clone()?),
            serving: Arc::default(),
            killed: Arc::default(),
            line: Arc::default(),
            stopping: Arc::default(),
            lane_attached: false,
            immediate_kill_on_cancel: Arc::default(),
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
                "Rejected a connection from an unexpected process instead of the launched model worker.",
            ));
        }
        let parent = unready.parent;
        let lane_streams = LaneStreamRegistry::default();
        let stderr_root = config.root.clone();
        let mut executor = Self {
            child: None,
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
                "Model worker startup handshake failed identity verification \
                 (pid {}, parent {}, group {}; mismatched environment: {mismatched:?}).",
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

        // Wait for the opened lane connection OR node daemon exit (cl-1376: no magic 10 s clock).
        let Some(stream) = listener.accept_unless(&self.exact).map_err(|err| {
            let _ = fs::remove_file(&socket);
            io::Error::from(err)
        })? else {
            drop(listener);
            let _ = fs::remove_file(&socket);
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "The shared GPU worker exited before opening a new execution lane.",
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
                "Rejected a lane connection from an unexpected process instead of the shared GPU worker.",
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
            immediate_kill_on_cancel: Arc::default(),
        };
        let token = self.lane_streams.register(stream.try_clone()?);
        let mut lane = Self {
            child: None,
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

    /// Non-blocking handle to this daemon's attached lane registry.
    pub(crate) fn lane_registry(&self) -> LaneRegistryHandle {
        LaneRegistryHandle(self.lane_streams.clone())
    }

    /// Clone of the exact process handle for lock-free liveness/kill supervision.
    pub(crate) fn clone_exact(&self) -> io::Result<Exact> {
        self.exact.try_clone().map_err(io::Error::from)
    }

    /// True if a private `PrepareRequest` (lookahead or direct) for `project` was sent on this
    /// executor (`cl-1416` / RB-3).
    pub(crate) fn touches_project(&self, project: &str) -> bool {
        self.lookahead
            .lock()
            .unwrap()
            .touched_projects
            .contains(project)
    }

    /// Snapshot of all private project scopes ever prepared on this executor.
    pub(crate) fn touched_projects(&self) -> Vec<String> {
        self.lookahead
            .lock()
            .unwrap()
            .touched_projects
            .iter()
            .cloned()
            .collect()
    }

    /// Registration token of this `lane_attached` handle inside its parent daemon's
    /// [`LaneStreamRegistry`], if attached.
    pub(crate) fn lane_stream_token(&self) -> Option<u64> {
        self.lane_registration.as_ref().map(|(_, token)| *token)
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

    /// Mark whether user cancel should send immediate `SIGKILL` without cooperative grace
    /// (Owner decision 2026-12-16, Q19: isolated custom-GPU-kernel `.wasm` workers).
    pub(crate) fn set_immediate_kill_on_cancel(&self, immediate: bool) {
        self.cancellation
            .immediate_kill_on_cancel
            .store(immediate, Ordering::Release);
    }

    /// One command supervised on OS and GPU liveness evidence (`design/liveness.md` §2, cl-1376).
    ///
    /// Frames are progress only; a progressing, CPU-active, I/O-active, or GPU-busy executor is
    /// never killed by a silence clock. Only named stall evidence (`hung`, `flat`, `driver_fault`,
    /// `stuck_in_kernel`) ends the executor.
    pub(crate) fn command_observed(
        &mut self,
        command: &Command,
        services: &mut impl Services,
        gpu_entries: &[String],
    ) -> io::Result<Frame> {
        let result = self.exchange_observed(
            command,
            services,
            gpu_entries,
            platform::liveness::SAMPLE_INTERVAL,
            platform::liveness::DEFAULT_FLOOR,
        );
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
        self.exchange_observed(
            command,
            services,
            &[],
            platform::liveness::SAMPLE_INTERVAL,
            platform::liveness::DEFAULT_FLOOR,
        )
    }

    fn exchange_observed(
        &mut self,
        command: &Command,
        services: &mut impl Services,
        gpu_entries: &[String],
        sample_interval: Duration,
        liveness_floor: Duration,
    ) -> io::Result<Frame> {
        let result =
            self.exchange_inner(command, services, gpu_entries, sample_interval, liveness_floor);
        let _ = self.stream.set_read_timeout(None);
        result
    }

    fn executor_stalled(
        &self,
        request: Option<&str>,
        command_name: &str,
        report: platform::liveness::Report,
    ) -> io::Error {
        let pid = self.birth.pid;
        let evidence = report
            .evidence
            .map_or("flat", platform::liveness::Evidence::as_str);
        tracing::warn!(
            request = request.unwrap_or(""),
            command = command_name,
            pid,
            evidence,
            detail = %report.summary(),
            lane_attached = self.lane_attached,
            "executor stalled on liveness evidence; stopping"
        );
        let _ = self.cancellation.kill();
        // On a shared multi-lane `cozy-runtime` daemon (`lane_attached == true`),
        // `cancellation.kill()` only sends a cooperative Cancel and closes this lane's socket so
        // sibling lanes stay alive. When liveness proves the runtime itself is wedged (sustained
        // `busy_without_progress`, `driver_fault`, `stuck_in_kernel`, or `hung`), cooperative
        // Cancel cannot execute inside a spinning NCCL/CUDA thread: SIGKILL the wedged daemon OS
        // process immediately so it releases its GPUs and Engine respawns a fresh daemon (cl-1435).
        let fatal_wedge = matches!(
            report.evidence,
            Some(
                platform::liveness::Evidence::BusyWithoutProgress
                    | platform::liveness::Evidence::DriverFault
                    | platform::liveness::Evidence::StuckInKernel
                    | platform::liveness::Evidence::Hung
            )
        );
        if self.lane_attached && fatal_wedge {
            tracing::error!(
                request = request.unwrap_or(""),
                command = command_name,
                pid,
                evidence,
                "SIGKILLing wedged shared cozy-runtime daemon so stuck GPU/NCCL threads release all GPUs"
            );
            let _ = self.exact.kill();
        }
        io::Error::new(
            io::ErrorKind::TimedOut,
            ExecutorStalled { pid, report },
        )
    }

    fn exchange_inner(
        &mut self,
        command: &Command,
        services: &mut impl Services,
        gpu_entries: &[String],
        sample_interval: Duration,
        liveness_floor: Duration,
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
            if let Some(scope) = command.project_scope.as_deref().filter(|s| !s.is_empty()) {
                state.touched_projects.insert(scope.to_owned());
            }
            if state.retire {
                return Err(io::Error::other(AbandonedPreparation));
            }
            if let Some(queued) = &mut state.queued {
                if queued.canceled
                    || queued.scope != crate::sealed_vault::current_scope()
                    || &queued.command != command
                {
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
        let mut sampler = if gpu_entries.is_empty() {
            platform::liveness::ProcessSampler::new(self.birth.clone())
        } else {
            platform::liveness::ProcessSampler::with_gpus(self.birth.clone(), gpu_entries)
        };
        if self.lane_attached && self.hello.tid != 0 {
            sampler = sampler.with_tid(self.hello.tid);
        }
        let mut tracker = platform::liveness::Tracker::with_floor(Instant::now(), liveness_floor);
        if matches!(command, Command::Invoke(_)) {
            // Owner decision (2026-12-18, cl-1435): automatically kill invokes that sustain
            // `busy_without_progress` past the safe 240 s ceiling rather than warning indefinitely.
            tracker = tracker.with_busy_without_progress_kill_after(
                platform::liveness::DEFAULT_BUSY_WITHOUT_PROGRESS_KILL_AFTER,
            );
        }
        let mut progress_count = 0u64;
        // Prime baseline OS/GPU meters before entering the frame loop.
        let initial_obs = sampler.sample(progress_count);
        let initial_report = tracker.observe(&initial_obs, Instant::now());
        services.liveness(&initial_report);
        // Sample cadence is resolution for OS/GPU meter reads, never a timeout verdict.
        self.stream.set_read_timeout(Some(sample_interval))?;
        let mut reader = seam::FrameReader::default();
        loop {
            let frame = match read_frame_with(&mut reader, &mut self.stream) {
                Ok(Some(frame)) => frame,
                Ok(None) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "The model worker closed unexpectedly before finishing.",
                    ));
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error)
                    if matches!(
                        error.kind(),
                        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                    ) =>
                {
                    if self.cancellation.killed.load(Ordering::Acquire) {
                        return Err(io::Error::new(
                            io::ErrorKind::BrokenPipe,
                            "The run was canceled and its model worker stopped.",
                        ));
                    }
                    if services.is_yielded() {
                        // A legitimately yielded Tier 2 background render is paused waiting for
                        // `Command::Resume`; count as active so liveness never stall-kills it.
                        progress_count = progress_count.saturating_add(1);
                    }
                    let obs = sampler.sample(progress_count);
                    let report = tracker.observe(&obs, Instant::now());
                    services.liveness(&report);
                    if report.is_stalled() {
                        if report.evidence == Some(platform::liveness::Evidence::Exited) {
                            return Err(io::Error::new(
                                io::ErrorKind::UnexpectedEof,
                                "The model worker exited unexpectedly before finishing.",
                            ));
                        }
                        return Err(self.executor_stalled(request, command.name(), report));
                    }
                    continue;
                }
                Err(error) => return Err(error),
            };
            self.cancellation.heard(&frame);
            let pending = request != Some(frame.request_id.as_str())
                && self.lookahead.lock().unwrap().queued.as_ref()
                    .is_some_and(|queued| queued.command.request_id == frame.request_id);
            let outside = pending
                || request.is_some_and(|id| !frame.request_id.is_empty() && frame.request_id != id);
            let mut noted_progress = false;
            match frame.event {
                Some(Event::Request) if !frame.malformed.is_empty() => {
                    refuse_malformed(&mut self.writer.lock().unwrap(), &frame)?
                }
                Some(Event::Progress) if !frame.malformed.is_empty() => (),
                Some(Event::Progress) if outside => (),
                Some(Event::Progress) => {
                    noted_progress = true;
                    services.progress(&frame);
                }
                Some(Event::Yielded) if !frame.malformed.is_empty() => (),
                Some(Event::Yielded) if outside => (),
                Some(Event::Yielded) => {
                    noted_progress = true;
                    services.yielded(&frame);
                }
                Some(Event::Request) if outside => {
                    // A queued preflight has no current attempt's spool or child-call grants.
                    noted_progress = true;
                    self.answer(&frame, &mut Baseline)?;
                }
                Some(Event::Request)
                    if matches!(frame.request, Some(Request::StageMemoLookup(_) | Request::StageMemoStore(_))) =>
                {
                    noted_progress = true;
                    let answer = match (&self.memo, spool(command)) {
                        (Some(memo), Some((run, spool))) => memo.answer(run, spool, frame.seq, frame.request.as_ref().expect("a memo request")),
                        _ => Answer::unavailable(frame.seq),
                    };
                    write_frame(&mut self.writer.lock().unwrap(), &answer)?;
                }
                Some(Event::Request) => {
                    noted_progress = true;
                    self.answer(&frame, services)?;
                }
                Some(Event::Quiesced) | Some(Event::Unknown) => (),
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
                    noted_progress = true;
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
                    "Received an unexpected out-of-order reply from the model worker (reply={:?}, expected={:?}, reply_request_id={:?}, expected_request_id={:?}, ok={}, code={:?}, detail={:?})",
                    frame.reply,
                    command.name(),
                    frame.request_id,
                    request.unwrap_or(""),
                    frame.ok,
                    frame.code,
                    frame.detail,
                ))),
            }
            if noted_progress {
                progress_count = progress_count.saturating_add(1);
                let obs = platform::liveness::Observation {
                    progress: progress_count,
                    ..Default::default()
                };
                let report = tracker.observe(&obs, Instant::now());
                services.liveness(&report);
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
    ///
    /// For a `lane_attached` handle on a shared node-wide daemon (`cl-1415` / RB-10), NEVER
    /// SIGKILLs `self.exact`; cancels and half-closes ONLY this lane stream so daemon-wide
    /// retirement routes exclusively through `retire_poisoned_node_daemon`.
    pub(crate) fn kill(&self) -> io::Result<()> {
        if self.lane_attached {
            return self.cancellation.kill();
        }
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
        let lane_quiesce = if self.lane_attached {
            // Half-close Engine -> daemon write direction so the lane worker cancels any active
            // invoke, releases its GPU lane lease, and emits `Event::Quiesced` / EOF before we
            // release Engine's GPU permit (`cl-1415` / RB-5).
            let _ = self.stream.shutdown(std::net::Shutdown::Write);
            self.stream.try_clone().ok()
        } else {
            let _ = self.stream.shutdown(std::net::Shutdown::Both);
            None
        };
        let lane_registration = self.lane_registration.take();
        if !self.lane_attached {
            if let Some((registry, token)) = lane_registration.as_ref() {
                registry.unregister(*token);
            }
            self.lane_streams.shutdown_all();
        }
        Ending {
            exact: self.exact.try_clone().map_err(io::Error::from),
            child: self.child.take(),
            lane_attached: std::mem::take(&mut self.lane_attached),
            lane_quiesce,
            lane_registration,
            retained: std::mem::take(&mut self.retained),
            socket: std::mem::take(&mut self.socket),
            ephemeral_root: self.ephemeral_logs.then(|| std::mem::take(&mut self.root)),
        }
    }
}

#[cfg(test)]
impl DeviceExecutor {
    /// Builds a minimal `DeviceExecutor` backed by a real child process and optional `retained`
    /// drop hooks, for unit tests that exercise executor lifecycle and teardown ordering.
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
            immediate_kill_on_cancel: Arc::default(),
        };
        Ok(Self {
            child: Some(child),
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
    lane_attached: bool,
    lane_quiesce: Option<LocalStream>,
    lane_registration: Option<(LaneStreamRegistry, u64)>,
    retained: Vec<Box<dyn Send>>,
    socket: PathBuf,
    ephemeral_root: Option<PathBuf>,
}
impl Ending {
    fn end(self) -> io::Result<Ended> {
        let grace = if self.lane_attached {
            LANE_QUIESCE_GRACE
        } else {
            Duration::ZERO
        };
        self.end_with_grace(grace)
    }

    fn end_with_grace(mut self, grace: Duration) -> io::Result<Ended> {
        if self.lane_attached {
            // RB-5: await lane-quiescence acknowledgement (`Event::Quiesced` or server-side EOF
            // after `_lane_guard` release), strictly bounded by `grace` and daemon death /
            // kernel-stuck state so a hung userland/CUDA/NCCL lane worker never wedges Engine
            // settlement forever.
            let mut quiesced = false;
            let mut got_quiesced_event = false;
            let mut timed_out = false;
            let mut kernel_stuck = false;
            let mut stream_err: Option<io::Error> = None;
            if let Some(mut stream) = self.lane_quiesce.take() {
                let deadline = Instant::now() + grace;
                let mut reader = seam::FrameReader::default();
                loop {
                    if let Ok(exact) = &self.exact {
                        if exact.ended() {
                            break;
                        }
                        if platform::contain::all_stuck(std::slice::from_ref(exact.birth())) {
                            kernel_stuck = true;
                            break;
                        }
                    }
                    let now = Instant::now();
                    if now >= deadline {
                        timed_out = true;
                        break;
                    }
                    // Clamp to >= 1ms so `SO_RCVTIMEO` (microsecond `timeval`) never rounds down
                    // to `0`, which Linux interprets as an infinite read timeout.
                    let slice = deadline
                        .saturating_duration_since(now)
                        .min(Duration::from_millis(100))
                        .max(Duration::from_millis(1));
                    let _ = stream.set_read_timeout(Some(slice));
                    match read_frame_with(&mut reader, &mut stream) {
                        Ok(Some(frame)) => {
                            if frame.event == Some(Event::Quiesced) {
                                got_quiesced_event = true;
                                quiesced = true;
                                break;
                            }
                        }
                        Ok(None) => {
                            quiesced = true;
                            break;
                        }
                        Err(err)
                            if matches!(
                                err.kind(),
                                io::ErrorKind::Interrupted
                                    | io::ErrorKind::WouldBlock
                                    | io::ErrorKind::TimedOut
                            ) =>
                        {
                            continue;
                        }
                        Err(err)
                            if matches!(
                                err.kind(),
                                io::ErrorKind::ConnectionReset | io::ErrorKind::BrokenPipe
                            ) =>
                        {
                            quiesced = true;
                            break;
                        }
                        Err(err) => {
                            stream_err = Some(err);
                            break;
                        }
                    }
                }
                let _ = stream.shutdown(std::net::Shutdown::Both);
            } else {
                quiesced = true;
            }
            if let Some((registry, token)) = self.lane_registration.take() {
                registry.unregister(token);
            }
            if !self.socket.as_os_str().is_empty() {
                let _ = fs::remove_file(&self.socket);
            }
            drop(std::mem::take(&mut self.retained));
            if let Some(root) = self.ephemeral_root.take().filter(|p| !p.as_os_str().is_empty()) {
                let _ = fs::remove_dir_all(&root);
            }
            // If the shared node-wide daemon OS process itself actually crashed/exited, preserve
            // its real exit status and cgroup `oom_killed` evidence for triage instead of
            // fabricating a clean exit(0). On EOF/ConnectionReset without `Event::Quiesced`, the
            // kernel often closes the daemon's lane FDs tens of milliseconds before the process
            // finishes tearing down its address space; poll briefly so the real crash status is
            // observed instead of falling through to `exit_status(0)`.
            if let Ok(exact) = &self.exact {
                let daemon_ended = if exact.ended() {
                    true
                } else if !got_quiesced_event {
                    exact
                        .wait_for(Duration::from_millis(250))
                        .unwrap_or_else(|_| exact.ended())
                } else {
                    false
                };
                if daemon_ended {
                    let oom_killed = exact.scope().is_some_and(|scope| scope.oom_killed());
                    let status = zombie_status(exact.birth()).unwrap_or_else(|| exit_status(1));
                    return Ok(Ended {
                        status,
                        stragglers: 0,
                        oom_killed,
                    });
                }
            }
            if !quiesced {
                let pid = self
                    .exact
                    .as_ref()
                    .map(|exact| exact.birth().pid)
                    .unwrap_or(0);
                if timed_out {
                    tracing::warn!(
                        pid,
                        grace_ms = grace.as_millis() as u64,
                        "shared node daemon lane failed to quiesce within grace; abandoning hung lane stream"
                    );
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        format!(
                            "shared node daemon lane (pid {pid}) failed to quiesce within {grace:?}"
                        ),
                    ));
                }
                if kernel_stuck {
                    tracing::warn!(
                        pid,
                        "shared node daemon is stuck in kernel D-state during lane quiesce"
                    );
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        format!(
                            "shared node daemon (pid {pid}) stuck in kernel during lane quiesce"
                        ),
                    ));
                }
                if let Some(err) = stream_err {
                    tracing::warn!(
                        pid,
                        error = %err,
                        "shared node daemon lane stream errored before quiescing"
                    );
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        format!(
                            "shared node daemon lane (pid {pid}) errored before quiescing: {err}"
                        ),
                    ));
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
        let ended = match reap_group(exact, self.child.take()) {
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
            "The model run did not report a completed result.",
        ));
    }
    if !reply.quiescent || !reply.poisoned.is_empty() {
        return Err(io::Error::other(
            "The model worker did not finish cleanly after completing the run.",
        ));
    }
    let reference = reply
        .result_ref
        .as_ref()
        .ok_or_else(|| io::Error::other("The model run completed without returning a result payload."))?;
    let mut bytes = Vec::new();
    open_artifact(spool, Path::new(RESULT_DOCUMENT))?.read_to_end(&mut bytes)?;
    if bytes.len() as u64 != reference.length
        || format!("sha256:{}", tensorfs::sha256::hex_digest(&bytes)) != reference.digest
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "The saved result file does not match the digest reported by the model worker.",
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
fn read_frame_with(
    reader: &mut seam::FrameReader,
    stream: &mut LocalStream,
) -> io::Result<Option<Frame>> {
    reader.read_body(stream)?.map(|bytes| decode_frame(&bytes)).transpose()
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
        Some("yielded") => Some(Event::Yielded),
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
        (Some(Event::Progress), _) | (Some(Event::Yielded), _) => Ok(Frame {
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
                        "Refused to pass sensitive credentials to the model worker.",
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
                immediate_kill_on_cancel: Arc::default(),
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
                immediate_kill_on_cancel: Arc::default(),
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
                immediate_kill_on_cancel: Arc::default(),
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
                immediate_kill_on_cancel: Arc::default(),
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
                immediate_kill_on_cancel: Arc::default(),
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
            immediate_kill_on_cancel: Arc::default(),
        };
        let executor = DeviceExecutor {
            child: None,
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

    #[cfg(unix)]
    fn child_executor_for_liveness_test(
        child: Child,
        request_id: &str,
        immediate_kill_on_cancel: bool,
    ) -> (DeviceExecutor, LocalStream) {
        let birth = Birth::of(child.id()).expect("child birth");
        let exact = Exact::open(&birth).expect("open child").expect("exact");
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
            lane_attached: false,
            immediate_kill_on_cancel: Arc::new(AtomicBool::new(immediate_kill_on_cancel)),
        };
        let executor = DeviceExecutor {
            child: Some(child),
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
        (executor, exec_stream)
    }

    #[test]
    fn exchange_never_kills_progressing_executor_without_silence_clock() {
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

        let reply = executor
            .exchange_observed(
                &cmd,
                &mut Baseline,
                &[],
                Duration::from_millis(40),
                Duration::from_millis(120),
            )
            .expect("progressing executor must never be killed by a silence clock");
        peer.join().unwrap();
        assert!(reply.ok);
        assert!(!executor.killed());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn exchange_kills_sigstopped_executor_with_hung_evidence() {
        let child = std::process::Command::new("sleep")
            .arg("60")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn child");
        let child_pid = child.id();
        // SIGSTOP the child so Linux Rule 3 sees all threads in state 'T'.
        let _ = rustix::process::kill_process(
            rustix::process::Pid::from_raw(child_pid as i32).unwrap(),
            rustix::process::Signal::STOP,
        );
        let (mut executor, _exec_stream) =
            child_executor_for_liveness_test(child, "req-stopped", false);
        let cmd = Command::Map(Map {
            request_id: "req-stopped".into(),
            ..Map::default()
        });
        let err = executor
            .exchange_observed(
                &cmd,
                &mut Baseline,
                &[],
                Duration::from_millis(30),
                Duration::from_secs(60),
            )
            .expect_err("SIGSTOPped executor must be ended with hung evidence");
        assert_eq!(err.kind(), io::ErrorKind::TimedOut);
        let stalled = err
            .get_ref()
            .and_then(|inner| inner.downcast_ref::<ExecutorStalled>())
            .expect("typed ExecutorStalled");
        assert_eq!(stalled.pid, child_pid);
        assert_eq!(stalled.report.evidence, Some(platform::liveness::Evidence::Hung));
        assert!(executor.killed(), "stalled executor must be killed");
        let _ = executor.terminate();
    }

    #[cfg(unix)]
    #[test]
    fn custom_kernel_worker_cancels_with_immediate_sigkill_and_no_magic_watchdog() {
        // Owner decision (2026-12-16, Q19): isolated custom-GPU-kernel `.wasm` workers have no
        // magic 5-min wall-clock kill; on user cancel, parent Engine sends immediate SIGKILL
        // (never waiting for the GPU or cooperative cancel grace) without disturbing siblings.
        let child = std::process::Command::new("sleep")
            .arg("60")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn isolated custom-kernel child");
        let mut sibling = std::process::Command::new("sleep")
            .arg("60")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn sibling");

        let (mut executor, mut exec_stream) =
            child_executor_for_liveness_test(child, "req-custom-kernel", true);
        // Simulate that the worker already emitted a step (which normally triggers cooperative
        // cancel grace on regular executors). Immediate SIGKILL must still bypass grace!
        {
            let mut stopping = executor.cancellation.stopping.lock().unwrap();
            stopping.request = "req-custom-kernel".into();
            stopping.stepped = true;
            stopping.longest = Duration::from_secs(300);
        }

        let cancel_handle = executor.cancellation();
        let peer = std::thread::spawn(move || {
            let _ = executor_api::read_frame(&mut exec_stream);
            for step in 1..=3 {
                std::thread::sleep(Duration::from_millis(25));
                let progress = serde_json::json!({
                    "event": "progress",
                    "request_id": "req-custom-kernel",
                    "stage": format!("custom-kernel-step-{step}"),
                });
                if seam::write_body(&mut exec_stream, &serde_json::to_vec(&progress).unwrap())
                    .is_err()
                {
                    break;
                }
            }
            // User cancels the run while the kernel is active: must trigger immediate SIGKILL.
            let t_cancel = Instant::now();
            cancel_handle.cancel("req-custom-kernel").expect("immediate SIGKILL cancel");
            assert!(
                t_cancel.elapsed() < Duration::from_millis(500),
                "custom-kernel cancel must SIGKILL immediately without waiting for cancel grace"
            );
        });

        let cmd = Command::Map(Map {
            request_id: "req-custom-kernel".into(),
            ..Map::default()
        });
        let _err = executor
            .exchange_observed(
                &cmd,
                &mut Baseline,
                &[],
                Duration::from_millis(30),
                Duration::from_secs(60),
            )
            .expect_err("canceled custom-kernel worker must terminate");
        peer.join().unwrap();

        assert!(executor.killed(), "cancel must immediately mark custom-kernel worker killed");
        let ended = executor.terminate().expect("reap sigkilled child");
        assert_eq!(
            ended.status.signal(),
            Some(libc::SIGKILL),
            "isolated custom-kernel worker must be terminated with immediate SIGKILL on cancel"
        );
        assert!(
            sibling.try_wait().expect("check sibling").is_none(),
            "sibling process (cozy-runtime / cozy-llama) must remain undisturbed"
        );
        let _ = sibling.kill();
        let _ = sibling.wait();
    }

    #[test]
    fn parse_llm_cli_caps_detects_new_and_legacy_cozy_llama_flags() {
        let modern_help = "Usage: cozy-llama [OPTIONS]\n  --connect <ENDPOINT>\n  --tensorfs-store <DIR>\n  --local-origins <ORIGINS>\n";
        assert_eq!(
            parse_llm_cli_caps(modern_help),
            LlmCliCaps {
                tensorfs_store: true,
                local_origins: true,
            }
        );

        let legacy_help = "Usage: cozy-llama [OPTIONS]\n  --connect <ENDPOINT>\n  --root <ROOT>\n";
        assert_eq!(
            parse_llm_cli_caps(legacy_help),
            LlmCliCaps {
                tensorfs_store: false,
                local_origins: false,
            }
        );

        let partial_help = "Usage: cozy-llama [OPTIONS]\n  --tensorfs-store <DIR>\n";
        assert_eq!(
            parse_llm_cli_caps(partial_help),
            LlmCliCaps {
                tensorfs_store: true,
                local_origins: false,
            }
        );
    }

    #[test]
    fn lane_end_with_grace_bounds_hung_lane_and_unregisters() {
        let (mut executor, _hung_peer) = lane_executor_for_exchange_test("req-hung-lane");
        let registry = LaneStreamRegistry::default();
        let token = registry.register(executor.stream.try_clone().expect("clone stream"));
        executor.lane_registration = Some((registry.clone(), token));
        assert_eq!(registry.len(), 1);

        let started = Instant::now();
        let err = executor
            .terminate_gracefully(Duration::from_millis(150))
            .expect_err("hung lane that never emits Event::Quiesced or EOF must time out");
        let elapsed = started.elapsed();
        assert_eq!(err.kind(), io::ErrorKind::TimedOut);
        assert!(
            elapsed < Duration::from_secs(2),
            "end_with_grace must stay bounded by grace instead of looping forever (elapsed {elapsed:?})"
        );
        assert_eq!(
            registry.len(),
            0,
            "lane_registration must still be unregistered when quiesce times out"
        );
    }

    #[test]
    fn lane_end_with_grace_reassembles_split_quiesced_frame_across_timeouts() {
        let (mut executor, mut peer_stream) = lane_executor_for_exchange_test("req-split-quiesce");
        let registry = LaneStreamRegistry::default();
        let token = registry.register(executor.stream.try_clone().expect("clone stream"));
        executor.lane_registration = Some((registry.clone(), token));

        let peer = std::thread::spawn(move || {
            let body = serde_json::to_vec(&serde_json::json!({
                "event": "quiesced",
                "quiescent": true,
            }))
            .unwrap();
            let header = (body.len() as u32).to_be_bytes();
            // Send header byte 0, sleep past the 100ms read-timeout slice, then send remaining
            // header bytes and body in two halves: `FrameReader` must reassemble without desync.
            peer_stream.write_all(&header[..1]).unwrap();
            peer_stream.flush().unwrap();
            std::thread::sleep(Duration::from_millis(130));
            peer_stream.write_all(&header[1..]).unwrap();
            peer_stream.write_all(&body[..body.len() / 2]).unwrap();
            peer_stream.flush().unwrap();
            std::thread::sleep(Duration::from_millis(130));
            peer_stream.write_all(&body[body.len() / 2..]).unwrap();
            peer_stream.flush().unwrap();
        });

        let ended = executor
            .terminate_gracefully(Duration::from_secs(2))
            .expect("split Event::Quiesced frame across timeouts must reassemble cleanly");
        peer.join().unwrap();
        assert!(ended.status.success());
        assert_eq!(registry.len(), 0);
    }

    #[test]
    fn lookahead_offer_records_private_project_scope() {
        let (executor, mut peer_stream) = lane_executor_for_exchange_test("req-public-active");
        let lookahead = executor.lookahead();
        let active_key = crate::sealed_vault::RunKey::unscoped("req-public-active");
        let _invoking = lookahead.invoking(active_key.clone());
        let prep = PrepareRequest {
            request_id: "req-private-lookahead".into(),
            construction: "flux2".into(),
            entrypoint: "generate".into(),
            payload: executor_api::Json(serde_json::json!({})),
            attention_kernel: String::new(),
            bits: 0,
            input_metadata: BTreeMap::new(),
            project_scope: Some("proj-secret-alpha".into()),
        };
        lookahead.offer(Some((None, prep)), Some(&active_key), None);
        assert!(
            executor.touches_project("proj-secret-alpha"),
            "lookahead PrepareRequest must record project_scope on DeviceExecutor"
        );
        assert!(!executor.touches_project("proj-unrelated"));
        // Drain peer so the test cleans up immediately on drop.
        let _ = executor_api::read_frame(&mut peer_stream);
        drop(peer_stream);
    }

    #[test]
    fn lookahead_current_is_scope_qualified_and_keeps_wire_id_guard() {
        let (executor, _peer) = lane_executor_for_exchange_test("1");
        let ahead = executor.lookahead();
        assert_eq!(ahead.current(), None);
        assert!(!ahead.active());

        let scope_a = Some("project:la-a".to_owned());
        let scope_b = Some("project:la-b".to_owned());
        let key_a_1 = crate::sealed_vault::RunKey::new(scope_a.clone(), "1");
        let key_b_1 = crate::sealed_vault::RunKey::new(scope_b.clone(), "1");
        let key_b_2 = crate::sealed_vault::RunKey::new(scope_b.clone(), "2");

        let invoking = ahead.invoking(key_a_1.clone());
        assert_eq!(ahead.current(), Some(key_a_1.clone()));
        assert!(ahead.active());

        let prep = |req_id: &str| PrepareRequest {
            request_id: req_id.into(),
            construction: "c".into(),
            entrypoint: "e".into(),
            payload: executor_api::Json(serde_json::json!({})),
            attention_kernel: String::new(),
            bits: 0,
            input_metadata: BTreeMap::new(),
            project_scope: None,
        };

        // 1. Stale offer whose `current` has the same bare ID "1" in a DIFFERENT scope is ignored.
        ahead.offer(Some((scope_b.clone(), prep("2"))), Some(&key_b_1), None);
        assert_eq!(ahead.queued(), None);

        // 2. Offer with matching `current` but colliding bare wire `request_id == "1"` is declined.
        ahead.offer(Some((scope_b.clone(), prep("1"))), Some(&key_a_1), None);
        assert_eq!(ahead.queued(), None);

        // 3. Offer with matching `current` and distinct bare wire `request_id == "2"` succeeds.
        ahead.offer(Some((scope_b.clone(), prep("2"))), Some(&key_a_1), None);
        assert_eq!(ahead.queued(), Some(key_b_2.clone()));
        assert!(ahead.pending(&key_b_2));

        drop(invoking);
        assert_eq!(ahead.current(), None);
        assert!(!ahead.active());
    }
}
