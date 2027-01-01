//! Native Rust device-executor control seam (`gpu-worker`).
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
    Map, MemoSettings, ModelNeed, ModelPrefetch, Outcome, Output, PrepareRequest,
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
    /// Native Rust executor (`gpu-worker`).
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
    /// Cozy's package of NVIDIA's libraries, on argv as `--cuda-runtime`.
    pub cuda_runtime: Option<PathBuf>,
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

/// Full-duplex callback receiving unsolicited Option B scheduler/residency/NCCL
/// events (`ResidencyReport`, `Nccl*`) pushed by a worker.
pub(crate) type EventSink = Arc<dyn Fn(Frame) + Send + Sync>;

/// Bounded write timeout on worker IPC sockets so a stalled worker with a full socket buffer
/// can never deadlock an `AnswerPush` or `NodeScheduler` reactor thread (`cl-1495`).
pub(crate) const WORKER_WRITE_TIMEOUT: Duration = Duration::from_secs(5);

/// Optional OS handles transferred immediately after an `Answer` frame on the worker IPC stream:
/// a legacy single `File` descriptor (`answer.descriptor = true`) and/or read-only `SharedSlabRo`
/// (`memfd`/shm) handles for `ByteGrant { slab_fd: true }` (`cl-1495`).
#[derive(Default)]
pub(crate) struct SeamAttachments {
    pub fd: Option<File>,
    pub slabs: Vec<Arc<platform::shm::SharedSlabRo>>,
}

impl SeamAttachments {
    pub(crate) fn none() -> Self {
        Self::default()
    }

    pub(crate) fn slabs(slabs: Vec<Arc<platform::shm::SharedSlabRo>>) -> Self {
        Self { fd: None, slabs }
    }
}

/// Authorized tenant & run ownership context required before postprocessing may bind any
/// worker-reported `blob_id` / `sha256:` reference from Engine's `BlobStore` (`cl-1495`).
pub(crate) struct BlobAuth<'a> {
    pub store: &'a crate::blob_store::BlobStore,
    pub scope: &'a crate::blob_store::BlobScope,
    pub owner: &'a str,
}

/// Direct asynchronous push callback for single-hop multiplexed worker answers (`cl-1495`).
/// Writes an `Answer` frame (plus optional fd / `SCM_RIGHTS` slabs) directly on the active
/// worker IPC socket.
pub(crate) type AnswerPush = Arc<dyn Fn(Answer, SeamAttachments) + Send + Sync>;

/// Disposition returned by [`Services::request_async`] (`cl-1495`).
pub(crate) enum SeamReply {
    /// Answer ready immediately; write it on the worker socket now.
    Immediate(Answer, SeamAttachments),
    /// Answer will be pushed asynchronously on the original `seq` via [`AnswerPush`].
    Deferred,
}

pub(crate) trait Services {
    fn progress(&mut self, _: &Frame) {}
    /// Unsolicited Option B event delivered mid-command (`cl-1443`, `cl-1444`, `cl-1445`).
    fn event(&mut self, _: &Frame) {}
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
    /// Multiplexed async request handler (`cl-1495`). Implementations that support single-hop
    /// deferred push (e.g. `ChildCall`) may register completion callbacks on `push` and return
    /// [`SeamReply::Deferred`] so the reader loop never blocks waiting for a child call.
    fn request_async(
        &mut self,
        frame: &Frame,
        descriptor: Option<File>,
        _push: Option<&AnswerPush>,
    ) -> io::Result<SeamReply> {
        let (answer, out_fd) = self.request(frame, descriptor)?;
        Ok(SeamReply::Immediate(
            answer,
            SeamAttachments {
                fd: out_fd,
                slabs: Vec::new(),
            },
        ))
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

    /// Sends `command` (e.g. `Command::AttachSharedWeightSlab`) followed atomically by the
    /// sealed read-only shared slab handle/fd (`platform::shm::send_slab_fd`) under the writer lock.
    #[allow(dead_code)]
    pub(crate) fn send_command_with_slab_fd(
        &self,
        command: &Command,
        slab: &platform::shm::SharedSlabRo,
    ) -> io::Result<()> {
        let writer = self.0.upgrade().ok_or_else(|| {
            io::Error::new(io::ErrorKind::BrokenPipe, "executor channel closed")
        })?;
        let bytes = command_bytes(command)?;
        let mut guard = writer.lock().unwrap();
        seam::write_body(&mut guard, &bytes)?;
        platform::shm::send_slab_fd(&guard, slab).map_err(io::Error::from)
    }

    /// Shuts down this executor's IPC stream.
    #[allow(dead_code)]
    pub(crate) fn shutdown(&self) {
        if let Some(writer) = self.0.upgrade() {
            let _ = writer.lock().unwrap().shutdown(std::net::Shutdown::Both);
        }
    }
}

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
pub(crate) fn encode_command(command: &Command) -> io::Result<Vec<u8>> {
    command_bytes(command)
}

pub(crate) fn decode_wire_frame(bytes: &[u8]) -> io::Result<Frame> {
    decode_frame(bytes)
}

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

pub(crate) struct DeviceExecutor {
    child: Option<Child>,
    exact: Exact,
    /// Read here; written only through `writer`, which a `Line` shares.
    stream: LocalStream,
    writer: Arc<Mutex<LocalStream>>,
    pub birth: Birth,
    pub hello: Hello,
    root: PathBuf,
    socket: PathBuf,
    _generation_hold: Option<Arc<File>>,
    retained: Vec<Box<dyn Send>>,
    cancellation: Cancellation,
    /// Where its stderr stood when the request it serves began.
    log_from: u64,
    /// The stderr of the call it serves, in that call's scratch (`Invoke.scratch`, cl-984).
    call_log: Option<PathBuf>,
    memo: Option<Arc<crate::memo::Memo>>,
    /// Private project scopes ever sent to this executor via `PrepareRequest` so
    /// `close_project_namespace` closes any idle session holding them (`cl-1416` / RB-3).
    touched_projects: Mutex<std::collections::BTreeSet<String>>,
    event_sink: Option<EventSink>,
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
    /// Owner decision (2026-12-16, Q19): when true (isolated custom-GPU-kernel `.wasm` worker),
    /// user cancel sends immediate `SIGKILL` without waiting for cooperative cancel grace or GPU.
    immediate_kill_on_cancel: Arc<AtomicBool>,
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
        // Owner decision (2026-12-16, Q19): isolated custom-GPU-kernel `.wasm` workers receive
        // immediate SIGKILL on user cancel (never waiting for the GPU or cancel grace).
        if self.immediate_kill_on_cancel.load(Ordering::Acquire) {
            drop(serving);
            return self.kill();
        }
        let mut stopping = self.stopping.lock().unwrap();
        if stopping.request == request && stopping.stepped {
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
        drop(stopping);
        drop(serving);
        self.kill()
    }
    fn kill(&self) -> io::Result<()> {
        self.killed.store(true, Ordering::Release);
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
impl EndedBeforeStart {
    /// True only for a normal non-zero exit (panic, registration failure, broken environment).
    /// Signal termination (`status.code().is_none()` on Unix, e.g. kernel OOM killer `SIGKILL`)
    /// stays retryable so a transient kill never permanently takes a GPU out of service (`cr-454`).
    pub(crate) fn is_deterministic_init_failure(&self) -> bool {
        matches!(self.status.code(), Some(code) if code != 0)
    }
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
pub(crate) fn adjustments(id: &str, reply: &Frame) -> Vec<executor_api::Adjustment> {
    let count = reply.adjustment_rows().count();
    if count > MAX_ADJUSTMENTS {
        tracing::warn!("run {id}: {count} adjustment rows; the first {MAX_ADJUSTMENTS} are kept");
    }
    let clip = |text: &mut String| *text = crate::triage::ends(text, MAX_ADJUSTMENT_TEXT);
    reply
        .adjustment_rows()
        .take(MAX_ADJUSTMENTS)
        .filter_map(|row| match row {
            Ok(mut row) => {
                for text in [&mut row.field, &mut row.requested, &mut row.applied, &mut row.reason, &mut row.source] {
                    clip(text);
                }
                Some(row)
            }
            Err(_) => {
                tracing::warn!("run {id}: an adjustment row that can't be read is skipped");
                None
            }
        })
        .collect()
}

pub(crate) fn postprocess(
    spool: &Path,
    reply: &Frame,
) -> io::Result<(Value, Vec<AssetBinding>)> {
    let (result, bindings, _) = postprocess_inline(spool, reply, None)?;
    Ok((result, bindings))
}

/// Postprocess an invoke reply, reading inline `< 4 MiB` JSON (`ResultRef::inline_json`),
/// inline `< 4 MiB` output artifacts (`Output::inline_bytes_b64`), and Engine `BlobStore`-held
/// artifacts (`Output::blob_id` / forwarded `sha256:` digests) owned by this run in its own
/// tenant scope without requiring spool files on disk (`cl-1495`).
pub(crate) fn postprocess_inline(
    spool: &Path,
    reply: &Frame,
    blobs: Option<&BlobAuth<'_>>,
) -> io::Result<(Value, Vec<AssetBinding>, std::collections::HashMap<String, Vec<u8>>)> {
    let result = read_result(spool, reply)?;
    // A tree is held as its manifest and member files; native executors encode every other output directly.
    // Custody (`Engine::managed_result_record_inline`) reads each bound file/blob once, hashing as it copies.
    let (trees, files): (Vec<_>, Vec<_>) =
        reply.outputs.iter().cloned().partition(|o| o.kind == "tree");
    let reply = &Frame {
        outputs: files,
        ..reply.clone()
    };
    let (mut bindings, inline_blobs) = bind_inline(spool, reply, blobs)?;
    for tree in &trees {
        bindings.push(tree_binding(spool, tree, blobs)?);
    }
    Ok((result, bindings, inline_blobs))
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
/// output binds to. A tree forwarded from a child (`sha256:<manifest>`) is already both (in
/// Engine's zero-copy `BlobStore` or the spool).
fn tree_binding(
    spool: &Path,
    output: &Output,
    blobs: Option<&BlobAuth<'_>>,
) -> io::Result<AssetBinding> {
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
    let blob_manifest = name
        .strip_prefix("sha256-")
        .and_then(crate::blob_store::BlobId::from_digest_str)
        .and_then(|hex| {
            blobs.and_then(|auth| {
                let key = auth.scope.key(hex);
                auth.store.is_owned_by(&key, auth.owner).then_some((auth.store, key))
            })
        });
    let bytes = if let Some((store, key)) = blob_manifest {
        store.read_bytes(&key)?
    } else {
        let mut bytes = Vec::new();
        open_artifact(spool, Path::new(&name))?.read_to_end(&mut bytes)?;
        bytes
    };
    let files = crate::trees::parse(&bytes).map_err(|e| invalid(&e.to_string()))?;
    let mut content = 0;
    for object in files.values() {
        let blob_meta = crate::blob_store::BlobId::from_digest_str(&object.sha256).and_then(
            |blob_id| {
                blobs.and_then(|auth| {
                    let key = auth.scope.key(blob_id);
                    if auth.store.is_owned_by(&key, auth.owner) {
                        auth.store.meta(&key)
                    } else {
                        None
                    }
                })
            },
        );
        let member_len = if let Some(meta) = blob_meta {
            meta.length
        } else {
            let member = format!("sha256-{}", object.sha256);
            open_artifact(spool, Path::new(&member))?.metadata()?.len()
        };
        if member_len != object.length {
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

/// Binds every output to its inline buffer, authorized Engine `BlobStore` handle, or spool file (`cl-1495`).
fn bind_inline(
    spool: &Path,
    reply: &Frame,
    blobs: Option<&BlobAuth<'_>>,
) -> io::Result<(Vec<AssetBinding>, std::collections::HashMap<String, Vec<u8>>)> {
    use base64::Engine as _;
    let invalid = |detail: &str| io::Error::new(io::ErrorKind::InvalidData, detail.to_string());
    let mut total = 0u64;
    let mut bindings = vec![];
    let mut inline_blobs = std::collections::HashMap::new();
    for output in &reply.outputs {
        let name = if !output.blob_id.is_empty() {
            let hex = output.blob_id.trim_start_matches("sha256:");
            format!("blob:{hex}")
        } else {
            spool_name(&output.asset_ref)?
        };
        let blob_meta = name
            .strip_prefix("blob:")
            .or_else(|| name.strip_prefix("sha256-"))
            .and_then(crate::blob_store::BlobId::from_digest_str)
            .and_then(|blob_id| {
                blobs.and_then(|auth| {
                    let key = auth.scope.key(blob_id);
                    if auth.store.is_owned_by(&key, auth.owner) {
                        auth.store.meta(&key)
                    } else {
                        None
                    }
                })
            });
        let length = if let Some(b64) = output.inline_bytes_b64.as_deref() {
            let decoded = base64::engine::general_purpose::STANDARD
                .decode(b64)
                .map_err(|_| invalid("An inline output artifact carried invalid base64."))?;
            let len = decoded.len() as u64;
            inline_blobs.insert(name.clone(), decoded);
            len
        } else if let Some(meta) = blob_meta {
            meta.length
        } else {
            // Its bytes are read once, by custody; here only their length is bound.
            open_artifact(spool, Path::new(&name))?.metadata()?.len()
        };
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
    Ok((bindings, inline_blobs))
}

/// Fail closed (`cl-1446`, reopens `cr-397`): refuse starting a strict-pinned GPU executor
/// without an explicitly verified `--sidecar` / `--metallib` directory unless an explicit dev
/// override is active, preventing `gpu-worker` from falling back to unverified cached sidecars.
fn validate_sidecar_dir_for_spawn(
    sidecar_dir: Option<&Path>,
    requires_gpu: bool,
    strict_pins: bool,
    allow_unpinned: bool,
) -> io::Result<()> {
    if requires_gpu && strict_pins && !allow_unpinned && sidecar_dir.is_none() {
        return Err(io::Error::other(
            "refusing to start strict-pinned GPU executor without a verified --sidecar / --metallib directory (sidecar_abi_mismatch): local kernel sidecar verification failed or sidecar is missing; run `cozy doctor --install-gpu`",
        ));
    }
    Ok(())
}

/// Append `--worker-incarnation <n>` (`n >= 1`) to a Strassen worker's argv (`scheduler-nccl.md`
/// Finding #4). Rejects `Some(0)` fail-closed so Engine never spawns a worker with an invalid
/// incarnation.
fn append_worker_incarnation_arg(
    args: &mut Vec<std::ffi::OsString>,
    worker_incarnation: Option<u64>,
) -> io::Result<()> {
    match worker_incarnation {
        None => Ok(()),
        Some(0) => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "worker_incarnation must be >= 1, got 0",
        )),
        Some(n) => {
            args.push("--worker-incarnation".into());
            args.push(n.to_string().into());
            Ok(())
        }
    }
}

impl DeviceExecutor {

    pub(crate) fn spawn_owned(
        config: ExecutorConfig,
        launcher: &crate::child_launcher::ChildLauncher,
        on_birth: impl FnOnce(&Birth, &Cancellation) -> io::Result<()>,
    ) -> io::Result<Self> {
        Self::spawn_internal(config, None, Some(launcher), on_birth)
    }

    /// Spawn an owned executor with an Engine-assigned monotonic `--worker-incarnation <n>`
    /// (`n >= 1`) passed on argv to Strassen workers (`gpu-worker` / `cozy __gpu_worker` /
    /// `cozy __cozy_wasm_gpu_worker`) for Option B stale-message fencing across respawns
    /// (`scheduler-nccl.md` Finding #4).
    pub(crate) fn spawn_owned_with_incarnation(
        config: ExecutorConfig,
        worker_incarnation: Option<u64>,
        launcher: &crate::child_launcher::ChildLauncher,
        on_birth: impl FnOnce(&Birth, &Cancellation) -> io::Result<()>,
    ) -> io::Result<Self> {
        Self::spawn_internal(config, worker_incarnation, Some(launcher), on_birth)
    }

    fn spawn_internal(
        config: ExecutorConfig,
        worker_incarnation: Option<u64>,
        launcher: Option<&crate::child_launcher::ChildLauncher>,
        on_birth: impl FnOnce(&Birth, &Cancellation) -> io::Result<()>,
    ) -> io::Result<Self> {
        let (listener, mut environment) = endpoint(&config)?;
        let scope = scope(&config)?;
        let mut command = crate::launch_identity::native_command(config.native.binary())?;
        let mut args = config.native.spawn_args(&config.socket);
        // Pass Cozy's own paths and origins on argv instead of environment variables (`cl-1379`, `cl-1380`).
        let allow_unpinned = strassen_kernels::pins::allow_unpinned_kernels_build_allowed()
            && (crate::machine::local_sidecars::allow_unpinned_kernels_for_executors()
                || strassen_kernels::pins::allow_unpinned_kernels_active());
        let requires_gpu = !config.seal.devices.trim().is_empty();
        validate_sidecar_dir_for_spawn(
            config.sidecar_dir.as_deref(),
            requires_gpu,
            strassen_kernels::pins::strict_kernel_pins_enabled(),
            allow_unpinned,
        )?;
        if let Some(sidecar_dir) = &config.sidecar_dir {
            if cfg!(target_os = "macos") {
                args.push("--metallib".into());
            } else {
                args.push("--sidecar".into());
            }
            args.push(sidecar_dir.as_os_str().to_os_string());
        }
        if let Some(package) = &config.cuda_runtime {
            args.push("--cuda-runtime".into());
            args.push(package.as_os_str().to_os_string());
        }
        if allow_unpinned {
            args.push("--allow-unpinned-kernels".into());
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
        append_worker_incarnation_arg(&mut args, worker_incarnation)?;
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
        let writer_stream = stream.try_clone()?;
        let _ = writer_stream.set_write_timeout(Some(WORKER_WRITE_TIMEOUT));
        let mut executor = Self {
            child: None,
            exact,
            writer: Arc::new(Mutex::new(writer_stream)),
            stream,
            birth,
            hello: Hello::default(),
            root: config.root,
            socket: config.socket,
            _generation_hold: config.generation_hold,
            retained: Vec::new(),
            cancellation,
            log_from: 0,
            call_log: None,
            memo: None,
            touched_projects: Mutex::default(),
            event_sink: None,
            ephemeral_logs: config.ephemeral_logs,
        };
        end_channel_at_exit(executor.exact.try_clone()?, executor.stream.try_clone()?)?;
        let _ = executor.cancellation.line.set(executor.line());
        let hello = match executor.command(&Command::Hello, &mut Baseline) {
            Ok(hello) => hello,
            Err(err) => {
                if channel_lost(&err) || executor.exact.ended() {
                    // Reap the exiting child and retain its `stderr.log` so startup panics after
                    // socket connect still surface as deterministic `EndedBeforeStart` instead of
                    // bare `Connection reset by peer` (`cr-454`).
                    let status = unready.ended().unwrap_or_else(|_| exit_status(1));
                    let stderr_tail = tail(&executor.root.join("stderr.log"));
                    return Err(io::Error::other(EndedBeforeStart {
                        status,
                        stderr_tail,
                    }));
                }
                return Err(err);
            }
        };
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

    /// Register a persistent full-duplex sink receiving unsolicited Option B events pushed by this
    /// worker (`ResidencyReport`, `Nccl*`).
    pub(crate) fn set_event_sink(&mut self, sink: Option<EventSink>) {
        self.event_sink = sink;
    }

    /// Sends `command` (e.g. `Command::AttachSharedWeightSlab`) followed atomically by the sealed
    /// read-only shared slab handle/fd under the executor's single writer mutex.
    #[allow(dead_code)]
    pub(crate) fn send_command_with_slab_fd(
        &self,
        command: &Command,
        slab: &platform::shm::SharedSlabRo,
    ) -> io::Result<()> {
        let bytes = command_bytes(command)?;
        let mut writer = self.writer.lock().unwrap();
        seam::write_body(&mut writer, &bytes)?;
        platform::shm::send_slab_fd(&writer, slab).map_err(io::Error::from)
    }

    /// Clones this executor's IPC stream for a dedicated Option B concurrent reader thread.
    pub(crate) fn clone_read_stream(&self) -> io::Result<LocalStream> {
        self.stream.try_clone()
    }

    /// Shared synchronized IPC writer handle for concurrent Option B out-of-band command dispatch.
    pub(crate) fn writer_arc(&self) -> Arc<Mutex<LocalStream>> {
        Arc::clone(&self.writer)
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
    /// A request begins: an executor serves many submitters, so operator triage quotes only the
    /// stderr written from here on.
    pub(crate) fn begin_request(&mut self) {
        self.log_from = if self.root.as_os_str().is_empty() {
            0
        } else {
            fs::metadata(self.root.join("stderr.log")).map_or(0, |m| m.len())
        };
        self.call_log = None;
    }
    /// The call it serves runs in `scratch` (`Invoke.scratch`), its output there.
    pub(crate) fn scratch_call(&mut self, scratch: &Path) {
        self.call_log = Some(scratch.join("stderr.log"));
    }
    /// The end of the stderr of the request it serves (written at or after `self.log_from`), as
    /// much as its operator-only triage bundle keeps. Never rewinds before `self.log_from`.
    pub(crate) fn stderr_tail(&self) -> String {
        match &self.call_log {
            Some(log) if log.exists() => crate::process::tail_from(log, 0, crate::triage::MAX_STDERR),
            _ if self.root.as_os_str().is_empty() => String::new(),
            _ => crate::process::tail_from(&self.root.join("stderr.log"), self.log_from, crate::triage::MAX_STDERR),
        }
    }

    /// Clone of the exact process handle for lock-free liveness/kill supervision.
    pub(crate) fn clone_exact(&self) -> io::Result<Exact> {
        self.exact.try_clone().map_err(io::Error::from)
    }

    /// True if a private `PrepareRequest` for `project` was sent on this executor (`cl-1416` / RB-3).
    pub(crate) fn touches_project(&self, project: &str) -> bool {
        self.touched_projects.lock().unwrap().contains(project)
    }

    /// Snapshot of all private project scopes ever prepared on this executor.
    pub(crate) fn touched_projects(&self) -> Vec<String> {
        self.touched_projects
            .lock()
            .unwrap()
            .iter()
            .cloned()
            .collect()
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
            "executor stalled on liveness evidence; stopping"
        );
        let _ = self.cancellation.kill();
        let _ = self.stream.shutdown(std::net::Shutdown::Both);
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
        if let Command::PrepareRequest(command) = command {
            if let Some(scope) = command.project_scope.as_deref().filter(|s| !s.is_empty()) {
                self.touched_projects.lock().unwrap().insert(scope.to_owned());
            }
        }
        let bytes = command_bytes(command)?;
        seam::write_body(&mut self.writer.lock().unwrap(), &bytes)?;
        let mut sampler = if gpu_entries.is_empty() {
            platform::liveness::ProcessSampler::new(self.birth.clone())
        } else {
            platform::liveness::ProcessSampler::with_gpus(self.birth.clone(), gpu_entries)
        };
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
        // Gate asynchronous single-hop `AnswerPush` frames to this command's lifetime (`cl-1495`).
        struct PushGuard {
            active: Arc<AtomicBool>,
            killed: Arc<AtomicBool>,
            writer: Arc<Mutex<LocalStream>>,
        }
        impl Drop for PushGuard {
            fn drop(&mut self) {
                self.active.store(false, Ordering::Release);
                // Only wait on `writer` to drain when the worker is still healthy and will be
                // reused; never deadlock teardown on a stalled/killed worker socket.
                if !self.killed.load(Ordering::Acquire) {
                    let _drain = self.writer.lock().unwrap_or_else(|e| e.into_inner());
                }
            }
        }
        let invoke_active = Arc::new(AtomicBool::new(true));
        let _push_guard = PushGuard {
            active: Arc::clone(&invoke_active),
            killed: Arc::clone(&self.cancellation.killed),
            writer: Arc::clone(&self.writer),
        };
        let deferred_in_flight = Arc::new(std::sync::atomic::AtomicUsize::new(0));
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
                    let obs = if deferred_in_flight.load(Ordering::Acquire) > 0 {
                        platform::liveness::Observation {
                            progress: progress_count,
                            waits_on: Some("child call".into()),
                            ..Default::default()
                        }
                    } else {
                        sampler.sample(progress_count)
                    };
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
            let outside =
                request.is_some_and(|id| !frame.request_id.is_empty() && frame.request_id != id);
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
                Some(
                    Event::ResidencyReport
                    | Event::NcclUniqueIdMinted
                    | Event::NcclCommReady
                    | Event::NcclInitFailed
                    | Event::NcclCommAborted
                    | Event::VramCapApplied,
                ) => {
                    if frame.malformed.is_empty() {
                        services.event(&frame);
                        if let Some(sink) = &self.event_sink {
                            sink(frame.clone());
                        }
                    }
                    if !frame.reply.is_empty() && frame.reply == command.name() {
                        return Ok(frame);
                    }
                }
                Some(Event::Request) if outside => {
                    // A queued preflight has no current attempt's spool or child-call grants.
                    noted_progress = true;
                    self.answer(&frame, &mut Baseline, None, None)?;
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
                    self.answer(
                        &frame,
                        services,
                        Some(&invoke_active),
                        Some(&deferred_in_flight),
                    )?;
                }
                Some(Event::Unknown) => (),
                None if frame.reply == command.name() && request.is_none_or(|id|
                    frame.request_id == id
                ) => {
                    return Ok(frame);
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

    fn answer(
        &mut self,
        frame: &Frame,
        services: &mut impl Services,
        invoke_active: Option<&Arc<AtomicBool>>,
        deferred_in_flight: Option<&Arc<std::sync::atomic::AtomicUsize>>,
    ) -> io::Result<()> {
        struct DeferredGuard(Arc<std::sync::atomic::AtomicUsize>);
        impl Drop for DeferredGuard {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::AcqRel);
            }
        }
        let descriptor = match frame.descriptor {
            true => Some(File::from(platform::handles::recv_fd(&self.stream)?)),
            false => None,
        };
        let hold = deferred_in_flight.map(|counter| {
            counter.fetch_add(1, Ordering::AcqRel);
            Arc::new(Mutex::new(Some(DeferredGuard(Arc::clone(counter)))))
        });
        let push = invoke_active.map(|active| -> AnswerPush {
            let writer = Arc::clone(&self.writer);
            let active = Arc::clone(active);
            let seq = frame.seq;
            let hold_for_push = hold.clone();
            Arc::new(move |mut answer: Answer, attachments: SeamAttachments| {
                let is_progress = answer.ok && answer.state == "progress";
                if active.load(Ordering::Acquire) {
                    answer.event = "answer".into();
                    answer.seq = seq;
                    answer.descriptor = attachments.fd.is_some();
                    let mut guard = writer.lock().unwrap_or_else(|e| e.into_inner());
                    if active.load(Ordering::Acquire) && write_frame(&mut guard, &answer).is_ok() {
                        if let Some(fd) = attachments.fd {
                            let _ = platform::handles::send_fd(&guard, &fd);
                        }
                        for slab in &attachments.slabs {
                            if platform::shm::send_slab_fd(&guard, slab).is_err() {
                                break;
                            }
                        }
                    }
                }
                if !is_progress {
                    if let Some(h) = &hold_for_push {
                        h.lock().unwrap_or_else(|e| e.into_inner()).take();
                    }
                }
            })
        });
        match services.request_async(frame, descriptor, push.as_ref())? {
            SeamReply::Immediate(mut answer, attachments) => {
                if let Some(h) = &hold {
                    h.lock().unwrap_or_else(|e| e.into_inner()).take();
                }
                answer.event = "answer".into();
                answer.seq = frame.seq;
                answer.descriptor = attachments.fd.is_some();
                let mut writer = self.writer.lock().unwrap();
                write_frame(&mut writer, &answer)?;
                if let Some(descriptor) = attachments.fd {
                    platform::handles::send_fd(&writer, &descriptor)?;
                }
                for slab in &attachments.slabs {
                    platform::shm::send_slab_fd(&writer, slab).map_err(io::Error::from)?;
                }
                Ok(())
            }
            SeamReply::Deferred => Ok(()),
        }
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
    pub(crate) fn terminate(mut self) -> io::Result<Ended> {
        self.parts().end()
    }

    /// Ends the executor gracefully: closes its IPC channel (sending EOF so the worker can tear
    /// down CUDA contexts and exit cleanly), waits up to `grace` for self-exit, escalates to
    /// `SIGKILL` if still alive, and reaps the full process group before returning.
    ///
    /// Returns `Ok(Ended)` ONLY when the OS proves the worker and its process group exited and
    /// were reaped; returns `Err` (e.g. `Stuck` in uninterruptible kernel D-state) if exit cannot
    /// be proven.
    pub(crate) fn terminate_gracefully(mut self, grace: Duration) -> io::Result<Ended> {
        self.parts().end_with_grace(Some(grace))
    }

    /// Ends the executor while capturing the final stderr tail AFTER process exit and BEFORE any
    /// ephemeral log cleanup deletes `stderr.log` (`P1-1`).
    pub(crate) fn terminate_with_stderr(self, from_offset: u64) -> (io::Result<Ended>, String) {
        self.terminate_with_stderr_inner(from_offset, None)
    }

    /// Gracefully ends the executor (IPC EOF -> bounded wait `grace` -> `SIGKILL` escalation ->
    /// full group reap) while capturing the final stderr tail before ephemeral cleanup.
    pub(crate) fn terminate_gracefully_with_stderr(
        self,
        from_offset: u64,
        grace: Duration,
    ) -> (io::Result<Ended>, String) {
        self.terminate_with_stderr_inner(from_offset, Some(grace))
    }

    fn terminate_with_stderr_inner(
        mut self,
        from_offset: u64,
        grace: Option<Duration>,
    ) -> (io::Result<Ended>, String) {
        let root = self.root.clone();
        let log_from = self.log_from.max(from_offset);
        let call_log = self.call_log.clone();
        let mut ending = self.parts();
        let ephemeral = ending.ephemeral_root.take();
        let ended = ending.end_with_grace(grace);
        let stderr_path = root.join("stderr.log");
        let stderr_tail = match &call_log {
            Some(log) if log.exists() => crate::process::tail_from(log, 0, crate::triage::MAX_STDERR),
            _ if root.as_os_str().is_empty() => String::new(),
            _ => crate::process::tail_from(&stderr_path, log_from, crate::triage::MAX_STDERR),
        };
        if ended.is_ok() {
            if let Some(dir) = ephemeral.filter(|p| !p.as_os_str().is_empty()) {
                let _ = fs::remove_file(dir.join("stdout.log"));
                let _ = fs::remove_file(dir.join("stderr.log"));
                let _ = fs::remove_dir_all(&dir);
            }
        }
        (ended, stderr_tail)
    }

    fn parts(&mut self) -> Ending {
        let _ = self.stream.shutdown(std::net::Shutdown::Both);
        Ending {
            exact: self.exact.try_clone().map_err(io::Error::from),
            child: self.child.take(),
            retained: std::mem::take(&mut self.retained),
            socket: std::mem::take(&mut self.socket),
            ephemeral_root: self.ephemeral_logs.then(|| std::mem::take(&mut self.root)),
        }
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
fn end_channel_at_exit(exact: Exact, stream: LocalStream) -> io::Result<()> {
    std::thread::Builder::new().name(format!("exit-{}", exact.birth().pid)).spawn(move || {
        if exact.wait().is_ok() {
            let _ = exact.kill();
            let _ = stream.shutdown(std::net::Shutdown::Both);
        }
    })?;
    Ok(())
}

/// Everything an executor's teardown must hold until its exit is observed.
struct Ending {
    exact: io::Result<Exact>,
    child: Option<Child>,
    retained: Vec<Box<dyn Send>>,
    socket: PathBuf,
    ephemeral_root: Option<PathBuf>,
}
impl Ending {
    fn end(self) -> io::Result<Ended> {
        self.end_with_grace(None)
    }

    fn end_with_grace(mut self, grace: Option<Duration>) -> io::Result<Ended> {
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
        let exited_gracefully = match grace {
            Some(limit) if !limit.is_zero() => match exact.wait_for(limit) {
                Ok(true) => true,
                Ok(false) => {
                    tracing::warn!(
                        pid = exact.birth().pid,
                        grace_ms = limit.as_millis() as u64,
                        "GPU worker did not exit cleanly after IPC EOF; escalating to SIGKILL"
                    );
                    false
                }
                Err(_) => false,
            },
            _ => false,
        };
        if !exited_gracefully {
            let _ = exact.kill();
        }
        // Followers stay in the leader's group and are ended too.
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
        if self.child.is_none() && self.retained.is_empty() {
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
    let bytes: Vec<u8> = if let Some(inline) = reference.inline_json.as_deref() {
        // Inline `< 4 MiB` canonical result JSON (`cl-1495`): zero spool disk read.
        inline.as_bytes().to_vec()
    } else if spool.as_os_str().is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "The model worker omitted inline_json for an inline-only result without a spool directory.",
        ));
    } else {
        let mut buf = Vec::new();
        open_artifact(spool, Path::new(RESULT_DOCUMENT))?.read_to_end(&mut buf)?;
        buf
    };
    if bytes.len() as u64 != reference.length
        || format!("sha256:{}", tensorfs::sha256::hex_digest(&bytes)) != reference.digest
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "The saved result file does not match the digest reported by the model worker.",
        ));
    }
    serde_json::from_slice(&bytes).map_err(|error| io::Error::other(executor_api::misread(&error)))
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
        Some("residency_report") => Some(Event::ResidencyReport),
        Some("nccl_unique_id_minted") => Some(Event::NcclUniqueIdMinted),
        Some("nccl_comm_ready") => Some(Event::NcclCommReady),
        Some("nccl_init_failed") => Some(Event::NcclInitFailed),
        Some("nccl_comm_aborted") => Some(Event::NcclCommAborted),
        Some("vram_cap_applied") => Some(Event::VramCapApplied),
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
        (Err(error), _) => Err(executor_api::misread_at(&error)),
    };
    frame.or_else(|error| match (event, seq) {
        (Some(Event::Request), Some(seq)) => Ok(Frame {
            event,
            seq,
            descriptor,
            malformed: error.clone(),
            ..Frame::default()
        }),
        (
            Some(
                Event::Progress
                | Event::ResidencyReport
                | Event::NcclUniqueIdMinted
                | Event::NcclCommReady
                | Event::NcclInitFailed
                | Event::NcclCommAborted
                | Event::VramCapApplied,
            ),
            _,
        ) => Ok(Frame {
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

    #[cfg(unix)]
    #[test]
    fn cancellation_watch_escalates_with_long_step_and_continuous_non_step_frames() {
        // Case A: `stopping.longest = 300s` + continuous non-step frames arriving every 20ms after
        // cancel -> `watch_with_bounds` MUST still escalate to `kill()` within `max_grace`.
        {
            let mut child = std::process::Command::new("sleep")
                .arg("60")
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .expect("spawn child");
            let birth = Birth::of(child.id()).expect("child birth");
            let exact = Arc::new(Exact::open(&birth).expect("open child").expect("exact"));
            let (engine_stream, _exec_stream) = platform::ipc::pair().expect("ipc pair");
            let writer = Arc::new(Mutex::new(engine_stream));
            let line = Line(Arc::downgrade(&writer));
            let line_lock = Arc::new(OnceLock::new());
            let _ = line_lock.set(line);

            let cancellation = Cancellation {
                enabled: Arc::new(Mutex::new(true)),
                exact,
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
            let status = child.wait().expect("reap killed child");
            assert!(!status.success(), "escalated kill must terminate child process");
            drop(writer);
        }

        // Case B: `Cancellation::cancel` records `asked_at` and sends cooperative `Command::Cancel`.
        {
            let birth = Birth::own().expect("own birth");
            let exact = Arc::new(Exact::open(&birth).expect("open own").expect("exact"));
            let (engine_stream, mut exec_stream) = platform::ipc::pair().expect("ipc pair");
            let writer = Arc::new(Mutex::new(engine_stream));
            let line = Line(Arc::downgrade(&writer));
            let line_lock = Arc::new(OnceLock::new());
            let _ = line_lock.set(line);

            let cancellation = Cancellation {
                enabled: Arc::new(Mutex::new(true)),
                exact,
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
            *cancellation.stopping.lock().unwrap() = Stopping::default();
            drop(writer);
        }
    }

    fn test_executor_for_exchange(request_id: &str) -> (DeviceExecutor, LocalStream) {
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
            immediate_kill_on_cancel: Arc::default(),
        };
        let executor = DeviceExecutor {
            child: None,
            exact,
            stream: engine_stream,
            writer,
            birth,
            hello: Hello::default(),
            root: PathBuf::new(),
            socket: PathBuf::new(),
            _generation_hold: None,
            retained: vec![],
            cancellation,
            log_from: 0,
            call_log: None,
            memo: None,
            touched_projects: Mutex::default(),
            event_sink: None,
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
            immediate_kill_on_cancel: Arc::new(AtomicBool::new(immediate_kill_on_cancel)),
        };
        let executor = DeviceExecutor {
            child: Some(child),
            exact,
            stream: engine_stream,
            writer,
            birth,
            hello: Hello {
                runtime_version: "cozy-wasm-gpu-worker/0.29.0".into(),
                ..Hello::default()
            },
            root: PathBuf::new(),
            socket: PathBuf::new(),
            _generation_hold: None,
            retained: vec![],
            cancellation,
            log_from: 0,
            call_log: None,
            memo: None,
            touched_projects: Mutex::default(),
            event_sink: None,
            ephemeral_logs: false,
        };
        (executor, exec_stream)
    }

    #[test]
    fn exchange_delivers_unsolicited_option_b_events_to_sink_and_services() {
        struct EventRecorder(Vec<Event>);
        impl Services for EventRecorder {
            fn event(&mut self, frame: &Frame) {
                if let Some(ev) = frame.event {
                    self.0.push(ev);
                }
            }
        }
        let (mut executor, mut exec_stream) = test_executor_for_exchange("req-events");
        let sink_seen = Arc::new(Mutex::new(Vec::<Event>::new()));
        let sink_clone = Arc::clone(&sink_seen);
        executor.set_event_sink(Some(Arc::new(move |frame| {
            if let Some(ev) = frame.event {
                sink_clone.lock().unwrap().push(ev);
            }
        })));
        let cmd = Command::Map(Map {
            request_id: "req-events".into(),
            ..Map::default()
        });
        let peer = std::thread::spawn(move || {
            let _ = executor_api::read_frame(&mut exec_stream).expect("read command");
            for ev in [
                serde_json::json!({ "event": "residency_report", "gpu_residency": [{ "gpu": "GPU-0", "local_ordinal": 0, "worker_incarnation": 1, "nvml_free_bytes": 1000 }] }),
                serde_json::json!({ "event": "nccl_comm_ready", "comm_id": 7, "comm_generation": 1, "gang_gpus": ["GPU-0", "GPU-1"], "gpu_uuid": "GPU-0", "worker_incarnation": 1 }),
                serde_json::json!({ "event": "nccl_init_failed", "comm_id": 8, "comm_generation": 2, "gang_gpus": ["GPU-0", "GPU-1"], "gpu_uuid": "GPU-0", "worker_incarnation": 1, "detail": "timeout" }),
            ] {
                seam::write_body(&mut exec_stream, &serde_json::to_vec(&ev).unwrap()).unwrap();
            }
            let reply = serde_json::json!({ "reply": "map", "request_id": "req-events", "ok": true });
            seam::write_body(&mut exec_stream, &serde_json::to_vec(&reply).unwrap()).unwrap();
        });
        let mut recorder = EventRecorder(Vec::new());
        let reply = executor.command(&cmd, &mut recorder).expect("command ok");
        peer.join().unwrap();
        assert!(reply.ok);
        let expected = vec![Event::ResidencyReport, Event::NcclCommReady, Event::NcclInitFailed];
        assert_eq!(recorder.0, expected);
        assert_eq!(*sink_seen.lock().unwrap(), expected);
    }

    #[test]
    fn exchange_never_kills_progressing_executor_without_silence_clock() {
        let (mut executor, mut exec_stream) = test_executor_for_exchange("req-progress");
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
            "sibling gpu-worker process must remain undisturbed"
        );
        let _ = sibling.kill();
        let _ = sibling.wait();
    }

    #[test]
    fn direct_prepare_request_records_private_project_scope() {
        let (mut executor, mut peer_stream) = test_executor_for_exchange("req-private-direct");
        let prep = PrepareRequest {
            request_id: "req-private-direct".into(),
            construction: "flux2".into(),
            entrypoint: "generate".into(),
            payload: executor_api::Json(serde_json::json!({})),
            attention_kernel: String::new(),
            bits: 0,
            input_metadata: BTreeMap::new(),
            project_scope: Some("proj-secret-alpha".into()),
        };
        let peer_thread = std::thread::spawn(move || {
            let _ = executor_api::read_frame(&mut peer_stream);
            let reply = serde_json::json!({
                "reply": "prepare_request",
                "request_id": "req-private-direct",
                "ok": true,
            });
            let _ = seam::write_body(&mut peer_stream, &serde_json::to_vec(&reply).unwrap());
        });
        let reply = executor
            .command(&Command::PrepareRequest(prep), &mut Baseline)
            .expect("direct PrepareRequest reply");
        assert!(reply.ok);
        assert!(
            executor.touches_project("proj-secret-alpha"),
            "direct PrepareRequest must record project_scope on DeviceExecutor"
        );
        assert!(!executor.touches_project("proj-unrelated"));
        peer_thread.join().unwrap();
    }

    #[test]
    fn strict_gpu_spawn_refuses_missing_sidecar_dir_unless_dev_override() {
        let verified = Path::new("/home/user/.cozy/sidecars/v0.29.0");
        // Strict GPU spawn with None sidecar_dir fails closed.
        let err = validate_sidecar_dir_for_spawn(None, true, true, false).unwrap_err();
        assert!(err.to_string().contains("strict-pinned GPU executor"));
        assert!(err.to_string().contains("sidecar_abi_mismatch"));

        // Verified sidecar_dir passes.
        validate_sidecar_dir_for_spawn(Some(verified), true, true, false).unwrap();
        // CPU-only / non-GPU probe (devices == "") passes without sidecar_dir.
        validate_sidecar_dir_for_spawn(None, false, true, false).unwrap();
        // Unpinned local dev build passes.
        validate_sidecar_dir_for_spawn(None, true, false, false).unwrap();
        // Explicit dev override passes.
        validate_sidecar_dir_for_spawn(None, true, true, true).unwrap();
    }

    #[test]
    fn append_worker_incarnation_arg_formats_positive_and_rejects_zero() {
        let mut args = vec![std::ffi::OsString::from("__gpu_worker")];
        append_worker_incarnation_arg(&mut args, None).expect("None is a no-op");
        assert_eq!(args, vec![std::ffi::OsString::from("__gpu_worker")]);

        append_worker_incarnation_arg(&mut args, Some(1)).expect("incarnation 1");
        assert_eq!(
            args,
            vec![
                std::ffi::OsString::from("__gpu_worker"),
                std::ffi::OsString::from("--worker-incarnation"),
                std::ffi::OsString::from("1"),
            ]
        );

        let mut args2 = Vec::new();
        append_worker_incarnation_arg(&mut args2, Some(42)).expect("incarnation 42");
        assert_eq!(
            args2,
            vec![
                std::ffi::OsString::from("--worker-incarnation"),
                std::ffi::OsString::from("42"),
            ]
        );

        let err = append_worker_incarnation_arg(&mut Vec::new(), Some(0))
            .expect_err("incarnation 0 must fail closed");
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert!(err.to_string().contains("worker_incarnation"));
    }

    #[test]
    fn begin_request_slices_stderr_tail_and_clears_call_log_without_rewind() {
        use std::io::Write as _;
        let dir = tempfile::tempdir().expect("tempdir");
        let (stderr_path, scratch_a, scratch_b) = (dir.path().join("stderr.log"), dir.path().join("sa"), dir.path().join("sb"));
        fs::create_dir_all(&scratch_a).unwrap();
        fs::create_dir_all(&scratch_b).unwrap();

        let (mut executor, _peer) = test_executor_for_exchange("req-alpha");
        executor.root = dir.path().to_path_buf();
        executor.begin_request();
        fs::write(&stderr_path, "PROJECT_ALPHA_SECRET_CANARY_LINE_12345\n").unwrap();
        fs::write(scratch_a.join("stderr.log"), "PROJECT_ALPHA_SCRATCH_CANARY\n").unwrap();
        executor.scratch_call(&scratch_a);
        assert_eq!(executor.stderr_tail(), "PROJECT_ALPHA_SCRATCH_CANARY");

        // Request B begins on the same standalone worker: resets call_log and slices past A.
        executor.begin_request();
        assert_eq!(executor.stderr_tail(), "");
        executor.scratch_call(&scratch_b);
        assert_eq!(executor.stderr_tail(), "");
        writeln!(fs::OpenOptions::new().append(true).open(&stderr_path).unwrap(), "PROJECT_BETA_OWN_STDERR_LINE").unwrap();
        assert_eq!(executor.stderr_tail(), "PROJECT_BETA_OWN_STDERR_LINE");

        #[cfg(unix)]
        {
            let child = std::process::Command::new("sleep").arg("30").stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
            let (mut ex_term, _peer_term) = child_executor_for_liveness_test(child, "req-c", false);
            ex_term.root = dir.path().to_path_buf();
            let offset = fs::metadata(&stderr_path).unwrap().len();
            let (ended, tail_c) = ex_term.terminate_with_stderr(offset);
            assert!(ended.is_ok() && tail_c.is_empty(), "terminate_with_stderr must never rewind: {ended:?} {tail_c:?}");
        }
    }
}
