//! A software update, as `Run kind: update` on `cozy.machine.v1` and (until cutover)
//! `runtime-update/1` behind the CLI's maintenance routes: stage and verify a Runtime/TensorFS
//! pair, wait for measured idleness, then restart the service on it in place. Executors' package
//! environments take the new pair. A `cozy` binary renamed over the launch path (`cozy update`)
//! activates with any update: the parent execs it (`super::binary`). The previous pair and
//! binary stay; a candidate that never proves readiness is rolled back by the parent. Boot id,
//! leaf, journal and outputs are kept. A cancel ends an update
//! that has not begun activating (`canceled`); a pair the machine already runs is unchanged:
//! the same version, or for a wheel file the same bytes (sha256), never just the same version.
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{self, Read, Write},
    path::{Path, PathBuf},
    process::Stdio,
    sync::{Arc, Mutex},
};
use crate::process::Supervised;
use crate::{origin::Machine, stop::Stop};

/// The file in a selected pair naming its development Runtime build (`0.24.6+e9baf7a4`), which
/// runs report: only a wheel a caller sent is one, and a package's bounds on the pair don't bind it.
const RUNTIME_BUILD: &str = "development-runtime";

/// The service's exit status asking its parent to start the service again on the selected pair.
pub(crate) const REPLACE_EXIT: i32 = 75;
/// This binary's release, which an update's `from` and `to` name as `cozy`.
const VERSION: &str = ::api::VERSION;
const MAX_WHEEL_BYTES: u64 = 256 << 20;
/// A dev binary's: a debug build with its debug info.
const MAX_BINARY_BYTES: u64 = 2 << 30;
/// A dev binary's file name where it is staged.
pub(crate) const BINARY: &str = if cfg!(windows) { "cozy.exe" } else { "cozy" };

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Pair {
    pub runtime: String,
    pub tensorfs: String,
    /// Each wheel's content digest (hex sha256), in an update's from/to only.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub runtime_sha256: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub tensorfs_sha256: String,
    /// The `cozy` binary's release, in an update's from/to only.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub cozy: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct Status {
    pub operation: String,
    /// waiting | preparing | waiting_activation | installing | starting | succeeded | rolled_back | failed | canceled
    pub state: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub error: String,
    /// A failure's own reason code (`wheel_digest_mismatch`); empty reads `update_failed`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub code: String,
    pub from: Pair,
    pub to: Pair,
    #[serde(default)]
    pub pinned: bool,
    /// A toolchain install, not a software pair.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub toolchain: bool,
    /// While it installs the machine's PyTorch: the bytes that has written so far.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub bytes: u64,
    /// While `waiting_activation`: the runs in flight it waits for, by their callers' ids.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub waiting_on: Vec<String>,
    /// Every state it passed through: the update's run log.
    #[serde(default)]
    pub history: Vec<Step>,
    /// What the update noted besides its software.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Step {
    pub state: String,
    pub at_ms: i64,
    /// A `waiting_activation` step's runs: those admitted when admission closed, and how many
    /// of them have ended since.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub total: u32,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub completed: u32,
    /// A `waiting_activation` step's runs in flight, by their callers' ids.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub waiting_for: Vec<String>,
}

fn is_zero<T: Default + PartialEq>(n: &T) -> bool {
    *n == T::default()
}
impl Status {
    pub(crate) fn terminal(&self) -> bool {
        matches!(self.state.as_str(), "succeeded" | "rolled_back" | "failed" | "canceled")
    }
    /// What it waits for before it activates, for people; "" when it does not wait. Its caller
    /// names the runs (`waiting_on`) by its own numbers.
    pub(crate) fn waits(&self) -> String {
        match (self.state.as_str(), self.waiting_on.len()) {
            ("waiting_activation", 0) => "waiting for the runs still arriving".into(),
            ("waiting_activation", 1) => "waiting for a run to finish".into(),
            ("waiting_activation", n) => format!("waiting for {n} runs to finish"),
            ("queued", _) => "waiting for this machine to start or finish its current update".into(),
            ("installing_torch", _) if self.bytes == 0 => "installing this machine's PyTorch".into(),
            ("installing_torch", _) => format!("installing this machine's PyTorch, {} so far", crate::reclaim::size(self.bytes)),
            _ => String::new(),
        }
    }
    fn enter(&mut self, state: &str) {
        if self.state != state || self.history.is_empty() {
            self.state = state.into();
            self.history.push(Step {
                state: state.into(),
                at_ms: super::lifecycle::now_ms(),
                ..Default::default()
            });
        }
    }
}

/// What an update installs of one component: a release `version` the machine fetches (PyPI's
/// wheel; for `cozy`, its GitHub release), a dev build the caller staged (`file`, `sha256`), or a
/// `file` at an https `url` the machine fetches, held to `sha256`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct Choice {
    #[serde(default)]
    pub file: String,
    #[serde(default)]
    pub sha256: String,
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub url: String,
}

/// An update failure with its own reason code.
#[derive(Debug)]
pub(crate) struct Coded {
    pub code: &'static str,
    pub message: String,
}
impl std::fmt::Display for Coded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}
impl std::error::Error for Coded {}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Request {
    pub operation: String,
    #[serde(default)]
    pub pin: Option<bool>,
    pub runtime: Option<Choice>,
    pub tensorfs: Option<Choice>,
    /// The `cozy` release the caller installed at the launch path (`cozy update`): a guard,
    /// checked before anything drains. A swapped binary activates with or without it.
    #[serde(default)]
    pub cozy: Option<String>,
    /// The most memory each GPU offers, in bytes (0: none), written to the machine's config after
    /// the drain and read at the restart the update ends with.
    #[serde(default)]
    pub gpu_memory_limit: Option<u64>,
    /// Categorical sharing policy, persisted after drain and read only at restart.
    #[serde(default)]
    pub mode: Option<api::config::MachineMode>,
    /// The `cozy` binary to run (`cozy machine update --engine`): a release it fetches, or a
    /// staged dev build, like a wheel.
    #[serde(default)]
    pub binary: Option<Choice>,
    /// Install the build toolchain (`super::toolchain`) instead of a software pair.
    #[serde(default)]
    pub toolchain: bool,
    /// The PyTorch base a machine with no image holds (`Publisher::prepare_torch`), at this version (empty: the newest),
    /// installed first, beside the software or alone.
    #[serde(default)]
    pub torch: Option<String>,
    /// What its caller noted of the ask, for its outcome (`Status::notes`).
    #[serde(default)]
    pub notes: Vec<String>,
}

impl Request {
    /// Whether it changes the machine's software or settings, which ends in a restart.
    fn software(&self) -> bool {
        self.runtime.is_some() || self.tensorfs.is_some() || self.cozy.is_some() || self.binary.is_some()
            || self.gpu_memory_limit.is_some() || self.mode.is_some()
    }
}

/// An update waiting for the one in progress, with its status.
#[derive(Clone, Serialize, Deserialize)]
struct Queued {
    request: Request,
    status: Status,
}

/// The activation in flight: what a rollback restores.
#[derive(Serialize, Deserialize)]
struct Pending {
    status: Status,
    sdk_before: Option<PathBuf>,
    /// A binary activation's launch path, whose `.cozy-previous` a rollback renames back.
    #[serde(default)]
    binary: Option<PathBuf>,
    /// The activated binary arrived by a dev update.
    #[serde(default)]
    dev: bool,
}

/// The binary an update activates: its launch path, its release, and the dev file placed there
/// at activation (`--engine`), none when `cozy update` already placed a release.
struct Binary {
    launch: PathBuf,
    version: String,
    /// The binary to put at the launch path; None when `cozy update` already renamed it there.
    staged: Option<PathBuf>,
    /// A dev build the caller staged, not a release.
    dev: bool,
}

/// In the engine directory while a committed dev binary runs.
const DEV: &str = "binary-dev";

/// What the stable parent does after recovering or rolling back an activation.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Recovered {
    /// There was none.
    Nothing,
    /// Links (and a binary) were restored; this image starts its service.
    Restored,
    /// The binary at this launch path is not this image's and was selected: exec it.
    Exec(PathBuf),
}

/// Where the machine keeps its software: everything under its own engine directory.
#[derive(Clone)]
pub(crate) struct Paths {
    engine: PathBuf,
    image_wheels: PathBuf,
    /// The machine's `config.toml`, which its one load reads at start.
    pub(crate) config: PathBuf,
}
impl Paths {
    pub(crate) fn new(engine: &Path, root: &Path) -> Self {
        // A development image may vendor this machine's own executor SDK beside the Go agent's.
        let own = root.join("opt/cozy/machine/wheels");
        let image_wheels = if own.is_dir() {
            own
        } else {
            root.join("opt/cozy/wheels")
        };
        let home = std::env::home_dir().unwrap_or_else(|| root.into());
        Self {
            engine: engine.into(),
            image_wheels,
            config: platform::paths::Home::under(&home).config(),
        }
    }
    pub(crate) fn update(&self, name: &str) -> PathBuf {
        self.engine.join("update").join(name)
    }
    fn current_sdk_link(&self) -> PathBuf {
        self.engine.join("sdk/current")
    }
    /// The executors' Runtime/TensorFS wheels: the last activated pair, else the image's.
    pub(crate) fn sdk(&self) -> PathBuf {
        let link = self.current_sdk_link();
        match fs::symlink_metadata(&link) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => self.image_wheels.clone(),
            // A selected but unavailable SDK is not an instruction to use the image's pair.
            _ => link,
        }
    }
}

/// Restores what a failed activation replaced: the SDK link, and a binary activation's previous
/// binary, renamed back over the launch path.
pub(crate) fn rollback_pending(paths: &Paths, cause: &str) -> io::Result<Recovered> {
    let Some(pending) = read_pending(paths)? else {
        return Ok(Recovered::Nothing);
    };
    let mut status = latest(paths, pending.status)?;
    status.error = cause.into();
    status.enter("rolled_back");
    // Persist the decision before changing the link. A crash during rollback then resumes
    // rollback, even when the candidate had already published its starting marker.
    write_json(&paths.update("status.json"), &status)?;
    relink(&paths.current_sdk_link(), pending.sdk_before.as_deref())?;
    if let Some(launch) = &pending.binary {
        // Gone once renamed: a rollback resumed after this step finds the launch path restored.
        match fs::rename(super::binary::previous(launch), launch) {
            Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error),
            _ => fs::File::open(launch.parent().unwrap_or(Path::new("/")))?.sync_all()?,
        }
    }
    remove_pending(paths)?;
    Ok(match pending.binary.filter(|_| swapped()) {
        Some(launch) => Recovered::Exec(launch),
        None => Recovered::Restored,
    })
}

/// `pair` as this binary runs it.
fn this_binary(pair: Pair) -> Pair {
    Pair { cozy: VERSION.into(), ..pair }
}

/// Whether the file at this process's launch path is not this image.
fn swapped() -> bool {
    super::binary::launch().is_some_and(super::binary::Launch::swapped)
}

/// Recovers a publication interrupted before its durable `starting` marker; the parent calls
/// this before each service it forks. A succeeded marker means readiness already committed the
/// update: only its cleanup remains. A published binary activation this image has not yet
/// handed to is `Exec`.
pub(crate) fn recover_activation(paths: &Paths) -> io::Result<Recovered> {
    let Some(pending) = read_pending(paths)? else {
        return Ok(Recovered::Nothing);
    };
    let status = latest(paths, pending.status)?;
    match status.state.as_str() {
        "starting" => {
            // An activation that moves the pair must find it where the SDK link selects, however
            // far its publication got (a crash may leave the link unwritten); a binary activation
            // alone leaves the pair, and its link, as it was.
            let (from, to) = (&status.from, &status.to);
            let moves_pair = (&from.runtime, &from.tensorfs, &from.runtime_sha256, &from.tensorfs_sha256)
                != (&to.runtime, &to.tensorfs, &to.runtime_sha256, &to.tensorfs_sha256);
            if moves_pair {
                for distribution in ["cozy_runtime", "tensorfs"] {
                    if let Err(error) = existing_wheel(&paths.current_sdk_link(), distribution) {
                        return rollback_pending(paths, &format!("activated SDK unavailable: {error}"));
                    }
                }
            }
            Ok(match pending.binary.filter(|_| swapped()) {
                Some(launch) => Recovered::Exec(launch),
                None => Recovered::Nothing,
            })
        },
        "succeeded" => {
            remove_pending(paths)?;
            Ok(Recovered::Nothing)
        }
        "rolled_back" => rollback_pending(paths, &status.error),
        "waiting" | "preparing" | "waiting_activation" | "installing" | "failed" | "canceled" => {
            rollback_pending(paths, "machine_restarted: software publication did not finish")
        }
        // A state a newer binary wrote, before a rollback to this one.
        state => {
            tracing::warn!("update state {state} is unknown to cozy {VERSION}: rolling it back");
            rollback_pending(paths, &format!("machine_restarted: cozy {VERSION} does not know update state {state}"))
        }
    }
}

/// The Runtime pairs under `engine`'s `sdk/` the machine may run again: the selected one and,
/// while an activation is pending, the one it rolls back to. Any other is never used again.
pub(crate) fn kept_pairs(engine: &Path) -> Vec<PathBuf> {
    let pending: Option<Pending> = fs::read(engine.join("update/pending.json")).ok().and_then(|raw| serde_json::from_slice(&raw).ok());
    fs::read_link(engine.join("sdk/current")).ok().into_iter().chain(pending.and_then(|p| p.sdk_before)).collect()
}

fn read_pending(paths: &Paths) -> io::Result<Option<Pending>> {
    match fs::read(paths.update("pending.json")) {
        Ok(raw) => Ok(Some(serde_json::from_slice(&raw)?)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

fn remove_pending(paths: &Paths) -> io::Result<()> {
    fs::remove_file(paths.update("pending.json"))?;
    platform::durable::sync_dir(&paths.update("")).map_err(io::Error::from)
}

/// A small durable record beside the update's (`service-error`).
fn write_marker(paths: &Paths, name: &str, text: &str) -> io::Result<()> {
    fs::create_dir_all(paths.update(""))?;
    super::identity::write_atomic(&paths.update(name), text.as_bytes(), 0o600)
}

fn read_marker(paths: &Paths, name: &str) -> io::Result<Option<String>> {
    match fs::read_to_string(paths.update(name)) {
        Ok(text) => Ok(Some(text)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

fn remove_marker(paths: &Paths, name: &str) -> io::Result<()> {
    match fs::remove_file(paths.update(name)) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
        _ => Ok(()),
    }
}

/// The service's own last words before it exited unready, for its parent's rollback reason.
pub(crate) fn service_failed(paths: &Paths, error: &dyn std::fmt::Display) {
    let line = error.to_string().lines().last().unwrap_or_default().chars().take(1000).collect::<String>();
    if let Err(write) = write_marker(paths, SERVICE_ERROR, &line) {
        tracing::warn!("cannot record the service's error for its parent: {write}");
    }
}

/// What the last service that failed said, taken (each is read once).
pub(crate) fn service_error(paths: &Paths) -> Option<String> {
    let line = read_marker(paths, SERVICE_ERROR).ok().flatten()?;
    let _ = remove_marker(paths, SERVICE_ERROR);
    Some(line).filter(|l| !l.trim().is_empty())
}

const SERVICE_ERROR: &str = "service-error";

/// The activation's status as last written (its later steps), else as it was when pending.
/// A missing status has its pending fallback; an unreadable status must not commit by accident.
fn latest(paths: &Paths, pending: Status) -> io::Result<Status> {
    match fs::read(paths.update("status.json")) {
        Ok(raw) => {
            let status: Status = serde_json::from_slice(&raw)?;
            Ok(if status.operation == pending.operation { status } else { pending })
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(pending),
        Err(error) => Err(error),
    }
}

pub(crate) struct Updates {
    paths: Paths,
    uv: super::uv::Uv,
    /// The Python executors run (`PackageSdk::python`): the SDK pair resolves for it.
    python: String,
    status: Mutex<Option<Status>>,
    /// Updates submitted while another runs, in order (`queued.json`): each starts when the one
    /// before it ends, after the restart that one ends with too. None is ever refused for it.
    queued: Mutex<Vec<Queued>>,
    /// The latest updates that ended before the current one (`ended.json`), newest last: their
    /// callers still read their outcomes after the next one starts.
    ended: Mutex<Vec<Status>>,
    /// Its runs: those in flight are what activating would end, and their ends wake a drain.
    engine: Arc<crate::execution::Engine>,
    /// Bumped at each write of an update's record: its log's followers read it again.
    written: tokio::sync::watch::Sender<()>,
    lifecycle: Option<Arc<super::lifecycle::Lifecycle>>,
    /// The downloader published wheels land through (`pypi::wheel`).
    machine: Option<Arc<Machine>>,
    /// The running update's stop: its cancel ends the download in flight.
    stop: Mutex<Stop>,
    /// The build toolchain as last probed: at start and after each install.
    toolchain: Mutex<Option<api::machine::Toolchain>>,
    /// What installs packages here, which holds the machine's PyTorch: set once the service serves.
    publisher: std::sync::OnceLock<Arc<crate::published::Publisher>>,
    /// Optional restart callback for in-process hosting (replaces `supervise::leave` so an update
    /// never calls `std::process::exit` inside Calcifer).
    on_restart: std::sync::OnceLock<Arc<dyn Fn(i32) + Send + Sync>>,
}

impl Updates {
    pub(crate) fn open(
        paths: Paths,
        uv: super::uv::Uv,
        python: String,
        engine: Arc<crate::execution::Engine>,
        lifecycle: Option<Arc<super::lifecycle::Lifecycle>>,
        machine: Option<Arc<Machine>>,
    ) -> io::Result<Arc<Self>> {
        fs::create_dir_all(paths.update("staged"))?;
        platform::durable::sync_dir(&paths.engine)?;
        let mut status = fs::read(paths.update("status.json"))
            .ok()
            .and_then(|raw| serde_json::from_slice::<Status>(&raw).ok());
        // An update the service stopped during before activation ran no further: it failed.
        let pending = paths.update("pending.json").is_file();
        if let Some(stopped) = status.as_mut().filter(|s| !s.terminal() && !pending) {
            stopped.error = "machine_restarted: the machine stopped before the update activated".into();
            stopped.enter("failed");
            write_json(&paths.update("status.json"), stopped)?;
        }
        let queued = read_json(&paths.update("queued.json")).unwrap_or_default();
        let ended = read_json(&paths.update("ended.json")).unwrap_or_default();
        Ok(Arc::new(Self {
            paths,
            uv,
            python,
            status: Mutex::new(status),
            queued: Mutex::new(queued),
            ended: Mutex::new(ended),
            engine,
            written: tokio::sync::watch::channel(()).0,
            lifecycle,
            machine,
            stop: Mutex::default(),
            toolchain: Mutex::default(),
            publisher: std::sync::OnceLock::new(),
            on_restart: std::sync::OnceLock::new(),
        }))
    }

    /// Told at each write of an update's record.
    pub(crate) fn written(&self) -> tokio::sync::watch::Receiver<()> {
        self.written.subscribe()
    }

    /// `value` as the record `name`, and its followers told.
    fn record<T: Serialize>(&self, name: &str, value: &T) -> io::Result<()> {
        write_json(&self.paths.update(name), value)?;
        self.written.send_replace(());
        Ok(())
    }

    fn running(&self) -> Vec<String> {
        self.engine.read_journal(|journal| journal.started()).unwrap_or_default()
    }

    /// The build toolchain, probed once and again after each install.
    pub(crate) fn toolchain(&self) -> api::machine::Toolchain {
        let mut held = self.toolchain.lock().unwrap();
        if held.is_none() {
            *held = Some(self.probe_toolchain());
        }
        let mut toolchain = held.clone().unwrap_or_default();
        if let Some(status) = self.status.lock().unwrap().as_ref().filter(|s| s.toolchain) {
            match status.state.as_str() {
                "failed" => toolchain.detail.clone_from(&status.error),
                state if !status.terminal() && state != "waiting" => toolchain.state = "installing".into(),
                _ => {}
            }
        }
        toolchain
    }

    fn probe_toolchain(&self) -> api::machine::Toolchain {
        let environment = api::config::environment();
        let path: Vec<PathBuf> = environment.get("PATH").map(|p| std::env::split_paths(p).collect()).unwrap_or_default();
        let cuda_home = environment.get("CUDA_HOME").map(PathBuf::from);
        super::toolchain::probe(&super::toolchain::dir(&self.paths.engine), cuda_home.as_deref(), &path)
    }

    /// Each kernel's verdict on this machine, as the Runtime keeps them under its kernel store.
    /// A kernel no prebuilt served (a verdict that failed) is the build toolchain's first need: on
    /// a machine without one, it is fetched now, once, in the background, as an update of its own.
    pub(crate) fn kernels(self: &Arc<Self>) -> Vec<api::machine::KernelVerdict> {
        let verdicts = super::toolchain::verdicts(&self.paths.engine.join("gpu/kernels"));
        if verdicts.iter().any(|v| !v.ok) && self.toolchain().nvcc.is_empty() {
            let fetch = Request {
                operation: "toolchain-on-first-need".into(),
                pin: None,
                runtime: None,
                tensorfs: None,
                cozy: None,
                gpu_memory_limit: None,
                mode: None,
                binary: None,
                toolchain: true,
                torch: None,
                notes: vec![],
            };
            // One already answered (installed, failed or queued) asks nothing.
            let _ = self.request(fetch, true, |code| super::supervise::leave(code));
        }
        verdicts
    }

    /// Its updates' PyTorch member is installed by `publisher`, as packages' first runs install it.
    pub(crate) fn installs_with(&self, publisher: Arc<crate::published::Publisher>) {
        let _ = self.publisher.set(publisher);
    }

    /// Registers an in-process restart hook so update activation restarts the in-process local
    /// machine instead of exiting the host process.
    pub(crate) fn on_restart(&self, hook: Arc<dyn Fn(i32) + Send + Sync>) {
        let _ = self.on_restart.set(hook);
    }

    fn restart(&self, code: i32, exit: fn(i32)) {
        if let Some(hook) = self.on_restart.get() {
            hook(code);
        } else {
            exit(code);
        }
    }

    /// The machine's PyTorch base at `version` (`Publisher::prepare_torch`), its bytes written so far in the status.
    fn torch(self: &Arc<Self>, version: &str) -> Result<String, crate::published::Failure> {
        let publisher = self.publisher.get().ok_or(("machine_starting", "this machine installs no packages yet".to_owned()))?;
        let updates = self.clone();
        let job = crate::published::Job {
            observer: Some(Box::new(move |_: &str, written, _| {
                let _ = updates.set(|s| s.bytes = written);
            })),
            stop: Some(self.stop.lock().unwrap().clone()),
            ..Default::default()
        };
        publisher.prepare_torch(version, &job)
    }

    /// Where the machine's toolchain lives, which executors find through their environment.
    pub(crate) fn toolchain_dir(&self) -> PathBuf {
        super::toolchain::dir(&self.paths.engine)
    }

    /// After this process proved readiness: an activation in flight is committed.
    pub(crate) fn commit(&self) -> io::Result<()> {
        let result = self.commit_pending();
        if let Err(error) = &result {
            if let Some(status) = self.status.lock().unwrap().as_mut().filter(|s| !s.terminal()) {
                // This is a live diagnostic, not an invented durable failure. The service can
                // remain healthy while observers learn why this activation cannot settle.
                status.error = format!("update_commit_blocked: {error}");
            }
        }
        result
    }

    fn commit_pending(&self) -> io::Result<()> {
        let Some(pending) = read_pending(&self.paths)? else {
            return Ok(());
        };
        let mut status = latest(&self.paths, pending.status)?;
        if !matches!(status.state.as_str(), "starting" | "succeeded") {
            return Err(invalid("cannot commit an update before software publication finished"));
        }
        status.to = this_binary(identified(&self.paths.sdk())?);
        status.error.clear();
        status.enter("succeeded");
        if let Some(launch) = &pending.binary {
            let marker = self.paths.engine.join(DEV);
            match pending.dev {
                true => fs::write(&marker, VERSION)?,
                // A release binary again: the dev record and its release copy go.
                false => {
                    for path in [marker, super::binary::release(launch)] {
                        match fs::remove_file(path) {
                            Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error),
                            _ => {}
                        }
                    }
                }
            }
        }
        self.commit_status(status)
    }

    /// The durable success is authoritative even if removing the rollback record fails. A
    /// later startup finishes that cleanup; observers of this live service see success now.
    fn commit_status(&self, status: Status) -> io::Result<()> {
        // Keep the next request out until cleanup finishes; otherwise its new pending record
        // could be removed by this previous operation's cleanup.
        let mut current = self.status.lock().unwrap();
        self.record("status.json", &status)?;
        *current = Some(status);
        remove_pending(&self.paths)
    }

    /// The update `operation` names, if it is this machine's latest.
    /// The update in progress (none without one).
    pub(crate) fn current(&self) -> Option<Status> {
        self.status.lock().unwrap().clone().filter(|s| !s.terminal())
    }

    pub(crate) fn update(&self, operation: &str) -> Option<Status> {
        let current = self.status.lock().unwrap().clone().filter(|s| s.operation == operation);
        current
            .or_else(|| self.queued.lock().unwrap().iter().find(|q| q.status.operation == operation).map(|q| q.status.clone()))
            .or_else(|| self.ended.lock().unwrap().iter().rev().find(|s| s.operation == operation).cloned())
    }

    /// Cancels update `operation` before it activates: it ends `canceled`, its candidate is
    /// removed and admission reopens. Once activating it ends on its own (ResourceBusy).
    pub(crate) fn cancel(&self, operation: &str) -> io::Result<Status> {
        let mut current = self.status.lock().unwrap();
        // A queued one ends now; the next to start skips it.
        let mut queued = self.queued.lock().unwrap();
        if let Some(waiting) = queued.iter_mut().find(|q| q.status.operation == operation) {
            if !waiting.status.terminal() {
                waiting.status.error = "canceled by its owner".into();
                waiting.status.enter("canceled");
            }
            let canceled = waiting.status.clone();
            self.record("queued.json", &*queued)?;
            return Ok(canceled);
        }
        drop(queued);
        let status = current
            .as_mut()
            .filter(|s| s.operation == operation)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "this machine has no such update"))?;
        if status.terminal() {
            return Ok(status.clone());
        }
        if !matches!(status.state.as_str(), "waiting" | "preparing" | "waiting_activation") {
            return Err(io::Error::new(
                io::ErrorKind::ResourceBusy,
                "this update is activating and ends on its own",
            ));
        }
        let mut canceled = status.clone();
        canceled.error = "canceled by its owner".into();
        canceled.enter("canceled");
        self.record("status.json", &canceled)?;
        *status = canceled.clone();
        self.stop.lock().unwrap().cancel();
        // A drain waiting on the runs in flight ends at once.
        self.engine.notify_activity();
        Ok(canceled)
    }

    /// The executors' Runtime/TensorFS pair.
    pub(crate) fn software(&self) -> Pair {
        pair_in(&self.paths.sdk())
    }

    /// PUT /v1/machine/runtime/wheels/{file}: kept as staged/<sha256>/<file>.
    pub(crate) fn stage(&self, file: &str, body: &mut dyn Read) -> Result<(String, u64), (u16, String)> {
        if wheel_name(file).is_none() && file != BINARY {
            return Err((400, format!("stage a cozy_runtime or tensorfs wheel, or the {BINARY} binary")));
        }
        refuse_python_stage_if_strassen_only(file, crate::native_executor::is_strassen_only())?;
        let temp = self.paths.update(&format!(
            "staged/.upload-{}",
            hex(&super::identity::random::<8>().map_err(server)?)
        ));
        let mut out = fs::File::create(&temp).map_err(server)?;
        let mut hash = Sha256::new();
        let (mut buffer, mut length) = (vec![0u8; 1 << 20], 0u64);
        loop {
            let n = body
                .read(&mut buffer)
                .map_err(|e| (400, format!("the wheel upload broke: {e}")))?;
            if n == 0 {
                break;
            }
            length += n as u64;
            let max = if file == BINARY { MAX_BINARY_BYTES } else { MAX_WHEEL_BYTES };
            if length > max {
                let _ = fs::remove_file(&temp);
                return Err((400, format!("{file} exceeds {} MiB", max >> 20)));
            }
            hash.update(&buffer[..n]);
            out.write_all(&buffer[..n]).map_err(server)?;
        }
        out.sync_all().map_err(server)?;
        let sha = hex(&hash.finalize());
        let dir = self.paths.update(&format!("staged/{sha}"));
        fs::create_dir_all(&dir).map_err(server)?;
        fs::rename(&temp, dir.join(file)).map_err(server)?;
        Ok((sha, length))
    }

    /// POST /v1/machine/runtime/update: accepts one operation and runs it in the background, or
    /// queues it behind an update in progress, or (`ready` false: the service has not proved its
    /// start yet) until it has (`next`).
    pub(crate) fn request(
        self: &Arc<Self>,
        request: Request,
        ready: bool,
        exit: fn(i32),
    ) -> Result<Status, (u16, String)> {
        let valid = !request.operation.is_empty()
            && request.operation.len() <= 128
            && request
                .operation
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || "._-".contains(c))
            && (request.software() || request.torch.is_some()) != request.toolchain;
        if !valid {
            return Err((400, "an update requires operation and software, machine settings or PyTorch, or the toolchain alone".into()));
        }
        refuse_python_update_if_strassen_only(&request, crate::native_executor::is_strassen_only())?;
        let mut current = self.status.lock().unwrap();
        if let Some(status) = current.as_ref().filter(|s| s.operation == request.operation) {
            return Ok(status.clone());
        }
        let mut queued = self.queued.lock().unwrap();
        if let Some(waiting) = queued.iter().find(|q| q.status.operation == request.operation) {
            return Ok(waiting.status.clone());
        }
        // Another update runs, or waits to, or the service is starting: this one waits behind them.
        if !ready || current.as_ref().is_some_and(|s| !s.terminal()) || !queued.is_empty() {
            let mut status = Status {
                operation: request.operation.clone(),
                toolchain: request.toolchain,
                pinned: request.pin.unwrap_or(false),
                ..Status::default()
            };
            status.enter("queued");
            queued.push(Queued { request, status: status.clone() });
            self.record("queued.json", &*queued).map_err(server)?;
            return Ok(status);
        }
        drop(queued);
        self.start(&mut current, request, Vec::new(), exit)
    }

    /// The next queued update starts once the one before it has ended: from that update's own
    /// end, or (when it ended in a restart) from the restarted service once it proves readiness.
    pub(crate) fn next(self: &Arc<Self>, exit: fn(i32)) {
        let mut current = self.status.lock().unwrap();
        if current.as_ref().is_some_and(|s| !s.terminal()) {
            return;
        }
        loop {
            let mut queued = self.queued.lock().unwrap();
            if queued.is_empty() {
                return;
            }
            let Queued { request, status } = queued.remove(0);
            if let Err(error) = self.record("queued.json", &*queued) {
                tracing::warn!("queued updates: {error}");
            }
            drop(queued);
            if status.terminal() {
                continue;
            }
            let operation = request.operation.clone();
            match self.start(&mut current, request, status.history.clone(), exit) {
                Ok(_) => return,
                Err((_, why)) => {
                    tracing::warn!("queued update {operation} did not start: {why}");
                    let mut failed = status;
                    failed.error = why;
                    failed.enter("failed");
                    self.end(current.take());
                    if let Err(error) = self.record("status.json", &failed) {
                        tracing::warn!("update status: {error}");
                    }
                    *current = Some(failed);
                }
            }
        }
    }

    /// `status`, an update that ended, kept with the last few for their callers.
    fn end(&self, status: Option<Status>) {
        let Some(status) = status else { return };
        let mut ended = self.ended.lock().unwrap();
        ended.push(status);
        let over = ended.len().saturating_sub(16);
        ended.drain(..over);
        if let Err(error) = self.record("ended.json", &*ended) {
            tracing::warn!("ended updates: {error}");
        }
    }

    /// Starts `request` with no other update in progress (`current` held), its log going on from
    /// `history` (its steps while it was queued).
    fn start(self: &Arc<Self>, current: &mut Option<Status>, request: Request, history: Vec<Step>, exit: fn(i32)) -> Result<Status, (u16, String)> {
        // A committed terminal outcome may still have cleanup to do. Finish that before a
        // different operation overwrites its status and loses the pending decision's meaning.
        recover_activation(&self.paths).map_err(server)?;
        // An update is a job: it holds the idle clock until it ends, and a released or activating
        // machine refuses it. Activation then closes admission.
        let holding = self.lifecycle.as_ref().map(|l| l.update()).transpose()
            .map_err(|refused| (503, refused.to_string()))?;
        let mut status = Status {
            operation: request.operation.clone(),
            toolchain: request.toolchain,
            from: this_binary(identified(&self.paths.sdk()).map_err(server)?),
            pinned: request.pin.unwrap_or(false),
            history,
            notes: request.notes.clone(),
            ..Status::default()
        };
        status.enter("waiting");
        self.end(current.take());
        self.record("status.json", &status).map_err(server)?;
        *current = Some(status.clone());
        *self.stop.lock().unwrap() = Stop::default();
        let updates = self.clone();
        std::thread::Builder::new()
            .name("runtime-update".into())
            .spawn(move || {
                let _holding = holding;
                if let Err(error) = updates.run(&request, exit) {
                    let failed = updates.set(|s| {
                        if !s.terminal() {
                            s.error = match request.software() {
                                true => format!("{error}; it keeps Runtime {} and TensorFS {}", s.from.runtime, s.from.tensorfs),
                                false => error.to_string(),
                            };
                            s.code = error.get_ref().and_then(|e| e.downcast_ref::<Coded>()).map_or("", |c| c.code).into();
                            s.enter("failed");
                        }
                    });
                    // A canceled update's status already says so.
                    match failed {
                        Err(persist) if persist.kind() != io::ErrorKind::Interrupted => {
                            tracing::warn!("Runtime update failed: {error}; status: {persist}")
                        }
                        _ => {}
                    }
                }
                // Ended without a restart (one that activates never returns here).
                updates.next(exit);
            })
            .map_err(server)?;
        crate::activity::status_changed();
        Ok(status)
    }

    /// Changes the running update's status; one a cancel ended stays ended (Interrupted).
    fn set(&self, change: impl FnOnce(&mut Status)) -> io::Result<()> {
        let mut current = self.status.lock().unwrap();
        if let Some(mut status) = current.clone() {
            if status.state == "canceled" {
                return Err(io::Error::new(io::ErrorKind::Interrupted, "the update was canceled"));
            }
            change(&mut status);
            self.record("status.json", &status)?;
            *current = Some(status);
        }
        Ok(())
    }

    fn run(self: &Arc<Self>, request: &Request, exit: fn(i32)) -> io::Result<()> {
        if let Err((_, message)) =
            refuse_python_update_if_strassen_only(request, crate::native_executor::is_strassen_only())
        {
            return Err(io::Error::other(Coded {
                code: "strassen_only_python_update_refused",
                message,
            }));
        }
        let from = this_binary(identified(&self.paths.sdk())?);
        // This machine's own PyTorch first, beside the software, which keeps running: nothing drains or restarts for it,
        // and a failure leaves it to the first run, as on a machine with none (cl-1030).
        if let Some(version) = &request.torch {
            self.set(|s| s.enter("installing_torch"))?;
            let alone = !request.software();
            let note = match self.torch(version) {
                Ok(held) => format!("this machine's PyTorch: {held}"),
                Err((code, why)) if alone => {
                    let message = format!("this machine's PyTorch was not installed: {why}; its first run installs it");
                    return Err(io::Error::other(Coded { code, message }));
                }
                Err((code, why)) => format!("this machine's PyTorch was not installed ({code}): {why}; its first run installs it"),
            };
            self.set(|s| {
                s.bytes = 0;
                s.notes.push(note);
                if alone {
                    s.to = from.clone();
                    s.enter("succeeded");
                }
            })?;
            if alone {
                return Ok(());
            }
        }
        // A toolchain is installed beside the software, which keeps running: nothing restarts.
        if request.toolchain {
            self.set(|s| {
                s.to = from.clone();
                s.enter("installing");
            })?;
            let stop = self.stop.lock().unwrap().clone();
            let installed = super::toolchain::install(&self.toolchain_dir(), &self.uv, &stop);
            *self.toolchain.lock().unwrap() = Some(self.probe_toolchain());
            installed?;
            return self.set(|s| s.enter("succeeded"));
        }
        // A named wheel file is compared by its bytes: a rebuilt wheel at the running version
        // is installed, the very wheel the machine runs is not.
        let running = |choice: &Option<Choice>, version: &str, sha256: &str| {
            choice.as_ref().is_none_or(|c| match c.file.is_empty() {
                true => c.version == version,
                false => c.sha256 == sha256,
            })
        };
        // A binary renamed over the launch path activates too, once it runs and is the release
        // the caller named, and its previous one is kept to roll back to.
        let binary = self.binary(request)?;
        let pair = !(running(&request.runtime, &from.runtime, &from.runtime_sha256)
            && running(&request.tensorfs, &from.tensorfs, &from.tensorfs_sha256));
        if !pair && binary.is_none() && request.gpu_memory_limit.is_none() && request.mode.is_none() {
            // Nothing to install: the machine already runs this pair and binary.
            return self.set(|s| {
                s.to = from.clone();
                s.enter("succeeded");
            });
        }
        let candidate = match pair {
            true => {
                self.set(|s| s.enter("preparing"))?;
                let sdk = self.paths.engine.join("sdk");
                fs::create_dir_all(&sdk)?;
                // On the first update this also created engine/sdk; persist that parent entry.
                platform::durable::sync_dir(&self.paths.engine)?;
                // Caller operation IDs are receipt identities, never filesystem paths. Every
                // attempt prepares a fresh immutable generation, a historical operation's retry too.
                let candidate = sdk.join(format!("candidate-{}", hex(&super::identity::random::<16>()?)));
                fs::create_dir(&candidate)?;
                Some(candidate)
            }
            false => None,
        };
        let prepared = (|| -> io::Result<_> {
            let mut to = match &candidate {
                Some(candidate) => self.prepare(request, candidate)?,
                None => from.clone(),
            };
            to.cozy = binary.as_ref().map_or_else(|| from.cozy.clone(), |b| b.version.clone());
            self.set(|s| s.to = to.clone())?;
            let activation = self.drain()?;
            self.set(|s| s.enter("installing"))?;
            if request.gpu_memory_limit.is_some() || request.mode.is_some() {
                write_machine_settings(&self.paths.config, request.gpu_memory_limit, request.mode)?;
            }
            Ok((to, activation))
        })();
        if let (Err(_), Some(candidate)) = (&prepared, &candidate) {
            // Never selected: nothing refers to it.
            let _ = fs::remove_dir_all(candidate);
        }
        let (to, _activation) = prepared?;
        let staged = binary.as_ref().and_then(|b| b.staged.as_ref());
        if let (Some(b), Some(_)) = (&binary, staged) {
            // Kept before the record names it: a rollback renames `.cozy-previous` back. Over a
            // binary `cozy update` placed, `.cozy-previous` already holds this image.
            if !swapped() {
                super::binary::keep(&b.launch, !self.dev())?;
            }
        }
        let pending = Pending {
            status: self.status.lock().unwrap().clone().unwrap_or_default(),
            sdk_before: previous_link(&self.paths.current_sdk_link())?,
            binary: binary.as_ref().map(|b| b.launch.clone()),
            dev: binary.as_ref().is_some_and(|b| b.dev),
        };
        let publication = (|| {
            self.record("pending.json", &pending)?;
            if let (Some(b), Some(staged)) = (&binary, staged) {
                super::binary::swap(&b.launch, staged)?;
            }
            if let Some(candidate) = &candidate {
                relink(&self.paths.current_sdk_link(), Some(candidate))?;
            }
            self.set(|s| s.enter("starting"))
        })();
        if let Err(error) = publication {
            // Admission is still closed. Do not leave a partial SDK/binary pair available to
            // newly accepted work, and do not overwrite a truthful rolled_back outcome.
            match rollback_pending(&self.paths, &format!("software publication failed: {error}")) {
                Ok(Recovered::Nothing) => {}
                Ok(_) => {
                    *self.status.lock().unwrap() = Some(latest(&self.paths, pending.status)?);
                }
                Err(rollback) => {
                    tracing::error!("update publication: {error}; rollback: {rollback}");
                    // The links cannot be trusted. Restart while admission remains closed;
                    // startup recovers before selecting software, or refuses this launch.
                    if let Some(lifecycle) = &self.lifecycle {
                        lifecycle.update_ended();
                    }
                    self.restart(REPLACE_EXIT, exit);
                }
            }
            return Err(error);
        }
        tracing::info!(target: crate::config::MACHINE, 
            "update {}: restarting on cozy {}, Runtime {} / TensorFS {}",
            request.operation, to.cozy, to.runtime, to.tensorfs
        );
        // Its end, for the ledger the restarted service opens: a run held for it keeps this machine (cl-1236).
        if let Some(lifecycle) = &self.lifecycle {
            lifecycle.update_ended();
        }
        self.restart(
            if binary.is_some() { super::binary::EXEC_EXIT } else { REPLACE_EXIT },
            exit,
        );
        Ok(())
    }

    /// The binary this update activates, with its release: the launch path's, when it is not this
    /// image. Refused before anything drains when it does not run, is not the release `cozy`
    /// names, or has no binary to roll back to (`rollback`).
    fn binary(&self, request: &Request) -> io::Result<Option<Binary>> {
        let coded = |code, message| io::Error::other(Coded { code, message });
        if let Some(choice) = &request.binary {
            return self.staged_binary(request, choice).map(Some);
        }
        let Some(launch) = super::binary::launch().filter(|l| l.swapped()) else {
            return match &request.cozy {
                Some(named) if named != VERSION => Err(coded(
                    "binary_mismatch",
                    format!("this machine runs cozy {VERSION} from its launch path, not {named}: `cozy machine update <machine> --engine {named}` fetches it"),
                )),
                _ => Ok(None),
            };
        };
        self.rollback(launch)?;
        let version = super::binary::version(&launch.path).map_err(|e| coded("binary_mismatch", e.to_string()))?;
        if let Some(named) = request.cozy.as_ref().filter(|named| **named != version) {
            return Err(coded("binary_mismatch", format!("{} is cozy {version}, not {named}", launch.path.display())));
        }
        Ok(Some(Binary { launch: launch.path.clone(), version, staged: None, dev: false }))
    }

    /// That the launch path, holding a binary `cozy update` did not place, has a binary to roll
    /// back to. With none, Linux keeps this image, which `/proc/self/exe` still reads.
    fn rollback(&self, launch: &super::binary::Launch) -> io::Result<()> {
        let previous = super::binary::previous(&launch.path);
        if previous.is_file() {
            return Ok(());
        }
        if !cfg!(target_os = "linux") {
            return Err(self.unrecoverable(launch));
        }
        super::binary::keep_running(&previous).map_err(|e| {
            let message = format!("cannot keep this cozy {VERSION} at {} to roll back to: {e}", previous.display());
            io::Error::other(Coded { code: "binary_unrecoverable", message })
        })
    }

    /// The refusal of every update where this image cannot be kept (off Linux, so never a
    /// rental): what becomes of this machine. It exits idle and its next use starts the file there.
    fn unrecoverable(&self, launch: &super::binary::Launch) -> io::Error {
        let (path, previous) = (launch.path.display(), super::binary::previous(&launch.path));
        let placed = super::binary::check(&launch.path);
        let said = match &placed {
            Ok(version) => format!("cozy {version}"),
            Err(why) => format!("cannot run here: {why}"),
        };
        let grace = self.lifecycle.as_ref().map_or(super::lifecycle::IDLE_GRACE_MS, |l| l.grace);
        let minutes = (grace / 60_000).max(1);
        let idle = match self.running().len() {
            0 => format!("after {minutes} minutes idle (`cozy machine ls` shows when)"),
            1 => format!("{minutes} minutes after its run in flight ends"),
            runs => format!("{minutes} minutes after its {runs} runs in flight end"),
        };
        let remedy = match &placed {
            Ok(_) => format!("It moves by itself: it exits {idle}, its next use starts that binary, and updates work again"),
            Err(_) => format!("Put a cozy that runs at that path (the installer does): it exits {idle}, and cannot start again until then"),
        };
        io::Error::other(Coded {
            code: "binary_unrecoverable",
            message: format!(
                "{path} ({said}) was replaced outside `cozy update` and {} is missing, so there is nothing to roll back to and this machine stays on cozy {VERSION}, taking no update. {remedy}",
                previous.display()
            ),
        })
    }

    /// A release the machine fetches, or a dev binary the caller staged, digest-checked; then
    /// refused before anything drains unless this machine runs it (`super::binary::check`) and it
    /// is the release named. With a binary `cozy update` already renamed over the launch path, that
    /// one activates when it is the release named, else the named one replaces it.
    fn staged_binary(&self, request: &Request, choice: &Choice) -> io::Result<Binary> {
        let coded = |code, message| io::Error::other(Coded { code, message });
        let launch = super::binary::launch()
            .ok_or_else(|| coded("binary_unsupported", "this machine was not started from a cozy binary".into()))?;
        if launch.swapped() {
            self.rollback(launch)?;
            let placed = super::binary::version(&launch.path).ok();
            let release = choice.file.is_empty() && choice.url.is_empty();
            if let Some(version) = placed.filter(|placed| release && *placed == choice.version) {
                return Ok(Binary { launch: launch.path.clone(), version, staged: None, dev: false });
            }
        }
        self.set(|s| s.enter("preparing"))?;
        let staged = self.resolve("cozy", choice)?;
        #[cfg(unix)]
        fs::set_permissions(&staged, std::os::unix::fs::PermissionsExt::from_mode(0o755))?;
        let version = super::binary::check(&staged).map_err(|why| coded("binary_incompatible", why))?;
        let named = request.cozy.as_ref().or((!choice.version.is_empty()).then_some(&choice.version));
        if let Some(named) = named.filter(|named| **named != version) {
            return Err(coded("binary_mismatch", format!("the binary is cozy {version}, not {named}")));
        }
        Ok(Binary { launch: launch.path.clone(), version, staged: Some(staged), dev: choice.version.is_empty() })
    }

    /// Whether this machine runs a dev binary: one a committed dev update activated.
    pub(crate) fn dev(&self) -> bool {
        self.paths.engine.join(DEV).exists()
    }

    /// Holds new runs behind it (accepted, queued) and waits for the runs in flight to end, naming
    /// them: one halted for good is its user's to cancel (`cozy run cancel` ends it at once), never
    /// ended for the update (design stalls.md). Then it closes admission and waits for the submits
    /// in flight to land. A cancel of the update ends it (Interrupted).
    fn drain(&self) -> io::Result<Option<super::lifecycle::Activation>> {
        let activation = self.lifecycle.as_ref().map(|l| l.hold()).transpose()
            .map_err(|refused| io::Error::other(refused.to_string()))?;
        let admitted = || self.lifecycle.as_ref().map_or(0, |l| l.admitted());
        let (mut seen, mut total, mut closed) = (None, 0, false);
        loop {
            // A run ending, an admission letting go (`Lifecycle::on_change`) or a cancel moves it.
            let activity = self.engine.activity_epoch();
            let running = self.running();
            if running.is_empty() && !closed {
                activation.iter().for_each(super::lifecycle::Activation::close);
                closed = true;
            }
            if closed && admitted() == 0 {
                break;
            }
            if seen.as_ref() != Some(&running) {
                total = total.max(running.len() as u32);
                let left = running.len() as u32;
                self.set(|s| {
                    s.state = "waiting_activation".into();
                    s.waiting_on = running.clone();
                    s.history.push(Step {
                        state: "waiting_activation".into(),
                        at_ms: super::lifecycle::now_ms(),
                        total,
                        completed: total.saturating_sub(left),
                        waiting_for: running.clone(),
                    });
                })?;
                seen = Some(running);
            }
            if self.status.lock().unwrap().as_ref().is_some_and(Status::terminal) {
                return Err(io::Error::new(io::ErrorKind::Interrupted, "the update was canceled"));
            }
            self.engine.wait_activity(activity, None);
        }
        // It waits for nothing more: its caller says so.
        self.set(|s| {
            s.waiting_on.clear();
            s.history.push(Step { state: "activating".into(), at_ms: super::lifecycle::now_ms(), ..Default::default() });
        })?;
        Ok(activation)
    }

    /// Stages and verifies the pair in `candidate`: what the update's `to` names.
    fn prepare(&self, request: &Request, candidate: &Path) -> io::Result<Pair> {
        let tensorfs = request.tensorfs.as_ref().map(|choice| self.resolve("tensorfs", choice)).transpose()?;
        let runtime = match (&request.runtime, existing_wheel(&self.paths.sdk(), "cozy_runtime"), &tensorfs) {
            (Some(choice), ..) => self.resolve("cozy_runtime", choice)?,
            (None, Ok(installed), _) => installed,
            (None, Err(_), Some(tensorfs)) => self.runtime_for(tensorfs)?,
            (None, Err(error), None) => return Err(error),
        };
        let runtime = stage(candidate, &runtime, "cozy_runtime")?;
        // A file the caller sent is a development build; a numbered prerelease it named (`url`) is a
        // release like any other, and a package's floor on it is met as ever. The Runtime kept
        // (a TensorFS named alone) stays what it was.
        let development = match &request.runtime {
            Some(file) if !file.file.is_empty() && file.url.is_empty() => build(&runtime, &file.sha256)?,
            Some(_) => String::new(),
            None => development_runtime(&self.paths.sdk()),
        };
        if !development.is_empty() {
            fs::write(candidate.join(RUNTIME_BUILD), development)?;
        }
        match tensorfs {
            None if request.runtime.is_some() => self.pair(candidate, &runtime)?,
            tensorfs => {
                let tensorfs = match tensorfs {
                    Some(tensorfs) => tensorfs,
                    None => existing_wheel(&self.paths.sdk(), "tensorfs")?,
                };
                let tensorfs = stage(candidate, &tensorfs, "tensorfs")?;
                if let Err(reason) = self.compile(&[runtime, tensorfs])? {
                    let names: Vec<String> = wheels(candidate).into_iter().map(|(d, v, _)| format!("{d} {v}")).collect();
                    return Err(invalid(&format!("{} do not install together: {reason}; name ones that do with --runtime <version> and --tensorfs <version>", names.join(" and "))));
                }
            }
        }
        platform::durable::sync_dir(candidate)?;
        identified(candidate)
    }

    /// A Runtime named alone keeps the machine's TensorFS when the two resolve together, else takes
    /// the TensorFS uv resolves for the Runtime over the index, fetched from PyPI held to its digest.
    /// One that resolves none names `--tensorfs`.
    fn pair(&self, candidate: &Path, runtime: &Path) -> io::Result<()> {
        if let Ok(current) = existing_wheel(&self.paths.sdk(), "tensorfs") {
            if admits(runtime, &current) && self.compile(&[runtime.to_owned(), current.clone()])?.is_ok() {
                return stage(candidate, &current, "tensorfs").map(drop);
            }
        }
        let name = runtime.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        let unresolved = |why: String| {
            io::Error::other(Coded {
                code: "tensorfs_unresolved",
                message: format!("{name} resolves no TensorFS over the index ({why}); name one with --tensorfs <version>"),
            })
        };
        let resolved = self.compile(&[runtime.to_owned()])?.map_err(unresolved)?;
        let version = resolved
            .lines()
            .find_map(|line| line.trim().strip_prefix("tensorfs=="))
            .ok_or_else(|| unresolved("it requires none".into()))?;
        let choice = Choice { version: version.into(), ..Default::default() };
        stage(candidate, &self.resolve("tensorfs", &choice)?, "tensorfs").map(drop)
    }

    /// A TensorFS named alone on a machine with no Runtime takes the newest Runtime uv resolves
    /// for it over the index, fetched from PyPI held to its digest. One that resolves none names
    /// `--runtime`.
    fn runtime_for(&self, tensorfs: &Path) -> io::Result<PathBuf> {
        let name = tensorfs.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        let unresolved = |why: String| {
            io::Error::other(Coded {
                code: "runtime_unresolved",
                message: format!("no Runtime is installed and {name} resolves none over the index ({why}); name one with --runtime <version>"),
            })
        };
        let resolved = self.compile_input(&format!("cozy-runtime\n{}\n", tensorfs.display()))?.map_err(unresolved)?;
        let version = resolved
            .lines()
            .find_map(|line| line.trim().strip_prefix("cozy-runtime=="))
            .ok_or_else(|| unresolved("it resolves none".into()))?;
        self.resolve("cozy_runtime", &Choice { version: version.into(), ..Default::default() })
    }

    /// Resolves `wheels` as a package environment installs them (uv, over the index): the pinned
    /// requirements, or uv's reason they do not resolve. The machine never selects a pair its
    /// environments would set aside for a release's locked Runtime.
    fn compile(&self, wheels: &[PathBuf]) -> io::Result<Result<String, String>> {
        self.compile_input(&wheels.iter().map(|p| p.display().to_string() + "\n").collect::<String>())
    }

    /// [`compile_sdk`] of requirement lines for the executors' Python.
    fn compile_input(&self, input: &str) -> io::Result<Result<String, String>> {
        let stop = self.stop.lock().unwrap().clone();
        compile_sdk(&self.uv, &self.python, input, &stop, false)
    }

    /// A {file, sha256} at a URL or staged, or a release {version} the machine fetches: a wheel
    /// from PyPI, `cozy` from its GitHub release, each held to the digest its source publishes.
    fn resolve(&self, distribution: &str, choice: &Choice) -> io::Result<PathBuf> {
        if !choice.url.is_empty() {
            let machine = self.machine.as_ref().ok_or_else(|| invalid("this machine fetches nothing"))?;
            let stop = self.stop.lock().unwrap().clone();
            let downloads = self.paths.update("downloads");
            return super::pypi::wheel_at(&choice.url, &choice.sha256, &choice.file, &downloads, machine, crate::origin::priority::SOFTWARE, &stop);
        }
        if !choice.file.is_empty() {
            let path = self
                .paths
                .update(&format!("staged/{}/{}", choice.sha256, choice.file));
            if choice.file.contains('/')
                || !path.is_file()
                || hex(&Sha256::digest(fs::read(&path)?)) != choice.sha256
            {
                return Err(invalid(&format!(
                    "{} was not staged with digest {}",
                    choice.file, choice.sha256
                )));
            }
            return Ok(path);
        }
        if choice.version.is_empty() {
            return Err(invalid("a pair member names a staged file or a version"));
        }
        let machine = self.machine.as_ref().ok_or_else(|| invalid("this machine fetches no releases"))?;
        let stop = self.stop.lock().unwrap().clone();
        let downloads = self.paths.update("downloads");
        match distribution {
            "cozy" => super::release::cozy(&choice.version, &downloads, machine, &stop),
            _ => super::pypi::wheel(distribution, &choice.version, &self.uv, &self.python, &downloads, machine, &stop),
        }
    }
}

/// Resolves SDK requirements for the executors' `python` over uv's configured index, read afresh (`--no-cache`). A
/// release it doesn't list yet (minutes old: PyPI's CDN lags an upload) is waited for by uv's index rule
/// (`platform::tools::uv_listed`, on `Backoff::published`), each wait said in the log.
pub(crate) fn compile_sdk(uv: &super::uv::Uv, python: &str, input: &str, stop: &Stop, wheel_plan: bool) -> io::Result<Result<String, String>> {
    let mut backoff = tensorfs::fetch::Backoff::published();
    let compiled = platform::tools::uv_listed(
        |_| match compile_once(uv, python, input, stop, wheel_plan) {
            Ok(Ok(plan)) => Ok(plan),
            Ok(Err(why)) => Err(Ok(why)),
            Err(e) => Err(Err(e)),
        },
        |failed: &Result<String, io::Error>| failed.as_ref().ok().map(String::as_str),
        || match backoff.again("the index lists no release that meets it yet", false, None) {
            Some((pause, line)) => {
                tracing::info!("resolving {}: {line}", input.trim().replace('\n', ", "));
                stop.sleep(pause)
            }
            None => false,
        },
    );
    match compiled {
        Ok(plan) => Ok(Ok(plan)),
        Err(Ok(why)) => Ok(Err(why)),
        Err(Err(e)) => Err(e),
    }
}

fn compile_once(uv: &super::uv::Uv, python: &str, input: &str, stop: &Stop, wheel_plan: bool) -> io::Result<Result<String, String>> {
    let mut command = uv.command()?;
    command.args(["pip", "compile"]);
    if wheel_plan { command.args(["--format", "pylock.toml", "--only-binary", ":all:"]); }
    let mut child = platform::process::own_group(&mut command)
        .args(["--quiet", "--no-config", "--no-cache", "--no-header", "--no-annotate", "--python", python, "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    // uv's own exit says why, should it stop before reading the input.
    let _ = child.stdin.take().expect("piped stdin").write_all(input.as_bytes());
    let (stdout, stderr) = (child.stdout.take().expect("piped stdout"), child.stderr.take().expect("piped stderr"));
    let (ended, out, reason) = std::thread::scope(|scope| {
        let drain = |mut pipe: Box<dyn Read + Send>| {
            scope.spawn(move || {
                let mut text = String::new();
                let _ = pipe.read_to_string(&mut text);
                text
            })
        };
        let (out, reason) = (drain(Box::new(stdout)), drain(Box::new(stderr)));
        let ended = crate::process::supervise_progressing(&mut child, Some(stop));
        (ended, out.join().unwrap_or_default(), reason.join().unwrap_or_default())
    });
    match ended.map_err(|e| io::Error::new(e.kind(), format!("resolving with uv: {e}")))? {
        Supervised::Exited(status) if status.success() => Ok(Ok(out)),
        Supervised::Canceled => Err(io::Error::new(io::ErrorKind::Interrupted, "SDK resolution was canceled")),
        Supervised::Exited(_) => {
            let reason: Vec<&str> = reason.split_whitespace().filter(|w| !matches!(*w, "×" | "╰─▶")).collect();
            Ok(Err(reason.join(" ").trim_end_matches('.').to_owned()))
        }
    }
}
/// Copies a verified `distribution` wheel into `candidate`, durably: where it is now. The copy is
/// written and flushed through its own handle, since a wheel from the store is read-only (a copy
/// keeps that) and Windows flushes only through a writable handle.
fn stage(candidate: &Path, wheel: &Path, distribution: &str) -> io::Result<PathBuf> {
    let name = wheel.file_name().ok_or_else(|| invalid("wheel name"))?;
    verify_wheel(wheel, distribution)?;
    let prepared = candidate.join(name);
    let mut staged = fs::File::create(&prepared)?;
    io::copy(&mut fs::File::open(wheel)?, &mut staged)?;
    staged.sync_all()?;
    Ok(prepared)
}

fn existing_wheel(dir: &Path, distribution: &str) -> io::Result<PathBuf> {
    wheels(dir)
        .into_iter()
        .find(|(d, _, path)| d == distribution && path.is_file())
        .map(|(_, _, path)| path)
        .ok_or_else(|| invalid(&format!("no installed {distribution} wheel")))
}

/// Checks the wheel's METADATA names the distribution and version its file name does. A
/// `engine` a Runtime wheel still bundles is never this machine's: its binary moves only with the
/// `cozy` release.
fn verify_wheel(path: &Path, distribution: &str) -> io::Result<()> {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default();
    let (wheel_distribution, version) =
        wheel_name(name).ok_or_else(|| invalid("not a Runtime or TensorFS wheel"))?;
    if wheel_distribution != distribution {
        return Err(invalid(&format!("{name} is not a {distribution} wheel")));
    }
    let mut archive = zip::ZipArchive::new(fs::File::open(path)?).map_err(io::Error::other)?;
    let metadata = format!("{distribution}-{version}.dist-info/METADATA");
    let mut text = String::new();
    archive
        .by_name(&metadata)
        .map_err(|_| invalid(&format!("{name} has no {metadata}")))?
        .read_to_string(&mut text)?;
    let field = |key: &str| {
        text.lines()
            .find_map(|l| l.strip_prefix(key))
            .map(str::trim)
            .unwrap_or_default()
            .to_owned()
    };
    if field("Name:").to_lowercase().replace(['-', '.'], "_") != distribution
        || field("Version:") != version
    {
        return Err(invalid(&format!(
            "{name} METADATA names another distribution or version"
        )));
    }
    Ok(())
}

/// The development Runtime of the selected pair in `wheels`; empty for a release.
pub(crate) fn development_runtime(wheels: &Path) -> String {
    fs::read_to_string(wheels.join(RUNTIME_BUILD)).unwrap_or_default()
}

/// A development Runtime wheel's version and build: the source commit it embeds, else its
/// bytes' digest.
fn build(path: &Path, sha256: &str) -> io::Result<String> {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    let (_, version) = wheel_name(name).ok_or_else(|| invalid("not a Runtime wheel"))?;
    let mut archive = zip::ZipArchive::new(fs::File::open(path)?).map_err(io::Error::other)?;
    let mut provenance = String::new();
    if let Ok(mut file) = archive.by_name("cozy_runtime/_build_provenance.py") {
        file.read_to_string(&mut provenance)?;
    }
    let commit = provenance.lines().find_map(|l| l.strip_prefix("COMMIT = ")).map(|c| c.trim().trim_matches('"'));
    let id = commit.filter(|c| c.len() >= 8 && c.chars().all(|c| c.is_ascii_hexdigit())).unwrap_or(sha256);
    Ok(format!("{version}+{}", &id[..8]))
}

/// `cozy_runtime-0.18.102-cp312-…whl` → ("cozy_runtime", "0.18.102").
/// Whether the Runtime wheel `runtime`'s own requirement on TensorFS admits the TensorFS wheel `tensorfs`. One it refuses
/// isn't asked of the index, which would wait minutes for a release it doesn't list yet (cl-952: 0.45.0's TensorFS under
/// Runtime 0.45.2 waited 8 minutes). Unread: asked.
fn admits(runtime: &Path, tensorfs: &Path) -> bool {
    let read = || -> Option<bool> {
        let (_, version) = wheel_name(tensorfs.file_name()?.to_str()?)?;
        let (distribution, release) = wheel_name(runtime.file_name()?.to_str()?)?;
        let mut archive = zip::ZipArchive::new(fs::File::open(runtime).ok()?).ok()?;
        let mut metadata = String::new();
        archive.by_name(&format!("{distribution}-{release}.dist-info/METADATA")).ok()?.read_to_string(&mut metadata).ok()?;
        let requires = metadata.lines().filter_map(|line| line.strip_prefix("Requires-Dist:").map(str::trim));
        Some(api::release::required(requires, "tensorfs")?.contains(&version.parse().ok()?))
    };
    read().unwrap_or(true)
}

fn wheel_name(file: &str) -> Option<(String, String)> {
    let stem = file.strip_suffix(".whl")?;
    let mut parts = stem.split('-');
    let (distribution, version) = (parts.next()?.to_lowercase(), parts.next()?.to_owned());
    matches!(distribution.as_str(), "cozy_runtime" | "tensorfs").then_some((distribution, version))
}

fn wheels(dir: &Path) -> Vec<(String, String, PathBuf)> {
    let mut found: Vec<_> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().into_string().ok()?;
            let (d, v) = wheel_name(&name)?;
            Some((d, v, e.path()))
        })
        .collect();
    found.sort();
    found
}

pub(crate) fn pair_in(dir: &Path) -> Pair {
    let mut pair = Pair::default();
    for (distribution, version, _) in wheels(dir) {
        match distribution.as_str() {
            "cozy_runtime" => pair.runtime = version,
            _ => pair.tensorfs = version,
        }
    }
    pair
}

/// The pair with each wheel's content digest: what an update compares and reports.
fn identified(dir: &Path) -> io::Result<Pair> {
    let mut pair = pair_in(dir);
    for (distribution, _, path) in wheels(dir) {
        let mut hash = tensorfs::sha256::Sha256::new();
        io::copy(&mut fs::File::open(path)?, &mut hash)?;
        let digest = hex(&hash.finish());
        match distribution.as_str() {
            "cozy_runtime" => pair.runtime_sha256 = digest,
            _ => pair.tensorfs_sha256 = digest,
        }
    }
    Ok(pair)
}

fn previous_link(link: &Path) -> io::Result<Option<PathBuf>> {
    match fs::read_link(link) {
        Ok(target) => Ok(Some(target)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

/// Points `link` at `target` atomically, or removes it. Windows renames nothing over a directory
/// link, so there the old link goes first; a crash between leaves no link, and the pending
/// activation's recovery links it again.
pub(crate) fn relink(link: &Path, target: Option<&Path>) -> io::Result<()> {
    let Some(target) = target else {
        return match unlink(link) {
            Ok(()) => Ok(platform::durable::sync_dir(link.parent().expect("link has a parent"))?),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e),
        };
    };
    let dir = link
        .parent()
        .ok_or_else(|| invalid("a link needs a directory"))?;
    fs::create_dir_all(dir)?;
    // The first activation creates the link's directory. Its entry must survive with the link.
    platform::durable::sync_dir(dir.parent().ok_or_else(|| invalid("a link directory needs a parent"))?)?;
    let temp = dir.join(format!(".link-{}", hex(&super::identity::random::<8>()?)));
    platform::durable::symlink(target, &temp)?;
    #[cfg(windows)]
    match unlink(link) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
        _ => {}
    }
    fs::rename(&temp, link)?;
    Ok(platform::durable::sync_dir(dir)?)
}

/// Removes the link itself, never its target: a Windows directory link is a directory entry.
fn unlink(link: &Path) -> io::Result<()> {
    #[cfg(windows)]
    if std::os::windows::fs::FileTypeExt::is_symlink_dir(&fs::symlink_metadata(link)?.file_type()) {
        return fs::remove_dir(link);
    }
    fs::remove_file(link)
}

/// Commit requested machine settings together, preserving other fields/comments. A config
/// that the ordinary loader would refuse is never written. Zero removes the development cap.
fn write_machine_settings(path: &Path, limit: Option<u64>, mode: Option<api::config::MachineMode>) -> io::Result<()> {
    let text = match fs::read_to_string(path) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => String::new(),
        read => read?,
    };
    let shown = path.display().to_string();
    let mut doc: toml_edit::DocumentMut = text.parse().map_err(|e| invalid(&format!("{shown}: {e}")))?;
    if !doc.get("machine").is_some_and(toml_edit::Item::is_table) {
        doc["machine"] = toml_edit::table();
    }
    if let Some(limit) = limit {
        match limit {
            0 => drop(doc["machine"].as_table_mut().and_then(|t| t.remove("gpu_memory_limit"))),
            bytes => doc["machine"]["gpu_memory_limit"] = toml_edit::value(bytes as i64),
        }
    }
    if let Some(mode) = mode {
        doc["machine"]["mode"] = toml_edit::value(mode.name());
    }
    let text = doc.to_string();
    api::config::Config::parse(&text, &shown).map_err(|e| invalid(&e.message))?;
    fs::create_dir_all(path.parent().unwrap_or(Path::new(".")))?;
    platform::durable::replace(path, text.as_bytes(), 0o600).map_err(io::Error::other)
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Option<T> {
    serde_json::from_slice(&fs::read(path).ok()?).ok()
}

fn write_json<T: Serialize>(path: &Path, value: &T) -> io::Result<()> {
    super::identity::write_atomic(path, &serde_json::to_vec(value)?, 0o600)
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn invalid(detail: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, detail.to_owned())
}

fn server(error: io::Error) -> (u16, String) {
    (500, error.to_string())
}

/// Refuses Python wheel (`runtime`/`tensorfs`) and PyTorch (`torch`) update requests when
/// `COZY_STRASSEN_ONLY=1` is active so zero-Python Strassen pods never silently ignore them and
/// never invoke `uv`.
fn refuse_python_update_if_strassen_only(
    request: &Request,
    strassen_only: Result<bool, crate::native_executor::NativeRefusal>,
) -> Result<(), (u16, String)> {
    match strassen_only {
        Err(refusal) => Err((500, refusal.to_string())),
        Ok(false) => Ok(()),
        Ok(true) => {
            let mut blocked = Vec::new();
            if request.runtime.is_some() {
                blocked.push("runtime");
            }
            if request.tensorfs.is_some() {
                blocked.push("tensorfs");
            }
            if request.torch.is_some() {
                blocked.push("torch");
            }
            if blocked.is_empty() {
                return Ok(());
            }
            Err((
                409,
                format!(
                    "strassen_only_python_update_refused: COZY_STRASSEN_ONLY=1 forbids Python wheel/PyTorch updates ({}); \
                     only native engine (`cozy`) and machine setting updates are permitted on zero-Python Strassen pods",
                    blocked.join(", ")
                ),
            ))
        }
    }
}

/// Refuses staging Python wheel files (`cozy_runtime` / `tensorfs`) when `COZY_STRASSEN_ONLY=1`
/// is active; staging the native `cozy` binary remains permitted.
fn refuse_python_stage_if_strassen_only(
    file: &str,
    strassen_only: Result<bool, crate::native_executor::NativeRefusal>,
) -> Result<(), (u16, String)> {
    if file == BINARY {
        return Ok(());
    }
    match strassen_only {
        Err(refusal) => Err((500, refusal.to_string())),
        Ok(false) => Ok(()),
        Ok(true) => Err((
            409,
            format!(
                "strassen_only_python_update_refused: COZY_STRASSEN_ONLY=1 forbids staging Python wheel `{file}` \
                 on zero-Python Strassen pods; only the native `{BINARY}` binary may be staged"
            ),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_request() -> Request {
        Request {
            operation: "op-test-1".into(),
            pin: None,
            runtime: None,
            tensorfs: None,
            cozy: None,
            gpu_memory_limit: None,
            mode: None,
            binary: None,
            toolchain: false,
            torch: None,
            notes: vec![],
        }
    }

    #[test]
    fn strassen_only_refuses_python_wheels_and_torch_loudly() {
        let choice = || Choice {
            version: "0.49.0".into(),
            ..Default::default()
        };

        // `runtime` wheel update refused loudly.
        let mut req_runtime = empty_request();
        req_runtime.runtime = Some(choice());
        let (code, msg) = refuse_python_update_if_strassen_only(&req_runtime, Ok(true)).unwrap_err();
        assert_eq!(code, 409);
        assert!(msg.contains("strassen_only_python_update_refused"));
        assert!(msg.contains("runtime"));

        // `tensorfs` wheel update refused loudly.
        let mut req_tensorfs = empty_request();
        req_tensorfs.tensorfs = Some(choice());
        let (code, msg) = refuse_python_update_if_strassen_only(&req_tensorfs, Ok(true)).unwrap_err();
        assert_eq!(code, 409);
        assert!(msg.contains("tensorfs"));

        // `torch` update refused loudly.
        let mut req_torch = empty_request();
        req_torch.torch = Some("2.15.0".into());
        let (code, msg) = refuse_python_update_if_strassen_only(&req_torch, Ok(true)).unwrap_err();
        assert_eq!(code, 409);
        assert!(msg.contains("torch"));

        // Mixed `binary` + `runtime` update MUST refuse loudly (never silently drop `runtime`).
        let mut req_mixed = empty_request();
        req_mixed.binary = Some(Choice {
            version: "0.29.0".into(),
            ..Default::default()
        });
        req_mixed.runtime = Some(choice());
        req_mixed.tensorfs = Some(choice());
        let (code, msg) = refuse_python_update_if_strassen_only(&req_mixed, Ok(true)).unwrap_err();
        assert_eq!(code, 409);
        assert!(msg.contains("runtime, tensorfs"));

        // Native `cozy` binary-only update and machine settings updates are permitted.
        let mut req_binary = empty_request();
        req_binary.binary = Some(Choice {
            version: "0.29.0".into(),
            ..Default::default()
        });
        assert!(refuse_python_update_if_strassen_only(&req_binary, Ok(true)).is_ok());

        let mut req_settings = empty_request();
        req_settings.gpu_memory_limit = Some(0);
        assert!(refuse_python_update_if_strassen_only(&req_settings, Ok(true)).is_ok());

        // When `COZY_STRASSEN_ONLY` is false, Python wheel and PyTorch updates remain permitted.
        assert!(refuse_python_update_if_strassen_only(&req_mixed, Ok(false)).is_ok());
        assert!(refuse_python_update_if_strassen_only(&req_torch, Ok(false)).is_ok());

        // Invalid `COZY_STRASSEN_ONLY` env fails loudly rather than silently permitting Python updates.
        let invalid_env = Err(crate::native_executor::NativeRefusal {
            code: "native_executor_config_invalid",
            detail: "bad bool".into(),
        });
        let (code, msg) = refuse_python_update_if_strassen_only(&req_runtime, invalid_env).unwrap_err();
        assert_eq!(code, 500);
        assert!(msg.contains("native_executor_config_invalid"));
    }

    #[test]
    fn strassen_only_refuses_staging_python_wheels_but_allows_cozy_binary() {
        let (code, msg) = refuse_python_stage_if_strassen_only(
            "cozy_runtime-0.49.0-cp312-cp312-manylinux_2_28_x86_64.whl",
            Ok(true),
        )
        .unwrap_err();
        assert_eq!(code, 409);
        assert!(msg.contains("strassen_only_python_update_refused"));

        let (code, _) = refuse_python_stage_if_strassen_only(
            "tensorfs-0.29.0-cp312-cp312-manylinux_2_28_x86_64.whl",
            Ok(true),
        )
        .unwrap_err();
        assert_eq!(code, 409);

        assert!(refuse_python_stage_if_strassen_only(BINARY, Ok(true)).is_ok());
        assert!(refuse_python_stage_if_strassen_only(
            "cozy_runtime-0.49.0-cp312-cp312-manylinux_2_28_x86_64.whl",
            Ok(false)
        )
        .is_ok());
    }
}
