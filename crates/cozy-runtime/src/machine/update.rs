//! A software update, as `Run kind: update` on `cozy.machine.v1`: stage and verify a `cozy`
//! binary, Strassen runtime binary/bundle, source build, or machine settings, wait for measured
//! idleness, then activate in place (or restart the service on it). A `cozy` binary renamed over
//! the launch path (`cozy update`) activates with any update: the parent execs it
//! (`super::binary`). The previous binary and Strassen files stay; a candidate that never proves
//! readiness is rolled back by the parent. Boot id, leaf, journal and outputs are kept. A cancel
//! ends an update that has not begun activating (`canceled`).
mod source;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering as AtomicOrdering},
        Arc, Mutex,
    },
};
use crate::{origin::Machine, stop::Stop};
// This binary's release, which an update's `from` and `to` name as `cozy`.
use ::api::version;

/// The service's exit status asking its parent to start the service again on the new binary/settings.
pub(crate) const REPLACE_EXIT: i32 = 75;
/// A dev binary's: a debug build with its debug info.
const MAX_BINARY_BYTES: u64 = 2 << 30;
/// A dev binary's file name where it is staged.
pub(crate) const BINARY: &str = if cfg!(windows) { "cozy.exe" } else { "cozy" };

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Pair {
    /// The `cozy` binary's release, in an update's from/to only.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub cozy: String,
    /// Active Strassen runtime binary/bundle digest (hex sha256), in an update's from/to.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub strassen_sha256: String,
}

/// Exact outputs of an owner-authorized compile, durable across Engine activation.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct BuildReceipt {
    pub source_sha256: String,
    #[serde(default)]
    pub previous_engine_sha256: String,
    #[serde(default)]
    pub previous_executor_sha256: String,
    pub engine_sha256: String,
    pub executor_sha256: String,
    pub compile_ms: u64,
    pub reused: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct Status {
    pub operation: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub build: Option<BuildReceipt>,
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
    /// While `waiting_activation`: the runs in flight it waits for, by their callers' ids
    /// (or opaque `"sealed:<n>"` placeholders for projects' runs).
    #[serde(default, skip_serializing_if = "Vec::is_empty", deserialize_with = "undigested")]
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
    /// A `waiting_activation` step's runs in flight, by their callers' ids
    /// (or opaque `"sealed:<n>"` placeholders for projects' runs).
    #[serde(default, skip_serializing_if = "Vec::is_empty", deserialize_with = "undigested")]
    pub waiting_for: Vec<String>,
}

/// Ids of runs as an earlier build recorded them, each project's run (`p:<sha256>`) as its placeholder.
fn undigested<'de, D: serde::Deserializer<'de>>(ids: D) -> Result<Vec<String>, D::Error> {
    let ids = Vec::<String>::deserialize(ids)?;
    Ok(ids.into_iter().enumerate().map(|(n, id)| if id.starts_with("p:") { format!("sealed:{}", n + 1) } else { id }).collect())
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

/// What an update installs of one component: a release `version`/tag the machine fetches, a dev
/// build the caller staged (`file`, `sha256`), or a `file` at an https `url` the machine fetches,
/// held to `sha256`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct Choice {
    /// Internal only. An in-flight dev build exclusively owns its Cargo target.
    #[serde(skip)]
    pub(crate) from_workspace: bool,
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
    /// staged dev build.
    #[serde(default)]
    pub binary: Option<Choice>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<(::api::machine::DevTarget, Choice)>,
    /// Strassen sidecars (`cozy machine update --strassen`): a staged binary / `.tar.gz` / `.zip`
    /// bundle.
    #[serde(default)]
    pub strassen: Option<Choice>,
    /// Its caller chose this software: this machine's next start doesn't replace it with the RC's newest.
    #[serde(default)]
    pub by_hand: bool,
    /// What its caller noted of the ask, for its outcome (`Status::notes`).
    #[serde(default)]
    pub notes: Vec<String>,
}

impl Request {
    /// Whether it changes the machine's software or settings.
    fn software(&self) -> bool {
        self.cozy.is_some()
            || self.binary.is_some()
            || self.source.is_some()
            || self.strassen.is_some()
            || self.gpu_memory_limit.is_some()
            || self.mode.is_some()
    }
}

/// An update waiting for the one in progress, with its status.
#[derive(Clone, Serialize, Deserialize)]
struct Queued {
    request: Request,
    status: Status,
}

/// One Strassen file backed up before an atomic swap, so rollback can restore or remove it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct StrassenBackup {
    target: PathBuf,
    /// Backup path beside `target` (`.<name>-previous`) when `target` existed before;
    /// `None` when `target` was newly created (rollback deletes `target`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    previous: Option<PathBuf>,
}

/// Strassen rollback record persisted inside `pending.json` for combined `--engine` + `--strassen` updates.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct StrassenPending {
    backups: Vec<StrassenBackup>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    sha256_before: Option<String>,
}

/// The activation in flight: what a rollback restores.
#[derive(Serialize, Deserialize)]
struct Pending {
    status: Status,
    /// A binary activation's launch path, whose `.cozy-previous` a rollback renames back.
    #[serde(default)]
    binary: Option<PathBuf>,
    /// The activated binary arrived by a dev update.
    #[serde(default)]
    dev: bool,
    /// The activated binary arrived via an explicit staged `--engine` update (protects manual
    /// developer hot-swaps from being overwritten by RC-dev boot auto-updates).
    #[serde(default)]
    manual_engine: bool,
    /// An explicit `--strassen` payload was swapped alongside this update (distinct from
    /// automatic pinned kernel co-swaps so a clean release `--engine` update still clears
    /// manual override markers on commit).
    #[serde(default)]
    manual_strassen: bool,
    /// Strassen / pinned kernel files swapped alongside a restarting update, restored on rollback.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    strassen: Option<StrassenPending>,
}

/// The binary an update activates: its launch path, its release, and the dev file placed there
/// at activation (`--engine`), none when `cozy update` already placed a release.
struct Binary {
    launch: PathBuf,
    version: String,
    /// The binary to put at the launch path; None when `cozy update` already renamed it there.
    staged: Option<PathBuf>,
    /// A dev build, not a release.
    dev: bool,
    /// The caller staged or chose it: this machine's next start doesn't replace it with the RC's newest.
    by_hand: bool,
}

/// In the engine directory while a committed dev binary runs.
const DEV: &str = "binary-dev";

/// What the stable parent does after recovering or rolling back an activation.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Recovered {
    /// There was none.
    Nothing,
    /// The previous binary (and Strassen files) were restored; this image starts its service.
    Restored,
    /// The binary at this launch path is not this image's and was selected: exec it.
    Exec(PathBuf),
}

/// Where the machine keeps its software: everything under its own engine directory.
#[derive(Clone)]
pub(crate) struct Paths {
    engine: PathBuf,
    /// The machine's `config.toml`, which its one load reads at start.
    pub(crate) config: PathBuf,
    /// Optional explicit destination directories for Strassen executables and shared libraries
    /// (used in unit tests; production derives from `binary::launch()` / `current_exe()`).
    strassen_bin: Option<PathBuf>,
    strassen_lib: Option<PathBuf>,
    /// This machine runs only the program it was started as (`--fixed-build`), whatever its folders say.
    fixed: bool,
}
impl Paths {
    pub(crate) fn new(engine: &Path, root: &Path) -> Self {
        let cozy_home = std::env::home_dir()
            .map(|u| platform::paths::Home::under(&u))
            .unwrap_or_else(|| platform::paths::Home::under(root));
        Self::new_in_home(engine, &cozy_home)
    }

    pub(crate) fn new_in_home(engine: &Path, home: &platform::paths::Home) -> Self {
        Self {
            engine: engine.into(),
            config: home.config(),
            strassen_bin: None,
            strassen_lib: None,
            fixed: false,
        }
    }
    pub(crate) fn fixed(self, fixed: bool) -> Self {
        Self { fixed, ..self }
    }
    #[cfg(test)]
    pub(crate) fn with_strassen_dirs(mut self, bin: PathBuf, lib: PathBuf) -> Self {
        self.strassen_bin = Some(bin);
        self.strassen_lib = Some(lib);
        self
    }
    pub(super) fn is_fixed(&self) -> bool {
        self.fixed
    }
    pub(crate) fn update(&self, name: &str) -> PathBuf {
        self.engine.join("update").join(name)
    }
    pub(super) fn strassen_bin_dir(&self) -> Option<PathBuf> {
        if let Some(dir) = &self.strassen_bin {
            return Some(dir.clone());
        }
        super::binary::launch()
            .and_then(|l| l.path.parent().map(Path::to_path_buf))
            .or_else(|| std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)))
    }
    pub(super) fn strassen_lib_dir(&self) -> Option<PathBuf> {
        if let Some(dir) = &self.strassen_lib {
            return Some(dir.clone());
        }
        let bin_dir = self.strassen_bin_dir()?;
        #[cfg(unix)]
        {
            let split = bin_dir.join("../lib/cozy/strassen");
            let flat = bin_dir.join("../lib");
            let has_strassen_lib = |dir: &Path| {
                dir.join("libvarena.so").is_file()
                    || dir.join("libvarena.dylib").is_file()
                    || dir.join(platform::release::STRASSEN_APPLE_METALLIB).is_file()
            };
            if split.is_dir() && (has_strassen_lib(&split) || !has_strassen_lib(&flat)) {
                return Some(fs::canonicalize(&split).unwrap_or(split));
            }
            if has_strassen_lib(&flat) || (!split.is_dir() && flat.is_dir()) {
                return Some(fs::canonicalize(&flat).unwrap_or(flat));
            }
        }
        Some(bin_dir)
    }
    pub(super) fn strassen_target(&self, name: &str, kind: platform::release::StrassenFileKind) -> io::Result<PathBuf> {
        use platform::release::StrassenFileKind;
        if platform::release::is_strassen_sidecar_name(name) || name.contains(['/', '\\', '\0']) || name.contains("..") {
            return Err(io::Error::other(Coded {
                code: "strassen_sidecar_protected",
                message: format!("Cannot overwrite protected system file or unsafe path '{name}'."),
            }));
        }
        match kind {
            StrassenFileKind::Executable => {
                if matches!(name, "gpu-worker" | "gpu-worker.exe") {
                    return Err(io::Error::other(Coded {
                        code: "standalone_runtime_retired",
                        message: format!(
                            "Standalone '{name}' is no longer used because the Strassen runtime is now built into 'cozy'. Update it with --engine instead."
                        ),
                    }));
                }
                let dir = self.strassen_bin_dir().ok_or_else(|| {
                    io::Error::other("cannot determine destination directory for Strassen binaries")
                })?;
                Ok(dir.join(name))
            }
            StrassenFileKind::Library | StrassenFileKind::License => {
                let dir = self.strassen_lib_dir().ok_or_else(|| {
                    io::Error::other("cannot determine destination directory for Strassen libraries")
                })?;
                Ok(dir.join(name))
            }
        }
    }
}

/// Restores what a failed activation replaced: a binary activation's previous binary (renamed
/// back over the launch path) and any backed-up Strassen files.
pub(crate) fn rollback_pending(paths: &Paths, cause: &str) -> io::Result<Recovered> {
    let Some(pending) = read_pending(paths)? else {
        return Ok(Recovered::Nothing);
    };
    let mut status = latest(paths, pending.status)?;
    status.error = cause.into();
    status.enter("rolled_back");
    // Persist the decision before restoring files. A crash during rollback then resumes
    // rollback, even when the candidate had already published its starting marker.
    write_json(&paths.update("status.json"), &status)?;
    if let Some(launch) = &pending.binary {
        // Gone once renamed: a rollback resumed after this step finds the launch path restored.
        match fs::rename(super::binary::previous(launch), launch) {
            Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error),
            _ => platform::durable::sync_dir(launch.parent().unwrap_or(Path::new("/"))).map_err(io::Error::from)?,
        }
    }
    if let Some(strassen) = &pending.strassen {
        restore_strassen_backups(&strassen.backups)?;
        match &strassen.sha256_before {
            Some(sha) if !sha.is_empty() => write_marker(paths, STRASSEN_SHA256, sha)?,
            _ => remove_marker(paths, STRASSEN_SHA256)?,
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
    Pair { cozy: version().into(), ..pair }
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
        "starting" => Ok(match pending.binary.filter(|_| swapped()) {
            Some(launch) => Recovered::Exec(launch),
            None => Recovered::Nothing,
        }),
        "succeeded" => {
            if let Some(strassen) = &pending.strassen {
                cleanup_strassen_backups(&strassen.backups);
            }
            remove_pending(paths)?;
            Ok(Recovered::Nothing)
        }
        "rolled_back" => rollback_pending(paths, &status.error),
        "waiting" | "preparing" | "waiting_activation" | "installing" | "failed" | "canceled" => {
            rollback_pending(paths, "machine_restarted: software publication did not finish")
        }
        // A state a newer binary wrote, before a rollback to this one.
        state => {
            tracing::warn!("update state {state} is unknown to cozy {}: rolling it back", version());
            rollback_pending(paths, &format!("machine_restarted: cozy {} does not know update state {state}", version()))
        }
    }
}

fn read_pending(paths: &Paths) -> io::Result<Option<Pending>> {
    if paths.fixed {
        return Ok(None);
    }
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
const STRASSEN_SHA256: &str = "strassen-sha256";
const MANUAL_ENGINE_OVERRIDE: &str = "manual-engine-override";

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

/// Host GPU, dev-mode, and runtime context used to stage candidate engine pinned kernels
/// (and gate dev `--strassen` CUDA sidecar uploads) before draining an update (`cr-404`).
struct SidecarContext {
    home: platform::paths::Home,
    gpus: Vec<super::receipt::Gpu>,
    runtime: tokio::runtime::Handle,
    dev: bool,
    allow_unpinned_kernels: bool,
}

/// An update's thread at work (`Updates::working`), until this goes: a panic ends it too.
struct Working(Arc<Updates>);

impl Working {
    fn on(updates: &Arc<Updates>) -> Self {
        updates.working.store(true, std::sync::atomic::Ordering::Release);
        Self(updates.clone())
    }
}

impl Drop for Working {
    fn drop(&mut self) {
        self.0.working.store(false, std::sync::atomic::Ordering::Release);
    }
}

struct UpdateState {
    status: Option<Status>,
    /// True once this service has proved readiness and settled any boot activation (`pending.json`).
    /// Guarded by the same mutex as `status` so checking readiness in `request()` and flipping
    /// readiness + draining `queued` in `commit_and_ready()` are strictly atomic (no lost wakeup).
    ready: bool,
    /// Set when boot `commit_pending()` fails without settling the activation as `"succeeded"`:
    /// readiness still opens so queued and subsequent updates fail with this diagnostic instead
    /// of staying `"queued"` forever and holding Calcifer runs indefinitely.
    commit_blocked: Option<String>,
}

pub(crate) struct Updates {
    paths: Paths,
    state: Mutex<UpdateState>,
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
    /// The downloader signed releases land through (`release::cozy`).
    machine: Option<Arc<Machine>>,
    /// The running update's stop: its cancel ends the download in flight.
    stop: Mutex<Stop>,
    /// An update's thread is at work. A cancel ends the update before its thread has left the files both would write: the next one
    /// waits for that.
    working: std::sync::atomic::AtomicBool,
    /// Optional restart callback for in-process hosting (replaces `supervise::leave` so an update
    /// never calls `std::process::exit` inside Calcifer).
    on_restart: std::sync::OnceLock<Arc<dyn Fn(i32) + Send + Sync>>,
    /// Callback wired to `Pool::retire_native_executors()` to terminate idle native executors
    /// before hot-swapping Strassen binaries on disk.
    on_retire_native: std::sync::OnceLock<Arc<dyn Fn() -> io::Result<()> + Send + Sync>>,
    /// Host GPU / sidecar context registered once GPU discovery completes (`xs-272`).
    sidecar_context: std::sync::OnceLock<SidecarContext>,
    /// Cached active Strassen binary/bundle SHA-256 hex digest.
    strassen_sha256: Mutex<Option<String>>,
}

impl Updates {
    pub(crate) fn open(
        paths: Paths,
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
        let pending = !paths.fixed && paths.update("pending.json").is_file();
        if let Some(stopped) = status.as_mut().filter(|s| !s.terminal() && !pending) {
            stopped.error = "machine_restarted: the machine stopped before the update activated".into();
            stopped.enter("failed");
            write_json(&paths.update("status.json"), stopped)?;
        }
        let mut queued: Vec<Queued> = read_json(&paths.update("queued.json")).unwrap_or_default();
        queued.retain(|_| !paths.fixed);
        let mut ended: Vec<Status> = read_json(&paths.update("ended.json")).unwrap_or_default();
        // Migrate any stale terminal entries (e.g. canceled under an older binary) out of
        // `queued.json` into `ended.json` so they remain queryable without blocking future updates.
        if queued.iter().any(|q| q.status.terminal()) {
            queued.retain(|q| {
                if q.status.terminal() {
                    ended.push(q.status.clone());
                    false
                } else {
                    true
                }
            });
            let over = ended.len().saturating_sub(16);
            ended.drain(..over);
            let _ = write_json(&paths.update("ended.json"), &ended);
            let _ = write_json(&paths.update("queued.json"), &queued);
        }
        // What an earlier build recorded of projects' runs goes now, not with the next update (`undigested`).
        let digests = |name: &str| fs::read(paths.update(name)).is_ok_and(|raw| raw.windows(3).any(|at| at == b"\"p:"));
        let clean = || -> io::Result<()> {
            if let Some(status) = status.as_ref().filter(|_| digests("status.json")) {
                write_json(&paths.update("status.json"), status)?;
            }
            if digests("ended.json") {
                write_json(&paths.update("ended.json"), &ended)?;
            }
            Ok(())
        };
        if let Err(error) = clean() {
            tracing::warn!("the records of earlier updates couldn't be written again: {error}");
        }
        Ok(Arc::new(Self {
            paths,
            state: Mutex::new(UpdateState { status, ready: false, commit_blocked: None }),
            queued: Mutex::new(queued),
            ended: Mutex::new(ended),
            engine,
            written: tokio::sync::watch::channel(()).0,
            lifecycle,
            machine,
            stop: Mutex::default(),
            working: Default::default(),
            on_restart: std::sync::OnceLock::new(),
            on_retire_native: std::sync::OnceLock::new(),
            sidecar_context: std::sync::OnceLock::new(),
            strassen_sha256: Mutex::new(None),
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
        self.engine.started_for_drain()
    }

    /// Registers an in-process restart hook so update activation restarts the in-process local
    /// machine instead of exiting the host process.
    pub(crate) fn on_restart(&self, hook: Arc<dyn Fn(i32) + Send + Sync>) {
        let _ = self.on_restart.set(hook);
    }

    /// Registers the pool retirement callback invoked after `drain()` to terminate idle native
    /// executors before swapping Strassen binaries on disk.
    pub(crate) fn on_retire_native(&self, hook: Arc<dyn Fn() -> io::Result<()> + Send + Sync>) {
        let _ = self.on_retire_native.set(hook);
    }

    /// Registers detected host GPUs, home paths, dev mode, and tokio runtime so engine updates can
    /// co-install pinned kernels and dev-gate CUDA kernel sidecar hot-swaps (`cr-404`).
    pub(crate) fn set_sidecar_context(
        &self,
        home: platform::paths::Home,
        gpus: Vec<super::receipt::Gpu>,
        runtime: tokio::runtime::Handle,
        dev: bool,
        allow_unpinned_kernels: bool,
    ) {
        let _ = self.sidecar_context.set(SidecarContext {
            home,
            gpus,
            runtime,
            dev,
            allow_unpinned_kernels,
        });
    }

    /// Whether this machine runs only the program it was started as.
    pub(crate) fn fixed(&self) -> bool {
        self.paths.fixed
    }

    /// Whether `cozy machine serve --allow-unpinned-kernels` was passed explicitly (`cl-1446`).
    pub(crate) fn allow_unpinned_kernels(&self) -> bool {
        self.sidecar_context
            .get()
            .is_some_and(|ctx| ctx.allow_unpinned_kernels)
    }

    /// Whether this machine allows dev hot-swaps of exact per-SM CUDA kernel sidecar files
    /// (`cozy machine update <pod> --strassen <local.so>`): true when running a committed dev
    /// engine (`binary-dev` marker), configured with `dev = true`, or started with
    /// `--allow-unpinned-kernels`.
    pub(crate) fn allow_dev_sidecar_upload(&self) -> bool {
        self.dev()
            || self
                .sidecar_context
                .get()
                .is_some_and(|ctx| ctx.dev || ctx.allow_unpinned_kernels)
    }

    fn retire_native(&self) -> io::Result<()> {
        match self.on_retire_native.get() {
            Some(hook) => hook(),
            None => Ok(()),
        }
    }

    /// Active Strassen sidecar bundle SHA-256 hex digest when manually swapped, else the running
    /// unified `cozy` binary's digest (`cl-1359`).
    pub(crate) fn strassen_sha256(&self) -> String {
        let mut cached = self.strassen_sha256.lock().unwrap();
        if let Some(sha) = cached.as_ref() {
            return sha.clone();
        }
        let found = read_marker(&self.paths, STRASSEN_SHA256)
            .ok()
            .flatten()
            .map(|s| s.trim().to_owned())
            .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
            .unwrap_or_else(|| self.engine_digest());
        *cached = Some(found.clone());
        found
    }

    fn set_strassen_sha256(&self, sha256: &str) -> io::Result<()> {
        write_marker(&self.paths, STRASSEN_SHA256, sha256)?;
        *self.strassen_sha256.lock().unwrap() = Some(sha256.to_owned());
        Ok(())
    }

    /// Whether a manual `--strassen` hot-swap marker is persisted (protects developer hot-swaps
    /// from being clobbered by RC-dev boot auto-updates).
    pub(crate) fn has_manual_strassen_override(&self) -> bool {
        !self.paths.fixed && self.paths.update(STRASSEN_SHA256).is_file()
    }

    /// Whether a manual staged `--engine` hot-swap marker is persisted (protects developer
    /// hot-swaps from being downgraded by RC-dev boot auto-updates on restart).
    pub(crate) fn has_manual_engine_override(&self) -> bool {
        !self.paths.fixed && self.paths.update(MANUAL_ENGINE_OVERRIDE).is_file()
    }

    /// Clears the in-memory cached Strassen digest so the next status frame re-hashes disk.
    pub(crate) fn invalidate_strassen_sha256(&self) {
        *self.strassen_sha256.lock().unwrap() = None;
    }

    /// Whether an update activation (`pending.json`) is currently awaiting readiness commit.
    pub(crate) fn has_pending_activation(&self) -> bool {
        self.paths.update("pending.json").is_file()
    }

    /// Whether `operation` already ran and ended in `rolled_back` or `failed` (prevents boot
    /// auto-update retry loops on a broken candidate binary).
    pub(crate) fn rc_boot_attempted_failed(&self, operation: &str) -> bool {
        let is_bad = |s: &Status| {
            s.operation == operation && matches!(s.state.as_str(), "rolled_back" | "failed")
        };
        if self.state.lock().unwrap().status.as_ref().is_some_and(is_bad) {
            return true;
        }
        self.ended.lock().unwrap().iter().any(is_bad)
    }

    /// Stages a rollback-protected `cozy` binary + pinned kernel swap during pod boot
    /// (`pending.json` + `status.json` in state `"starting"`, `.cozy-previous` / kernel backups,
    /// atomic replace at `launch` and kernel targets). On failure, rolls back everything and
    /// leaves the running binary + kernels untouched (`cr-404`).
    pub(super) fn begin_boot_cozy_swap(
        &self,
        operation: &str,
        launch: &Path,
        staged: &Path,
        to_version: &str,
        staged_kernels: &[StrassenSwapItem],
    ) -> io::Result<()> {
        if !swapped() {
            super::binary::keep(launch, !self.dev())?;
        }
        let mut from = this_binary(Pair::default());
        from.strassen_sha256 = self.strassen_sha256();
        let mut to = from.clone();
        to.cozy = to_version.to_owned();
        let mut status = Status {
            operation: operation.to_owned(),
            from,
            to,
            ..Status::default()
        };
        status.enter("starting");
        let strassen_backups = if !staged_kernels.is_empty() {
            let sha256_before = read_marker(&self.paths, STRASSEN_SHA256)?;
            let backups = backup_strassen_targets(staged_kernels)?;
            Some(StrassenPending {
                backups,
                sha256_before,
            })
        } else {
            None
        };
        let pending = Pending {
            status: status.clone(),
            binary: Some(launch.to_path_buf()),
            dev: false,
            manual_engine: false,
            manual_strassen: false,
            strassen: strassen_backups.clone(),
        };
        let previous_status = self.state.lock().unwrap().status.take();
        self.end(previous_status);
        self.record("pending.json", &pending)?;
        if let Err(error) = (|| -> io::Result<()> {
            if let Some(sp) = &strassen_backups {
                swap_strassen_items(staged_kernels, &sp.backups)?;
                self.invalidate_strassen_sha256();
            }
            super::binary::swap(launch, staged)?;
            self.record("status.json", &status)?;
            self.state.lock().unwrap().status = Some(status);
            Ok(())
        })() {
            let _ = rollback_pending(&self.paths, &format!("rc boot binary swap failed: {error}"));
            return Err(error);
        }
        Ok(())
    }

    /// `held` stays held: this computer's machine is only asked to restart (`on_restart`), and goes on until it is stopped.
    fn restart(&self, held: Option<super::lifecycle::Activation>, code: i32, exit: fn(i32)) {
        held.into_iter().for_each(super::lifecycle::Activation::until_restart);
        if let Some(hook) = self.on_restart.get() {
            hook(code);
        } else {
            exit(code);
        }
    }

    /// After this process proved readiness: an activation in flight is committed.
    pub(crate) fn commit(&self) -> io::Result<()> {
        let result = self.commit_pending();
        if let Err(error) = &result {
            if let Some(status) = self
                .state
                .lock()
                .unwrap()
                .status
                .as_mut()
                .filter(|s| !s.terminal())
            {
                // This is a live diagnostic, not an invented durable failure. The service can
                // remain healthy while observers learn why this activation cannot settle.
                status.error = format!("update_commit_blocked: {error}");
            }
        }
        result
    }

    /// Commits any boot activation (`pending.json`), runs `on_committed` (e.g. reporting
    /// readiness to the supervisor before a queued update can trigger another restart), then
    /// atomically marks this service ready and starts the next queued update under the same
    /// mutex so no concurrent `request()` can queue behind an already-finished readiness handoff.
    pub(crate) fn commit_and_ready(
        self: &Arc<Self>,
        on_committed: impl FnOnce(),
        exit: fn(i32),
    ) -> io::Result<()> {
        let result = self.commit();
        on_committed();
        let mut state = self.state.lock().unwrap();
        state.ready = true;
        if result.is_ok() || state.status.as_ref().is_some_and(|s| s.state == "succeeded") {
            state.commit_blocked = None;
            self.next_locked(&mut state, exit);
        } else if let Err(error) = &result {
            let blocked = format!("update_commit_blocked: {error}");
            state.commit_blocked = Some(blocked.clone());
            self.fail_queued_locked(&blocked);
        }
        drop(state);
        if result.is_err() {
            crate::activity::status_changed();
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
        if let Some(launch) = &pending.binary {
            let marker = self.paths.engine.join(DEV);
            match pending.dev {
                true => fs::write(&marker, version())?,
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
            match pending.manual_engine {
                true => write_marker(&self.paths, MANUAL_ENGINE_OVERRIDE, version())?,
                false => remove_marker(&self.paths, MANUAL_ENGINE_OVERRIDE)?,
            }
            if !pending.manual_engine && !pending.manual_strassen && status.build.is_none() {
                remove_marker(&self.paths, STRASSEN_SHA256)?;
                self.invalidate_strassen_sha256();
            }
        }
        status.to = this_binary(Pair::default());
        status.to.strassen_sha256 = self.strassen_sha256();
        status.error.clear();
        status.enter("succeeded");
        let res = self.commit_status(status);
        if res.is_ok() {
            if let Some(strassen) = &pending.strassen {
                cleanup_strassen_backups(&strassen.backups);
            }
        }
        res
    }

    /// The durable success is authoritative even if removing the rollback record fails. A
    /// later startup finishes that cleanup; observers of this live service see success now.
    fn commit_status(&self, status: Status) -> io::Result<()> {
        // Keep the next request out until cleanup finishes; otherwise its new pending record
        // could be removed by this previous operation's cleanup.
        let mut state = self.state.lock().unwrap();
        self.record("status.json", &status)?;
        state.status = Some(status);
        let removed = remove_pending(&self.paths);
        drop(state);
        crate::activity::status_changed();
        removed
    }

    /// The update in progress, or the head non-terminal queued update if none is active yet.
    pub(crate) fn current(&self) -> Option<Status> {
        let state = self.state.lock().unwrap();
        if let Some(active) = state.status.as_ref().filter(|s| !s.terminal()) {
            return Some(active.clone());
        }
        self.queued
            .lock()
            .unwrap()
            .iter()
            .find(|q| !q.status.terminal())
            .map(|q| q.status.clone())
    }

    pub(crate) fn update(&self, operation: &str) -> Option<Status> {
        let current = self
            .state
            .lock()
            .unwrap()
            .status
            .clone()
            .filter(|s| s.operation == operation);
        current
            .or_else(|| self.queued.lock().unwrap().iter().find(|q| q.status.operation == operation).map(|q| q.status.clone()))
            .or_else(|| self.ended.lock().unwrap().iter().rev().find(|s| s.operation == operation).cloned())
    }

    /// Cancels update `operation` before it activates: it ends `canceled`, its candidate is
    /// removed and admission reopens. Once activating it ends on its own (ResourceBusy).
    pub(crate) fn cancel(&self, operation: &str) -> io::Result<Status> {
        let mut state = self.state.lock().unwrap();
        // A queued update ends now and moves out of `queued.json` into `ended.json` so it stays
        // queryable without leaving a dead entry that could block subsequent updates.
        let mut queued = self.queued.lock().unwrap();
        if let Some(pos) = queued.iter().position(|q| q.status.operation == operation) {
            let mut canceled = queued[pos].status.clone();
            if !canceled.terminal() {
                canceled.error = "canceled by its owner".into();
                canceled.enter("canceled");
            }
            let mut next_queued = queued.clone();
            next_queued.remove(pos);
            self.record("queued.json", &next_queued)?;
            self.end(Some(canceled.clone()));
            *queued = next_queued;
            drop(queued);
            drop(state);
            crate::activity::status_changed();
            return Ok(canceled);
        }
        drop(queued);
        let Some(status) = state.status.as_mut().filter(|s| s.operation == operation) else {
            if let Some(ended) = self
                .ended
                .lock()
                .unwrap()
                .iter()
                .rev()
                .find(|s| s.operation == operation)
                .cloned()
            {
                return Ok(ended);
            }
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                "this machine has no such update",
            ));
        };
        if status.terminal() {
            return Ok(status.clone());
        }
        if !matches!(status.state.as_str(), "waiting" | "preparing" | "waiting_activation"
            | "syncing source" | "preparing compiler" | "compiling" | "checking build") {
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
        drop(state);
        crate::activity::status_changed();
        Ok(canceled)
    }

    /// Stage a `cozy` binary or Strassen runtime binary/bundle: kept as `staged/<sha256>/<file>`.
    /// Exact per-SM CUDA kernel sidecars (`libstrassen_kernels_sm*.so` / `strassen_kernels_sm*.dll`)
    /// are allowed only when dev-gated (`self.allow_dev_sidecar_upload()` or pushed alongside a
    /// dev `--engine` binary).
    #[cfg(test)]
    pub(crate) fn stage(&self, file: &str, body: &mut dyn Read) -> Result<(String, u64), (u16, String)> {
        self.stage_for_update(file, body, false)
    }

    pub(crate) fn stage_for_update(
        &self,
        file: &str,
        body: &mut dyn Read,
        allow_dev_sidecar: bool,
    ) -> Result<(String, u64), (u16, String)> {
        if self.paths.fixed {
            return Err(fixed_build());
        }
        let dev_sidecar_allowed = (allow_dev_sidecar || self.allow_dev_sidecar_upload())
            && platform::release::is_exact_cuda_sidecar_filename(file);
        if file.contains(['/', '\\', '\0'])
            || file.contains("..")
            || (platform::release::is_strassen_sidecar_name(file) && !dev_sidecar_allowed)
        {
            return Err((
                400,
                format!("strassen_sidecar_protected: Cannot stage protected system file or unsafe path '{file}'."),
            ));
        }
        let strassen_file = dev_sidecar_allowed || is_strassen_stage_file(file);
        if file != BINARY && file != ::api::machine::DEV_SOURCE && !strassen_file {
            return Err((
                400,
                format!("stage the {BINARY} binary or a Strassen binary/bundle"),
            ));
        }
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
                .map_err(|e| (400, format!("the upload broke: {e}")))?;
            if n == 0 {
                break;
            }
            length += n as u64;
            let limit = if file == ::api::machine::DEV_SOURCE { ::api::machine::DEV_SOURCE_LIMIT } else { MAX_BINARY_BYTES };
            if length > limit {
                let _ = fs::remove_file(&temp);
                return Err((400, format!("{file} exceeds {} MiB", limit >> 20)));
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
    /// queues it behind an update in progress or until this service proves readiness and settles
    /// any boot activation (`commit_and_ready`).
    pub(crate) fn request(
        self: &Arc<Self>,
        request: Request,
        exit: fn(i32),
    ) -> Result<Status, (u16, String)> {
        let valid = !request.operation.is_empty()
            && request.operation.len() <= 128
            && request
                .operation
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || "._-".contains(c))
            && request.software();
        if self.paths.fixed {
            return Err(fixed_build());
        }
        if !valid {
            return Err((400, "an update requires operation and native engine (`--engine`), Strassen runtime (`--strassen`), or machine settings".into()));
        }
        let mut state = self.state.lock().unwrap();
        if let Some(status) = state.status.as_ref().filter(|s| s.operation == request.operation) {
            return Ok(status.clone());
        }
        let mut queued = self.queued.lock().unwrap();
        if let Some(waiting) = queued.iter().find(|q| q.status.operation == request.operation) {
            return Ok(waiting.status.clone());
        }
        if let Some(ended) = self.ended.lock().unwrap().iter().rev().find(|s| s.operation == request.operation) {
            return Ok(ended.clone());
        }
        if let Some(blocked) = state.commit_blocked.clone() {
            return Err((409, blocked));
        }
        // Another update runs, or waits to, or the service has not settled boot readiness yet:
        // this one waits behind them and starts once `commit_and_ready` or the active update ends.
        if !state.ready
            || self.working.load(std::sync::atomic::Ordering::Acquire)
            || state.status.as_ref().is_some_and(|s| !s.terminal())
            || queued.iter().any(|q| !q.status.terminal())
        {
            let mut status = Status {
                operation: request.operation.clone(),
                pinned: request.pin.unwrap_or(false),
                ..Status::default()
            };
            status.enter("queued");
            queued.push(Queued { request, status: status.clone() });
            self.record("queued.json", &*queued).map_err(server)?;
            drop(queued);
            drop(state);
            crate::activity::status_changed();
            return Ok(status);
        }
        drop(queued);
        self.start(&mut state.status, request, Vec::new(), exit)
    }

    /// The next queued update starts once the one before it has ended: from that update's own
    /// end, or (when it ended in a restart) from the restarted service once it proves readiness
    /// via [`Self::commit_and_ready`].
    pub(crate) fn next(self: &Arc<Self>, exit: fn(i32)) {
        let mut state = self.state.lock().unwrap();
        self.next_locked(&mut state, exit);
    }

    fn next_locked(self: &Arc<Self>, state: &mut UpdateState, exit: fn(i32)) {
        if !state.ready
            || self.working.load(std::sync::atomic::Ordering::Acquire)
            || state.status.as_ref().is_some_and(|s| !s.terminal())
        {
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
                self.end(Some(status));
                continue;
            }
            let operation = request.operation.clone();
            match self.start(&mut state.status, request, status.history.clone(), exit) {
                Ok(_) => return,
                Err((_, why)) => {
                    tracing::warn!("queued update {operation} did not start: {why}");
                    let mut failed = status;
                    failed.error = why;
                    failed.enter("failed");
                    self.end(state.status.take());
                    if let Err(error) = self.record("status.json", &failed) {
                        tracing::warn!("update status: {error}");
                    }
                    state.status = Some(failed);
                    crate::activity::status_changed();
                }
            }
        }
    }

    /// Fails queued updates cleanly when boot commit fails so they settle instead of wedging runs.
    fn fail_queued_locked(&self, reason: &str) {
        let mut queued = self.queued.lock().unwrap();
        if queued.is_empty() { return; }
        let drained: Vec<Queued> = queued.drain(..).collect();
        if let Err(error) = self.record("queued.json", &*queued) { tracing::warn!("queued updates: {error}"); }
        drop(queued);
        for Queued { mut status, .. } in drained {
            if !status.terminal() { status.error = reason.to_owned(); status.enter("failed"); }
            self.end(Some(status));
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
        let mut from = this_binary(Pair::default());
        from.strassen_sha256 = self.strassen_sha256();
        let mut status = Status {
            operation: request.operation.clone(),
            from,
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
        let working = Working::on(self);
        std::thread::Builder::new()
            .name("runtime-update".into())
            .spawn(move || {
                let _holding = holding;
                if let Err(error) = updates.run(&request, exit) {
                    let failed = updates.set(|s| {
                        if !s.terminal() {
                            s.error = error.to_string();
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
                drop(working);
                updates.next(exit);
            })
            .map_err(server)?;
        crate::activity::status_changed();
        Ok(status)
    }

    /// Changes the running update's status; one a cancel ended stays ended (Interrupted).
    fn set(&self, change: impl FnOnce(&mut Status)) -> io::Result<()> {
        let mut state = self.state.lock().unwrap();
        if let Some(mut status) = state.status.clone() {
            if status.state == "canceled" {
                return Err(io::Error::new(io::ErrorKind::Interrupted, "the update was canceled"));
            }
            change(&mut status);
            let terminal = status.terminal();
            self.record("status.json", &status)?;
            state.status = Some(status);
            drop(state);
            if terminal {
                crate::activity::status_changed();
            }
        }
        Ok(())
    }

    fn run(self: &Arc<Self>, request: &Request, exit: fn(i32)) -> io::Result<()> {
        // Resolve an owner-authorized source update into ordinary staged artifacts before
        // draining. The activation, validation and rollback paths below remain identical.
        let built;
        let request = if let Some((target, archive)) = &request.source {
            built = self.build_source(request, *target, archive)?;
            &built
        } else { request };
        let mut from = this_binary(Pair::default());
        from.strassen_sha256 = self.strassen_sha256();
        // A binary renamed over the launch path activates too, once it runs and is the release
        // the caller named, and its previous one is kept to roll back to.
        let binary = self.binary(request)?;
        let strassen_choice = request.strassen.as_ref().filter(|choice| {
            if choice.from_workspace {
                choice.sha256 != self.executor_digest()
            } else {
                choice.file.is_empty()
                    || choice.sha256 != from.strassen_sha256
                    || (binary.is_some()
                        && platform::release::is_exact_cuda_sidecar_filename(&choice.file))
            }
        });
        let needs_restart = binary.is_some()
            || request.gpu_memory_limit.is_some()
            || request.mode.is_some();
        if !needs_restart && strassen_choice.is_none() {
            // Nothing to install: the machine already runs this binary and Strassen build.
            return self.set(|s| {
                s.to = from.clone();
                s.enter("succeeded");
            });
        }
        let candidate_exe_opt = binary
            .as_ref()
            .map(|b| b.staged.as_deref().unwrap_or(&b.launch));
        let candidate_version_opt = binary.as_ref().map(|b| b.version.as_str());
        let candidate_is_dev = binary.as_ref().is_some_and(|b| b.dev);
        // Prepare and verify Strassen binaries (and dev CUDA kernel sidecars) BEFORE drain() holds
        // admission. When `--engine` and `--strassen <local.so>` are pushed together, the `.so` is
        // ABI+schema-validated directly against the candidate `--engine` executable (`cr-404`).
        let mut prepared_strassen = match strassen_choice {
            Some(choice) => {
                self.set(|s| s.enter("preparing"))?;
                let prepared = self.prepare_strassen(
                    choice,
                    candidate_exe_opt,
                    candidate_version_opt,
                    candidate_is_dev,
                )?;
                if !choice.from_workspace && !needs_restart && prepared.sha256 == from.strassen_sha256 {
                    let _ = fs::remove_dir_all(&prepared.staging_dir);
                    return self.set(|s| {
                        s.to = from.clone();
                        s.enter("succeeded");
                    });
                }
                Some(prepared)
            }
            None => None,
        };
        let explicit_strassen_names: Vec<String> = prepared_strassen
            .as_ref()
            .map(|ps| ps.items.iter().map(|i| i.name.clone()).collect())
            .unwrap_or_default();
        // Stage any missing or mismatched pinned kernels for the candidate `cozy` binary BEFORE
        // draining (`cr-404`). Skips any SM file explicitly supplied via `--strassen <local.so>`.
        let mut synced_sidecars = match &binary {
            Some(bin) => {
                let candidate_exe = bin.staged.as_deref().unwrap_or(&bin.launch);
                match self.ensure_candidate_engine_sidecars(
                    candidate_exe,
                    &bin.version,
                    &explicit_strassen_names,
                ) {
                    Ok(staged) => staged,
                    Err(error) => {
                        if let Some(ref ps) = prepared_strassen {
                            let _ = fs::remove_dir_all(&ps.staging_dir);
                        }
                        return Err(error);
                    }
                }
            }
            None => super::rc_autoupdate::StagedSidecarsForEngine::empty(),
        };
        // Strassen-only fast path: zero Engine/pod restart!
        if !needs_restart {
            let prepared = prepared_strassen.expect("strassen_choice was Some");
            let mut to = from.clone();
            to.strassen_sha256 = prepared.sha256.clone();
            let result = (|| -> io::Result<()> {
                self.set(|s| s.to = to.clone())?;
                let activation = self.drain()?;
                self.set(|s| s.enter("installing"))?;
                self.retire_native()?;
                let _sidecars_lock = self
                    .sidecar_context
                    .get()
                    .map(|ctx| super::local_sidecars::acquire_sidecars_lock(&ctx.home))
                    .transpose()?;
                let backups = backup_strassen_targets(&prepared.items)?;
                // `swap_strassen_items` rolls back already-swapped files on mid-bundle error.
                swap_strassen_items(&prepared.items, &backups)?;
                if let Err(error) = self.set_strassen_sha256(&prepared.sha256) {
                    if let Err(rollback) = restore_strassen_backups(&backups) {
                        tracing::error!(
                            "strassen marker write failed ({error}); rollback also failed: {rollback}"
                        );
                    }
                    *self.strassen_sha256.lock().unwrap() = None;
                    return Err(error);
                }
                drop(_sidecars_lock);
                drop(activation);
                if let Some(lifecycle) = &self.lifecycle {
                    lifecycle.update_ended();
                }
                self.set(|s| {
                    s.to = to.clone();
                    s.enter("succeeded");
                })?;
                crate::activity::status_changed();
                let short = &to.strassen_sha256[..12.min(to.strassen_sha256.len())];
                tracing::info!(
                    target: crate::config::MACHINE,
                    "update {}: hot-swapped Strassen runtime ({short}) without restart",
                    request.operation
                );
                Ok(())
            })();
            let _ = fs::remove_dir_all(&prepared.staging_dir);
            return result;
        }
        let prepared = (|| -> io::Result<_> {
            let mut to = from.clone();
            to.cozy = binary.as_ref().map_or_else(|| from.cozy.clone(), |b| b.version.clone());
            to.strassen_sha256 = prepared_strassen
                .as_ref()
                .map_or_else(|| from.strassen_sha256.clone(), |s| s.sha256.clone());
            self.set(|s| s.to = to.clone())?;
            let activation = self.drain()?;
            self.set(|s| s.enter("installing"))?;
            if prepared_strassen.is_some() || !synced_sidecars.is_empty() {
                self.retire_native()?;
            }
            if request.gpu_memory_limit.is_some() || request.mode.is_some() {
                write_machine_settings(&self.paths.config, request.gpu_memory_limit, request.mode)?;
            }
            Ok((to, activation))
        })();
        if prepared.is_err() {
            if let Some(ref ps) = prepared_strassen {
                let _ = fs::remove_dir_all(&ps.staging_dir);
            }
        }
        let (to, activation) = prepared?;
        let staged = binary.as_ref().and_then(|b| b.staged.as_ref());
        if let (Some(b), Some(_)) = (&binary, staged) {
            // Kept before the record names it: a rollback renames `.cozy-previous` back. Over a
            // binary `cozy update` placed, `.cozy-previous` already holds this image.
            if !swapped() {
                super::binary::keep(&b.launch, !self.dev())?;
            }
        }
        let explicit_strassen_sha256 = prepared_strassen.as_ref().map(|ps| ps.sha256.clone());
        let synced_names: Vec<String> = synced_sidecars
            .items
            .iter()
            .map(|i| i.name.clone())
            .collect();
        let synced_commit = synced_sidecars.commit.clone();
        let mut all_strassen_items = Vec::new();
        if let Some(ps) = &mut prepared_strassen {
            all_strassen_items.append(&mut ps.items);
        }
        all_strassen_items.append(&mut synced_sidecars.items);
        let sidecars_lock = if !all_strassen_items.is_empty() {
            self.sidecar_context
                .get()
                .map(|ctx| super::local_sidecars::acquire_sidecars_lock(&ctx.home))
                .transpose()?
        } else {
            None
        };
        let strassen_backups = if !all_strassen_items.is_empty() {
            let sha256_before = read_marker(&self.paths, STRASSEN_SHA256)?;
            let backups = backup_strassen_targets(&all_strassen_items)?;
            Some(StrassenPending {
                backups,
                sha256_before,
            })
        } else {
            None
        };
        let pending = Pending {
            status: self.state.lock().unwrap().status.clone().unwrap_or_default(),
            binary: binary.as_ref().map(|b| b.launch.clone()),
            dev: binary.as_ref().is_some_and(|b| b.dev),
            manual_engine: binary.as_ref().is_some_and(|b| b.by_hand),
            manual_strassen: explicit_strassen_sha256.is_some(),
            strassen: strassen_backups.clone(),
        };
        let publication = (|| {
            self.record("pending.json", &pending)?;
            if let Some(sp) = &strassen_backups {
                swap_strassen_items(&all_strassen_items, &sp.backups)?;
                if let Some(sha) = &explicit_strassen_sha256 {
                    self.set_strassen_sha256(sha)?;
                } else {
                    self.invalidate_strassen_sha256();
                }
            }
            if let (Some(b), Some(staged)) = (&binary, staged) {
                super::binary::swap(&b.launch, staged)?;
            }
            self.set(|s| s.enter("starting"))
        })();
        drop(sidecars_lock);
        drop(synced_sidecars);
        if let Some(ref ps) = prepared_strassen {
            let _ = fs::remove_dir_all(&ps.staging_dir);
        }
        if let Err(error) = publication {
            // Admission is still closed. Do not leave a partial binary/Strassen pair available to
            // newly accepted work, and do not overwrite a truthful rolled_back outcome.
            match rollback_pending(&self.paths, &format!("software publication failed: {error}")) {
                Ok(Recovered::Nothing) => {
                    *self.strassen_sha256.lock().unwrap() = None;
                }
                Ok(_) => {
                    *self.strassen_sha256.lock().unwrap() = None;
                    self.state.lock().unwrap().status = Some(latest(&self.paths, pending.status)?);
                    crate::activity::status_changed();
                }
                Err(rollback) => {
                    tracing::error!("update publication: {error}; rollback: {rollback}");
                    // The links cannot be trusted. Restart while admission remains closed;
                    // startup recovers before selecting software, or refuses this launch.
                    self.flush_job_activity();
                    if let Some(lifecycle) = &self.lifecycle {
                        lifecycle.update_ended();
                    }
                    self.restart(activation, REPLACE_EXIT, exit);
                }
            }
            return Err(error);
        }
        if !synced_names.is_empty() {
            let short_input = synced_commit
                .as_deref()
                .map(|c| &c[..12.min(c.len())])
                .unwrap_or("unpinned");
            tracing::info!(
                target: crate::config::MACHINE,
                "update {}: co-updated pinned Strassen kernels [{}] (kernel_input {short_input}) alongside cozy {}",
                request.operation,
                synced_names.join(", "),
                to.cozy
            );
        }
        tracing::info!(target: crate::config::MACHINE,
            "update {}: restarting on cozy {}",
            request.operation, to.cozy
        );
        // Flush any job that completed during `drain()` into the durable idle ledger before
        // restarting (cl-1423), and record update end for a run held for it (cl-1236).
        self.flush_job_activity();
        if let Some(lifecycle) = &self.lifecycle {
            lifecycle.update_ended();
        }
        self.restart(
            activation,
            if binary.is_some() { super::binary::EXEC_EXIT } else { REPLACE_EXIT },
            exit,
        );
        Ok(())
    }

    fn ensure_candidate_engine_sidecars(
        &self,
        candidate_exe: &Path,
        candidate_version: &str,
        skip_local_names: &[String],
    ) -> io::Result<super::rc_autoupdate::StagedSidecarsForEngine> {
        let Some(ctx) = self.sidecar_context.get() else {
            return Ok(super::rc_autoupdate::StagedSidecarsForEngine::empty());
        };
        let required_sms =
            super::rc_autoupdate::required_kernel_sms_for_gpus(&ctx.gpus, platform::release::TARGET);
        if required_sms.is_empty() {
            return Ok(super::rc_autoupdate::StagedSidecarsForEngine::empty());
        }
        let _lock = super::local_sidecars::acquire_sidecars_lock(&ctx.home).map_err(|e| {
            io::Error::other(Coded {
                code: "sidecar_lock_failed",
                message: format!("could not lock sidecars directory before engine update: {e}"),
            })
        })?;
        super::rc_autoupdate::stage_candidate_pinned_kernels(
            candidate_exe,
            candidate_version,
            &self.paths,
            &ctx.home,
            &required_sms,
            skip_local_names,
            self.has_manual_strassen_override() || self.allow_unpinned_kernels(),
            &ctx.runtime,
        )
        .map_err(|e| {
            io::Error::other(Coded {
                code: e.code,
                message: e.message,
            })
        })
    }

    /// Flushes the latest completed job timestamp into `Lifecycle`'s durable ledger before a
    /// restart so a job finishing right as `drain()` completes cannot race past `rental-lifecycle`
    /// and be lost across a sealed-vault restart (cl-1423).
    fn flush_job_activity(&self) {
        if let Some(lifecycle) = &self.lifecycle {
            let epoch = lifecycle.epoch();
            match crate::sealed_vault::within_optional_scope(None, || {
                self.engine.jobs(lifecycle.ended_ms())
            }) {
                Ok((working, ended_ms)) => {
                    lifecycle.observe(super::lifecycle::Jobs { working, ended_ms }, epoch);
                }
                Err(error) => {
                    tracing::warn!("cannot read jobs before restart: {error}");
                }
            }
        }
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
                Some(named) if named != version() => Err(coded(
                    "binary_mismatch",
                    format!("this machine runs cozy {} from its launch path, not {named}: `cozy machine update <machine> --engine {named}` fetches it", version()),
                )),
                _ => Ok(None),
            };
        };
        self.rollback(launch)?;
        let version = super::binary::version(&launch.path).map_err(|e| coded("binary_mismatch", e.to_string()))?;
        if let Some(named) = request.cozy.as_ref().filter(|named| **named != version) {
            return Err(coded("binary_mismatch", format!("{} is cozy {version}, not {named}", launch.path.display())));
        }
        Ok(Some(Binary { launch: launch.path.clone(), version, staged: None, dev: false, by_hand: false }))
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
            let message = format!("cannot keep this cozy {} at {} to roll back to: {e}", version(), previous.display());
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
                "{path} ({said}) was replaced outside `cozy update` and {} is missing, so there is nothing to roll back to and this machine stays on cozy {}, taking no update. {remedy}",
                previous.display(),
                version()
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
            .ok_or_else(|| coded("binary_unsupported", "This machine was not started from a standalone cozy binary, so it cannot self-update.".into()))?;
        if launch.swapped() {
            self.rollback(launch)?;
            let placed = super::binary::version(&launch.path).ok();
            let release = choice.file.is_empty() && choice.url.is_empty();
            if let Some(version) = placed.filter(|placed| release && *placed == choice.version) {
                let dev = ::api::prerelease::dev(&version);
                return Ok(Binary { launch: launch.path.clone(), version, staged: None, dev, by_hand: request.by_hand });
            }
        }
        self.set(|s| s.enter("preparing"))?;
        let staged = self.resolve("cozy", choice)?;
        #[cfg(unix)]
        fs::set_permissions(&staged, std::os::unix::fs::PermissionsExt::from_mode(0o755))?;
        let version = super::binary::check(&staged).map_err(|why| coded("binary_incompatible", why))?;
        if choice.from_workspace && !::api::prerelease::dev(&version) {
            return Err(coded("dev_build_only", "A local workspace build must produce a development version of cozy (not a release version).".into()));
        }
        let named = request.cozy.as_ref().or((!choice.version.is_empty()).then_some(&choice.version));
        if let Some(named) = named.filter(|named| **named != version) {
            return Err(coded("binary_mismatch", format!("the binary is cozy {version}, not {named}")));
        }
        let dev = choice.version.is_empty() || ::api::prerelease::dev(&version);
        let by_hand = choice.version.is_empty() || request.by_hand;
        Ok(Binary { launch: launch.path.clone(), version, staged: Some(staged), dev, by_hand })
    }

    /// Whether this machine runs a dev binary: one a committed dev update activated.
    pub(crate) fn dev(&self) -> bool {
        !self.paths.fixed && self.paths.engine.join(DEV).exists()
    }

/// Holds new runs behind it (accepted, queued) and waits for the runs in flight to end, naming
    /// them: runs ending, their own liveness/hang detection, and user cancel decide — never a magic
    /// 10-minute drain timeout (cl-1376, design/liveness.md). A cancel of the update ends it (Interrupted).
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
            if self.state.lock().unwrap().status.as_ref().is_some_and(Status::terminal) {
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

    /// A staged `{file, sha256}`, or a release `{version}` the machine fetches (`cozy` from GitHub Releases).
    fn resolve(&self, distribution: &str, choice: &Choice) -> io::Result<PathBuf> {
        if !choice.file.is_empty() {
            let path = if choice.from_workspace {
                if !matches!(choice.file.as_str(), BINARY | "gpu-worker") {
                    return Err(invalid("unknown build product"));
                }
                self.paths.update("dev-build/target/debug").join(&choice.file)
            } else {
                self.paths.update(&format!("staged/{}/{}", choice.sha256, choice.file))
            };
            if choice.file.contains('/')
                || !path.is_file()
                || source::digest(&path)? != choice.sha256
            {
                return Err(invalid(&format!(
                    "{} was not staged with digest {}",
                    choice.file, choice.sha256
                )));
            }
            return Ok(path);
        }
        if choice.version.is_empty() {
            return Err(invalid("an update member names a staged file or a version"));
        }
        let machine = self.machine.as_ref().ok_or_else(|| invalid("This machine is not configured to download software releases."))?;
        let stop = self.stop.lock().unwrap().clone();
        let downloads = self.paths.update("downloads");
        match distribution {
            "cozy" if ::api::prerelease::dev(&choice.version) => super::rc_autoupdate::candidate(&choice.version, &downloads, machine, &stop)
                .map_err(|e| io::Error::other(Coded { code: e.code, message: e.message })),
            "cozy" => super::release::cozy(&choice.version, &downloads, machine, &stop),
            other => Err(invalid(&format!("`{other}` has no release download: stage its file instead"))),
        }
    }

    /// Resolves, unpacks (with strict allowlist + sidecar protection), and pre-drain validates a
    /// Strassen runtime update (staged single binary, dev-gated exact CUDA kernel sidecar, or staged
    /// `.tar.gz`/`.zip` bundle).
    fn prepare_strassen(
        &self,
        choice: &Choice,
        candidate_exe: Option<&Path>,
        candidate_version: Option<&str>,
        candidate_is_dev: bool,
    ) -> io::Result<PreparedStrassen> {
        use platform::release::{
            classify_strassen_file, extract_strassen_archive, is_exact_cuda_sidecar_filename,
            is_strassen_archive_name, ExtractedStrassenEntry, StrassenFileKind,
        };
        let refused = |e: platform::release::Refused| {
            io::Error::other(Coded {
                code: e.code,
                message: e.message,
            })
        };
        let staging_dir = self
            .paths
            .update(&format!("strassen-staging-{}", hex(&super::identity::random::<12>()?)));
        fs::create_dir_all(&staging_dir)?;
        let dev_sidecar_allowed = (candidate_is_dev || self.allow_dev_sidecar_upload())
            && !choice.file.is_empty()
            && is_exact_cuda_sidecar_filename(&choice.file);
        let prepared = (|| -> io::Result<PreparedStrassen> {
            if choice.file.is_empty() {
                return Err(invalid("a Strassen update stages a sidecar file or bundle; release tags are no longer published"));
            }
            let (entries, sha256) = {
                if choice.file.contains(['/', '\\', '\0'])
                    || choice.file.contains("..")
                    || (platform::release::is_strassen_sidecar_name(&choice.file)
                        && !dev_sidecar_allowed)
                {
                    return Err(io::Error::other(Coded {
                        code: "strassen_sidecar_protected",
                        message: format!(
                            "Cannot install protected system file or unsafe path '{}'.",
                            choice.file
                        ),
                    }));
                }
                let staged_path = self.resolve("strassen", choice)?;
                let entries = if is_strassen_archive_name(&choice.file) {
                    // Untrusted archives NEVER bypass CUDA sidecar protection even in dev mode.
                    extract_strassen_archive(&staged_path, &staging_dir, false).map_err(refused)?
                } else {
                    let kind = if dev_sidecar_allowed {
                        StrassenFileKind::Library
                    } else {
                        classify_strassen_file(&choice.file, false).map_err(refused)?
                    };
                    let copy = staging_dir.join(&choice.file);
                    fs::copy(&staged_path, &copy)?;
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::PermissionsExt as _;
                        fs::set_permissions(&copy, fs::Permissions::from_mode(0o755))?;
                    }
                    vec![ExtractedStrassenEntry {
                        name: choice.file.clone(),
                        kind,
                        path: copy,
                        symlink_target: None,
                    }]
                };
                (entries, choice.sha256.clone())
            };

            let from_archive = platform::release::is_strassen_archive_name(&choice.file);
            let mut items = Vec::with_capacity(entries.len());
            for entry in entries {
                if from_archive
                    && matches!(entry.name.as_str(), "gpu-worker" | "gpu-worker.exe")
                {
                    continue;
                }
                let target = if dev_sidecar_allowed && is_exact_cuda_sidecar_filename(&entry.name) {
                    let sidecar_dir = self
                        .sidecar_context
                        .get()
                        .and_then(|ctx| {
                            let ver = candidate_version.unwrap_or(version());
                            super::local_sidecars::resolve_dirs_for_version(&self.paths, &ctx.home, ver)
                                .ok()
                                .map(|d| d.lib_dir)
                        })
                        .or_else(|| self.paths.strassen_lib_dir())
                        .ok_or_else(|| {
                            io::Error::other(
                                "cannot determine destination directory for CUDA kernel sidecar",
                            )
                        })?;
                    sidecar_dir.join(&entry.name)
                } else {
                    self.paths.strassen_target(&entry.name, entry.kind)?
                };
                items.push(StrassenSwapItem {
                    name: entry.name,
                    kind: entry.kind,
                    staged: entry.path,
                    symlink_target: entry.symlink_target,
                    target,
                });
            }

            // Pre-drain OS/arch + glibc + `--version` / ABI+schema verification.
            let mut lib_dir_bufs = vec![staging_dir.clone()];
            if let Some(ctx) = self.sidecar_context.get() {
                let ver = candidate_version.unwrap_or(version());
                if let Ok(dirs) =
                    super::local_sidecars::resolve_dirs_for_version(&self.paths, &ctx.home, ver)
                {
                    for d in dirs.all_lib_dirs() {
                        let p = d.to_path_buf();
                        if !lib_dir_bufs.contains(&p) {
                            lib_dir_bufs.push(p);
                        }
                    }
                }
                if let Ok(dirs) = super::local_sidecars::resolve_dirs(&self.paths, &ctx.home) {
                    for d in dirs.all_lib_dirs() {
                        let p = d.to_path_buf();
                        if !lib_dir_bufs.contains(&p) {
                            lib_dir_bufs.push(p);
                        }
                    }
                }
            }
            if let Some(lib_dir) = self.paths.strassen_lib_dir() {
                if !lib_dir_bufs.contains(&lib_dir) {
                    lib_dir_bufs.push(lib_dir);
                }
            }
            if let Some(bin_dir) = self.paths.strassen_bin_dir() {
                if !lib_dir_bufs.contains(&bin_dir) {
                    lib_dir_bufs.push(bin_dir);
                }
            }
            let lib_dirs: Vec<&Path> = lib_dir_bufs.iter().map(PathBuf::as_path).collect();
            for item in &items {
                if item.symlink_target.is_some() {
                    continue;
                }
                match item.kind {
                    StrassenFileKind::License => {}
                    StrassenFileKind::Executable => {
                        #[cfg(unix)]
                        {
                            use std::os::unix::fs::PermissionsExt as _;
                            fs::set_permissions(&item.staged, fs::Permissions::from_mode(0o755))?;
                        }
                        super::binary::check_strassen_executable(&item.staged, &lib_dirs).map_err(|why| {
                            io::Error::other(Coded {
                                code: "binary_incompatible",
                                message: format!("{}: {why}", item.name),
                            })
                        })?;
                    }
                    StrassenFileKind::Library => {
                        let check = if item.name == platform::release::STRASSEN_APPLE_METALLIB {
                            super::binary::check_metallib_header(&item.staged)
                        } else {
                            super::binary::check_native_header(&item.staged)
                        };
                        check.map_err(|why| {
                            io::Error::other(Coded {
                                code: "binary_incompatible",
                                message: format!("{}: {why}", item.name),
                            })
                        })?;
                        if is_exact_cuda_sidecar_filename(&item.name) {
                            let abi_check = match candidate_exe {
                                Some(exe) => super::binary::check_strassen_sidecar_abi_with_exe(
                                    exe,
                                    &item.staged,
                                    &lib_dirs,
                                ),
                                None => super::binary::check_strassen_sidecar_abi(
                                    &item.staged,
                                    &lib_dirs,
                                ),
                            };
                            abi_check.map_err(|why| {
                                io::Error::other(Coded {
                                    code: "sidecar_abi_mismatch",
                                    message: format!("{}: {why}", item.name),
                                })
                            })?;
                        }
                    }
                }
            }

            Ok(PreparedStrassen {
                sha256,
                items,
                staging_dir: staging_dir.clone(),
            })
        })();
        if prepared.is_err() {
            let _ = fs::remove_dir_all(&staging_dir);
        }
        prepared
    }
}

#[derive(Debug)]
pub(super) struct StrassenSwapItem {
    pub(super) name: String,
    pub(super) kind: platform::release::StrassenFileKind,
    pub(super) staged: PathBuf,
    pub(super) symlink_target: Option<String>,
    pub(super) target: PathBuf,
}

struct PreparedStrassen {
    sha256: String,
    items: Vec<StrassenSwapItem>,
    staging_dir: PathBuf,
}

pub(crate) const FIXED_BUILD: &str = "this machine runs as it was started, and takes no update";

/// The refusal of a machine that runs as it was started.
fn fixed_build() -> (u16, String) {
    (403, FIXED_BUILD.into())
}

fn is_strassen_stage_file(file: &str) -> bool {
    !file.contains(['/', '\\', '\0'])
        && !file.contains("..")
        && !platform::release::is_strassen_sidecar_name(file)
        && (platform::release::classify_strassen_file(file, false).is_ok()
            || platform::release::is_strassen_archive_name(file))
}

static STRASSEN_BACKUP_GEN: AtomicU64 = AtomicU64::new(0);

/// Best-effort cleanup of stale unlocked backup files left beside `name` (both generation-stamped
/// `.<name>.prev-*` and legacy `.<name>-previous`). Files still mapped/locked by a running
/// Windows executor are skipped silently so they never block subsequent swaps (`cl-1446`).
fn prune_stale_strassen_backups(parent: &Path, name: &str) {
    let prev_prefix = format!(".{name}.prev-");
    let legacy_fixed = format!(".{name}-previous");
    let Ok(entries) = fs::read_dir(parent) else {
        return;
    };
    for entry in entries.flatten() {
        let file_name = entry.file_name();
        let file_name = file_name.to_string_lossy();
        if file_name.starts_with(&prev_prefix) || file_name == legacy_fixed {
            let _ = fs::remove_file(entry.path());
        }
    }
}

/// Keeps unique generation-stamped `.<name>.prev-<pid>-<gen>` backups beside each existing
/// destination before any file is swapped.
///
/// Using unique generation names (and `fs::copy` instead of `fs::hard_link` on Windows) prevents
/// repeated swaps from failing with `swap_backup_failed` if an earlier Windows executor still
/// holds a previously mapped DLL open (`cl-1446`).
pub(super) fn backup_strassen_targets(items: &[StrassenSwapItem]) -> io::Result<Vec<StrassenBackup>> {
    let mut backups = Vec::with_capacity(items.len());
    let pid = std::process::id();
    for item in items {
        let Some(parent) = item.target.parent() else {
            return Err(invalid("Strassen target path has no parent directory"));
        };
        fs::create_dir_all(parent)?;
        prune_stale_strassen_backups(parent, &item.name);
        match fs::symlink_metadata(&item.target) {
            Ok(meta) => {
                let prev = loop {
                    let generation = STRASSEN_BACKUP_GEN.fetch_add(1, AtomicOrdering::Relaxed);
                    let candidate = parent.join(format!(".{}.prev-{pid}-{generation}", item.name));
                    if fs::symlink_metadata(&candidate).is_err() {
                        break candidate;
                    }
                };
                if meta.file_type().is_symlink() {
                    let link_target = fs::read_link(&item.target)?;
                    platform::durable::symlink(&link_target, &prev)?;
                } else if cfg!(windows) {
                    // Avoid NTFS hard-link sharing of a loaded DLL's image-section lock (`cl-1446`).
                    fs::copy(&item.target, &prev)?;
                } else {
                    fs::hard_link(&item.target, &prev)
                        .or_else(|_| fs::copy(&item.target, &prev).map(drop))?;
                }
                backups.push(StrassenBackup {
                    target: item.target.clone(),
                    previous: Some(prev),
                });
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                backups.push(StrassenBackup {
                    target: item.target.clone(),
                    previous: None,
                });
            }
            Err(e) => return Err(e),
        }
    }
    Ok(backups)
}

/// Best-effort cleanup of backup files created by [`backup_strassen_targets`] after a swap
/// succeeds, plus any unlocked stale `.<name>.prev-*` / `.<name>-previous` files beside targets.
pub(super) fn cleanup_strassen_backups(backups: &[StrassenBackup]) {
    for backup in backups {
        if let Some(prev) = &backup.previous {
            let _ = fs::remove_file(prev);
        }
        if let (Some(parent), Some(name)) = (
            backup.target.parent(),
            backup.target.file_name().and_then(|n| n.to_str()),
        ) {
            prune_stale_strassen_backups(parent, name);
        }
    }
}

/// Atomically swaps every prepared Strassen item in order using `platform::durable::replace_program`
/// (and atomic temp-symlink rename for symlinks). Rolls back all already-swapped files on error.
pub(super) fn swap_strassen_items(items: &[StrassenSwapItem], backups: &[StrassenBackup]) -> io::Result<()> {
    for (idx, item) in items.iter().enumerate() {
        let swapped = (|| -> io::Result<()> {
            if let Some(link_target) = &item.symlink_target {
                let dir = item.target.parent().ok_or_else(|| invalid("symlink target has no parent"))?;
                let temp = dir.join(format!(
                    ".{}.{}.link",
                    item.name,
                    hex(&super::identity::random::<6>()?)
                ));
                platform::durable::symlink(Path::new(link_target), &temp)?;
                if let Err(error) = fs::rename(&temp, &item.target) {
                    let _ = fs::remove_file(&temp);
                    return Err(error);
                }
                platform::durable::sync_dir(dir).map_err(io::Error::from)?;
            } else {
                platform::durable::replace_program(&item.target, &item.staged)?;
                if let Some(dir) = item.target.parent() {
                    platform::durable::sync_dir(dir).map_err(io::Error::from)?;
                }
            }
            Ok(())
        })();
        if let Err(error) = swapped {
            if let Err(rollback) = restore_strassen_backups(&backups[..=idx]) {
                tracing::error!("strassen mid-bundle rollback failed after {error}: {rollback}");
            }
            return Err(error);
        }
    }
    Ok(())
}

/// Restores backed-up Strassen targets in reverse order (renaming generation backups back over
/// existing targets, using `replace_program` fallback for loaded Windows DLLs, and removing newly
/// created ones).
fn restore_strassen_backups(backups: &[StrassenBackup]) -> io::Result<()> {
    let mut first_error = None;
    for backup in backups.iter().rev() {
        let res = match &backup.previous {
            Some(prev) => match fs::rename(prev, &backup.target) {
                Ok(()) => {
                    if let Some(dir) = backup.target.parent() {
                        let _ = platform::durable::sync_dir(dir);
                    }
                    Ok(())
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
                Err(_) => {
                    let replaced = platform::durable::replace_program(&backup.target, prev);
                    if replaced.is_ok() {
                        let _ = fs::remove_file(prev);
                        if let Some(dir) = backup.target.parent() {
                            let _ = platform::durable::sync_dir(dir);
                        }
                    }
                    replaced
                }
            },
            None => match fs::remove_file(&backup.target) {
                Ok(()) => {
                    if let Some(dir) = backup.target.parent() {
                        let _ = platform::durable::sync_dir(dir);
                    }
                    Ok(())
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
                Err(e) => Err(e),
            },
        };
        if let Err(error) = res {
            if first_error.is_none() {
                first_error = Some(error);
            }
        }
    }
    match first_error {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

/// Commit requested machine settings together through the shared `api::config::set_key` writer,
/// preserving other fields/comments (`cl-1380`). Zero removes `machine.gpu_memory_limit`.
fn write_machine_settings(path: &Path, limit: Option<u64>, mode: Option<api::config::MachineMode>) -> io::Result<()> {
    let parent = path.parent().unwrap_or(Path::new("."));
    let home = platform::paths::Home::at(parent);
    if let Some(limit) = limit {
        let value = (limit > 0).then(|| limit.to_string());
        api::config::set_key(&home, "machine.gpu_memory_limit", value.as_deref())
            .map_err(|e| invalid(&e.message))?;
    }
    if let Some(mode) = mode {
        api::config::set_key(&home, "machine.mode", Some(mode.name()))
            .map_err(|e| invalid(&e.message))?;
    }
    Ok(())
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

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_request() -> Request {
        Request {
            operation: "op-test-1".into(),
            pin: None,
            cozy: None,
            gpu_memory_limit: None,
            mode: None,
            binary: None,
            source: None,
            strassen: None,
            by_hand: false,
            notes: vec![],
        }
    }

    #[test]
    fn strassen_dylib_staging_lib_dir_and_target_validation() {
        assert!(is_strassen_stage_file("libvarena.dylib"));
        assert!(is_strassen_stage_file("strassen_kernels_apple.metallib"));
        for rejected in [
            "libevil.dylib",
            "evil.metallib",
            "strassen_kernels_other.metallib",
            "../libvarena.dylib",
            "../strassen_kernels_apple.metallib",
            "libstrassen_kernels_sm89.dylib",
        ] {
            assert!(
                !is_strassen_stage_file(rejected),
                "expected {rejected} to be rejected from single-file staging"
            );
        }

        let dir = tempfile::tempdir().unwrap();
        let bin_dir = dir.path().join("bin");
        let split_dir = dir.path().join("lib/cozy/strassen");
        let flat_dir = dir.path().join("lib");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&split_dir).unwrap();

        // When flat `../lib` holds `libvarena.dylib` and split does not, `strassen_lib_dir` selects flat.
        fs::write(flat_dir.join("libvarena.dylib"), b"dylib").unwrap();
        let mut paths = Paths::new(&dir.path().join("engine"), dir.path());
        paths.strassen_bin = Some(bin_dir.clone());
        #[cfg(unix)]
        assert_eq!(
            paths.strassen_lib_dir().unwrap(),
            fs::canonicalize(&flat_dir).unwrap()
        );

        // Removing `libvarena.dylib` and placing `strassen_kernels_apple.metallib` in flat `../lib`
        // also selects flat `../lib`.
        fs::remove_file(flat_dir.join("libvarena.dylib")).unwrap();
        fs::write(flat_dir.join("strassen_kernels_apple.metallib"), b"MTLBtest").unwrap();
        #[cfg(unix)]
        assert_eq!(
            paths.strassen_lib_dir().unwrap(),
            fs::canonicalize(&flat_dir).unwrap()
        );

        // Once split holds `libvarena.dylib`, `strassen_lib_dir` prefers split.
        fs::write(split_dir.join("libvarena.dylib"), b"dylib").unwrap();
        #[cfg(unix)]
        assert_eq!(
            paths.strassen_lib_dir().unwrap(),
            fs::canonicalize(&split_dir).unwrap()
        );

        // `strassen_target` routes valid macOS dylibs and `strassen_kernels_apple.metallib`
        // to the library dir and refuses traversal/sidecars.
        for lib in ["libvarena.dylib", "strassen_kernels_apple.metallib"] {
            let target = paths
                .strassen_target(lib, platform::release::StrassenFileKind::Library)
                .unwrap();
            assert_eq!(target.file_name().and_then(|n| n.to_str()), Some(lib));
            #[cfg(unix)]
            assert_eq!(target.parent().unwrap(), fs::canonicalize(&split_dir).unwrap());
        }
        for bad in [
            "../libvarena.dylib",
            "../strassen_kernels_apple.metallib",
            "sub/libvarena.dylib",
            "libstrassen_kernels_sm89.dylib",
            "strassen_kernels_other.metallib",
        ] {
            assert!(
                paths
                    .strassen_target(bad, platform::release::StrassenFileKind::Library)
                    .is_err(),
                "expected strassen_target to refuse {bad}"
            );
        }

        // `check_metallib_header` accepts valid MTLB magic and rejects corrupt or truncated payloads.
        let valid_metallib = dir.path().join("valid.metallib");
        let invalid_metallib = dir.path().join("invalid.metallib");
        let truncated_metallib = dir.path().join("truncated.metallib");
        let empty_metallib = dir.path().join("empty.metallib");
        fs::write(&valid_metallib, b"MTLB\x00\x00\x01\x00").unwrap();
        fs::write(&invalid_metallib, b"\x7fELF\x02\x01\x01\x00").unwrap();
        fs::write(&truncated_metallib, b"MTL").unwrap();
        fs::write(&empty_metallib, b"").unwrap();
        assert!(super::super::binary::check_metallib_header(&valid_metallib).is_ok());
        assert!(super::super::binary::check_metallib_header(&invalid_metallib).is_err());
        assert!(super::super::binary::check_metallib_header(&truncated_metallib).is_err());
        assert!(super::super::binary::check_metallib_header(&empty_metallib).is_err());
    }

    fn host_version_binary() -> Option<PathBuf> {
        for candidate in ["/bin/uname", "/usr/bin/uname", "/bin/ls", "/usr/bin/ls", "/usr/bin/env"] {
            let path = Path::new(candidate);
            if path.is_file() && super::super::binary::check_strassen_executable(path, &[]).is_ok() {
                return Some(path.to_path_buf());
            }
        }
        None
    }

    #[test]
    fn updates_strassen_only_zero_restart_hotswap_and_sidecar_protection() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let Some(host_bin) = host_version_binary() else {
            // Non-GNU environment without a `--version` ELF binary.
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let engine_dir = dir.path().join("engine");
        let store_dir = dir.path().join("store");
        let bin_dir = dir.path().join("bin");
        let lib_dir = dir.path().join("lib/cozy/strassen");
        fs::create_dir_all(&engine_dir).unwrap();
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&lib_dir).unwrap();

        // Install an initial `libvarena.so` runtime library and a protected per-SM CUDA sidecar.
        const LIB: &str = "libvarena.so";
        let initial_bytes = b"initial-old-libvarena";
        fs::write(lib_dir.join(LIB), initial_bytes).unwrap();
        let sidecar_path = lib_dir.join("libstrassen_kernels_sm89.so");
        let sidecar_bytes = b"protected-cuda-sidecar-bytes";
        fs::write(&sidecar_path, sidecar_bytes).unwrap();

        let store = crate::storage::open(&store_dir).unwrap();
        let engine = crate::execution::Engine::open(&engine_dir, store).unwrap();
        let paths = Paths::new(&engine_dir, dir.path()).with_strassen_dirs(bin_dir.clone(), lib_dir.clone());
        let updates = Updates::open(paths, engine, None, None).unwrap();
        updates
            .commit_and_ready(|| {}, |_| panic!("exit must never be called"))
            .unwrap();

        let restarts = Arc::new(AtomicUsize::new(0));
        let retires = Arc::new(AtomicUsize::new(0));
        {
            let restarts = restarts.clone();
            updates.on_restart(Arc::new(move |_| {
                restarts.fetch_add(1, Ordering::SeqCst);
            }));
        }
        {
            let retires = retires.clone();
            updates.on_retire_native(Arc::new(move || {
                retires.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }));
        }

        // Sidecar and traversal staging must be explicitly refused with 400 strassen_sidecar_protected.
        for forbidden in ["libstrassen_kernels_sm89.so", "strassen_kernels_sm120.dll", "../libvarena.so"] {
            let mut cursor = io::Cursor::new(b"evil");
            let (code, msg) = updates.stage(forbidden, &mut cursor).unwrap_err();
            assert_eq!(code, 400, "expected 400 for {forbidden}");
            assert!(
                msg.contains("strassen_sidecar_protected"),
                "expected strassen_sidecar_protected for {forbidden}, got: {msg}"
            );
        }

        // Stage a real host native binary as `libvarena.so` and execute zero-restart hot-swap.
        let new_bytes = fs::read(&host_bin).unwrap();
        let (sha, len) = updates
            .stage(LIB, &mut io::Cursor::new(&new_bytes))
            .unwrap();
        assert_eq!(len, new_bytes.len() as u64);

        let mut req = empty_request();
        req.operation = "op-strassen-hotswap-1".into();
        req.strassen = Some(Choice {
            file: LIB.into(),
            sha256: sha.clone(),
            ..Default::default()
        });
        updates.request(req, |_| panic!("exit must never be called")).unwrap();

        // Wait for background update thread to settle (bounded 10s).
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let final_status = loop {
            if let Some(st) = updates.update("op-strassen-hotswap-1") {
                if st.terminal() {
                    break st;
                }
            }
            assert!(std::time::Instant::now() < deadline, "strassen update timed out");
            std::thread::sleep(std::time::Duration::from_millis(20));
        };

        assert_eq!(final_status.state, "succeeded", "error: {}", final_status.error);
        assert_eq!(final_status.to.strassen_sha256, sha);
        assert_eq!(updates.strassen_sha256(), sha);
        assert_eq!(restarts.load(Ordering::SeqCst), 0, "strassen-only update must NOT restart Engine");
        assert_eq!(retires.load(Ordering::SeqCst), 1, "idle native executors must be retired once");
        assert_eq!(fs::read(lib_dir.join(LIB)).unwrap(), new_bytes);
        let backup_prefix = format!(".{LIB}.prev-");
        let backup_files: Vec<PathBuf> = fs::read_dir(&lib_dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with(&backup_prefix))
            })
            .collect();
        assert_eq!(backup_files.len(), 1, "expected one generation-stamped backup file");
        assert_eq!(fs::read(&backup_files[0]).unwrap(), initial_bytes);
        assert_eq!(fs::read(&sidecar_path).unwrap(), sidecar_bytes, "CUDA sidecar must never be modified");

        // Re-submitting the identical digest is an idempotent no-op (no retirement or restart).
        let mut req2 = empty_request();
        req2.operation = "op-strassen-hotswap-2".into();
        req2.strassen = Some(Choice {
            file: LIB.into(),
            sha256: sha.clone(),
            ..Default::default()
        });
        updates.request(req2, |_| panic!("exit must never be called")).unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let noop_status = loop {
            if let Some(st) = updates.update("op-strassen-hotswap-2") {
                if st.terminal() {
                    break st;
                }
            }
            assert!(std::time::Instant::now() < deadline, "idempotent strassen update timed out");
            std::thread::sleep(std::time::Duration::from_millis(20));
        };
        assert_eq!(noop_status.state, "succeeded");
        assert_eq!(retires.load(Ordering::SeqCst), 1, "identical digest must not retire executors again");
        assert_eq!(restarts.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn strassen_bundle_rollback_restores_previous_and_deletes_new_on_mid_bundle_error() {
        let dir = tempfile::tempdir().unwrap();
        let bin_dir = dir.path().join("bin");
        let stage_dir = dir.path().join("stage");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&stage_dir).unwrap();

        let target_existing = bin_dir.join("libexisting.so");
        let target_new = bin_dir.join("libnew.so");
        let target_failing = bin_dir.join("libvarena.so");
        fs::write(&target_existing, b"old-lib").unwrap();

        let staged_existing = stage_dir.join("libexisting.so");
        let staged_new = stage_dir.join("libnew.so");
        let staged_missing = stage_dir.join("missing-libvarena.so");
        fs::write(&staged_existing, b"new-lib").unwrap();
        fs::write(&staged_new, b"new-libnew").unwrap();

        let items = vec![
            StrassenSwapItem {
                name: "libexisting.so".into(),
                kind: platform::release::StrassenFileKind::Library,
                staged: staged_existing,
                symlink_target: None,
                target: target_existing.clone(),
            },
            StrassenSwapItem {
                name: "libnew.so".into(),
                kind: platform::release::StrassenFileKind::Library,
                staged: staged_new,
                symlink_target: None,
                target: target_new.clone(),
            },
            StrassenSwapItem {
                name: "libvarena.so".into(),
                kind: platform::release::StrassenFileKind::Library,
                staged: staged_missing,
                symlink_target: None,
                target: target_failing,
            },
        ];

        let backups = backup_strassen_targets(&items).unwrap();
        assert!(swap_strassen_items(&items, &backups).is_err(), "missing 3rd staged file must fail");

        // Item 1 rolled back to old bytes; Item 2 (newly created) removed!
        assert_eq!(fs::read(&target_existing).unwrap(), b"old-lib");
        assert!(!target_new.exists(), "newly created file must be removed on mid-bundle rollback");

        // Also test combined `--engine` + `--strassen` rollback via `rollback_pending`.
        let engine_dir = dir.path().join("engine");
        fs::create_dir_all(engine_dir.join("update")).unwrap();
        let paths = Paths::new(&engine_dir, dir.path()).with_strassen_dirs(bin_dir.clone(), bin_dir.clone());
        let prev = bin_dir.join(".libexisting.so-previous");
        fs::write(&prev, b"before-combined").unwrap();
        fs::write(&target_existing, b"after-combined").unwrap();
        write_marker(&paths, STRASSEN_SHA256, &"b".repeat(64)).unwrap();
        let pending = Pending {
            status: Status {
                operation: "op-combined".into(),
                state: "starting".into(),
                ..Default::default()
            },
            binary: None,
            dev: false,
            manual_engine: false,
            manual_strassen: true,
            strassen: Some(StrassenPending {
                backups: vec![StrassenBackup {
                    target: target_existing.clone(),
                    previous: Some(prev),
                }],
                sha256_before: Some("a".repeat(64)),
            }),
        };
        write_json(&paths.update("pending.json"), &pending).unwrap();
        let recovered = rollback_pending(&paths, "new engine crashed").unwrap();
        assert_eq!(recovered, Recovered::Restored);
        assert_eq!(fs::read(&target_existing).unwrap(), b"before-combined");
        assert_eq!(read_marker(&paths, STRASSEN_SHA256).unwrap().as_deref(), Some("a".repeat(64).as_str()));
    }

    #[test]
    fn commit_pending_engine_update_clears_manual_override_markers_on_release() {
        let dir = tempfile::tempdir().unwrap();
        let engine_dir = dir.path().join("engine");
        let store_dir = dir.path().join("store");
        let bin_dir = dir.path().join("bin");
        fs::create_dir_all(engine_dir.join("update")).unwrap();
        fs::create_dir_all(&bin_dir).unwrap();

        let fake_launch = bin_dir.join(BINARY);
        fs::write(&fake_launch, b"fake-cozy").unwrap();

        let store = crate::storage::open(&store_dir).unwrap();
        let engine = crate::execution::Engine::open(&engine_dir, store).unwrap();
        let paths = Paths::new(&engine_dir, dir.path()).with_strassen_dirs(bin_dir.clone(), bin_dir.clone());
        let updates = Updates::open(paths.clone(), engine, None, None).unwrap();

        write_marker(&paths, STRASSEN_SHA256, &"a".repeat(64)).unwrap();
        write_marker(&paths, MANUAL_ENGINE_OVERRIDE, version()).unwrap();
        assert!(updates.has_manual_strassen_override());
        assert!(updates.has_manual_engine_override());

        // Release / rc-dev un-hold (`manual_engine = false`, `manual_strassen = false`) clears
        // both markers cleanly even when automatic pinned kernel backups were co-swapped.
        let pending_release = Pending {
            status: Status {
                operation: "op-release-unhold".into(),
                state: "starting".into(),
                ..Default::default()
            },
            binary: Some(fake_launch),
            dev: false,
            manual_engine: false,
            manual_strassen: false,
            strassen: Some(StrassenPending {
                backups: vec![],
                sha256_before: None,
            }),
        };
        write_json(&paths.update("pending.json"), &pending_release).unwrap();
        updates.commit().unwrap();
        assert!(!updates.has_manual_strassen_override());
        assert!(!updates.has_manual_engine_override());
    }

    #[test]
    fn dev_gated_exact_cuda_sidecar_staging_allows_exact_filenames_and_blocks_non_exact_or_non_dev() {
        let dir = tempfile::tempdir().unwrap();
        let engine_dir = dir.path().join("engine");
        let store_dir = dir.path().join("store");
        let bin_dir = dir.path().join("bin");
        let lib_dir = dir.path().join("lib");
        fs::create_dir_all(&engine_dir).unwrap();
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&lib_dir).unwrap();

        let store = crate::storage::open(&store_dir).unwrap();
        let engine = crate::execution::Engine::open(&engine_dir, store).unwrap();
        let paths = Paths::new(&engine_dir, dir.path()).with_strassen_dirs(bin_dir, lib_dir);
        let updates = Updates::open(paths, engine, None, None).unwrap();

        // Non-dev refuses exact CUDA sidecar staging.
        let (code, msg) = updates
            .stage("libstrassen_kernels_sm120.so", &mut io::Cursor::new(b"elf"))
            .unwrap_err();
        assert_eq!(code, 400);
        assert!(msg.contains("strassen_sidecar_protected"));

        // Enabling `dev = true` (via binary-dev marker) permits exact CUDA sidecar filenames
        // while still rejecting non-exact sidecars and path traversal.
        fs::write(engine_dir.join(DEV), version()).unwrap();
        assert!(updates.allow_dev_sidecar_upload());
        for exact in ["libstrassen_kernels_sm89.so", "libstrassen_kernels_sm120.so", "strassen_kernels_sm120.dll"] {
            let (sha, len) = updates
                .stage(exact, &mut io::Cursor::new(b"dev-sidecar-bytes"))
                .unwrap_or_else(|e| panic!("expected dev stage to allow {exact}: {e:?}"));
            assert_eq!(sha.len(), 64);
            assert_eq!(len, b"dev-sidecar-bytes".len() as u64);
        }
        for rejected in [
            "libstrassen_kernels_sm99.so",
            "libstrassen_kernels_sm89.dylib",
            "../libstrassen_kernels_sm89.so",
            "sub/libstrassen_kernels_sm89.so",
        ] {
            let (code, msg) = updates
                .stage(rejected, &mut io::Cursor::new(b"evil"))
                .unwrap_err();
            assert_eq!(code, 400, "expected 400 for {rejected}");
            assert!(msg.contains("strassen_sidecar_protected"), "got {msg}");
        }
    }

    #[test]
    fn drain_times_out_and_releases_lifecycle_hold_when_admission_stalls() {
        let dir = tempfile::tempdir().unwrap();
        let engine_dir = dir.path().join("engine");
        let store_dir = dir.path().join("store");
        fs::create_dir_all(engine_dir.join("update")).unwrap();

        let store = crate::storage::open(&store_dir).unwrap();
        let engine = crate::execution::Engine::open(&engine_dir, store).unwrap();
        let lifecycle = super::super::lifecycle::Lifecycle::open(
            engine_dir.join("idle.json"),
            true,
            true,
            super::super::lifecycle::IDLE_GRACE_MS,
            false,
        )
        .unwrap();
        let paths = Paths::new(&engine_dir, dir.path());
        let updates = Updates::open(paths, engine, Some(lifecycle.clone()), None).unwrap();

        // Hold an in-flight admission, then drop it on a background thread: drain waits cleanly
        // until active work completes (cl-1376: no 10-min update_drain_timeout kill).
        let admission = lifecycle.admit().unwrap();
        let engine_notify = updates.engine.clone();
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(40));
            drop(admission);
            engine_notify.notify_activity();
        });
        let activation = updates
            .drain()
            .expect("drain must wait for active admission and succeed once released");
        releaser.join().unwrap();
        assert!(lifecycle.holding());
        drop(activation);
        assert!(!lifecycle.holding());
    }

    #[test]
    fn repeated_strassen_backups_never_collide_on_leftover_previous_files() {
        let dir = tempfile::tempdir().unwrap();
        let lib_dir = dir.path().join("lib");
        let stage_dir = dir.path().join("stage");
        fs::create_dir_all(&lib_dir).unwrap();
        fs::create_dir_all(&stage_dir).unwrap();

        let target = lib_dir.join("strassen_kernels_sm89.dll");
        fs::write(&target, b"dll-v1").unwrap();
        // Simulate a leftover legacy fixed `.name-previous` file that cannot collide with the new
        // generation-stamped scheme (and gets pruned when unlocked).
        let legacy = lib_dir.join(".strassen_kernels_sm89.dll-previous");
        fs::write(&legacy, b"legacy-prev").unwrap();

        let staged1 = stage_dir.join("v2.dll");
        fs::write(&staged1, b"dll-v2").unwrap();
        let items1 = vec![StrassenSwapItem {
            name: "strassen_kernels_sm89.dll".into(),
            kind: platform::release::StrassenFileKind::Library,
            staged: staged1,
            symlink_target: None,
            target: target.clone(),
        }];
        let b1 = backup_strassen_targets(&items1).unwrap();
        let prev1 = b1[0].previous.clone().unwrap();
        assert!(
            prev1
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with(".strassen_kernels_sm89.dll.prev-")
        );
        assert!(!legacy.exists(), "unlocked legacy -previous file must be pruned");
        swap_strassen_items(&items1, &b1).unwrap();

        // Simulate Windows refusing to delete `prev1` while an executor still maps it (skip cleanup
        // and leave a pre-existing directory/file at `prev1`), then run a second swap immediately:
        // backup_strassen_targets MUST pick a distinct generation name instead of failing with
        // `swap_backup_failed`.
        let staged2 = stage_dir.join("v3.dll");
        fs::write(&staged2, b"dll-v3").unwrap();
        let items2 = vec![StrassenSwapItem {
            name: "strassen_kernels_sm89.dll".into(),
            kind: platform::release::StrassenFileKind::Library,
            staged: staged2,
            symlink_target: None,
            target: target.clone(),
        }];
        let b2 = backup_strassen_targets(&items2).unwrap();
        let prev2 = b2[0].previous.clone().unwrap();
        assert_ne!(prev1, prev2, "subsequent swap must use a fresh generation backup name");
        swap_strassen_items(&items2, &b2).unwrap();
        cleanup_strassen_backups(&b2);

        assert_eq!(fs::read(&target).unwrap(), b"dll-v3");
        assert!(!prev1.exists());
        assert!(!prev2.exists());
    }

    fn wait_terminal(updates: &Updates, operation: &str) -> Status {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            if let Some(status) = updates.update(operation) {
                if status.terminal() {
                    return status;
                }
            }
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for update {operation} to reach terminal state (current: {:?})",
                updates.update(operation).map(|s| s.state),
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }

    fn noop_cozy_request(operation: &str) -> Request {
        Request { operation: operation.into(), cozy: Some(version().into()), ..empty_request() }
    }

    fn queued_entry(operation: &str, state: &str) -> Queued {
        let mut status = Status { operation: operation.into(), ..Default::default() };
        status.enter(state);
        Queued { request: noop_cozy_request(operation), status }
    }

    fn open_test_updates(dir: &Path, paths: Paths) -> Arc<Updates> {
        let store = crate::storage::open(&dir.join("store")).unwrap();
        let engine = crate::execution::Engine::open(&dir.join("engine"), store).unwrap();
        Updates::open(paths, engine, None, None).unwrap()
    }

    #[test]
    fn queued_updates_drain_after_boot_commit_and_ready() {
        let dir = tempfile::tempdir().unwrap();
        let (engine_dir, bin_dir) = (dir.path().join("engine"), dir.path().join("bin"));
        fs::create_dir_all(engine_dir.join("update")).unwrap();
        fs::create_dir_all(&bin_dir).unwrap();
        let fake_launch = bin_dir.join(BINARY);
        fs::write(&fake_launch, b"fake-cozy").unwrap();
        let paths = Paths::new(&engine_dir, dir.path()).with_strassen_dirs(bin_dir.clone(), bin_dir);

        // Simulate a restarted service booting with an uncommitted activation (`pending.json` +
        // `status.json` in `"starting"`) and an update already persisted in `queued.json`.
        let mut boot_status = Status { operation: "op-boot-1".into(), ..Default::default() };
        boot_status.enter("starting");
        let pending = Pending {
            status: boot_status.clone(),
            binary: Some(fake_launch),
            dev: false,
            manual_engine: false,
            manual_strassen: false,
            strassen: None,
        };
        write_json(&paths.update("status.json"), &boot_status).unwrap();
        write_json(&paths.update("pending.json"), &pending).unwrap();
        write_json(&paths.update("queued.json"), &[queued_entry("op-persisted-2", "queued")]).unwrap();

        let updates = open_test_updates(dir.path(), paths.clone());
        // An update arriving before readiness + boot commit must queue without racing `pending.json`.
        let during_boot = updates.request(noop_cozy_request("op-during-boot-3"), |_| panic!("exit")).unwrap();
        assert_eq!(during_boot.state, "queued");
        assert!(paths.update("pending.json").is_file());

        let mut callback_ran = false;
        updates
            .commit_and_ready(
                || {
                    callback_ran = true;
                    assert!(!paths.update("pending.json").exists(), "pending.json must be removed first");
                },
                |_| panic!("exit"),
            )
            .unwrap();
        assert!(callback_ran);
        assert_eq!(wait_terminal(&updates, "op-persisted-2").state, "succeeded");
        assert_eq!(wait_terminal(&updates, "op-during-boot-3").state, "succeeded");
        assert_eq!(updates.update("op-boot-1").unwrap().state, "succeeded");
        assert!(updates.current().is_none());
        assert!(read_json::<Vec<Queued>>(&paths.update("queued.json")).unwrap_or_default().is_empty());

        updates.request(noop_cozy_request("op-after-ready-4"), |_| panic!("exit")).unwrap();
        assert_eq!(wait_terminal(&updates, "op-after-ready-4").state, "succeeded");
    }

    #[test]
    fn queued_update_drains_on_boot_without_pending_activation() {
        let dir = tempfile::tempdir().unwrap();
        let engine_dir = dir.path().join("engine");
        fs::create_dir_all(engine_dir.join("update")).unwrap();
        let paths = Paths::new(&engine_dir, dir.path());

        let mut crashed = Status { operation: "op-crashed-1".into(), ..Default::default() };
        crashed.enter("preparing");
        write_json(&paths.update("status.json"), &crashed).unwrap();
        write_json(&paths.update("queued.json"), &[queued_entry("op-queued-2", "queued")]).unwrap();

        let updates = open_test_updates(dir.path(), paths.clone());
        assert_eq!(updates.update("op-crashed-1").unwrap().state, "failed");
        assert_eq!(
            updates.current().map(|s| (s.operation, s.state)),
            Some(("op-queued-2".into(), "queued".into()))
        );

        updates.commit_and_ready(|| {}, |_| panic!("exit")).unwrap();
        assert_eq!(wait_terminal(&updates, "op-queued-2").state, "succeeded");
        assert!(updates.current().is_none());
        assert!(read_json::<Vec<Queued>>(&paths.update("queued.json")).unwrap_or_default().is_empty());
    }

    #[test]
    fn canceling_queued_update_does_not_block_subsequent_updates() {
        let dir = tempfile::tempdir().unwrap();
        let engine_dir = dir.path().join("engine");
        fs::create_dir_all(engine_dir.join("update")).unwrap();
        let paths = Paths::new(&engine_dir, dir.path());

        // Legacy dead canceled entry on disk is migrated to `ended.json` on open.
        write_json(&paths.update("queued.json"), &[queued_entry("op-legacy-canceled", "canceled")]).unwrap();
        let updates = open_test_updates(dir.path(), paths.clone());
        assert_eq!(updates.update("op-legacy-canceled").unwrap().state, "canceled");
        assert!(updates.current().is_none());

        let queued = updates.request(noop_cozy_request("op-cancel-me"), |_| panic!("exit")).unwrap();
        assert_eq!(queued.state, "queued");
        assert_eq!(updates.cancel("op-cancel-me").unwrap().state, "canceled");
        assert_eq!(updates.update("op-cancel-me").unwrap().state, "canceled");
        assert_eq!(updates.cancel("op-cancel-me").unwrap().state, "canceled");
        assert!(updates.current().is_none());
        assert!(read_json::<Vec<Queued>>(&paths.update("queued.json")).unwrap_or_default().is_empty());

        updates.commit_and_ready(|| {}, |_| panic!("exit")).unwrap();
        updates.request(noop_cozy_request("op-after-cancel"), |_| panic!("exit")).unwrap();
        assert_eq!(wait_terminal(&updates, "op-after-cancel").state, "succeeded");
    }

    #[test]
    fn concurrent_request_and_commit_and_ready_never_stalls_in_queue() {
        for iter in 0..8 {
            let dir = tempfile::tempdir().unwrap();
            let engine_dir = dir.path().join("engine");
            fs::create_dir_all(&engine_dir).unwrap();
            let updates = open_test_updates(dir.path(), Paths::new(&engine_dir, dir.path()));

            let barrier = Arc::new(std::sync::Barrier::new(2));
            let op = format!("op-race-{iter}");
            let (updates_req, barrier_req, op_req) = (updates.clone(), barrier.clone(), op.clone());
            let submitter = std::thread::spawn(move || {
                barrier_req.wait();
                updates_req.request(noop_cozy_request(&op_req), |_| panic!("exit")).unwrap()
            });

            barrier.wait();
            updates.commit_and_ready(|| {}, |_| panic!("exit")).unwrap();
            let _ = submitter.join().unwrap();
            assert_eq!(wait_terminal(&updates, &op).state, "succeeded");
        }
    }

    #[test]
    fn failed_boot_commit_unwedges_queue_and_reports_diagnostic() {
        let dir = tempfile::tempdir().unwrap();
        let engine_dir = dir.path().join("engine");
        fs::create_dir_all(engine_dir.join("update")).unwrap();
        let paths = Paths::new(&engine_dir, dir.path());
        let mut boot_status = Status { operation: "op-boot-blocked".into(), ..Default::default() };
        boot_status.enter("preparing");
        let pending = Pending {
            status: boot_status.clone(), binary: None, dev: false,
            manual_engine: false, manual_strassen: false, strassen: None,
        };
        write_json(&paths.update("status.json"), &boot_status).unwrap();
        write_json(&paths.update("pending.json"), &pending).unwrap();
        write_json(&paths.update("queued.json"), &[queued_entry("op-persisted-queued", "queued")]).unwrap();

        let updates = open_test_updates(dir.path(), paths.clone());
        assert_eq!(updates.request(noop_cozy_request("op-during-boot"), |_| panic!("exit")).unwrap().state, "queued");
        let mut callback_ran = false;
        let err = updates.commit_and_ready(|| callback_ran = true, |_| panic!("exit")).expect_err("invalid pending must fail");
        assert!(callback_ran && err.to_string().contains("cannot commit"));
        assert!(updates.update("op-boot-blocked").unwrap().error.starts_with("update_commit_blocked:"));
        for op in ["op-persisted-queued", "op-during-boot"] {
            let st = updates.update(op).unwrap();
            assert_eq!(st.state, "failed");
            assert!(st.error.starts_with("update_commit_blocked:"));
        }
        assert!(read_json::<Vec<Queued>>(&paths.update("queued.json")).unwrap_or_default().is_empty());
        let (code, msg) = updates.request(noop_cozy_request("op-after-blocked"), |_| panic!("exit")).expect_err("refused");
        assert!(code == 409 && msg.starts_with("update_commit_blocked:"));
    }

    #[test]
    fn legacy_pending_json_with_sdk_before_deserializes() {
        let raw = serde_json::json!({
            "status": Status { operation: "op-legacy".into(), state: "starting".into(), ..Default::default() },
            "sdk_before": null,
            "binary": null,
            "dev": false,
        });
        let pending: Pending = serde_json::from_value(raw).expect("legacy pending.json must deserialize");
        assert_eq!(pending.status.operation, "op-legacy");
        assert!(pending.binary.is_none());
    }

    #[test]
    fn sealed_vault_drain_waits_for_active_runs_and_redacts_status_json() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::storage::open(&dir.path().join("store")).unwrap();
        let service = crate::service::Service::open_with_options(
            &dir.path().join("service"),
            &dir.path().join("generations"),
            1,
            store,
            false,
            api::config::EncryptObjects::Ephemeral,
            false,
            crate::sealed_vault::no_swap,
            false,
        )
        .unwrap();
        let engine = service.engine.clone();
        let vault = engine
            .sealed_vault()
            .expect("EncryptObjects::Ephemeral must enable sealed vault");

        let worker_spki = [0x42u8; 32];
        let (scope_a, key_a) = project_vault::wrap::worker_project_root_from_raw(
            &[0x11u8; 32],
            "canary_proj_alpha_secret",
            1,
        )
        .unwrap()
        .derive_scope(&worker_spki)
        .unwrap();
        let (scope_b, key_b) = project_vault::wrap::worker_project_root_from_raw(
            &[0x22u8; 32],
            "canary_proj_beta_secret",
            1,
        )
        .unwrap()
        .derive_scope(&worker_spki)
        .unwrap();

        let actor_a = "actor-canary-alpha";
        let actor_b = "actor-canary-beta";
        vault.unlock_scope(&scope_a, *key_a.as_bytes(), actor_a).unwrap();
        vault.unlock_scope(&scope_b, *key_b.as_bytes(), actor_b).unwrap();

        let req_a = "req-canary-secret-alpha-998877";
        let req_b = "req-canary-secret-beta-665544";
        let req_child = "req-canary-secret-child-332211";
        let pkg_a = "acme/canary-secret-pkg-alpha";
        let pkg_b = "acme/canary-secret-pkg-beta";

        let exec_a = crate::sealed_vault::within_scope(scope_a.clone(), || {
            let accepted = engine
                .accept_runs(
                    actor_a,
                    vec![crate::journal::Accepting {
                        id: req_a,
                        digest: "sha256:canary-a",
                        invocation: crate::journal::Invocation {
                            package: pkg_a.into(),
                            entrypoint: "generate".into(),
                            ..Default::default()
                        },
                        objects: &[],
                        spec: b"{}",
                    }],
                    false,
                )
                .unwrap();
            let rec = accepted.into_iter().next().unwrap().unwrap().0;
            assert!(engine.claim_for_test(&rec.id).unwrap());
            rec
        });

        let exec_b = crate::sealed_vault::within_scope(scope_b.clone(), || {
            let accepted = engine
                .accept_runs(
                    actor_b,
                    vec![crate::journal::Accepting {
                        id: req_b,
                        digest: "sha256:canary-b",
                        invocation: crate::journal::Invocation {
                            package: pkg_b.into(),
                            entrypoint: "generate".into(),
                            ..Default::default()
                        },
                        objects: &[],
                        spec: b"{}",
                    }],
                    false,
                )
                .unwrap();
            let rec = accepted.into_iter().next().unwrap().unwrap().0;
            assert!(engine.claim_for_test(&rec.id).unwrap());
            rec
        });

        // Also start an ephemeral child in RunTable under `exec_a`: while `exec_a` is active, it
        // must NOT double-count `exec_a`, and if `exec_a` finishes before the child unwinds, the
        // unwinding child must STILL keep `running()` non-empty.
        let child_a = crate::sealed_vault::within_scope(scope_a.clone(), || {
            let (child, _) = engine
                .accept_child(
                    actor_a,
                    req_child,
                    "sha256:canary-child",
                    crate::journal::Invocation {
                        package: pkg_a.into(),
                        entrypoint: "child_step".into(),
                        parent: exec_a.id.clone(),
                        ..Default::default()
                    },
                    &exec_a,
                    None,
                )
                .unwrap();
            assert!(engine.claim_for_test(&child.id).unwrap());
            child
        });

        let engine_dir = dir.path().join("engine");
        fs::create_dir_all(engine_dir.join("update")).unwrap();
        let lifecycle = super::super::lifecycle::Lifecycle::open(
            engine_dir.join("idle.json"),
            true,
            true,
            super::super::lifecycle::IDLE_GRACE_MS,
            false,
        )
        .unwrap();
        let paths = Paths::new(&engine_dir, dir.path());
        let updates = Updates::open(paths.clone(), engine.clone(), Some(lifecycle), None).unwrap();
        {
            let mut initial = Status {
                operation: "op-sealed-drain-test".into(),
                ..Default::default()
            };
            initial.enter("waiting");
            updates.record("status.json", &initial).unwrap();
            updates.state.lock().unwrap().status = Some(initial);
        }

        // Unscoped caller (just like the `"runtime-update"` background thread) sees both active
        // sealed runs via opaque placeholders — and NEVER raw request/scope/package strings.
        assert_eq!(updates.running(), vec!["sealed:1", "sealed:2"]);
        // Even if called inside an enclosing scope, machine-wide drain still counts every scope.
        assert_eq!(
            crate::sealed_vault::within_scope(scope_a.clone(), || updates.running()),
            vec!["sealed:1", "sealed:2"]
        );

        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let updates_bg = updates.clone();
        let drainer = std::thread::spawn(move || {
            let res = updates_bg.drain().map(|_| ());
            let _ = done_tx.send(res);
        });

        // Wait until `drain()` persists `waiting_activation` into `update/status.json`.
        let status_path = paths.update("status.json");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let mid_raw = loop {
            if let Ok(raw) = fs::read_to_string(&status_path) {
                if let Ok(st) = serde_json::from_str::<Status>(&raw) {
                    if st.state == "waiting_activation" && st.waiting_on == vec!["sealed:1", "sealed:2"] {
                        break raw;
                    }
                }
            }
            assert!(
                std::time::Instant::now() < deadline,
                "drain did not enter waiting_activation with 2 sealed placeholders"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        assert!(
            done_rx.recv_timeout(std::time::Duration::from_millis(60)).is_err(),
            "drain MUST block while sealed-vault runs are active"
        );

        let forbidden_secrets = [
            req_a,
            req_b,
            req_child,
            scope_a.as_str(),
            scope_b.as_str(),
            "canary_proj_alpha_secret",
            "canary_proj_beta_secret",
            pkg_a,
            pkg_b,
            actor_a,
            actor_b,
        ];
        for secret in forbidden_secrets {
            assert!(
                !mid_raw.contains(secret),
                "plaintext status.json leaked sealed metadata {secret:?}: {mid_raw}"
            );
        }

        // Requesting cancellation on a `Starting` run keeps it draining until it settles.
        crate::sealed_vault::within_scope(scope_b.clone(), || {
            let canceling = engine.cancel(&exec_b.id, actor_b).unwrap();
            assert_eq!(canceling.state, crate::journal::State::Starting);
        });
        assert_eq!(updates.running(), vec!["sealed:1", "sealed:2"]);

        // Settle run B: count drops from 2 -> 1, drain MUST stay blocked on run A (+ child A).
        crate::sealed_vault::within_scope(scope_b.clone(), || {
            let settled = engine
                .fail_unstarted(&exec_b.id, "canceled", "run b settled")
                .unwrap();
            assert_eq!(settled.state, crate::journal::State::Canceled);
        });
        assert_eq!(updates.running(), vec!["sealed:1"]);
        let mid_one_deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            if let Ok(raw) = fs::read_to_string(&status_path) {
                if let Ok(st) = serde_json::from_str::<Status>(&raw) {
                    if st.state == "waiting_activation"
                        && st.waiting_on == vec!["sealed:1"]
                        && st.history.last().is_some_and(|step| step.total == 2 && step.completed == 1)
                    {
                        for secret in forbidden_secrets {
                            assert!(
                                !raw.contains(secret),
                                "mid-drain status.json leaked sealed metadata {secret:?}: {raw}"
                            );
                        }
                        break;
                    }
                }
            }
            assert!(
                std::time::Instant::now() < mid_one_deadline,
                "drain did not update status.json after run B settled"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(
            done_rx.recv_timeout(std::time::Duration::from_millis(60)).is_err(),
            "drain MUST stay blocked while 1 sealed-vault run remains active"
        );

        // Settle root A while its in-memory RunTable child is STILL active: drain MUST stay blocked
        // until the unwinding ephemeral child also finishes!
        crate::sealed_vault::within_scope(scope_a.clone(), || {
            engine.fail_unstarted(&exec_a.id, "canceled", "root stopped").unwrap();
        });
        assert_eq!(updates.running(), vec!["sealed:1"]);
        assert!(
            done_rx.recv_timeout(std::time::Duration::from_millis(60)).is_err(),
            "drain MUST stay blocked while an in-memory sealed RunTable child is still active"
        );

        // Settle the unwinding child: running() becomes empty and drain() completes cleanly!
        crate::sealed_vault::within_scope(scope_a.clone(), || {
            engine.fail_unstarted(&child_a.id, "canceled", "child unwound").unwrap();
        });
        assert!(updates.running().is_empty());

        done_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("drain must complete once all sealed runs settle")
            .expect("drain must succeed");
        drainer.join().unwrap();

        let final_raw = fs::read_to_string(&status_path).unwrap();
        let final_status: Status = serde_json::from_str(&final_raw).unwrap();
        assert!(final_status.waiting_on.is_empty());
        assert_eq!(
            final_status.history.last().map(|s| s.state.as_str()),
            Some("activating")
        );
        for secret in forbidden_secrets {
            assert!(
                !final_raw.contains(secret),
                "post-drain plaintext status.json leaked sealed metadata {secret:?}: {final_raw}"
            );
        }
    }

    #[test]
    fn unscoped_running_preserves_caller_ids_and_drains_unwinding_run_table_children() {
        let dir = tempfile::tempdir().unwrap();
        let engine_dir = dir.path().join("engine");
        let store = crate::storage::open(&dir.path().join("store")).unwrap();
        let engine = crate::execution::Engine::open(&engine_dir, store).unwrap();
        let updates = Updates::open(Paths::new(&engine_dir, dir.path()), engine.clone(), None, None).unwrap();

        let accepted = engine
            .accept_runs(
                "actor-public",
                vec![crate::journal::Accepting {
                    id: "run-public-123",
                    digest: "sha256:public-123",
                    invocation: crate::journal::Invocation {
                        package: "acme/public-pkg".into(),
                        entrypoint: "generate".into(),
                        ..Default::default()
                    },
                    objects: &[],
                    spec: b"{}",
                }],
                false,
            )
            .unwrap();
        let root = accepted.into_iter().next().unwrap().unwrap().0;
        assert!(updates.running().is_empty(), "queued runs must not appear in running()");

        assert!(engine.claim_for_test(&root.id).unwrap());
        assert_eq!(updates.running(), vec!["run-public-123"]);

        let (child, _) = engine
            .accept_child(
                "actor-public",
                "run-public-123/0",
                "sha256:public-child",
                crate::journal::Invocation {
                    package: "acme/public-pkg".into(),
                    entrypoint: "step".into(),
                    parent: root.id.clone(),
                    ..Default::default()
                },
                &root,
                None,
            )
            .unwrap();
        assert!(engine.claim_for_test(&child.id).unwrap());
        // Active child of an active root must not double-count or churn `waiting_on`.
        assert_eq!(updates.running(), vec!["run-public-123"]);

        // Once the root settles, an active unwinding child in RunTable still blocks drain.
        engine.fail_unstarted(&root.id, "canceled", "root ended").unwrap();
        assert_eq!(updates.running(), vec!["run-public-123/0"]);

        engine.fail_unstarted(&child.id, "canceled", "child ended").unwrap();
        assert!(updates.running().is_empty());
    }

    /// On a person's computer too: what an update waits for is written to plain files, and a project's run is only counted there.
    #[test]
    fn an_updates_records_only_count_a_projects_runs() {
        let dir = tempfile::tempdir().unwrap();
        let base = platform::durable::canonical(dir.path()).unwrap();
        let (engine_dir, project) = (base.join("engine"), base.join("project"));
        for made in [&engine_dir.join("update"), &project] {
            fs::create_dir_all(made).unwrap();
        }
        let engine = crate::execution::Engine::open(&engine_dir, crate::storage::open(&base.join("store")).unwrap()).unwrap();
        let paths = Paths::new(&engine_dir, &base);

        // What an earlier build left.
        let digest = format!("p:{}", "ab".repeat(32));
        let step = Step { state: "waiting_activation".into(), total: 2, waiting_for: vec![digest.clone(), "run-free".into()], ..Default::default() };
        let before = Status { operation: "op-before".into(), state: "succeeded".into(), history: vec![step], ..Default::default() };
        write_json(&paths.update("status.json"), &before).unwrap();
        write_json(&paths.update("ended.json"), &[&before]).unwrap();
        let updates = Updates::open(paths.clone(), engine.clone(), None, None).unwrap();
        for name in ["status.json", "ended.json"] {
            let raw = fs::read_to_string(paths.update(name)).unwrap();
            assert!(!raw.contains(&digest) && raw.contains(r#""waiting_for":["sealed:1","run-free"]"#), "{name}: {raw}");
        }

        let storage = api::machine::LocalPrivateStorage { project_id: crate::uuid::simple().to_string(), generation: 1, view_root: project.clone(), ordinary: true };
        let marker = api::machine::LocalPrivateMarker { format_version: 1, storage: storage.clone(), token: "1".repeat(64) };
        fs::write(project.join(api::machine::LOCAL_PRIVATE_MARKER), serde_json::to_vec(&marker).unwrap()).unwrap();
        crate::private_io::register(&storage, &marker.token, "actor").unwrap();
        let theirs = crate::journal::Invocation { local_private: Some(storage), ..Default::default() };
        let goes = |id: &str, invocation: crate::journal::Invocation| {
            let accepting = crate::journal::Accepting { id, digest: "sha256:a", invocation, objects: &[], spec: b"{}" };
            let run = engine.accept_runs("actor", vec![accepting], true).unwrap().remove(0).unwrap().0;
            assert!(engine.claim_for_test(&run.id).unwrap());
            run
        };
        let (root, free) = (goes("run-theirs", theirs.clone()), goes("run-free", Default::default()));
        assert_eq!(updates.running(), ["sealed:1", "run-free"]);

        // A call of it that outlasts it.
        let call = crate::journal::Invocation { parent: root.id.clone(), ..theirs };
        let (call, _) = engine.accept_child("actor", "run-theirs/0", "sha256:call", call, &root, None).unwrap();
        assert!(engine.claim_for_test(&call.id).unwrap());
        engine.fail_unstarted(&root.id, "canceled", "root ended").unwrap();
        assert_eq!(updates.running(), ["run-free", "sealed:1"]);

        // The journal can't be read: what this process has in hand still counts.
        engine.mark_owned_for_test(&free.id, true);
        let journal = rusqlite::Connection::open(engine_dir.join("executions.sqlite3")).unwrap();
        journal.execute_batch("ALTER TABLE executions RENAME TO gone").unwrap();
        assert_eq!(updates.running(), ["sealed:1", "sealed:2"]);
        journal.execute_batch("ALTER TABLE gone RENAME TO executions").unwrap();
    }
}
