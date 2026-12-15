//! A software update, as `Run kind: update` on `cozy.machine.v1` and (until cutover)
//! `runtime-update/1` behind the CLI's maintenance routes: stage and verify a Runtime/TensorFS
//! pair, wait for measured idleness, then restart the service on it in place. Executors' package
//! environments take the new pair. A `cozy` binary renamed over the launch path (`cozy update`)
//! activates with any update: the parent execs it (`super::binary`). The previous pair and
//! binary stay; a candidate that never proves readiness is rolled back by the parent. Boot id,
//! leaf, journal and outputs are kept. A cancel ends an update
//! that has not begun activating (`canceled`); a pair the machine already runs is unchanged:
//! the same version, or for a wheel file the same bytes (sha256), never just the same version.
mod source;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use crate::{origin::Machine, stop::Stop};

/// The service's exit status asking its parent to start the service again on the new binary/settings.
pub(crate) const REPLACE_EXIT: i32 = 75;
/// This binary's release, which an update's `from` and `to` name as `cozy`.
const VERSION: &str = ::api::VERSION;
/// A dev binary's: a debug build with its debug info.
const MAX_BINARY_BYTES: u64 = 2 << 30;
/// A dev binary's file name where it is staged.
pub(crate) const BINARY: &str = if cfg!(windows) { "cozy.exe" } else { "cozy" };
/// Maximum time an update waits for in-flight work to drain before failing cleanly so a stalled
/// drain cannot pin `Lifecycle::working()` indefinitely.
const DRAIN_TIMEOUT: Duration = Duration::from_secs(10 * 60);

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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<(::api::machine::DevTarget, Choice)>,
    /// Zero-Python Strassen runtime binaries/bundle (`cozy machine update --strassen`): a signed
    /// `strassen-v*`/`strassen-rc-*` release tag, or a staged binary / `.tar.gz` / `.zip` bundle.
    #[serde(default)]
    pub strassen: Option<Choice>,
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
    /// Whether it changes the machine's software or settings.
    fn software(&self) -> bool {
        self.runtime.is_some() || self.tensorfs.is_some() || self.cozy.is_some() || self.binary.is_some()
            || self.source.is_some() || self.strassen.is_some()
            || self.gpu_memory_limit.is_some() || self.mode.is_some()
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    runtime_override_before: Option<String>,
    /// Whether this combined update explicitly swapped standalone `cozy-runtime`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    swapped_runtime: bool,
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
    /// The activated binary arrived via an explicit staged `--engine` update (protects manual
    /// developer hot-swaps from being overwritten by RC-dev boot auto-updates).
    #[serde(default)]
    manual_engine: bool,
    /// Strassen files swapped alongside a restarting update, restored on engine rollback.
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
    /// Optional explicit destination directories for Strassen executables and shared libraries
    /// (used in unit tests; production derives from `binary::launch()` / `current_exe()`).
    strassen_bin: Option<PathBuf>,
    strassen_lib: Option<PathBuf>,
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
            strassen_bin: None,
            strassen_lib: None,
        }
    }
    #[cfg(test)]
    pub(crate) fn with_strassen_dirs(mut self, bin: PathBuf, lib: PathBuf) -> Self {
        self.strassen_bin = Some(bin);
        self.strassen_lib = Some(lib);
        self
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
                    || dir.join("libllama.so").is_file()
                    || dir.join("libllama.dylib").is_file()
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
                message: format!("refusing to target protected or unsafe path `{name}`"),
            }));
        }
        match kind {
            StrassenFileKind::Executable => {
                if self.strassen_bin.is_none() {
                    let override_env = match name {
                        "cozy-runtime" | "cozy-runtime.exe" => Some(crate::native_executor::ENV_RUNTIME_BIN),
                        "cozy-llama" | "cozy-llama.exe" | "cozy-llm" | "cozy-llm.exe" => {
                            Some(crate::native_executor::ENV_LLM_BIN)
                        }
                        _ => None,
                    };
                    if let Some(env_name) = override_env {
                        if let Ok(raw) = std::env::var(env_name) {
                            let trimmed = raw.trim();
                            if !trimmed.is_empty() {
                                let p = PathBuf::from(trimmed);
                                if name.starts_with("cozy-runtime")
                                    || p.file_name().and_then(|n| n.to_str()) == Some(name)
                                {
                                    return Ok(p);
                                }
                            }
                        }
                    }
                }
                let dir = self.strassen_bin_dir().ok_or_else(|| {
                    io::Error::other("cannot determine destination directory for Strassen binaries")
                })?;
                Ok(dir.join(name))
            }
            StrassenFileKind::Library => {
                let dir = self.strassen_lib_dir().ok_or_else(|| {
                    io::Error::other("cannot determine destination directory for Strassen libraries")
                })?;
                Ok(dir.join(name))
            }
        }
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
    if let Some(strassen) = &pending.strassen {
        restore_strassen_backups(&strassen.backups)?;
        match &strassen.sha256_before {
            Some(sha) if !sha.is_empty() => write_marker(paths, STRASSEN_SHA256, sha)?,
            _ => remove_marker(paths, STRASSEN_SHA256)?,
        }
        match &strassen.runtime_override_before {
            Some(prev) => write_marker(paths, STRASSEN_RUNTIME_OVERRIDE, prev)?,
            None => remove_marker(paths, STRASSEN_RUNTIME_OVERRIDE)?,
        }
        sync_manual_runtime_override(paths);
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
        "starting" => Ok(match pending.binary.filter(|_| swapped()) {
            Some(launch) => Recovered::Exec(launch),
            None => Recovered::Nothing,
        }),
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
const STRASSEN_SHA256: &str = "strassen-sha256";
const STRASSEN_RUNTIME_OVERRIDE: &str = "strassen-runtime-override";
const MANUAL_ENGINE_OVERRIDE: &str = "manual-engine-override";

/// Resolves the explicit manual `--strassen` `cozy-runtime` override path persisted on disk, if
/// any (`#4429` Phase 3).
///
/// - When `strassen-runtime-override` is non-empty and executable, returns that path.
/// - When `strassen-runtime-override` is present and empty, returns `None` (a `--strassen` swap
///   replaced only shared libraries like `libvarena.so`, leaving unified `cozy __cozy_runtime`
///   active).
/// - When `strassen-runtime-override` is absent, falls back to the legacy `strassen-sha256` marker
///   so pods hot-swapped before Phase 3 keep honoring their manual `--strassen` runtime override.
fn read_manual_runtime_override(paths: &Paths) -> Option<PathBuf> {
    match read_marker(paths, STRASSEN_RUNTIME_OVERRIDE).ok().flatten() {
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return None;
            }
            let path = PathBuf::from(trimmed);
            crate::native_executor::is_executable_file(&path).then_some(path)
        }
        None => {
            if !paths.update(STRASSEN_SHA256).is_file() {
                return None;
            }
            let target = paths
                .strassen_target(
                    crate::native_executor::RUNTIME_BIN_NAME,
                    platform::release::StrassenFileKind::Executable,
                )
                .ok()?;
            crate::native_executor::is_executable_file(&target).then_some(target)
        }
    }
}

fn runtime_override_value_for(
    paths: &Paths,
    items: &[StrassenSwapItem],
) -> io::Result<Option<String>> {
    if let Some(rt) = items
        .iter()
        .find(|item| item.name == crate::native_executor::RUNTIME_BIN_NAME)
    {
        return Ok(Some(rt.target.to_string_lossy().into_owned()));
    }
    if read_marker(paths, STRASSEN_RUNTIME_OVERRIDE)?.is_none() {
        return Ok(Some(String::new()));
    }
    Ok(None)
}

fn sync_manual_runtime_override(paths: &Paths) {
    if crate::native_executor::is_multi_call_runtime_enabled() {
        crate::native_executor::set_manual_runtime_override(read_manual_runtime_override(paths));
    }
}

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
    /// The downloader signed releases land through (`release::cozy` / `release::strassen`).
    machine: Option<Arc<Machine>>,
    /// The running update's stop: its cancel ends the download in flight.
    stop: Mutex<Stop>,
    /// Cancellation publishes a terminal state before the compiler exits. Keep
    /// the source workspace exclusively owned until the worker thread leaves.
    building: std::sync::atomic::AtomicBool,
    /// Optional restart callback for in-process hosting (replaces `supervise::leave` so an update
    /// never calls `std::process::exit` inside Calcifer).
    on_restart: std::sync::OnceLock<Arc<dyn Fn(i32) + Send + Sync>>,
    /// Callback wired to `Pool::retire_native_executors()` to terminate idle native executors
    /// before hot-swapping Strassen binaries on disk.
    on_retire_native: std::sync::OnceLock<Arc<dyn Fn() -> io::Result<()> + Send + Sync>>,
    /// Cached active Strassen binary/bundle SHA-256 hex digest.
    strassen_sha256: Mutex<Option<String>>,
    executor_image: Mutex<Option<source::ExecutorImage>>,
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
        let pending = paths.update("pending.json").is_file();
        if let Some(stopped) = status.as_mut().filter(|s| !s.terminal() && !pending) {
            stopped.error = "machine_restarted: the machine stopped before the update activated".into();
            stopped.enter("failed");
            write_json(&paths.update("status.json"), stopped)?;
        }
        let queued = read_json(&paths.update("queued.json")).unwrap_or_default();
        let ended = read_json(&paths.update("ended.json")).unwrap_or_default();
        sync_manual_runtime_override(&paths);
        Ok(Arc::new(Self {
            paths,
            status: Mutex::new(status),
            queued: Mutex::new(queued),
            ended: Mutex::new(ended),
            engine,
            written: tokio::sync::watch::channel(()).0,
            lifecycle,
            machine,
            stop: Mutex::default(),
            building: Default::default(),
            on_restart: std::sync::OnceLock::new(),
            on_retire_native: std::sync::OnceLock::new(),
            strassen_sha256: Mutex::new(None),
            executor_image: Mutex::default(),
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

    fn retire_native(&self) -> io::Result<()> {
        match self.on_retire_native.get() {
            Some(hook) => hook(),
            None => Ok(()),
        }
    }

    /// Active Strassen binary/bundle SHA-256 hex digest: the persisted hot-swap digest when set,
    /// else the SHA-256 of the installed `cozy-runtime` binary on disk (cached in memory).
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
            .or_else(|| self.probe_installed_strassen_sha256())
            .unwrap_or_default();
        *cached = Some(found.clone());
        found
    }

    fn probe_installed_strassen_sha256(&self) -> Option<String> {
        let runtime_path = self
            .paths
            .strassen_target(
                crate::native_executor::RUNTIME_BIN_NAME,
                platform::release::StrassenFileKind::Executable,
            )
            .ok()?;
        let mut file = fs::File::open(runtime_path).ok()?;
        let mut hash = tensorfs::sha256::Sha256::new();
        io::copy(&mut file, &mut hash).ok()?;
        Some(hex(&hash.finish()))
    }

    fn set_strassen_sha256(&self, sha256: &str) -> io::Result<()> {
        write_marker(&self.paths, STRASSEN_SHA256, sha256)?;
        *self.strassen_sha256.lock().unwrap() = Some(sha256.to_owned());
        Ok(())
    }

    /// Whether a manual `--strassen` hot-swap marker is persisted (protects developer hot-swaps
    /// from being clobbered by RC-dev boot auto-updates).
    pub(crate) fn has_manual_strassen_override(&self) -> bool {
        self.paths.update(STRASSEN_SHA256).is_file()
    }

    /// Whether a manual staged `--engine` hot-swap marker is persisted (protects developer
    /// hot-swaps from being downgraded by RC-dev boot auto-updates on restart).
    pub(crate) fn has_manual_engine_override(&self) -> bool {
        self.paths.update(MANUAL_ENGINE_OVERRIDE).is_file()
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
        if self.status.lock().unwrap().as_ref().is_some_and(is_bad) {
            return true;
        }
        self.ended.lock().unwrap().iter().any(is_bad)
    }

    /// Stages a rollback-protected `cozy` binary swap during pod boot (`pending.json` +
    /// `status.json` in state `"starting"`, `.cozy-previous` backup, atomic replace at `launch`).
    /// On failure, removes `pending.json` and leaves the running binary untouched.
    pub(crate) fn begin_boot_cozy_swap(
        &self,
        operation: &str,
        launch: &Path,
        staged: &Path,
        to_version: &str,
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
        let pending = Pending {
            status: status.clone(),
            sdk_before: previous_link(&self.paths.current_sdk_link())?,
            binary: Some(launch.to_path_buf()),
            dev: false,
            manual_engine: false,
            strassen: None,
        };
        let previous_status = self.status.lock().unwrap().take();
        self.end(previous_status);
        self.record("pending.json", &pending)?;
        if let Err(error) = (|| -> io::Result<()> {
            super::binary::swap(launch, staged)?;
            self.record("status.json", &status)?;
            *self.status.lock().unwrap() = Some(status);
            Ok(())
        })() {
            let _ = rollback_pending(&self.paths, &format!("rc boot binary swap failed: {error}"));
            return Err(error);
        }
        Ok(())
    }

    fn restart(&self, code: i32, exit: fn(i32)) {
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
            match pending.manual_engine {
                true => write_marker(&self.paths, MANUAL_ENGINE_OVERRIDE, VERSION)?,
                false => remove_marker(&self.paths, MANUAL_ENGINE_OVERRIDE)?,
            }
            let swapped_runtime = pending.strassen.as_ref().is_some_and(|s| {
                s.swapped_runtime
                    || s.backups.iter().any(|b| {
                        b.target.file_name().and_then(|n| n.to_str())
                            == Some(crate::native_executor::RUNTIME_BIN_NAME)
                    })
            });
            // A source build of Engine alone leaves a prior manual executor selected.
            if !swapped_runtime && status.build.is_none() {
                // Pushing a newer unified `cozy` binary without an accompanying `--strassen`
                // `cozy-runtime` swap hands execution back to the new binary's embedded
                // `cozy __cozy_runtime` (#4429 Phase 3). Never leave `strassen-runtime-override`
                // absent while `strassen-sha256` remains on disk (or legacy fallback would
                // re-activate a stale standalone `cozy-runtime`).
                if !pending.manual_engine && pending.strassen.is_none() {
                    remove_marker(&self.paths, STRASSEN_RUNTIME_OVERRIDE)?;
                    remove_marker(&self.paths, STRASSEN_SHA256)?;
                    self.invalidate_strassen_sha256();
                } else if self.paths.update(STRASSEN_SHA256).is_file() {
                    write_marker(&self.paths, STRASSEN_RUNTIME_OVERRIDE, "")?;
                } else {
                    remove_marker(&self.paths, STRASSEN_RUNTIME_OVERRIDE)?;
                }
                sync_manual_runtime_override(&self.paths);
            }
        }
        status.to = this_binary(Pair::default());
        status.to.strassen_sha256 = self.strassen_sha256();
        status.error.clear();
        status.enter("succeeded");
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
        Ok(canceled)
    }

    /// Legacy wire shim: Python Runtime/TensorFS pair is retired (always empty).
    pub(crate) fn software(&self) -> Pair {
        Pair::default()
    }

    /// Stage a `cozy` binary or Strassen runtime binary/bundle: kept as `staged/<sha256>/<file>`.
    /// Legacy Python wheels (`.whl`) are refused unconditionally with `legacy_python_update_retired`.
    pub(crate) fn stage(&self, file: &str, body: &mut dyn Read) -> Result<(String, u64), (u16, String)> {
        if file.contains(['/', '\\', '\0']) || file.contains("..") || platform::release::is_strassen_sidecar_name(file) {
            return Err((
                400,
                format!("strassen_sidecar_protected: refusing to stage protected or unsafe path `{file}`"),
            ));
        }
        refuse_legacy_python_stage(file)?;
        let strassen_file = is_strassen_stage_file(file);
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
    /// queues it behind an update in progress, or (`ready` false: the service has not proved its
    /// start yet) until it has (`next`).
    pub(crate) fn request(
        self: &Arc<Self>,
        request: Request,
        ready: bool,
        exit: fn(i32),
    ) -> Result<Status, (u16, String)> {
        refuse_legacy_python_update(&request)?;
        let valid = !request.operation.is_empty()
            && request.operation.len() <= 128
            && request
                .operation
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || "._-".contains(c))
            && request.software();
        if !valid {
            return Err((400, "an update requires operation and native engine (`--engine`), Strassen runtime (`--strassen`), or machine settings".into()));
        }
        let mut current = self.status.lock().unwrap();
        if let Some(status) = current.as_ref().filter(|s| s.operation == request.operation) {
            return Ok(status.clone());
        }
        let mut queued = self.queued.lock().unwrap();
        if let Some(waiting) = queued.iter().find(|q| q.status.operation == request.operation) {
            return Ok(waiting.status.clone());
        }
        // Another update runs, or waits to, or the service is starting: this one waits behind them.
        if !ready || self.building.load(std::sync::atomic::Ordering::Acquire) || current.as_ref().is_some_and(|s| !s.terminal()) || !queued.is_empty() {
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
        if self.building.load(std::sync::atomic::Ordering::Acquire) || current.as_ref().is_some_and(|s| !s.terminal()) {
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
        let mut from = this_binary(Pair::default());
        from.strassen_sha256 = self.strassen_sha256();
        let mut status = Status {
            operation: request.operation.clone(),
            toolchain: request.toolchain,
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
        let building = request.source.is_some();
        self.building.store(building, std::sync::atomic::Ordering::Release);
        std::thread::Builder::new()
            .name("runtime-update".into())
            .spawn(move || {
                let _holding = holding;
                if let Err(error) = updates.run(&request, exit) {
                    let failed = updates.set(|s| {
                        if !s.terminal() {
                            s.error = match request.software() && (!s.from.runtime.is_empty() || !s.from.tensorfs.is_empty()) {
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
                if building {
                    updates.building.store(false, std::sync::atomic::Ordering::Release);
                }
                updates.next(exit);
            })
            .inspect_err(|_| self.building.store(false, std::sync::atomic::Ordering::Release))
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
        if let Err((_, message)) = refuse_legacy_python_update(request) {
            return Err(io::Error::other(Coded {
                code: "legacy_python_update_retired",
                message,
            }));
        }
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
                choice.file.is_empty() || choice.sha256 != from.strassen_sha256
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
        // Prepare and verify Strassen binaries BEFORE drain() holds admission.
        let prepared_strassen = match strassen_choice {
            Some(choice) => {
                self.set(|s| s.enter("preparing"))?;
                let prepared = self.prepare_strassen(choice)?;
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
                let runtime_override_before = read_marker(&self.paths, STRASSEN_RUNTIME_OVERRIDE)?;
                let new_runtime_override = runtime_override_value_for(&self.paths, &prepared.items)?;
                let backups = backup_strassen_targets(&prepared.items)?;
                // `swap_strassen_items` rolls back already-swapped files on mid-bundle error.
                swap_strassen_items(&prepared.items, &backups)?;
                let marker_result = (|| -> io::Result<()> {
                    if let Some(ref val) = new_runtime_override {
                        write_marker(&self.paths, STRASSEN_RUNTIME_OVERRIDE, val)?;
                    }
                    self.set_strassen_sha256(&prepared.sha256)
                })();
                if let Err(error) = marker_result {
                    let _ = match &runtime_override_before {
                        Some(prev) => write_marker(&self.paths, STRASSEN_RUNTIME_OVERRIDE, prev),
                        None => remove_marker(&self.paths, STRASSEN_RUNTIME_OVERRIDE),
                    };
                    if let Err(rollback) = restore_strassen_backups(&backups) {
                        tracing::error!(
                            "strassen marker write failed ({error}); rollback also failed: {rollback}"
                        );
                    }
                    *self.strassen_sha256.lock().unwrap() = None;
                    sync_manual_runtime_override(&self.paths);
                    return Err(error);
                }
                sync_manual_runtime_override(&self.paths);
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
            if prepared_strassen.is_some() {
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
        let (to, _activation) = prepared?;
        let staged = binary.as_ref().and_then(|b| b.staged.as_ref());
        if let (Some(b), Some(_)) = (&binary, staged) {
            // Kept before the record names it: a rollback renames `.cozy-previous` back. Over a
            // binary `cozy update` placed, `.cozy-previous` already holds this image.
            if !swapped() {
                super::binary::keep(&b.launch, !self.dev())?;
            }
        }
        let strassen_backups = match &prepared_strassen {
            Some(ps) => {
                let sha256_before = read_marker(&self.paths, STRASSEN_SHA256)?;
                let runtime_override_before = read_marker(&self.paths, STRASSEN_RUNTIME_OVERRIDE)?;
                let swapped_runtime = ps
                    .items
                    .iter()
                    .any(|item| item.name == crate::native_executor::RUNTIME_BIN_NAME);
                let backups = backup_strassen_targets(&ps.items)?;
                Some(StrassenPending {
                    backups,
                    sha256_before,
                    runtime_override_before,
                    swapped_runtime,
                })
            }
            None => None,
        };
        let pending = Pending {
            status: self.status.lock().unwrap().clone().unwrap_or_default(),
            sdk_before: previous_link(&self.paths.current_sdk_link())?,
            binary: binary.as_ref().map(|b| b.launch.clone()),
            dev: binary.as_ref().is_some_and(|b| b.dev),
            manual_engine: binary.as_ref().is_some_and(|b| b.dev),
            strassen: strassen_backups.clone(),
        };
        let publication = (|| {
            self.record("pending.json", &pending)?;
            if let (Some(ps), Some(sp)) = (&prepared_strassen, &strassen_backups) {
                let new_runtime_override = runtime_override_value_for(&self.paths, &ps.items)?;
                swap_strassen_items(&ps.items, &sp.backups)?;
                if let Some(ref val) = new_runtime_override {
                    write_marker(&self.paths, STRASSEN_RUNTIME_OVERRIDE, val)?;
                }
                self.set_strassen_sha256(&ps.sha256)?;
                sync_manual_runtime_override(&self.paths);
            }
            if let (Some(b), Some(staged)) = (&binary, staged) {
                super::binary::swap(&b.launch, staged)?;
            }
            self.set(|s| s.enter("starting"))
        })();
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
                    *self.status.lock().unwrap() = Some(latest(&self.paths, pending.status)?);
                    crate::activity::status_changed();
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
            "update {}: restarting on cozy {}",
            request.operation, to.cozy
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
        if choice.from_workspace && !::api::prerelease::dev(&version) {
            return Err(coded("dev_build_only", "the source checkout must produce a development Engine".into()));
        }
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
    /// in flight to land. A cancel of the update ends it (Interrupted); waiting past
    /// [`DRAIN_TIMEOUT`] fails it cleanly (`TimedOut`) so it never pins the idle clock forever.
    fn drain(&self) -> io::Result<Option<super::lifecycle::Activation>> {
        self.drain_with_timeout(DRAIN_TIMEOUT)
    }

    fn drain_with_timeout(&self, timeout: Duration) -> io::Result<Option<super::lifecycle::Activation>> {
        let activation = self.lifecycle.as_ref().map(|l| l.hold()).transpose()
            .map_err(|refused| io::Error::other(refused.to_string()))?;
        let admitted = || self.lifecycle.as_ref().map_or(0, |l| l.admitted());
        let deadline = Instant::now() + timeout;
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
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    Coded {
                        code: "update_drain_timeout",
                        message: "The update timed out waiting for active work to finish. Try starting the update again once the machine is idle.".into(),
                    },
                ));
            }
            self.engine.wait_activity(activity, Some(remaining));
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
                if !matches!(choice.file.as_str(), BINARY | "cozy-runtime") {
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
        let machine = self.machine.as_ref().ok_or_else(|| invalid("this machine fetches no releases"))?;
        let stop = self.stop.lock().unwrap().clone();
        let downloads = self.paths.update("downloads");
        match distribution {
            "cozy" => super::release::cozy(&choice.version, &downloads, machine, &stop),
            other => Err(io::Error::other(Coded {
                code: "legacy_python_update_retired",
                message: format!("legacy Python package `{other}` updates are retired; update `--engine` or `--strassen` instead"),
            })),
        }
    }

    /// Resolves, unpacks (with strict allowlist + sidecar protection), and pre-drain validates a
    /// Strassen runtime update (staged single binary, staged `.tar.gz`/`.zip` bundle, or signed
    /// `strassen-v*`/`strassen-rc-*` release).
    fn prepare_strassen(&self, choice: &Choice) -> io::Result<PreparedStrassen> {
        use platform::release::{
            classify_strassen_file, extract_strassen_archive, is_strassen_archive_name,
            ExtractedStrassenEntry, StrassenFileKind,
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
        let prepared = (|| -> io::Result<PreparedStrassen> {
            let (entries, sha256) = if !choice.file.is_empty() {
                if choice.file.contains(['/', '\\', '\0'])
                    || choice.file.contains("..")
                    || platform::release::is_strassen_sidecar_name(&choice.file)
                {
                    return Err(io::Error::other(Coded {
                        code: "strassen_sidecar_protected",
                        message: format!("refusing protected or unsafe Strassen file `{}`", choice.file),
                    }));
                }
                let staged_path = self.resolve("strassen", choice)?;
                let entries = if is_strassen_archive_name(&choice.file) {
                    extract_strassen_archive(&staged_path, &staging_dir, false).map_err(refused)?
                } else {
                    let kind = classify_strassen_file(&choice.file, false).map_err(refused)?;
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
            } else {
                let machine = self
                    .machine
                    .as_ref()
                    .ok_or_else(|| invalid("this machine fetches no releases"))?;
                let stop = self.stop.lock().unwrap().clone();
                let downloads = self.paths.update("downloads");
                let (archive, sha256) = super::release::strassen(&choice.version, &downloads, machine, &stop)?;
                let entries = extract_strassen_archive(&archive, &staging_dir, true).map_err(refused)?;
                (entries, sha256)
            };

            let mut items = Vec::with_capacity(entries.len());
            for entry in entries {
                let target = self.paths.strassen_target(&entry.name, entry.kind)?;
                items.push(StrassenSwapItem {
                    name: entry.name,
                    kind: entry.kind,
                    staged: entry.path,
                    symlink_target: entry.symlink_target,
                    target,
                });
            }

            // Pre-drain OS/arch + glibc + `--version` verification (5s timeout, Stdio::null()).
            let mut lib_dir_bufs = vec![staging_dir.clone()];
            if let Some(lib_dir) = self.paths.strassen_lib_dir() {
                lib_dir_bufs.push(lib_dir);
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

fn is_strassen_stage_file(file: &str) -> bool {
    !file.contains(['/', '\\', '\0'])
        && !file.contains("..")
        && !platform::release::is_strassen_sidecar_name(file)
        && (platform::release::classify_strassen_file(file, false).is_ok()
            || platform::release::is_strassen_archive_name(file))
}

/// Keeps `.<name>-previous` backups beside each existing destination before any file is swapped.
pub(super) fn backup_strassen_targets(items: &[StrassenSwapItem]) -> io::Result<Vec<StrassenBackup>> {
    let mut backups = Vec::with_capacity(items.len());
    for item in items {
        let Some(parent) = item.target.parent() else {
            return Err(invalid("Strassen target path has no parent directory"));
        };
        fs::create_dir_all(parent)?;
        match fs::symlink_metadata(&item.target) {
            Ok(meta) => {
                let prev = item.target.with_file_name(format!(".{}-previous", item.name));
                match fs::remove_file(&prev) {
                    Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
                    _ => {}
                }
                if meta.file_type().is_symlink() {
                    let link_target = fs::read_link(&item.target)?;
                    platform::durable::symlink(&link_target, &prev)?;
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

/// Restores backed-up Strassen targets in reverse order (renaming `.*-previous` back over existing
/// targets and removing newly created ones).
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
                Err(e) => Err(e),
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

/// Reads the current target of symlink `link`, or `None` if it does not exist.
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

/// Unconditionally refuses legacy Python wheel (`runtime`/`tensorfs`), PyTorch (`torch`), and
/// Python CUDA build `toolchain` update requests (`legacy_python_update_retired`).
pub(crate) fn refuse_legacy_python_update(request: &Request) -> Result<(), (u16, String)> {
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
    if request.toolchain {
        blocked.push("toolchain");
    }
    if blocked.is_empty() {
        return Ok(());
    }
    Err((
        409,
        format!(
            "legacy_python_update_retired: Python wheel/PyTorch/toolchain updates ({}) are retired; \
             use `--engine` (native `cozy` binary) or `--strassen` (native Strassen runtime) instead",
            blocked.join(", ")
        ),
    ))
}

/// Unconditionally refuses staging legacy Python wheel files (`.whl`); staging the native `cozy`
/// binary and Strassen runtime binaries/bundles remains permitted.
fn refuse_legacy_python_stage(file: &str) -> Result<(), (u16, String)> {
    if file == BINARY || is_strassen_stage_file(file) {
        return Ok(());
    }
    if file.ends_with(".whl") {
        return Err((
            409,
            format!(
                "legacy_python_update_retired: staging Python wheel `{file}` is retired; \
                 only the native `{BINARY}` binary and Strassen runtime binaries/bundles may be staged"
            ),
        ));
    }
    Ok(())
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
            source: None,
            strassen: None,
            toolchain: false,
            torch: None,
            notes: vec![],
        }
    }

    #[test]
    fn legacy_python_updates_are_unconditionally_refused() {
        let choice = || Choice {
            version: "0.49.0".into(),
            ..Default::default()
        };

        // `runtime` wheel update refused loudly.
        let mut req_runtime = empty_request();
        req_runtime.runtime = Some(choice());
        let (code, msg) = refuse_legacy_python_update(&req_runtime).unwrap_err();
        assert_eq!(code, 409);
        assert!(msg.contains("legacy_python_update_retired"));
        assert!(msg.contains("runtime"));

        // `tensorfs` wheel update refused loudly.
        let mut req_tensorfs = empty_request();
        req_tensorfs.tensorfs = Some(choice());
        let (code, msg) = refuse_legacy_python_update(&req_tensorfs).unwrap_err();
        assert_eq!(code, 409);
        assert!(msg.contains("tensorfs"));

        // `torch` update refused loudly.
        let mut req_torch = empty_request();
        req_torch.torch = Some("2.15.0".into());
        let (code, msg) = refuse_legacy_python_update(&req_torch).unwrap_err();
        assert_eq!(code, 409);
        assert!(msg.contains("torch"));

        // `toolchain` update refused loudly.
        let mut req_toolchain = empty_request();
        req_toolchain.toolchain = true;
        let (code, msg) = refuse_legacy_python_update(&req_toolchain).unwrap_err();
        assert_eq!(code, 409);
        assert!(msg.contains("toolchain"));

        // Mixed `binary` + `runtime` update MUST refuse loudly (never silently drop `runtime`).
        let mut req_mixed = empty_request();
        req_mixed.binary = Some(Choice {
            version: "0.29.0".into(),
            ..Default::default()
        });
        req_mixed.runtime = Some(choice());
        req_mixed.tensorfs = Some(choice());
        let (code, msg) = refuse_legacy_python_update(&req_mixed).unwrap_err();
        assert_eq!(code, 409);
        assert!(msg.contains("runtime, tensorfs"));

        // Native `cozy` binary-only, Strassen runtime, and machine settings updates are permitted.
        let mut req_binary = empty_request();
        req_binary.binary = Some(Choice {
            version: "0.29.0".into(),
            ..Default::default()
        });
        assert!(refuse_legacy_python_update(&req_binary).is_ok());

        let mut req_strassen = empty_request();
        req_strassen.strassen = Some(Choice {
            file: "cozy-runtime".into(),
            sha256: "a".repeat(64),
            ..Default::default()
        });
        assert!(refuse_legacy_python_update(&req_strassen).is_ok());

        // Mixed `strassen` + `runtime` must still refuse loudly.
        let mut req_strassen_mixed = req_strassen.clone();
        req_strassen_mixed.runtime = Some(choice());
        let (code, msg) = refuse_legacy_python_update(&req_strassen_mixed).unwrap_err();
        assert_eq!(code, 409);
        assert!(msg.contains("legacy_python_update_retired"));
        assert!(msg.contains("runtime"));

        let mut req_settings = empty_request();
        req_settings.gpu_memory_limit = Some(0);
        assert!(refuse_legacy_python_update(&req_settings).is_ok());
    }

    #[test]
    fn legacy_python_wheel_staging_is_unconditionally_refused_while_cozy_and_strassen_allowed() {
        let (code, msg) = refuse_legacy_python_stage(
            "cozy_runtime-0.49.0-cp312-cp312-manylinux_2_28_x86_64.whl",
        )
        .unwrap_err();
        assert_eq!(code, 409);
        assert!(msg.contains("legacy_python_update_retired"));

        let (code, _) = refuse_legacy_python_stage(
            "tensorfs-0.29.0-cp312-cp312-manylinux_2_28_x86_64.whl",
        )
        .unwrap_err();
        assert_eq!(code, 409);

        assert!(refuse_legacy_python_stage(BINARY).is_ok());
        for allowed in [
            "cozy-runtime",
            "cozy-llama",
            "cozy-llm",
            "libvarena.so",
            "libvarena.dylib",
            "strassen_kernels_apple.metallib",
            "strassen-bundle.tar.gz",
        ] {
            assert!(
                refuse_legacy_python_stage(allowed).is_ok(),
                "expected {allowed} to be allowed"
            );
        }
    }

    #[test]
    fn strassen_dylib_staging_lib_dir_and_target_validation() {
        assert!(is_strassen_stage_file("libvarena.dylib"));
        assert!(is_strassen_stage_file("strassen_kernels_apple.metallib"));
        for rejected in [
            "libevil.dylib",
            "libllama.dylib",
            "libggml-metal.dylib",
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

        // Once split holds `libllama.dylib`, `strassen_lib_dir` prefers split.
        fs::write(split_dir.join("libllama.dylib"), b"llama-dylib").unwrap();
        #[cfg(unix)]
        assert_eq!(
            paths.strassen_lib_dir().unwrap(),
            fs::canonicalize(&split_dir).unwrap()
        );

        // `strassen_target` routes valid macOS dylibs and `strassen_kernels_apple.metallib`
        // to the library dir and refuses traversal/sidecars.
        for lib in [
            "libvarena.dylib",
            "strassen_kernels_apple.metallib",
            "libllama.dylib",
            "libmtmd.dylib",
            "libggml-metal.dylib",
        ] {
            let target = paths
                .strassen_target(lib, platform::release::StrassenFileKind::Library)
                .unwrap();
            assert_eq!(target.file_name().and_then(|n| n.to_str()), Some(lib));
            #[cfg(unix)]
            assert_eq!(target.parent().unwrap(), fs::canonicalize(&split_dir).unwrap());
        }
        for bad in [
            "../libllama.dylib",
            "../strassen_kernels_apple.metallib",
            "sub/libggml.dylib",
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

        // Install an initial `cozy-runtime` and a protected per-SM CUDA sidecar.
        let initial_bytes = b"initial-old-cozy-runtime";
        fs::write(bin_dir.join(crate::native_executor::RUNTIME_BIN_NAME), initial_bytes).unwrap();
        let sidecar_path = lib_dir.join("libstrassen_kernels_sm89.so");
        let sidecar_bytes = b"protected-cuda-sidecar-bytes";
        fs::write(&sidecar_path, sidecar_bytes).unwrap();

        let store = crate::storage::open(&store_dir).unwrap();
        let engine = crate::execution::Engine::open(&engine_dir, store).unwrap();
        let paths = Paths::new(&engine_dir, dir.path()).with_strassen_dirs(bin_dir.clone(), lib_dir.clone());
        let updates = Updates::open(paths, engine, None, None).unwrap();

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
        for forbidden in ["libstrassen_kernels_sm89.so", "strassen_kernels_sm120.dll", "../cozy-runtime"] {
            let mut cursor = io::Cursor::new(b"evil");
            let (code, msg) = updates.stage(forbidden, &mut cursor).unwrap_err();
            assert_eq!(code, 400, "expected 400 for {forbidden}");
            assert!(
                msg.contains("strassen_sidecar_protected"),
                "expected strassen_sidecar_protected for {forbidden}, got: {msg}"
            );
        }

        // Stage a real host executable as `cozy-runtime` and execute zero-restart hot-swap.
        let new_bytes = fs::read(&host_bin).unwrap();
        let (sha, len) = updates
            .stage(crate::native_executor::RUNTIME_BIN_NAME, &mut io::Cursor::new(&new_bytes))
            .unwrap();
        assert_eq!(len, new_bytes.len() as u64);

        let mut req = empty_request();
        req.operation = "op-strassen-hotswap-1".into();
        req.strassen = Some(Choice {
            file: crate::native_executor::RUNTIME_BIN_NAME.into(),
            sha256: sha.clone(),
            ..Default::default()
        });
        updates.request(req, true, |_| panic!("exit must never be called")).unwrap();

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
        assert_eq!(fs::read(bin_dir.join(crate::native_executor::RUNTIME_BIN_NAME)).unwrap(), new_bytes);
        assert_eq!(
            fs::read(bin_dir.join(format!(".{}-previous", crate::native_executor::RUNTIME_BIN_NAME))).unwrap(),
            initial_bytes
        );
        assert_eq!(fs::read(&sidecar_path).unwrap(), sidecar_bytes, "CUDA sidecar must never be modified");

        // Re-submitting the identical digest is an idempotent no-op (no retirement or restart).
        let mut req2 = empty_request();
        req2.operation = "op-strassen-hotswap-2".into();
        req2.strassen = Some(Choice {
            file: crate::native_executor::RUNTIME_BIN_NAME.into(),
            sha256: sha.clone(),
            ..Default::default()
        });
        updates.request(req2, true, |_| panic!("exit must never be called")).unwrap();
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

        let target_existing = bin_dir.join("cozy-runtime");
        let target_new = bin_dir.join("cozy-llama");
        let target_failing = bin_dir.join("libvarena.so");
        fs::write(&target_existing, b"old-runtime").unwrap();

        let staged_existing = stage_dir.join("cozy-runtime");
        let staged_new = stage_dir.join("cozy-llama");
        let staged_missing = stage_dir.join("missing-libvarena.so");
        fs::write(&staged_existing, b"new-runtime").unwrap();
        fs::write(&staged_new, b"new-llama").unwrap();

        let items = vec![
            StrassenSwapItem {
                name: "cozy-runtime".into(),
                kind: platform::release::StrassenFileKind::Executable,
                staged: staged_existing,
                symlink_target: None,
                target: target_existing.clone(),
            },
            StrassenSwapItem {
                name: "cozy-llama".into(),
                kind: platform::release::StrassenFileKind::Executable,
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
        assert_eq!(fs::read(&target_existing).unwrap(), b"old-runtime");
        assert!(!target_new.exists(), "newly created file must be removed on mid-bundle rollback");

        // Also test combined `--engine` + `--strassen` rollback via `rollback_pending`.
        let engine_dir = dir.path().join("engine");
        fs::create_dir_all(engine_dir.join("update")).unwrap();
        let paths = Paths::new(&engine_dir, dir.path()).with_strassen_dirs(bin_dir.clone(), bin_dir.clone());
        let prev = bin_dir.join(".cozy-runtime-previous");
        fs::write(&prev, b"before-combined").unwrap();
        fs::write(&target_existing, b"after-combined").unwrap();
        write_marker(&paths, STRASSEN_SHA256, &"b".repeat(64)).unwrap();
        write_marker(
            &paths,
            STRASSEN_RUNTIME_OVERRIDE,
            &target_existing.to_string_lossy(),
        )
        .unwrap();
        let pending = Pending {
            status: Status {
                operation: "op-combined".into(),
                state: "starting".into(),
                ..Default::default()
            },
            sdk_before: None,
            binary: None,
            dev: false,
            manual_engine: false,
            strassen: Some(StrassenPending {
                backups: vec![StrassenBackup {
                    target: target_existing.clone(),
                    previous: Some(prev),
                }],
                sha256_before: Some("a".repeat(64)),
                runtime_override_before: None,
                swapped_runtime: true,
            }),
        };
        write_json(&paths.update("pending.json"), &pending).unwrap();
        let recovered = rollback_pending(&paths, "new engine crashed").unwrap();
        assert_eq!(recovered, Recovered::Restored);
        assert_eq!(fs::read(&target_existing).unwrap(), b"before-combined");
        assert_eq!(read_marker(&paths, STRASSEN_SHA256).unwrap().as_deref(), Some("a".repeat(64).as_str()));
        assert_eq!(read_marker(&paths, STRASSEN_RUNTIME_OVERRIDE).unwrap(), None);
    }

    #[test]
    fn manual_runtime_override_tracks_cozy_runtime_swaps_and_ignores_library_only_swaps() {
        let dir = tempfile::tempdir().unwrap();
        let engine_dir = dir.path().join("engine");
        let bin_dir = dir.path().join("bin");
        fs::create_dir_all(engine_dir.join("update")).unwrap();
        fs::create_dir_all(&bin_dir).unwrap();
        let paths = Paths::new(&engine_dir, dir.path()).with_strassen_dirs(bin_dir.clone(), bin_dir.clone());

        let stale_rt = bin_dir.join(crate::native_executor::RUNTIME_BIN_NAME);
        fs::write(&stale_rt, b"#!/bin/sh\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            fs::set_permissions(&stale_rt, fs::Permissions::from_mode(0o755)).unwrap();
        }

        // 1. No `--strassen` marker -> None (even though a stale `cozy-runtime` exists on disk).
        assert_eq!(read_manual_runtime_override(&paths), None);

        // 2. Swapping only `libvarena.so` writes an explicit empty runtime override marker so
        //    unified `cozy __cozy_runtime` stays active despite the stale on-disk `cozy-runtime`.
        let lib_items = vec![StrassenSwapItem {
            name: "libvarena.so".into(),
            kind: platform::release::StrassenFileKind::Library,
            staged: dir.path().join("staged-varena"),
            symlink_target: None,
            target: bin_dir.join("libvarena.so"),
        }];
        let val = runtime_override_value_for(&paths, &lib_items).unwrap();
        assert_eq!(val.as_deref(), Some(""));
        write_marker(&paths, STRASSEN_RUNTIME_OVERRIDE, val.as_deref().unwrap()).unwrap();
        write_marker(&paths, STRASSEN_SHA256, &"c".repeat(64)).unwrap();
        assert_eq!(read_manual_runtime_override(&paths), None);

        // 3. Swapping `cozy-runtime` explicitly records its target path and activates the override.
        let rt_items = vec![StrassenSwapItem {
            name: crate::native_executor::RUNTIME_BIN_NAME.into(),
            kind: platform::release::StrassenFileKind::Executable,
            staged: dir.path().join("staged-rt"),
            symlink_target: None,
            target: stale_rt.clone(),
        }];
        let rt_val = runtime_override_value_for(&paths, &rt_items).unwrap();
        let expected_rt = stale_rt.to_string_lossy().into_owned();
        assert_eq!(rt_val.as_deref(), Some(expected_rt.as_str()));
        write_marker(&paths, STRASSEN_RUNTIME_OVERRIDE, &expected_rt).unwrap();
        assert_eq!(read_manual_runtime_override(&paths), Some(stale_rt.clone()));

        // 4. Subsequent library-only swap preserves the active `cozy-runtime` override.
        assert_eq!(runtime_override_value_for(&paths, &lib_items).unwrap(), None);
        assert_eq!(read_manual_runtime_override(&paths), Some(stale_rt.clone()));

        // 5. Legacy pre-Phase-3 pod with only `strassen-sha256` (no `strassen-runtime-override`)
        //    still honors the installed `cozy-runtime` override.
        remove_marker(&paths, STRASSEN_RUNTIME_OVERRIDE).unwrap();
        assert_eq!(read_manual_runtime_override(&paths), Some(stale_rt));
    }

    #[test]
    fn commit_pending_engine_update_clears_stale_strassen_runtime_override() {
        let dir = tempfile::tempdir().unwrap();
        let engine_dir = dir.path().join("engine");
        let store_dir = dir.path().join("store");
        let bin_dir = dir.path().join("bin");
        fs::create_dir_all(engine_dir.join("update")).unwrap();
        fs::create_dir_all(&bin_dir).unwrap();

        let fake_launch = bin_dir.join(BINARY);
        fs::write(&fake_launch, b"fake-cozy").unwrap();
        let stale_rt = bin_dir.join(crate::native_executor::RUNTIME_BIN_NAME);
        fs::write(&stale_rt, b"#!/bin/sh\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            fs::set_permissions(&stale_rt, fs::Permissions::from_mode(0o755)).unwrap();
        }

        let store = crate::storage::open(&store_dir).unwrap();
        let engine = crate::execution::Engine::open(&engine_dir, store).unwrap();
        let paths = Paths::new(&engine_dir, dir.path()).with_strassen_dirs(bin_dir.clone(), bin_dir.clone());
        let updates = Updates::open(paths.clone(), engine, None, None).unwrap();

        // Seed an active manual `--strassen cozy-runtime` override.
        let rt_str = stale_rt.to_string_lossy().into_owned();
        write_marker(&paths, STRASSEN_SHA256, &"a".repeat(64)).unwrap();
        write_marker(&paths, STRASSEN_RUNTIME_OVERRIDE, &rt_str).unwrap();
        assert_eq!(read_manual_runtime_override(&paths), Some(stale_rt.clone()));

        // 1. Combined `--engine` + `--strassen cozy-runtime` (`swapped_runtime = true`) keeps
        //    the explicit runtime override active after commit.
        let pending_combined = Pending {
            status: Status {
                operation: "op-combined-rt".into(),
                state: "starting".into(),
                ..Default::default()
            },
            sdk_before: None,
            binary: Some(fake_launch.clone()),
            dev: true,
            manual_engine: true,
            strassen: Some(StrassenPending {
                backups: vec![StrassenBackup {
                    target: stale_rt.clone(),
                    previous: None,
                }],
                sha256_before: None,
                runtime_override_before: None,
                swapped_runtime: true,
            }),
        };
        write_json(&paths.update("pending.json"), &pending_combined).unwrap();
        updates.commit().unwrap();
        assert_eq!(read_manual_runtime_override(&paths), Some(stale_rt.clone()));
        assert!(updates.has_manual_strassen_override());

        // A build explicitly targeting Engine alone must leave that same executor selected.
        let pending_source = Pending {
            status: Status {
                operation: "op-source-engine".into(),
                state: "starting".into(),
                build: Some(BuildReceipt { source_sha256: "b".repeat(64), ..Default::default() }),
                ..Default::default()
            },
            sdk_before: None,
            binary: Some(fake_launch.clone()),
            dev: true,
            manual_engine: true,
            strassen: None,
        };
        write_json(&paths.update("pending.json"), &pending_source).unwrap();
        updates.commit().unwrap();
        assert_eq!(read_manual_runtime_override(&paths), Some(stale_rt.clone()));
        let committed = updates.update("op-source-engine").unwrap();
        assert_eq!(committed.build.unwrap().source_sha256, "b".repeat(64));

        // 2. Subsequent `--engine <new-cozy>` without `--strassen` clears the runtime override
        //    via an explicit empty marker (never leaving `strassen-runtime-override` absent while
        //    `strassen-sha256` exists), handing execution back to unified `cozy __cozy_runtime`.
        let pending_manual_engine = Pending {
            status: Status {
                operation: "op-manual-engine".into(),
                state: "starting".into(),
                ..Default::default()
            },
            sdk_before: None,
            binary: Some(fake_launch.clone()),
            dev: true,
            manual_engine: true,
            strassen: None,
        };
        write_json(&paths.update("pending.json"), &pending_manual_engine).unwrap();
        updates.commit().unwrap();
        assert_eq!(read_manual_runtime_override(&paths), None);
        assert_eq!(read_marker(&paths, STRASSEN_RUNTIME_OVERRIDE).unwrap().as_deref(), Some(""));
        assert!(updates.has_manual_engine_override());

        // 3. Re-seed `--strassen cozy-runtime`, then commit a combined `--engine` + library-only
        //    `--strassen libvarena.so` (`swapped_runtime = false`): must keep `strassen-sha256`
        //    for the library hold while clearing the stale `cozy-runtime` override to `""`.
        write_marker(&paths, STRASSEN_RUNTIME_OVERRIDE, &rt_str).unwrap();
        assert_eq!(read_manual_runtime_override(&paths), Some(stale_rt.clone()));
        let pending_lib_only = Pending {
            status: Status {
                operation: "op-engine-plus-lib".into(),
                state: "starting".into(),
                ..Default::default()
            },
            sdk_before: None,
            binary: Some(fake_launch.clone()),
            dev: true,
            manual_engine: true,
            strassen: Some(StrassenPending {
                backups: vec![StrassenBackup {
                    target: bin_dir.join("libvarena.so"),
                    previous: None,
                }],
                sha256_before: None,
                runtime_override_before: Some(rt_str.clone()),
                swapped_runtime: false,
            }),
        };
        write_json(&paths.update("pending.json"), &pending_lib_only).unwrap();
        updates.commit().unwrap();
        assert_eq!(read_manual_runtime_override(&paths), None);
        assert_eq!(read_marker(&paths, STRASSEN_RUNTIME_OVERRIDE).unwrap().as_deref(), Some(""));
        assert!(updates.has_manual_strassen_override());

        // 4. Release / rc-dev / flagless un-hold (`manual_engine = false`, `strassen = None`)
        //    clears BOTH `strassen-runtime-override` and `strassen-sha256` cleanly.
        write_marker(&paths, STRASSEN_RUNTIME_OVERRIDE, &rt_str).unwrap();
        assert_eq!(read_manual_runtime_override(&paths), Some(stale_rt));
        let pending_release = Pending {
            status: Status {
                operation: "op-release-unhold".into(),
                state: "starting".into(),
                ..Default::default()
            },
            sdk_before: None,
            binary: Some(fake_launch),
            dev: false,
            manual_engine: false,
            strassen: None,
        };
        write_json(&paths.update("pending.json"), &pending_release).unwrap();
        updates.commit().unwrap();
        assert_eq!(read_manual_runtime_override(&paths), None);
        assert_eq!(read_marker(&paths, STRASSEN_RUNTIME_OVERRIDE).unwrap(), None);
        assert!(!updates.has_manual_strassen_override());
        assert!(!updates.has_manual_engine_override());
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
        )
        .unwrap();
        let paths = Paths::new(&engine_dir, dir.path());
        let updates = Updates::open(paths, engine, Some(lifecycle.clone()), None).unwrap();

        // Hold an in-flight admission so `admitted() > 0` blocks `drain` until its timeout fires.
        let _stuck_admission = lifecycle.admit().unwrap();
        let err = updates
            .drain_with_timeout(Duration::from_millis(50))
            .err()
            .expect("stalled drain must time out");
        assert_eq!(err.kind(), io::ErrorKind::TimedOut);
        let coded = err
            .get_ref()
            .and_then(|inner| inner.downcast_ref::<Coded>())
            .expect("typed Coded error");
        assert_eq!(coded.code, "update_drain_timeout");
        assert!(
            !lifecycle.holding(),
            "dropping Activation on drain timeout must release lifecycle.holding()"
        );
    }
}
