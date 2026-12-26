//! One pinned encrypted filesystem and the owned process that serves it.
//!
//! Call [`run_supervisor`] before parsing the executable's ordinary CLI. A mount starts that
//! private role in the same executable; it watches its exact parent's lifetime and stops the
//! foreground securefs child when that parent ends. Keys are passed through pipes only.
#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

use sha2::{Digest, Sha256};
use std::{
    ffi::OsString,
    fs::{self, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Command, ExitStatus, Stdio},
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};
pub use zeroize::Zeroizing;

mod detached;
mod sys;

pub use detached::{AdoptedMount, SessionControl, SupervisorStatus, control_socket_path};
pub(crate) use sys::{ViewGuard, helper_view};

pub const PROVIDER_VERSION: &str = "2.0.0";
pub(crate) const APFS_MARKER: &str = ".cozy-apfs-v1";
const ROLE: &str = "__cozy_vault_provider";
pub const ROLE_DETACHED: &str = detached::ROLE_DETACHED;
const READY: &[u8; 17] = b"COZY_VAULT_READY\n";
const ARCHIVE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/securefs.zip"));
const LICENSE: &str = include_str!("../helper/LICENSE.securefs.md");
const NOTICES: &[(&str, &str)] = &[
    ("NOTICE.md", include_str!("../helper/NOTICE.md")),
    (
        "licenses/argon2.txt",
        include_str!("../helper/licenses/argon2.txt"),
    ),
    (
        "licenses/cryptopp.txt",
        include_str!("../helper/licenses/cryptopp.txt"),
    ),
    (
        "licenses/abseil.txt",
        include_str!("../helper/licenses/abseil.txt"),
    ),
    (
        "licenses/uni-algo.txt",
        include_str!("../helper/licenses/uni-algo.txt"),
    ),
    (
        "licenses/protobuf.txt",
        include_str!("../helper/licenses/protobuf.txt"),
    ),
    (
        "licenses/mimalloc.txt",
        include_str!("../helper/licenses/mimalloc.txt"),
    ),
    (
        "licenses/doctest.txt",
        include_str!("../helper/licenses/doctest.txt"),
    ),
    (
        "licenses/tclap.txt",
        include_str!("../helper/licenses/tclap.txt"),
    ),
    (
        "licenses/musl.txt",
        include_str!("../helper/licenses/musl.txt"),
    ),
    (
        "licenses/libfuse.txt",
        include_str!("../helper/licenses/libfuse.txt"),
    ),
    (
        "licenses/sources.json",
        include_str!("../helper/licenses/sources.json"),
    ),
];
/// How often a supervisor with no mount event looks whether its view is mounted, until it is.
pub(crate) const STARTUP_SAMPLE: Duration = Duration::from_millis(100);
pub(crate) const CONTROL_ACK: Duration = Duration::from_secs(10);

type TransitionMap = std::collections::BTreeMap<PathBuf, std::sync::Weak<std::sync::Mutex<()>>>;

fn transition(view: &Path) -> std::sync::Arc<std::sync::Mutex<()>> {
    static TRANSITIONS: std::sync::LazyLock<std::sync::Mutex<TransitionMap>> =
        std::sync::LazyLock::new(std::sync::Mutex::default);
    let mut transitions = TRANSITIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    transitions.retain(|_, held| held.strong_count() > 0);
    if let Some(held) = transitions.get(view).and_then(std::sync::Weak::upgrade) {
        return held;
    }
    let held = std::sync::Arc::new(std::sync::Mutex::new(()));
    transitions.insert(view.to_path_buf(), std::sync::Arc::downgrade(&held));
    held
}

impl Error {
    /// What went wrong, without a path or the provider's own words: for a log that may not name the project.
    pub fn cause(&self) -> String {
        match self {
            Self::Provider { operation, code, .. } => format!("{operation} failed ({code:?})"),
            Self::Busy(_) => "in use".into(),
            Self::Platform(error) => error.cause(),
            other => other.to_string(),
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(
        "encrypted projects need securefs {PROVIDER_VERSION}; install it or use a cozy release containing its filesystem provider"
    )]
    HelperMissing,
    #[error("encrypted projects need {0}")]
    DriverMissing(&'static str),
    /// What the provider needs from this computer is missing; `install` is the command that adds it, when this computer's package
    /// manager is known (cl-1000).
    #[error("encrypted projects need {needs} on this computer{}", .install.as_ref().map(|command| format!("; install it with `{command}`")).unwrap_or_default())]
    DependencyMissing {
        needs: &'static str,
        install: Option<String>,
    },
    #[error("{operation}: {source}")]
    Io {
        operation: &'static str,
        #[source]
        source: io::Error,
    },
    #[error("{0}")]
    Invalid(&'static str),
    #[error("{0}")]
    Unsupported(&'static str),
    #[error("encrypted project is still in use; close programs using {} and try locking again", .0.display())]
    Busy(PathBuf),
    #[error(
        "filesystem provider {operation} failed ({code:?}){}; check that {requirements} is installed and available",
        if .said.is_empty() { String::new() } else { format!(": {}", .said) }
    )]
    Provider {
        operation: &'static str,
        code: Option<i32>,
        /// Its last line on stderr, the cause in its words; empty when it said nothing.
        said: String,
        requirements: &'static str,
    },
    #[error(
        "the encrypted filesystem did not become ready within the startup deadline; check {}",
        requirements()
    )]
    NotReady,
    #[error("the encrypted filesystem provider has not exited; locking is not complete")]
    StillRunning,
    #[error(
        "filesystem {0} did not acknowledge; its state is unconfirmed and locking is not complete"
    )]
    ControlTimeout(&'static str),
    #[error(transparent)]
    Platform(#[from] platform::Error),
}

pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn io_error(operation: &'static str) -> impl FnOnce(io::Error) -> Error {
    move |source| Error::Io { operation, source }
}

/// The driver is an explicit prerequisite only for encrypted projects.
pub fn requirements() -> &'static str {
    sys::REQUIREMENTS
}

/// What a Linux computer lacks: FUSE itself, or the FUSE 2 library a custom dynamically linked provider loads (the bundled one
/// links libfuse in).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Missing {
    Fuse,
    Library,
}

/// The command that installs what `missing` names, with this computer's package manager (apt, dnf, pacman or zypper); none where
/// none of them is installed, or off Linux.
pub fn install_command(missing: Missing) -> Option<String> {
    sys::install_command(missing)
}

/// Optional diagnostics log file path set from Calcifer config (`dev = true` + `calcifer.diagnostics`,
/// replacing `COZY_VAULT_PROVIDER_DIAGNOSTICS`, `cl-1380`).
#[cfg(debug_assertions)]
static DIAGNOSTICS_LOG: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

/// Configures the optional debug-build vault provider diagnostics log path (called by Calcifer
/// when `dev = true` and `calcifer.diagnostics = true`).
pub fn set_diagnostics_log(path: Option<PathBuf>) {
    #[cfg(debug_assertions)]
    if let Some(path) = path {
        let _ = DIAGNOSTICS_LOG.set(path);
    }
    #[cfg(not(debug_assertions))]
    let _ = path;
}

#[cfg(debug_assertions)]
#[allow(dead_code)]
pub(crate) fn diagnostics_log() -> Option<&'static Path> {
    DIAGNOSTICS_LOG.get().map(PathBuf::as_path)
}

/// A release must embed its pinned provider; ordinary development builds need not.
pub fn is_bundled() -> bool {
    !ARCHIVE.is_empty()
}

/// A verified executable, with no project key stored in it.
#[derive(Clone, Debug)]
pub struct Provider {
    executable: PathBuf,
    pub(crate) ext: sys::ProviderExt,
}

impl Provider {
    /// Installs the bundled helper without networking, else looks for an explicitly installed
    /// securefs. Nothing calls this for an ordinary project.
    pub fn discover(tools: &Path) -> Result<Self> {
        Self::discover_with(tools, None)
    }

    /// Like [`Self::discover`], honoring an optional `machine.securefs` executable override from
    /// `~/.cozy/config.toml` (`cl-1379`: replaces `COZY_SECUREFS_PROVIDER`).
    pub fn discover_with(tools: &Path, configured: Option<&Path>) -> Result<Self> {
        let directory = tools.join("securefs").join(PROVIDER_VERSION);
        let mut provider = Self::locate(&directory, configured)?;
        sys::configure_discovered(&directory, &mut provider.ext)?;
        Ok(provider)
    }

    fn locate(directory: &Path, configured: Option<&Path>) -> Result<Self> {
        // An explicit local config path (`machine.securefs`) permits rebuilding the independently
        // licensed provider, including relinking modified LGPL components. Never read from env.
        if let Some(path) = configured.filter(|p| !p.as_os_str().is_empty()) {
            return Self::from_path(path.to_path_buf());
        }
        if let Some(native) = sys::locate_native() {
            return Self::from_path(native);
        }
        if is_bundled() {
            platform::durable::private_dir(directory)?;
            let name = sys::HELPER_NAME;
            let mut archive = zip::ZipArchive::new(io::Cursor::new(ARCHIVE))
                .map_err(|_| Error::Invalid("the bundled securefs archive is invalid"))?;
            let mut entry = archive
                .by_name(name)
                .map_err(|_| Error::Invalid("the bundled securefs executable is missing"))?;
            let mut bytes = Vec::new();
            entry
                .read_to_end(&mut bytes)
                .map_err(io_error("read bundled securefs"))?;
            let executable = directory.join(name);
            install(&executable, &bytes, true)?;
            install(
                &directory.join("LICENSE.securefs.md"),
                LICENSE.as_bytes(),
                false,
            )?;
            platform::durable::private_dir(&directory.join("licenses"))?;
            for (name, text) in NOTICES {
                install(&directory.join(name), text.as_bytes(), false)?;
            }
            return Self::from_path(executable);
        }
        let name = sys::HELPER_NAME;
        let cached = directory.join(name);
        if cached.is_file() {
            return Self::from_path(cached);
        }
        // PATH fallback is restricted to debug builds only (`cl-1379`): release builds never pick
        // up an arbitrary `securefs` from a shell's PATH.
        #[cfg(debug_assertions)]
        if let Some(paths) = std::env::var_os("PATH") {
            for directory in std::env::split_paths(&paths) {
                let candidate = directory.join(name);
                if candidate.is_file() {
                    return Self::from_path(candidate);
                }
            }
        }
        Err(Error::HelperMissing)
    }

    /// An explicit development/helper path. Its version must match the supported format tool.
    pub fn from_path(executable: impl Into<PathBuf>) -> Result<Self> {
        let executable = fs::canonicalize(executable.into()).map_err(io_error("find securefs"))?;
        if let Some(ext) = sys::native_ext_for_path(&executable) {
            return Ok(Self { executable, ext });
        }
        let provider = Self {
            executable,
            ext: sys::ProviderExt::default(),
        };
        let output = provider
            .command("version")
            .output()
            .map_err(io_error("run securefs"))?;
        sys::check_version_output(&output)?;
        if !output.status.success() {
            return Err(provider.failure("version", output.status));
        }
        let first = String::from_utf8_lossy(&output.stdout);
        if first.lines().next() != Some("securefs v2.0.0") {
            return Err(Error::Invalid(
                "the installed securefs version is not supported; use securefs 2.0.0",
            ));
        }
        Ok(provider)
    }

    pub fn executable(&self) -> &Path {
        &self.executable
    }

    /// Physical storage is deliberately separate from the shared logical CRDT format.
    pub fn storage_format(&self) -> &'static str {
        sys::storage_format(&self.ext)
    }

    /// Creates only a new encrypted backing directory, never an existing plaintext project.
    /// Lite format encrypts file names and contents while preserving encrypted hierarchy.
    /// If securefs fails, what it began goes, and nothing else: nobody has a key for it. A Mac's image isn't cleared away yet.
    pub fn create(&self, backing: &Path, secret: &[u8]) -> Result<()> {
        validate_secret(secret)?;
        sys::validate_create(&self.ext)?;
        let existed = backing.exists();
        if existed {
            if fs::symlink_metadata(backing)
                .map_err(io_error("read backing directory"))?
                .file_type()
                .is_symlink()
                || !backing.is_dir()
                || fs::read_dir(backing)
                    .map_err(io_error("read backing directory"))?
                    .next()
                    .is_some()
            {
                return Err(Error::Invalid(
                    "encrypted backing storage must be an empty real directory",
                ));
            }
        } else {
            platform::durable::private_dir(backing)?;
        }
        if sys::is_native(&self.ext) {
            return sys::create_native(self, backing, secret);
        }
        let made = self.create_in(backing, secret);
        if made.is_err() {
            // What securefs began, by its name: the place was empty. A folder with anything else in it stays.
            let _ = fs::remove_file(backing.join(".config.pb"));
            if !existed {
                let _ = fs::remove_dir(backing);
            }
        }
        made
    }

    fn create_in(&self, backing: &Path, secret: &[u8]) -> Result<()> {
        let mut command = self.command("create");
        // The secret is the keybag's 256 random bits: securefs's own password stretching adds nothing and cost
        // ~3 s on every create and mount (cl-995). A backing made before keeps its stored parameters and still mounts.
        command
            .args([
                "--format",
                "lite",
                "--argon2-t",
                "1",
                "--argon2-m",
                "8",
                "--argon2-p",
                "1",
            ])
            .arg(backing);
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(io_error("create encrypted filesystem"))?;
        let sent = child
            .stdin
            .take()
            .ok_or(Error::Invalid("securefs stdin is unavailable"))
            .and_then(|mut input| write_secret(&mut input, secret, 2));
        if let Err(error) = sent {
            return Err(self.untaken("create", &mut child, error));
        }
        // A create's words are about an empty backing: never a project file's name.
        let said = child.stderr.take().map(tail_of);
        let status = child
            .wait()
            .map_err(io_error("wait for encrypted filesystem creation"))?;
        let said = said
            .map(|reader| reader.join().unwrap_or_default())
            .unwrap_or_default();
        if status.success() {
            Ok(())
        } else {
            Err(self.failure_said("create", status, &said))
        }
    }

    /// Mounts through the owned supervisor role in this same executable. The caller must have
    /// installed [`run_supervisor`] at its entry point before using this method.
    pub fn mount(
        &self,
        backing: &Path,
        view: &Path,
        secret: &[u8],
        options: MountOptions,
    ) -> Result<Mounted> {
        // A selected free Windows drive can be claimed by another concurrent unlock. Keep
        // preflight through readiness atomic so a second caller refuses, never aliases the
        // first project's mounted drive. The same rule prevents duplicate Unix view mounts.
        let transition = transition(view);
        let _starting = transition
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        validate_secret(secret)?;
        sys::validate_mount_pre_driver(&self.ext, backing)?;
        self.check_driver()?;
        sys::validate_mount_post_driver(&self.ext, backing, &options)?;
        if self.is_mounted(view)? {
            return Err(Error::Busy(view.to_path_buf()));
        }
        let guard = ViewGuard::prepare(view)?;
        let parent = platform::process::Birth::own()?;
        let (mut child, input, control) = if let Some(session) = options.session {
            detached::validate_ctl_token(&session.ctl_token)?;
            let mut child = self.spawn_detached_supervisor(
                backing,
                view,
                &parent,
                &session,
                options.read_only,
            )?;
            let mut stdin = child
                .stdin
                .take()
                .ok_or(Error::Invalid("provider stdin is unavailable"))?;
            let sent = write_secret(&mut stdin, secret, 1).and_then(|()| {
                stdin
                    .write_all(session.ctl_token.as_bytes())
                    .and_then(|()| stdin.write_all(b"\n"))
                    .and_then(|()| stdin.flush())
                    .map_err(io_error("send supervisor control token"))
            });
            drop(stdin);
            if let Err(error) = sent {
                return Err(self.untaken("mount", &mut child, error));
            }
            (
                child,
                None,
                Some(detached::DetachedControl {
                    socket_path: session.socket_path,
                    record_path: session.record_path,
                    ctl_token: session.ctl_token,
                }),
            )
        } else {
            // This very build, which an update can't take away (cl-981): `current_exe()` then names `<path> (deleted)`.
            let mut command = clean_command(&platform::exe::running()?);
            sys::configure_supervisor_command(&self.ext, &mut command);
            command
                .arg(ROLE)
                .arg(&self.executable)
                .arg(backing)
                .arg(view)
                .arg(parent.pid.to_string())
                .arg(parent.start_ticks.to_string())
                .arg(&parent.boot_id)
                .arg(
                    options
                        .idle_timeout
                        .map_or(0, |duration| duration.as_secs())
                        .to_string(),
                )
                .arg(if options.read_only { "1" } else { "0" });
            // Its stderr is read only if it fails before the view is acknowledged: then it says why (its own error, and securefs's
            // words before the mount, which name no project file). After, it stays unread.
            let mut child = command
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .map_err(io_error("start encrypted filesystem supervisor"))?;
            let mut input = child
                .stdin
                .take()
                .ok_or(Error::Invalid("provider stdin is unavailable"))?;
            if let Err(error) = write_secret(&mut input, secret, 1) {
                drop(input);
                return Err(self.untaken("mount", &mut child, error));
            }
            (child, Some(input), None)
        };
        let supervisor_pid = child.id();
        let owner = platform::process::Birth::of(supervisor_pid)
            .and_then(|birth| platform::process::Exact::open(&birth));
        let owner = match owner {
            Ok(Some(owner)) => owner,
            other => {
                drop(input);
                let status = child.wait();
                return Err(match (other, status) {
                    (Err(error), _) => Error::Platform(error),
                    // Exited at once: said with its exit status, as when it exits before it's ready.
                    (_, Ok(status)) => self.failure("mount", status),
                    (_, Err(_)) => {
                        Error::Invalid("the filesystem supervisor exited before it could be owned")
                    }
                });
            }
        };
        let mut mounted = Mounted {
            provider: self.clone(),
            view: view.to_path_buf(),
            child: Some(child),
            input,
            guard: Some(guard),
            owner,
            state: sys::MountState::empty(),
            helpers: Vec::new(),
            control,
            detached: false,
            retired: false,
        };
        let mut output = mounted
            .child
            .as_mut()
            .and_then(|c| c.stdout.take())
            .ok_or(Error::Invalid("provider readiness pipe is unavailable"))?;
        let (ready, readiness) = mpsc::channel();
        thread::spawn(move || {
            let mut marker = [0u8; 17];
            let result = output.read_exact(&mut marker).map(|()| marker == *READY);
            let _ = ready.send(result);
        });
        // The supervisor acknowledges once the view is mounted; an exit closes the pipe first.
        // Never kill a still-progressing attach/mount on a magic 60 s clock (cl-1377, security:
        // killing an active `hdiutil attach` client can leave an orphaned decrypted volume behind).
        let mut watcher = platform::liveness::PidWatcher::new(supervisor_pid, Instant::now());
        loop {
            match readiness.recv_timeout(platform::liveness::SAMPLE_INTERVAL) {
                Ok(Ok(true)) => break,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    let report = watcher.check(Instant::now(), 0);
                    if report.is_stalled() {
                        if report.evidence == Some(platform::liveness::Evidence::Exited) {
                            // Give the pipe reader thread a beat to deliver EOF/marker.
                            continue;
                        }
                        sys::debug_readiness(view, mounted.provider_pid());
                        return Err(Error::NotReady);
                    }
                }
                Ok(_) | Err(mpsc::RecvTimeoutError::Disconnected) => {
                    if mounted.owner.wait_for(CONTROL_ACK)?
                        && let Some(status) = mounted
                            .child
                            .as_mut()
                            .and_then(|c| c.try_wait().transpose())
                            .transpose()
                            .map_err(io_error("read filesystem supervisor status"))?
                    {
                        let said = mounted
                            .child
                            .as_mut()
                            .and_then(|c| c.stderr.take())
                            .map(|stderr| said_within(stderr, CONTROL_ACK))
                            .unwrap_or_default();
                        return Err(self.failure_said("mount", status, &said));
                    }
                    return Err(Error::Invalid(
                        "provider failed to acknowledge its owned mount",
                    ));
                }
            }
        }
        if self.is_mounted(view)? {
            if let Some(guard) = &mounted.guard {
                guard.seal()?;
            }
            let (state, helpers) = sys::MountState::capture(
                self,
                backing,
                view,
                supervisor_pid,
                "the mounted filesystem has no verified provider identity",
            )?;
            mounted.state = state;
            mounted.helpers = helpers;
            return Ok(mounted);
        }
        Err(Error::NotReady)
    }

    fn spawn_detached_supervisor(
        &self,
        backing: &Path,
        view: &Path,
        parent: &platform::process::Birth,
        session: &SessionControl,
        read_only: bool,
    ) -> Result<Child> {
        let boot_id = if parent.boot_id.is_empty() {
            "-"
        } else {
            &parent.boot_id
        };
        let args: Vec<OsString> = vec![
            OsString::from(ROLE_DETACHED),
            self.executable.as_os_str().to_owned(),
            backing.as_os_str().to_owned(),
            view.as_os_str().to_owned(),
            session.runtime.as_os_str().to_owned(),
            session.socket_path.as_os_str().to_owned(),
            session.record_path.as_os_str().to_owned(),
            OsString::from(parent.pid.to_string()),
            OsString::from(parent.start_ticks.to_string()),
            OsString::from(boot_id),
            OsString::from(session.idle_timeout_s.to_string()),
            OsString::from(detached::fmt_opt_ms(session.idle_deadline_ms)),
            OsString::from(detached::fmt_opt_ms(session.hard_deadline_ms)),
            OsString::from(if read_only { "1" } else { "0" }),
        ];

        if let Some(child) = sys::try_spawn_detached_scoped(&self.ext, session, &args)? {
            return Ok(child);
        }

        let mut command = clean_command(&platform::exe::running()?);
        sys::configure_detached_command(&self.ext, &mut command);
        command
            .args(&args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        platform::process::spawn_detached_piped(&mut command).map_err(Error::Platform)
    }

    /// Adopts a still-running detached mount supervisor from a previous Calcifer process.
    /// Verifies the supervisor's exact process birth, authenticates over its control socket via
    /// `ATTACH`, and confirms the live kernel mount identity before returning a [`Mounted`] handle.
    pub fn adopt(&self, adopted: AdoptedMount) -> Result<(Mounted, SupervisorStatus)> {
        detached::validate_ctl_token(&adopted.ctl_token)?;
        let owner = platform::process::Exact::open(&adopted.supervisor_birth)?.ok_or(
            Error::Invalid("the detached filesystem supervisor has already exited"),
        )?;
        let control = detached::DetachedControl {
            socket_path: adopted.socket_path,
            record_path: adopted.record_path,
            ctl_token: adopted.ctl_token,
        };
        let own = platform::process::Birth::own()?;
        let status = control.attach(&own)?;
        if !status.mounted || status.supervisor_pid != adopted.supervisor_birth.pid {
            return Err(Error::Invalid(
                "the detached filesystem supervisor reported an invalid or unmounted state",
            ));
        }
        if !self.is_mounted(&adopted.view)? {
            return Err(Error::NotReady);
        }
        let (state, helpers) = sys::MountState::capture(
            self,
            &adopted.backing,
            &adopted.view,
            adopted.supervisor_birth.pid,
            "the adopted filesystem has no verified provider identity",
        )?;
        let mounted = Mounted {
            provider: self.clone(),
            view: adopted.view,
            child: None,
            input: None,
            guard: None,
            owner,
            state,
            helpers,
            control: Some(control),
            detached: false,
            retired: false,
        };
        Ok((mounted, status))
    }

    pub fn is_mounted(&self, view: &Path) -> Result<bool> {
        sys::is_mounted(self, view)
    }

    pub(crate) fn command(&self, operation: &str) -> Command {
        let mut command = clean_command(&self.executable);
        sys::apply_provider_env(&self.ext, &mut command);
        command.arg(operation);
        command
    }

    pub(crate) fn failure(&self, operation: &'static str, status: ExitStatus) -> Error {
        self.failure_said(operation, status, &[])
    }

    /// A provider's failure with what it said on stderr: its last line in the error.
    pub(crate) fn failure_said(
        &self,
        operation: &'static str,
        status: ExitStatus,
        stderr: &[u8],
    ) -> Error {
        let text = String::from_utf8_lossy(stderr);
        let said = text
            .lines()
            .rev()
            .map(str::trim)
            .find(|line| !line.is_empty())
            .unwrap_or_default();
        let said = if said.chars().count() > 240 {
            format!("{}…", said.chars().take(240).collect::<String>())
        } else {
            said.to_owned()
        };
        Error::Provider {
            operation,
            code: status.code(),
            said,
            requirements: requirements(),
        }
    }

    /// Why `child` didn't take its secret: what it says of its own end, else `error`. It's ended first, as securefs takes the end of a pipe
    /// for the end of the secret.
    pub(crate) fn untaken(
        &self,
        operation: &'static str,
        child: &mut Child,
        error: Error,
    ) -> Error {
        let _ = child.kill();
        let said = child
            .stderr
            .take()
            .map(|stderr| said_within(stderr, CONTROL_ACK));
        match child.wait() {
            Ok(status) if status.code().is_some_and(|code| code != 0) => {
                self.failure_said(operation, status, &said.unwrap_or_default())
            }
            _ => error,
        }
    }

    /// Check native driver prerequisites without creating backing storage, mounts or provider processes.
    pub fn check_driver(&self) -> Result<()> {
        sys::check_driver(&self.ext)
    }
}

#[derive(Clone, Debug, Default)]
pub struct MountOptions {
    /// Normally None: Calcifer owns viewing-session expiration.
    pub idle_timeout: Option<Duration>,
    pub read_only: bool,
    /// When `Some`, spawns a login-session-scoped detached supervisor (`ROLE_DETACHED`) that
    /// survives Calcifer restarts and self-enforces deadlines. When `None`, stays parent-bound.
    pub session: Option<SessionControl>,
}

/// A live owned provider. Keep this value after a Busy result; manual locking must not forcibly
/// discard open writes. Dropping it without [`Self::detach`] is shutdown/abort: EOF or `END`
/// tells the supervisor to stop serving.
pub struct Mounted {
    provider: Provider,
    view: PathBuf,
    child: Option<Child>,
    input: Option<ChildStdin>,
    guard: Option<ViewGuard>,
    owner: platform::process::Exact,
    state: sys::MountState,
    helpers: Vec<platform::process::Exact>,
    control: Option<detached::DetachedControl>,
    detached: bool,
    retired: bool,
}

/// Whether what serves a view is held up in the kernel, as by a slow disk: until that's over it can't end, not even if killed.
fn held_up(helpers: &[platform::process::Exact]) -> bool {
    helpers
        .iter()
        .any(|helper| platform::process::in_kernel(helper.birth().pid).is_some())
}

/// How long an unmount waits for a provider that's held up. A lock past its deadline has no longer.
const HELD_UP: Duration = Duration::from_secs(60);

impl Mounted {
    pub fn view(&self) -> &Path {
        &self.view
    }
    pub fn provider_pid(&self) -> u32 {
        self.owner.birth().pid
    }
    /// Exact process birth of the mount supervisor (for persisting detached mount records).
    pub fn supervisor_birth(&self) -> &platform::process::Birth {
        self.owner.birth()
    }
    /// Where its view's directory is now, wherever its folder moved (Linux, macOS): None where that can't be known.
    pub fn view_now(&self) -> Option<PathBuf> {
        self.state.view_now(self.guard.as_ref())
    }
    /// What serves the view: the supervisor, whose exit is the mount's end (a lock, its provider dying, an unmount from outside), then
    /// what it runs, which may end a little after it.
    pub fn serving(&self) -> Result<Vec<platform::process::Exact>> {
        Ok(std::iter::once(&self.owner)
            .chain(&self.helpers)
            .map(platform::process::Exact::try_clone)
            .collect::<std::result::Result<_, _>>()?)
    }
    /// What ends this mount from outside its owner, which a step that never returns may hold.
    pub fn ender(&self) -> Result<Ender> {
        Ok(Ender {
            owner: self.owner.try_clone()?,
            supervisor: self.owner.birth().pid,
            helpers: self
                .helpers
                .iter()
                .map(platform::process::Exact::try_clone)
                .collect::<std::result::Result<_, _>>()?,
            view: self.view.clone(),
        })
    }
    /// Detaches this controller handle from a live detached supervisor without unmounting, killing
    /// the provider, or removing its mount record. Used when Calcifer restarts or shuts down.
    pub fn detach(mut self) {
        self.detached = true;
        self.retired = true;
        self.state.disarm();
    }
    /// Syncs viewing-session deadlines and active-work hold state to a detached supervisor.
    /// No-op for parent-bound mounts.
    pub fn touch(
        &self,
        idle_deadline_ms: Option<i64>,
        hard_deadline_ms: Option<i64>,
        held: u8,
    ) -> Result<()> {
        match &self.control {
            Some(control) => control.touch(idle_deadline_ms, hard_deadline_ms, held),
            None => Ok(()),
        }
    }
    /// Updates policy/deadlines in a detached supervisor after in-place reauthorization (`unlock`).
    /// No-op for parent-bound mounts.
    pub fn reauth(
        &self,
        idle_timeout_s: u64,
        idle_deadline_ms: Option<i64>,
        hard_deadline_ms: Option<i64>,
    ) -> Result<()> {
        match &self.control {
            Some(control) => control.reauth(idle_timeout_s, idle_deadline_ms, hard_deadline_ms),
            None => Ok(()),
        }
    }
    /// Queries a detached supervisor's live status (`None` for parent-bound mounts).
    pub fn status(&self) -> Result<Option<SupervisorStatus>> {
        match &self.control {
            Some(control) => control.status().map(Some),
            None => Ok(None),
        }
    }
    pub fn is_mounted(&self) -> Result<bool> {
        if self.retired {
            return Ok(false);
        }
        if self.owner.wait_for(Duration::ZERO)? {
            return Ok(false);
        }
        for helper in &self.helpers {
            if helper.wait_for(Duration::ZERO)? {
                return Ok(false);
            }
        }
        self.state.is_current(&self.provider, &self.view)
    }

    /// Reconciles an unexpectedly exited supervisor before the caller checks mount status.
    /// Native disk-image keys live in the kernel, so an exited helper alone is not a lock.
    pub fn reconcile(&mut self) -> Result<()> {
        if self.retired {
            return Ok(());
        }
        if self.owner.wait_for(Duration::ZERO)? {
            if let Some(child) = &mut self.child {
                let _ = child
                    .try_wait()
                    .map_err(io_error("reap filesystem supervisor"))?;
            }
            self.input.take();
            for helper in &self.helpers {
                if !helper.wait_for(Duration::ZERO)? {
                    let _ = helper.kill();
                }
            }
            if self.helpers.iter().any(|helper| !helper.ended()) {
                return Err(Error::StillRunning);
            }
            self.state.reconcile_dead(&self.provider, &self.view)?;
            if let Some(guard) = &self.guard {
                guard.seal()?;
            }
            self.retired = true;
        }
        Ok(())
    }

    /// Normal unmount only. An open player/editor can return Busy; its handle and provider stay
    /// owned here. A successful result means the readable view and key-holding helper are gone.
    pub fn try_unmount(&mut self) -> Result<()> {
        let transition = transition(&self.view);
        let _transition = transition
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.reconcile()?;
        if self.retired {
            return Ok(());
        }
        let acknowledgement = sys::shutdown_ack(&self.provider.ext);
        let began = Instant::now();
        let going = || began.elapsed() < HELD_UP && held_up(&self.helpers);
        if let Some(control) = &self.control {
            let lock_timeout = acknowledgement
                .saturating_mul(2)
                .saturating_add(Duration::from_secs(3));
            match control.lock(&self.view, lock_timeout, going) {
                Ok(()) => {}
                Err(Error::Busy(view)) => return Err(Error::Busy(view)),
                Err(error) => {
                    if !self.owner.wait_for(Duration::ZERO)? {
                        return Err(error);
                    }
                }
            }
        } else {
            if self.is_mounted()? {
                sys::unmount_live(&self.provider, &self.view, None)?;
            }
            self.input.take();
        }
        while !self.owner.wait_for(acknowledgement)? {
            if !going() {
                return Err(Error::StillRunning);
            }
        }
        if let Some(child) = &mut self.child {
            child
                .try_wait()
                .map_err(io_error("wait for filesystem shutdown"))?;
        }
        self.reconcile()?;
        if let Some(guard) = &self.guard {
            guard.seal()?;
        }
        Ok(())
    }

    /// Ends a mount only its owner works in, once what the owner wrote there is on disk. Nobody was given its view, so what still holds
    /// it (an indexer looking at each new mount, a program the owner is just starting) isn't waited for.
    pub fn finish(&mut self) -> Result<()> {
        match self.try_unmount() {
            Err(Error::Busy(_)) => {
                #[cfg(target_os = "linux")]
                reopen(&self.view)?;
                self.end()
            }
            finished => finished,
        }
    }

    /// Ends the view whatever still holds it, for a lock whose machine doesn't answer and so can't let go of the files it has open
    /// there (cl-1064): the supervisor stops its provider, and the key goes with it. Whatever has files open in the view gets
    /// errors from then on; the dead mount is detached.
    pub fn end(&mut self) -> Result<()> {
        let transition = transition(&self.view);
        let _transition = transition
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.reconcile()?;
        if self.retired {
            return Ok(());
        }
        if let Some(control) = &self.control {
            let _ = control.end(CONTROL_ACK + Duration::from_secs(2));
        } else {
            self.input.take();
        }
        let acknowledgement = match &self.control {
            Some(_) => CONTROL_ACK,
            None => sys::shutdown_ack(&self.provider.ext),
        };
        if !self.owner.wait_for(acknowledgement)? {
            if self.control.is_some() {
                for process in platform::process::tree(self.owner.birth().pid) {
                    let _ = process.kill();
                }
                let _ = self.owner.kill();
                if !self.owner.wait_for(Duration::from_secs(2))? {
                    return Err(Error::StillRunning);
                }
            } else {
                return Err(Error::StillRunning);
            }
        }
        if let Some(child) = &mut self.child {
            child
                .try_wait()
                .map_err(io_error("wait for filesystem shutdown"))?;
        }
        self.reconcile()?;
        if let Some(guard) = &self.guard {
            guard.seal()?;
        }
        Ok(())
    }
}

/// Opens each file under `dir` again, so nothing of it stays cached after the mount.
#[cfg(target_os = "linux")]
fn reopen(dir: &Path) -> Result<()> {
    let failed = || io_error("reopen the mount's files");
    for entry in std::fs::read_dir(dir).map_err(failed())? {
        let entry = entry.map_err(failed())?;
        let kind = entry.file_type().map_err(failed())?;
        if kind.is_dir() {
            reopen(&entry.path())?;
        } else if kind.is_file() {
            std::fs::File::open(entry.path()).map_err(failed())?;
        }
    }
    Ok(())
}

/// How long letting go of a view waits on what serves it before it ends it (cl-1124): a provider under a backing removed from outside
/// (Windows) never ends on its own, and a drop that waits on it without end hung a lock's caller, a swap and a restart.
const LET_GO: Duration = Duration::from_secs(10);

impl Drop for Mounted {
    fn drop(&mut self) {
        if self.detached || self.retired {
            return;
        }
        if let Some(control) = &self.control {
            let _ = control.end(detached::RPC_TIMEOUT);
        }
        self.input.take();
        // A failed startup cannot return while its delayed helper could still expose a view.
        // EOF or `END` makes the supervisor stop its owned provider before this process releases it; one that doesn't within `LET_GO` is
        // ended with its tree, never waited on without end.
        if !self.owner.wait_for(LET_GO).unwrap_or(false) {
            for process in platform::process::tree(self.owner.birth().pid) {
                let _ = process.kill();
            }
            let _ = self.owner.kill();
        }
        if let Some(child) = &mut self.child {
            let _ = child.wait();
        }
        if self.reconcile().is_err() {
            for helper in &self.helpers {
                if !helper.wait_for(LET_GO).unwrap_or(false) {
                    let _ = helper.kill();
                }
            }
            // Past the helpers' exits, only a kernel or disk-image cleanup still settling, waited on for `LET_GO` at most.
            let began = std::time::Instant::now();
            while self.reconcile().is_err() && began.elapsed() < LET_GO {
                thread::sleep(Duration::from_millis(100));
            }
        }
        if let Some(guard) = &self.guard {
            let _ = guard.seal();
        }
        if let Some(control) = &self.control {
            let _ = fs::remove_file(&control.socket_path);
            let _ = fs::remove_file(&control.record_path);
        }
        self.state.on_drop();
    }
}

/// A mount's supervisor, provider and helpers by their handles, and its view: a process stopping past its deadline ends it with them
/// rather than leave it mounted and its key held.
pub struct Ender {
    owner: platform::process::Exact,
    supervisor: u32,
    helpers: Vec<platform::process::Exact>,
    view: PathBuf,
}

impl Ender {
    /// Ends it now, whatever it's doing: the supervisor's tree (its provider with it) and the helpers killed, then the view taken off
    /// the mount table. One that ended already is left as it is.
    pub fn end(&self) {
        let live = !self.owner.wait_for(Duration::ZERO).unwrap_or(true);
        if live {
            for process in platform::process::tree(self.supervisor) {
                let _ = process.kill();
            }
            let _ = self.owner.kill();
            let _ = self.owner.wait_for(Duration::from_secs(2));
        }
        for helper in &self.helpers {
            if !helper.wait_for(Duration::ZERO).unwrap_or(true) {
                let _ = helper.kill();
            }
        }
        sys::ender_cleanup(&self.view, live);
    }
}

/// Detaches a view an earlier, ended process left mounted, so its runtime folder can go. Only the
/// mount table is read: a dead provider's endpoint can hang any probe of the view itself.
pub fn detach_stale(view: &Path) {
    sys::detach_stale(view);
}

/// Whether something is mounted at `view`, by the mount table alone; a Windows view has no folder, so nothing else can be there.
pub fn mounted(view: &Path) -> Result<bool> {
    sys::mounted(view)
}

/// Detaches the view mounted at `view` from where its project's folder is now, the folder having moved with it (Linux). What serves
/// it sees that and ends. macOS and Windows end a moved view with what serves it.
pub fn detach_moved(view: &Path) {
    sys::detach_moved(view);
}

/// Takes away the view at `view`, which an ended process's supervisor still serves: [`Error::Busy`] if a program has a file open in it.
/// What serves it ends with it.
pub fn end_left(view: &Path) -> Result<()> {
    sys::end_left(view)
}

/// A Unix private directory view, or an unused Windows drive root. Drive mounts disappear on
/// lock and can never fall through into an ordinary writable directory.
pub fn view_path(runtime: &Path) -> Result<PathBuf> {
    sys::view_path(runtime)
}

/// Called before ordinary command parsing. None means this is a normal CLI invocation. This
/// role never starts a daemon, reads project account credentials or logs its stdin secret.
pub fn run_supervisor() -> Option<i32> {
    let arguments: Vec<OsString> = std::env::args_os().collect();
    let role = arguments.get(1)?.to_str()?;
    let outcome = match role {
        ROLE => supervise(&arguments[2..]),
        ROLE_DETACHED => detached::supervise_detached(&arguments[2..]),
        _ => return None,
    };
    Some(match outcome {
        Ok(()) => 0,
        // Its stderr is read by the mount that started it, and only when it fails: the cause on one line.
        // Written, never `eprintln!`: once its mount has returned no one reads this pipe, and a closed one must not panic.
        Err(error) => {
            let mut stderr = io::stderr().lock();
            let _ = match &error {
                Error::Provider {
                    operation,
                    code,
                    said,
                    ..
                } => match said.is_empty() {
                    true => writeln!(stderr, "securefs {operation} failed ({code:?})"),
                    false => writeln!(stderr, "securefs {operation} failed ({code:?}): {said}"),
                },
                other => writeln!(stderr, "{other}"),
            };
            1
        }
    })
}

fn supervise(arguments: &[OsString]) -> Result<()> {
    platform::private_exec::disable_project_parent_dumps().map_err(|_| {
        Error::Invalid("cannot protect filesystem unlock material from process dumps")
    })?;
    if arguments.len() != 8 {
        return Err(Error::Invalid("invalid filesystem supervisor arguments"));
    }
    let number = |index: usize| {
        arguments[index]
            .to_str()
            .and_then(|value| value.parse::<u64>().ok())
            .ok_or(Error::Invalid("invalid filesystem supervisor parent"))
    };
    let pid = u32::try_from(number(3)?)
        .map_err(|_| Error::Invalid("invalid filesystem supervisor parent"))?;
    let birth = platform::process::Birth {
        pid,
        start_ticks: number(4)?,
        boot_id: arguments[5].to_string_lossy().into_owned(),
    };
    let parent = platform::process::Exact::open(&birth)?.ok_or(Error::Invalid(
        "the filesystem controller has already exited",
    ))?;
    let provider = Provider::from_path(PathBuf::from(&arguments[0]))?;
    let backing = PathBuf::from(&arguments[1]);
    let view = PathBuf::from(&arguments[2]);
    let guard = ViewGuard::prepare(&view)?;
    let mut input = io::stdin();
    let mut secret = Zeroizing::new(vec![0; 44]);
    input
        .read_exact(&mut secret)
        .map_err(io_error("read filesystem unlock material"))?;
    if secret[43] != b'\n' {
        return Err(Error::Invalid("invalid filesystem unlock material"));
    }
    validate_secret(&secret[..43])?;
    if sys::is_native(&provider.ext) {
        return sys::serve_native(sys::NativeServeRequest {
            provider,
            backing,
            view,
            secret,
            parent,
            input,
            guard,
            read_only: arguments[7] == "1",
        });
    }
    let mut command = provider.command("mount");
    sys::configure_securefs_mount(&mut command)?;
    let idle = number(6)?;
    if idle > 0 {
        command.arg("--max-idle-seconds").arg(idle.to_string());
    }
    if arguments[7] == "1" {
        command.args(["-o", "ro"]);
    }
    command.arg(&backing).arg(helper_view(&view));
    let mut child = OwnedChild {
        child: command
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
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
    let sent = provider_input.write_all(&secret);
    drop(provider_input);
    if let Err(error) = sent.map_err(io_error("unlock securefs")) {
        return Err(provider.untaken("mount", &mut child.child, error));
    }
    drop(secret);
    // What securefs says before its view is mounted is its cause if the mount fails (a driver, a path, a DLL): kept till then.
    // After, a filesystem error can name a project's file, so nothing it says is kept.
    let words = child.child.stderr.take().map(Words::listen);
    let (heard, mounts) = listen(input, parent, Some(child.child.id()))?;
    let mut sealed = false;
    loop {
        if let Some(status) = child
            .child
            .try_wait()
            .map_err(io_error("read securefs status"))?
        {
            if status.success() {
                return Ok(());
            }
            let said = match (&words, sealed) {
                (Some(words), false) => words.said(),
                _ => Vec::new(),
            };
            return Err(provider.failure_said("mount", status, &said));
        }
        if !sealed && provider.is_mounted(&view).unwrap_or(false) {
            child.identity.capture(&provider, &view)?;
            guard.seal()?;
            sealed = true;
            if let Some(words) = &words {
                words.forget();
            }
            acknowledge()?;
        }
        // Where no mount event comes (Windows), the view is sampled until it's mounted.
        let next = match sealed || mounts {
            true => heard.recv().map_err(|_| false),
            false => heard
                .recv_timeout(STARTUP_SAMPLE)
                .map_err(|e| e == mpsc::RecvTimeoutError::Timeout),
        };
        if matches!(next, Ok(Heard::Stop) | Err(false)) {
            child
                .identity
                .unmount_if_current(&provider, &view, Duration::from_secs(2));
            // Shutdown is not a normal lock: if open handles prevent unmount, terminating the
            // provider makes further reads fail and its key disappear. The underlay is sealed.
            let _ = child.child.kill();
            let _ = child.child.wait();
            child.identity.cleanup_dead(&view);
            return Ok(());
        }
    }
}

/// What a supervisor waits on: its parent's stdin closing or its exit (`Stop`), its provider's exit, a mount coming or going.
pub(crate) enum Heard {
    Stop,
    Child,
    Mounts,
}

/// Each on a thread of its own, blocked with no timeout. Whether mounts are heard (not on Windows).
pub(crate) fn listen(
    mut input: io::Stdin,
    parent: platform::process::Exact,
    child: Option<u32>,
) -> Result<(mpsc::Receiver<Heard>, bool)> {
    let (tell, heard) = mpsc::channel();
    let told = tell.clone();
    thread::spawn(move || {
        let _ = input.read(&mut [0]);
        let _ = told.send(Heard::Stop);
    });
    let told = tell.clone();
    thread::spawn(move || {
        let _ = parent.wait();
        let _ = told.send(Heard::Stop);
    });
    if let Some(pid) = child {
        let exact = platform::process::Birth::of(pid)
            .and_then(|birth| platform::process::Exact::open(&birth))?;
        let told = tell.clone();
        thread::spawn(move || {
            if let Some(exact) = exact {
                let _ = exact.wait();
            }
            let _ = told.send(Heard::Child);
        });
    }
    let Ok(changes) = platform::mounts::Changes::new() else {
        return Ok((heard, false));
    };
    thread::spawn(
        move || {
            while changes.wait().is_ok() && tell.send(Heard::Mounts).is_ok() {}
        },
    );
    Ok((heard, true))
}

pub(crate) fn acknowledge() -> Result<()> {
    let mut output = io::stdout().lock();
    output
        .write_all(READY)
        .and_then(|()| output.flush())
        .map_err(io_error("acknowledge owned encrypted mount"))
}

pub(crate) struct OwnedChild {
    pub(crate) child: Child,
    pub(crate) view: PathBuf,
    pub(crate) identity: sys::ChildIdentity,
}

impl Drop for OwnedChild {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        self.identity.cleanup_dead(&self.view);
    }
}

pub(crate) fn clean_command(program: &Path) -> Command {
    let mut command = Command::new(program);
    command.env_clear();
    for name in [
        "PATH",
        "HOME",
        "SystemRoot",
        "WINDIR",
        "TEMP",
        "TMP",
        "TMPDIR",
        "USERPROFILE",
    ] {
        if let Some(value) = std::env::var_os(name) {
            command.env(name, value);
        }
    }
    command.env("LC_ALL", "C");
    command
}

/// How much of a provider's stderr a failure keeps: its last bytes, where the cause is.
const TAIL: usize = 4096;

/// `stream` read to its end on a thread of its own, its last `TAIL` bytes kept.
pub(crate) fn tail_of(mut stream: impl Read + Send + 'static) -> thread::JoinHandle<Vec<u8>> {
    thread::spawn(move || {
        let (mut kept, mut chunk) = (Vec::new(), [0u8; 1024]);
        while let Ok(read) = stream.read(&mut chunk) {
            if read == 0 {
                break;
            }
            kept.extend_from_slice(&chunk[..read]);
            if kept.len() > TAIL {
                kept.drain(..kept.len() - TAIL);
            }
        }
        kept
    })
}

/// What an exited supervisor said on stderr, waited for at most `budget`: a grandchild still holding the pipe never stalls a refusal.
fn said_within(stderr: impl Read + Send + 'static, budget: Duration) -> Vec<u8> {
    let (tell, heard) = mpsc::channel();
    let reader = tail_of(stderr);
    thread::spawn(move || {
        let _ = tell.send(reader.join().unwrap_or_default());
    });
    heard.recv_timeout(budget).unwrap_or_default()
}

/// securefs's stderr as a supervisor reads it: drained always, so securefs never blocks on it, and kept only until `forget`.
pub(crate) struct Words {
    kept: std::sync::Arc<std::sync::Mutex<Option<Vec<u8>>>>,
    /// Told once its reader has read to the stream's end.
    ended: mpsc::Receiver<()>,
}

impl Words {
    pub(crate) fn listen(mut stream: std::process::ChildStderr) -> Self {
        let kept = std::sync::Arc::new(std::sync::Mutex::new(Some(Vec::new())));
        let into = kept.clone();
        let (tell, ended) = mpsc::channel();
        thread::spawn(move || {
            let mut chunk = [0u8; 1024];
            while let Ok(read) = stream.read(&mut chunk) {
                if read == 0 {
                    break;
                }
                if let Some(kept) = into
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .as_mut()
                {
                    kept.extend_from_slice(&chunk[..read]);
                    if kept.len() > TAIL {
                        kept.drain(..kept.len() - TAIL);
                    }
                }
            }
            let _ = tell.send(());
        });
        Self { kept, ended }
    }

    /// What it said, once it exited: read to the stream's end, which its exit closes, or what came within `CONTROL_ACK`, as a
    /// grandchild still holding the pipe never stalls a refusal (`said_within`).
    pub(crate) fn said(&self) -> Vec<u8> {
        let _ = self.ended.recv_timeout(CONTROL_ACK);
        self.kept
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
            .unwrap_or_default()
    }

    /// The view is mounted: nothing it says from now on is kept.
    pub(crate) fn forget(&self) {
        *self
            .kept
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn control_status(
    mut command: Command,
    operation: &'static str,
    budget: Duration,
) -> Result<ExitStatus> {
    let child = command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(io_error("start filesystem control command"))?;
    control_process(child, operation, budget).map(|(status, _)| status)
}

pub(crate) fn control_process(
    mut child: Child,
    operation: &'static str,
    budget: Duration,
) -> Result<(ExitStatus, Child)> {
    let exact = platform::process::Birth::of(child.id())
        .and_then(|birth| platform::process::Exact::open(&birth))?;
    if exact.map_or(Ok(true), |exact| exact.wait_for(budget))? {
        let status = child
            .wait()
            .map_err(io_error("read filesystem control acknowledgment"))?;
        return Ok((status, child));
    }
    let _ = child.kill();
    // No key is passed to a control process. Reap separately so a wedged driver does
    // not hold Calcifer's session mutex; the actual provider is separately owned.
    thread::spawn(move || {
        let _ = child.wait();
    });
    Err(Error::ControlTimeout(operation))
}

pub(crate) fn validate_secret(secret: &[u8]) -> Result<()> {
    if secret.len() != 43
        || !secret
            .iter()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    {
        return Err(Error::Invalid("invalid project unlock material"));
    }
    Ok(())
}

/// `copies` lines of `secret` in one write. From a pipe securefs reads one line, on Windows two, and then ends: a second write could come
/// after that (cl-1703). It takes the end of the pipe for the end of a line, so half a line must never get there.
fn write_secret(output: &mut impl Write, secret: &[u8], copies: usize) -> Result<()> {
    let mut lines = Zeroizing::new(Vec::with_capacity((secret.len() + 1) * copies));
    for _ in 0..copies {
        lines.extend_from_slice(secret);
        lines.push(b'\n');
    }
    output
        .write_all(&lines)
        .and_then(|()| output.flush())
        .map_err(io_error("send project unlock material"))
}

/// `bytes` as the file `path`, unless it holds them already.
fn install(path: &Path, bytes: &[u8], executable: bool) -> Result<()> {
    if fs::read(path).is_ok_and(|held| held == bytes) {
        return Ok(());
    }
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let name = format!(
        ".install-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    );
    let temporary = path.with_file_name(name);
    let result = (|| {
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&temporary)
            .map_err(io_error("stage bundled filesystem provider"))?;
        file.write_all(bytes)
            .map_err(io_error("write bundled filesystem provider"))?;
        sys::install_permissions(&file, executable)?;
        file.sync_all()
            .map_err(io_error("persist bundled filesystem provider"))?;
        drop(file);
        sys::install_commit(&temporary, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(temporary);
    }
    result
}

/// Builds a strict owner-only WinFsp `FileSecurity` SDDL string (`O:<sid>G:<sid>D:P(A;;FA;;;<sid>)`)
/// for a validated Windows SID (`S-1-...`). Rejects malformed or option-injecting SIDs (`cl-1384`).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn windows_owner_only_file_security_sddl(sid: &str) -> Result<String> {
    let valid_sid = sid.starts_with("S-1-")
        && sid.len() >= 7
        && sid.len() <= 184
        && sid
            .strip_prefix("S-")
            .is_some_and(|rest| {
                !rest.is_empty()
                    && rest
                        .split('-')
                        .all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()))
            });
    if !valid_sid {
        return Err(Error::Invalid("invalid Windows account SID for encrypted mount"));
    }
    Ok(format!("O:{sid}G:{sid}D:P(A;;FA;;;{sid})"))
}

/// Returns the `-o` arguments passed to bundled `securefs` on Windows to override its hardcoded
/// `-ouid=-1,gid=-1,umask=0` (`0777` / `Everyone` full access) with single-user isolation
/// (`umask=0077` + protected owner-only DACL via `FileSecurity`, `cl-1384`).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn windows_securefs_isolation_args(sid: &str) -> Result<Vec<String>> {
    let sddl = windows_owner_only_file_security_sddl(sid)?;
    Ok(vec![
        "-o".to_owned(),
        "umask=0077".to_owned(),
        "-o".to_owned(),
        format!("FileSecurity={sddl}"),
    ])
}

#[cfg(test)]
mod windows_isolation_tests {
    use super::*;

    #[test]
    fn windows_securefs_isolation_builds_protected_owner_only_dacl_and_umask() {
        let sid = "S-1-5-21-3623811015-3361044348-30300820-1013";
        let args = windows_securefs_isolation_args(sid).expect("valid SID");
        assert_eq!(
            args,
            vec![
                "-o",
                "umask=0077",
                "-o",
                "FileSecurity=O:S-1-5-21-3623811015-3361044348-30300820-1013G:S-1-5-21-3623811015-3361044348-30300820-1013D:P(A;;FA;;;S-1-5-21-3623811015-3361044348-30300820-1013)",
            ]
        );
        // Must contain zero commas so WinFsp FUSE option parsing never splits the SDDL.
        assert!(args.iter().all(|arg| !arg.contains(',')));
        // Must never grant Everyone (WD) or Users (BU) access.
        assert!(!args[3].contains("WD"));
        assert!(!args[3].contains("BU"));
    }

    #[test]
    fn windows_securefs_isolation_rejects_malformed_or_injected_sids() {
        for bad in [
            "",
            "WD",
            "S-1-5-21-100,allow_other",
            "S-1-5-21-100)(A;;FA;;;WD",
            "S-2-5-21-100",
            "S-1-",
            "S-1-5-abc",
        ] {
            assert!(
                windows_securefs_isolation_args(bad).is_err(),
                "expected SID {bad:?} to be rejected"
            );
        }
    }
}

#[cfg(test)]
mod secret_tests {
    use super::*;

    /// securefs as it is on Linux: gone after the first thing it reads.
    struct Once(Vec<u8>);

    impl Write for Once {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if !self.0.is_empty() {
                return Err(io::ErrorKind::BrokenPipe.into());
            }
            self.0.extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn a_secret_is_sent_whole_in_one_write() {
        let mut securefs = Once(vec![]);
        write_secret(&mut securefs, b"secret", 2).unwrap();
        assert_eq!(securefs.0, b"secret\nsecret\n");
    }
}

#[cfg(all(test, unix))]
mod install_tests {
    use super::*;
    use std::os::unix::fs::MetadataExt as _;

    #[test]
    fn a_file_is_installed_only_when_it_differs() {
        let dir = std::env::temp_dir().join(format!("cozy-install-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("LICENSE");
        install(&path, b"words", false).unwrap();
        let first = fs::metadata(&path).unwrap().ino();
        install(&path, b"words", false).unwrap();
        assert_eq!(fs::metadata(&path).unwrap().ino(), first);
        fs::write(&path, b"damaged").unwrap();
        install(&path, b"words", false).unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"words");
        fs::remove_dir_all(&dir).unwrap();
    }
}
