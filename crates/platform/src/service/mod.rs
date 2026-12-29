//! A user service per OS, started at login and on demand: a systemd `--user` unit, a launchd
//! LaunchAgent, or the HKCU `Run` key (no admin; Calcifer is also started by any CLI call, so
//! Windows needs no restart policy). Whether a service is alive is its own lock's answer, never
//! the manager's. A service calls `announce` when it starts, so `stop` finds it however it was
//! started. A program a service starts on demand (`detach`) outlives that service.
use crate::{Result, paths::Home, process::Detached};
use std::{
    collections::BTreeMap,
    ffi::OsString,
    path::{Path, PathBuf},
};

#[cfg_attr(target_os = "linux", path = "systemd.rs")]
#[cfg_attr(target_os = "macos", path = "launchd.rs")]
#[cfg_attr(windows, path = "windows.rs")]
mod sys;

/// A user service to run: its name, command line, early log, and constructed environment.
#[derive(Clone, Debug)]
pub struct ServiceSpec {
    /// `calcifer`, `engine`.
    pub name: String,
    pub program: PathBuf,
    pub args: Vec<OsString>,
    /// Where stdout and stderr append. `None` discards both streams, including before startup.
    pub log: Option<PathBuf>,
    /// Constructed environment for detached/direct starts (cl-1379): `Some` clears inherited shell
    /// variables before setting only this map.
    pub environment: Option<BTreeMap<String, String>>,
}

impl ServiceSpec {
    /// `home`'s Calcifer, as the installed cozy at `program` runs it: the one text that whoever writes its definition writes.
    pub fn calcifer(program: PathBuf, home: &Home, environment: BTreeMap<String, String>) -> Self {
        let mut args: Vec<OsString> = vec!["calcifer".into()];
        if home.is_explicit() {
            args.extend(["--home".into(), home.root().as_os_str().to_owned()]);
        }
        Self { name: "calcifer".into(), program, args, log: None, environment: Some(environment) }
    }
}

/// One home's user services, defined for this OS's manager (systemd, launchd, the `Run` key).
#[derive(Clone, Debug)]
pub struct Services {
    /// Where this OS's definitions (or, on Windows, the births of what it started) are kept.
    dir: PathBuf,
    /// The home is this OS user's own: a service starts at their login and serves it.
    login: bool,
}

impl Services {
    /// `user_home` is the caller's config's answer; nothing here reads the environment.
    pub fn new(home: &Home, user_home: &Path) -> Self {
        Self {
            dir: sys::dir(home, user_home),
            login: crate::paths::is_login_home(user_home),
        }
    }

    /// Whether this session has a user service manager to talk to, for this home. A service
    /// starts at the OS user's login and runs with their own home, so a home other than theirs (a
    /// test's, a second HOME) has none: its programs run detached instead.
    pub fn available(&self) -> bool {
        self.login && sys::available()
    }

    /// Whether the definition kept here is `spec`'s: one read, no flush, no manager reload.
    pub fn current(&self, spec: &ServiceSpec) -> bool {
        sys::current(&self.dir, spec)
    }

    /// Installs it when the definition kept here is not `spec`'s (a first start, a new binary):
    /// true when it wrote one.
    pub fn ensure(&self, spec: &ServiceSpec) -> Result<bool> {
        if self.current(spec) {
            return Ok(false);
        }
        sys::install(&self.dir, spec)?;
        Ok(true)
    }

    /// Brings a definition written by a version before up to `spec`, for the service itself: an update runs in its place, so nobody
    /// else would. One that isn't there stays so, and one that a person disabled stays disabled. True when it wrote one.
    pub fn renew(&self, spec: &ServiceSpec) -> Result<bool> {
        sys::renew(&self.dir, spec)
    }

    /// Starts it now from the definition kept here, which only `install`, `ensure` and `renew` write. One
    /// already running is left as it is. With no manager to start it (Windows), the process this
    /// call started: its starter sees it exit.
    pub fn start(&self, spec: &ServiceSpec) -> Result<Option<Detached>> {
        sys::start(&self.dir, spec)
    }

    /// Forgets the manager's refusal to start it again (systemd's start limit), so the next `start`
    /// is asked afresh. launchd's `start` boots out a job that isn't running, which forgets its
    /// throttle; Windows has no manager.
    pub fn clear(&self, spec: &ServiceSpec) -> Result<()> {
        sys::clear(&self.dir, spec)
    }

    /// How `spec`'s service ended, as its manager says it, once it isn't running any more; none while it runs, or when it ended as it
    /// should. Windows has no manager: there the process `start` answered is watched.
    pub fn ended(&self, spec: &ServiceSpec) -> Option<String> {
        sys::ended(spec)
    }

    /// Called by the running service itself, first thing: records its birth where `stop` looks
    /// for it. Windows' `Run` key has no manager to ask; systemd and launchd track it themselves.
    pub fn announce(&self, name: &str) -> Result<()> {
        sys::announce(&self.dir, name)
    }

    /// Starts `spec`'s program now, detached from the caller and from the service the caller runs
    /// as: stopping or restarting that service never ends it. Under systemd it gets a scope of
    /// its own, out of the caller's unit; elsewhere a session (Unix) or console and job (Windows)
    /// of its own is enough.
    pub fn detach(&self, spec: &ServiceSpec) -> Result<Detached> {
        let log = spec.log.as_deref();
        let env = spec.environment.as_ref();
        match sys::scope(spec).filter(|_| self.available()) {
            Some((program, args)) => crate::process::detach_with_env(&program, &args, log, env),
            None => crate::process::detach_with_env(&spec.program, &spec.args, log, env),
        }
    }
}

/// Runs a service manager's command; its stderr is the error.
#[cfg(unix)]
fn run(manager: &'static str, command: &mut std::process::Command) -> Result<()> {
    let output = command.output().map_err(|error| crate::Error::Service {
        manager,
        detail: format!("{command:?}: {error}"),
    })?;
    if output.status.success() {
        return Ok(());
    }
    Err(crate::Error::Service {
        manager,
        detail: format!(
            "{command:?}: {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        ),
    })
}
