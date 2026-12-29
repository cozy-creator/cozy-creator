//! A systemd `--user` unit kept in the home and linked into the user's manager, so no XDG path is
//! looked up. `Restart=on-failure`: a clean exit (a restart, an update) is not restarted.
use super::{ServiceSpec, run};
use crate::{Error, Result, durable, paths::Home, process::Detached};
use std::{
    ffi::OsString,
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

const MANAGER: &str = "systemd";

pub(super) fn dir(home: &Home, _: &Path) -> PathBuf {
    home.services()
}

pub(super) fn available() -> bool {
    systemctl()
        .arg("show-environment")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

pub(super) fn install(dir: &Path, spec: &ServiceSpec) -> Result<()> {
    let path =
        std::path::absolute(dir.join(unit(&spec.name))).map_err(Error::io("resolve", dir))?;
    fs::create_dir_all(dir).map_err(Error::io("create directory", dir))?;
    durable::replace(&path, render(spec).as_bytes(), 0o644)?;
    // `enable <path>` links the unit into the manager and wants it at login; the reload picks up a
    // changed definition of a unit that was already linked.
    run(MANAGER, systemctl().arg("enable").arg(&path))?;
    run(MANAGER, systemctl().arg("daemon-reload"))
}

/// The manager goes by the new text at once, for the running unit too.
pub(super) fn renew(dir: &Path, spec: &ServiceSpec) -> Result<bool> {
    let path = dir.join(unit(&spec.name));
    let Some(text) = fs::read_to_string(&path).ok().and_then(|kept| renewed(&kept, spec)) else { return Ok(false) };
    durable::replace(&path, text.as_bytes(), 0o644)?;
    run(MANAGER, systemctl().arg("daemon-reload")).map(|()| true)
}

/// `kept` as this version writes it, None if it is that. What it starts stays: where the installed cozy is, its writer knew.
fn renewed(kept: &str, spec: &ServiceSpec) -> Option<String> {
    let starts = |text: &str| text.lines().find(|line| line.starts_with("ExecStart=")).map(str::to_owned);
    let now = render(spec);
    let text = now.replace(&starts(&now)?, &starts(kept)?);
    (text != kept).then_some(text)
}

/// Whether the unit kept here is `spec`'s, as `install` wrote it (and linked it).
pub(super) fn current(dir: &Path, spec: &ServiceSpec) -> bool {
    let kept =
        fs::read(dir.join(unit(&spec.name))).is_ok_and(|kept| kept == render(spec).as_bytes());
    // The manager's link too: a person's `systemctl --user disable` removes it, not the file.
    kept && systemctl()
        .args(["is-enabled", "--quiet", &unit(&spec.name)])
        .status()
        .is_ok_and(|status| status.success())
}

pub(super) fn start(_: &Path, spec: &ServiceSpec) -> Result<Option<Detached>> {
    run(MANAGER, systemctl().args(["start", &unit(&spec.name)])).map(|()| None)
}

/// A unit that failed too often to be started again: until then `Restart=on-failure` starts it anew.
pub(super) fn ended(spec: &ServiceSpec) -> Option<String> {
    let out = systemctl().args(["show", &unit(&spec.name), "--property=ActiveState,Result,ExecMainStatus"]).output().ok()?;
    let said = String::from_utf8_lossy(&out.stdout).into_owned();
    let says = |key: &str| said.lines().find_map(|line| line.strip_prefix(key)?.strip_prefix('='));
    (says("ActiveState") == Some("failed")).then(|| format!("{}, exit status {}", says("Result").unwrap_or_default(), says("ExecMainStatus").unwrap_or_default()))
}

/// systemd refuses a unit started more than `StartLimitBurst` times in `StartLimitIntervalSec` (5 in
/// 10 s) until `reset-failed`, and says so by the Result of its first failure since it last
/// started (a kill's `signal`), `start-limit-hit` only when there was none. A start asked while a
/// killed unit is still stopping counts again at each step of its stop: a few kills reach it.
pub(super) fn clear(_: &Path, spec: &ServiceSpec) -> Result<()> {
    run(MANAGER, systemctl().args(["reset-failed", &unit(&spec.name)]))
}

pub(super) fn announce(_: &Path, _: &str) -> Result<()> {
    Ok(())
}

/// `spec` in a transient scope of its own (`systemd-run --scope` execs it in place), out of the
/// cgroup of the unit that starts it, which systemd ends whole when that unit stops. Delegated:
/// the machine arranges the cgroups below it (its executors', with their memory limit) and
/// systemd leaves them alone.
pub(super) fn scope(spec: &ServiceSpec) -> Option<(PathBuf, Vec<OsString>)> {
    let run = ["--user", "--scope", "--quiet", "--collect", "--property=Delegate=yes", "--"].map(OsString::from);
    let command = std::iter::once(spec.program.clone().into_os_string());
    Some(("systemd-run".into(), run.into_iter().chain(command).chain(spec.args.iter().cloned()).collect()))
}

fn systemctl() -> Command {
    let mut command = Command::new("systemctl");
    command.arg("--user");
    command
}

fn unit(name: &str) -> String {
    format!("cozy-{name}.service")
}

fn render(spec: &ServiceSpec) -> String {
    let exec = std::iter::once(spec.program.as_os_str())
        .chain(spec.args.iter().map(|arg| arg.as_os_str()))
        .map(|word| quote(&word.to_string_lossy()))
        .collect::<Vec<_>>()
        .join(" ");
    let log = spec.log.as_ref().map_or_else(|| "StandardOutput=null\nStandardError=null\n".into(), |log| {
        let log = log.to_string_lossy().replace('%', "%%");
        format!("StandardOutput=append:{log}\nStandardError=append:{log}\n")
    });
    // Calcifer must checkpoint and close its encrypted views before its owned
    // filesystem guardians receive a signal; let Calcifer's own stop decide instead of
    // systemd's default 90 s SIGKILL (cl-1377).
    // It arranges the cgroups below it, so that what outgrows the computer ends one of its machine's
    // executors and nothing else (`contain::apart`).
    let own = if spec.name == "calcifer" {
        "KillMode=mixed\nTimeoutStopSec=infinity\nDelegate=yes\nOOMPolicy=continue\n"
    } else {
        ""
    };
    format!(
        "[Unit]\nDescription=cozy {}\n\n[Service]\nExecStart={exec}\nRestart=on-failure\n{own}{log}\n\
         [Install]\nWantedBy=default.target\n",
        spec.name
    )
}

/// One ExecStart word: quoted, with systemd's specifier `%` and variable `$` made literal.
fn quote(word: &str) -> String {
    let mut quoted = String::from('"');
    for c in word.chars() {
        match c {
            '\\' | '"' => quoted.extend(['\\', c]),
            '%' => quoted.push_str("%%"),
            '$' => quoted.push_str("$$"),
            _ => quoted.push(c),
        }
    }
    quoted.push('"');
    quoted
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_definition_of_a_version_before_is_renewed_but_for_what_it_starts() {
        let spec = |program: &str| ServiceSpec { name: "calcifer".into(), program: program.into(), args: vec!["calcifer".into()], log: None, environment: None };
        let now = render(&spec("/a/cozy"));
        let before = now.replace("Delegate=yes\nOOMPolicy=continue\n", "");
        assert_ne!(before, now);
        assert_eq!(renewed(&before, &spec("/another/cozy")).as_deref(), Some(now.as_str()));
        assert_eq!(renewed(&now, &spec("/another/cozy")), None);
    }
}
