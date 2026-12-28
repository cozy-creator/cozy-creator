//! A launchd LaunchAgent in the user's GUI domain. `KeepAlive{SuccessfulExit=false}` restarts it
//! only after a failure, so a stop is a `bootout` (a signalled exit counts as a failure).
use super::{ServiceSpec, run};
use crate::{Error, Result, durable, paths::Home, process::Detached};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

const MANAGER: &str = "launchd";

pub(super) fn dir(_: &Home, user_home: &Path) -> PathBuf {
    user_home.join("Library").join("LaunchAgents")
}

pub(super) fn available() -> bool {
    launchctl(&["print", &domain()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

pub(super) fn install(dir: &Path, spec: &ServiceSpec) -> Result<()> {
    fs::create_dir_all(dir).map_err(Error::io("create directory", dir))?;
    durable::replace(&plist(dir, &spec.name), render(spec).as_bytes(), 0o644)
}

/// Whether the agent kept here is `spec`'s, as `install` wrote it.
pub(super) fn current(dir: &Path, spec: &ServiceSpec) -> bool {
    fs::read(plist(dir, &spec.name)).is_ok_and(|kept| kept == render(spec).as_bytes())
}

pub(super) fn start(dir: &Path, spec: &ServiceSpec) -> Result<Option<Detached>> {
    // launchd holds a loaded job's next spawn until 10 s after its last (`ThrottleInterval`), and
    // keeps the definition it loaded: a job loaded but not running (it exited, as Calcifer does on
    // a restart) is booted out, so the bootstrap loads the definition kept here and spawns it at
    // once. A running one is left as it is.
    if !running(&spec.name) {
        let _ = launchctl(&["bootout", &target(&spec.name)]).output();
    }
    // RunAtLoad already starts a successfully bootstrapped job. A quick successful exit
    // before kickstart would otherwise request a second launch and wait out its throttle.
    if launchctl(&["bootstrap", &domain()])
        .arg(plist(dir, &spec.name))
        .output()
        .is_ok_and(|out| out.status.success())
    {
        return Ok(None);
    }
    // Already bootstrapped is the one expected refusal; kickstart then says whether it runs.
    run(MANAGER, &mut launchctl(&["kickstart", &target(&spec.name)])).map(|()| None)
}

/// Whether launchd runs `name`'s job now.
fn running(name: &str) -> bool {
    launchctl(&["print", &target(name)])
        .output()
        .is_ok_and(|out| {
            out.status.success()
                && String::from_utf8_lossy(&out.stdout)
                    .lines()
                    .any(|line| line.trim() == "state = running")
        })
}

pub(super) fn ended(spec: &ServiceSpec) -> Option<String> {
    let out = launchctl(&["print", &target(&spec.name)]).output().ok()?;
    match out.status.success() {
        true => ending(&String::from_utf8_lossy(&out.stdout)),
        false => Some("launchd doesn't have it".into()),
    }
}

/// How the job `print` describes ended last, unless it runs, or ended well: `last exit code = 78: EX_CONFIG`.
fn ending(print: &str) -> Option<String> {
    let says = |key: &str| print.lines().find_map(|line| line.trim().strip_prefix(key)?.strip_prefix(" = "));
    if says("state") == Some("running") {
        return None;
    }
    if let Some(signal) = says("last terminating signal") {
        return Some(format!("signal {signal}"));
    }
    let code = says("last exit code").filter(|code| *code != "0" && *code != "(never exited)")?;
    Some(format!("exit code {code}"))
}

pub(super) fn clear(_: &Path, _: &ServiceSpec) -> Result<()> {
    Ok(())
}

pub(super) fn announce(_: &Path, _: &str) -> Result<()> {
    Ok(())
}

/// What this OS's definition says hasn't changed since the first version.
pub(super) fn renew(_: &Path, _: &ServiceSpec) -> Result<bool> {
    Ok(false)
}

/// A session of its own is enough: launchd ends a stopped job's process group, not others.
pub(super) fn scope(_: &ServiceSpec) -> Option<(PathBuf, Vec<std::ffi::OsString>)> {
    None
}

fn launchctl(args: &[&str]) -> Command {
    let mut command = Command::new("launchctl");
    command.args(args);
    command
}

fn domain() -> String {
    format!("gui/{}", rustix::process::getuid().as_raw())
}

fn label(name: &str) -> String {
    format!("com.cozy-creator.{name}")
}

fn target(name: &str) -> String {
    format!("{}/{}", domain(), label(name))
}

fn plist(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{}.plist", label(name)))
}

fn render(spec: &ServiceSpec) -> String {
    let string = |text: &str| format!("<string>{}</string>", escape(text));
    let arguments: String = std::iter::once(spec.program.as_os_str())
        .chain(spec.args.iter().map(|arg| arg.as_os_str()))
        .map(|word| string(&word.to_string_lossy()))
        .collect();
    let log = spec.log.as_ref().map_or_else(|| "<key>StandardOutPath</key><string>/dev/null</string><key>StandardErrorPath</key><string>/dev/null</string>".into(), |log| {
        let log = string(&log.to_string_lossy());
        format!("<key>StandardOutPath</key>{log}<key>StandardErrorPath</key>{log}")
    });
    // Let Calcifer's own stop decide (cl-1377): launchd's default 20 s ExitTimeOut is shorter
    // than Calcifer's own vault lock/flush sequence; 0 means infinity in launchd.plist(5).
    let abandon = if spec.name == "calcifer" {
        "<key>AbandonProcessGroup</key><true/><key>ExitTimeOut</key><integer>0</integer>"
    } else {
        ""
    };
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n\
         <plist version=\"1.0\"><dict><key>Label</key>{}<key>ProgramArguments</key><array>{arguments}</array>\
         <key>RunAtLoad</key><true/><key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>{abandon}{log}\
         </dict></plist>\n",
        string(&label(&spec.name))
    )
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

#[cfg(test)]
mod tests {
    use super::ending;

    #[test]
    fn a_job_says_how_it_ended() {
        let job = |lines: &str| format!("gui/501/com.cozy-creator.calcifer = {{\n{lines}\tdomain = gui/501 [100003]\n}}\n");
        assert_eq!(ending(&job("\tstate = running\n\tlast exit code = 1\n")), None);
        assert_eq!(ending(&job("\tstate = spawn scheduled\n\tlast exit code = 78: EX_CONFIG\n")).as_deref(), Some("exit code 78: EX_CONFIG"));
        assert_eq!(ending(&job("\tstate = not running\n\tlast terminating signal = Killed: 9\n")).as_deref(), Some("signal Killed: 9"));
        assert_eq!(ending(&job("\tstate = not running\n\tlast exit code = 0\n")), None);
        assert_eq!(ending(&job("\tstate = spawn scheduled\n\tlast exit code = (never exited)\n")), None);
    }
}
