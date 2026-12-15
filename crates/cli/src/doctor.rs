//! `cozy doctor`: what is wrong with this computer's cozy, fixed where it can be. Calcifer first: its
//! lock record, whether it answers, whether it runs the installed cozy, and its service. A Calcifer
//! that does not start, answers nothing while its process makes no progress, or runs another cozy
//! than the installed one is restarted, which never stops work (machines run what they accepted).
//! Then project folders other accounts may open, this computer's tools, and a machine's driver, GPUs,
//! toolchain and kernels as its Status reports them. Exit 1 while a problem remains. `--fix` first installs what this computer
//! lacks of what cozy needs, as the installers do (cl-1030): `tools::fix`.
use std::{
    path::Path,
    process::{Command, ExitCode, Stdio},
    time::{Duration, Instant},
};

use platform::{
    process::{Birth, Exact, in_kernel, meter},
    tools::Side,
};
use api::{
    calcifer::{Holder, Machine},
    error::Error,
};
use serde::Serialize;

use crate::{
    Context,
    calcifer_client::{Client, Lock, installed},
    machine::{route, status_fields},
    output,
};

/// How often a silent Calcifer's progress is read: a sampling period, never a verdict.
const SAMPLE: Duration = Duration::from_secs(1);
/// Samples in a row with no answer and no progress (CPU or I/O) that make a Calcifer stuck.
const STILL: u32 = 5;
/// How often a wait says it is still waiting.
const REPORT: Duration = Duration::from_secs(5);

#[derive(clap::Args, Debug)]
pub(crate) struct Args {
    /// Machine to check. Defaults to this computer.
    #[arg(long)]
    on: Option<String>,
    /// Install what this computer lacks first: system packages (asking once before sudo) and the tools cozy
    /// otherwise fetches when a feature first needs them. The installers run it.
    #[arg(long)]
    fix: bool,
    /// Install or repair missing local GPU runtime sidecars (per-SM CUDA kernels, libvarena,
    /// cozy-llama, or Apple Metal shaders) without requiring the CUDA Toolkit.
    #[arg(long)]
    install_gpu: bool,
}

/// One finding: what was looked at, what it is, and what doctor did about it.
#[derive(Serialize)]
struct Check {
    check: &'static str,
    ok: bool,
    state: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    fixed: Option<String>,
}

impl Check {
    fn ok(check: &'static str, state: impl Into<String>) -> Self {
        Self { check, ok: true, state: state.into(), fixed: None }
    }
    fn bad(check: &'static str, state: impl Into<String>) -> Self {
        Self { check, ok: false, state: state.into(), fixed: None }
    }
    fn fixed(check: &'static str, state: impl Into<String>, fixed: impl Into<String>) -> Self {
        Self { check, ok: true, state: state.into(), fixed: Some(fixed.into()) }
    }
}

pub(crate) async fn exec(ctx: &Context, args: Args) -> Result<ExitCode, Error> {
    if args.fix {
        crate::tools::fix(ctx).await;
    }
    let mut checks = calcifer(ctx).await;
    let up = checks.iter().all(|c| c.ok);
    let svc = service(ctx);
    let service_ready = svc.ok;
    checks.push(svc);
    if let Some(check) = duplicate_binary(ctx, args.fix, service_ready) {
        checks.push(check);
    }
    if up {
        checks.extend(folders(ctx).await);
    }
    let tools = crate::tools::rows(ctx, Side::Computer);
    // Without --on, this computer's machine, where this OS runs models itself.
    let on = match args.on {
        Some(on) => api::calcifer::local_usable(&on).map(|()| Some(on))?,
        None => match api::calcifer::local_usable("local") {
            Ok(()) => Some("local".to_owned()),
            Err(off) => {
                let off = off.into_inner();
                checks.push(Check::ok("machine", [off.message, off.remedy.unwrap_or_default()].join(" ").trim_end().to_owned()));
                None
            }
        },
    };
    // Only inspect/auto-fix local GPU sidecars automatically when local inference is enabled on
    // this OS (`on == Some("local")`), unless `--install-gpu` was explicitly requested.
    let check_local_gpu = args.install_gpu || on.as_deref() == Some("local");
    // A machine is reached through Calcifer: with none answering there is nothing to ask.
    let machine: Option<Machine> = match (up, on) {
        (true, Some(on)) => match ctx.calcifer().await?.get(&route(&on)?).await {
            Ok(m) => Some(m),
            Err(e) => {
                checks.push(Check::bad("machine", format!("{on} did not start: {}", e.message)));
                None
            }
        },
        _ => None,
    };
    if let Some(m) = &machine {
        checks.push(machine_check(m));
    }
    if let Some((m, status)) = machine.as_ref().and_then(|m| Some((m, m.status.as_ref()?))).filter(|(_, status)| status.disk_total_bytes > 0) {
        checks.push(disk(&m.name, status));
    }
    if check_local_gpu
        && let Some(check) = gpu_sidecars_check(ctx, args.install_gpu, args.fix).await
    {
        checks.push(check);
    }
    let healthy = checks.iter().all(|c| c.ok);
    let code = if healthy { ExitCode::SUCCESS } else { ExitCode::FAILURE };
    if ctx.json {
        output::json(&serde_json::json!({
            "healthy": healthy, "checks": checks, "tools": tools, "machine": machine,
        }));
        return Ok(code);
    }
    let mut table = output::Table::new(ctx, ["CHECK", "STATE"]);
    for c in &checks {
        let state = match (&c.fixed, c.ok) {
            (Some(fixed), _) => format!("{fixed}: {}", c.state),
            (None, true) => c.state.clone(),
            (None, false) => format!("PROBLEM: {}", c.state),
        };
        table = table.row([c.check.to_owned(), state]);
    }
    table.print();
    println!();
    let mut table = output::Table::new(ctx, ["THIS COMPUTER", "STATE", "PATH OR INSTALL"]);
    for row in &tools {
        table = table.row(crate::tools::cells(row));
    }
    table.print();
    if let Some(m) = &machine
        && let Some(status) = &m.status
    {
        println!();
        let mut record = output::Record::new().field("machine", &m.name);
        for (key, value) in status_fields(status) {
            record = record.field(&key, value);
        }
        record.print(ctx);
    }
    if !healthy {
        let logs = ["cozy machine logs local calcifer", "cozy machine logs local"];
        output::next(ctx, &logs[..if crate::machine::local_note().is_none() { 2 } else { 1 }]);
    }
    Ok(code)
}

/// Each project folder accounts outside its owner's (and their group) may open, shut to them; a line only for one that couldn't be.
async fn folders(ctx: &Context) -> Vec<Check> {
    let Ok(client) = ctx.calcifer().await else { return vec![] };
    let Ok(listed) = client.get::<api::calcifer::project::Projects>("/v1/projects?limit=1000").await else { return vec![] };
    // What the legacy cut keeps for projects (cl-1003): files gone before it could copy them in (said, nothing to fix), and the files
    // it holds for projects not opened since, with how to let them go.
    let cut = client.get::<api::calcifer::CutFiles>("/v1/cut").await.unwrap_or_default();
    let mut lost: Vec<Check> = cut.lost.into_iter()
        .map(|lost| Check::ok("project files", format!("warning: {} files of {} were lost before this upgrade", lost.files, lost.path.display()))).collect();
    if cut.held_projects > 0 {
        lost.push(Check::ok("project files", format!(
            "{} of old files are held on this computer for {} projects not opened since the upgrade (moved, deleted or still locked): \
             open or unlock each at the folder it had then to copy them in, or delete {} to let them go (an encrypted project not \
             unlocked since loses its old files kept on this computer too)",
            crate::output::bytes(cut.held_bytes), cut.held_projects, cut.kept.display())));
    }
    if cut.old_outputs_waiting > 0 {
        lost.push(Check::ok("project files", format!(
            "the old landing folder {} stays for {} projects not opened since the upgrade (still locked, or unreadable), which may show \
             files in it: open or unlock each, or delete {} to let it go",
            cut.old_outputs.display(), cut.old_outputs_waiting, cut.old_outputs.display())));
    }
    let loosened = listed.projects.into_iter().filter(|project| platform::durable::open_to_others(&project.path).unwrap_or(false));
    loosened.filter_map(|project| {
        let e = platform::durable::shut_to_others(&project.path).err()?;
        // A warning: the project still opens, as it did.
        Some(Check::ok("project folder", format!("warning: other accounts on this computer can open {}, and it couldn't be shut to them: {e}", project.path.display())))
    }).chain(lost).collect()
}

/// Calcifer's lock record and whether it answers, running the installed cozy: each problem found,
/// and the start or restart that fixed it.
async fn calcifer(ctx: &Context) -> Vec<Check> {
    let client = match Client::unconnected(ctx) {
        Ok(client) => client,
        Err(e) => return vec![Check::bad("calcifer", e.into_message())],
    };
    let mut checks = vec![];
    // What it needs, and why.
    let (stop, why) = match client.lock_state() {
        Lock::Free => (false, "not running".to_owned()),
        Lock::Captive => match captive(&client, &mut checks, None) {
            Some(why) => (false, why),
            None => return checks,
        },
        Lock::Held(holder) => {
            checks.push(Check::ok(
                "lock record",
                format!("held by pid {} at {}", holder.pid, holder.address),
            ));
            if let Some(silence) = silence(ctx, &client, &holder).await {
                let stuck = Birth::of(holder.pid).ok();
                if let Err(e) = end(holder.pid) {
                    checks.push(Check::bad("calcifer", format!("{silence}, and ending it failed: {e}")));
                    return checks;
                }
                // A process it started may still hold its lock: that too must go before one starts.
                // A Calcifer born after it is its replacement (systemd's Restart=on-failure starts
                // one at once), which holds the lock before it publishes its record: never ended.
                if let Lock::Captive = client.lock_state()
                    && captive(&client, &mut checks, stuck.as_ref()).is_none()
                {
                    return checks;
                }
                (false, silence)
            } else if let Some(old) = stale(ctx, &holder) {
                (true, format!("it ran cozy {old}, not the installed cozy"))
            } else {
                checks.push(Check::ok("calcifer", running(&holder)));
                return checks;
            }
        }
    };
    // One that answers stops cleanly; a silent one was ended above.
    if stop {
        let stopped = match Client::running(ctx).await {
            Ok(Some(live)) => live.stop().await.map(drop),
            Ok(None) => Ok(()),
            Err(e) => Err(e),
        };
        if let Err(e) = stopped {
            checks.push(Check::bad("calcifer", format!("{why}, and stopping it failed: {}", e.message)));
            return checks;
        }
        // A stopped Calcifer that lingers holding the home would keep the next one out.
        if let Lock::Captive = client.lock_state()
            && captive(&client, &mut checks, None).is_none()
        {
            return checks;
        }
    }
    start(ctx, checks, why).await
}

/// This home's Calcifer lock held by no live Calcifer's record. A Calcifer still holding it has
/// erased its record: it is stopping, and only its own process is ended (the machine it started
/// runs on, for the next Calcifer to adopt). Anything else holding it (a machine an earlier
/// Calcifer started) is ended with what it started. Each is named: why, for the start that
/// follows. `None` (and a problem said) when one could not be ended. A lock this OS cannot name a
/// holder of (Windows) is waited for. A Calcifer born after `ended` (a stuck one just ended) is its
/// replacement starting, not captive: it is left to publish its record.
fn captive(client: &Client, checks: &mut Vec<Check>, ended: Option<&Birth>) -> Option<String> {
    let lock = client.active_lock_path();
    let replacement = |pid: u32, command: &str| {
        command.contains(" calcifer")
            && ended.is_some_and(|ended| {
                Birth::of(pid).is_ok_and(|born| born.boot_id == ended.boot_id && born.start_ticks > ended.start_ticks)
            })
    };
    let held: Vec<(u32, String)> = holders(&lock)
        .into_iter()
        .filter(|(pid, command)| *pid != std::process::id() && !replacement(*pid, command))
        .collect();
    let Some((pid, command)) = held.first().cloned() else {
        checks.push(Check::ok("lock record", format!("{} is held by no live Calcifer", lock.display())));
        return Some("a Calcifer was stopping".into());
    };
    checks.push(Check::ok("lock record", format!("{} is held by pid {pid} ({command})", lock.display())));
    for (pid, command) in &held {
        let ended = match command.contains(" calcifer") {
            true => end(*pid),
            false => platform::process::end_tree(&platform::process::tree(*pid)).map_err(|e| e.to_string()),
        };
        if let Err(e) = ended {
            checks.push(Check::bad("calcifer", format!("pid {pid} holds Calcifer's lock, and ending it failed: {e}")));
            return None;
        }
    }
    Some(format!("pid {pid} ({command}) held its lock after its Calcifer stopped; ended it"))
}

/// Its disk's room for models' downloads, and a problem when its usual models need more (cl-1175): said before a render finds it.
fn disk(name: &str, status: &api::calcifer::MachineStatus) -> Check {
    let room = output::bytes(status.disk_room_bytes);
    let whose = if name == "local" { "this computer".to_owned() } else { name.to_owned() };
    match status.disk_needs_bytes {
        0 => Check::ok("disk", format!("{room} of room for models on {whose}")),
        needs => Check::bad(
            "disk",
            format!("{room} of room for models on {whose}, and its usual models need {}: free up disk space, or render on a new rental", output::bytes(needs)),
        ),
    }
}

/// Starts Calcifer (or waits for the one starting), said as what fixed `why`.
async fn start(ctx: &Context, mut checks: Vec<Check>, why: String) -> Vec<Check> {
    match Client::connect(ctx).await.map(|fresh| fresh.holder()) {
        Ok(Some(holder)) => {
            let verb = if why == "not running" { "started" } else { "restarted" };
            checks.push(Check::fixed("calcifer", running(&holder), format!("{verb} ({why})")));
        }
        Ok(None) => checks.push(Check::bad("calcifer", format!("{why}, and it published no record"))),
        Err(e) => checks.push(Check::bad("calcifer", format!("{why}, and it does not start: {}", e.message))),
    }
    checks
}

/// The processes holding `path` open, each with its command line: Linux reads `/proc/*/fd`, macOS
/// asks `lsof`. Windows' locks name no holder: none.
fn holders(path: &Path) -> Vec<(u32, String)> {
    let mut found = vec![];
    #[cfg(target_os = "linux")]
    for entry in std::fs::read_dir("/proc").into_iter().flatten().flatten() {
        let Ok(pid) = entry.file_name().to_string_lossy().parse::<u32>() else { continue };
        let open = std::fs::read_dir(entry.path().join("fd")).into_iter().flatten().flatten();
        if open.filter_map(|fd| std::fs::read_link(fd.path()).ok()).any(|target| target == path) {
            let command = std::fs::read(entry.path().join("cmdline")).unwrap_or_default();
            let command = String::from_utf8_lossy(&command).replace('\0', " ").trim().to_owned();
            found.push((pid, command));
        }
    }
    #[cfg(target_os = "macos")]
    if let Ok(out) = Command::new("lsof").arg("-t").arg("--").arg(path).stdin(Stdio::null()).output() {
        for pid in String::from_utf8_lossy(&out.stdout).lines().filter_map(|l| l.trim().parse::<u32>().ok()) {
            let command = Command::new("ps").args(["-o", "command=", "-p", &pid.to_string()]).output();
            let command = command.map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned()).unwrap_or_default();
            found.push((pid, command));
        }
    }
    #[cfg(windows)]
    let _ = path;
    found
}

/// `None` once the Calcifer `holder` names answers; else why it counts as stuck: its process made
/// no progress, CPU or I/O, for `STILL` samples in a row while it answered nothing. One waiting in
/// the kernel (D state: an fsync, a hung mount) is not stuck but waiting: it is waited on and said,
/// never ended (no signal reaches it until that wait ends). Where progress cannot be read (Windows
/// so far) it is waited on, said every few seconds.
async fn silence(ctx: &Context, client: &Client, holder: &Holder) -> Option<String> {
    let answered = client.answers(holder);
    tokio::pin!(answered);
    let (began, mut reported) = (Instant::now(), Instant::now());
    let (mut last, mut still) = (meter(holder.pid), 0);
    loop {
        tokio::select! {
            ok = &mut answered => {
                return match ok {
                    true => None,
                    false => Some("it holds this computer's cozy but refuses connections".into()),
                };
            }
            _ = tokio::time::sleep(SAMPLE) => {
                let (now, kernel) = (meter(holder.pid), in_kernel(holder.pid));
                still = match (now, last) {
                    (Some(now), Some(last)) if now == last && kernel.is_none() => still + 1,
                    _ => 0,
                };
                last = now;
                if still >= STILL {
                    return Some(format!(
                        "it answered nothing and made no progress for {} s",
                        began.elapsed().as_secs()
                    ));
                }
                if reported.elapsed() >= REPORT {
                    reported = Instant::now();
                    let kernel = match kernel.as_deref() {
                        Some("") => ": it waits in the kernel (D state), as in an fsync; not ended".to_owned(),
                        Some(wchan) => format!(": it waits in the kernel (D state, {wchan}), as in an fsync; not ended"),
                        None => String::new(),
                    };
                    output::say(ctx, &format!(
                        "waiting for Calcifer (pid {}) to answer ({} s so far){kernel}",
                        holder.pid,
                        began.elapsed().as_secs()
                    ));
                }
            }
        }
    }
}

/// The cozy a Calcifer that answers runs, when it is not the installed one's.
fn stale(ctx: &Context, holder: &Holder) -> Option<String> {
    let installed = installed(&ctx.home).ok()?;
    let version = version(&installed)?;
    (holder.version != version).then(|| holder.version.clone())
}

/// The release a `cozy` binary says it is (`cozy 0.11.17`).
fn version(path: &Path) -> Option<String> {
    let out = Command::new(path).arg("--version").stdin(Stdio::null()).output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    text.trim().strip_prefix("cozy ").map(str::to_owned)
}

/// Ends a stuck Calcifer's own process, and only it: the machine it started runs on its own.
fn end(pid: u32) -> Result<(), String> {
    let birth = Birth::of(pid).map_err(|e| e.to_string())?;
    match Exact::open(&birth).map_err(|e| e.to_string())? {
        Some(process) => {
            let _ = process.kill();
            process.wait().map_err(|e| e.to_string())
        }
        None => Ok(()),
    }
}

fn running(h: &Holder) -> String {
    format!("answering: cozy {}, pid {}, up {}", h.version, h.pid, output::age(h.started_at_ms))
}

/// Calcifer's service: defined for the installed cozy, so a login starts it; rewritten when not.
fn service(ctx: &Context) -> Check {
    let client = match Client::unconnected(ctx) {
        Ok(client) => client,
        Err(e) => return Check::bad("service", e.into_message()),
    };
    let (services, spec, ours) = match client.service() {
        Ok(service) => service,
        Err(e) => return Check::bad("service", e.into_message()),
    };
    if !services.available() {
        return Check::ok(
            "service",
            "no user service manager here: Calcifer runs detached, and the next cozy command starts it",
        );
    }
    if services.current(&spec) {
        return Check::ok("service", "defined for the installed cozy");
    }
    if !ours {
        return Check::bad(
            "service",
            format!("not defined for the installed cozy; run {} doctor", spec.program.display()),
        );
    }
    match services.ensure(&spec) {
        Ok(_) => Check::fixed("service", "defined for the installed cozy", "rewrote its definition"),
        Err(e) => Check::bad("service", format!("not defined for the installed cozy, and writing it failed: {e}")),
    }
}

/// Detects a legacy duplicate `~/.cozy/bin/cozy` alongside the canonical `~/.local/bin/cozy`
/// (or Homebrew) installation; `--fix` removes the stale duplicate only once the OS service check
/// succeeded (`service_ok`) and confirmed the service no longer points at `~/.cozy/bin/cozy`, and
/// the duplicate is neither the active installed path nor the currently running executable.
fn duplicate_binary(ctx: &Context, fix: bool, service_ok: bool) -> Option<Check> {
    let canonical = ctx.home.binary();
    let legacy = ctx.home.legacy_binary();
    if canonical == legacy || !canonical.is_file() || !legacy.is_file() {
        return None;
    }
    let same_file = match (canonical.canonicalize(), legacy.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    };
    if same_file {
        return None;
    }
    let active = installed(&ctx.home).ok();
    let current = std::env::current_exe().and_then(|p| p.canonicalize()).ok();
    let legacy_canonical = legacy.canonicalize().ok();
    let running_legacy = current.is_some() && current == legacy_canonical;
    let active_is_legacy = active.as_deref() == Some(legacy.as_path());
    if fix && service_ok && !running_legacy && !active_is_legacy {
        match std::fs::remove_file(&legacy) {
            Ok(()) => {
                return Some(Check::fixed(
                    "binary",
                    format!("using canonical {}", canonical.display()),
                    format!("removed legacy duplicate {}", legacy.display()),
                ));
            }
            Err(e) => {
                return Some(Check::ok(
                    "binary",
                    format!(
                        "legacy duplicate {} could not be removed ({e}); canonical binary is {}",
                        legacy.display(),
                        canonical.display()
                    ),
                ));
            }
        }
    }
    if fix && !service_ok {
        return Some(Check::ok(
            "binary",
            format!(
                "kept legacy duplicate {} because the service definition is not updated to {} yet",
                legacy.display(),
                canonical.display()
            ),
        ));
    }
    Some(Check::ok(
        "binary",
        format!(
            "legacy duplicate {} found alongside {}; run `cozy doctor --fix` to remove it",
            legacy.display(),
            canonical.display()
        ),
    ))
}

fn machine_check(m: &Machine) -> Check {
    match (&m.status, &m.unreachable) {
        (Some(_), None) => Check::ok("machine", format!("{} reports itself", m.name)),
        (Some(_), Some(why)) => Check::bad(
            "machine",
            format!("{} did not answer just now ({why}); its last report follows", m.name),
        ),
        (None, why) => Check::bad(
            "machine",
            format!(
                "{} cannot be checked: {}",
                m.name,
                why.as_deref().unwrap_or("it has not reported its status yet")
            ),
        ),
    }
}

/// Checks local GPU sidecar health and, when `--install-gpu` (or `--fix` on a GPU host with
/// missing sidecars) is set, downloads, verifies, and atomically installs missing native sidecars.
/// CPU-only machines perform zero network traffic and emit no GPU check unless `--install-gpu` was
/// requested explicitly.
async fn gpu_sidecars_check(ctx: &Context, install_gpu: bool, fix: bool) -> Option<Check> {
    let exe = installed(&ctx.home).ok();
    let status = api::sidecars::inspect_local(&ctx.home, exe.as_deref());
    let needs_install = status
        .completeness
        .as_ref()
        .is_some_and(|c| !c.is_complete());

    if install_gpu || (fix && needs_install) {
        let bar = crate::progress::Transfer::stderr(ctx.term.stderr, "GPU sidecars");
        let mut moved = |asset: &str, at: u64| {
            bar.phase(&format!("Downloading {asset}"));
            bar.update(crate::progress::TransferCounts {
                files_done: 0,
                files_total: None,
                bytes_done: at,
                bytes_total: None,
                bytes_moved: at,
            });
        };
        let json = ctx.json;
        let say = |line: &str| {
            if !json {
                anstream::eprintln!("{line}");
            }
        };
        let opts = api::sidecars::ProvisionOptions {
            target_tag: None,
            hub_origin: Some(ctx.hub().as_str().to_owned()),
            force: false,
            dev: ctx.config.dev,
        };
        let outcome =
            api::sidecars::provision_local(&ctx.home, exe.as_deref(), &opts, &mut moved, &say)
                .await;
        bar.finish_and_clear();
        return match outcome {
            Ok(out) => match out.status {
                api::sidecars::ProvisionStatus::NoGpu => {
                    install_gpu.then(|| {
                        Check::ok(
                            "gpu sidecars",
                            out.note.unwrap_or_else(|| {
                                "no local NVIDIA or Apple Silicon GPU detected; nothing to install"
                                    .to_owned()
                            }),
                        )
                    })
                }
                api::sidecars::ProvisionStatus::UpToDate => {
                    if !out.unavailable_sm_arches.is_empty() {
                        let tag = out.release_tag.as_deref().unwrap_or("Strassen release");
                        Some(Check::bad(
                            "gpu sidecars",
                            format!(
                                "no prebuilt CUDA kernel sidecar published in {tag} for [{}]",
                                out.unavailable_sm_arches.join(", ")
                            ),
                        ))
                    } else {
                        Some(Check::ok(
                            "gpu sidecars",
                            format_gpu_ready(out.backend.as_ref(), out.lib_dir.as_deref()),
                        ))
                    }
                }
                api::sidecars::ProvisionStatus::Installed => {
                    let tag = out.release_tag.as_deref().unwrap_or("Strassen release");
                    if !out.unavailable_sm_arches.is_empty() {
                        Some(Check::bad(
                            "gpu sidecars",
                            format!(
                                "installed {} from {tag}, but no prebuilt CUDA kernel sidecar was published for [{}]",
                                out.installed_items.join(", "),
                                out.unavailable_sm_arches.join(", ")
                            ),
                        ))
                    } else {
                        let fixed = format!(
                            "installed {} from {tag}",
                            out.installed_items.join(", ")
                        );
                        Some(Check::fixed(
                            "gpu sidecars",
                            format_gpu_ready(out.backend.as_ref(), out.lib_dir.as_deref()),
                            fixed,
                        ))
                    }
                }
            },
            Err(err) => {
                let mut detail = err.message.clone();
                if let Some(remedy) = err.remedy.as_deref() {
                    detail.push_str(&format!(" ({remedy})"));
                }
                Some(Check::bad("gpu sidecars", detail))
            }
        };
    }

    if let Some(backend) = status.probe.backend.as_ref()
        && let Some(comp) = status.completeness.as_ref()
    {
        if comp.is_complete() {
            let lib_dir = status.dirs.as_ref().map(|d| d.lib_dir.as_path());
            return Some(Check::ok(
                "gpu sidecars",
                format_gpu_ready(Some(backend), lib_dir),
            ));
        }
        let missing = comp.missing_summary(api::sidecars::CURRENT_TARGET);
        return Some(Check::bad(
            "gpu sidecars",
            format!(
                "missing {}; run `cozy doctor --install-gpu` or `cozy update --sidecars`",
                missing.join(", ")
            ),
        ));
    }

    if !status.probe.unsupported_sm_arches.is_empty() {
        return Some(Check::bad(
            "gpu sidecars",
            status.probe.note.unwrap_or_else(|| {
                format!(
                    "detected GPU architecture(s) [{}] are not supported by prebuilt Strassen CUDA sidecars",
                    status.probe.unsupported_sm_arches.join(", ")
                )
            }),
        ));
    }

    None
}

fn format_gpu_ready(backend: Option<&api::sidecars::GpuBackend>, lib_dir: Option<&Path>) -> String {
    let label = match backend {
        Some(api::sidecars::GpuBackend::Cuda(arches)) if !arches.is_empty() => {
            format!("ready (CUDA {})", arches.join(", "))
        }
        Some(api::sidecars::GpuBackend::Cuda(_)) => "ready (CUDA)".to_owned(),
        Some(api::sidecars::GpuBackend::Metal) => "ready (Apple Metal)".to_owned(),
        None => "ready".to_owned(),
    };
    match lib_dir {
        Some(dir) => format!("{label} in {}", dir.display()),
        None => label,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use api::calcifer::{MachineKind, MachineState, MachineStatus};

    fn sample_machine() -> Machine {
        Machine {
            name: "local".into(),
            kind: MachineKind::Local,
            state: MachineState::Ready,
            status: Some(MachineStatus::default()),
            unreachable: None,
            ..serde_json::from_value(serde_json::json!({
                "name": "local",
                "kind": "local",
                "state": "ready",
                "hub": "https://tensorhub.com"
            }))
            .unwrap()
        }
    }

    #[test]
    fn unreachable_machine_with_cached_status_is_unhealthy() {
        let mut m = sample_machine();
        assert!(machine_check(&m).ok);

        m.unreachable = Some("connection refused".into());
        let check = machine_check(&m);
        assert!(!check.ok, "unreachable machine must mark doctor unhealthy even with cached status");
        assert!(check.state.contains("connection refused"));
    }

    #[test]
    fn format_gpu_ready_renders_cuda_and_metal_labels() {
        let cuda = api::sidecars::GpuBackend::Cuda(vec!["sm89".into(), "sm120".into()]);
        assert_eq!(
            format_gpu_ready(Some(&cuda), Some(Path::new("/home/u/.cozy/bin"))),
            "ready (CUDA sm89, sm120) in /home/u/.cozy/bin"
        );
        assert_eq!(
            format_gpu_ready(Some(&api::sidecars::GpuBackend::Metal), None),
            "ready (Apple Metal)"
        );
    }
}
