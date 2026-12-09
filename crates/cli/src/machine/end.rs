//! `cozy machine end`, `keepalive` and `update`: asks Calcifer makes of one machine.
use std::{
    path::{Path, PathBuf},
    process::ExitCode,
    time::Duration,
};

use api::{
    calcifer::{self, Component, Ended, Keepalive, Machine, MachineKind, MachineList, MachineState, MachineStatus, MachineUpdate, Updating},
    error::{Error, Kind},
    ids::Digest,
};

use super::{Following, clock, machine, now_ms, route, usd};
use crate::{Context, calcifer_client::Client, output};

/// Ends a rental, returning once its Hub affirms the pod gone, or removes an added machine
/// (`DELETE /v1/machines/{name}`). Calcifer carries the end out once the outputs of its runs have
/// landed here, unless `force`; this follows it on the machine's stream. Ctrl-C stops following,
/// never the end. Anything short of `ended` is an error: nothing says a pod is gone that its Hub
/// has not affirmed gone.
pub(crate) async fn end(ctx: &Context, name: &str, force: bool) -> Result<ExitCode, Error> {
    let calcifer = ctx.calcifer().await?;
    let path = route(name)?;
    let asked = match force {
        true => format!("{path}?force=true"),
        false => path.clone(),
    };
    let Ended {
        machine,
        changed,
        abandoned,
    } = calcifer.delete(&asked).await?;
    if !abandoned.is_empty() {
        output::warn(&format!(
            "Gave up outputs that had not landed: {}",
            abandoned.join(", ")
        ));
    }
    // An order the Hub has not answered: stopped now, whatever becomes of the Hub.
    let order = machine.kind == MachineKind::Rental && machine.rental_id.is_none();
    let machine = match order {
        true => machine,
        false => confirmed(ctx, &calcifer, machine).await?,
    };
    if ctx.json {
        output::json(&Ended {
            machine,
            changed,
            abandoned,
        });
        return Ok(ExitCode::SUCCESS);
    }
    let said = match (machine.kind, changed) {
        _ if order => "The order is stopped: it buys nothing more. Once the Hub answers, Calcifer ends anything it placed; `cozy machine ls` shows it until then.".to_owned(),
        (MachineKind::Added, true) => format!(
            "{} is no longer one of this computer's machines.",
            machine.name
        ),
        (MachineKind::Added, false) => format!("{} was already removed.", machine.name),
        (_, true) => format!(
            "{} shut down. Temporary pod files are gone. Local outputs and uploaded checkpoints remain.",
            machine.called()
        ),
        (_, false) => format!("{} is already shut down.", machine.called()),
    };
    println!("{said}");
    if let Ok(list) = calcifer.get::<MachineList>("/v1/machines").await {
        let live = &list.rentals;
        println!("Rentals running: {} · {}/hour now", live.count, usd(live.usd_micros_per_hour));
    }
    output::next(ctx, &["cozy machine ls"]);
    Ok(ExitCode::SUCCESS)
}

/// How long an end waits for its Hub to affirm the pod gone once it releases it (not while it waits for outputs to land).
const RELEASE_WAIT: Duration = Duration::from_secs(300);
/// The longest `torch` waits for `local` to be ready, as Calcifer waits on a start that moves (`local::START`).
const TORCH_WAIT: Duration = Duration::from_secs(300);
/// The pause before a stream that closed or fell behind is subscribed again, so one that keeps closing is no tight loop.
const RESUBSCRIBE: Duration = Duration::from_millis(250);

/// The machine an end was asked of, once its Hub affirms it gone: followed while it ends, and an error naming why for an end
/// that failed, or one its Hub has not affirmed within `RELEASE_WAIT`. A change seen in passing is never the answer: what is
/// not `ending` is read again from Calcifer before anything is said.
pub(crate) async fn confirmed(ctx: &Context, calcifer: &Client, mut machine: Machine) -> Result<Machine, Error> {
    // Followed by its rental id: the name is the Hub's and an alias may be what was typed.
    let id = machine
        .rental_id
        .clone()
        .unwrap_or_else(|| machine.name.clone());
    let path = route(&id)?;
    let mut released: Option<tokio::time::Instant> = None;
    loop {
        if machine.state == MachineState::Ending {
            let (following, now) = Following::open(calcifer, &id).await?;
            machine = ended(ctx, calcifer, following, now, &path, &mut released).await?;
        }
        if machine.state == MachineState::Ended || machine.end_failed.is_some() {
            break;
        }
        // Not ending, not ended: as Calcifer holds it now. An added machine, which has no rental id, is named no more once removed.
        machine = match calcifer.get::<Machine>(&path).await {
            Err(e) if e.kind == Kind::NotFound && machine.kind == MachineKind::Added => Machine { state: MachineState::Ended, ..machine },
            now => now?,
        };
        if machine.state != MachineState::Ending {
            break;
        }
    }
    match machine.state {
        MachineState::Ended => Ok(machine),
        _ => Err(not_ended(&machine)),
    }
}

/// An end that ended nothing: Calcifer's reason when its end failed (this computer's sign-in, the
/// Hub's refusal), else the state it is in.
fn not_ended(m: &Machine) -> Error {
    let (name, handle) = (m.called(), m.handle());
    let why = match &m.end_failed {
        Some(why) => why.clone(),
        None => format!("it is {}, not ended", super::list::state_cell(m)),
    };
    let billing = match m.kind {
        MachineKind::Rental => format!("Nothing was ended: {} may still be billing", billing(m)),
        _ => "Nothing was ended".to_owned(),
    };
    Error::new(Kind::Conflict, "end_failed", format!("{name} was not shut down: {why}"))
        .remedy(billing)
        .next(format!("cozy machine end {handle}"))
}

/// An end its Hub has not affirmed within `RELEASE_WAIT` of the release: what may still bill, and where to look.
fn still_billing(m: &Machine) -> Error {
    let (name, handle) = (m.called(), m.handle());
    let minutes = RELEASE_WAIT.as_secs() / 60;
    Error::new(Kind::Unavailable, "end_unconfirmed", format!("{name} is still shutting down: its Hub has not said it is gone after {minutes} min"))
        .remedy(format!("{} may still be billing; Calcifer keeps asking its Hub, and `cozy machine ls` shows it until it is gone", billing(m)))
        .next(format!("cozy machine show {handle}"))
}

/// A rental as its bill names it: its id and rate.
fn billing(m: &Machine) -> String {
    let id = m.rental_id.as_deref().unwrap_or(m.handle());
    match &m.rental {
        Some(rental) => format!("rental {id} at {}/hour", usd(rental.usd_micros_per_hour)),
        None => format!("rental {id}"),
    }
}

/// Follows an ending machine while it ends: while its end waits for its runs' outputs to land,
/// what it waits for; then its release, until it is no longer `ending` (its Hub affirmed the pod
/// gone, or the end failed), or `RELEASE_WAIT` after the release began (`released`).
async fn ended(
    ctx: &Context,
    calcifer: &Client,
    mut following: Following,
    mut machine: Machine,
    path: &str,
    released: &mut Option<tokio::time::Instant>,
) -> Result<Machine, Error> {
    let mut waited = String::new();
    while machine.state == MachineState::Ending {
        match &machine.ending {
            Some(waits) if *waits != waited => {
                output::say(ctx, &format!("Waiting to end {}: {waits}", machine.called()));
                waited.clone_from(waits);
            }
            None if released.is_none() => {
                output::say(ctx, &format!("Shutting down {}…", machine.called()));
                *released = Some(tokio::time::Instant::now());
            }
            _ => {}
        }
        let since = *released;
        let over = async move {
            match since {
                Some(at) => tokio::time::sleep_until(at + RELEASE_WAIT).await,
                None => std::future::pending().await,
            }
        };
        tokio::select! {
            () = over => return Err(still_billing(&machine)),
            next = following.next(calcifer) => machine = match next? {
                Some(next) => next,
                // Left the list: as Calcifer records it now. An added machine, which has no
                // rental id, is named no more once removed.
                None => match calcifer.get(path).await {
                    Err(_) if machine.kind == MachineKind::Added => Machine { state: MachineState::Ended, ..machine },
                    now => now?,
                },
            },
            _ = tokio::signal::ctrl_c() => {
                let (name, handle, waits) = (machine.called(), machine.handle(), machine.ending.is_some());
                return Err(match waits {
                    true => Error::new(
                        Kind::Unavailable,
                        "end_waiting",
                        format!("Stopped watching; {name} will shut down after its outputs are saved"),
                    )
                    .remedy("To stop immediately and discard unsaved outputs, use --force")
                    .next(format!("cozy machine end {handle} --force")),
                    false => Error::new(
                        Kind::Unavailable,
                        "end_unconfirmed",
                        format!("Stopped watching; {name} is still shutting down"),
                    )
                    .next(format!("cozy machine show {handle}")),
                });
            }
        }
    }
    Ok(machine)
}

/// Resets a rental's idle clock once; it answers only after the machine acknowledged.
pub(crate) async fn keepalive(ctx: &Context, name: &str) -> Result<ExitCode, Error> {
    let path = format!("{}/keepalive", route(name)?);
    let answer: Keepalive = ctx
        .calcifer()
        .await?
        .post(&path, &serde_json::json!({}), None)
        .await?;
    if ctx.json {
        output::json(&answer);
        return Ok(ExitCode::SUCCESS);
    }
    let ends = match answer.idle_deadline_ms {
        Some(at) => format!("in {} unless work arrives", clock(at - now_ms())),
        None => "after its jobs".into(),
    };
    output::Record::new()
        .field("machine", name)
        .field("ends", ends)
        .print(ctx);
    Ok(ExitCode::SUCCESS)
}

/// Updates a machine's Runtime, TensorFS and Engine (its `cozy` binary) in one run and one
/// restart (`POST /v1/machines/{name}/update`): each named as a release version, or a local path,
/// a dev build sent from here (a wheel or a project to build here; a `cozy` binary or the
/// cozy-creator checkout to build here). With none named, each moves to its Hub's target. The
/// update is a job of the machine's (cl-1028), followed as it goes; Calcifer fails it unless the
/// machine then runs what it asked for.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn update(
    ctx: &Context,
    name: &str,
    runtime: Option<String>,
    tensorfs: Option<String>,
    engine: Option<String>,
    strassen: Option<String>,
    gpu_memory_limit: Option<u64>,
    mode: Option<api::config::MachineMode>,
) -> Result<ExitCode, Error> {
    api::calcifer::local_usable(name)?;
    if runtime.is_some() || tensorfs.is_some() {
        let target = machine(ctx, name).await?;
        if target.status.as_ref().is_some_and(super::is_strassen) {
            return Err(strassen_python_update_refusal(
                target.handle(),
                runtime.is_some(),
                tensorfs.is_some(),
            ));
        }
    }
    kernel_less(ctx, name, runtime.as_deref()).await?;
    let ask = MachineUpdate {
        runtime: component(ctx, runtime, "cozy_runtime").await?,
        tensorfs: component(ctx, tensorfs, "tensorfs").await?,
        engine: component(ctx, engine, "").await?,
        strassen: strassen_component(ctx, strassen).await?,
        gpu_memory_limit,
        mode,
        torch: false,
    };
    let dev = matches!(ask.engine, Some(Component::File(_)));
    let named = ask.engine.is_some();
    let path = format!("{}/update", route(name)?);
    let calcifer = ctx.calcifer().await?;
    let Updating { machine: m, run, .. } = calcifer.post(&path, &ask, Some(&mint_key())).await?;
    let was = m.status.as_ref().map(|status| status.commit.clone());
    let Some(run) = run else {
        return up_to_date(ctx, &m, &m.status.clone().unwrap_or_default());
    };
    // A failed update is this command's refusal, typed (its run's reason), not a bare exit status.
    let run = crate::run::carry_out(ctx, run).await?;
    if run.status != calcifer::Status::Completed {
        return Ok(crate::run::exit_code(&run));
    }
    // What the update left, which Calcifer held it to: the machine's word, unless it is
    // restarting again.
    let now = machine(ctx, &m.name).await?;
    let status = match (&now.unreachable, run.result.as_ref().map(|r| &r["to"])) {
        (Some(_), Some(to)) => MachineStatus {
            version: to["cozy"].as_str().unwrap_or_default().into(),
            runtime: to["runtime"].as_str().unwrap_or_default().into(),
            tensorfs: to["tensorfs"].as_str().unwrap_or_default().into(),
            strassen_sha256: to["strassen_sha256"].as_str().unwrap_or_default().into(),
            ..now.status.clone().unwrap_or_default()
        },
        _ => now.status.clone().unwrap_or_default(),
    };
    updated(ctx, &m.name, &status);
    // `local` runs the installed cozy, which just moved: Calcifer runs it too, so the CLI and
    // Calcifer stay one build.
    if named && m.kind == MachineKind::Local && (dev || was.as_ref() != Some(&status.commit)) {
        crate::daemon::restart(ctx).await?;
    }
    Ok(crate::run::exit_code(&run))
}

/// Asks `local` to move to cozy `version`, the release `cozy update` just installed, once its
/// runs in flight end: an update naming it, submitted and not followed (a job of `local`'s, cl-1028).
/// False when `local` runs it already.
pub(crate) async fn activate(ctx: &Context, version: &str) -> Result<bool, Error> {
    let m = machine(ctx, "local").await?;
    let Some(ask) = activate_request(version, m.status.as_ref()) else {
        return Ok(false);
    };
    let path = format!("{}/update", route("local")?);
    let updating: Updating = ctx.calcifer().await?.post(&path, &ask, Some(&mint_key())).await?;
    Ok(updating.run.is_some())
}

fn activate_request(version: &str, status: Option<&MachineStatus>) -> Option<MachineUpdate> {
    if status.is_some_and(|s| s.version == version) {
        return None;
    }
    let strassen = status.is_some_and(super::is_strassen);
    Some(MachineUpdate {
        engine: Some(Component::Version(version.into())),
        torch: !strassen,
        ..Default::default()
    })
}

fn torch_skip_message(status: Option<&MachineStatus>) -> Option<&'static str> {
    status
        .is_some_and(super::is_strassen)
        .then_some("executor: strassen (zero-Python)")
}

fn strassen_python_update_refusal(handle: &str, runtime: bool, tensorfs: bool) -> Error {
    let flags = match (runtime, tensorfs) {
        (true, true) => "--runtime and --tensorfs",
        (true, false) => "--runtime",
        (false, true) => "--tensorfs",
        (false, false) => "--runtime/--tensorfs",
    };
    Error::new(
        Kind::Usage,
        "strassen_no_python",
        format!("{handle} runs the zero-Python Strassen executor and does not use {flags}"),
    )
    .remedy("Update its Cozy binary with --engine or its Strassen runtime with --strassen instead")
    .next(format!("cozy machine update {handle} --strassen <TAG|PATH>"))
    .next(format!("cozy machine update {handle} --engine <VERSION|PATH>"))
}

/// Asks `local` for its own PyTorch base at its Hub's version, installed now as an ordinary update run followed here rather
/// than at its first run (`cozy doctor --fix`, which the installers run; cl-1030). What it says of it; a failure is said, never
/// the command's: the first run installs it.
pub(crate) async fn torch(ctx: &Context) -> String {
    let asked = async {
        // `machine show local` starts it, and answers once it serves or with Calcifer's own verdict (`machine_not_answering`). Its
        // readiness then comes as `local`'s update on Calcifer's stream, subscribed before it's read; a stream that closed or fell
        // behind is subscribed and read again, a moment later. Within `TORCH_WAIT`, as `local::START` waits on a start.
        let calcifer = ctx.calcifer().await?;
        let ready = async {
            'ready: loop {
                let mut changes = calcifer.changes().await?;
                let mut local = machine(ctx, "local").await?;
                loop {
                    if local.status.as_ref().is_some_and(|status| status.phase == "ready") {
                        break 'ready Ok(local);
                    }
                    if local.state == MachineState::Stopped {
                        return Err(Error::new(Kind::Unavailable, "machine_unready", "local stopped before it was ready"));
                    }
                    match changes.change().await {
                        Some(calcifer::StreamEvent::MachineUpdated { machine }) if machine.name == "local" => local = *machine,
                        Some(_) => {}
                        None => {
                            tokio::time::sleep(RESUBSCRIBE).await;
                            continue 'ready;
                        }
                    }
                }
            }
        };
        let local = tokio::time::timeout(TORCH_WAIT, ready).await
            .map_err(|_| Error::new(Kind::Unavailable, "machine_unready", "local did not start within 5 minutes"))??;
        if let Some(skipped) = torch_skip_message(local.status.as_ref()) {
            return Ok::<_, Error>(skipped.to_owned());
        }
        let ask = MachineUpdate { torch: true, ..Default::default() };
        let path = format!("{}/update", route("local")?);
        let Updating { machine: m, run, .. } = ctx.calcifer().await?.post(&path, &ask, Some(&mint_key())).await?;
        let Some(run) = run else {
            return Ok::<_, Error>(match m.status.map(|status| status.torch).unwrap_or_default() {
                held if held.is_empty() => "PyTorch: the first run installs it".to_owned(),
                held => format!("PyTorch {held}: held"),
            });
        };
        if ctx.json {
            let handle = crate::run::handle(&run);
            return Ok(format!("PyTorch: installing in run {handle} (`cozy run watch {handle}`)"));
        }
        crate::run::carry_out(ctx, run).await?;
        let held = machine(ctx, "local").await?.status.map(|status| status.torch).unwrap_or_default();
        Ok(format!("PyTorch {held}: installed"))
    };
    asked.await.unwrap_or_else(|e| format!("PyTorch: not installed now ({}); the first run installs it", e.message))
}

/// What `cozy machine update` installs of one component: a release version, or a file here, built
/// here first when the path is a project to build, and sent by content. A `cozy` binary says its release.
async fn component(ctx: &Context, value: Option<String>, distribution: &str) -> Result<Option<Component>, Error> {
    let Some(value) = value else { return Ok(None) };
    let path = Path::new(&value);
    let file = match () {
        _ if path.is_file() => path.to_path_buf(),
        _ if path.is_dir() => build(path, distribution)?,
        _ => return Ok(Some(Component::Version(value))),
    };
    let name = file.file_name().map(|name| name.to_string_lossy().into_owned()).unwrap_or_default();
    let version = distribution.is_empty().then(|| says(&file)).flatten();
    let sha256 = crate::send::Sender::new(ctx).await?.file(&file).await?;
    Ok(Some(Component::File(api::calcifer::DevBuild { sha256, name, version })))
}

/// Classification of a `--strassen <TAG|PATH>` CLI argument.
#[derive(Clone, Debug, PartialEq, Eq)]
enum StrassenArg {
    ReleaseTag(String),
    File(PathBuf),
    ArtifactDir(PathBuf),
    Workspace(PathBuf),
}

fn classify_strassen_arg(raw: &str) -> Result<StrassenArg, Error> {
    let path = Path::new(raw);
    if path.is_file() {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        if platform::release::is_strassen_sidecar_name(name) {
            return Err(Error::new(
                Kind::Validation,
                "strassen_sidecar_protected",
                format!("refusing to push protected per-SM CUDA kernel sidecar `{name}`"),
            ));
        }
        if platform::release::classify_strassen_file(name, false).is_ok()
            || platform::release::is_strassen_archive_name(name)
        {
            return Ok(StrassenArg::File(path.to_path_buf()));
        }
        return Err(Error::new(
            Kind::Validation,
            "strassen_file_refused",
            format!(
                "`{name}` is not an allowed Strassen binary or archive (expected cozy-runtime, cozy-llama, cozy-llm, libvarena.so, varena.dll, or .tar.gz/.zip)"
            ),
        ));
    }
    if path.is_dir() {
        let has_artifact = std::fs::read_dir(path)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .any(|entry| {
                let Some(name) = entry.file_name().into_string().ok() else {
                    return false;
                };
                !platform::release::is_strassen_sidecar_name(&name)
                    && platform::release::classify_strassen_file(&name, false).is_ok()
                    && entry.file_type().is_ok_and(|ft| ft.is_file() || ft.is_symlink())
            });
        if has_artifact {
            return Ok(StrassenArg::ArtifactDir(path.to_path_buf()));
        }
        if path.join("Cargo.toml").is_file() && path.join("crates/cozy-runtime/Cargo.toml").is_file() {
            return Ok(StrassenArg::Workspace(path.to_path_buf()));
        }
        return Err(Error::new(
            Kind::Validation,
            "strassen_dir_empty",
            format!(
                "{} contains neither pre-built Strassen binaries (cozy-runtime, cozy-llama, libvarena.so) nor a Cozy Cargo workspace checkout",
                path.display()
            ),
        ));
    }
    if platform::release::strassen_tag_valid(raw) {
        return Ok(StrassenArg::ReleaseTag(raw.to_owned()));
    }
    Err(Error::new(
        Kind::Validation,
        "component_refused",
        format!(
            "{raw:?} is neither an existing path nor a Strassen release tag (expected strassen-v* or strassen-rc-*)"
        ),
    ))
}

/// Resolves `--strassen <TAG|PATH>` into a `Component`: a signed release tag, a single binary or
/// `.tar.gz`/`.zip` archive, a pre-built artifact directory packed into a deterministic `.tar.gz`,
/// or a Cargo workspace checkout compiled for `cozy-runtime`.
async fn strassen_component(ctx: &Context, value: Option<String>) -> Result<Option<Component>, Error> {
    let Some(value) = value else { return Ok(None) };
    match classify_strassen_arg(&value)? {
        StrassenArg::ReleaseTag(tag) => Ok(Some(Component::Version(tag))),
        StrassenArg::File(path) => {
            let name = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let sha256 = crate::send::Sender::new(ctx).await?.file(&path).await?;
            Ok(Some(Component::File(api::calcifer::DevBuild {
                sha256,
                name,
                version: None,
            })))
        }
        StrassenArg::ArtifactDir(dir) => {
            let temp = tempfile::tempdir().map_err(|e| {
                Error::new(Kind::Unavailable, "strassen_pack_failed", format!("creating staging dir: {e}"))
            })?;
            let bundle = temp.path().join("strassen-bundle.tar.gz");
            let packed = platform::release::pack_strassen_dir(&dir, &bundle).map_err(|e| {
                Error::new(
                    Kind::Validation,
                    "strassen_pack_failed",
                    format!("packing {}: {e}", dir.display()),
                )
            })?;
            output::say(ctx, &format!("Packed Strassen bundle ({})", packed.join(", ")));
            let sha256 = crate::send::Sender::new(ctx).await?.file(&bundle).await?;
            Ok(Some(Component::File(api::calcifer::DevBuild {
                sha256,
                name: "strassen-bundle.tar.gz".into(),
                version: None,
            })))
        }
        StrassenArg::Workspace(dir) => {
            let built = build_strassen_workspace(&dir)?;
            let name = built
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let sha256 = crate::send::Sender::new(ctx).await?.file(&built).await?;
            Ok(Some(Component::File(api::calcifer::DevBuild {
                sha256,
                name,
                version: None,
            })))
        }
    }
}

fn build_strassen_workspace(dir: &Path) -> Result<PathBuf, Error> {
    let failed = |why: String| Error::new(Kind::Validation, "build_failed", format!("{}: {why}", dir.display()));
    let mut cmd = std::process::Command::new("cargo");
    cmd.args(["build", "--release", "-p", "cozy-runtime", "--bin", "cozy-runtime"]);
    if !cfg!(target_os = "macos") {
        cmd.args(["--features", "cuda"]);
    }
    let status = cmd.current_dir(dir).status();
    match status {
        Ok(status) if status.success() => {}
        Ok(status) => return Err(failed(format!("the build exited {status}"))),
        Err(e) => return Err(failed(e.to_string())),
    }
    let bin = if cfg!(windows) { "cozy-runtime.exe" } else { "cozy-runtime" };
    std::path::absolute(dir.join("target/release").join(bin)).map_err(|e| failed(e.to_string()))
}

/// A Runtime source checkout builds the pure wheel, which carries no kernels: a machine whose GPUs run them is refused it before
/// anything builds, with the dev-build that makes its wheel with them (cl-913). Calcifer refuses a pure wheel file the same way.
async fn kernel_less(ctx: &Context, name: &str, runtime: Option<&str>) -> Result<(), Error> {
    let Some(dir) = runtime.map(Path::new).filter(|path| path.is_dir()) else { return Ok(()) };
    let m = machine(ctx, name).await?;
    if !m.status.as_ref().is_some_and(MachineStatus::takes_runtime_kernels) {
        return Ok(());
    }
    let commit = std::process::Command::new("git").arg("-C").arg(dir).args(["rev-parse", "HEAD"]).output().ok()
        .filter(|out| out.status.success())
        .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_owned());
    let what = format!("{} is a source checkout: the pure cozy-runtime wheel it builds", dir.display());
    Err(calcifer::kernel_less_runtime(&m.handle(), &what, commit.as_deref()))
}

/// The release a `cozy` binary says it is, when it runs here.
fn says(binary: &Path) -> Option<String> {
    let out = std::process::Command::new(binary).arg("--version").stdin(std::process::Stdio::null()).output().ok()?;
    let said = String::from_utf8_lossy(&out.stdout);
    let version = said.trim().strip_prefix("cozy ")?;
    (out.status.success() && !version.is_empty()).then(|| version.to_owned())
}

fn mint_key() -> String {
    let mut bytes = [0u8; 8];
    getrandom::fill(&mut bytes).expect("the OS has randomness");
    format!("update-{}", hex::encode(bytes))
}

/// Builds the project at `dir`: a Runtime or TensorFS wheel (`uv build`), else the `cozy` binary
/// of a cozy-creator checkout (`cargo build --release`). The built file.
fn build(dir: &Path, distribution: &str) -> Result<PathBuf, Error> {
    let failed = |why: String| Error::new(Kind::Validation, "build_failed", format!("{}: {why}", dir.display()));
    let out = dir.join("target").join("cozy-update");
    let status = match distribution {
        "" => std::process::Command::new("cargo")
            .args(["build", "--release", "--bin", "cozy"])
            .current_dir(dir)
            .status(),
        _ => std::process::Command::new("uv")
            .args(["build", "--wheel", "--out-dir"])
            .arg(&out)
            .arg(dir)
            .status(),
    };
    match status {
        Ok(status) if status.success() => {}
        Ok(status) => return Err(failed(format!("the build exited {status}"))),
        Err(e) => return Err(failed(e.to_string())),
    }
    if distribution.is_empty() {
        return std::path::absolute(dir.join("target/release").join(if cfg!(windows) { "cozy.exe" } else { "cozy" }))
            .map_err(|e| failed(e.to_string()));
    }
    let newest = std::fs::read_dir(&out)
        .map_err(|e| failed(e.to_string()))?
        .flatten()
        .map(|entry| entry.path())
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(&format!("{distribution}-")) && n.ends_with(".whl")))
        .max_by_key(|p| p.metadata().and_then(|m| m.modified()).ok());
    let built = newest.ok_or_else(|| failed(format!("the build left no {distribution} wheel in {}", out.display())))?;
    stamp(&built, &local_version(dir, &built)).map_err(|e| failed(format!("stamping {}: {e}", built.display())))
}

/// A dev build's PEP 440 local version: `dev.g<commit>`, `.dirty` with uncommitted changes; a tree
/// git does not know is named by the built wheel's digest.
fn local_version(dir: &Path, wheel: &Path) -> String {
    let git = |args: &[&str]| {
        let out = std::process::Command::new("git").arg("-C").arg(dir).args(args).output().ok()?;
        out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
    };
    match git(&["rev-parse", "--short=12", "HEAD"]) {
        Some(commit) => {
            let dirty = git(&["status", "--porcelain", "--untracked-files=no"]).is_some_and(|s| !s.is_empty());
            format!("dev.g{commit}{}", if dirty { ".dirty" } else { "" })
        }
        None => {
            let digest = std::fs::read(wheel).map(|bytes| Digest::of(&bytes).to_string()).unwrap_or_default();
            format!("dev.{}", digest.trim_start_matches("sha256:").get(..12).unwrap_or("0"))
        }
    }
}

/// `wheel` restamped with `local` as its version's local part (`0.31.0+dev.g<commit>`): its file
/// name, `.dist-info` (and `.data`) folder, METADATA and RECORD, so the machine reports which
/// build it runs. The original is removed.
fn stamp(wheel: &Path, local: &str) -> std::io::Result<PathBuf> {
    use base64::Engine as _;
    use sha2::Digest as _;
    use std::io::{Read as _, Write as _};
    let invalid = |why: String| std::io::Error::new(std::io::ErrorKind::InvalidData, why);
    let file = wheel.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    let (distribution, rest) = file.strip_suffix(".whl").and_then(|s| s.split_once('-')).ok_or_else(|| invalid(format!("{file} is not a wheel name")))?;
    let (version, tags) = rest.split_once('-').ok_or_else(|| invalid(format!("{file} is not a wheel name")))?;
    let stamped = match version.contains('+') {
        true => format!("{version}.{local}"),
        false => format!("{version}+{local}"),
    };
    let (info, data) = (format!("{distribution}-{version}.dist-info/"), format!("{distribution}-{version}.data/"));
    let new_info = format!("{distribution}-{stamped}.dist-info/");
    let renamed = |name: &str| match (name.strip_prefix(&info), name.strip_prefix(&data)) {
        (Some(rest), _) => format!("{new_info}{rest}"),
        (_, Some(rest)) => format!("{distribution}-{stamped}.data/{rest}"),
        _ => name.to_owned(),
    };
    let mut archive = zip::ZipArchive::new(std::fs::File::open(wheel)?).map_err(std::io::Error::other)?;
    let mut read = |name: &str| -> std::io::Result<String> {
        let mut text = String::new();
        archive.by_name(name).map_err(|_| invalid(format!("{file} has no {name}")))?.read_to_string(&mut text)?;
        Ok(text)
    };
    let (metadata, record) = (read(&format!("{info}METADATA"))?, read(&format!("{info}RECORD"))?);
    // The header's Version line only, never one in the description below it.
    let mut replaced = false;
    let metadata: String = metadata
        .split_inclusive('\n')
        .map(|line| match !replaced && line.starts_with("Version:") {
            true => {
                replaced = true;
                format!("Version: {stamped}\n")
            }
            false => line.to_owned(),
        })
        .collect();
    let hash = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(sha2::Sha256::digest(metadata.as_bytes()));
    let record: String = record
        .lines()
        .filter(|line| !line.is_empty())
        .map(|line| {
            let path = line.rsplitn(3, ',').nth(2).unwrap_or(line);
            match path.strip_prefix(&info) {
                Some("METADATA") => format!("{new_info}METADATA,sha256={hash},{}\n", metadata.len()),
                Some("RECORD") => format!("{new_info}RECORD,,\n"),
                _ => format!("{}{}\n", renamed(path), &line[path.len()..]),
            }
        })
        .collect();
    let out = wheel.with_file_name(format!("{distribution}-{stamped}-{tags}.whl"));
    let mut writer = zip::ZipWriter::new(std::fs::File::create(&out)?);
    for i in 0..archive.len() {
        let entry = archive.by_index_raw(i).map_err(std::io::Error::other)?;
        let name = entry.name().map_err(std::io::Error::other)?.into_owned();
        if name != format!("{info}METADATA") && name != format!("{info}RECORD") {
            writer.raw_copy_file_rename(entry, renamed(&name)).map_err(std::io::Error::other)?;
        }
    }
    let options = zip::write::SimpleFileOptions::default();
    writer.start_file(format!("{new_info}METADATA"), options).map_err(std::io::Error::other)?;
    writer.write_all(metadata.as_bytes())?;
    writer.start_file(format!("{new_info}RECORD"), options).map_err(std::io::Error::other)?;
    writer.write_all(record.as_bytes())?;
    writer.finish().map_err(std::io::Error::other)?;
    std::fs::remove_file(wheel)?;
    Ok(out)
}

/// The machine's components after an update.
fn updated(ctx: &Context, name: &str, s: &MachineStatus) {
    if ctx.json {
        let mut doc = serde_json::json!({
            "machine": name,
            "engine": s.version,
            "runtime": s.runtime,
            "tensorfs": s.tensorfs,
            "mode": s.mode,
        });
        if !s.executor_backend.is_empty() {
            doc["executor"] = serde_json::Value::String(s.executor_backend.clone());
        }
        if !s.strassen_sha256.is_empty() {
            doc["strassen_sha256"] = serde_json::Value::String(s.strassen_sha256.clone());
        }
        output::json(&doc);
    } else {
        let build = if s.dev { " (dev build)" } else { "" };
        let mode = if s.mode.is_empty() { "unknown" } else { &s.mode };
        if super::is_strassen(s) {
            let strassen = match s.strassen_sha256.get(..12) {
                Some(short) => format!("{} ({short})", s.executor_backend),
                None if !s.strassen_sha256.is_empty() => format!("{} ({})", s.executor_backend, s.strassen_sha256),
                None => s.executor_backend.clone(),
            };
            output::say(ctx, &format!("{name} runs Engine (cozy) {}{build}, executor {strassen}, mode {mode}", s.version));
        } else {
            output::say(ctx, &format!("{name} runs Engine (cozy) {}{build}, Runtime {}, TensorFS {}, mode {mode}", s.version, s.runtime, s.tensorfs));
        }
    }
}

fn up_to_date(ctx: &Context, m: &Machine, s: &MachineStatus) -> Result<ExitCode, Error> {
    if ctx.json {
        let mut doc = serde_json::json!({
            "machine": m.name,
            "changed": false,
            "engine": s.version,
            "runtime": s.runtime,
            "tensorfs": s.tensorfs,
            "mode": s.mode,
        });
        if !s.executor_backend.is_empty() {
            doc["executor"] = serde_json::Value::String(s.executor_backend.clone());
        }
        if !s.strassen_sha256.is_empty() {
            doc["strassen_sha256"] = serde_json::Value::String(s.strassen_sha256.clone());
        }
        output::json(&doc);
    } else if super::is_strassen(s) {
        output::say(ctx, &format!(
            "{} runs Engine (cozy) {}, executor {}: the Hub's target, nothing to update",
            m.name, s.version, s.executor_backend
        ));
    } else {
        output::say(ctx, &format!(
            "{} runs Engine (cozy) {}, Runtime {}, TensorFS {}: the Hub's target, nothing to update",
            m.name, s.version, s.runtime, s.tensorfs
        ));
    }
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activate_request_omits_torch_on_strassen_machines() {
        let strassen = MachineStatus {
            version: "0.28.0".into(),
            executor_backend: "strassen".into(),
            ..Default::default()
        };
        let req = activate_request("0.29.0", Some(&strassen)).unwrap();
        assert!(!req.torch, "Strassen machines must not receive torch: true");

        let legacy = MachineStatus {
            version: "0.28.0".into(),
            ..Default::default()
        };
        let req = activate_request("0.29.0", Some(&legacy)).unwrap();
        assert!(req.torch, "legacy Python machines keep torch: true");

        let current = MachineStatus {
            version: "0.29.0".into(),
            executor_backend: "strassen".into(),
            ..Default::default()
        };
        assert!(activate_request("0.29.0", Some(&current)).is_none());
    }

    #[test]
    fn torch_skip_message_skips_pytorch_on_strassen() {
        let strassen = MachineStatus {
            executor_backend: "strassen".into(),
            ..Default::default()
        };
        let msg = torch_skip_message(Some(&strassen)).expect("Strassen skips PyTorch");
        assert!(msg.contains("strassen (zero-Python)"));
        assert!(torch_skip_message(Some(&MachineStatus::default())).is_none());
    }

    #[test]
    fn strassen_refuses_runtime_and_tensorfs_flags_early() {
        let err = strassen_python_update_refusal("pod-1", true, false);
        assert_eq!(err.kind, Kind::Usage);
        assert_eq!(err.code, "strassen_no_python");
        assert!(err.message.contains("--runtime"));
        assert!(err.next.iter().any(|cmd| cmd.contains("--engine")));
        assert!(err.next.iter().any(|cmd| cmd.contains("--strassen")));
    }

    #[test]
    fn classify_strassen_arg_covers_tags_files_dirs_workspaces_and_sidecars() {
        // Release tags.
        assert_eq!(
            classify_strassen_arg("strassen-v0.29.5").unwrap(),
            StrassenArg::ReleaseTag("strassen-v0.29.5".into())
        );
        assert_eq!(
            classify_strassen_arg("strassen-rc-0.29.0").unwrap(),
            StrassenArg::ReleaseTag("strassen-rc-0.29.0".into())
        );
        // Invalid tag / missing path refused.
        assert_eq!(
            classify_strassen_arg("v0.29.5").unwrap_err().code,
            "component_refused"
        );

        let dir = tempfile::tempdir().unwrap();

        // Single allowed binary & bundle.
        let runtime = dir.path().join("cozy-runtime");
        std::fs::write(&runtime, b"bin").unwrap();
        assert_eq!(
            classify_strassen_arg(runtime.to_str().unwrap()).unwrap(),
            StrassenArg::File(runtime.clone())
        );
        let bundle = dir.path().join("strassen-bundle.tar.gz");
        std::fs::write(&bundle, b"tar").unwrap();
        assert_eq!(
            classify_strassen_arg(bundle.to_str().unwrap()).unwrap(),
            StrassenArg::File(bundle)
        );

        // Protected CUDA sidecar explicitly refused.
        let sidecar = dir.path().join("libstrassen_kernels_sm89.so");
        std::fs::write(&sidecar, b"so").unwrap();
        assert_eq!(
            classify_strassen_arg(sidecar.to_str().unwrap()).unwrap_err().code,
            "strassen_sidecar_protected"
        );

        // Pre-built artifact directory.
        assert_eq!(
            classify_strassen_arg(dir.path().to_str().unwrap()).unwrap(),
            StrassenArg::ArtifactDir(dir.path().to_path_buf())
        );

        // Cargo workspace checkout.
        let ws = tempfile::tempdir().unwrap();
        std::fs::write(ws.path().join("Cargo.toml"), b"[workspace]\n").unwrap();
        std::fs::create_dir_all(ws.path().join("crates/cozy-runtime")).unwrap();
        std::fs::write(ws.path().join("crates/cozy-runtime/Cargo.toml"), b"[package]\n").unwrap();
        assert_eq!(
            classify_strassen_arg(ws.path().to_str().unwrap()).unwrap(),
            StrassenArg::Workspace(ws.path().to_path_buf())
        );

        // Empty directory refused.
        let empty = tempfile::tempdir().unwrap();
        assert_eq!(
            classify_strassen_arg(empty.path().to_str().unwrap()).unwrap_err().code,
            "strassen_dir_empty"
        );
    }
}
