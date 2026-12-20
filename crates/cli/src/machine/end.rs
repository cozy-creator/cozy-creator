//! `cozy machine end`, `keepalive` and `update`: asks Calcifer makes of one machine.
use std::{
    path::{Path, PathBuf},
    process::ExitCode,
    time::Duration,
};

use api::{
    calcifer::{
        self, Component, Ended, EvictMachineRequest, Keepalive, Machine, MachineEvicted,
        MachineKind, MachineList, MachineState, MachineStatus, MachineUpdate, Updating,
    },
    error::{Error, Kind},
};

use super::{Following, clock, machine, now_ms, route, usd};
use crate::{Context, calcifer_client::Client, output};

/// Ends a rental immediately, returning once its Hub affirms the pod gone, or removes an added
/// machine (`DELETE /v1/machines/{name}`). Follows the release on the machine's stream; Ctrl-C
/// stops following, never the end. Anything short of `ended` is an error: nothing says a pod is
/// gone that its Hub has not affirmed gone.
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
        (MachineKind::Peer, true) => format!(
            "{} is no longer one of this computer's machines.",
            machine.name
        ),
        (MachineKind::Peer, false) => format!("{} was already removed.", machine.name),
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

/// How long an end waits for its Hub to affirm the pod gone once it releases it.
const RELEASE_WAIT: Duration = Duration::from_secs(300);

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
            Err(e) if e.kind == Kind::NotFound && machine.kind == MachineKind::Peer => Machine { state: MachineState::Ended, ..machine },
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

/// Follows an ending machine until it is no longer `ending` (its Hub affirmed the pod gone, or
/// the end failed), or `RELEASE_WAIT` after the release began (`released`).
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
                    Err(_) if machine.kind == MachineKind::Peer => Machine { state: MachineState::Ended, ..machine },
                    now => now?,
                },
            },
            _ = tokio::signal::ctrl_c() => {
                let (name, handle) = (machine.called(), machine.handle());
                return Err(Error::new(
                    Kind::Unavailable,
                    "end_unconfirmed",
                    format!("Stopped watching; {name} is still shutting down"),
                )
                .next(format!("cozy machine show {handle}")));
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

/// Pauses speculative prewarm and evicts idle GPU executors/daemons on `name` (or resumes
/// speculative prewarm with `--resume`, `POST /v1/machines/{name}/evict`).
pub(crate) async fn evict(ctx: &Context, name: &str, resume: bool) -> Result<ExitCode, Error> {
    let path = format!("{}/evict", route(name)?);
    let body = EvictMachineRequest {
        resume_prewarm: resume,
    };
    let answer: MachineEvicted = ctx
        .calcifer()
        .await?
        .post(&path, &body, None)
        .await?;
    if ctx.json {
        output::json(&answer);
        return Ok(ExitCode::SUCCESS);
    }
    let mut rec = output::Record::new()
        .field("machine", &answer.machine)
        .field(
            "prewarm",
            if answer.prewarm_paused { "paused" } else { "resumed" },
        );
    if !resume {
        rec = rec
            .field("evicted_executors", answer.evicted_executors.to_string())
            .field("evicted_daemons", answer.evicted_daemons.to_string());
        if answer.active_runs > 0 {
            rec = rec.field("active_runs", answer.active_runs.to_string());
        }
    }
    rec.print(ctx);
    Ok(ExitCode::SUCCESS)
}

/// Deterministically replays a machine's scheduler WAL (`GET /v1/machines/{name}/scheduler/replay`)
/// and exits non-zero if any recorded `Core::state_hash()` diverges.
pub(crate) async fn replay(ctx: &Context, name: &str, from_seq: Option<u64>) -> Result<ExitCode, Error> {
    let (path, calcifer) = (format!("{}/scheduler/replay", route(name)?), ctx.calcifer().await?);
    let report: api::machine::SchedulerReplayReport = match from_seq {
        Some(seq) => calcifer.get_query(&path, &[("from_seq", seq)]).await?,
        None => calcifer.get(&path).await?,
    };
    if ctx.json {
        output::json(&report);
    } else {
        let mut rec = output::Record::new()
            .field("boot_id", report.boot_id.to_string())
            .field("events_replayed", report.events_replayed.to_string())
            .field("final_state_hash", format!("{:#018x}", report.final_state_hash))
            .field("hash_matches", report.hash_matches.to_string());
        if !report.mismatches.is_empty() { rec = rec.field("mismatches", report.mismatches.len().to_string()); }
        rec.print(ctx);
    }
    Ok(if report.hash_matches { ExitCode::SUCCESS } else { ExitCode::FAILURE })
}

/// Updates a machine's Engine (`cozy` binary) and/or Strassen runtime in one run
/// (`POST /v1/machines/{name}/update`).
#[allow(clippy::too_many_arguments)]
pub(crate) async fn update(
    ctx: &Context,
    name: &str,
    engine: Option<String>,
    strassen: Option<String>,
    source: Option<String>,
    remote_build: bool,
    list_source: bool,
    gpu_memory_limit: Option<u64>,
    mode: Option<api::config::MachineMode>,
) -> Result<ExitCode, Error> {
    api::calcifer::local_usable(name)?;
    let mut packed = None;
    let source_request = resolve_source_request(
        source.as_deref(),
        remote_build,
        list_source,
        engine.as_deref(),
        strassen.as_deref(),
        gpu_memory_limit,
        mode,
    )?;
    let source_mode = source_request.is_some();
    let (engine, strassen) = if let Some(req) = source_request {
        if !list_source {
            machine(ctx, name).await?.require_remote_build()?;
        }
        let packing = std::time::Instant::now();
        let archive = super::source::archive(ctx, &req.root).await?;
        if list_source {
            super::source::list(ctx, &archive)?;
            return Ok(ExitCode::SUCCESS);
        }
        let size = archive
            .as_file()
            .metadata()
            .map_err(|e| Error::internal("source_archive_failed", e.to_string()))?
            .len();
        let pack_ms = packing.elapsed().as_millis() as u64;
        if !ctx.json {
            output::say(ctx, &format!("Packed {size} bytes in {pack_ms} ms"));
        }
        let staging = std::time::Instant::now();
        let sha256 = crate::send::Sender::new(ctx)
            .await?
            .file(archive.path())
            .await?;
        packed = Some((size, pack_ms, staging.elapsed().as_millis() as u64));
        let component = Component::Source(calcifer::DevBuild {
            sha256,
            name: api::machine::DEV_SOURCE.into(),
            version: None,
        });
        (
            req.engine.then(|| component.clone()),
            req.strassen.then_some(component),
        )
    } else {
        (
            engine_component(ctx, engine).await?,
            strassen_component(ctx, strassen).await?,
        )
    };
    let ask = MachineUpdate {
        engine,
        strassen,
        gpu_memory_limit,
        mode,
    };
    let dev = matches!(ask.engine, Some(Component::File(_)));
    let named = ask.engine.is_some();
    let path = format!("{}/update", route(name)?);
    let calcifer = ctx.calcifer().await?;
    let Updating { machine: m, run, .. } = calcifer.post(&path, &ask, Some(&mint_key())).await?;
    let was = m.status.as_ref().map(|status| status.node.commit.clone());
    let Some(run) = run else {
        return up_to_date(ctx, &m, &m.status.clone().unwrap_or_default());
    };
    if source_mode && !ctx.json {
        output::say(ctx, &format!("Follow this update again with `cozy run watch {}`", crate::run::handle(&run)));
    }
    // A failed update is this command's refusal, typed (its run's reason), not a bare exit status.
    let run = crate::run::carry_out(ctx, run).await?;
    if run.status != calcifer::Status::Completed {
        return Ok(crate::run::exit_code(&run));
    }
    // What the update left, which Calcifer held it to: the machine's word, unless it is
    // restarting again.
    let now = machine(ctx, &m.name).await?;
    let status = match (&now.unreachable, run.result.as_ref().map(|r| &r["to"])) {
        (Some(_), Some(to)) => {
            let mut status = now.status.clone().unwrap_or_default();
            status.node.version = to["cozy"].as_str().unwrap_or_default().into();
            if let Some(sha) = to["executor_sha256"].as_str() {
                status.node.executor_sha256 = sha.into();
            }
            status
        }
        _ => now.status.clone().unwrap_or_default(),
    };
    let mut receipt = run.result.as_ref().and_then(|r| r.get("build")).cloned();
    if let (Some(build), Some((size, pack_ms, stage_ms))) = (receipt.as_mut(), packed) {
        build["run_id"] = run.id.to_string().into();
        build["archive_bytes"] = size.into();
        build["packing_ms"] = pack_ms.into();
        build["controller_stage_ms"] = stage_ms.into();
    }
    let sidecars = run.result.as_ref()
        .filter(|_| !source_mode && ask.strassen.is_some())
        .and_then(|result| result["to"]["strassen_sha256"].as_str());
    updated(ctx, &m.name, &status, receipt.as_ref(), sidecars);
    // `local` runs the installed cozy, which just moved: Calcifer runs it too, so the CLI and
    // Calcifer stay one build.
    if named && m.kind == MachineKind::Local && (dev || was.as_ref() != Some(&status.node.commit)) {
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
    if status.is_some_and(|s| s.node.version == version) {
        return None;
    }
    Some(MachineUpdate {
        engine: Some(Component::Version(version.into())),
        ..Default::default()
    })
}

#[derive(Debug, PartialEq, Eq)]
struct SourceRequest {
    root: PathBuf,
    engine: bool,
    strassen: bool,
}

fn resolve_source_request(
    source: Option<&str>,
    remote_build: bool,
    list_source: bool,
    engine: Option<&str>,
    strassen: Option<&str>,
    gpu_memory_limit: Option<u64>,
    mode: Option<api::config::MachineMode>,
) -> Result<Option<SourceRequest>, Error> {
    if source.is_none() && !remote_build {
        if list_source {
            return Err(Error::new(
                Kind::Usage,
                "build_source_required",
                "use --list-source with --source DIR or --remote-build",
            ));
        }
        return Ok(None);
    }
    let (root, build_engine, build_strassen) = if let Some(dir) = source {
        if engine.is_some_and(|other| other != dir) || strassen.is_some_and(|other| other != dir) {
            return Err(Error::new(
                Kind::Usage,
                "build_source_invalid",
                "a remote build takes one checkout directory for all selected components and no settings",
            ));
        }
        match (engine.is_some(), strassen.is_some()) {
            (false, false) => (dir, true, true),
            (e, s) => (dir, e, s),
        }
    } else {
        let dir = engine.or(strassen).ok_or_else(|| {
            Error::new(
                Kind::Usage,
                "build_source_required",
                "use --source DIR, or --remote-build with --engine DIR or --strassen DIR",
            )
        })?;
        if strassen.is_some_and(|other| other != dir) {
            return Err(Error::new(
                Kind::Usage,
                "build_source_invalid",
                "a remote build takes one checkout directory for all selected components and no settings",
            ));
        }
        (dir, engine.is_some(), strassen.is_some())
    };
    let path = Path::new(root);
    if gpu_memory_limit.is_some() || mode.is_some() || !path.is_dir() {
        return Err(Error::new(
            Kind::Usage,
            "build_source_invalid",
            "a remote build takes one checkout directory for all selected components and no settings",
        ));
    }
    Ok(Some(SourceRequest {
        root: path.to_path_buf(),
        engine: build_engine,
        strassen: build_strassen,
    }))
}

/// What `cozy machine update --engine` installs: a release version, a local `cozy` binary, or a
/// cozy-creator checkout built here (`cargo build --release --bin cozy`) and sent by content.
async fn engine_component(ctx: &Context, value: Option<String>) -> Result<Option<Component>, Error> {
    let Some(value) = value else { return Ok(None) };
    let path = Path::new(&value);
    let file = match () {
        _ if path.is_file() => {
            require_dev_path(ctx, "--engine")?;
            path.to_path_buf()
        }
        _ if path.is_dir() => {
            require_dev_path(ctx, "--engine")?;
            build_engine(path)?
        }
        _ => return Ok(Some(Component::Version(value))),
    };
    let name = file.file_name().map(|name| name.to_string_lossy().into_owned()).unwrap_or_default();
    let version = says(&file);
    let sha256 = crate::send::Sender::new(ctx).await?.file(&file).await?;
    Ok(Some(Component::File(api::calcifer::DevBuild { sha256, name, version })))
}

fn require_dev_path(ctx: &Context, flag: &str) -> Result<(), Error> {
    if ctx.config.dev {
        return Ok(());
    }
    Err(Error::new(
        Kind::Usage,
        "dev_only",
        format!("`cozy machine update {flag} <path>` is dev-only"),
    )
    .remedy("put `dev = true` at the top of ~/.cozy/config.toml"))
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
        if platform::release::is_exact_cuda_sidecar_filename(name) {
            return Ok(StrassenArg::File(path.to_path_buf()));
        }
        if platform::release::is_strassen_sidecar_name(name) {
            return Err(Error::new(
                Kind::Validation,
                "strassen_sidecar_protected",
                format!("refusing to push unrecognized or unsafe CUDA kernel sidecar `{name}`"),
            ));
        }
        if matches!(name, "cozy-runtime" | "cozy-runtime.exe") {
            return Err(Error::new(
                Kind::Validation,
                "standalone_runtime_retired",
                format!(
                    "standalone `{name}` is retired (cl-1359): the Strassen runtime ships embedded inside `cozy`; update it with `--engine <path>`"
                ),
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
                "`{name}` is not an allowed Strassen sidecar binary, CUDA kernel sidecar, or archive (expected cozy-llama, libstrassen_kernels_sm*.so, strassen_kernels_sm*.dll, libvarena.so, varena.dll, or .tar.gz/.zip)"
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
                !matches!(name.as_str(), "cozy-runtime" | "cozy-runtime.exe")
                    && !platform::release::is_strassen_sidecar_name(&name)
                    && platform::release::classify_strassen_file(&name, false).is_ok()
                    && entry.file_type().is_ok_and(|ft| ft.is_file() || ft.is_symlink())
            });
        if has_artifact {
            return Ok(StrassenArg::ArtifactDir(path.to_path_buf()));
        }
        if path.join("Cargo.toml").is_file() && path.join("crates/llm/Cargo.toml").is_file() {
            return Ok(StrassenArg::Workspace(path.to_path_buf()));
        }
        return Err(Error::new(
            Kind::Validation,
            "strassen_dir_empty",
            format!(
                "{} contains neither pre-built Strassen sidecars (cozy-llama, libvarena.so) nor a Cozy Cargo workspace checkout",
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

/// Resolves `--strassen <TAG|PATH>` into a `Component`: a signed release tag, a single sidecar
/// binary or `.tar.gz`/`.zip` archive, a pre-built artifact directory packed into a deterministic
/// `.tar.gz`, or a Cargo workspace checkout compiled for `cozy-llama` (the Strassen runtime itself
/// ships embedded inside `cozy` via `--engine`).
async fn strassen_component(ctx: &Context, value: Option<String>) -> Result<Option<Component>, Error> {
    let Some(value) = value else { return Ok(None) };
    match classify_strassen_arg(&value)? {
        StrassenArg::ReleaseTag(tag) => Ok(Some(Component::Version(tag))),
        StrassenArg::File(path) => {
            require_dev_path(ctx, "--strassen")?;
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
            require_dev_path(ctx, "--strassen")?;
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
            require_dev_path(ctx, "--strassen")?;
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
    cmd.args(["build", "--release", "-p", "cozy-llm", "--bin", "cozy-llama"]);
    if cfg!(target_os = "macos") {
        cmd.args(["--features", "metal,llama"]);
    } else {
        cmd.args(["--features", "cuda,llama"]);
    }
    let status = cmd.current_dir(dir).status();
    match status {
        Ok(status) if status.success() => {}
        Ok(status) => return Err(failed(format!("the build exited {status}"))),
        Err(e) => return Err(failed(e.to_string())),
    }
    let bin = if cfg!(windows) { "cozy-llama.exe" } else { "cozy-llama" };
    std::path::absolute(dir.join("target/release").join(bin)).map_err(|e| failed(e.to_string()))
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

/// Builds the `cozy` binary of a cozy-creator checkout (`cargo build --release --bin cozy`).
fn build_engine(dir: &Path) -> Result<PathBuf, Error> {
    let failed = |why: String| Error::new(Kind::Validation, "build_failed", format!("{}: {why}", dir.display()));
    let status = std::process::Command::new("cargo")
        .args(["build", "--release", "--bin", "cozy"])
        .current_dir(dir)
        .status();
    match status {
        Ok(status) if status.success() => {}
        Ok(status) => return Err(failed(format!("the build exited {status}"))),
        Err(e) => return Err(failed(e.to_string())),
    }
    std::path::absolute(dir.join("target/release").join(if cfg!(windows) { "cozy.exe" } else { "cozy" }))
        .map_err(|e| failed(e.to_string()))
}

/// The machine's components after an update.
fn updated(ctx: &Context, name: &str, s: &MachineStatus, receipt: Option<&serde_json::Value>, sidecars: Option<&str>) {
    let executor = if s.node.executor_backend.is_empty() { "strassen" } else { s.node.executor_backend.as_str() };
    if ctx.json {
        let mut doc = serde_json::json!({
            "machine": name,
            "engine": s.node.version,
            "executor": executor,
            "mode": s.node.mode,
        });
        if !s.node.executor_sha256.is_empty() {
            doc["executor_sha256"] = serde_json::Value::String(s.node.executor_sha256.clone());
        }
        if let Some(sha) = sidecars {
            doc["strassen_sha256"] = sha.into();
        }
        if let Some(receipt) = receipt {
            doc["build"] = receipt.clone();
            doc["engine_sha256"] = s.node.engine_sha256.clone().into();
            doc["executor_sha256"] = s.node.executor_sha256.clone().into();
        }
        output::json(&doc);
    } else {
        if let Some(sha) = sidecars {
            output::say(ctx, &format!("Strassen sidecars {}", sha.get(..12).unwrap_or(sha)));
        }
        if let Some(receipt) = receipt {
            let digest = receipt["source_sha256"].as_str().unwrap_or_default();
            let ms = receipt["compile_ms"].as_u64().unwrap_or_default();
            if receipt["reused"] == true {
                output::say(ctx, &format!("Source {digest} is already active"));
            } else {
                output::say(ctx, &format!("Source {digest}, compile {ms} ms"));
            }
            output::say(ctx, &format!("Engine {}, executor {}", s.node.engine_sha256, s.node.executor_sha256));
        }
        let build = if s.node.dev { " (dev build)" } else { "" };
        let mode = if s.node.mode.is_empty() { "unknown" } else { &s.node.mode };
        let digest = &s.node.executor_sha256;
        let strassen = match digest.get(..12) {
            Some(short) => format!("{executor} ({short})"),
            None if !digest.is_empty() => format!("{executor} ({digest})"),
            None => executor.to_owned(),
        };
        output::say(ctx, &format!("{name} runs Engine (cozy) {}{build}, executor {strassen}, mode {mode}", s.node.version));
    }
}

fn up_to_date(ctx: &Context, m: &Machine, s: &MachineStatus) -> Result<ExitCode, Error> {
    let executor = if s.node.executor_backend.is_empty() { "strassen" } else { s.node.executor_backend.as_str() };
    if ctx.json {
        let mut doc = serde_json::json!({
            "machine": m.name,
            "changed": false,
            "engine": s.node.version,
            "executor": executor,
            "mode": s.node.mode,
        });
        if !s.node.executor_sha256.is_empty() {
            doc["executor_sha256"] = serde_json::Value::String(s.node.executor_sha256.clone());
        }
        output::json(&doc);
    } else {
        output::say(ctx, &format!(
            "{} runs Engine (cozy) {}, executor {executor}: the Hub's target, nothing to update",
            m.name, s.node.version
        ));
    }
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activate_request_updates_when_behind_and_skips_when_current() {
        for status in [
            MachineStatus {
                node: calcifer::NodeStatus {
                    version: "0.28.0".into(),
                    executor_backend: "strassen".into(),
                    ..Default::default()
                },
                ..Default::default()
            },
            MachineStatus {
                node: calcifer::NodeStatus {
                    version: "0.28.0".into(),
                    ..Default::default()
                },
                ..Default::default()
            },
        ] {
            let req = activate_request("0.29.0", Some(&status)).unwrap();
            assert_eq!(req.engine, Some(Component::Version("0.29.0".into())));
        }

        let current = MachineStatus {
            node: calcifer::NodeStatus {
                version: "0.29.0".into(),
                executor_backend: "strassen".into(),
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(activate_request("0.29.0", Some(&current)).is_none());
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

        // Standalone `cozy-runtime` is explicitly refused (runtime ships inside `cozy` via --engine).
        let runtime = dir.path().join("cozy-runtime");
        std::fs::write(&runtime, b"bin").unwrap();
        assert_eq!(
            classify_strassen_arg(runtime.to_str().unwrap()).unwrap_err().code,
            "standalone_runtime_retired"
        );

        // Single allowed sidecar binary & bundle.
        let llama = dir.path().join("cozy-llama");
        std::fs::write(&llama, b"bin").unwrap();
        assert_eq!(
            classify_strassen_arg(llama.to_str().unwrap()).unwrap(),
            StrassenArg::File(llama.clone())
        );
        let bundle = dir.path().join("strassen-bundle.tar.gz");
        std::fs::write(&bundle, b"tar").unwrap();
        assert_eq!(
            classify_strassen_arg(bundle.to_str().unwrap()).unwrap(),
            StrassenArg::File(bundle)
        );

        // Exact per-SM CUDA sidecars are accepted as dev single-file hot-swaps (`cr-404`,
        // gated on `dev = true` by `require_dev_path` in `strassen_component`).
        let sidecar = dir.path().join("libstrassen_kernels_sm89.so");
        std::fs::write(&sidecar, b"so").unwrap();
        assert_eq!(
            classify_strassen_arg(sidecar.to_str().unwrap()).unwrap(),
            StrassenArg::File(sidecar.clone())
        );
        let win_sidecar = dir.path().join("strassen_kernels_sm120.dll");
        std::fs::write(&win_sidecar, b"dll").unwrap();
        assert_eq!(
            classify_strassen_arg(win_sidecar.to_str().unwrap()).unwrap(),
            StrassenArg::File(win_sidecar)
        );
        // Unrecognized or non-exact CUDA sidecar filenames remain explicitly refused.
        for bad_name in [
            "libstrassen_kernels_sm99.so",
            "libstrassen_kernels_sm89.dylib",
            "strassen_kernels_evil.so",
        ] {
            let bad_sidecar = dir.path().join(bad_name);
            std::fs::write(&bad_sidecar, b"bad").unwrap();
            assert_eq!(
                classify_strassen_arg(bad_sidecar.to_str().unwrap()).unwrap_err().code,
                "strassen_sidecar_protected",
                "expected refusal for {bad_name}"
            );
        }

        // Pre-built artifact directory.
        assert_eq!(
            classify_strassen_arg(dir.path().to_str().unwrap()).unwrap(),
            StrassenArg::ArtifactDir(dir.path().to_path_buf())
        );

        // Cargo workspace checkout (builds cozy-llama sidecar).
        let ws = tempfile::tempdir().unwrap();
        std::fs::write(ws.path().join("Cargo.toml"), b"[workspace]\n").unwrap();
        std::fs::create_dir_all(ws.path().join("crates/llm")).unwrap();
        std::fs::write(ws.path().join("crates/llm/Cargo.toml"), b"[package]\n").unwrap();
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

    #[test]
    fn dev_source_request_supports_source_and_remote_build_targeting() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_str().unwrap();

        assert_eq!(
            resolve_source_request(None, false, false, None, None, None, None).unwrap(),
            None
        );
        assert_eq!(
            resolve_source_request(None, false, true, None, None, None, None)
                .unwrap_err()
                .code,
            "build_source_required"
        );
        assert_eq!(
            resolve_source_request(Some(root), false, false, None, None, None, None).unwrap(),
            Some(SourceRequest {
                root: dir.path().to_path_buf(),
                engine: true,
                strassen: true,
            })
        );
        assert_eq!(
            resolve_source_request(Some(root), false, false, None, Some(root), None, None)
                .unwrap(),
            Some(SourceRequest {
                root: dir.path().to_path_buf(),
                engine: false,
                strassen: true,
            })
        );
        assert_eq!(
            resolve_source_request(Some(root), false, false, Some(root), None, None, None)
                .unwrap(),
            Some(SourceRequest {
                root: dir.path().to_path_buf(),
                engine: true,
                strassen: false,
            })
        );
        assert_eq!(
            resolve_source_request(None, true, false, None, Some(root), None, None).unwrap(),
            Some(SourceRequest {
                root: dir.path().to_path_buf(),
                engine: false,
                strassen: true,
            })
        );
        assert_eq!(
            resolve_source_request(
                Some(root),
                false,
                false,
                Some("0.29.0"),
                None,
                None,
                None
            )
            .unwrap_err()
            .code,
            "build_source_invalid"
        );
        assert_eq!(
            resolve_source_request(
                Some(root),
                false,
                false,
                None,
                None,
                Some(8 << 30),
                None
            )
            .unwrap_err()
            .code,
            "build_source_invalid"
        );
    }
}
