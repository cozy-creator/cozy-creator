//! `POST /v1/machines/{name}/update`: a machine's native Engine (`cozy` binary), Strassen runtime
//! binaries/bundle (`--strassen`), and machine settings (`--gpu-memory-limit`, `--mode`).
use std::{path::Path, sync::Arc};

use axum::{
    Json,
    body::Bytes,
    extract::{Path as UrlPath, State},
    http::StatusCode,
};
use api::{
    calcifer::{self as wire, Component, DevBuild, Machine, MachineKind, MachineStatus, MachineUpdate, On, Run, StagedInput, Status, SubmitRun, Updating},
    error::{Error, Kind},
    machine as v1,
};
use serde_json::Value;

use crate::{
    api::{Api, IdempotencyKey, Refusal, parse},
    machines::{Machines, internal},
    rentals::hub_refusal,
    store::{RunJournal, RunRow},
};

/// The release this cozy is, or a dev build was built from (`0.25.0`, the RC's `0.26.0-dev`): what a release can fetch.
pub(crate) fn this_release() -> &'static str {
    ::api::VERSION.split('+').next().unwrap_or(::api::VERSION)
}

/// Whether this cozy is a dev build (the RC's `0.26.0-dev+g…`, a release's `+dev.g…`): no release of it to fetch.
pub(crate) fn dev_build() -> bool {
    ::api::prerelease::dev(::api::VERSION)
}

/// Whether this cozy is the open RC's dev version (`0.26.0-dev+g…`, cl-976): a minor no release or worker image is on yet.
pub(crate) fn rc_version() -> bool {
    this_release().contains('-')
}

/// This very `cozy`, held as a file an update stages (`--engine <path>`): what a machine of this computer's platform runs to be on
/// this build when it has no release to fetch.
async fn this_build() -> Result<DevBuild, Error> {
    let unreadable = |e: std::io::Error| Error::new(Kind::Unavailable, "cozy_unreadable", format!("Cozy couldn't read its own program file: {e}."));
    let exe = platform::exe::running().map_err(crate::cozy::updated)?;
    let digest = tokio::task::spawn_blocking(move || crate::runs::files::hold(&std::fs::read(&exe).map_err(unreadable)?))
        .await
        .map_err(|e| Error::internal("cozy_unreadable", e.to_string()))??;
    Ok(DevBuild { sha256: digest, name: "cozy".into(), version: Some(::api::VERSION.into()) })
}

/// Whether releases `a` and `b` share a major and minor.
pub(crate) fn same_minor(a: &str, b: &str) -> bool {
    let minor = |release: &str| {
        let mut parts = release.trim_start_matches('v').split(['.', '+', '-']);
        (parts.next().unwrap_or_default().to_owned(), parts.next().unwrap_or_default().to_owned())
    };
    minor(a) == minor(b)
}

/// Whether release `machine` is of an older major or minor than `own`: a machine moves up for work, never down.
fn older_minor(machine: &str, own: &str) -> bool {
    let minor = |release: &str| -> Option<(u64, u64)> {
        let mut parts = release.trim_start_matches('v').split(['.', '+', '-']);
        Some((parts.next()?.parse().ok()?, parts.next()?.parse().ok()?))
    };
    match (minor(machine), minor(own)) {
        (Some(machine), Some(own)) => machine < own,
        _ => true,
    }
}

/// Picks the software components to update on a flagless `cozy machine update`
/// given the Hub's `GET /v1/software` target and the machine's current status.
///
/// Strassen is co-updated only alongside a `cozy` update (`cozy_moves`), so an independent
/// Strassen patch never causes repeated no-op re-updates while `status.node.version` already
/// matches `target.cozy` (explicit `--strassen <tag>` handles standalone Strassen hot-swaps).
fn hub_update_components(
    target: &api::hub::types::Software,
    status: &MachineStatus,
    placed_cozy: bool,
) -> Vec<(&'static str, Component)> {
    let moves = |running: &str, wanted: &str| {
        running != wanted && (target.pinned || newer(wanted, running))
    };
    let mut asked = Vec::new();
    let cozy = target.cozy.trim();
    let cozy_moves = !cozy.is_empty() && moves(&status.node.version, cozy);
    if cozy_moves && !placed_cozy {
        asked.push(("engine", Component::Version(cozy.to_owned())));
    }
    let strassen = target.strassen.trim();
    if cozy_moves && !strassen.is_empty() {
        let tag = if platform::release::strassen_tag_valid(strassen) {
            strassen.to_owned()
        } else {
            format!("strassen-v{}", strassen.trim_start_matches('v'))
        };
        if platform::release::strassen_tag_valid(&tag) {
            asked.push(("strassen", Component::Version(tag)));
        }
    }
    asked
}

impl Machines {
    /// Whether `e` from [`Machines::current`] means no release could be reached.
    pub(crate) fn unpublished(e: &Error) -> bool {
        e.code == "release_unreachable"
    }

    /// What work for `name` waits for first (cl-1069): work goes to a machine of any version. One on
    /// an older minor that this computer may move (`local`, or a rental it ordered, not held by hand,
    /// with no work going) moves up to this release first, once per boot. A dev home's rental that
    /// booted on a non-RC Engine (`!on_rc`) moves onto the open RC before admitting its first job.
    pub(crate) async fn current(self: &Arc<Self>, name: &str) -> Result<Option<Run>, Error> {
        if self.booting_for_rc(name) {
            return Err(Error::new(Kind::Unavailable, "machine_booting", format!("waiting for {name} to start")));
        }
        let frame = match self.frame(name) {
            Some(frame) => frame,
            None => {
                let (_, link) = self.linked(name)?;
                link.status().await.map_err(|e| Error::new(Kind::Unavailable, "machine_unreachable", format!("Cozy couldn't reach {name}: {e}.")))?
            }
        };
        let own = this_release();
        let held = self.held_by_hand(name).is_some();
        if !held && self.follows(name).is_some() && !crate::rc::on_rc(&frame.node.version) {
            return Ok(self.bootstrap_rc(name, &frame).await);
        }
        if same_minor(&frame.node.version, own) || rc_version() {
            return Ok(self.rc_moving(name));
        }
        if !older_minor(&frame.node.version, own) {
            return Ok(None);
        }
        let row = self.named(name)?;
        let others = row.as_ref().is_some_and(|row| row.kind == MachineKind::Peer || !self.ordered_here(row));
        if others || held {
            return Ok(None);
        }
        let id = row.as_ref().and_then(|row| row.rental_id.clone()).unwrap_or_else(|| name.to_owned());
        let key = format!("minor-{id}-{}-{own}", frame.boot_id);
        let as_is = |why: String| {
            tracing::warn!(machine = name, "work goes to it as it is, on cozy {}: {why}", frame.node.version);
            Ok(None)
        };
        if let Some(row) = self.store().keyed(&key).map_err(internal)? {
            let run = self.calcifer.record(&row).map_err(|e| Refusal::from(e).0)?;
            return match run.status {
                Status::Completed => Ok(None),
                Status::Failed | Status::Canceled => {
                    let why = run.reason.as_ref().map_or_else(|| "it did not finish".to_owned(), |reason| reason.message.clone());
                    as_is(format!("its update to cozy {own} failed: {why}"))
                }
                _ => Ok(Some(run)),
            };
        }
        let working = self.calcifer.each_store(|store| store.working(name)).map_err(internal)?.into_iter().sum::<u32>() > 0;
        if working || self.others_on(&frame) > 0 {
            return Ok(None);
        }
        let m = self.show(name).await?;
        let engine = match placed(self, &m).await {
            Some(installed) => Component::Version(installed),
            None if !dev_build() => Component::Version(own.into()),
            None if m.status.as_ref().is_some_and(|status| status.node.platform == format!("{}/{}", std::env::consts::OS, std::env::consts::ARCH)) => {
                Component::File(this_build().await?)
            }
            None => return as_is("this cozy is a dev build of another platform, with no release to fetch".into()),
        };
        let ask = MachineUpdate { engine: Some(engine), ..Default::default() };
        match self.update(&key, name, ask).await {
            Ok((updating, _)) => Ok(updating.run),
            Err(e) => as_is(format!("its update to cozy {own} was refused: {}", e.message)),
        }
    }

    /// Starts the update `ask` of the machine `text` names under `key`: the same key again answers
    /// the run it made.
    pub(crate) async fn update(self: &Arc<Self>, key: &str, text: &str, ask: MachineUpdate) -> Result<(Updating, bool), Error> {
        crate::private_io::context(None, self.update_independent(key, text, ask)).await
    }

    async fn update_independent(self: &Arc<Self>, key: &str, text: &str, ask: MachineUpdate) -> Result<(Updating, bool), Error> {
        wire::local_usable(text)?;
        if let Some(row) = self.store().keyed(key).map_err(internal)? {
            let run = self.calcifer.record(&row).map_err(|e| Refusal::from(e).0)?;
            let machine = self.show(row.machine.as_deref().unwrap_or(text)).await?;
            return Ok((Updating { machine, run: Some(run), target: row.target }, false));
        }
        let m = self.show(text).await?;
        let mut asked = vec![];
        for (member, component) in [
            ("engine", ask.engine),
            ("strassen", ask.strassen),
        ] {
            if let Some(component) = component {
                asked.push((member, component));
            }
        }
        let hub = match m.hub.as_str() {
            "" => self.hubs.default_origin(),
            hub => hub.to_owned(),
        };
        let flagless = asked.is_empty() && ask.gpu_memory_limit.is_none() && ask.mode.is_none();
        // The cozy `cozy update` installed here and `local` has not moved to yet: it goes with the
        // update, unless another `cozy` is named.
        let mut placed = placed(self, &m).await;
        if let Some(version) = &placed {
            asked.retain(|(member, c)| !(*member == "engine" && matches!(c, Component::Version(v) if v.trim_start_matches('v') == version)));
            if asked.iter().any(|(member, _)| *member == "engine") {
                placed = None;
            }
        }
        if flagless {
            let Some(status) = &m.status else {
                return Err(Error::new(Kind::Unavailable, "machine_unanswered", format!("{} hasn't reported what software it runs yet.", m.name))
                    .next(format!("cozy machine show {}", m.name)));
            };
            let local = m.kind == MachineKind::Local;
            if self.dev && m.kind == MachineKind::Rental {
                let sums = self.rc.now().await?;
                for (member, version) in sums.behind(&status.node.platform, status.node.version.as_str(), local) {
                    asked.push((member, Component::Version(version)));
                }
            } else {
                let target = match self.hubs.anonymous(&hub)?.get_software().await {
                    Ok(software) => {
                        crate::hub::held::keep_software(self.hubs.home(), &hub, &software);
                        software
                    }
                    Err(e) => {
                        let refused = hub_refusal(&hub, e);
                        match crate::hub::held::software(self.hubs.home(), &hub).filter(|_| refused.transient()) {
                            Some(kept) => kept,
                            None => return Err(refused),
                        }
                    }
                };
                asked.extend(hub_update_components(&target, status, placed.is_some()));
            }
        }
        let settings = ask.gpu_memory_limit.is_some() || ask.mode.is_some();
        if asked.is_empty() && placed.is_none() && !settings {
            if let Some(None) = crate::rc::hold_of(key, "", flagless) {
                self.set_hold(&m.name, None);
            }
            return Ok((Updating { machine: m, run: None, target: String::new() }, true));
        }
        let platform = m.status.as_ref().map(|s| s.node.platform.clone()).unwrap_or_default();
        let hub_target = if flagless { " (Hub)" } else { "" };
        let (mut payload, mut inputs, mut staged, mut named) = (serde_json::Map::new(), vec![], vec![], vec![]);
        if asked.iter().any(|(_, c)| matches!(c, Component::Source(_))) {
            m.require_remote_build()?;
            if !self.dev {
                return Err(Error::new(Kind::Validation, "dev_rental_required", "remote builds require dev mode and a rental running a development engine"));
            }
            let (target, source) = match asked.as_slice() {
                [("engine", Component::Source(source))] if !settings => (v1::DevTarget::Engine, source),
                [("strassen", Component::Source(source))] if !settings => (v1::DevTarget::Strassen, source),
                [("engine", Component::Source(a)), ("strassen", Component::Source(b))] if a == b && !settings => (v1::DevTarget::Both, a),
                _ => return Err(Error::new(Kind::Validation, "build_source_invalid", "use one source checkout without other settings")),
            };
            if source.name != v1::DEV_SOURCE || source.version.is_some() {
                return Err(Error::new(Kind::Validation, "build_source_invalid", "expected a Cozy source archive"));
            }
            let (_, input, _) = measured(source.clone())?;
            if input.length == 0 || input.length > v1::DEV_SOURCE_LIMIT {
                return Err(Error::new(Kind::Validation, "build_source_invalid", "expected a source archive of up to 64 MiB"));
            }
            let label = if target == v1::DevTarget::Strassen { "strassen" } else { "engine" };
            named.push(format!("{label} remote build {target:?} (dev)"));
            payload.insert("source".into(), serde_json::json!(target));
            inputs.push(v1::InputFile {
                field: "source".into(), digest: input.digest.to_string(), length: input.length,
                media_type: "application/zip".into(), order: 0,
            });
            staged.push(input);
            asked.clear();
        }
        for (member, component) in asked {
            let (path, built) = match component {
                Component::Version(tag) if member == "strassen" => {
                    if !platform::release::strassen_tag_valid(&tag) {
                        return Err(Error::new(
                            Kind::Validation,
                            "component_refused",
                            format!("{tag:?} isn't a Strassen release tag (expected strassen-v* or strassen-rc-*)."),
                        ));
                    }
                    named.push(format!("strassen {tag}"));
                    payload.insert("strassen".into(), tag.into());
                    continue;
                }
                Component::Version(version) if api::prerelease::dev(&version) => {
                    let version = release(&version)?;
                    let sums = self.rc.now().await?;
                    let same = |build: &api::prerelease::Build| build.version == version || build.version.split_once('+').is_some_and(|(public, _)| public == version);
                    let Some((build, url)) = sums.build(member, &platform).filter(|(build, _)| same(build)) else {
                        let has = sums.build(member, &platform).map_or_else(|| format!("no build of it for {platform}"), |(build, _)| build.version);
                        return Err(Error::new(Kind::NotFound, "rc_build_absent", format!("{member} {version} isn't the open RC's build. rc-{} has {has}.", sums.rc))
                            .remedy("Leave out the version to move it to the open RC's builds.")
                            .next(format!("cozy machine update {}", m.name)));
                    };
                    named.push(format!("{member} {version} (RC)"));
                    (crate::rc::held_cozy(&sums.rc, &build, &url).await?, "RC")
                }
                Component::Version(version) => {
                    let version = release(&version)?;
                    named.push(format!("{member} {version}{hub_target}"));
                    payload.insert(member.into(), version.into());
                    continue;
                }
                Component::File(build) => (build, "dev"),
                Component::Source(_) => unreachable!("handled before binary updates"),
            };
            let (file, input, version) = measured(path)?;
            if built == "dev" {
                named.push(format!("{member} {} (dev)", version.as_deref().unwrap_or(&file)));
            }
            inputs.push(v1::InputFile {
                field: member.into(),
                digest: input.digest.to_string(),
                length: input.length,
                media_type: match member {
                    "strassen" if file.ends_with(".tar.gz") || file.ends_with(".tgz") => "application/gzip",
                    "strassen" if file.ends_with(".zip") => "application/zip",
                    _ => "application/octet-stream",
                }
                .into(),
                order: 0,
            });
            payload.insert(member.into(), match member {
                "engine" => version.unwrap_or_else(|| "dev".into()),
                _ => file,
            }.into());
            staged.push(input);
        }
        if let Some(version) = placed {
            named.push(format!("cozy {version} (installed)"));
            payload.insert("cozy".into(), version.into());
        }
        if let Some(limit) = ask.gpu_memory_limit {
            named.push(match limit {
                0 => "no GPU memory limit".into(),
                bytes => format!("a GPU memory limit of {}", crate::bytes(bytes as f64)),
            });
            payload.insert("gpu_memory_limit".into(), limit.into());
        }
        if let Some(mode) = ask.mode {
            named.push(format!("mode {}", mode.name()));
            payload.insert("mode".into(), mode.name().into());
        }
        let target = named.join(", ");
        if crate::rc::calcifers(key) && self.held_by_hand(&m.name).is_some() {
            return Err(Error::new(Kind::Conflict, "machine_held", format!("{} was held by hand meanwhile; it stays as it is", m.name)));
        }
        let submit = SubmitRun {
            project: None,
            agreed: None,
            stays: vec![],
            placed: false,
            on: On::Machine(m.name.clone()),
            hub,
            kind: wire::Kind::Update,
            target: target.clone(),
            spec: v1::RunSpec {
                kind: v1::RunKind::Update,
                payload: Some(v1::Json::parse(Value::Object(payload).to_string()).expect("JSON")),
                inputs,
                ..Default::default()
            },
            inputs: staged,
            held: vec![],
            out: None,
            warnings: vec![],
        };
        let was = self.hold_for(&m.name, key, &target, flagless);
        let submitted = match self.calcifer.submit(key, submit, crate::store::Task::Update).await {
            Ok(submitted) => submitted,
            Err(e) => {
                if let Some(was) = was {
                    self.set_hold(&m.name, was.as_deref());
                }
                return Err(Refusal::from(e).0);
            }
        };
        let updating = Updating { machine: m, run: Some(submitted.run), target };
        Ok((updating, !submitted.replay))
    }

    /// An update run's outcome as it settles: one that succeeded while its machine does not run
    /// what it asked for fails `update_unapplied`.
    pub(crate) async fn verified(self: &Arc<Self>, row: &RunRow, mut outcome: v1::Outcome) -> v1::Outcome {
        if let (Some(name), Some(reason)) = (row.machine.as_deref(), outcome.reason.as_mut()) {
            reason.message = reason.message.replace("<machine>", name);
            if reason.next.is_empty() {
                reason.next = commands(&reason.message);
            }
            if reason.code == "does_not_fit" && reason.next.is_empty() {
                reason.next.push(format!("cozy run {} … --on new", row.target));
            }
            for next in &mut reason.next {
                *next = next.replace("<machine>", name);
            }
            reason.next.dedup();
            reason.next.truncate(2);
        }
        let Some(name) = row.machine.as_deref().filter(|_| row.kind == wire::Kind::Update && outcome.status == "succeeded") else {
            return outcome;
        };
        let mut want = wanted(&row.spec);
        let result = outcome.result.as_ref().and_then(|result| serde_json::from_str::<Value>(result.get()).ok());
        let to = result.as_ref().map(|result| result["to"].clone());
        let payload = row.spec.payload.as_ref().and_then(|p| serde_json::from_str::<Value>(p.get()).ok()).unwrap_or_default();
        let source = serde_json::from_value::<v1::DevTarget>(payload["source"].clone()).ok();
        let digest = |sha: &str| sha.len() == 64 && sha.bytes().all(|b| b.is_ascii_hexdigit());
        if let Some(target) = source {
            let receipt = result.as_ref().map(|r| &r["build"]);
            let expected = |key: &str| receipt.and_then(|p| p[key].as_str()).unwrap_or_default();
            let source_sha256 = expected("source_sha256");
            if !digest(source_sha256)
                || !matches!(&row.spec.inputs[..], [input] if input.field == "source" && input.digest.strip_prefix("sha256:") == Some(source_sha256))
                || (target != v1::DevTarget::Strassen && !digest(expected("engine_sha256")))
                || (target != v1::DevTarget::Engine && !digest(expected("executor_sha256")))
            {
                outcome.status = "failed".into();
                outcome.reason = Some(v1::Reason {
                    code: "update_unapplied".into(),
                    message: format!("{name} did not return a build receipt for the submitted source and products"),
                    origin: "machine".into(), ..Default::default()
                });
                return outcome;
            }
            want.push(("remote_build", true.into()));
            if target != v1::DevTarget::Strassen {
                want.push(("dev", true.into()));
                want.push(("engine_sha256", expected("engine_sha256").into()));
            }
            if target != v1::DevTarget::Engine {
                want.push(("executor_sha256", expected("executor_sha256").into()));
            }
        } else if !payload["strassen"].is_null() {
            // A sidecar swap commits its bundle digest in the terminal update receipt. Since
            // cl-1359 the executor is embedded in cozy: its live SHA stays the engine SHA,
            // and waiting for it to equal the bundle SHA would hold every later run forever.
            let bundle = to.as_ref().and_then(|to| to["strassen_sha256"].as_str());
            let applied = bundle.or_else(|| to.as_ref().and_then(|to| to["executor_sha256"].as_str()));
            let staged = want.iter().find(|(field, _)| *field == "executor_sha256").and_then(|(_, value)| value.as_str());
            let Some(sha) = applied.filter(|sha| digest(sha) && staged.is_none_or(|expected| expected == *sha)) else {
                outcome.status = "failed".into();
                outcome.reason = Some(v1::Reason {
                    code: "update_unapplied".into(),
                    message: format!("{name} did not return a valid Strassen digest matching the requested update"),
                    origin: "machine".into(), ..Default::default()
                });
                return outcome;
            };
            if bundle.is_some() {
                // The staged digest has been checked above. Keep engine, mode and source
                // verification independent, including on combined engine + sidecar updates.
                want.retain(|(field, _)| *field != "executor_sha256");
                if want.is_empty() && payload["gpu_memory_limit"].is_null() {
                    return outcome;
                }
            } else if staged.is_none() {
                // Older receipts identify a standalone executor. Verify it against live status.
                want.push(("executor_sha256", Value::from(sha)));
            }
        }
        let m = match Box::pin(self.came_back(name, &want)).await {
            Ok(machine) => machine,
            Err(error) if source.is_some() || want.iter().any(|(field, _)| *field == "mode") => {
                outcome.status = "failed".into();
                outcome.reason = Some(v1::Reason {
                    code: "update_unapplied".into(),
                    message: format!("{name} updated, but Cozy couldn't verify its status: {error}"),
                    origin: "machine".into(), detail: String::new(), next: Vec::new(),
                });
                return outcome;
            }
            Err(_) => return outcome,
        };
        let status = m.status.clone().unwrap_or_default();
        if m.unreachable.is_none() && runs(&status, &want) {
            return outcome;
        }
        let left = to.map(|to| {
            let mut left = status.clone();
            left.node.version = to["cozy"].as_str().unwrap_or_default().into();
            if let Some(sha) = to["executor_sha256"].as_str() {
                left.node.executor_sha256 = sha.into();
            }
            left
        });
        let named: Vec<_> = want.iter().filter(|(field, _)| *field != "dev").cloned().collect();
        if source.is_none() && !want.iter().any(|(field, _)| *field == "mode")
            && left.is_some_and(|left| m.unreachable.is_some() && runs(&left, &named))
        {
            return outcome;
        }
        let log = self.logs(name, wire::MachineLog::Engine, 1000, None).await.unwrap_or_default();
        let log = String::from_utf8_lossy(&log);
        let line = m.unreachable.clone().or_else(|| log.lines().rfind(|l| l.contains(row.id.as_str())).map(str::to_owned));
        outcome.status = "failed".into();
        outcome.reason = Some(v1::Reason {
            code: "update_unapplied".into(),
            message: unapplied(&m, &status, &want, line.as_deref()),
            origin: "machine".into(),
            ..Default::default()
        });
        outcome
    }
}

impl Machines {
    /// Wait for `name` to come back after the restart an update ends with (cl-1375: re-based on
    /// machine watch frames, never a magic 180 s `BACK` timeout while a rental restarts over 3–6 min).
    async fn came_back(self: &Arc<Self>, name: &str, want: &[(&str, Value)]) -> Result<Machine, Error> {
        let mut changes = self.calcifer.machine_watch(name);
        loop {
            let read = self.show(name).await;
            let back = read.as_ref().is_ok_and(|m| m.unreachable.is_none() && runs(&m.status.clone().unwrap_or_default(), want));
            if back || read.is_err() {
                return read;
            }
            match tokio::time::timeout(std::time::Duration::from_secs(5), changes.changed()).await {
                Ok(Err(_)) => return self.show(name).await,
                Ok(Ok(())) | Err(_) => {}
            }
        }
    }
}

/// `POST /v1/machines/{name}/update`: 202 with the update run, 200 when the key had made it or the
/// machine runs its Hub's target already.
pub(crate) async fn update(
    State(api): State<Arc<Api>>,
    UrlPath(name): UrlPath<String>,
    IdempotencyKey(key): IdempotencyKey,
    body: Bytes,
) -> Result<(StatusCode, Json<Updating>), Refusal> {
    let ask: MachineUpdate = parse(&body)?;
    let (updating, fresh) = api.machines.update(&key, &name, ask).await.map_err(Refusal)?;
    let status = match fresh && updating.run.is_some() {
        true => StatusCode::ACCEPTED,
        false => StatusCode::OK,
    };
    Ok((status, Json(updating)))
}

async fn placed(machines: &Machines, m: &Machine) -> Option<String> {
    let running = m.status.as_ref().filter(|_| m.kind == MachineKind::Local)?.node.version.clone();
    installed(machines).await.filter(|version| *version != running)
}

/// The release this computer's installed `cozy` says it is: what `local` runs (xs-195).
pub(crate) async fn installed(machines: &Machines) -> Option<String> {
    let binary = machines.home.launcher()?;
    tokio::task::spawn_blocking(move || said_by(&binary)).await.ok()?
}

type Stamp = (std::path::PathBuf, u64, std::time::SystemTime);
static SAID: std::sync::Mutex<Option<(Stamp, String)>> = std::sync::Mutex::new(None);

fn stamp(binary: &Path) -> Option<Stamp> {
    let meta = std::fs::metadata(binary).ok()?;
    Some((binary.to_owned(), meta.len(), meta.modified().ok()?))
}

fn said_by(binary: &Path) -> Option<String> {
    let at = stamp(binary)?;
    if let Some((_, said)) = SAID.lock().expect("said lock").as_ref().filter(|(was, _)| *was == at) {
        return Some(said.clone());
    }
    let said = says(binary)?;
    *SAID.lock().expect("said lock") = Some((at, said.clone()));
    Some(said)
}

fn says(binary: &Path) -> Option<String> {
    let out = std::process::Command::new(binary).arg("--version").stdin(std::process::Stdio::null()).output().ok()?;
    let said = String::from_utf8_lossy(&out.stdout);
    let version = said.trim().strip_prefix("cozy ")?;
    (out.status.success() && !version.is_empty()).then(|| version.to_owned())
}

/// A release named for a component: `0.29.0`, or `v0.29.0`.
fn release(text: &str) -> Result<String, Error> {
    let version = text.trim_start_matches('v');
    match !version.is_empty() && version.bytes().all(|c| c.is_ascii_alphanumeric() || b".-+".contains(&c)) {
        true => Ok(version.to_owned()),
        false => Err(Error::new(Kind::Validation, "component_refused", format!("{text:?} isn't a release version."))),
    }
}

/// A held dev build (`cozy` binary or Strassen binary/bundle): its file name, what the run stages, and its version.
fn measured(build: DevBuild) -> Result<(String, StagedInput, Option<String>), Error> {
    let refused = |why: String| Error::new(Kind::Validation, "component_refused", why);
    let DevBuild { sha256, name, version } = build;
    let Some(path) = crate::runs::files::held(&sha256) else {
        return Err(Error::new(Kind::NotFound, "file_not_held", format!("Cozy doesn't have the file {name} ({sha256}).")).remedy(format!("Upload it first (PUT /v1/files/{sha256}).")));
    };
    let length = std::fs::metadata(&path).map_err(|e| refused(format!("{name}: {e}")))?.len();
    Ok((name, StagedInput { path, digest: sha256, length }, version))
}

/// What a machine that carried out update `spec` reports: its `cozy` release, Strassen digest, and mode.
pub(crate) fn wanted(spec: &v1::RunSpec) -> Vec<(&'static str, Value)> {
    let payload: Value = spec.payload.as_ref().and_then(|p| serde_json::from_str(p.0.get()).ok()).unwrap_or_default();
    let mut want = vec![];
    let dev = spec.inputs.iter().any(|input| input.field == "engine");
    for member in ["engine", "cozy"] {
        match payload[member].as_str() {
            Some("dev") if dev => want.push(("dev", true.into())),
            Some(version) => want.push(("version", version.into())),
            None => {}
        }
    }
    if let Some(strassen_input) = spec.inputs.iter().find(|input| input.field == "strassen") {
        let hex = strassen_input
            .digest
            .strip_prefix("sha256:")
            .unwrap_or(&strassen_input.digest);
        if !hex.is_empty() {
            want.push(("executor_sha256", Value::from(hex)));
        }
    }
    if let Some(mode) = payload["mode"].as_str() {
        want.push(("mode", mode.into()));
    }
    want
}

fn runs(status: &MachineStatus, want: &[(&str, Value)]) -> bool {
    let json = serde_json::to_value(status).unwrap_or_default();
    want.iter().all(|(field, value)| match (*field, value.as_bool()) {
        ("remote_build", Some(want_remote)) => {
            status.node.has_capability(v1::node_cap::REMOTE_BUILD) == want_remote
        }
        _ => json[*field] == *value,
    })
}

fn unapplied(m: &Machine, s: &MachineStatus, want: &[(&str, Value)], line: Option<&str>) -> String {
    let asked: Vec<String> = (want.iter())
        .map(|(field, value)| match (*field, value.as_str()) {
            ("version", Some(version)) => format!("cozy {version}"),
            ("executor_sha256", Some(sha)) => format!("strassen {}", sha.get(..12).unwrap_or(sha)),
            (field, Some(version)) => format!("{field} {version}"),
            _ => "dev build".into(),
        })
        .collect();
    let build = if s.node.dev { "dev build" } else { "release" };
    let message = format!(
        "{}'s update finished, but it still runs cozy {} ({build} {}) and mode {}, not the requested {}",
        m.name,
        s.node.version,
        s.node.commit.get(..12).unwrap_or(&s.node.commit),
        if s.node.mode.is_empty() { "unknown" } else { &s.node.mode },
        asked.join(", ")
    );
    match line {
        Some(line) => format!("{message}: {}", line.trim()),
        None => message,
    }
}

fn commands(message: &str) -> Vec<String> {
    let exact = |said: &&str| said.starts_with("cozy ") && *said != "cozy run" && !said.contains(['<', '…', '{']);
    message.split('`').skip(1).step_by(2).filter(exact).map(str::to_owned).collect()
}

fn newer(a: &str, b: &str) -> bool {
    let read = |v: &str| {
        let core = v.split('+').next().unwrap_or(v);
        let (numbers, pre) = core.split_once('-').map_or((core, None), |(numbers, pre)| (numbers, Some(pre)));
        let numbers: Vec<u64> = numbers.split('.').map(|part| part.parse().unwrap_or(0)).collect();
        (numbers, pre.is_none())
    };
    read(a) > read(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wanted_reads_engine_and_cozy_versions() {
        let spec = v1::RunSpec {
            kind: v1::RunKind::Update,
            payload: Some(v1::Json::parse(r#"{"engine":"0.2.0"}"#).unwrap()),
            ..Default::default()
        };
        assert_eq!(wanted(&spec), vec![("version", Value::from("0.2.0"))]);
    }

    #[test]
    fn wanted_and_runs_verify_strassen_sha256() {
        let digest = "a".repeat(64);
        let spec = v1::RunSpec {
            kind: v1::RunKind::Update,
            payload: Some(v1::Json::parse(r#"{"strassen":"cozy-runtime"}"#).unwrap()),
            inputs: vec![v1::InputFile {
                field: "strassen".into(),
                digest: format!("sha256:{digest}"),
                length: 1234,
                media_type: "application/octet-stream".into(),
                order: 0,
            }],
            ..Default::default()
        };
        let want = wanted(&spec);
        assert_eq!(want, vec![("executor_sha256", Value::from(digest.clone()))]);

        let mut status = MachineStatus::default();
        assert!(!runs(&status, &want));
        status.node.executor_sha256 = digest;
        assert!(runs(&status, &want));
    }

    #[test]
    fn hub_update_components_checks_cozy_and_strassen_skew() {
        let mut status = MachineStatus::default();
        status.node.version = "0.1.0".into();

        // Up-to-date on cozy -> empty even if strassen has an independent patch (prevents loop;
        // standalone Strassen hot-swaps use explicit `--strassen <tag>`).
        let same = api::hub::types::Software {
            protocol_version: 1,
            cozy: "0.1.0".into(),
            strassen: "strassen-v0.1.0".into(),
            ..Default::default()
        };
        assert!(hub_update_components(&same, &status, false).is_empty());

        let strassen_patch_only = api::hub::types::Software {
            cozy: "0.1.0".into(),
            strassen: "strassen-v0.1.1".into(),
            ..Default::default()
        };
        assert!(hub_update_components(&strassen_patch_only, &status, false).is_empty());

        // When cozy advances, strassen co-updates (including bare semver normalization and RC tags);
        // placed cozy skips engine while still co-updating strassen.
        let both = api::hub::types::Software {
            cozy: "0.2.0".into(),
            strassen: "0.2.0".into(),
            ..Default::default()
        };
        assert_eq!(
            hub_update_components(&both, &status, false),
            vec![
                ("engine", Component::Version("0.2.0".into())),
                ("strassen", Component::Version("strassen-v0.2.0".into())),
            ]
        );
        assert_eq!(
            hub_update_components(&both, &status, true),
            vec![("strassen", Component::Version("strassen-v0.2.0".into()))]
        );

        let with_rc_tag = api::hub::types::Software {
            cozy: "0.2.0".into(),
            strassen: "strassen-rc-0.2.0".into(),
            ..Default::default()
        };
        assert_eq!(
            hub_update_components(&with_rc_tag, &status, false),
            vec![
                ("engine", Component::Version("0.2.0".into())),
                ("strassen", Component::Version("strassen-rc-0.2.0".into())),
            ]
        );

        // Older unpinned target is skipped; pinned target downgrades both.
        status.node.version = "0.2.0".into();
        let older_unpinned = api::hub::types::Software {
            cozy: "0.1.0".into(),
            strassen: "strassen-v0.1.0".into(),
            pinned: false,
            ..Default::default()
        };
        assert!(hub_update_components(&older_unpinned, &status, false).is_empty());

        let older_pinned = api::hub::types::Software {
            pinned: true,
            ..older_unpinned
        };
        assert_eq!(
            hub_update_components(&older_pinned, &status, false),
            vec![
                ("engine", Component::Version("0.1.0".into())),
                ("strassen", Component::Version("strassen-v0.1.0".into())),
            ]
        );
    }
}
