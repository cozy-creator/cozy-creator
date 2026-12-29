//! `POST /v1/machines/{name}/update`: a machine's native Engine (`cozy` binary), Strassen runtime
//! binaries/bundle (`--strassen`), and machine settings (`--gpu-memory-limit`, `--mode`).
use std::{path::Path, sync::Arc, time::Instant};

use axum::{
    Extension, Json,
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
    api::{Api, IdempotencyKey, MutationLease, Refusal, parse},
    machines::{Machines, internal},
    rentals::hub_refusal,
    store::{RunJournal, RunRow},
};

/// Whether this cozy is a dev build (the RC's `0.26.0-dev+g…`, a release's `+dev.g…`): no release of it to fetch.
pub(crate) fn dev_build() -> bool {
    ::api::prerelease::dev(::api::VERSION)
}

/// Whether this cozy is the open RC's dev version (`0.26.0-dev+g…`, cl-976): a minor no release or worker image is on yet.
pub(crate) fn rc_version() -> bool {
    ::api::RELEASE.contains('-')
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
    let minor = |release: &str| -> Option<semver::Version> {
        let mut parts = release.trim_start_matches('v').split(['.', '+', '-']);
        Some(semver::Version::new(parts.next()?.parse().ok()?, parts.next()?.parse().ok()?, 0))
    };
    match (minor(machine), minor(own)) {
        (Some(machine), Some(own)) => ::api::prerelease::order(&machine, &own).is_lt(),
        _ => true,
    }
}

/// Picks the software components to update on a flagless `cozy machine update` given the Hub's
/// `GET /v1/software` target and the machine's current status: the `cozy` binary, which carries
/// the Strassen runtime (sidecars follow its compiled-in kernel pins).
fn hub_update_components(
    target: &api::hub::types::Software,
    status: &MachineStatus,
    placed_cozy: bool,
) -> Vec<(&'static str, Component)> {
    let cozy = target.cozy.trim();
    let moves = !cozy.is_empty()
        && status.node.version != cozy
        && (target.pinned || newer(cozy, &status.node.version));
    if moves && !placed_cozy {
        vec![("engine", Component::Version(cozy.to_owned()))]
    } else {
        Vec::new()
    }
}

/// `pod runs Cozy 0.29.0, and this computer 0.30.0`: their builds too, where both are one release.
fn both_versions(name: &str, version: &str) -> String {
    let release = version.split('+').next().unwrap_or(version);
    let (there, here) = if release == ::api::RELEASE { (version, ::api::VERSION) } else { (release, ::api::RELEASE) };
    format!("{name} runs Cozy {there}, and this computer {here}")
}

/// What work for a machine waits for ([`Machines::current`]).
pub(crate) enum Before {
    Nothing,
    Update(Run),
    /// Nothing, though it's on an older minor: what the run says about it.
    AsItIs(String),
}

impl Before {
    pub(crate) fn update(self) -> Option<Run> {
        match self {
            Self::Update(run) => Some(run),
            Self::Nothing | Self::AsItIs(_) => None,
        }
    }

    pub(crate) fn as_it_is(name: &str, version: &str, why: &str) -> Self {
        if !older_minor(version, ::api::RELEASE) {
            return Self::Nothing;
        }
        let why = why.trim_end_matches('.');
        let versions = both_versions(name, version);
        Self::AsItIs(format!("{versions}: {why}. If the run fails, update it with `cozy machine update {name}`."))
    }
}

/// Adds to the `reason` machine `name` refused a request of built-in `package` for, where its Cozy `version` isn't this one: a machine
/// runs its own built-in, which may not have the function or take a field this computer's does (cl-1615). `peer`: someone else's computer,
/// which only they update, so its command isn't quoted: a quoted one is for this computer ([`commands`]).
pub(crate) fn other_version(package: &str, name: &str, version: &str, peer: bool, reason: &mut wire::Reason) {
    let said = match reason.code.as_str() {
        _ if version == ::api::VERSION => return,
        "invalid_request" | "invalid_entrypoint" => reason.message.trim_end_matches('.').to_owned(),
        // It asked the Hub, which has no built-in.
        "package_absent" | "release_absent" => {
            reason.next.clear();
            format!("{name} found no {} to run", ::api::names::shown(package))
        }
        _ => return,
    };
    let is = match (::api::update::newer(version, ::api::VERSION), ::api::update::newer(::api::VERSION, version)) {
        (true, _) => "newer",
        (_, true) => "older",
        _ => "of another build",
    };
    let (remedy, next) = match (is, peer) {
        ("newer", _) => ("Update this computer with `cozy update`".to_owned(), Some("cozy update".to_owned())),
        (_, true) => (format!("Run cozy update on {name}"), None),
        (_, false) => (format!("Update it with `cozy machine update {name}`"), Some(format!("cozy machine update {name}"))),
    };
    reason.message = format!("{said}. {}. Its built-ins are {is}, which may be why. {remedy}.", both_versions(name, version));
    if let Some(next) = next {
        reason.next.truncate(1);
        reason.next.push(next);
    }
}

/// The updates of one machine's software that a person asked.
#[derive(Default)]
pub(crate) struct ByHand {
    /// Held while one is recorded.
    pub(crate) turn: tokio::sync::Mutex<()>,
    /// When the last one was asked, and its key: one asked before it that is ready later isn't done.
    last: tokio::sync::watch::Sender<Option<(Instant, String)>>,
}

impl Machines {
    /// Whether `e` from [`Machines::current`] means no release could be reached.
    pub(crate) fn unpublished(e: &Error) -> bool {
        e.code == "release_unreachable"
    }

    /// What work for `name` waits for first (cl-1069): work goes to a machine of any version. One on
    /// an older minor that this computer may move (`local`, or a rental it ordered, not held by hand,
    /// with no work going) moves up to this release first, once per boot; if it can't, the run says so. A dev home's rental that
    /// booted on a non-RC Engine (`!on_rc`) moves onto the open RC before admitting its first job.
    pub(crate) async fn current(self: &Arc<Self>, name: &str) -> Result<Before, Error> {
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
        let own = ::api::RELEASE;
        let held = self.held_by_hand(name).is_some();
        if !held && self.follows(name).is_some() && !crate::rc::on_rc(&frame.node.version) {
            return Ok(self.bootstrap_rc(name, &frame).await);
        }
        if same_minor(&frame.node.version, own) || rc_version() || crate::rc::on_rc(&frame.node.version) {
            return Ok(self.rc_moving(name).map_or(Before::Nothing, Before::Update));
        }
        if !older_minor(&frame.node.version, own) {
            return Ok(Before::Nothing);
        }
        if held {
            return Ok(Before::Nothing);
        }
        self.to_minor(name, &frame, own, !dev_build()).await
    }

    /// `current`, of a machine on an older minor than this cozy's, `own`, which is `released`: there's a release of it to fetch.
    pub(crate) async fn to_minor(self: &Arc<Self>, name: &str, frame: &v1::StatusFrame, own: &str, released: bool) -> Result<Before, Error> {
        let row = self.named(name)?;
        if row.as_ref().is_some_and(|row| row.kind == MachineKind::Peer || !self.ordered_here(row)) {
            return Ok(Before::Nothing);
        }
        let id = row.as_ref().and_then(|row| row.rental_id.clone()).unwrap_or_else(|| name.to_owned());
        let key = format!("minor-{id}-{}-{own}", frame.boot_id);
        let as_is = |why: String| {
            tracing::warn!(machine = name, "work goes to it as it is, on cozy {}: {why}", frame.node.version);
            Ok(Before::as_it_is(name, &frame.node.version, &why))
        };
        if let Some(row) = self.store().keyed(&key).map_err(internal)? {
            let run = self.calcifer.record(&row).map_err(|e| Refusal::from(e).0)?;
            return match run.status {
                Status::Completed => Ok(Before::Nothing),
                Status::Failed | Status::Canceled => {
                    let why = run.reason.as_ref().map_or_else(|| "it did not finish".to_owned(), |reason| reason.message.clone());
                    as_is(format!("its update failed: {why}"))
                }
                _ => Ok(Before::Update(run)),
            };
        }
        let working = self.calcifer.each_store(|store| store.working(name)).map_err(internal)?.into_iter().sum::<u32>() > 0;
        if working || self.others_on(frame) > 0 {
            return as_is("it has other work, so its update waits".into());
        }
        let m = self.show(name).await?;
        let engine = match placed(self, &m).await {
            Some(installed) => Component::Version(installed),
            None if released => Component::Version(own.into()),
            None if m.status.as_ref().is_some_and(|status| status.node.platform == format!("{}/{}", std::env::consts::OS, std::env::consts::ARCH)) => {
                Component::File(this_build().await?)
            }
            None => return as_is("this cozy is a dev build of another platform, with no release to fetch".into()),
        };
        let ask = MachineUpdate { engine: Some(engine), ..Default::default() };
        match self.update(&key, name, ask).await {
            Ok((updating, _)) => Ok(updating.run.map_or(Before::Nothing, Before::Update)),
            Err(e) => as_is(format!("its update was refused: {}", e.message)),
        }
    }

    /// Starts the update `ask` of the machine `text` names under `key`: the same key again answers
    /// the run it made.
    pub(crate) async fn update(self: &Arc<Self>, key: &str, text: &str, ask: MachineUpdate) -> Result<(Updating, bool), Error> {
        crate::private_io::context(None, self.update_independent(Instant::now(), key, text, ask)).await
    }

    pub(crate) fn hand(&self, name: &str) -> Arc<ByHand> {
        crate::machines::lock(&self.by_hand).entry(name.to_owned()).or_default().clone()
    }

    pub(crate) async fn update_independent(self: &Arc<Self>, at: Instant, key: &str, text: &str, ask: MachineUpdate) -> Result<(Updating, bool), Error> {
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
        let by_hand = !crate::rc::calcifers(key) && (flagless || !asked.is_empty());
        let hand = self.hand(&m.name);
        let later = |last: &Option<(Instant, String)>| last.as_ref().is_some_and(|(last, by)| *last > at && by != key);
        let superseded = || Error::new(Kind::Conflict, "update_superseded", format!("{} got a later update meanwhile, so this one wasn't done.", m.name));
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
                let _turn = hand.turn.lock().await;
                if later(&hand.last.borrow()) {
                    return Err(superseded());
                }
                self.set_hold(&m.name, None);
                hand.last.send_replace(Some((at, key.to_owned())));
            }
            return Ok((Updating { machine: m, run: None, target: String::new() }, true));
        }
        let platform = m.status.as_ref().map(|s| s.node.platform.clone()).unwrap_or_default();
        let hub_target = if flagless { " (Hub)" } else { "" };
        let (mut payload, mut inputs, mut staged, mut named) = (serde_json::Map::new(), vec![], vec![], vec![]);
        let mut fetched = false;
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
                    return Err(Error::new(
                        Kind::Validation,
                        "component_refused",
                        format!("Strassen release tags ({tag:?}) are no longer published; pass a local sidecar file, bundle or artifact dir."),
                    ));
                }
                Component::Version(version) if api::prerelease::dev(&version) => {
                    let version = release(&version)?;
                    let sums = self.rc.now().await?;
                    let same = |build: &api::prerelease::Build| build.version == version || build.version.split_once('+').is_some_and(|(public, _)| public == version);
                    let Some((build, url)) = sums.build(member, &platform).filter(|(build, _)| same(build)) else {
                        let has = sums.build(member, &platform).map_or_else(|| format!("no build of it for {platform}"), |(build, _)| build.version);
                        return Err(Error::new(Kind::NotFound, "rc_build_absent", format!("{member} {version} isn't the open RC's build. rc-{} has {has}.", sums.rc))
                            .remedy("Name that build, or leave out the version to let it follow the RC.")
                            .next(format!("cozy machine update {}", m.name)));
                    };
                    named.push(format!("{member} {version} (RC)"));
                    // It fetches the build itself, over its own line (cr-571).
                    if m.status.as_ref().is_some_and(|status| crate::rc::fetches(&status.node)) {
                        payload.insert(member.into(), build.version.into());
                        fetched = true;
                        continue;
                    }
                    let mut last = hand.last.subscribe();
                    tokio::select! {
                        biased;
                        _ = async { last.wait_for(later).await.map(drop) }, if by_hand => return Err(superseded()),
                        held = crate::rc::held_cozy(&sums.rc, &build, &url) => (held?, "RC"),
                    }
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
        // Said to the machine as well, whose own start would move it on. A file says it by itself.
        if fetched && crate::rc::hold_of(key, &target, flagless).is_some_and(|hold| hold.is_some()) {
            payload.insert("by_hand".into(), true.into());
        }
        if crate::rc::calcifers(key) && self.held_by_hand(&m.name).is_some() {
            return Err(Error::new(Kind::Conflict, "machine_held", format!("{} was held by hand meanwhile; it stays as it is", m.name)));
        }
        let submit = SubmitRun {
            project: None,
            agreed: None,
            stays: vec![],
            placed: false,
            prompt: Default::default(), goes: None,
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
        let turn = if by_hand { Some(hand.turn.lock().await) } else { None };
        if turn.is_some() && later(&hand.last.borrow()) {
            return Err(superseded());
        }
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
        if turn.is_some() {
            hand.last.send_replace(Some((at, key.to_owned())));
        }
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
                reason.next.push(format!("cozy run {} … --on new:<card>", row.target));
                reason.next.push("cozy machine rent".into());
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
                    ..Default::default()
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
/// machine runs its Hub's target already. A build is fetched before the run is recorded, so all of it is Calcifer's work, which
/// goes on when the caller leaves (cl-1611).
pub(crate) async fn update(
    State(api): State<Arc<Api>>,
    UrlPath(name): UrlPath<String>,
    IdempotencyKey(key): IdempotencyKey,
    Extension(lease): Extension<MutationLease>,
    body: Bytes,
) -> Result<(StatusCode, Json<Updating>), Refusal> {
    let ask: MachineUpdate = parse(&body)?;
    let (answer, answered) = tokio::sync::oneshot::channel();
    tokio::spawn(async move {
        let _lease = lease;
        if let Err(Err(unheard)) = answer.send(api.machines.update(&key, &name, ask).await) {
            tracing::warn!(machine = name, code = unheard.code, "an update failed after its caller left: {}", unheard.message);
        }
    });
    let stopped = |_| Err(Error::new(Kind::Internal, "update_stopped", "The update stopped unexpectedly."));
    let (updating, fresh) = answered.await.unwrap_or_else(stopped).map_err(Refusal)?;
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
        let mut numbers = numbers.split('.').map(|part| part.parse().unwrap_or(0));
        let mut next = || numbers.next().unwrap_or(0);
        (semver::Version::new(next(), next(), next()), pre.is_none())
    };
    let (a, b) = (read(a), read(b));
    ::api::prerelease::order(&a.0, &b.0).then(a.1.cmp(&b.1)).is_gt()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// cl-1611: an update whose caller left before its run was recorded never happened.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_update_goes_on_when_its_caller_leaves() {
        let dir = tempfile::tempdir().unwrap();
        let home = platform::paths::Home::under(dir.path());
        home.open().unwrap();
        let mut cfg = ::api::config::Config::default();
        cfg.machine.root = Some(dir.path().join("machine-root"));
        cfg.machine.store = Some(dir.path().join("tensorfs-store"));
        cfg.machine.visible_devices = Some(String::new());
        let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
        let machines = Machines::start(calcifer.clone(), home, dir.path(), &cfg);
        let api = Api::new(calcifer.clone(), machines.clone(), "update-test");

        let held = machines.local.starting.lock().await;
        let lease: MutationLease = Arc::new((Arc::new(tokio::sync::RwLock::new(false)).read_owned().await, None));
        let ask = Bytes::from_static(br#"{"gpu_memory_limit":0}"#);
        let caller = tokio::spawn(update(State(api), UrlPath("local".into()), IdempotencyKey("left".into()), Extension(lease), ask));
        while machines.local.start.lock().unwrap().is_none() {
            tokio::task::yield_now().await;
        }
        caller.abort();
        assert!(caller.await.unwrap_err().is_cancelled());
        assert!(machines.store().keyed("left").unwrap().is_none());
        drop(held);
        let recorded = async {
            while machines.store().keyed("left").unwrap().is_none() {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        };
        tokio::time::timeout(std::time::Duration::from_secs(30), recorded).await.expect("the update ended with its caller");
        machines.close();
        calcifer.close();
    }

    #[test]
    fn a_refusal_by_another_cozy_names_both_versions() {
        // The commands offered are the reason's, else the message's own (`Machines::verified`).
        let said = |version: &str, peer: bool, code: &str| {
            let mut reason = wire::Reason { code: code.into(), message: "It has no field called shine.".into(), ..Default::default() };
            other_version("_/flux.3-klein", "pod", version, peer, &mut reason);
            let next = if reason.next.is_empty() { commands(&reason.message) } else { reason.next };
            (reason.message, next)
        };
        let (own, build) = (::api::RELEASE, format!("{}+gabc", ::api::RELEASE));
        for (version, peer, versions, is, remedy, next) in [
            ("0.29.0+gabc", false, format!("0.29.0, and this computer {own}"), "older", "Update it with `cozy machine update pod`", Some("cozy machine update pod")),
            ("0.29.0+gabc", true, format!("0.29.0, and this computer {own}"), "older", "Run cozy update on pod", None),
            ("99.0.0", true, format!("99.0.0, and this computer {own}"), "newer", "Update this computer with `cozy update`", Some("cozy update")),
            (build.as_str(), false, format!("{build}, and this computer {}", ::api::VERSION), "of another build", "Update it with `cozy machine update pod`", Some("cozy machine update pod")),
        ] {
            let message = format!("It has no field called shine. pod runs Cozy {versions}. Its built-ins are {is}, which may be why. {remedy}.");
            assert_eq!(said(version, peer, "invalid_request"), (message, next.map(str::to_owned).into_iter().collect::<Vec<_>>()));
        }
        let (message, next) = said("0.29.0", true, "release_absent");
        assert!(message.starts_with("pod found no flux.3-klein to run. pod runs Cozy 0.29.0, and this computer ") && next.is_empty(), "{message} {next:?}");
        for (version, code) in [(::api::VERSION, "invalid_request"), ("0.29.0", "cuda_out_of_memory")] {
            assert_eq!(said(version, false, code), ("It has no field called shine.".to_owned(), vec![]));
        }
    }

    #[test]
    fn what_came_before_the_first_release_is_older() {
        for (machine, own, older) in [
            ("0.30.0-rc.768+g61fd24f7", "0.1.0", true), ("0.29.0", "0.1.0-rc.1", true), ("0.29.0", "0.30.0", true), ("0.1.0", "0.2.0", true),
            ("0.1.0", "0.30.0-rc.768+g61fd24f7", false), ("0.1.0", "0.1.1", false), ("0.2.0", "0.1.0", false),
        ] {
            assert_eq!(older_minor(machine, own), older, "{machine} for {own}");
        }
    }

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
    fn hub_update_components_moves_cozy_only_forward_unless_pinned() {
        let mut status = MachineStatus::default();
        status.node.version = "0.1.0".into();

        let same = api::hub::types::Software { protocol_version: 1, cozy: "0.1.0".into(), ..Default::default() };
        assert!(hub_update_components(&same, &status, false).is_empty());

        let ahead = api::hub::types::Software { cozy: "0.2.0".into(), ..Default::default() };
        assert_eq!(hub_update_components(&ahead, &status, false), vec![("engine", Component::Version("0.2.0".into()))]);
        // A `cozy` already placed by `cozy update` goes with the update instead.
        assert!(hub_update_components(&ahead, &status, true).is_empty());

        // What came before the first release goes on to it, and it never goes back to that.
        for before in ["0.29.0", "0.30.0-rc.555+gf0ed759c"] {
            status.node.version = before.into();
            assert_eq!(hub_update_components(&same, &status, false), vec![("engine", Component::Version("0.1.0".into()))], "{before}");
            status.node.version = "0.1.0".into();
            let target = api::hub::types::Software { cozy: before.into(), ..Default::default() };
            assert!(hub_update_components(&target, &status, false).is_empty(), "{before}");
        }

        // Older unpinned target is skipped; a pinned one downgrades.
        status.node.version = "0.2.0".into();
        let older_unpinned = api::hub::types::Software { cozy: "0.1.0".into(), pinned: false, ..Default::default() };
        assert!(hub_update_components(&older_unpinned, &status, false).is_empty());
        let older_pinned = api::hub::types::Software { pinned: true, ..older_unpinned };
        assert_eq!(hub_update_components(&older_pinned, &status, false), vec![("engine", Component::Version("0.1.0".into()))]);
    }
}
