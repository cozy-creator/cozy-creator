//! A dev home's rentals run the open RC (cl-922; `dev = true`, crates/cli/DEV.md): its newest CI
//! builds of the `cozy` binary on the rolling prerelease `rc-<x.y.z>` of `cozy-creator`. A freshly
//! booted rental on a non-RC Engine (`!on_rc`) moves onto the open RC before admitting its first
//! job. Once on the RC, it advances to newer RC commits after each use, only while it
//! is idle: no work queued for it, being sent or going there (cl-1201); never just to stay current
//! while idle, which it ends (cl-1203). Legacy Python `cozy-runtime` / `tensorfs` wheel tracking
//! is retired (`PR-CUTOVER-1`).
use std::{
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use api::{
    calcifer::{DevBuild, MachineKind, MachineState, MachineUpdate, RcFollow, Run, Status},
    error::{Error, Kind},
    ids::Digest,
    machine as v1,
    prerelease::{self, Build},
};
use sha2::{Digest as _, Sha256};
use tracing::{info, warn};

use crate::{machines::Machines, store::RunJournal, update::Before};

/// How long a read of the RC's prereleases stands.
const FRESH: Duration = Duration::from_secs(60);
/// How often, while one is up, the rentals are looked over besides when one becomes ready: GitHub says nothing when the RC
/// moves.
const EVERY: Duration = Duration::from_secs(30);
/// The key every idle move to the RC is made under: `rc-<rental>-<boot>-<versions>`, `~<n>` after one that yielded (`Machines::move_key`).
pub(crate) const MOVE: &str = "rc-";
/// The key a freshly booted non-RC rental's initial bootstrap move to the RC is made under: `boot-rc-<rental>-<boot>`.
/// Unlike [`MOVE`], this key is NOT yielded when work arrives so a rental booting from a stale stock image upgrades
/// onto the open RC before accepting its first job.
pub(crate) const BOOT_MOVE: &str = "boot-rc-";
/// The reason code of a move to the RC that work sent to its machine ended before it was sent (cl-1201).
pub(crate) const YIELDED: &str = "yielded";

/// Whether a machine's `cozy` (`version`) is a build of the open RC: it moved to the RC's builds before.
pub(crate) fn on_rc(version: &str) -> bool {
    prerelease::dev(version) && crate::update::same_minor(version, &open())
}

/// The open RC: the minor after this cozy's release (`0.25.0` → `0.26.0`), or a dev version's own (`0.26.0-dev` → `0.26.0`,
/// cl-976); RCs are minor bumps.
pub(crate) fn open() -> String {
    let release = ::api::RELEASE;
    let mut parts = release.split(['.', '-']);
    let major = parts.next().unwrap_or("0");
    let minor: u64 = parts.next().and_then(|minor| minor.parse().ok()).unwrap_or(0);
    format!("{major}.{}.0", minor + u64::from(!release.contains('-')))
}

/// What the RC's prerelease names, as read (`cozy-creator` engine binary only).
pub(crate) struct Sums {
    pub rc: String,
    creator: String,
    /// It's the list before this one, there while CI replaces it.
    old: bool,
}

impl Sums {
    /// The RC's build of `member` (`engine`) for `platform`, and its URL.
    pub(crate) fn build(&self, member: &str, platform: &str) -> Option<(Build, String)> {
        if member != "engine" {
            return None;
        }
        let build = prerelease::rc_build(&self.creator, "cozy", platform)?;
        let url = format!("{}/{}", prerelease::rc("cozy-creator", &self.rc), build.file);
        Some((build, url))
    }

    /// Each member of the RC that a machine on `platform` running `cozy_version` moves onto, with the RC's version of it:
    /// never an older one than it runs, but for the release of the RC's own version. `local`'s cozy is the one installed here, never the RC's build of it.
    pub(crate) fn behind(&self, platform: &str, cozy_version: &str, local: bool) -> Vec<(&'static str, String)> {
        if local {
            return vec![];
        }
        let builds = prerelease::rc_builds(&self.creator, "cozy", platform);
        let moves = prerelease::moves_onto_rc(&builds, cozy_version, self.old);
        builds.into_iter().take(usize::from(moves)).map(|build| ("engine", build.version)).collect()
    }

    /// The RC's builds for `platform`, in words: `cozy 5e6f7a8b`; `local`'s, empty.
    fn said(&self, platform: &str, local: bool) -> String {
        if local {
            return String::new();
        }
        self.build("engine", platform)
            .map(|(build, _)| format!("cozy {}", prerelease::shown(&build.version)))
            .unwrap_or_default()
    }
}

/// The RC's prereleases, read at most once a [`FRESH`], and each rental's idle deadline when it last moved to them.
#[derive(Clone, Default)]
pub(crate) struct Rc(Arc<Read>, Arc<Mutex<std::collections::HashMap<String, i64>>>);

#[derive(Default)]
struct Read {
    read: tokio::sync::Mutex<Option<(Instant, Arc<Sums>)>>,
    last: Mutex<Option<Arc<Sums>>>,
}

impl Read {
    async fn now(&self) -> Result<Arc<Sums>, Error> {
        let mut read = self.read.lock().await;
        if let Some((_, sums)) = read.as_ref().filter(|(at, _)| at.elapsed() < FRESH) {
            return Ok(sums.clone());
        }
        let rc = open();
        let base = prerelease::rc("cozy-creator", &rc);
        let (creator, old) = verified_rc_sums(&base, &rc).await?;
        let sums = Arc::new(Sums { rc, creator, old });
        *read = Some((Instant::now(), sums.clone()));
        *self.last.lock().expect("rc lock") = Some(sums.clone());
        Ok(sums)
    }
}

impl Rc {
    /// What the RC's prereleases name now: as last read, read again behind the answer when older than [`FRESH`], one read at a time.
    pub(crate) async fn now(&self) -> Result<Arc<Sums>, Error> {
        let Some(last) = self.last() else { return self.0.now().await };
        let stale = match self.0.read.try_lock() {
            Ok(read) => read.as_ref().is_none_or(|(at, _)| at.elapsed() >= FRESH),
            Err(_) => false,
        };
        if stale {
            let read = self.0.clone();
            tokio::spawn(async move {
                if let Err(e) = read.now().await {
                    warn!("the open RC's builds: {}", e.message);
                }
            });
        }
        Ok(last)
    }

    /// What they named when last read, without reading them.
    pub(crate) fn last(&self) -> Option<Arc<Sums>> {
        self.0.last.lock().expect("rc lock").clone()
    }

    #[cfg(test)]
    pub(crate) async fn seed_for_test(&self, sums: Sums) {
        let sums = Arc::new(sums);
        *self.0.read.lock().await = Some((Instant::now(), sums.clone()));
        *self.0.last.lock().expect("rc lock") = Some(sums);
    }
}

fn client(read_silence: Duration) -> Result<reqwest::Client, Error> {
    let failed = |e: String| Error::new(Kind::Unavailable, "rc_unreadable", e);
    let builder = tensorfs::fetch::http(&[]).map_err(|e| failed(e.to_string()))?;
    // Category (a): per-read silence bound; resets on every received byte (cl-1375).
    builder
        .read_timeout(read_silence)
        .build()
        .map_err(|e| failed(e.to_string()))
}

/// Fetches a rolling RC prerelease's `SHA256SUMS` (falling back to `SHA256SUMS.old` while
/// `rc-dev.yaml` swaps the index) and verifies its Sigstore attestation bundle
/// (`SHA256SUMS.sigstore.jsonl`, falling back to `.old`) signed by `rc-dev.yaml` on
/// `refs/heads/rc/<rc>` (xs-248, CL-9). One with neither index yet names nothing. Says whether it's the old index.
async fn verified_rc_sums(base: &str, rc: &str) -> Result<(String, bool), Error> {
    let resolved = prerelease::fetch_verified_rc_sums(base, rc, |url| async move {
        let failed =
            |e: reqwest::Error| Error::new(Kind::Unavailable, "rc_unreadable", format!("{url}: {e}"));
        let answer = client(Duration::from_secs(30))?
            .get(&url)
            .send()
            .await
            .map_err(failed)?;
        if answer.status() == reqwest::StatusCode::NOT_FOUND {
            return Ok(None);
        }
        let body = answer
            .error_for_status()
            .map_err(failed)?
            .text()
            .await
            .map_err(failed)?;
        Ok(Some(body))
    })
    .await?;
    Ok(resolved.map(|read| (read.sums, read.index == prerelease::RC_SUMS_OLD)).unwrap_or_default())
}

/// `held_cozy` fetches one build at a time.
static FETCHING: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// The RC's `cozy` for a machine, held here to stage with its update: fetched once, one fetch at a time,
/// verified against its per-file Sigstore bundle (`<file>.sigstore.jsonl` signed by `rc-dev.yaml` on
/// `refs/heads/rc/<rc>` at the build's `+g<sha8>` commit) and held to its sha256 (xs-248).
pub(crate) async fn held_cozy(rc: &str, build: &Build, url: &str) -> Result<DevBuild, Error> {
    let refused = |why: String| Error::new(Kind::Unavailable, "rc_cozy_unfetched", format!("{url}: {why}"));
    let digest: Digest = format!("sha256:{}", build.sha256).parse().map_err(|e: &str| refused(e.into()))?;
    let held = DevBuild { sha256: digest, name: "cozy".into(), version: Some(build.version.clone()) };
    if crate::runs::files::held(&digest).is_some() {
        return Ok(held);
    }
    let _one = FETCHING.lock().await;
    if crate::runs::files::held(&digest).is_some() {
        return Ok(held);
    }
    let bundles_url = format!("{url}.sigstore.jsonl");
    let bundle_resp = client(Duration::from_secs(30))?
        .get(&bundles_url)
        .send()
        .await
        .map_err(|e| refused(format!("fetching {bundles_url}: {e}")))?;
    if bundle_resp.status() == reqwest::StatusCode::NOT_FOUND {
        return Err(Error::new(
            Kind::Validation,
            "unattested",
            format!("rolling RC build {} has no Sigstore bundle at {bundles_url}", build.file),
        ));
    }
    let bundles_text = bundle_resp
        .error_for_status()
        .map_err(|e| refused(format!("fetching {bundles_url}: {e}")))?
        .text()
        .await
        .map_err(|e| refused(format!("reading {bundles_url}: {e}")))?;
    prerelease::verify_rc_build(rc, build, &bundles_url, &bundles_text)?;
    let began = Instant::now();
    let answer = client(tensorfs::fetch::STALL)?.get(url).send().await.and_then(reqwest::Response::error_for_status);
    let bytes = answer.map_err(|e| refused(e.to_string()))?.bytes().await.map_err(|e| refused(e.to_string()))?;
    let found = hex::encode(Sha256::digest(&bytes));
    if found != build.sha256 {
        return Err(refused(format!("its sha256 is {found}, not the {} its SHA256SUMS names", build.sha256)));
    }
    let length = bytes.len();
    tokio::task::spawn_blocking(move || crate::runs::files::hold(&bytes))
        .await
        .map_err(|e| Error::internal("rc_cozy_unheld", e.to_string()))??;
    info!(version = build.version, ms = began.elapsed().as_millis() as u64, "fetched the open RC's cozy ({})", crate::bytes(length as f64));
    Ok(held)
}

/// Whether the machine fetches the RC's builds itself; an older one gets them from here.
pub(crate) fn fetches(node: &v1::NodeStatus) -> bool {
    node.has_capability(v1::node_cap::RC_BUILDS_V1)
}

/// The RC's `cozy` for the machine of `frame` held here (`held_cozy`), unless it fetches it itself or the RC builds none for it.
async fn rc_cozy(sums: &Sums, frame: &v1::StatusFrame) -> Result<(), Error> {
    match sums.build("engine", &frame.node.platform).filter(|_| !fetches(&frame.node)) {
        Some((build, url)) => held_cozy(&sums.rc, &build, &url).await.map(drop),
        None => Ok(()),
    }
}

/// Whether an update under `key` is one Calcifer made itself: to the RC (bootstrap or idle) or to this cozy's minor.
pub(crate) fn calcifers(key: &str) -> bool {
    [MOVE, BOOT_MOVE, "minor-"].iter().any(|prefix| key.starts_with(prefix))
}

/// Whether an update's named component is software (`engine ...`, `strassen ...`), not a mode or a GPU memory limit.
fn software(named: &str) -> bool {
    let installed = named.starts_with("cozy ") && named.ends_with(" (installed)");
    !installed && ["engine ", "cozy ", "strassen "].iter().any(|member| named.starts_with(member))
}

/// The hold an update under `key` named `target` gives its machine (`flagless`: nothing named): `Some(None)` lets it go, `Some(words)`
/// holds it on them. None leaves it as it is.
pub(crate) fn hold_of<'a>(key: &str, target: &'a str, flagless: bool) -> Option<Option<&'a str>> {
    if calcifers(key) {
        return None;
    }
    match (flagless, target.split(", ").any(software)) {
        (true, _) => Some(None),
        (false, true) => Some(Some(target)),
        (false, false) => None,
    }
}

/// The software a hold's words name, by member and version.
fn held_versions(words: &str) -> Vec<(&'static str, &str)> {
    fn named(item: &str) -> Option<(&'static str, &str)> {
        let mut parts = item.split(' ');
        let member = match parts.next()? {
            "engine" | "cozy" => "engine",
            _ => return None,
        };
        let version = parts.next()?;
        version.starts_with(|c: char| c.is_ascii_digit()).then_some((member, version))
    }
    words.split(", ").filter_map(named).collect()
}

/// Whether a machine reporting `running` runs `named`.
fn runs_named(running: &str, named: &str) -> bool {
    running == named || (!named.contains('+') && running.split('+').next() == Some(named))
}

impl Machines {
    /// The update by hand that holds `name` on its software, in its words: kept in the store across Calcifer's restarts (cl-952).
    pub(crate) fn held_by_hand(&self, name: &str) -> Option<String> {
        self.store().held(name).ok().flatten()
    }

    /// Holds `name` on `words`, or lets it go (none).
    pub(crate) fn set_hold(&self, name: &str, words: Option<&str>) {
        if let Err(e) = self.store().hold(name, words) {
            warn!(machine = name, "its hold: {e}");
        }
    }

    /// Gives `name` the hold its update under `key` named `target` asks (`hold_of`) before that update is sent, then cancels each update
    /// Calcifer asked of it itself that is yet to end (cl-1196).
    pub(crate) fn hold_for(&self, name: &str, key: &str, target: &str, flagless: bool) -> Option<Option<String>> {
        let words = hold_of(key, target, flagless)?;
        let was = self.held_by_hand(name);
        self.set_hold(name, words);
        let why = match words {
            Some(words) => format!("superseded by an update by hand to {words}"),
            None => "superseded by an update by hand".into(),
        };
        match self.calcifer.supersede(name, calcifers, &why) {
            Ok(ended) if !ended.is_empty() => info!(machine = name, "{why}: {} of Cozy's own updates canceled", ended.len()),
            Ok(_) => {}
            Err(e) => warn!(machine = name, "canceling Cozy's own updates: {e}"),
        }
        Some(was)
    }

    /// Whether update `id` of `name`, about to be sent, is one Calcifer asked itself while `name` is held by hand.
    pub(crate) fn superseded(&self, id: &api::ids::RunId, name: &str) -> bool {
        let Some(words) = self.held_by_hand(name) else { return false };
        if !self.store().key(id.as_str()).ok().flatten().is_some_and(|key| calcifers(&key)) {
            return false;
        }
        match self.calcifer.supersede(name, calcifers, &format!("superseded by an update by hand to {words}")) {
            Ok(ended) => ended.contains(id),
            Err(e) => {
                warn!(machine = name, "canceling Cozy's own update: {e}");
                false
            }
        }
    }

    /// What `name` runs (on `frame`) that its hold by hand names otherwise, while no update of it is going (cl-1196).
    pub(crate) fn unheld(&self, name: &str, frame: Option<&v1::StatusFrame>) -> Option<String> {
        let held = self.held_by_hand(name)?;
        let frame = frame?;
        if self.store().updating(name).unwrap_or(true) {
            return None;
        }
        let differs: Vec<String> = held_versions(&held)
            .into_iter()
            .filter_map(|(_, named)| {
                let running = &frame.node.version;
                match running.as_str() {
                    running if runs_named(running, named) => None,
                    "" => Some("no cozy".to_owned()),
                    running => Some(format!("cozy {}", prerelease::shown(running))),
                }
            })
            .collect();
        (!differs.is_empty()).then(|| differs.join(" · "))
    }

    /// Whether `name` follows the RC: a rental of this dev home that this computer ordered, up.
    pub(crate) fn follows(&self, name: &str) -> Option<crate::store::MachineRow> {
        let row = self.store().machine(name).ok()??;
        let rental = row.kind == MachineKind::Rental && row.state == MachineState::Ready && self.ordered_here(&row);
        (self.dev && rental).then_some(row)
    }

    /// Whether `name` is a rental that follows the RC and hasn't said it's ready (cl-1069).
    pub(crate) fn booting_for_rc(&self, name: &str) -> bool {
        self.follows(name).is_some_and(|row| row.kind == MachineKind::Rental)
            && self.held_by_hand(name).is_none()
            && self.frame(name).is_none_or(|frame| frame.node.phase == v1::NodePhase::Booting)
    }

    /// Moves a freshly booted dev-home rental running a non-RC Engine (`!on_rc(&frame.node.version)`)
    /// onto the open RC's `cozy` binary once per `boot_id` before admitting work.
    ///
    /// Unlike [`Self::follow_rc`] for pods already on the RC (`cl-1201`), this initial bootstrap
    /// move is not skipped when work is queued for the pod and is not yielded when work arrives
    /// (`BOOT_MOVE`). Always fails open on unreachable RC metadata, fetch failure, or a prior
    /// failed/canceled attempt on this `boot_id`, and the run says so.
    pub(crate) async fn bootstrap_rc(self: &Arc<Self>, name: &str, frame: &v1::StatusFrame) -> Before {
        let Some(row) = self.follows(name) else { return Before::Nothing };
        if self.held_by_hand(name).is_some() || on_rc(&frame.node.version) {
            return Before::Nothing;
        }
        let rental = row.rental_id.as_deref().unwrap_or(name);
        let key = format!("{BOOT_MOVE}{rental}-{}", frame.boot_id);
        let active_update = || -> Option<Run> {
            if let Ok(Some(existing)) = self.store().keyed(&key) {
                if let Ok(run) = self.calcifer.record(&existing) {
                    if matches!(run.status, Status::Queued | Status::InProgress) {
                        return Some(run);
                    }
                }
            }
            if let Ok(Some(existing)) = self.store().update_going(name) {
                let yieldable = existing.state == crate::store::State::Queued
                    && self.store().key(existing.id.as_str()).ok().flatten().is_some_and(|k| k.starts_with(MOVE));
                if !yieldable {
                    if let Ok(run) = self.calcifer.record(&existing) {
                        if matches!(run.status, Status::Queued | Status::InProgress) {
                            return Some(run);
                        }
                    }
                }
            }
            None
        };
        let as_is = |why: String| {
            // Re-check before failing open so a concurrent caller that hit a transient error or
            // conflict never bypasses an active bootstrap/update run created by a sibling caller.
            match active_update() {
                Some(run) => Before::Update(run),
                None => {
                    warn!(machine = name, "work goes to it as it is, on cozy {}: {why}", frame.node.version);
                    Before::as_it_is(name, &frame.node.version, &why)
                }
            }
        };
        match self.store().keyed(&key) {
            Ok(Some(existing)) => {
                let run = match self.calcifer.record(&existing) {
                    Ok(run) => run,
                    Err(e) => return as_is(format!("reading its update failed: {e}")),
                };
                return match run.status {
                    Status::Completed => Before::Nothing,
                    Status::Failed | Status::Canceled => {
                        let why = run.reason.as_ref().map_or_else(|| "it did not finish".to_owned(), |reason| reason.message.clone());
                        as_is(format!("its update failed: {why}"))
                    }
                    Status::Queued | Status::InProgress | Status::Unknown => Before::Update(run),
                };
            }
            Ok(None) => {}
            Err(e) => return as_is(format!("reading its update failed: {e}")),
        }
        // If another non-yieldable update is already active on this machine (or a yieldable `rc-`
        // move already transitioned past `Queued`), wait for it instead of stacking a second one.
        if let Ok(Some(existing)) = self.store().update_going(name) {
            let yieldable = existing.state == crate::store::State::Queued
                && self.store().key(existing.id.as_str()).ok().flatten().is_some_and(|k| k.starts_with(MOVE));
            if !(yieldable && self.calcifer.yield_moves(name)) {
                if let Ok(run) = self.calcifer.record(&existing) {
                    if matches!(run.status, Status::Queued | Status::InProgress) {
                        return Before::Update(run);
                    }
                }
            }
        }
        // Never disrupt work already sent/running on the machine; queued runs waiting for boot DO wait.
        let working = match self.calcifer.each_store(|store| store.working(name)) {
            Ok(counts) => counts.into_iter().sum::<u32>() > 0,
            Err(e) => return as_is(format!("checking whether work is running on it failed: {e}")),
        };
        if working || self.others_on(frame) > 0 {
            return Before::as_it_is(name, &frame.node.version, "it has other work, so its update waits");
        }
        let sums = match self.rc.now().await {
            Ok(sums) => sums,
            Err(e) => return as_is(format!("the open RC's builds couldn't be read: {}", e.message)),
        };
        let behind = sums.behind(&frame.node.platform, frame.node.version.as_str(), false);
        if sums.build("engine", &frame.node.platform).is_none() {
            let why = format!("the open RC {} has no build for {}", sums.rc, frame.node.platform);
            return Before::as_it_is(name, &frame.node.version, &why);
        }
        if behind.is_empty() {
            return Before::Nothing;
        }
        if let Err(e) = rc_cozy(&sums, frame).await {
            return as_is(format!("the open RC {} couldn't be fetched: {}", sums.rc, e.message));
        }
        if self.held_by_hand(name).is_some() {
            return Before::Nothing;
        }
        match self.update(&key, name, MachineUpdate::default()).await {
            Ok((updating, fresh)) => {
                let Some(run) = updating.run else { return Before::Nothing };
                self.rc.1.lock().expect("rc lock").insert(name.to_owned(), frame.idle_deadline_unix_ms);
                if fresh {
                    info!(machine = name, run = run.number, "bootstrapping to the open RC {}: {}", sums.rc, updating.target);
                }
                match run.status {
                    Status::Queued | Status::InProgress => Before::Update(run),
                    _ => Before::Nothing,
                }
            }
            Err(e) => as_is(format!("its update was refused: {}", e.message)),
        }
    }

    /// Moves `name` to the open RC's `cozy` binary when it follows the RC, is behind it, isn't held by hand and is idle (cl-1201).
    /// A freshly booted rental on a non-RC binary (`!on_rc`) uses [`Self::bootstrap_rc`] so its initial move is never yielded if
    /// work arrives before it is sent.
    pub(crate) async fn follow_rc(self: &Arc<Self>, name: &str) -> Option<Run> {
        let row = self.follows(name)?;
        let frame = self.frame(name).filter(|frame| frame.node.phase == v1::NodePhase::Ready && frame.update.is_none())?;
        if !on_rc(&frame.node.version) {
            return self.bootstrap_rc(name, &frame).await.update();
        }
        let idle = || {
            self.calcifer.busy(name).is_ok_and(|busy| busy == 0)
                && self.frame(name).is_none_or(|frame| self.others_on(&frame) == 0)
                && self.store().updating(name).is_ok_and(|updating| !updating)
                && self.held_by_hand(name).is_none()
        };
        if !idle() {
            return None;
        }
        let deadline = frame.idle_deadline_unix_ms;
        if on_rc(&frame.node.version) && self.rc.1.lock().expect("rc lock").get(name) == Some(&deadline) {
            return None;
        }
        let sums = self.rc.now().await.inspect_err(|e| warn!(machine = name, "the open RC's builds: {}", e.message)).ok()?;
        let behind = sums.behind(&frame.node.platform, frame.node.version.as_str(), false);
        if behind.is_empty() {
            return None;
        }
        if let Err(e) = rc_cozy(&sums, &frame).await {
            warn!(machine = name, "to the open RC {}: {}", sums.rc, e.message);
            return None;
        }
        if !idle() {
            return None;
        }
        let rental = row.rental_id.as_deref().unwrap_or(name);
        let wanted: Vec<&str> = behind.iter().map(|(_, version)| version.as_str()).collect();
        let key = self.move_key(&format!("{rental}-{}-{}", frame.boot_id, wanted.join("-")))?;
        match self.update(&key, name, MachineUpdate::default()).await {
            Ok((updating, fresh)) => {
                let run = updating.run?;
                self.rc.1.lock().expect("rc lock").insert(name.to_owned(), deadline);
                if fresh {
                    info!(machine = name, run = run.number, "to the open RC {}: {}", sums.rc, updating.target);
                }
                matches!(run.status, Status::Queued | Status::InProgress).then_some(run)
            }
            Err(e) => {
                warn!(machine = name, "to the open RC {}: {}", sums.rc, e.message);
                None
            }
        }
    }

    fn move_key(&self, base: &str) -> Option<String> {
        let store = self.store();
        for n in 1u32.. {
            let key = match n {
                1 => format!("{MOVE}{base}"),
                n => format!("{MOVE}{base}~{n}"),
            };
            match store.keyed(&key).ok()? {
                None => return Some(key),
                Some(row) if row.state != crate::store::State::Settled => return Some(key),
                Some(row) if row.reason.as_ref().is_some_and(|reason| reason.code == YIELDED) => continue,
                Some(_) => return None,
            }
        }
        None
    }

    /// The move to the open RC under way on `name`, for work sent there to wait for (cl-1201).
    /// Idle moves (`MOVE`) yield if not sent yet; initial non-RC bootstrap moves (`BOOT_MOVE`) never yield.
    pub(crate) fn rc_moving(&self, name: &str) -> Option<Run> {
        let row = self.store().moving(name).ok()??;
        let yieldable = row.state == crate::store::State::Queued
            && self.store().key(row.id.as_str()).ok().flatten().is_some_and(|key| key.starts_with(MOVE));
        if yieldable && self.calcifer.yield_moves(name) {
            return None;
        }
        self.calcifer.record(&row).ok()
    }

    /// Fetches here what a rental on its way will be moved to, once it says that it can't fetch it itself.
    fn rc_ahead(&self, frame: v1::StatusFrame) {
        let rc = self.rc.clone();
        self.spawn(async move {
            let ahead = async { rc_cozy(&*rc.now().await?, &frame).await };
            if let Err(e) = ahead.await {
                warn!(platform = frame.node.platform, "the open RC's cozy, ahead of a rental's boot: {}", e.message);
            }
        });
    }

    /// Looks over this dev home's rentals whenever one is ordered or becomes ready, and each [`EVERY`] while one is up.
    pub(crate) async fn follow_rcs(self: Arc<Self>) {
        loop {
            let took = crate::took::Took::new("follow_rcs");
            let up = match self.store().live_machines() {
                Ok(rows) => {
                    let mut up = false;
                    for row in &rows {
                        let frame = self.frame(&row.name);
                        let ready = frame.as_ref().is_some_and(|frame| frame.node.phase == v1::NodePhase::Ready);
                        match row.kind {
                            MachineKind::Rental if !self.ordered_here(row) => continue,
                            MachineKind::Rental if row.state == MachineState::Ready && ready => {
                                self.follow_rc(&row.name).await;
                            }
                            MachineKind::Rental => {
                                if let Some(frame) = frame.filter(|frame| !frame.node.platform.is_empty()) {
                                    self.rc_ahead(frame);
                                }
                            }
                            _ => continue,
                        }
                        up = true;
                    }
                    up
                }
                Err(_) => true,
            };
            drop(took);
            match up {
                true => tokio::select! {
                    () = tokio::time::sleep(EVERY) => {}
                    () = self.rc_ready.notified() => {}
                },
                false => self.rc_ready.notified().await,
            }
        }
    }

    /// How `name` stands to the RC, for `machine show` and the panel.
    pub(crate) fn rc_follow(&self, name: &str, frame: Option<&v1::StatusFrame>) -> Option<RcFollow> {
        let local = self.follows(name)?.kind == MachineKind::Local;
        let frame = frame?;
        let follow = |state: &str, detail: String| Some(RcFollow { rc: open(), state: state.into(), detail });
        if let Some(target) = self.held_by_hand(name) {
            let runs = self.unheld(name, Some(frame)).map_or_else(String::new, |runs| format!(", but it runs {runs}"));
            return follow("held", format!("held by hand on {target}{runs}; `cozy machine update {name}` lets it follow the RC again"));
        }
        let Some(sums) = self.rc.last() else {
            return follow("none", "its builds haven't been read yet".into());
        };
        let said = sums.said(&frame.node.platform, local);
        if said.is_empty() {
            return follow("none", format!("rc-{} holds no build for {}", sums.rc, frame.node.platform));
        }
        let behind = sums.behind(&frame.node.platform, frame.node.version.as_str(), local);
        let newest = sums.build("engine", &frame.node.platform).is_some_and(|(build, _)| build.version == frame.node.version.as_str());
        match behind.is_empty() {
            true if !local && !newest => follow("current", format!("runs a newer build than {said}")),
            true => follow("current", said),
            false if !on_rc(&frame.node.version) => follow("behind", format!("moves to {said} before work")),
            false => follow("behind", format!("moves to {said} once it has no work")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_sums() -> Sums {
        let sha = "a".repeat(64);
        Sums {
            rc: "0.29.0".into(),
            creator: format!("{sha}  cozy-0.29.0-dev+gdeadbeef-linux-x86_64\n"),
            old: false,
        }
    }

    #[test]
    fn sums_behind_tracks_only_cozy_engine_binary() {
        let sums = sample_sums();
        let behind = sums.behind("linux/x86_64", "0.29.0-dev+g00000000", false);
        assert_eq!(behind, vec![("engine", "0.29.0-dev+gdeadbeef".to_owned())]);

        let current = sums.behind("linux/x86_64", "0.29.0-dev+gdeadbeef", false);
        assert!(current.is_empty());

        // A machine that's newer stays (cl-1616).
        for newer in ["0.30.0-rc.2+g00000000", "0.30.0"] {
            assert!(sums.behind("linux/x86_64", newer, false).is_empty());
        }

        assert_eq!(sums.said("linux/x86_64", false), "cozy deadbeef");
        assert!(sums.build("runtime", "linux/x86_64").is_none());
        assert!(sums.build("tensorfs", "linux/x86_64").is_none());

        let local = sums.behind("linux/x86_64", "0.29.0-dev+g00000000", true);
        assert!(local.is_empty());
    }

    const RC_TEST_ROOT_ENV: &str = "COZY_RC_BOOT_GATE_TEST_ROOT";

    fn run_isolated_fixture(fixture: &str) {
        let root = tempfile::tempdir().unwrap();
        let home_dir = root.path().join("home");
        std::fs::create_dir_all(&home_dir).unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", fixture, "--nocapture"])
            .env(RC_TEST_ROOT_ENV, root.path())
            .env("HOME", &home_dir)
            .env("USERPROFILE", &home_dir)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "fixture {fixture} failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    async fn test_machines(
        root: &std::path::Path,
        subdir: &str,
        dev: bool,
    ) -> (Arc<crate::Calcifer>, Arc<Machines>, String) {
        let dir = root.join(subdir);
        let home = platform::paths::Home::under(&dir);
        home.open().unwrap();
        let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
        let config = api::config::Config {
            dev,
            hub_url: api::config::Origin::parse("http://127.0.0.1:9").unwrap(),
            ..Default::default()
        };
        let machines = Machines::start(calcifer.clone(), home, &dir, &config);
        machines.close();

        // Hold a tiny fake RC binary in the isolated test file store and seed `Sums` for `open()` so
        // tests exercise the real `current()` -> `bootstrap_rc()` / `follow_rc()` -> `update()`
        // path 100% offline.
        let fake_bin = b"fake-rc-cozy-binary-for-unit-test";
        let digest = crate::runs::files::hold(fake_bin).unwrap();
        let expected_home = platform::durable::canonical(&root.join("home")).unwrap();
        let stored_path = crate::runs::files::held(&digest)
            .expect("fake RC binary must be held in isolated store");
        assert!(
            platform::durable::canonical(&stored_path)
                .unwrap()
                .starts_with(&expected_home),
            "rc test fixture must isolate TensorFS store under tempdir (got {})",
            stored_path.display()
        );
        let digest_str = digest.to_string();
        let sha = digest_str.strip_prefix("sha256:").unwrap().to_owned();
        let rc_minor = open();
        let rc_version = format!("{rc_minor}-dev+gdeadbeef");
        machines
            .rc
            .seed_for_test(Sums {
                rc: rc_minor,
                creator: format!("{sha}  cozy-{rc_version}-linux-x86_64\n"),
                old: false,
            })
            .await;

        (calcifer, machines, rc_version)
    }

    fn insert_rental(machines: &Machines, name: &str, rental_id: &str, root: &std::path::Path) {
        machines
            .store()
            .put_machine(&crate::store::MachineRow {
                name: name.to_owned(),
                kind: MachineKind::Rental,
                trust: crate::store::Trust::Own,
                hub: machines.hubs.default_origin(),
                rental_id: Some(rental_id.to_owned()),
                endpoint: None,
                key: root.join(format!("{name}.key")),
                state: MachineState::Ready,
                served: true,
                reason: None,
                tier: None,
            })
            .unwrap();
    }

    fn ready_frame(version: &str, boot_id: &str, platform: &str) -> v1::StatusFrame {
        v1::StatusFrame {
            node: v1::NodeStatus {
                version: version.to_owned(),
                platform: platform.to_owned(),
                phase: v1::NodePhase::Ready,
                ..Default::default()
            },
            boot_id: boot_id.to_owned(),
            idle_deadline_unix_ms: 9_999_999,
            ..Default::default()
        }
    }

    async fn queue_job(calcifer: &Arc<crate::Calcifer>, key: &str, machine: &str) -> api::ids::RunId {
        let submit = api::calcifer::SubmitRun {
            project: None,
            agreed: None,
            stays: vec![],
            placed: false,
            prompt: Default::default(), goes: None,
            on: api::calcifer::On::Machine(machine.to_owned()),
            hub: String::new(),
            kind: api::calcifer::Kind::Call,
            target: "_/ideogram-4-6/image".into(),
            spec: v1::RunSpec::default(),
            inputs: vec![],
            held: vec![],
            out: None,
            warnings: vec![],
        };
        calcifer.submit(key, submit, crate::store::Task::None).await.unwrap().run.id
    }

    #[test]
    fn fresh_non_rc_rental_bootstraps_before_work_and_never_yields() {
        run_isolated_fixture("rc::tests::fresh_non_rc_rental_bootstraps_before_work_and_never_yields_fixture");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn fresh_non_rc_rental_bootstraps_before_work_and_never_yields_fixture() {
        let Some(root) = std::env::var_os(RC_TEST_ROOT_ENV).map(std::path::PathBuf::from) else {
            return;
        };
        let (calcifer, machines, rc_version) = test_machines(&root, "fresh", true).await;
        let name = "pod-fresh";
        insert_rental(&machines, name, "rent-fresh-1", &root);
        let frame = ready_frame(&open(), "boot-1", "linux/x86_64");
        assert!(!on_rc(&frame.node.version), "plain stock release must not count as on_rc");
        machines.record_test_frame(name, frame.clone());

        // One that its image brought up on 0.30 moves too, though 0.1.0 is the smaller number.
        insert_rental(&machines, "pod-before", "rent-before-1", &root);
        machines.record_test_frame("pod-before", ready_frame("0.30.0-rc.768+g61fd24f7", "boot-1", "linux/x86_64"));
        assert!(machines.current("pod-before").await.unwrap().update().is_some_and(|update| update.target.contains(&rc_version)));

        // Queue a user job BEFORE `current()` runs so `busy > 0` (the exact fresh-rental boot race).
        queue_job(&calcifer, "job-1", name).await;
        assert_eq!(calcifer.busy(name).unwrap(), 1);
        assert_eq!(machines.store().working(name).unwrap(), 0);

        // `current()` must unconditionally kick off the RC bootstrap move before admitting the job.
        let update = machines
            .current(name)
            .await
            .expect("current() must succeed")
            .update()
            .expect("fresh non-RC rental must return bootstrap RC update run");
        assert_eq!(update.status, Status::Queued);
        assert!(
            update.target.contains(&rc_version),
            "expected RC target {rc_version:?}, got {:?}",
            update.target
        );

        // Verify key uses non-yieldable `BOOT_MOVE`, counts as Calcifer's own update, and sets no manual hold.
        let key = machines.store().key(update.id.as_str()).unwrap().unwrap();
        assert!(key.starts_with(BOOT_MOVE), "expected {BOOT_MOVE} key, got {key}");
        assert!(!key.starts_with(MOVE), "bootstrap key must not share yieldable {MOVE} prefix");
        assert!(calcifers(&key));
        assert!(machines.held_by_hand(name).is_none());

        // Neither `yield_moves` nor the update driver's `yields()` may cancel the bootstrap move when work is waiting.
        assert!(!calcifer.yield_moves(name), "bootstrap RC move must never yield to waiting work");
        let row = machines.store().run(update.id.as_str()).unwrap().unwrap();
        assert_eq!(row.state, crate::store::State::Queued);
        assert!(!calcifer.yields(&row, name), "update driver must not self-yield bootstrap RC move");

        // Repeated `current()` calls return the exact same in-flight bootstrap run (idempotent).
        let again = machines.current(name).await.unwrap().update().unwrap();
        assert_eq!(again.id, update.id);

        // `rc_moving()` also observes `BOOT_MOVE` and must NEVER yield it when queued.
        let moving = machines.rc_moving(name).expect("rc_moving must return active boot-rc move");
        assert_eq!(moving.id, update.id);
        let still_queued = machines.store().run(update.id.as_str()).unwrap().unwrap();
        assert_eq!(still_queued.state, crate::store::State::Queued);

        // `rc_follow` reports the pre-work bootstrap status honestly.
        let follow = machines.rc_follow(name, Some(&frame)).unwrap();
        assert_eq!(follow.state, "behind");
        assert!(follow.detail.contains("before work"), "unexpected detail: {}", follow.detail);

        // Concurrent `current()` calls on a fresh non-RC boot both return the exact same bootstrap run.
        let conc_name = "pod-concurrent";
        insert_rental(&machines, conc_name, "rent-conc-1", &root);
        machines.record_test_frame(conc_name, ready_frame(&open(), "boot-c1", "linux/x86_64"));
        queue_job(&calcifer, "job-conc-1", conc_name).await;
        let (r1, r2) = tokio::join!(machines.current(conc_name), machines.current(conc_name));
        let u1 = r1.expect("first concurrent current() ok").update().expect("first gets bootstrap run");
        let u2 = r2.expect("second concurrent current() ok").update().expect("second gets bootstrap run");
        assert_eq!(u1.id, u2.id, "concurrent bootstrap callers must converge on the same update run");

        // Manual `hold_for` supersedes a queued `boot-rc-` update and stops auto-bootstrapping.
        let _was = machines.hold_for(conc_name, "manual-key", "engine 0.29.0 (dev)", false);
        let superseded_row = machines.store().run(u1.id.as_str()).unwrap().unwrap();
        assert_eq!(superseded_row.state, crate::store::State::Settled);
        assert_eq!(superseded_row.status, Some(Status::Canceled));
        assert_eq!(machines.held_by_hand(conc_name).as_deref(), Some("engine 0.29.0 (dev)"));
        assert!(machines.current(conc_name).await.unwrap().update().is_none());

        // An already-sent `rc-` update is awaited by `bootstrap_rc` instead of stacking a `boot-rc-` behind it.
        let sent_name = "pod-sent-rc";
        insert_rental(&machines, sent_name, "rent-sent-1", &root);
        machines.record_test_frame(sent_name, ready_frame(&open(), "boot-s1", "linux/x86_64"));
        let sent_rc_key = format!("{MOVE}rent-sent-1-boot-s1-{rc_version}");
        let (updating, _) = machines.update(&sent_rc_key, sent_name, MachineUpdate::default()).await.unwrap();
        let sent_run = updating.run.unwrap();
        assert!(machines.store().mark_sent(sent_run.id.as_str(), sent_name).unwrap());
        let waited = machines.current(sent_name).await.unwrap().update().expect("must wait on already-sent rc move");
        assert_eq!(waited.id, sent_run.id);

        calcifer.close();
    }

    #[test]
    fn an_update_asked_before_the_last_one_is_not_done_after_it() {
        run_isolated_fixture("rc::tests::an_update_asked_before_the_last_one_is_not_done_after_it_fixture");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_update_asked_before_the_last_one_is_not_done_after_it_fixture() {
        let Some(root) = std::env::var_os(RC_TEST_ROOT_ENV).map(std::path::PathBuf::from) else {
            return;
        };
        let (calcifer, machines, rc_version) = test_machines(&root, "dev", true).await;
        let name = "pod-by-hand";
        insert_rental(&machines, name, "rent-hand-1", &root);
        machines.record_test_frame(name, ready_frame("0.29.0", "boot-1", "linux/x86_64"));
        let to = |version: &str| MachineUpdate { engine: Some(api::calcifer::Component::Version(version.into())), ..Default::default() };

        let earlier = Instant::now();
        // A machine that doesn't answer holds up its own updates, no other's.
        let silent = machines.hand("pod-silent");
        let _turn = silent.turn.lock().await;
        // One that's refused doesn't stand in the way of an earlier one.
        assert!(machines.update("refused", name, to("no version")).await.is_err());
        machines.update_independent(earlier, "first", name, to("0.29.1")).await.unwrap();
        machines.update("last", name, to("0.29.2")).await.unwrap();
        for ask in [to("0.29.3"), MachineUpdate::default()] {
            assert_eq!(machines.update_independent(earlier, "given-up", name, ask).await.unwrap_err().code, "update_superseded");
        }
        assert_eq!(machines.held_by_hand(name).as_deref(), Some("engine 0.29.2"));
        // A setting has nothing to do with the software.
        let limit = MachineUpdate { gpu_memory_limit: Some(0), ..Default::default() };
        machines.update_independent(earlier, "limit", name, limit).await.unwrap();

        // The download of one that's given up ends, however slow it is.
        let _slow = FETCHING.lock().await;
        let name = "pod-download";
        insert_rental(&machines, name, "rent-hand-2", &root);
        machines.record_test_frame(name, ready_frame("0.29.0", "boot-2", "linux/x86_64"));
        machines.rc.seed_for_test(Sums { rc: open(), creator: format!("{}  cozy-{rc_version}-linux-x86_64\n", "b".repeat(64)), old: false }).await;
        let given_up = tokio::spawn({
            let (machines, ask) = (machines.clone(), to(&rc_version));
            async move { machines.update_independent(earlier, "slow", name, ask).await.map(drop) }
        });
        machines.update("later", name, to("0.29.2")).await.unwrap();
        let ended = tokio::time::timeout(Duration::from_secs(30), given_up).await.expect("it goes on downloading").unwrap();
        assert_eq!(ended.unwrap_err().code, "update_superseded");
        calcifer.close();
    }

    #[test]
    fn fresh_non_rc_rental_bootstrap_fails_open_and_respects_hold_and_non_dev() {
        run_isolated_fixture("rc::tests::fresh_non_rc_rental_bootstrap_fails_open_and_respects_hold_and_non_dev_fixture");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn fresh_non_rc_rental_bootstrap_fails_open_and_respects_hold_and_non_dev_fixture() {
        let Some(root) = std::env::var_os(RC_TEST_ROOT_ENV).map(std::path::PathBuf::from) else {
            return;
        };
        let (calcifer, machines, _rc_version) = test_machines(&root, "dev", true).await;
        let name = "pod-failopen";
        insert_rental(&machines, name, "rent-fail-1", &root);
        machines.record_test_frame(name, ready_frame("0.29.0", "boot-1", "linux/x86_64"));

        // First boot starts bootstrap update.
        let update = machines.current(name).await.unwrap().update().expect("boot-1 bootstrap");
        // Simulate failure of that bootstrap attempt on `boot-1`.
        machines
            .store()
            .fail(
                update.id.as_str(),
                api::calcifer::Reason {
                    code: "update_failed".into(),
                    message: "simulated failure".into(),
                    ..Default::default()
                },
            )
            .unwrap();
        // Subsequent `current()` on the same `boot_id` must fail open (never deadlock), and has the run say why.
        let Before::AsItIs(said) = machines.current(name).await.unwrap() else { panic!("work goes to it without a word") };
        assert!(said.starts_with(&format!("{name} runs Cozy 0.29.0, and this computer ")), "{said}");
        assert!(said.ends_with(&format!(": its update failed: simulated failure. If the run fails, update it with `cozy machine update {name}`.")), "{said}");

        // The same on the released 0.1.0, of a rental whose image brought up 0.30: it moves before its work, and if that fails, the run says so.
        let before = ready_frame("0.30.0-rc.768+g61fd24f7", "boot-1", "linux/x86_64");
        insert_rental(&machines, "pod-first", "rent-first-1", &root);
        machines.record_test_frame("pod-first", before.clone());
        let update = machines.to_minor("pod-first", &before, "0.1.0", true).await.unwrap().update().expect("it moves");
        assert_eq!(update.target, "engine 0.1.0");
        let failed = api::calcifer::Reason { code: "update_failed".into(), message: "simulated failure".into(), ..Default::default() };
        machines.store().fail(update.id.as_str(), failed).unwrap();
        let Before::AsItIs(said) = machines.to_minor("pod-first", &before, "0.1.0", true).await.unwrap() else { panic!("work goes to it without a word") };
        assert!(said.starts_with("pod-first runs Cozy 0.30.0-rc.768, and this computer ") && said.contains("its update failed: simulated failure"), "{said}");

        // A new `boot_id` retries cleanly.
        machines.record_test_frame(name, ready_frame(&open(), "boot-2", "linux/x86_64"));
        let retry = machines.current(name).await.unwrap().update().expect("boot-2 retries bootstrap");
        assert_ne!(retry.id, update.id);

        // A manually held rental is never auto-bootstrapped.
        let held_name = "pod-held";
        insert_rental(&machines, held_name, "rent-held-1", &root);
        machines.record_test_frame(held_name, ready_frame(&open(), "boot-1", "linux/x86_64"));
        machines.set_hold(held_name, Some("engine 0.29.0 (dev)"));
        assert!(matches!(machines.current(held_name).await.unwrap(), Before::Nothing));

        // Missing platform build in `Sums` fails open cleanly.
        let arm_name = "pod-arm";
        insert_rental(&machines, arm_name, "rent-arm-1", &root);
        machines.record_test_frame(arm_name, ready_frame("0.29.0", "boot-1", "linux/aarch64"));
        assert!(matches!(machines.current(arm_name).await.unwrap(), Before::AsItIs(said) if said.contains("has no build for linux/aarch64")));
        // A job sent there says so in its own log, before the machine is dialed (nothing answers here).
        let endpoint = crate::store::Endpoint { worker_id: "w".into(), address: "127.0.0.1:9".into(), addresses: vec![], pin: [0; 32] };
        let row = machines.store().machine(arm_name).unwrap().unwrap();
        machines.store().put_machine(&crate::store::MachineRow { endpoint: Some(endpoint), key: machines.owner_key().unwrap(), ..row }).unwrap();
        let job = queue_job(&calcifer, "job-told", arm_name).await;
        let warned = || {
            let said = |event| matches!(event, api::calcifer::Event::Log { level, text, .. } if level == "warning" && text.contains("has no build for linux/aarch64"));
            machines.store().events_after(job.as_str(), 0).unwrap().into_iter().any(said)
        };
        tokio::time::timeout(std::time::Duration::from_secs(30), async {
            while !warned() {
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("the job says that its machine is on an older cozy");
        // On this computer's own minor there's nothing to say, nor on a newer one.
        for (version, boot) in [(open().as_str(), "boot-2"), ("99.0.0", "boot-3")] {
            machines.record_test_frame(arm_name, ready_frame(version, boot, "linux/aarch64"));
            assert!(matches!(machines.current(arm_name).await.unwrap(), Before::Nothing), "{version}");
        }

        // Non-dev homes (`dev = false`) never bootstrap rentals onto the RC.
        let (stable_calcifer, stable_machines, _) = test_machines(&root, "stable", false).await;
        let stable_name = "pod-stable";
        insert_rental(&stable_machines, stable_name, "rent-stable-1", &root);
        stable_machines.record_test_frame(stable_name, ready_frame(&open(), "boot-1", "linux/x86_64"));
        assert!(stable_machines.current(stable_name).await.unwrap().update().is_none());

        calcifer.close();
        stable_calcifer.close();
    }

    #[test]
    fn rental_already_on_rc_preserves_idle_only_yieldable_behavior() {
        run_isolated_fixture("rc::tests::rental_already_on_rc_preserves_idle_only_yieldable_behavior_fixture");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn rental_already_on_rc_preserves_idle_only_yieldable_behavior_fixture() {
        let Some(root) = std::env::var_os(RC_TEST_ROOT_ENV).map(std::path::PathBuf::from) else {
            return;
        };
        let (calcifer, machines, _rc_version) = test_machines(&root, "on-rc", true).await;
        let name = "pod-rc";
        insert_rental(&machines, name, "rent-rc-1", &root);
        let older_rc = format!("{}-dev+g00000000", open());
        assert!(on_rc(&older_rc), "dev build on open RC minor must count as on_rc");
        let frame = ready_frame(&older_rc, "boot-1", "linux/x86_64");
        machines.record_test_frame(name, frame.clone());

        // `rc_follow` preserves idle-only wording for pods already on the RC.
        let follow = machines.rc_follow(name, Some(&frame)).unwrap();
        assert_eq!(follow.state, "behind");
        assert!(follow.detail.contains("once it has no work"), "unexpected detail: {}", follow.detail);

        // While idle (`busy == 0`), `follow_rc()` queues a yieldable `rc-...` move.
        let rc_move = machines.follow_rc(name).await.expect("idle RC rental queues rc move");
        let key = machines.store().key(rc_move.id.as_str()).unwrap().unwrap();
        assert!(key.starts_with(MOVE), "expected yieldable {MOVE} key, got {key}");

        // When work arrives (`current()`), `rc_moving()` yields the queued `rc-...` move (`cl-1201`)
        // so work proceeds immediately without waiting.
        assert!(
            machines.current(name).await.unwrap().update().is_none(),
            "queued rc move on an already-on-RC pod must yield to incoming work"
        );
        let row = machines.store().run(rc_move.id.as_str()).unwrap().unwrap();
        assert_eq!(row.state, crate::store::State::Settled);
        assert_eq!(row.reason.as_ref().map(|r| r.code.as_str()), Some(YIELDED));

        // With work queued (`busy > 0`), `follow_rc()` stays idle-only and returns `None`.
        queue_job(&calcifer, "job-rc-1", name).await;
        assert!(machines.follow_rc(name).await.is_none());

        calcifer.close();
    }
}
