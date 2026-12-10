//! A dev home's rentals run the open RC (cl-922; `dev = true`, crates/cli/DEV.md): its newest CI
//! builds of the `cozy` binary on the rolling prerelease `rc-<x.y.z>` of `cozy-creator`. A rental
//! this computer ordered moves to it at its boot and to newer ones once after each use, only while
//! it is idle: no work queued for it, being sent or going there (cl-1201); never just to stay
//! current while idle, which it ends (cl-1203). Legacy Python `cozy-runtime` / `tensorfs` wheel
//! tracking is retired (`PR-CUTOVER-1`).
use std::{
    sync::{Arc, LazyLock, Mutex},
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

use crate::machines::Machines;

/// How long a read of the RC's prereleases stands.
const FRESH: Duration = Duration::from_secs(60);
/// How often, while one is up, the rentals are looked over besides when one becomes ready: GitHub says nothing when the RC
/// moves.
const EVERY: Duration = Duration::from_secs(30);
/// What a rental's `cozy` is fetched for before its first frame names its platform: every worker image's.
const RENTAL_PLATFORM: &str = "linux/x86_64";
/// The key every move to the RC is made under: `rc-<rental>-<boot>-<versions>`, `~<n>` after one that yielded (`Machines::move_key`).
pub(crate) const MOVE: &str = "rc-";
/// The reason code of a move to the RC that work sent to its machine ended before it was sent (cl-1201).
pub(crate) const YIELDED: &str = "yielded";

/// Whether a machine's `cozy` (`version`) is a build of the open RC: it moved to the RC's builds before.
fn on_rc(version: &str) -> bool {
    prerelease::dev(version) && crate::update::same_minor(version, &open())
}

/// The open RC: the minor after this cozy's release (`0.25.0` → `0.26.0`), or a dev version's own (`0.26.0-dev` → `0.26.0`,
/// cl-976); RCs are minor bumps.
pub(crate) fn open() -> String {
    let release = crate::update::this_release();
    let mut parts = release.split(['.', '-']);
    let major = parts.next().unwrap_or("0");
    let minor: u64 = parts.next().and_then(|minor| minor.parse().ok()).unwrap_or(0);
    format!("{major}.{}.0", minor + u64::from(!release.contains('-')))
}

/// What the RC's prerelease names, as read (`cozy-creator` engine binary only).
pub(crate) struct Sums {
    pub rc: String,
    creator: String,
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

    /// Each member of the RC a machine on `platform` running `cozy_version` doesn't run, with the
    /// RC's version of it. `local`'s cozy is the one installed here, never the RC's build of it.
    pub(crate) fn behind(&self, platform: &str, cozy_version: &str, local: bool) -> Vec<(&'static str, String)> {
        if local {
            return vec![];
        }
        let Some((build, _)) = self.build("engine", platform) else {
            return vec![];
        };
        (build.version != cozy_version)
            .then(|| vec![("engine", build.version)])
            .unwrap_or_default()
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
        let creator = text(&prerelease::rc("cozy-creator", &rc)).await?;
        let sums = Arc::new(Sums { rc, creator });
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
}

fn client(timeout: Duration) -> Result<reqwest::Client, Error> {
    let failed = |e: String| Error::new(Kind::Unavailable, "rc_unreadable", e);
    let builder = tensorfs::fetch::http(&[]).map_err(|e| failed(e.to_string()))?;
    builder.timeout(timeout).build().map_err(|e| failed(e.to_string()))
}

/// A prerelease's SHA256SUMS; while rc-dev swaps it, by rename, its last one, SHA256SUMS.old; one with neither yet names nothing.
async fn text(base: &str) -> Result<String, Error> {
    for name in ["SHA256SUMS", "SHA256SUMS.old"] {
        let failed = |e: reqwest::Error| Error::new(Kind::Unavailable, "rc_unreadable", format!("{base}/{name}: {e}"));
        let answer = client(Duration::from_secs(30))?.get(format!("{base}/{name}")).send().await.map_err(failed)?;
        if answer.status() == reqwest::StatusCode::NOT_FOUND {
            continue;
        }
        return answer.error_for_status().map_err(failed)?.text().await.map_err(failed);
    }
    Ok(String::new())
}

/// The RC's `cozy` for a machine, held here to stage with its update: fetched once, one fetch at a time, held to its sha256.
pub(crate) async fn held_cozy(build: &Build, url: &str) -> Result<DevBuild, Error> {
    static FETCHING: LazyLock<tokio::sync::Mutex<()>> = LazyLock::new(tokio::sync::Mutex::default);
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
    let began = Instant::now();
    let answer = client(Duration::from_secs(600))?.get(url).send().await.and_then(reqwest::Response::error_for_status);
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

/// The RC's `cozy` for a machine on `platform` held here (`held_cozy`); none to hold when the RC builds none for it.
async fn rc_cozy(sums: &Sums, platform: &str) -> Result<(), Error> {
    match sums.build("engine", platform) {
        Some((build, url)) => held_cozy(&build, &url).await.map(drop),
        None => Ok(()),
    }
}

/// Whether an update under `key` is one Calcifer made itself: to the RC or to this cozy's minor.
pub(crate) fn calcifers(key: &str) -> bool {
    [MOVE, "minor-"].iter().any(|prefix| key.starts_with(prefix))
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
                let running = &frame.version;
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
            && self.frame(name).is_none_or(|frame| frame.phase == "booting")
    }

    /// Moves `name` to the open RC's `cozy` binary when it follows the RC, is behind it, isn't held by hand and is idle (cl-1201).
    pub(crate) async fn follow_rc(self: &Arc<Self>, name: &str) -> Option<Run> {
        let row = self.follows(name)?;
        let frame = self.frame(name).filter(|frame| frame.phase == "ready" && frame.update.is_none())?;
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
        if on_rc(&frame.version) && self.rc.1.lock().expect("rc lock").get(name) == Some(&deadline) {
            return None;
        }
        let sums = self.rc.now().await.inspect_err(|e| warn!(machine = name, "the open RC's builds: {}", e.message)).ok()?;
        let behind = sums.behind(&frame.platform, frame.version.as_str(), false);
        if behind.is_empty() {
            return None;
        }
        if let Err(e) = rc_cozy(&sums, &frame.platform).await {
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
    pub(crate) fn rc_moving(&self, name: &str) -> Option<Run> {
        let row = self.store().moving(name).ok()??;
        if row.state == crate::store::State::Queued && self.calcifer.yield_moves(name) {
            return None;
        }
        self.calcifer.record(&row).ok()
    }

    fn rc_ahead(&self, frame: Option<&v1::StatusFrame>) {
        let platform = frame.map(|frame| frame.platform.as_str()).filter(|platform| !platform.is_empty()).unwrap_or(RENTAL_PLATFORM).to_owned();
        let rc = self.rc.clone();
        self.spawn(async move {
            let ahead = async { rc_cozy(&*rc.now().await?, &platform).await };
            if let Err(e) = ahead.await {
                warn!(platform, "the open RC's cozy, ahead of a rental's boot: {}", e.message);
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
                        let ready = frame.as_ref().is_some_and(|frame| frame.phase == "ready");
                        match row.kind {
                            MachineKind::Rental if !self.ordered_here(row) => continue,
                            MachineKind::Rental if row.state == MachineState::Ready && ready => {
                                self.follow_rc(&row.name).await;
                            }
                            MachineKind::Rental => self.rc_ahead(frame.as_ref()),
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
            return follow("held", format!("held by hand on {target}{runs}; `cozy machine update {name}` moves it to the RC again"));
        }
        let Some(sums) = self.rc.last() else {
            return follow("none", "its builds haven't been read yet".into());
        };
        let said = sums.said(&frame.platform, local);
        if said.is_empty() {
            return follow("none", format!("rc-{} holds no build for {}", sums.rc, frame.platform));
        }
        let behind = sums.behind(&frame.platform, frame.version.as_str(), local);
        match behind.is_empty() {
            true => follow("current", said),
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
        }
    }

    #[test]
    fn sums_behind_tracks_only_cozy_engine_binary() {
        let sums = sample_sums();
        let behind = sums.behind("linux/x86_64", "0.29.0-dev+g00000000", false);
        assert_eq!(behind, vec![("engine", "0.29.0-dev+gdeadbeef".to_owned())]);

        let current = sums.behind("linux/x86_64", "0.29.0-dev+gdeadbeef", false);
        assert!(current.is_empty());

        assert_eq!(sums.said("linux/x86_64", false), "cozy deadbeef");
        assert!(sums.build("runtime", "linux/x86_64").is_none());
        assert!(sums.build("tensorfs", "linux/x86_64").is_none());

        let local = sums.behind("linux/x86_64", "0.29.0-dev+g00000000", true);
        assert!(local.is_empty());
    }
}
