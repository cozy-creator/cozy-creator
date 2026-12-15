//! The machine's idle clock. A rental releases itself after 15 minutes with no job queued for it
//! or running on it, used or not (owner ruling 2026-10-10); every run asked of it is a job (a
//! call, a job, a warm-up, an upload); an explicit keepalive restarts that clock once. An update
//! is no use (cl-1203: an RC follower's updates every few minutes kept hougetsu up for hours): it
//! holds the release while it runs and restarts nothing, unless a keepalive says someone waits on
//! it (a run Calcifer holds for it, cl-1236): then its end restarts it. The clock is durable state, never a
//! sample held in memory: the journal's last job end and the ledger's idle start (this rental's
//! first boot, or a keepalive), so restarts and updates neither shorten nor lose it. This computer's machine counts the same clock from its start: after 5 minutes its
//! executors outside the warm sets exit and give back every byte they held, after 15 it exits
//! itself (Calcifer starts it again when something uses it), unless another computer's controller
//! is authorized to use it or a warm set keeps a member in memory (a warming API request). A client following a run or a log, reading an output or uploading an object, holds either
//! clock. Also the Hub lease of authorized keys.
use super::hub::{Hub, Refusal};
use crate::api::auth::Keys;
use std::{
    io,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use api::error::Error;

/// The idle window, `RentalIdleTimeoutSeconds` in the CLI.
pub(crate) const IDLE_GRACE_MS: i64 = 900_000;
/// This computer's machine's executors exit after this part of its idle window (5 minutes).
const EXECUTORS_PART: i64 = 3;
/// Maximum interval between `rental-lifecycle` heartbeat ticks while waiting for activity.
const LIFECYCLE_HEARTBEAT_TICK: Duration = Duration::from_secs(15);
/// Minimum silence window before `rental-check-ins` considers `rental-lifecycle` wedged.
const LIFECYCLE_HEARTBEAT_MIN_STALE: Duration = Duration::from_secs(60);
/// Environment variable overriding the maximum cumulative idle keepalive extension (in seconds)
/// without a real job executing.
pub(crate) const ENV_KEEPALIVE_MAX_EXTENSION_S: &str = "COZY_KEEPALIVE_MAX_EXTENSION_S";
/// Default cumulative idle keepalive cap (60 minutes) without a real job executing.
const DEFAULT_KEEPALIVE_MAX_EXTENSION_S: i64 = 60 * 60;
/// Minimum allowed configured keepalive cap (60 seconds).
const MIN_KEEPALIVE_MAX_EXTENSION_S: i64 = 60;

fn parse_keepalive_max_extension_ms(raw: Option<&str>) -> i64 {
    let secs = raw
        .and_then(|value| value.trim().parse::<i64>().ok())
        .filter(|secs| *secs > 0)
        .map_or(DEFAULT_KEEPALIVE_MAX_EXTENSION_S, |secs| {
            secs.max(MIN_KEEPALIVE_MAX_EXTENSION_S)
        });
    secs.saturating_mul(1_000)
}

fn keepalive_max_extension_ms() -> i64 {
    parse_keepalive_max_extension_ms(std::env::var(ENV_KEEPALIVE_MAX_EXTENSION_S).ok().as_deref())
}

fn check_in_stale_limit(check_in_interval: Duration) -> Duration {
    check_in_interval
        .saturating_mul(3)
        .max(LIFECYCLE_HEARTBEAT_MIN_STALE)
}

/// The journal's jobs: one queued or running, and when the last one stopped.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Jobs {
    pub working: bool,
    pub ended_ms: i64,
}

#[derive(Clone, Default, serde::Serialize, serde::Deserialize)]
#[serde(default)]
struct Ledger {
    /// When the idle clock last started without a job: first boot, or a keepalive.
    idle_since_ms: i64,
    /// When the current consecutive streak of idle keepalive renewals (without a real job ending
    /// since) began (unix ms). Cleared once a real job runs or completes.
    keepalive_streak_start_ms: i64,
    released: bool,
}

struct State {
    ledger: Ledger,
    jobs: Jobs,
    /// The admission epoch `jobs` was read after: a later admission may have queued a job.
    sampled: u64,
    /// An update waits for the runs in flight: new ones are accepted and queue behind it.
    holding: bool,
    /// An update is activating: no new work is admitted until it exits or fails.
    activating: bool,
}

pub(crate) struct Lifecycle {
    rental: bool,
    /// The idle window: `IDLE_GRACE_MS` unless the grant names another.
    pub(super) grace: i64,
    path: PathBuf,
    state: Mutex<State>,
    admissions: AtomicUsize,
    epoch: AtomicU64,
    /// Clients following a run's events or a log now.
    following: AtomicUsize,
    /// Updates in progress here: each is a job until it ends (`Updating`).
    updating: AtomicUsize,
    /// A keepalive came while an update ran: someone waits on it (`update_ended`).
    waited: AtomicBool,
    /// This computer's machine stays up: another computer's controller is authorized to use it.
    kept: AtomicBool,
    /// When an output read or an object upload last moved bytes (unix ms).
    transferred: AtomicI64,
    /// The idle clock's start a keepalive last set (unix ms), since this process started (cl-1193).
    kept_alive: AtomicI64,
    /// Maximum cumulative keepalive extension allowed without a real user job executing (ms).
    max_keepalive_extension_ms: i64,
    /// Last unix-ms timestamp observed by `rental-lifecycle`'s loop so `rental-check-ins` can
    /// detect a wedged lifecycle thread and stop renewing liveness at TensorHub.
    lifecycle_tick_ms: AtomicI64,
    /// Set to true if `rental-lifecycle` exits or panics.
    lifecycle_exited: AtomicBool,
    /// Called when an activation starts or ends without its restart (the runs it holds change),
    /// and when an admission or a follower lets go: the idle clock may start.
    changed: std::sync::OnceLock<Box<dyn Fn() + Send + Sync>>,
    /// Why nothing can run here (cl-977): new work is refused, and a rental releases itself once nothing works there.
    broken: std::sync::OnceLock<String>,
}

/// How long this computer's machine stays up idle while broken (cl-977): long enough for whoever started it to hear why.
const BROKEN_IDLE_MS: i64 = 2 * 60_000;

/// Holds the release while a call that may queue a job is in flight.
pub(crate) struct Admission(Arc<Lifecycle>);

/// Holds the release while a client follows a run's events or a log.
pub(crate) struct Follow(Arc<Lifecycle>);
impl Drop for Follow {
    fn drop(&mut self) {
        self.0.following.fetch_sub(1, Ordering::AcqRel);
        self.0.changed();
    }
}

/// Holds the release while an update runs. Its end restarts the clock only for someone waiting on it (`update_ended`): else a
/// deadline that passed meanwhile releases at once.
pub(crate) struct Updating(Arc<Lifecycle>);
impl Drop for Updating {
    fn drop(&mut self) {
        self.0.update_ended();
        self.0.updating.fetch_sub(1, Ordering::AcqRel);
        self.0.changed();
    }
}

/// Holds new runs (accepted, queued) while an update waits for the runs in flight, then closes
/// admission while it replaces the service. Dropping it (a failed activation) lets them start.
pub(crate) struct Activation(Arc<Lifecycle>);
impl Activation {
    /// Closes admission under the lock `admit` takes: a call is either admitted (and counted)
    /// before this or refused after it, never accepted while the service exits.
    pub(crate) fn close(&self) {
        self.0.state.lock().unwrap().activating = true;
        self.0.changed();
    }
}
impl Drop for Activation {
    fn drop(&mut self) {
        let mut state = self.0.state.lock().unwrap();
        (state.holding, state.activating) = (false, false);
        drop(state);
        self.0.changed();
    }
}
impl Drop for Admission {
    fn drop(&mut self) {
        self.0.admissions.fetch_sub(1, Ordering::AcqRel);
        self.0.changed();
    }
}

pub(crate) fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

impl Lifecycle {
    pub(crate) fn is_local(&self) -> bool { !self.rental }

    /// `fresh` starts this root's first idle clock; a rental's restart keeps the persisted
    /// ledger. Each start of this computer's machine is a use: its clock starts again, and an
    /// exit it took is over.
    pub(crate) fn open(path: PathBuf, rental: bool, fresh: bool, grace: i64) -> io::Result<Arc<Self>> {
        let fresh = fresh || !rental;
        let mut ledger: Ledger = match std::fs::read(&path) {
            // Unreadable, the idle clock starts over: at worst a rental waits one more grace.
            Ok(raw) if !fresh => serde_json::from_slice(&raw).unwrap_or_else(|e| {
                tracing::warn!("the idle ledger is unreadable, so the idle clock starts over: {e}");
                Ledger::default()
            }),
            Ok(_) => Ledger::default(),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ledger::default(),
            Err(e) => return Err(e),
        };
        if ledger.idle_since_ms == 0 {
            ledger.idle_since_ms = now_ms();
        }
        let lifecycle = Arc::new(Self {
            rental,
            grace,
            path,
            state: Mutex::new(State { ledger, jobs: Jobs::default(), sampled: 0, holding: false, activating: false }),
            admissions: AtomicUsize::new(0),
            epoch: AtomicU64::new(0),
            following: AtomicUsize::new(0),
            updating: AtomicUsize::new(0),
            waited: AtomicBool::new(false),
            kept: AtomicBool::new(false),
            transferred: AtomicI64::new(0),
            kept_alive: AtomicI64::new(0),
            max_keepalive_extension_ms: keepalive_max_extension_ms(),
            lifecycle_tick_ms: AtomicI64::new(now_ms()),
            lifecycle_exited: AtomicBool::new(false),
            changed: Default::default(),
            broken: Default::default(),
        });
        lifecycle.save(&lifecycle.state.lock().unwrap().ledger)?;
        Ok(lifecycle)
    }

    fn save(&self, ledger: &Ledger) -> io::Result<()> {
        super::identity::write_atomic(&self.path, &serde_json::to_vec(ledger)?, 0o600)
    }

    /// When the idle clock runs out: 15 minutes after the latest of its start, the last job's end
    /// and the last bytes an output read or an upload moved.
    fn idle_end(&self, state: &State) -> i64 {
        let used = state.jobs.ended_ms.max(self.transferred.load(Ordering::Acquire));
        state.ledger.idle_since_ms.max(used) + self.window()
    }

    /// The idle window now. Broken (cl-977), none for a rental, which bills for nothing; this computer's machine stops after
    /// `BROKEN_IDLE_MS`, so its next use starts it and checks its GPUs again: a broken verdict lasts one start, never longer.
    fn window(&self) -> i64 {
        match (self.broken.get().is_some(), self.rental) {
            (true, true) => 0,
            (true, false) => BROKEN_IDLE_MS.min(self.grace),
            (false, _) => self.grace,
        }
    }

    /// Nothing can run here (cl-977): it takes no new work, and a rental releases itself once nothing works there.
    pub(crate) fn broken(&self, why: &str) {
        let _ = self.broken.set(why.to_owned());
        self.changed();
    }

    /// An output read or an object upload moved bytes: the rental is in use, and its idle clock
    /// starts again now. A transfer that stalls moves nothing, so it never holds the rental past one
    /// window.
    pub(crate) fn transferred(&self) {
        self.transferred.fetch_max(now_ms(), Ordering::AcqRel);
    }

    #[cfg(test)]
    pub(crate) fn transferred_ms(&self) -> i64 {
        self.transferred.load(Ordering::Acquire)
    }

    /// Records a heartbeat tick from `rental-lifecycle`.
    pub(crate) fn record_tick(&self, now: i64) {
        self.lifecycle_tick_ms.store(now, Ordering::Release);
    }

    /// Marks `rental-lifecycle` as exited (normal return or panic).
    pub(crate) fn mark_lifecycle_exited(&self) {
        self.lifecycle_exited.store(true, Ordering::Release);
    }

    /// Whether `rental-lifecycle` has exited.
    pub(crate) fn lifecycle_exited(&self) -> bool {
        self.lifecycle_exited.load(Ordering::Acquire)
    }

    /// Whether `rental-lifecycle` is alive and has ticked within `max_stale_ms` of `now`.
    pub(crate) fn lifecycle_alive(&self, now: i64, max_stale_ms: i64) -> bool {
        if self.lifecycle_exited.load(Ordering::Acquire) {
            return false;
        }
        let last = self.lifecycle_tick_ms.load(Ordering::Acquire);
        now.saturating_sub(last) <= max_stale_ms
    }

    fn due(&self, state: &State, now: i64) -> bool {
        state.ledger.released || (!state.jobs.working && now >= self.idle_end(state))
    }

    /// A job is queued or running, an update is in progress, a call that may queue one is in
    /// flight (on this computer, a follower too: a rental bills, so only jobs hold it), or a call
    /// was admitted since the journal was last read.
    fn working(&self, state: &State) -> bool {
        state.jobs.working
            || self.updating.load(Ordering::Acquire) > 0
            || self.admitted() > 0
            || (!self.rental && self.following.load(Ordering::Acquire) > 0)
            || state.sampled != self.epoch()
    }

    /// The deadline a caller is told: none (0) while working.
    fn deadline(&self, state: &State) -> i64 {
        match self.working(state) && !state.ledger.released {
            true => 0,
            false => self.idle_end(state),
        }
    }

    /// When the idle clock started, as last read: none while working, activating or released.
    fn idle_since(&self) -> Option<i64> {
        let state = self.state.lock().unwrap();
        let idle = !self.working(&state) && !state.activating && !state.ledger.released;
        idle.then(|| self.idle_end(&state) - self.window())
    }

    /// A client follows a run's events or a log: the machine is in use until it lets go.
    pub(crate) fn follow(self: &Arc<Self>) -> Follow {
        self.following.fetch_add(1, Ordering::AcqRel);
        Follow(self.clone())
    }

    pub(crate) fn admit(self: &Arc<Self>) -> Result<Admission, Error> {
        let state = self.state.lock().unwrap();
        if state.activating {
            return Err(Error::unavailable(
                "machine_updating",
                "the machine is activating an update; submit again once it is back",
            ));
        }
        if let Some(why) = self.broken.get() {
            let then = match self.rental {
                true => "it releases itself",
                false => "it stops after 2 idle minutes, and its next use starts it and checks again",
            };
            return Err(Error::unavailable("machine_broken", format!("this machine is broken: {why}; {then}")));
        }
        // This computer's machine past its deadline but not yet exiting takes the call.
        if state.ledger.released || (self.rental && self.due(&state, now_ms())) {
            return Err(Error::unavailable(
                "machine_released",
                format!("this machine released itself after {} minutes idle", self.grace / 60_000),
            ));
        }
        self.admissions.fetch_add(1, Ordering::AcqRel);
        self.epoch.fetch_add(1, Ordering::AcqRel);
        Ok(Admission(self.clone()))
    }

    /// An update holds the release from its request to its end, and is no use: the idle clock runs on through it. Refused as
    /// `admit` refuses; the admission it takes holds the release until the update's own hold does.
    pub(crate) fn update(self: &Arc<Self>) -> Result<Updating, Error> {
        let admission = self.admit()?;
        self.updating.fetch_add(1, Ordering::AcqRel);
        drop(admission);
        Ok(Updating(self.clone()))
    }

    /// An update ended, or activates (the service restarts on the ledger as this leaves it). A keepalive that came while it ran is a
    /// user waiting on what it makes: Calcifer holds their run for it and says so with one (cl-1236). The idle clock starts again
    /// now, so that run goes here once it is sent, never to a new rental. An update no one waits on restarts nothing (cl-1203).
    pub(crate) fn update_ended(&self) {
        if !self.waited.swap(false, Ordering::AcqRel) {
            return;
        }
        let mut state = self.state.lock().unwrap();
        if state.ledger.released {
            return;
        }
        let mut ledger = state.ledger.clone();
        ledger.idle_since_ms = ledger.idle_since_ms.max(now_ms());
        if let Err(error) = self.save(&ledger) {
            tracing::warn!("the idle clock's restart for the run an update was held for: {error}");
            return;
        }
        state.ledger = ledger;
        drop(state);
        crate::activity::status_changed();
    }

    /// An update begins to activate: new runs are held (accepted, queued) until it restarts the
    /// service or fails (`Activation`).
    pub(crate) fn hold(self: &Arc<Self>) -> Result<Activation, Error> {
        let mut state = self.state.lock().unwrap();
        if state.holding || state.ledger.released {
            return Err(Error::unavailable(
                "machine_updating",
                "the machine is already activating or released",
            ));
        }
        state.holding = true;
        drop(state);
        self.changed();
        Ok(Activation(self.clone()))
    }

    /// An update holds new runs: none starts until it restarts the service or fails.
    pub(crate) fn holding(&self) -> bool {
        self.state.lock().unwrap().holding
    }
    pub(crate) fn on_change(&self, changed: impl Fn() + Send + Sync + 'static) {
        let _ = self.changed.set(Box::new(changed));
    }
    fn changed(&self) {
        if let Some(changed) = self.changed.get() {
            changed();
        }
    }

    /// The admission epoch, read before the journal is.
    pub(crate) fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    /// The journal's jobs as read after admission epoch `epoch`.
    pub(crate) fn observe(&self, jobs: Jobs, epoch: u64) {
        let mut state = self.state.lock().unwrap();
        state.jobs = jobs;
        state.sampled = epoch;
    }

    /// The journal could not be read after admission epoch `epoch`: its last reading stands for it, so the idle clock runs on
    /// what was last known rather than stopping (cl-977).
    pub(crate) fn keep_reading(&self, epoch: u64) {
        self.state.lock().unwrap().sampled = epoch;
    }

    /// The last job end this lifecycle has read.
    pub(crate) fn ended_ms(&self) -> i64 {
        self.state.lock().unwrap().jobs.ended_ms
    }

    /// `POST /v1/keepalive`: restarts the idle clock once; answers the new deadline.
    pub(crate) fn renew(&self) -> Result<i64, Error> {
        self.renew_at(now_ms())
    }

    fn renew_at(&self, now: i64) -> Result<i64, Error> {
        if !self.rental {
            return Ok(0);
        }
        let mut state = self.state.lock().unwrap();
        // Past its deadline while an update holds the release, it isn't released: the keepalive is taken (cl-1236).
        if state.ledger.released || (self.due(&state, now) && !self.working(&state)) {
            return Err(Error::unavailable(
                "machine_released",
                "this rental's idle release is already due or committed",
            ));
        }
        let mut ledger = state.ledger.clone();
        // A real user job running or completed since the keepalive streak started resets the cap.
        if state.jobs.working || state.jobs.ended_ms > ledger.keepalive_streak_start_ms {
            ledger.keepalive_streak_start_ms = 0;
        }
        if ledger.keepalive_streak_start_ms == 0 {
            ledger.keepalive_streak_start_ms = now;
        } else if now.saturating_sub(ledger.keepalive_streak_start_ms) >= self.max_keepalive_extension_ms {
            return Err(Error::unavailable(
                "keepalive_limit_reached",
                "This rental reached the maximum idle keepalive limit without running a job. Submit a run to continue using it, or let it release when idle.",
            ));
        }
        ledger.idle_since_ms = ledger.idle_since_ms.max(now);
        self.save(&ledger).map_err(|e| {
            Error::unavailable("idle_ledger_unwritable", format!("the idle ledger could not be written: {e}"))
        })?;
        self.kept_alive.store(ledger.idle_since_ms, Ordering::Release);
        // One while an update runs is someone waiting on it: its end restarts the clock again (`update_ended`).
        if self.updating.load(Ordering::Acquire) > 0 {
            self.waited.store(true, Ordering::Release);
        }
        state.ledger = ledger;
        crate::activity::status_changed();
        Ok(self.deadline(&state))
    }

    /// When a keepalive last restarted the idle clock, while the clock still counts from it: no job or transfer since, and nothing
    /// working (cl-1193). 0: none.
    pub(crate) fn kept_alive_ms(&self) -> i64 {
        let kept = self.kept_alive.load(Ordering::Acquire);
        if kept == 0 {
            return 0;
        }
        let state = self.state.lock().unwrap();
        match !self.working(&state) && self.idle_end(&state) - self.window() == kept {
            true => kept,
            false => 0,
        }
    }

    /// Calls that may start work, in flight now.
    pub(crate) fn admitted(&self) -> usize {
        self.admissions.load(Ordering::Acquire)
    }

    /// When this machine releases itself or exits if no job comes first. 0: no deadline,
    /// because it is working, or because another computer's controller keeps it up.
    pub(crate) fn deadline_ms(&self) -> i64 {
        match self.kept.load(Ordering::Acquire) {
            true => 0,
            false => self.deadline(&self.state.lock().unwrap()),
        }
    }

    pub(crate) fn released(&self) -> bool {
        self.state.lock().unwrap().ledger.released
    }

    /// Work came between this computer's machine's claim and its stop: it serves on.
    fn reopen(&self) {
        self.state.lock().unwrap().ledger.released = false;
        crate::activity::status_changed();
    }

    /// Takes the release once the idle clock ran out on a current reading. Irreversible but for
    /// `reopen`.
    fn claim(&self) -> io::Result<bool> {
        self.release(true)
    }

    /// Takes the release on a current reading with nothing working, its idle clock or not (`due`).
    fn release(&self, due: bool) -> io::Result<bool> {
        let mut state = self.state.lock().unwrap();
        if state.ledger.released {
            return Ok(true);
        }
        if state.activating || self.working(&state) || (due && !self.due(&state, now_ms())) {
            return Ok(false);
        }
        let mut ledger = state.ledger.clone();
        ledger.released = true;
        self.save(&ledger)?;
        state.ledger = ledger;
        drop(state);
        crate::activity::status_changed();
        Ok(true)
    }
}

/// The Hub's last answer of keys, kept under the machine's state (`lease.json`, 0600) so a
/// restarted machine admits its renter at once; the Hub's next answer replaces it.
#[derive(serde::Serialize, serde::Deserialize)]
struct Lease {
    keys: Vec<String>,
}

/// The keys of the kept lease; none when there is none.
pub(crate) fn kept_lease(state: &std::path::Path) -> Vec<ed25519_dalek::VerifyingKey> {
    use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
    let Ok(raw) = std::fs::read(state.join("lease.json")) else { return vec![] };
    let Ok(lease) = serde_json::from_slice::<Lease>(&raw) else { return vec![] };
    (lease.keys.iter())
        .filter_map(|key| URL_SAFE_NO_PAD.decode(key).ok()?.try_into().ok())
        .filter_map(|raw: [u8; 32]| ed25519_dalek::VerifyingKey::from_bytes(&raw).ok())
        .collect()
}

fn keep_lease(state: &std::path::Path, keys: &[ed25519_dalek::VerifyingKey]) {
    use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
    let lease = Lease { keys: keys.iter().map(|key| URL_SAFE_NO_PAD.encode(key.to_bytes())).collect() };
    let written = serde_json::to_vec(&lease)
        .map_err(io::Error::from)
        .and_then(|raw| super::identity::write_atomic(&state.join("lease.json"), &raw, 0o600));
    if let Err(error) = written {
        tracing::warn!(target: crate::config::MACHINE, "keeping the Hub's lease: {error}");
    }
}

/// Keeps the Hub's authorized keys: asked again at half the lease it names. A rental the Hub has
/// not reached yet is asked again each second: the Hub makes it ready once its pinned machine has
/// read them. While the Hub cannot answer the keys stay as they were, and it is asked again when it
/// said, else after 1 s, doubling to a minute; so while it denies this attempt. A rental the Hub
/// says has ended is asked no more: nothing it says will change that, and it holds no key.
///
/// Coupled to `rental-lifecycle`'s heartbeat: if `rental-lifecycle` exits or stops ticking past
/// 3× the check-in interval (minimum 60s), check-ins pause/stop so TensorHub's silence reaper
/// terminates a wedged pod instead of renewing `machine_seen_at` indefinitely.
pub(crate) async fn keep_authority(
    hub: Arc<Hub>,
    keys: Keys,
    state: PathBuf,
    lifecycle: Arc<Lifecycle>,
) {
    const FIRST: Duration = Duration::from_secs(1);
    const MOST: Duration = Duration::from_secs(60);
    let mut unanswered = FIRST;
    let mut check_in_interval = LIFECYCLE_HEARTBEAT_TICK;
    let mut paused = false;
    loop {
        if lifecycle.lifecycle_exited() {
            tracing::error!(
                target: crate::config::MACHINE,
                "rental lifecycle stopped; stopping Hub check-ins"
            );
            return;
        }
        let max_stale = check_in_stale_limit(check_in_interval);
        if !lifecycle.lifecycle_alive(now_ms(), max_stale.as_millis() as i64) {
            if !std::mem::replace(&mut paused, true) {
                tracing::error!(
                    target: crate::config::MACHINE,
                    stale_s = max_stale.as_secs(),
                    "rental lifecycle stopped ticking; pausing Hub check-ins"
                );
            }
            tokio::time::sleep(LIFECYCLE_HEARTBEAT_TICK).await;
            continue;
        }
        if std::mem::replace(&mut paused, false) {
            tracing::info!(
                target: crate::config::MACHINE,
                "rental lifecycle resumed ticking; resuming Hub check-ins"
            );
        }
        let delay = match hub.authorized_keys().await {
            Ok((current, lease, floor)) => {
                keep_lease(&state, &current);
                keys.renew(current);
                super::speed::floor(floor);
                unanswered = FIRST;
                let next = lease / 2;
                check_in_interval = next.max(FIRST);
                next
            }
            Err(Refusal::Ended) => {
                tracing::error!(target: crate::config::MACHINE, "the Hub says this rental has ended; no new control is admitted, and its keys are asked for no more");
                keep_lease(&state, &[]);
                keys.revoke();
                return;
            }
            Err(Refusal::Denied(why)) => {
                tracing::error!(target: crate::config::MACHINE, "the Hub denied rental authority ({why}); no new control is admitted");
                keep_lease(&state, &[]);
                keys.revoke();
                unanswered = (unanswered * 2).min(MOST);
                unanswered
            }
            Err(Refusal::NotReady) => FIRST,
            Err(Refusal::Transport(_, wait)) => {
                unanswered = (unanswered * 2).min(MOST);
                wait.unwrap_or(unanswered)
            }
        };
        tokio::time::sleep(delay).await;
    }
}

/// Ensures `rental-lifecycle` exit (normal return or panic) is immediately visible to
/// `rental-check-ins`.
struct LifecycleExitGuard(Arc<Lifecycle>);
impl Drop for LifecycleExitGuard {
    fn drop(&mut self) {
        self.0.mark_lifecycle_exited();
    }
}

/// Reads the journal's jobs at each activity and deadline, and releases the rental once 15
/// minutes passed with none. Returns when the Hub accepted the release, or when the rental ended
/// itself at its provider (`provider`, else by stopping) so billing stops: released, it takes no
/// more work, and the Hub has not ended it (`on_its_own`).
pub(crate) async fn release_when_idle(
    lifecycle: Arc<Lifecycle>,
    hub: Arc<Hub>,
    provider: Option<super::provider::ProviderSelf>,
    engine: Arc<crate::execution::Engine>,
) {
    let _exit_guard = LifecycleExitGuard(lifecycle.clone());
    let (mut next_ask, mut unanswered, mut unread) = (0, 2_500, false);
    loop {
        let (seen, epoch) = (engine.activity_epoch(), lifecycle.epoch());
        match engine.jobs(lifecycle.ended_ms()) {
            Ok((working, ended_ms)) => {
                lifecycle.observe(Jobs { working, ended_ms }, epoch);
                unread = false;
            }
            // Its last reading stands, and the idle clock and the release run on it (cl-977): an unreadable journal never holds
            // a rental, and it is read again at the next activity or deadline.
            Err(error) => {
                if !std::mem::replace(&mut unread, true) {
                    tracing::warn!("cannot read this rental's jobs ({error}); its last reading stands, and its idle clock runs on");
                }
                lifecycle.keep_reading(epoch);
            }
        }
        let now = now_ms();
        lifecycle.record_tick(now);
        if now >= next_ask {
            match lifecycle.claim() {
                Ok(true) => match hub.release().await {
                    Ok(()) => {
                        match lifecycle.broken.get() {
                            Some(why) => tracing::info!("broken ({why}); Tensorhub accepted the release"),
                            None => tracing::info!(target: crate::config::MACHINE, "15 minutes without a job; Tensorhub accepted the release"),
                        }
                        return;
                    }
                    // Its rental is over at the Hub, yet the pod is here: only it can end itself.
                    Err(Refusal::Ended) => {
                        tracing::warn!(target: crate::config::MACHINE, "idle, and the Hub says this rental has ended; ending this pod itself");
                        end_itself(provider.as_ref()).await;
                        return;
                    }
                    Err(error) => {
                        tracing::warn!(target: crate::config::MACHINE, "idle release not accepted; retrying without extending the deadline: {error}");
                        unanswered = (unanswered * 2).min(60_000);
                        next_ask = now + match &error {
                            Refusal::Transport(_, Some(wait)) => wait.as_millis() as i64,
                            _ => unanswered,
                        };
                    }
                },
                Ok(false) => (),
                Err(error) => {
                    tracing::warn!("idle release could not be recorded: {error}")
                }
            }
        }
        // Read at each wake, not at each ask: an ask can wait as long as the Hub last said to.
        if lifecycle.released() && on_its_own(hub.contact_ms(), lifecycle.deadline_ms(), lifecycle.grace, now_ms()) {
            tracing::warn!(target: crate::config::MACHINE, "released, and Tensorhub has not ended this rental: silent for a whole idle window, or a whole window past the deadline; ending it itself");
            engine.wipe_ephemeral();
            end_itself(provider.as_ref()).await;
            return;
        }
        // Until work comes or goes, or the next deadline: the idle clock's end, or released, the next ask and ending on its own.
        let next = match lifecycle.released() {
            true => next_ask.min(hub.contact_ms().min(lifecycle.deadline_ms()) + lifecycle.grace),
            false => match lifecycle.deadline_ms() {
                0 => i64::MAX,
                end => end,
            },
        };
        let wait = match next {
            i64::MAX => LIFECYCLE_HEARTBEAT_TICK,
            end => Duration::from_millis((end - now_ms()).max(1000) as u64).min(LIFECYCLE_HEARTBEAT_TICK),
        };
        let engine = engine.clone();
        let _ = tokio::task::spawn_blocking(move || engine.wait_activity(seen, Some(wait))).await;
    }
}

/// This computer's machine through its idle clock: after a third of the window with no work its
/// executors outside the warm sets exit (`release`), after the whole window the machine stops
/// (`stop`, false when work came meanwhile) and this process exits. While `kept` (another
/// computer's controller is authorized to use it, or a warm set member is held here) it stays up,
/// and at the whole window its import-only parents outside the warm sets go instead
/// (`release_parents`). It sleeps until activity or the next deadline.
pub(crate) fn exit_when_idle(
    lifecycle: Arc<Lifecycle>,
    engine: Arc<crate::execution::Engine>,
    release: impl Fn(),
    release_parents: impl Fn(),
    stop: impl Fn() -> io::Result<bool>,
    kept: impl Fn() -> bool,
    rebind: impl Fn() -> bool,
) {
    let (mut released, mut parents_released) = (None, None);
    loop {
        let (seen, epoch) = (engine.activity_epoch(), lifecycle.epoch());
        match engine.jobs(lifecycle.ended_ms()) {
            Ok((working, ended_ms)) => lifecycle.observe(Jobs { working, ended_ms }, epoch),
            Err(error) => {
                tracing::warn!("cannot read this machine's jobs ({error}); its last reading stands");
                lifecycle.keep_reading(epoch);
            }
        }
        let Some(since) = lifecycle.idle_since() else {
            engine.wait_activity(seen, None);
            continue;
        };
        let (now, grace) = (now_ms(), lifecycle.window());
        // Authorized now, on loopback (or the reverse): it exits idle, and starts listening as its
        // controllers need (Calcifer starts it again while one is authorized).
        if rebind() {
            match lifecycle.release(false).and_then(|claimed| Ok(claimed && stop()?)) {
                Ok(true) => {
                    tracing::info!("its controllers changed: it starts again, listening as they need");
                    super::supervise::leave(0);
                }
                Ok(false) => lifecycle.reopen(),
                Err(error) => tracing::warn!("this machine's restart for its controllers: {error}"),
            }
        }
        if now >= since + grace / EXECUTORS_PART && released != Some(since) {
            tracing::info!("idle {} s: its executors end and give back what they hold", (now - since) / 1000);
            release();
            released = Some(since);
        }
        // A broken machine serves no controller: it stops, and its next start checks again.
        let held = kept() && lifecycle.broken.get().is_none();
        if lifecycle.kept.swap(held, Ordering::AcqRel) != held {
            crate::activity::status_changed();
        }
        if now >= since + grace && held && parents_released != Some(since) {
            tracing::info!("idle {} s, kept up for its controllers: its import-only parents end", (now - since) / 1000);
            release_parents();
            parents_released = Some(since);
        }
        if now >= since + grace && !held {
            match lifecycle.claim().and_then(|claimed| Ok(claimed && stop()?)) {
                Ok(true) => {
                    tracing::info!("idle {} s: this machine exits until it is used", (now - since) / 1000);
                    super::supervise::leave(0);
                }
                Ok(false) => lifecycle.reopen(),
                Err(error) => tracing::warn!("this machine's idle exit: {error}"),
            }
        }
        // Kept up past its window, it reads its authorization again a window later.
        let next = match released == Some(since) {
            false => since + grace / EXECUTORS_PART,
            true if now < since + grace => since + grace,
            true => now + grace,
        };
        let wait = (next - now).max(1000);
        engine.wait_activity(seen, Some(Duration::from_millis(wait as u64)));
    }
}

/// Drives an in-process local machine through its idle clock without ever terminating the host
/// process: after a third of the window idle executors exit (`release`), after the whole window
/// either import-only parents exit while `kept` or the service stops (`stop`), notifies
/// `on_idle_stop`, and returns cleanly. Also returns immediately when `shutdown` is set.
#[allow(clippy::too_many_arguments)]
pub(crate) fn drive_in_process(
    lifecycle: Arc<Lifecycle>,
    engine: Arc<crate::execution::Engine>,
    shutdown: Arc<AtomicBool>,
    release: impl Fn(),
    release_parents: impl Fn(),
    stop: impl Fn() -> io::Result<bool>,
    kept: impl Fn() -> bool,
    on_idle_stop: impl FnOnce(),
) {
    let (mut released, mut parents_released) = (None, None);
    let mut on_idle_stop = Some(on_idle_stop);
    while !shutdown.load(Ordering::Acquire) {
        let (seen, epoch) = (engine.activity_epoch(), lifecycle.epoch());
        if shutdown.load(Ordering::Acquire) {
            return;
        }
        match engine.jobs(lifecycle.ended_ms()) {
            Ok((working, ended_ms)) => lifecycle.observe(Jobs { working, ended_ms }, epoch),
            Err(error) => {
                tracing::warn!("cannot read this machine's jobs ({error}); its last reading stands");
                lifecycle.keep_reading(epoch);
            }
        }
        let Some(since) = lifecycle.idle_since() else {
            if shutdown.load(Ordering::Acquire) {
                return;
            }
            engine.wait_activity(seen, None);
            continue;
        };
        let (now, grace) = (now_ms(), lifecycle.window());
        if now >= since + grace / EXECUTORS_PART && released != Some(since) {
            tracing::info!("idle {} s: its executors end and give back what they hold", (now - since) / 1000);
            release();
            released = Some(since);
        }
        let held = kept() && lifecycle.broken.get().is_none();
        if lifecycle.kept.swap(held, Ordering::AcqRel) != held {
            crate::activity::status_changed();
        }
        if now >= since + grace && held && parents_released != Some(since) {
            tracing::info!("idle {} s, kept up for its controllers: its import-only parents end", (now - since) / 1000);
            release_parents();
            parents_released = Some(since);
        }
        if now >= since + grace && !held {
            match lifecycle.claim().and_then(|claimed| Ok(claimed && stop()?)) {
                Ok(true) => {
                    tracing::info!("idle {} s: this in-process machine stops until it is used", (now - since) / 1000);
                    // Mark the host stopped synchronously before invoking `on_idle_stop` so
                    // `InProcessHost::is_stopped()` immediately reflects that this host is down
                    // during async teardown.
                    shutdown.store(true, Ordering::Release);
                    if let Some(callback) = on_idle_stop.take() {
                        callback();
                    }
                    return;
                }
                Ok(false) => lifecycle.reopen(),
                Err(error) => tracing::warn!("this machine's idle stop: {error}"),
            }
        }
        let next = match released == Some(since) {
            false => since + grace / EXECUTORS_PART,
            true if now < since + grace => since + grace,
            true => now + grace,
        };
        let wait = (next - now).max(1000);
        if shutdown.load(Ordering::Acquire) {
            return;
        }
        engine.wait_activity(seen, Some(Duration::from_millis(wait as u64)));
    }
}

/// A released rental the Hub has not ended ends itself once the Hub has said nothing for a whole
/// idle window, whenever that silence began (at the deadline when it began before the window), and
/// at the latest one window past its deadline, whatever the Hub says meanwhile.
fn on_its_own(contact_ms: i64, deadline_ms: i64, grace: i64, now: i64) -> bool {
    now >= contact_ms.min(deadline_ms) + grace
}

/// Ends this pod at its provider, asking until the provider takes it (cl-977): returns only without a provider credential, when
/// stopping is all it can do.
async fn end_itself(provider: Option<&super::provider::ProviderSelf>) {
    match provider {
        Some(provider) => provider.end_until_gone().await,
        None => tracing::error!("no provider credential; stopping"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn open_rental(path: PathBuf, grace: i64, max_keepalive_ms: i64) -> Arc<Lifecycle> {
        let mut lifecycle = Arc::try_unwrap(
            Lifecycle::open(path, true, true, grace).expect("open rental lifecycle"),
        )
        .ok()
        .expect("unique lifecycle");
        lifecycle.max_keepalive_extension_ms = max_keepalive_ms;
        Arc::new(lifecycle)
    }

    #[test]
    fn lifecycle_heartbeat_detects_stale_and_exited_states() {
        let dir = tempfile::tempdir().unwrap();
        let lifecycle = Lifecycle::open(dir.path().join("idle.json"), true, true, IDLE_GRACE_MS).unwrap();
        let t0 = 1_000_000;
        lifecycle.record_tick(t0);

        assert!(lifecycle.lifecycle_alive(t0, 60_000));
        assert!(lifecycle.lifecycle_alive(t0 + 60_000, 60_000));
        assert!(!lifecycle.lifecycle_alive(t0 + 60_001, 60_000));

        // Recording a fresh tick restores liveness.
        lifecycle.record_tick(t0 + 65_000);
        assert!(lifecycle.lifecycle_alive(t0 + 70_000, 60_000));

        // Marking exited permanently fails liveness regardless of tick freshness.
        lifecycle.mark_lifecycle_exited();
        assert!(lifecycle.lifecycle_exited());
        assert!(!lifecycle.lifecycle_alive(t0 + 65_000, 60_000));
    }

    #[test]
    fn check_in_stale_limit_scales_and_floors() {
        assert_eq!(
            check_in_stale_limit(Duration::from_secs(15)),
            LIFECYCLE_HEARTBEAT_MIN_STALE
        );
        assert_eq!(
            check_in_stale_limit(Duration::from_secs(30)),
            Duration::from_secs(90)
        );
    }

    #[test]
    fn keepalive_ceiling_caps_consecutive_idle_renewals_and_resets_after_job() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("idle.json");
        let grace = 900_000; // 15 min
        let cap = 3_600_000; // 60 min
        let lifecycle = open_rental(path.clone(), grace, cap);
        let t0 = lifecycle.state.lock().unwrap().ledger.idle_since_ms;

        // Repeated keepalives within the 60-minute cap succeed (spaced < 15m grace).
        assert!(lifecycle.renew_at(t0 + 600_000).is_ok()); // streak starts at t0 + 10m
        assert!(lifecycle.renew_at(t0 + 1_200_000).is_ok()); // +10m (10m in streak)
        assert!(lifecycle.renew_at(t0 + 1_800_000).is_ok()); // +10m (20m in streak)
        assert!(lifecycle.renew_at(t0 + 2_400_000).is_ok()); // +10m (30m in streak)
        assert!(lifecycle.renew_at(t0 + 3_000_000).is_ok()); // +10m (40m in streak)
        assert!(lifecycle.renew_at(t0 + 3_600_000).is_ok()); // +10m (50m in streak)
        assert!(lifecycle.renew_at(t0 + 4_199_999).is_ok()); // +9m59.999s (59m59.999s in streak)

        // Once 60 minutes have elapsed since streak start without a real job, keepalive is refused.
        let err = lifecycle
            .renew_at(t0 + 4_200_000)
            .expect_err("keepalive past cap must be refused");
        assert_eq!(err.code, "keepalive_limit_reached");

        // Persisted streak survives a pod restart (`fresh = false`).
        let mut reopened = Arc::try_unwrap(
            Lifecycle::open(path, true, false, grace).expect("reopen rental lifecycle"),
        )
        .ok()
        .expect("unique reopened lifecycle");
        reopened.max_keepalive_extension_ms = cap;
        let reopened = Arc::new(reopened);
        let err = reopened
            .renew_at(t0 + 4_200_001)
            .expect_err("persisted keepalive cap must survive restart");
        assert_eq!(err.code, "keepalive_limit_reached");

        // Once a real user job completes after the streak started, the keepalive cap resets.
        let epoch = reopened.epoch();
        reopened.observe(
            Jobs {
                working: false,
                ended_ms: t0 + 4_250_000,
            },
            epoch,
        );
        let deadline = reopened
            .renew_at(t0 + 4_300_000)
            .expect("keepalive allowed again after real job");
        assert_eq!(deadline, t0 + 4_300_000 + grace);
    }

    #[test]
    fn parse_keepalive_max_extension_defaults_floors_and_overrides() {
        assert_eq!(
            parse_keepalive_max_extension_ms(None),
            DEFAULT_KEEPALIVE_MAX_EXTENSION_S * 1_000
        );
        assert_eq!(
            parse_keepalive_max_extension_ms(Some("0")),
            DEFAULT_KEEPALIVE_MAX_EXTENSION_S * 1_000
        );
        assert_eq!(
            parse_keepalive_max_extension_ms(Some("-10")),
            DEFAULT_KEEPALIVE_MAX_EXTENSION_S * 1_000
        );
        assert_eq!(
            parse_keepalive_max_extension_ms(Some("15")),
            MIN_KEEPALIVE_MAX_EXTENSION_S * 1_000
        );
        assert_eq!(parse_keepalive_max_extension_ms(Some("7200")), 7_200_000);
    }
}
