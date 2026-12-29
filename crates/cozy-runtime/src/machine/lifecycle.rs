//! The machine's idle clock. A rental releases itself after 15 minutes with no job queued for it
//! or running on it, used or not (owner ruling 2026-10-10); every run asked of it is a job (a
//! call, a job, a warm-up, an upload); an explicit keepalive restarts that clock once. An update
//! is no use (cl-1203: an RC follower's updates every few minutes kept hougetsu up for hours): it
//! holds the release while it runs and restarts nothing, unless a keepalive says someone waits on
//! it (a run Calcifer holds for it, cl-1236): then its end restarts it. The clock is durable state, never a
//! sample held in memory: the journal's last job end, the ledger's persisted last job end
//! (cl-1423, for restarts where sealed/encrypted journals are locked on boot), and the ledger's
//! idle start (this rental's first boot, or a keepalive), so restarts and updates neither shorten
//! nor lose it. This computer's machine counts the same clock from its start: after 5 minutes its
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
use api::{error::Error, machine::Broken};

/// The idle window, `RentalIdleTimeoutSeconds` in the CLI.
/// Category (d) owner ruling (2026-10-10 / Q18 default): 15-minute machine idle, 5-minute local executor idle.
pub(crate) const IDLE_GRACE_MS: i64 = 900_000;
/// This computer's machine's executors exit after this part of its idle window (5 minutes).
const EXECUTORS_PART: i64 = 3;
/// Maximum interval between `rental-lifecycle` heartbeat ticks while waiting for activity.
const LIFECYCLE_HEARTBEAT_TICK: Duration = Duration::from_secs(15);
/// Minimum silence window before `rental-check-ins` considers `rental-lifecycle` wedged.
const LIFECYCLE_HEARTBEAT_MIN_STALE: Duration = Duration::from_secs(60);
/// Continuous NVML driver-call wedge duration before `SIGKILL`ing active GPU runtimes (`cl-1435`).
pub(crate) const NVML_WEDGE_KILL_RUNTIME_SECS: u64 = 60;
/// Continuous NVML driver-call wedge duration before marking the machine broken, stopping
/// TensorHub check-ins, and forcing rental release (`cl-1435`).
pub(crate) const NVML_WEDGE_BROKEN_SECS: u64 = 120;
const NVML_WEDGE_KILL_RUNTIME_MS: i64 = (NVML_WEDGE_KILL_RUNTIME_SECS * 1000) as i64;
const NVML_WEDGE_BROKEN_MS: i64 = (NVML_WEDGE_BROKEN_SECS * 1000) as i64;

/// Action emitted by [`NvmlWedgeWatchdog::check`] when the background NVML sampler remains stuck
/// inside a single NVIDIA driver call (`os_acquire_rwlock_read`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NvmlWedgeAction {
    None,
    /// Stage 1 (>= 60 s wedged): non-blockingly `SIGKILL` all active GPU runtime/executor children
    /// so a livelocked CUDA/VMM job releases the NVIDIA kernel driver.
    KillRuntimes { wedged_secs: u64 },
    /// Stage 2 (>= 120 s wedged): the host GPU/driver remained wedged even after killing runtimes;
    /// mark the machine broken, stop TensorHub liveness check-ins, and force rental release.
    MarkBrokenAndRelease { wedged_secs: u64 },
}

/// Deterministic two-stage state machine detecting wedged NVIDIA kernel driver calls (`cl-1435`).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct NvmlWedgeWatchdog {
    episode_since_ms: i64,
    killed: bool,
    escalated: bool,
}

impl NvmlWedgeWatchdog {
    pub(crate) const fn new() -> Self {
        Self {
            episode_since_ms: 0,
            killed: false,
            escalated: false,
        }
    }

    /// Evaluate the current NVML in-flight timestamp (`0` when healthy/idle) at `now_ms`.
    pub(crate) fn check(&mut self, in_flight_since_ms: i64, now_ms: i64) -> NvmlWedgeAction {
        if in_flight_since_ms <= 0 {
            self.episode_since_ms = 0;
            self.killed = false;
            self.escalated = false;
            return NvmlWedgeAction::None;
        }
        if in_flight_since_ms != self.episode_since_ms {
            self.episode_since_ms = in_flight_since_ms;
            self.killed = false;
            self.escalated = false;
        }
        let age_ms = now_ms.saturating_sub(in_flight_since_ms).max(0);
        let wedged_secs = (age_ms / 1000) as u64;
        if !self.killed && age_ms >= NVML_WEDGE_KILL_RUNTIME_MS {
            self.killed = true;
            return NvmlWedgeAction::KillRuntimes { wedged_secs };
        }
        if self.killed && !self.escalated && age_ms >= NVML_WEDGE_BROKEN_MS {
            self.escalated = true;
            return NvmlWedgeAction::MarkBrokenAndRelease { wedged_secs };
        }
        NvmlWedgeAction::None
    }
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
    /// When the last real job ended (unix ms), persisted so restarts with sealed/locked journals
    /// (where `engine.jobs(0)` cannot inspect encrypted scopes on boot) retain the true idle
    /// baseline instead of falling back to `idle_since_ms` and releasing immediately (cl-1423).
    last_job_ended_ms: i64,
    /// When the current consecutive streak of idle keepalive renewals (without a real job ending
    /// since) began (unix ms). Cleared once a real job runs or completes.
    keepalive_streak_start_ms: i64,
    released: bool,
}

#[derive(Clone)]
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
    /// It keeps projects: left unused it goes to sleep, and its rental goes on (`release_when_idle`).
    sleeps: AtomicBool,
    rental: bool,
    /// When `true` (`--gpu-arbiter-socket`), sleep and park lifecycle is owned by the external
    /// arbiter (`ParkNow` / `--idle-exit-secs`), so any stale `idle.json` is unlinked on boot and
    /// the engine's autonomous idle-release timer is bypassed while broken-driver release remains
    /// active.
    arbiter_managed: bool,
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
    /// Last unix-ms timestamp observed by `rental-lifecycle`'s loop so `rental-check-ins` can
    /// detect a wedged lifecycle thread and stop renewing liveness at TensorHub.
    lifecycle_tick_ms: AtomicI64,
    /// Set to true if `rental-lifecycle` exits or panics.
    lifecycle_exited: AtomicBool,
    /// Set to true once the NVML-wedge watchdog determines the host GPU driver is permanently
    /// wedged (>120 s unresponsive): stops Hub check-ins and forces rental release even if dead
    /// child processes remain stuck in kernel `D` state (`cl-1435`).
    driver_wedged: AtomicBool,
    /// Called when an activation starts or ends without its restart (the runs it holds change),
    /// and when an admission or a follower lets go: the idle clock may start.
    changed: std::sync::OnceLock<Box<dyn Fn() + Send + Sync>>,
    /// Why nothing can run here (cl-977): new work is refused, and a rental releases itself once nothing works there.
    broken: std::sync::OnceLock<Broken>,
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
pub(crate) struct Activation {
    lifecycle: Arc<Lifecycle>,
    restarts: bool,
}
impl Activation {
    /// Closes admission under the lock `admit` takes: a call is either admitted (and counted)
    /// before this or refused after it, never accepted while the service exits.
    pub(crate) fn close(&self) {
        self.lifecycle.state.lock().unwrap().activating = true;
        self.lifecycle.changed();
    }
    /// The service restarts: what it holds starts after that, however long the service still goes on.
    pub(crate) fn until_restart(mut self) {
        self.restarts = true;
    }
}
impl Drop for Activation {
    fn drop(&mut self) {
        if self.restarts {
            return;
        }
        let mut state = self.lifecycle.state.lock().unwrap();
        (state.holding, state.activating) = (false, false);
        drop(state);
        self.lifecycle.changed();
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
        Self::open_with_arbiter(path, rental, fresh, grace, false)
    }

    /// Open the machine's idle lifecycle ledger with explicit arbiter-managed mode.
    ///
    /// When `arbiter_managed` is `true` (`--gpu-arbiter-socket`), sleep and park lifecycle is
    /// owned by the external arbiter: any stale `idle.json` left inside a persistent volume across
    /// park/wake cycles is removed on boot and the engine's autonomous idle-release timer is
    /// bypassed (broken/wedged-driver release stays active).
    pub(crate) fn open_with_arbiter(
        path: PathBuf,
        rental: bool,
        fresh: bool,
        grace: i64,
        arbiter_managed: bool,
    ) -> io::Result<Arc<Self>> {
        let mut ledger: Ledger = if arbiter_managed {
            match std::fs::remove_file(&path) {
                Ok(()) => tracing::info!(
                    target: crate::config::MACHINE,
                    path = %path.display(),
                    "removed stale idle.json on arbiter-managed boot"
                ),
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => tracing::warn!(
                    target: crate::config::MACHINE,
                    path = %path.display(),
                    "failed to remove stale idle.json on arbiter-managed boot: {e}"
                ),
            }
            Ledger::default()
        } else {
            let fresh = fresh || !rental;
            match std::fs::read(&path) {
                // Unreadable, the idle clock starts over: at worst a rental waits one more grace.
                Ok(raw) if !fresh => serde_json::from_slice(&raw).unwrap_or_else(|e| {
                    tracing::warn!("the idle ledger is unreadable, so the idle clock starts over: {e}");
                    Ledger::default()
                }),
                Ok(_) => Ledger::default(),
                Err(e) if e.kind() == io::ErrorKind::NotFound => Ledger::default(),
                Err(e) => return Err(e),
            }
        };
        if ledger.idle_since_ms == 0 {
            ledger.idle_since_ms = now_ms();
        }
        let initial_ended_ms = ledger.last_job_ended_ms;
        let lifecycle = Arc::new(Self {
            rental,
            arbiter_managed,
            grace,
            path,
            state: Mutex::new(State {
                ledger,
                jobs: Jobs { working: false, ended_ms: initial_ended_ms },
                sampled: 0,
                holding: false,
                activating: false,
            }),
            sleeps: AtomicBool::new(false),
            admissions: AtomicUsize::new(0),
            epoch: AtomicU64::new(0),
            following: AtomicUsize::new(0),
            updating: AtomicUsize::new(0),
            waited: AtomicBool::new(false),
            kept: AtomicBool::new(false),
            transferred: AtomicI64::new(0),
            kept_alive: AtomicI64::new(0),
            lifecycle_tick_ms: AtomicI64::new(now_ms()),
            lifecycle_exited: AtomicBool::new(false),
            driver_wedged: AtomicBool::new(false),
            changed: Default::default(),
            broken: Default::default(),
        });
        lifecycle.save(&lifecycle.state.lock().unwrap().ledger)?;
        Ok(lifecycle)
    }

    fn save(&self, ledger: &Ledger) -> io::Result<()> {
        if self.arbiter_managed {
            return Ok(());
        }
        super::identity::write_atomic(&self.path, &serde_json::to_vec(ledger)?, 0o600)
    }

    /// When the idle clock runs out: 15 minutes after the latest of its start, the last job's end
    /// (live or persisted in the ledger) and the last bytes an output read or an upload moved.
    fn idle_end(&self, state: &State) -> i64 {
        let used = state
            .jobs
            .ended_ms
            .max(state.ledger.last_job_ended_ms)
            .max(self.transferred.load(Ordering::Acquire));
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
    pub(crate) fn broken(&self, why: Broken) {
        let _ = self.broken.set(why);
        self.changed();
        crate::activity::status_changed();
    }

    /// Returns the recorded broken reason, if any (exposed on `/v1/status` even when latched at runtime).
    pub(crate) fn broken_reason(&self) -> Option<Broken> {
        self.broken.get().cloned()
    }

    /// Permanently mark this machine broken due to a wedged GPU driver (`cl-1435`): stops Hub
    /// liveness check-ins, refuses all new work, and allows forced rental release even if a dead
    /// runtime process stays stuck in uninterruptible kernel sleep.
    pub(crate) fn mark_driver_wedged(&self, why: &str) {
        self.driver_wedged.store(true, Ordering::Release);
        self.broken(Broken { code: "gpu_driver_wedged".into(), message: why.to_owned() });
    }

    /// Whether the host GPU driver has been latched as permanently wedged (`cl-1435`).
    pub(crate) fn driver_wedged(&self) -> bool {
        self.driver_wedged.load(Ordering::Acquire)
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
        if state.ledger.released {
            return true;
        }
        if self.arbiter_managed && self.broken.get().is_none() {
            return false;
        }
        !state.jobs.working && now >= self.idle_end(state)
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

    /// The deadline a caller is told: none (0) while working or when arbiter-managed.
    fn deadline(&self, state: &State) -> i64 {
        if self.arbiter_managed && self.broken.get().is_none() && !state.ledger.released {
            return 0;
        }
        match self.working(state) && !state.ledger.released {
            true => 0,
            false => self.idle_end(state),
        }
    }

    /// When the idle clock started, as last read: none while working, activating or released.
    fn idle_since(&self) -> Option<i64> {
        self.idle_since_by(&self.state.lock().unwrap())
    }
    fn idle_since_by(&self, state: &State) -> Option<i64> {
        let idle = !self.working(state) && !state.activating && !state.ledger.released;
        idle.then(|| self.idle_end(state) - self.window())
    }

    /// How long nothing has used this machine, with `jobs` read just now, after admission epoch `epoch`: no job, no request that may
    /// bring one, no bytes that moved. None while something does.
    pub(crate) fn unused_for(&self, jobs: Jobs, epoch: u64) -> Option<Duration> {
        let mut state = self.state.lock().unwrap().clone();
        state.jobs = Jobs { working: jobs.working, ended_ms: jobs.ended_ms.max(state.jobs.ended_ms) };
        state.sampled = epoch;
        let since = self.idle_since_by(&state)?;
        Some(Duration::from_millis((now_ms() - since).max(0) as u64))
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
        if let Some(Broken { message: why, .. }) = self.broken.get() {
            let then = match self.rental {
                true => "it releases itself",
                false => "it stops after 2 idle minutes, and its next use starts it and checks again",
            };
            return Err(Error::unavailable("machine_broken", format!("this machine is broken: {why}; {then}")));
        }
        // This computer's machine past its deadline but not yet exiting takes the call.
        if state.ledger.released || (self.rental && self.due(&state, now_ms())) {
            let minutes = self.grace / 60_000;
            return Err(match self.sleeps.load(Ordering::Acquire) {
                true => Error::unavailable("machine_sleeps", format!("this machine went to sleep after {minutes} minutes unused; its next start takes this")),
                false => Error::unavailable("machine_released", format!("this machine released itself after {minutes} minutes idle")),
            });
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
        Ok(Activation { lifecycle: self.clone(), restarts: false })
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
        let ended_ms = jobs
            .ended_ms
            .max(state.jobs.ended_ms)
            .max(state.ledger.last_job_ended_ms);
        state.jobs = Jobs { working: jobs.working, ended_ms };
        state.sampled = epoch;
        // Persist newly observed job completions (and clear any idle keepalive streak when real
        // work ran) so restarts with sealed/locked journals retain the true idle baseline without
        // storing any secret, prompt, or project metadata (cl-1423).
        if ended_ms > state.ledger.last_job_ended_ms
            || (jobs.working && state.ledger.keepalive_streak_start_ms != 0)
        {
            let mut ledger = state.ledger.clone();
            ledger.last_job_ended_ms = ledger.last_job_ended_ms.max(ended_ms);
            ledger.keepalive_streak_start_ms = 0;
            // This computer's machine is never let go for idling: its ledger is kept in memory.
            match if self.rental { self.save(&ledger) } else { Ok(()) } {
                Ok(()) => state.ledger = ledger,
                Err(error) => tracing::warn!("the idle ledger could not record job activity: {error}"),
            }
        }
    }

    /// The journal could not be read after admission epoch `epoch`: its last reading stands for it, so the idle clock runs on
    /// what was last known rather than stopping (cl-977).
    pub(crate) fn keep_reading(&self, epoch: u64) {
        self.state.lock().unwrap().sampled = epoch;
    }

    /// The last job end this lifecycle has read (or restored from the durable ledger).
    pub(crate) fn ended_ms(&self) -> i64 {
        let state = self.state.lock().unwrap();
        state.jobs.ended_ms.max(state.ledger.last_job_ended_ms)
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
            return Err(match self.sleeps.load(Ordering::Acquire) {
                true => Error::unavailable("machine_sleeps", "this machine is going to sleep"),
                false => Error::unavailable("machine_released", "this rental's idle release is already due or committed"),
            });
        }
        let mut ledger = state.ledger.clone();
        // Rentals run as long as needed while actively kept alive; the 15-minute idle rule
        // releases them once keepalives stop (cl-1376: no magic 60-min keepalive ceiling).
        ledger.keepalive_streak_start_ms = 0;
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

    /// Its rental ends with it. One that only goes to sleep doesn't say so: its controller would wait for that end.
    pub(crate) fn gives_up_its_rental(&self) -> bool {
        !self.sleeps.load(Ordering::Acquire) && self.released()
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

    #[cfg(test)]
    fn claim_at(&self, now: i64) -> io::Result<bool> {
        self.release_at(true, now)
    }

    /// Force-claims rental release once the host GPU driver is latched as permanently wedged
    /// (`cl-1435`), even when the journal still considers a wedged run `working`.
    pub(crate) fn claim_for_broken_driver(&self) -> io::Result<bool> {
        if !self.driver_wedged() {
            return Ok(false);
        }
        let mut state = self.state.lock().unwrap();
        if state.ledger.released {
            return Ok(true);
        }
        let mut ledger = state.ledger.clone();
        ledger.released = true;
        self.save(&ledger)?;
        state.ledger = ledger;
        drop(state);
        crate::activity::status_changed();
        Ok(true)
    }

    /// Takes the release on a current reading with nothing working, its idle clock or not (`due`).
    fn release(&self, due: bool) -> io::Result<bool> {
        self.release_at(due, now_ms())
    }

    fn release_at(&self, due: bool, now: i64) -> io::Result<bool> {
        let mut state = self.state.lock().unwrap();
        if state.ledger.released {
            return Ok(true);
        }
        if state.activating || self.working(&state) || (due && !self.due(&state, now)) {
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
pub(crate) fn kept_lease(state: &std::path::Path) -> Vec<api::machine::capability::MlDsa65VerifyingKey> {
    use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
    let Ok(raw) = std::fs::read(state.join("lease.json")) else { return vec![] };
    let Ok(lease) = serde_json::from_slice::<Lease>(&raw) else { return vec![] };
    (lease.keys.iter())
        .filter_map(|key| URL_SAFE_NO_PAD.decode(key).ok())
        .filter_map(|raw| api::machine::capability::MlDsa65VerifyingKey::from_bytes(&raw).ok())
        .collect()
}

fn keep_lease(state: &std::path::Path, keys: &[api::machine::capability::MlDsa65VerifyingKey]) {
    use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
    let lease = Lease { keys: keys.iter().map(|key| URL_SAFE_NO_PAD.encode(key.as_bytes())).collect() };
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
        if lifecycle.driver_wedged()
            || platform::gpu::nvml_wedge_age_ms(now_ms()) >= NVML_WEDGE_BROKEN_MS as u64
        {
            tracing::error!(
                target: crate::config::MACHINE,
                "GPU driver wedged (NVML unresponsive >{}s); stopping Hub check-ins so Tensorhub releases this rental",
                NVML_WEDGE_BROKEN_SECS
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
/// more work, and the Hub has not ended it (`on_its_own`). One that keeps projects asks for no release: it returns, and so leaves.
pub(crate) async fn release_when_idle(
    lifecycle: Arc<Lifecycle>,
    hub: Arc<Hub>,
    provider: Option<super::provider::ProviderSelf>,
    engine: Arc<crate::execution::Engine>,
    kill_runtimes: impl Fn(&str) -> usize,
) {
    // It only leaves. Its rental goes on, with what its projects have here, until its person ends it: whoever started it starts it again.
    let keeps = engine.sealed_vault().is_some_and(|vault| vault.keeps());
    lifecycle.sleeps.store(keeps, Ordering::Release);
    let _exit_guard = LifecycleExitGuard(lifecycle.clone());
    let (mut next_ask, mut unanswered, mut unread) = (0, 2_500, false);
    let mut nvml_watchdog = NvmlWedgeWatchdog::new();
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
        match nvml_watchdog.check(platform::gpu::nvml_in_flight_since_ms(), now) {
            NvmlWedgeAction::None => {}
            NvmlWedgeAction::KillRuntimes { wedged_secs } => {
                let reason = format!(
                    "NVIDIA driver wedged (NVML unresponsive for {wedged_secs}s); killed active GPU runtime process(es)"
                );
                let killed = kill_runtimes(&reason);
                tracing::error!(
                    target: crate::config::MACHINE,
                    wedged_secs,
                    killed,
                    "{reason}"
                );
            }
            NvmlWedgeAction::MarkBrokenAndRelease { wedged_secs } => {
                let reason = format!(
                    "GPU driver wedged (NVML unresponsive >{NVML_WEDGE_BROKEN_SECS}s)"
                );
                tracing::error!(
                    target: crate::config::MACHINE,
                    wedged_secs,
                    "{reason}; marking machine broken, stopping Hub check-ins, and forcing rental release"
                );
                lifecycle.mark_driver_wedged(&reason);
                next_ask = 0;
            }
        }
        if now >= next_ask {
            let claimed = if lifecycle.driver_wedged() {
                lifecycle.claim_for_broken_driver()
            } else {
                lifecycle.claim()
            };
            match claimed {
                Ok(true) if keeps => {
                    match lifecycle.broken.get() {
                        Some(Broken { message: why, .. }) => tracing::error!(target: crate::config::MACHINE, "broken ({why}): this machine leaves, and keeps its projects"),
                        None => tracing::info!(target: crate::config::MACHINE, "{} minutes without a job: this machine leaves, and keeps its projects", lifecycle.grace / 60_000),
                    }
                    return;
                }
                Ok(true) => match hub.release(lifecycle.broken.get().map(|why| why.code.as_str())).await {
                    Ok(()) => {
                        match lifecycle.broken.get() {
                            Some(Broken { message: why, .. }) => tracing::info!("broken ({why}); Tensorhub accepted the release"),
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
/// It sleeps until activity or the next deadline. Without `ends_idle` nothing is released and it never exits for being idle: another
/// program decides that (`--gpu-arbiter-socket`).
pub(crate) fn exit_when_idle(
    lifecycle: Arc<Lifecycle>,
    engine: Arc<crate::execution::Engine>,
    release: impl Fn(),
    stop: impl Fn() -> io::Result<bool>,
    ends_idle: bool,
    kept: impl Fn() -> bool,
    rebind: impl Fn() -> bool,
    kill_runtimes: impl Fn(&str) -> usize,
) {
    let mut released = None;
    let mut nvml_watchdog = NvmlWedgeWatchdog::new();
    loop {
        let (seen, epoch) = (engine.activity_epoch(), lifecycle.epoch());
        match engine.jobs(lifecycle.ended_ms()) {
            Ok((working, ended_ms)) => lifecycle.observe(Jobs { working, ended_ms }, epoch),
            Err(error) => {
                tracing::warn!("cannot read this machine's jobs ({error}); its last reading stands");
                lifecycle.keep_reading(epoch);
            }
        }
        let now_tick = now_ms();
        match nvml_watchdog.check(platform::gpu::nvml_in_flight_since_ms(), now_tick) {
            NvmlWedgeAction::None => {}
            NvmlWedgeAction::KillRuntimes { wedged_secs } => {
                let reason = format!(
                    "NVIDIA driver wedged (NVML unresponsive for {wedged_secs}s); killed active GPU runtime process(es)"
                );
                let killed = kill_runtimes(&reason);
                tracing::error!(wedged_secs, killed, "{reason}");
            }
            NvmlWedgeAction::MarkBrokenAndRelease { wedged_secs } => {
                let reason = format!(
                    "GPU driver wedged (NVML unresponsive >{NVML_WEDGE_BROKEN_SECS}s)"
                );
                tracing::error!(wedged_secs, "{reason}; marking local machine broken");
                lifecycle.mark_driver_wedged(&reason);
            }
        }
        let Some(since) = lifecycle.idle_since() else {
            engine.wait_activity(seen, Some(LIFECYCLE_HEARTBEAT_TICK));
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
            if ends_idle {
                tracing::info!("idle {} s: its executors end and give back what they hold", (now - since) / 1000);
                release();
            }
            released = Some(since);
        }
        // A broken machine serves no controller: it stops, and its next start checks again.
        let held = kept() && lifecycle.broken.get().is_none();
        if lifecycle.kept.swap(held, Ordering::AcqRel) != held {
            crate::activity::status_changed();
        }
        if ends_idle && now >= since + grace && !held {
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
/// process: after a third of the window idle executors exit (`release`), and after the whole window
/// when not `kept` the service stops (`stop`), notifies `on_idle_stop`, and returns cleanly.
/// Also returns immediately when `shutdown` is set.
#[allow(clippy::too_many_arguments)]
pub(crate) fn drive_in_process(
    lifecycle: Arc<Lifecycle>,
    engine: Arc<crate::execution::Engine>,
    shutdown: Arc<AtomicBool>,
    release: impl Fn(),
    stop: impl Fn() -> io::Result<bool>,
    kept: impl Fn() -> bool,
    on_idle_stop: impl FnOnce(),
) {
    let mut released = None;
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

    /// For `--idle-exit-secs`: the time counts from the last job's end and from the last bytes read, not while either goes on (cr-721).
    #[test]
    fn a_machine_is_unused_from_its_last_job_or_bytes_on() {
        let dir = tempfile::tempdir().unwrap();
        for rental in [false, true] {
            let lifecycle = Lifecycle::open(dir.path().join(format!("{rental}.json")), rental, true, 900_000).unwrap();
            let long_ago = now_ms() - 600_000;
            lifecycle.state.lock().unwrap().ledger.idle_since_ms = long_ago;
            let secs = |working, ended_ms| lifecycle.unused_for(Jobs { working, ended_ms }, lifecycle.epoch()).map(|unused| unused.as_secs());
            assert!(secs(false, 0).unwrap() >= 600);
            assert_eq!(secs(true, 0), None);
            assert!((100..160).contains(&secs(false, now_ms() - 100_000).unwrap()));
            // A request that may bring a job: also once it's through, if the jobs were read before.
            let before = lifecycle.epoch();
            let admission = lifecycle.admit().unwrap();
            assert_eq!(secs(false, 0), None);
            drop(admission);
            assert_eq!(lifecycle.unused_for(Jobs::default(), before), None);
            assert!(secs(false, 0).unwrap() >= 600);
            // A result is being fetched.
            lifecycle.transferred();
            assert!(secs(false, now_ms() - 100_000).unwrap() < 60);
        }
    }

    #[test]
    fn only_a_machine_that_keeps_nothing_says_that_its_rental_ends() {
        for (keeps, code) in [(false, "machine_released"), (true, "machine_sleeps")] {
            let dir = tempfile::tempdir().unwrap();
            let lifecycle = Lifecycle::open(dir.path().join("idle.json"), true, true, 900_000).unwrap();
            lifecycle.sleeps.store(keeps, Ordering::Release);
            let late = now_ms() + 1_000_000;
            assert!(lifecycle.claim_at(late).unwrap() && lifecycle.released());
            assert_eq!(lifecycle.gives_up_its_rental(), !keeps);
            assert_eq!(lifecycle.admit().err().unwrap().code, code);
            assert_eq!(lifecycle.renew_at(late).unwrap_err().code, code);
        }
    }

    #[test]
    fn keepalive_continues_past_60_minutes_while_renewed_and_releases_when_idle() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("idle.json");
        let grace = 900_000; // 15 min
        let lifecycle = Lifecycle::open(path, true, true, grace).expect("open rental lifecycle");
        let t0 = lifecycle.state.lock().unwrap().ledger.idle_since_ms;

        // Renewing every 10 min for 2 hours keeps the rental alive (cl-1376: no 60-min cap).
        for step in 1..=12 {
            let at = t0 + step * 600_000;
            let deadline = lifecycle.renew_at(at).expect("keepalive must succeed past 60 min");
            assert_eq!(deadline, at + grace);
        }

        // Once keepalives stop for 15 minutes, the idle rule triggers cleanly.
        let err = lifecycle
            .renew_at(t0 + 12 * 600_000 + grace)
            .expect_err("idle release due after 15 min without keepalive");
        assert_eq!(err.code, "machine_released");
    }

    #[test]
    fn sealed_boot_restart_preserves_last_job_ended_ms_and_does_not_release_early() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("idle.json");
        let grace = IDLE_GRACE_MS; // 15 min
        let lifecycle = Lifecycle::open(path.clone(), true, true, grace).unwrap();
        let t0 = lifecycle.state.lock().unwrap().ledger.idle_since_ms;

        // Real job runs and completes at t = 19 min (past t0 + 15 min).
        let t_job = t0 + 19 * 60_000;
        let epoch = lifecycle.epoch();
        lifecycle.observe(Jobs { working: true, ended_ms: 0 }, epoch);
        lifecycle.observe(Jobs { working: false, ended_ms: t_job }, epoch);

        // Persisted ledger must record last_job_ended_ms cleanly.
        let persisted: Ledger = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(persisted.idle_since_ms, t0);
        assert_eq!(persisted.last_job_ended_ms, t_job);
        assert!(!persisted.released);

        // Simulate RC-update restart 10s later with sealed_boot (journal locked -> jobs = (false, 0)).
        let t_restart = t_job + 10_000;
        let restarted = Lifecycle::open(path.clone(), true, false, grace).unwrap();
        restarted.observe(Jobs { working: false, ended_ms: 0 }, restarted.epoch());

        assert_eq!(restarted.ended_ms(), t_job);
        assert_eq!(restarted.deadline_ms(), t_job + grace);
        // Must NOT release on first tick after restart, nor 1ms before 15m after job ended.
        assert!(!restarted.claim_at(t_restart).unwrap());
        assert!(!restarted.claim_at(t_job + grace - 1).unwrap());
        assert!(!restarted.released());

        // Releases cleanly at t = 34 min (exactly 15 min after the last job ended).
        assert!(restarted.claim_at(t_job + grace).unwrap());
        assert!(restarted.released());
    }

    #[test]
    fn cl1203_idle_update_restart_without_jobs_still_releases_immediately() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("idle.json");
        let grace = IDLE_GRACE_MS; // 15 min
        let lifecycle = Lifecycle::open(path.clone(), true, true, grace).unwrap();
        let t0 = lifecycle.state.lock().unwrap().ledger.idle_since_ms;

        // No real jobs ran before an update restart at t = 19 min.
        lifecycle.observe(Jobs { working: false, ended_ms: 0 }, lifecycle.epoch());
        let restarted = Lifecycle::open(path, true, false, grace).unwrap();
        restarted.observe(Jobs { working: false, ended_ms: 0 }, restarted.epoch());

        assert_eq!(restarted.ended_ms(), 0);
        assert_eq!(restarted.deadline_ms(), t0 + grace);
        // cl-1203 invariant: updates without real work never extend the idle clock.
        assert!(restarted.claim_at(t0 + 19 * 60_000).unwrap());
        assert!(restarted.released());
    }

    #[test]
    fn cl1236_keepalive_during_update_still_restarts_clock_on_update_ended() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("idle.json");
        let grace = 60_000; // 1 min
        let lifecycle = Lifecycle::open(path.clone(), true, true, grace).unwrap();

        // Update holds the release while running.
        let _updating = lifecycle.update().unwrap();
        // Move idle_since_ms past the original deadline while the update runs.
        let now = now_ms();
        lifecycle.state.lock().unwrap().ledger.idle_since_ms = now - 2 * grace;

        // Keepalive during update succeeds and marks `waited` (cl-1236).
        let t_ka = now - 5_000;
        let _ = lifecycle.renew_at(t_ka).expect("keepalive during update must succeed");
        let before_end = now_ms();
        lifecycle.update_ended();

        // Restarted engine loads updated idle_since_ms and stays alive for a full grace window.
        let restarted = Lifecycle::open(path, true, false, grace).unwrap();
        restarted.observe(Jobs { working: false, ended_ms: 0 }, restarted.epoch());
        let persisted_idle = restarted.state.lock().unwrap().ledger.idle_since_ms;
        assert!(persisted_idle >= before_end);
        assert!(!restarted.claim_at(persisted_idle + grace - 1).unwrap());
        assert!(restarted.claim_at(persisted_idle + grace).unwrap());
    }

    #[test]
    fn legacy_ledger_without_last_job_ended_ms_deserializes_cleanly() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("idle.json");
        std::fs::write(
            &path,
            br#"{"idle_since_ms":1000000,"keepalive_streak_start_ms":0,"released":false}"#,
        )
        .unwrap();

        let grace = IDLE_GRACE_MS;
        let lifecycle = Lifecycle::open(path, true, false, grace).unwrap();
        lifecycle.observe(Jobs { working: false, ended_ms: 0 }, lifecycle.epoch());

        assert_eq!(lifecycle.state.lock().unwrap().ledger.idle_since_ms, 1_000_000);
        assert_eq!(lifecycle.state.lock().unwrap().ledger.last_job_ended_ms, 0);
        assert_eq!(lifecycle.ended_ms(), 0);
        assert_eq!(lifecycle.deadline_ms(), 1_000_000 + grace);
        assert!(!lifecycle.claim_at(1_000_000 + grace - 1).unwrap());
        assert!(lifecycle.claim_at(1_000_000 + grace).unwrap());
    }

    #[test]
    fn keepalive_streak_cleared_when_real_job_observed() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("idle.json");
        std::fs::write(
            &path,
            br#"{"idle_since_ms":1000000,"keepalive_streak_start_ms":1000000,"released":false}"#,
        )
        .unwrap();

        let lifecycle = Lifecycle::open(path.clone(), true, false, IDLE_GRACE_MS).unwrap();
        lifecycle.observe(Jobs { working: false, ended_ms: 1_200_000 }, lifecycle.epoch());

        let persisted: Ledger = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(persisted.last_job_ended_ms, 1_200_000);
        assert_eq!(persisted.keepalive_streak_start_ms, 0);
    }

    #[test]
    fn nvml_wedge_watchdog_kills_at_60s_escalates_at_120s_and_resets_on_recovery() {
        let mut wd = NvmlWedgeWatchdog::new();
        let t0 = 5_000_000;

        // Healthy / idle (`in_flight_since_ms == 0`) never triggers.
        assert_eq!(wd.check(0, t0), NvmlWedgeAction::None);

        // Below 60 s: no action yet.
        assert_eq!(wd.check(t0, t0 + 59_999), NvmlWedgeAction::None);

        // At 60 s: Stage 1 kills active GPU runtime processes (fired exactly once per episode).
        assert_eq!(
            wd.check(t0, t0 + 60_000),
            NvmlWedgeAction::KillRuntimes { wedged_secs: 60 }
        );
        assert_eq!(wd.check(t0, t0 + 90_000), NvmlWedgeAction::None);
        assert_eq!(wd.check(t0, t0 + 119_999), NvmlWedgeAction::None);

        // At 120 s (still wedged 60 s after kill): Stage 2 escalates to broken + rental release.
        assert_eq!(
            wd.check(t0, t0 + 120_000),
            NvmlWedgeAction::MarkBrokenAndRelease { wedged_secs: 120 }
        );
        // Subsequent ticks in the same wedged episode do not re-fire.
        assert_eq!(wd.check(t0, t0 + 180_000), NvmlWedgeAction::None);

        // If the driver recovers (e.g. right after Stage 1 SIGKILL), state resets cleanly so a
        // later independent wedge episode arms again from scratch.
        let mut wd_recover = NvmlWedgeWatchdog::new();
        assert_eq!(
            wd_recover.check(t0, t0 + 65_000),
            NvmlWedgeAction::KillRuntimes { wedged_secs: 65 }
        );
        // Driver unblocks (`in_flight_since_ms == 0`).
        assert_eq!(wd_recover.check(0, t0 + 70_000), NvmlWedgeAction::None);
        // New wedge episode later starts fresh at 60 s again.
        let t1 = t0 + 500_000;
        assert_eq!(wd_recover.check(t1, t1 + 30_000), NvmlWedgeAction::None);
        assert_eq!(
            wd_recover.check(t1, t1 + 60_000),
            NvmlWedgeAction::KillRuntimes { wedged_secs: 60 }
        );
    }

    #[test]
    fn driver_wedged_marks_broken_rejects_admissions_and_forces_release_even_while_working() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("idle.json");
        let lifecycle = Lifecycle::open(path, true, true, IDLE_GRACE_MS).unwrap();

        // Simulate an active GPU job whose child process is stuck in kernel `D` state (`working == true`).
        let epoch = lifecycle.epoch();
        lifecycle.observe(Jobs { working: true, ended_ms: 0 }, epoch);
        assert!(!lifecycle.claim().unwrap(), "normal idle claim must wait while working");
        assert!(!lifecycle.claim_for_broken_driver().unwrap(), "forced claim refuses before driver_wedged");

        // Escalate after 120 s NVML wedge.
        let reason = "GPU driver wedged (NVML unresponsive >120s)";
        lifecycle.mark_driver_wedged(reason);
        assert!(lifecycle.driver_wedged());
        assert_eq!(lifecycle.broken_reason().unwrap().message, reason);

        // New work is immediately refused as `machine_broken`.
        let err = lifecycle.admit().err().expect("broken machine must refuse admission");
        assert_eq!(err.code, "machine_broken");

        // Forced release succeeds EVEN THOUGH `working == true`, so the rental never bills forever.
        assert!(lifecycle.claim_for_broken_driver().unwrap());
        assert!(lifecycle.released());
    }

    /// When `--gpu-arbiter-socket` is configured (`arbiter_managed == true`), sleep and park
    /// lifecycle is owned by the external arbiter. A stale persisted `idle.json` from a previous
    /// run is removed on boot and does not trigger autonomous idle self-termination, while
    /// non-arbiter rental mode continues to honor persisted `idle.json`.
    #[test]
    fn arbiter_managed_boot_removes_stale_idle_json_and_bypasses_idle_release() {
        let dir = tempfile::tempdir().unwrap();
        let stale_payload =
            br#"{"idle_since_ms":1000000,"last_job_ended_ms":0,"keepalive_streak_start_ms":0,"released":true}"#;

        // 1. Non-arbiter rental (`arbiter_managed == false`): honors persisted released ledger.
        let standalone_path = dir.path().join("standalone-idle.json");
        std::fs::write(&standalone_path, stale_payload).unwrap();
        let standalone =
            Lifecycle::open_with_arbiter(standalone_path.clone(), true, false, IDLE_GRACE_MS, false)
                .unwrap();
        assert!(standalone.released(), "non-arbiter rental must honor persisted released state");
        assert!(standalone_path.exists());
        assert_eq!(
            standalone.admit().err().expect("non-arbiter rental must refuse released state").code,
            "machine_released"
        );
        assert!(standalone.claim_at(now_ms()).unwrap());

        // 2. Arbiter-managed (`arbiter_managed == true`): removes stale `idle.json` on boot,
        //    admits work, and does not self-release on idle.
        let arbiter_path = dir.path().join("arbiter-idle.json");
        std::fs::write(&arbiter_path, stale_payload).unwrap();
        let managed =
            Lifecycle::open_with_arbiter(arbiter_path.clone(), true, false, IDLE_GRACE_MS, true)
                .unwrap();
        assert!(
            !arbiter_path.exists(),
            "arbiter-managed boot must remove stale idle.json"
        );
        assert!(!managed.released());
        assert_eq!(managed.deadline_ms(), 0);
        let _adm = managed
            .admit()
            .expect("arbiter-managed boot must admit work even after stale idle.json");
        drop(_adm);
        let epoch = managed.epoch();
        managed.observe(Jobs { working: false, ended_ms: 0 }, epoch);
        assert!(!managed.claim_at(now_ms() + 10 * IDLE_GRACE_MS).unwrap());
        assert!(!managed.released());
        assert_eq!(managed.renew_at(now_ms()).unwrap(), 0);
        assert!(
            !arbiter_path.exists(),
            "arbiter-managed lifecycle must not rewrite stale idle.json"
        );

        // Broken / wedged-driver escalation remains active under arbiter management.
        managed.mark_driver_wedged("GPU driver wedged (NVML unresponsive >120s)");
        assert_eq!(
            managed.admit().err().expect("broken arbiter instance must refuse admission").code,
            "machine_broken"
        );
        assert!(managed.claim_for_broken_driver().unwrap());
        assert!(managed.released());
    }
}
