//! Machines: this computer's (`local`, which starts when used), rentals, and other computers'
//! added by address.
//!
//! Each machine with an endpoint has one `Status` stream. Its phase, idle deadline, GPUs and
//! live runs are held here and answer `GET /v1/machines`; nothing is polled. A machine that
//! cannot be reached waits and is shown so: only its Hub's word, its own release, or its owner
//! ends it. Unpinned runs are placed here: `any` on a rental of the account that fits,
//! `new:<sku>` on one rented for the run (`rentals`).
use std::{
    collections::{BTreeSet, HashMap, HashSet},
    convert::Infallible,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::Duration,
};

use axum::{
    Json,
    body::Bytes,
    extract::{Path as UrlPath, Query, State, rejection::QueryRejection},
    http::{HeaderMap, StatusCode, header},
    response::{
        IntoResponse, Response,
        sse::{self, KeepAlive, Sse},
    },
};
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use platform::{
    durable,
    paths::Home,
    tail::{Log, Start},
};
use api::{
    calcifer::{
        self as wire, Ended, Event, EvictMachineRequest, Keepalive, LogEvent, Machine,
        MachineEvicted, MachineKind, MachineList, MachineLog, MachineState, MachineStatus,
        NewMachine, On, SubmitRun,
    },
    config,
    error::{Error, Kind},
    ids::RunId,
    machine as v1,
};
use api::machine::capability::MlDsa65Keypair;
use futures_util::{FutureExt as _, StreamExt as _};
use serde::Deserialize;
use sha2::{Digest as _, Sha256};
use tokio::{
    sync::{Notify, broadcast::error::RecvError, oneshot},
    task::{AbortHandle, JoinSet},
};
use tracing::warn;

use crate::{
    Calcifer,
    api::{Api, Refusal, parse},
    link::{self, Link, LinkError},
    project::{Unplaced, vault::RemoteScope},
    rentals::{Hubs, Shape, Word, hub_refusal},
    store::{AskKind, Endpoint, MachineRow, RunJournal, Store},
    took::Took,
};

pub(crate) struct Machines {
    pub(crate) calcifer: Arc<Calcifer>,
    pub(crate) home: Home,
    /// This user's home: what `~` in a request's path means.
    pub(crate) user_home: PathBuf,
    pub(crate) hubs: Hubs,
    /// Model-source tokens, from the config: a run carries those of the sites it names a model at (`access`).
    pub(crate) providers: Option<v1::ProviderAccess>,
    pub(crate) seen: Mutex<HashMap<String, Seen>>,
    watching: Mutex<HashMap<String, (Endpoint, Option<u64>, AbortHandle)>>,
    /// What this computer's machine does for each open project's own runs, read in that project's scope (`follow_project`): the
    /// machine's own status never lists it.
    project_activity: Mutex<HashMap<String, Vec<v1::Operation>>>,
    /// Rentals whose boot is followed, by rental id.
    pub(crate) booting: Mutex<HashSet<String>>,
    /// Runs a rental is being asked for.
    pub(crate) renting: Mutex<HashSet<RunId>>,
    /// In-memory project-run rental order claims (ask.key -> RunId, cl-1367): never persisted in state.db (cl-1066).
    pub(crate) claims: Mutex<HashMap<String, RunId>>,
    /// The rent asks being asked of a Hub now: one loop per key, and the asks again that wait on its next answer.
    pub(crate) asking: Mutex<HashMap<String, Vec<tokio::sync::oneshot::Sender<Result<MachineRow, Error>>>>>,
    /// The rent asks a Hub has not answered, by key, and why.
    pub(crate) unanswered: Mutex<HashMap<String, String>>,
    /// Each render's order, by key: whether its render is over (cl-1066).
    pub(crate) renders: Mutex<HashMap<String, crate::rentals::Over>>,
    /// Told when a rental appears or is ready: `any` runs may fit it.
    pub(crate) placing: Notify,
    /// Told when a pending rental order is stopped.
    pub(crate) end_waits: Notify,
    /// This computer's machine, started when something uses it.
    pub(crate) local: crate::local::Local,
    tasks: Mutex<JoinSet<()>>,
    /// The config's `dev = true`: its rentals follow the open RC (`rc`, cl-922).
    pub(crate) dev: bool,
    /// The config's `download_url` (`COZY_DOWNLOAD_URL`): where cozy's own update reads its release in place of GitHub (cl-978).
    pub(crate) download_url: Option<String>,
    pub(crate) rc: crate::rc::Rc,
    /// Told when a rental is ordered or a machine is ready on a new boot: a dev home's RC follower fetches the RC's `cozy` for one on its
    /// way and moves one that is idle (cl-1201).
    pub(crate) rc_ready: Notify,
    /// For each machine, since one that doesn't answer holds its `turn`.
    pub(crate) by_hand: Mutex<HashMap<String, Arc<crate::update::ByHand>>>,
    /// What each machine is told to have ready (cl-967).
    pub(crate) lists: crate::prefetch::Lists,
    /// Whether state.db may hold an owed clean-up (`owed`): true at start, so the first answer looks; false once a look finds none.
    pub(crate) maybe_owed: std::sync::atomic::AtomicBool,
    /// The encrypted projects whose earlier runs joined computers are asked to forget (`elsewhere`); true for one opened again meanwhile.
    pub(crate) forgetting: Mutex<HashMap<String, bool>>,
    /// Moves when a machine becomes ready or ends: what plans re-plan on (cl-967).
    pub(crate) arrivals: tokio::sync::watch::Sender<u64>,
    /// What rewrites prompts (`calcifer.prompt_enhancer`).
    pub(crate) prompt_enhancer: Mutex<api::canonical_prompt::EnhancerMode>,
    /// `machine.models_budget`.
    pub(crate) models_budget: Mutex<Option<u64>>,
    /// `(dev, use_ssh)` from `config.toml`: updated atomically by `PATCH /v1/settings` and read on every rental.
    pub(crate) dev_ssh: Mutex<(bool, bool)>,
    /// Optional explicit `machine.securefs` executable override from `config.toml` (`cl-1379`).
    pub(crate) securefs: Option<PathBuf>,
    /// In-flight rental key aliases being minted between `write_key` and `begin_ask`, protecting
    /// them from concurrent orphan key sweeps during `list_hubs()`.
    pub(crate) minting_rental_keys: Mutex<HashSet<String>>,
}

/// How long a rental may say nothing after an update restarted it before this computer calls it broken (cl-977). Its own
/// restart past an engine before it that can't exit takes about 6 minutes at most (`engine::machine::stuck`: 10 s to exit, up
/// to 5 × 60 s killed while it still moves, then 60 s for a fresh process to open the GPUs).
const UPDATE_RETURN_MS: i64 = 10 * 60_000;

/// What Calcifer last heard of a machine, never stored.
#[derive(Default)]
pub(crate) struct Seen {
    pub(crate) frame: Option<v1::StatusFrame>,
    /// Its Status stream is open: `frame` is what it is now, not what it was when the stream broke.
    streaming: bool,
    /// When its last frame came, else (none came since this Calcifer started) its first failed attempt (unix ms).
    heard: Option<i64>,
    /// This computer's word that it is broken: silent since an update restarted it (cl-977). Cleared when it answers.
    silent: Option<v1::Broken>,
    unreachable: Option<String>,
    /// Since when it has not answered (unix ms).
    since: Option<i64>,
    /// A booting rental's phase and attempt, as its Hub says them.
    pub(crate) boot: Option<String>,
    pub(crate) attempt: Option<wire::Attempt>,
    /// `local` is not running: it starts when something uses it.
    stopped: bool,
    /// The boot this computer last vouched for to the rental's Hub, and when (cl-977).
    vouched: Option<(String, tokio::time::Instant)>,
    /// Last time a skipped vouch (all active runs stalled) was logged, rate-limiting the warning.
    vouch_skip_logged: Option<tokio::time::Instant>,
    /// Connected, it didn't answer its frame (xs-199): asked again in the background, and meanwhile no job is placed on it.
    unanswered: Option<Unanswered>,
    /// When it was last said to be unreachable.
    failed: Option<tokio::time::Instant>,
    /// Its Hub said that no machine runs for it until somebody asks, and it hasn't answered since.
    asleep: bool,
    /// When this computer last asked its Hub for it, and why that refused.
    woken: Option<tokio::time::Instant>,
    not_woken: Option<String>,
}

/// A machine connected that didn't answer its frame: the attempts so far, and whether every one went unanswered.
#[derive(Clone, Copy)]
struct Unanswered {
    attempt: u32,
    dropped: bool,
}

/// How long a failed connection speaks for the next one: a little more than `follow_status` leaves between two (10 s, and 5 for the
/// connection), so a switched-off machine is asked by that alone, and one it is stuck on is asked again.
const CUT_OFF: Duration = Duration::from_secs(20);

/// How many times a machine that doesn't answer its frame is asked, backing off between (1, 2, 4, 8 s), before no job waits for it.
const STATUS_ATTEMPTS: u32 = 5;
/// How often one that answered none of them is asked again: it's a candidate once it answers.
const STATUS_AGAIN: Duration = Duration::from_secs(60);

/// How often this computer vouches for a rental to its Hub while a run of its is live there (cl-977): a third of the Hub's 15-minute
/// window, so two can be lost.
const VOUCH_EVERY: Duration = Duration::from_secs(5 * 60);
/// How often a rental's Hub is asked for its machine while a run waits for it: a third of what the Hub forgets an ask after.
pub(crate) const WAKE_EVERY: Duration = Duration::from_secs(60);
/// The least time between asks of a machine that couldn't say its GPU use (`follow_gpus`).
const GPUS_AGAIN: Duration = Duration::from_secs(1);

fn live_state(state: &str) -> bool {
    matches!(state, "queued" | "preparing" | "needs_access" | "starting" | "running")
}

/// A ready machine's frame shows this computer's runs (or an update) queued or running there.
fn working(frame: &v1::StatusFrame) -> bool {
    frame.node.phase == v1::NodePhase::Ready
        && (frame.runs.iter().any(|run| live_state(&run.state))
            || frame.update.as_ref().is_some_and(|u| live_state(&u.state)))
}

/// Whether a rental's status frame should be vouched to its Hub: true when the machine is ready
/// and has either a live update or at least one live run that is not stalled. When every active
/// run on the rental is already stalled, we stop vouching so TensorHub is not kept extending a
/// wedged pod indefinitely.
fn should_vouch_frame(frame: &v1::StatusFrame, mut is_stalled: impl FnMut(&str) -> bool) -> bool {
    if frame.node.phase != v1::NodePhase::Ready {
        return false;
    }
    if frame.update.as_ref().is_some_and(|u| live_state(&u.state)) {
        return true;
    }
    frame.runs.iter().any(|run| {
        live_state(&run.state)
            && !run.liveness.as_ref().is_some_and(|l| l.is_stalled())
            && !is_stalled(&run.id)
    })
}

/// `local`'s start, while it goes: dropped, the next caller begins a new one.
struct LocalStart(Arc<Machines>);

impl Drop for LocalStart {
    fn drop(&mut self) {
        lock(&self.0.local.start).take();
        self.0.calcifer.machine_changed();
    }
}

impl Machines {
    /// Starts the primary serving Calcifer daemon's machine controller: defers ask resumption
    /// until unlocked projects have claimed their boot orders (`serve.rs`), and publishes its
    /// local in-process Engine's [`engine::in_process::SharedStoreWriter`] into the
    /// process-global file store (`runs::files::store`) while live.
    pub(crate) fn start_serving(
        calcifer: Arc<Calcifer>,
        home: Home,
        user_home: &Path,
        config: &config::Config,
    ) -> Arc<Self> {
        Self::start_inner(calcifer, home, user_home, config, false, true, true)
    }

    /// The machines as Calcifer's store has them, for a cozy that only shows that it comes up (`serve::once`): nothing goes on, no engine
    /// starts, and nobody is asked anything, no Hub, no machine and no other computer.
    pub(crate) fn start_still(calcifer: Arc<Calcifer>, home: Home, user_home: &Path, config: &config::Config) -> Arc<Self> {
        Self::start_inner(calcifer, home, user_home, config, false, false, false)
    }

    /// Whether anybody, on this computer or another, has a run on the engine in this process that hasn't ended.
    pub(crate) async fn engine_runs(&self) -> bool {
        let Some((_, host)) = self.local.in_process() else { return false };
        // One that doesn't say may have some.
        host.machine().status().await.map_or(true, |status| status.queue.is_some_and(|queue| !queue.is_empty()))
    }

    /// Watches every machine Calcifer holds, follows booting rentals, asks again what it asked
    /// a Hub and was not answered, and places unplaced runs. The config names the Hub listed (a
    /// rental's own Hub is always read), this computer's machine root and the model-source
    /// tokens that runs with a model from there carry. Does not publish into process-global `runs::files::store`;
    /// use [`Self::start_serving`] for the primary Calcifer daemon.
    pub(crate) fn start(
        calcifer: Arc<Calcifer>,
        home: Home,
        user_home: &Path,
        config: &config::Config,
    ) -> Arc<Self> {
        Self::start_inner(calcifer, home, user_home, config, true, false, true)
    }

    pub(crate) fn start_with_resume(
        calcifer: Arc<Calcifer>,
        home: Home,
        user_home: &Path,
        config: &config::Config,
        resume: bool,
    ) -> Arc<Self> {
        Self::start_inner(calcifer, home, user_home, config, resume, false, true)
    }

    fn start_inner(
        calcifer: Arc<Calcifer>,
        home: Home,
        user_home: &Path,
        config: &config::Config,
        resume: bool,
        attach_shared_writer: bool,
        goes: bool,
    ) -> Arc<Self> {
        let token = |secret: &Option<config::Secret>| {
            secret
                .as_ref()
                .map(|s| s.expose().to_owned())
                .unwrap_or_default()
        };
        let providers = v1::ProviderAccess {
            huggingface: token(&config.huggingface_token),
            civitai: token(&config.civitai_token),
        };
        let local = crate::local::Local::new(&home, user_home, config)
            .with_shared_writer(attach_shared_writer);
        // Cozy sends no run reports: the number they went under goes.
        let _ = std::fs::remove_file(home.calcifer().join("report-id"));
        let me = Arc::new(Self {
            hubs: Hubs::new(&home, config.hub_url.clone()),
            providers: (providers != v1::ProviderAccess::default()).then_some(providers),
            home,
            user_home: user_home.to_owned(),
            seen: Mutex::default(),
            watching: Mutex::default(),
            project_activity: Mutex::default(),
            booting: Mutex::default(),
            renting: Mutex::default(),
            claims: Mutex::default(),
            asking: Mutex::default(),
            unanswered: Mutex::default(),
            renders: Mutex::default(),
            placing: Notify::new(),
            end_waits: Notify::new(),
            local,
            tasks: Mutex::default(),
            dev: config.dev,
            download_url: config.download_url.as_ref().map(|url| url.as_str().to_owned()),
            rc: crate::rc::Rc::default(),
            rc_ready: Notify::new(),
            by_hand: Mutex::default(),
            lists: crate::prefetch::Lists::default(),
            maybe_owed: true.into(),
            forgetting: Mutex::default(),
            arrivals: tokio::sync::watch::channel(0).0,
            prompt_enhancer: Mutex::new(config.calcifer.prompt_enhancer.clone().unwrap_or_default()),
            models_budget: Mutex::new(config.machine.models_budget),
            dev_ssh: Mutex::new((config.dev, config.calcifer.use_ssh)),
            securefs: config.machine.securefs.clone(),
            minting_rental_keys: Mutex::default(),
            calcifer,
        });
        me.calcifer.serve_with(&me);
        me.migrate_machine_trust_v1();
        match (me.store().hub_listings(), me.store().machines()) {
            (Ok(kept), Ok(rows)) => me.hubs.load_listings(kept, &rows),
            (Err(e), _) | (_, Err(e)) => warn!("reading the Hubs' last listing: {e}"),
        }
        if !goes {
            return me;
        }
        match me.store().live_machines() {
            Ok(rows) => {
                // `local` is followed once recorded, while its engine runs.
                let others = rows.iter().filter(|r| r.kind != MachineKind::Local);
                for row in others.filter(|r| r.state != MachineState::Ended) {
                    if me.peer_needs_pairing(row) {
                        continue;
                    }
                    match row.endpoint {
                        Some(_) => me.watch(row),
                        None if row.kind == MachineKind::Rental => me.follow_boot(row.clone()),
                        None => {}
                    }
                }
            }
            Err(e) => warn!("reading the machines: {e}"),
        }
        me.prune_ended_rental_artifacts(false);
        if resume {
            me.resume_asks();
        }
        me.spawn(me.clone().local_tasks());
        me.spawn(me.clone().place_runs());
        me.spawn(me.clone().notice_stalled());
        if me.dev {
            me.spawn(me.clone().follow_rcs());
        }
        me.refresh_hubs();
        me
    }

    /// Each minute while a run is unsettled, says once of each one that stopped moving that it has. With none, nothing
    /// wakes until one is created.
    async fn notice_stalled(self: Arc<Self>) {
        const EVERY: std::time::Duration = std::time::Duration::from_secs(60);
        let mut last = crate::store::now_ms();
        loop {
            let mut events = self.calcifer.subscribe();
            let noticed = {
                let _took = Took::new("notice_stalled");
                self.calcifer.notice_stalled()
            };
            if !noticed {
                loop {
                    match events.recv().await {
                        Ok((_, Event::Created { .. })) | Err(RecvError::Lagged(_)) => break,
                        Ok(_) => {}
                        Err(RecvError::Closed) => return,
                    }
                }
                last = crate::store::now_ms();
            }
            drop(events);
            tokio::time::sleep(EVERY).await;
            let now = crate::store::now_ms();
            // The clock moved on by more than this timer did: this computer slept.
            if now - last > 2 * EVERY.as_millis() as i64 {
                self.calcifer.woke();
            }
            last = now;
        }
    }

    /// The machine's latest Status, once one has arrived.
    pub(crate) fn frame(&self, name: &str) -> Option<v1::StatusFrame> {
        lock(&self.seen)
            .get(name)
            .and_then(|seen| seen.frame.clone())
    }

    /// Whether all that machine `name` has to do was asked for ahead (`Priority::Batch`), which any render goes before; one sent there that
    /// its Status doesn't show yet counts.
    pub(crate) fn only_ahead(&self, name: &str) -> bool {
        let ahead = lock(&self.seen).get(name).and_then(|seen| seen.frame.as_ref()?.queue.as_ref())
            .is_some_and(|queue| !queue.is_empty() && queue.iter().all(|job| job.priority == v1::Priority::Batch));
        ahead && self.calcifer.each_store(|store| store.asked_there(name)).is_ok_and(|asked| asked.into_iter().flatten().all(|priority| priority == v1::Priority::Batch))
    }

    /// Whether this computer is the only machine there is.
    pub(crate) fn only_here(&self) -> bool {
        self.store().machines().is_ok_and(|rows| rows.iter().all(|row| row.name == "local" || row.state == MachineState::Ended))
    }

    /// The models on this computer, as its machine last said them, else as its store holds them.
    pub(crate) async fn models_here(self: &Arc<Self>) -> Vec<v1::Model> {
        match self.frame("local") {
            Some(frame) => frame.models,
            None => {
                let machines = self.clone();
                tokio::task::spawn_blocking(move || machines.local.models()).await.unwrap_or_default()
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn record_test_frame(&self, name: &str, frame: v1::StatusFrame) {
        let mut seen = lock(&self.seen);
        let entry = seen.entry(name.to_owned()).or_default();
        entry.frame = Some(frame);
        entry.heard = Some(crate::store::now_ms());
    }

    /// `record_test_frame` of a machine whose Status stream is open. What this computer says itself is no longer followed.
    #[cfg(test)]
    pub(crate) fn stream_test_frame(&self, name: &str, frame: v1::StatusFrame) {
        let followed = (name == "local").then(|| lock(&self.watching).remove(name)).flatten();
        if let Some((_, _, task)) = followed {
            task.abort();
            // It ends at its next pause only: what it's just writing down would come after this frame.
            tokio::task::block_in_place(|| while !task.is_finished() { std::thread::sleep(Duration::from_millis(1)) });
        }
        self.record_test_frame(name, frame);
        let mut seen = lock(&self.seen);
        let seen = seen.get_mut(name).expect("just recorded");
        (seen.streaming, seen.stopped) = (true, false);
    }

    /// The time left of downloads `ids` on `machine`, the longest, as its Status says them (cl-1205): what a run waiting on them waits
    /// at least. None: none of them says one.
    pub(crate) fn downloads_left_ms(&self, machine: &str, ids: &[String]) -> Option<f64> {
        if ids.is_empty() {
            return None;
        }
        let left = |activity: &[v1::Operation]| activity.iter().filter(|operation| ids.contains(&operation.id)).filter_map(|operation| operation.eta_s).max();
        let own = lock(&self.seen).get(machine).and_then(|seen| seen.frame.as_ref().and_then(|frame| left(&frame.activity)));
        let projects = lock(&self.project_activity).values().filter_map(|activity| left(activity)).max();
        own.max(projects).map(|s| s as f64 * 1000.0)
    }

    /// The machine's Status while its stream is open: none once the stream broke, until it says it again (cl-967: a machine that stopped
    /// answering is never quoted from what it said before).
    pub(crate) fn live_frame(&self, name: &str) -> Option<v1::StatusFrame> {
        lock(&self.seen).get(name).filter(|seen| seen.streaming && seen.unreachable.is_none()).and_then(|seen| seen.frame.clone())
    }

    /// Hub origin of an active remote rental machine (`MachineKind::Rental`), or `None` for local,
    /// peer, or ended machines.
    pub(crate) fn rental_hub(&self, name: &str) -> Option<String> {
        if name == "local" {
            return None;
        }
        let row = self.store().machine(name).ok()??;
        if row.kind != MachineKind::Rental || row.state == MachineState::Ended {
            return None;
        }
        let hub = row.hub.trim();
        if hub.is_empty() {
            Some(self.hubs.default_origin())
        } else {
            Some(hub.to_owned())
        }
    }

    /// Its Status stream ended or broke.
    fn stream_closed(&self, name: &str) {
        if let Some(seen) = lock(&self.seen).get_mut(name) {
            seen.streaming = false;
        }
        self.calcifer.machine_changed();
    }

    /// Its first GPU's name, as it last said: a run's record reads it, without its whole frame.
    pub(crate) fn gpu(&self, name: &str) -> Option<String> {
        lock(&self.seen).get(name).and_then(|seen| seen.frame.as_ref()?.gpus.first().map(|gpu| gpu.name.clone()))
    }

    /// What rental `name`'s weights would arrive at, bytes a second, where it hasn't measured its link (cl-1107, the user-flow: lillie
    /// was quoted 712 s for 59 GB at the estimator's flat 100 MB/s, while chocola, rented beside it, landed its own at 348 MB/s): the
    /// median of what this account's other rentals from its Hub and provider measured, else from its Hub. None: none did, or it isn't
    /// a rental (the Hub's own guess for a host is th-377's).
    pub(crate) fn link_guess(&self, name: &str) -> Option<f64> {
        let rows = self.store().live_machines().ok()?;
        let row = rows.iter().find(|row| row.name == name && row.kind == MachineKind::Rental)?;
        let provider = self.hubs.provider(row);
        let others: Vec<(bool, &MachineRow)> = (rows.iter())
            .filter(|other| other.name != row.name && other.kind == MachineKind::Rental && other.hub == row.hub)
            .map(|other| (self.hubs.provider(other) == provider, other))
            .collect();
        let measured: Vec<(bool, f64)> = {
            let seen = lock(&self.seen);
            (others.iter())
                .filter_map(|(same, other)| Some((*same, seen.get(&other.name)?.frame.as_ref()?.link_bytes_per_s)))
                .filter(|(_, link)| *link > 0.0)
                .collect()
        };
        let mut links: Vec<f64> = measured.iter().filter(|(same, _)| *same).map(|(_, link)| *link).collect();
        if links.is_empty() {
            links = measured.iter().map(|(_, link)| *link).collect();
        }
        links.sort_by(f64::total_cmp);
        links.get(links.len() / 2).copied()
    }

    /// Stops every task where it stands, shuts down any in-process local engine host, and
    /// clears its cached link.
    pub(crate) fn close(&self) {
        for (_, (_, _, task)) in lock(&self.watching).drain() {
            task.abort();
        }
        lock(&self.tasks).abort_all();
        self.calcifer.clear_link("local");
        self.local.shutdown();
    }

    pub(crate) fn store(&self) -> &Store {
        self.calcifer.store()
    }

    pub(crate) fn spawn(&self, task: impl Future<Output = ()> + Send + 'static) -> AbortHandle {
        let mut tasks = lock(&self.tasks);
        while tasks.try_join_next().is_some() {}
        tasks.spawn(task)
    }

    /// Every machine: this computer's, those added, and every live rental of this account, ordered
    /// here or by another of its clients, by the Hubs' last word. `refresh` lists every Hub again beside the answer (cl-1010: it waited
    /// on every Hub, 1 to 15 s on Paul's laptop): the new word reaches a page as a machine change, and the next list.
    pub(crate) async fn list(self: &Arc<Self>, refresh: bool) -> Result<MachineList, Error> {
        self.list_for(refresh, &[]).await
    }

    /// The list as a page showing `projects` sees it: what each machine does for their runs too (`picture_for`).
    pub(crate) async fn list_for(self: &Arc<Self>, refresh: bool, projects: &[String]) -> Result<MachineList, Error> {
        let key_upgraded = self.hubs.reconcile_disk_keys();
        if refresh || key_upgraded {
            self.refresh_hubs();
        }
        let here = platform::Os::CURRENT.local_inference();
        if here {
            self.local_row()?;
        }
        let rows = self.store().live_machines().map_err(internal)?;
        let load = self.calcifer.machine_load(false).map_err(internal)?;
        let mut machines = Vec::new();
        let listed = |r: &&MachineRow| r.state != MachineState::Ended && (here || r.kind != MachineKind::Local);
        for row in rows.iter().filter(listed) {
            machines.push(self.picture_for_with_load(row, projects, &load)?);
        }
        let (hubs, unanswered, signed_out) = self.hubs.listing();
        machines.extend(self.orders()?);
        machines.sort_by(|a, b| (a.kind != MachineKind::Local).cmp(&(b.kind != MachineKind::Local)).then_with(|| a.name.cmp(&b.name)));
        let live = machines.iter().filter(|m| m.state != MachineState::Ended);
        let rentals = wire::LiveRentals::of(live.filter_map(|m| m.rental.as_ref()));
        Ok(MachineList {
            machines,
            hubs,
            unanswered,
            signed_out,
            rentals,
        })
    }

    /// One machine by its name, former name or rental id (`named`), with its Status read now:
    /// `local` starts for it.
    pub(crate) async fn show(self: &Arc<Self>, text: &str) -> Result<Machine, Error> {
        self.show_for(text, &[]).await
    }

    /// `show`, as a reader in `projects` sees it (`picture_for`).
    pub(crate) async fn show_for(self: &Arc<Self>, text: &str, projects: &[String]) -> Result<Machine, Error> {
        if let Some(order) = self.order_named(text)? {
            return Ok(self.order(&order));
        }
        let row = match self.named_now(text).await {
            Ok(row) => row,
            // To read, a name only ended machines had is the newest of them.
            Err(e) if e.code == "machine_name_ended" => match self.store().machines_named(text).map_err(internal)?.into_iter().next() {
                Some(row) => row,
                None => return Err(e),
            },
            Err(e) => return Err(e),
        };
        if row.state != MachineState::Ended
            && self.closing(&row.name).is_none()
            && self.not_answering(&row.name).is_none()
            && let Ok(Some(link)) = self.calcifer.link(&row.name)
        {
            match link.status().await {
                Ok(frame) => {
                    // A Hub its installations name that no Hub's facts read so far do.
                    let unnamed = (frame.environments.iter())
                        .filter_map(|env| config::Origin::parse(&env.hub).ok())
                        .any(|hub| self.hubs.known(&hub).is_none());
                    if unnamed {
                        self.hubs.learn().await;
                    }
                    self.observe(&row.name, frame);
                }
                Err(LinkError::Unreachable(e)) => self.unreachable(&row.name, e),
                // Connected but not answering: said so and asked again; its last picture stands for what's shown, never to place a job.
                Err(e) => self.not_answered(&row.name, &e.to_string()),
            }
        }
        self.picture_for(&row, projects)
    }

    /// The name of the machine a run `on` goes to and the environments it holds now, its Status
    /// read now since an install that just settled may not have reached the stream: `local` starts
    /// for it (unless `wake` is false: then, not running, as it last said), and `any` is the rental it would take now.
    /// None for a machine still to come.
    pub(crate) async fn holds(self: &Arc<Self>, on: &On, wake: bool) -> Option<(String, Vec<v1::Environment>)> {
        let text = match on {
            On::Machine(text) => text.clone(),
            On::Any => self.fitting(0).ok()??,
            On::New(_) => return None,
        };
        if !wake && text.eq_ignore_ascii_case("local") && !self.local_runs() {
            return self.frame("local").map(|frame| ("local".to_owned(), frame.environments));
        }
        // Its open Status stream says what it holds as that changes: a run asks it nothing more (cl-1172: a round trip a run).
        if let Ok(Some(row)) = self.named(&text)
            && let Some(frame) = self.live_frame(&row.name)
        {
            return Some((row.name, frame.environments));
        }
        let name = self.show(&text).await.ok()?.name;
        let frame = self.frame(&name)?;
        Some((name, frame.environments))
    }

    /// What local holds for one project: its runs install into the project's own worker area, which the machine's frame
    /// never lists. Nothing while local is down.
    pub(crate) async fn project_holds(&self, scope: crate::private_io::Scope) -> Vec<v1::Environment> {
        let Some(link) = self.local_runs().then(|| self.calcifer.link("local").ok().flatten()).flatten() else { return vec![] };
        link.with_private(scope).status().await.map(|frame| frame.environments).unwrap_or_default()
    }

    /// Whether `row` is a legacy peer row still referencing `keys/owner.pem` that must be re-paired
    /// with a dedicated per-peer link key before any calls are sent to it.
    pub(crate) fn peer_needs_pairing(&self, row: &MachineRow) -> bool {
        row.kind == MachineKind::Peer && row.key == self.home.owner_key()
    }

    /// One-time machine-trust v1 migration (cl-1358):
    /// - Drops retired `keys/authorized` and pre-migration `keys/peers.json` (which held other homes' `owner.pem` keys).
    /// - Marks any live peer row signed by `owner.pem` as needing re-pairing (never signing peer calls with `owner.pem`).
    fn migrate_machine_trust_v1(&self) {
        let marker = self.home.keys().join(".machine-trust-v1");
        if marker.exists() {
            return;
        }
        let legacy_authorized = self.home.keys().join("authorized");
        if legacy_authorized.exists() {
            let _ = std::fs::remove_file(&legacy_authorized);
        }
        let peers_path = self.home.keys().join("peers.json");
        if peers_path.exists() {
            let _ = std::fs::remove_file(&peers_path);
        }
        if let Ok(rows) = self.store().live_machines() {
            for mut row in rows {
                if row.kind == MachineKind::Peer
                    && row.state != MachineState::Ended
                    && row.key == self.home.owner_key()
                {
                    row.reason = Some(format!(
                        "Pair again: on {} run `cozy machine share`, here `cozy machine join`.",
                        row.name
                    ));
                    if let Err(e) = self.calcifer.put_machine(&row) {
                        warn!(machine = %row.name, "marking migrated peer as needing pairing: {e}");
                    }
                }
            }
        }
        if let Some(dir) = marker.parent() {
            let _ = durable::private_dir(dir);
            let _ = durable::replace(&marker, b"1\n", 0o600);
        }
    }

    /// Best-effort notification to a paired peer (`POST /v1/pair/leave`) and deletion of this
    /// computer's dedicated per-peer link key (`keys/links/<fp>.pem`, never `owner.pem`).
    pub(crate) async fn leave_peer(&self, row: &MachineRow) {
        if row.kind != MachineKind::Peer {
            return;
        }
        if !self.peer_needs_pairing(row)
            && let Some(endpoint) = &row.endpoint
            && let Ok(signing_key) = signer(&row.key)
        {
            let auth = crate::machine_client::Auth::Key {
                key: Arc::new(signing_key),
                pin: endpoint.pin,
                legacy_rental_worker: None,
            };
            if let Ok(client) = crate::machine_client::Machine::with_addresses(
                &endpoint.address,
                &endpoint.addresses,
                endpoint.pin,
                auth,
            ) {
                let _ = tokio::time::timeout(
                    std::time::Duration::from_secs(3),
                    client.pair_leave(),
                )
                .await;
            }
        }
        // Only ever delete a dedicated per-peer link key under `keys/links/`, never `owner.pem`.
        if row.key.starts_with(self.home.links_dir()) {
            let _ = std::fs::remove_file(&row.key);
        }
    }

    /// Removes a peer from this computer's allowlist (`keys/peers.json`), ending its open streams
    /// immediately and closing the remote listener if no peers or offers remain.
    pub(crate) async fn unshare(self: &Arc<Self>, target: &str) -> Result<wire::UnsharedPeer, Error> {
        api::calcifer::local_usable("local")?;
        let removed = self.local.unshare(target)?;
        self.calcifer.machine_changed();
        let machine = self.show("local").await?;
        Ok(wire::UnsharedPeer {
            name: target.trim().to_owned(),
            removed,
            machine,
        })
    }

    fn name_taken(&self, name: &str) -> Result<bool, Error> {
        let rows = self.store().machines_named(name).map_err(internal)?;
        Ok(rows
            .iter()
            .any(|row| row.state != MachineState::Ended || row.kind != MachineKind::Peer))
    }

    fn choose_peer_name(&self, token_name: Option<&str>, worker_id: &str) -> Result<String, Error> {
        let hint = token_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                let w = worker_id.trim();
                (!w.is_empty() && !w.eq_ignore_ascii_case("local")).then_some(w)
            })
            .unwrap_or("peer");
        let base = sanitize_peer_name(hint);
        if !self.name_taken(&base)? {
            return Ok(base);
        }
        for n in 2..=999u32 {
            let suffix = format!("-{n}");
            let max_base = 32usize.saturating_sub(suffix.len());
            let mut prefix = base.clone();
            if prefix.len() > max_base {
                prefix.truncate(max_base);
                prefix = prefix.trim_end_matches('-').to_owned();
            }
            let candidate = format!("{prefix}{suffix}");
            if valid_name(&candidate).is_ok() && !self.name_taken(&candidate)? {
                return Ok(candidate);
            }
        }
        Err(Error::new(
            Kind::Conflict,
            "machine_name_taken",
            format!("There's already a machine named {base}."),
        )
        .remedy("Pass `--name <alias>` to choose a unique machine name."))
    }

    /// Creates a short-lived single-use pairing token (`cozy-pair://v1/...`) for this computer's
    /// local machine, ensuring its pinned-TLS remote listener is active.
    pub(crate) async fn share(
        self: &Arc<Self>,
        ask: wire::ShareMachine,
    ) -> Result<wire::MachineShare, Error> {
        api::calcifer::local_usable("local")?;
        let tier = ask.tier.unwrap_or(wire::PeerTier::Compute);
        if !tier.is_known() {
            return Err(Error::validation(
                "pair_tier_invalid",
                "Peer trust tier must be `compute` or `vault_peer`.",
            ));
        }
        if let Some(ttl) = ask.ttl_secs
            && (ttl == 0 || ttl > v1::pair::MAX_TTL_SECS)
        {
            return Err(Error::validation(
                "pair_ttl_invalid",
                format!(
                    "Pairing TTL must be between 1 and {} seconds.",
                    v1::pair::MAX_TTL_SECS
                ),
            ));
        }
        self.local_up().await?;
        let req = v1::PairOfferRequest {
            tier,
            ttl_secs: ask.ttl_secs,
            machine_name: crate::machine_client::local_device_name(),
        };
        let offer = if let Some((_, host)) = self.local.in_process() {
            host.create_pair_offer(req).map_err(|e| e.error)?
        } else {
            let endpoint = self.local.endpoint()?;
            let key = signer(&self.owner_key()?)?;
            let auth = crate::machine_client::Auth::Key {
                key: Arc::new(key),
                pin: endpoint.pin,
                legacy_rental_worker: None,
            };
            let client =
                crate::machine_client::Machine::new(&endpoint.address, endpoint.pin, auth)
                    .map_err(|e| {
                        Error::unavailable(
                            "machine_unreachable",
                            format!("This computer's machine couldn't be reached: {e}."),
                        )
                    })?;
            client.pair_offer(&req).await.map_err(|e| match e {
                crate::machine_client::Error::Refused { error, .. } => *error,
                other => Error::unavailable(
                    "machine_unreachable",
                    format!("This computer's machine couldn't create a pairing offer: {other}."),
                ),
            })?
        };
        self.calcifer.machine_changed();
        Ok(wire::MachineShare {
            token: offer.token,
            expires_at_ms: offer.expires_at_ms,
            tier: offer.tier,
            addresses: offer.addresses,
        })
    }

    /// Pairs this computer with another machine using a single-use `cozy-pair://v1/...` token:
    /// races pinned-TLS connects verifying the leaf SHA-256 == `fp` BEFORE sending credentials,
    /// signs an ML-DSA-65 claim with this controller's key, calls `POST /v1/pair/claim`, and
    /// persists the new `MachineKind::Peer` record in the store.
    pub(crate) async fn join(
        self: &Arc<Self>,
        ask: wire::JoinMachine,
    ) -> Result<Machine, Error> {
        let parsed = v1::pair::PairingToken::decode(&ask.token).map_err(|e| {
            Error::validation("pair_token_invalid", format!("Invalid pairing token: {e}"))
        })?;
        let secret_bytes = parsed.secret_bytes().map_err(|e| {
            Error::validation("pair_token_invalid", format!("Invalid pairing token: {e}"))
        })?;
        let local = self
            .store()
            .machine("local")
            .map_err(internal)?
            .and_then(|row| row.endpoint);
        if local.is_some_and(|endpoint| &endpoint.pin == parsed.fp.bytes()) {
            return Err(Error::new(
                Kind::Conflict,
                "machine_is_local",
                "This pairing token belongs to this computer, which Cozy already uses.",
            )
            .next("cozy machine show local"));
        }
        let existing_rows = self.store().live_machines().map_err(internal)?;
        let re_pair_target = existing_rows.iter().find(|row| {
            self.peer_needs_pairing(row)
                && row
                    .endpoint
                    .as_ref()
                    .is_some_and(|ep| &ep.pin == parsed.fp.bytes())
        });
        let explicit_name = match ask.name.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(raw) => {
                let name = raw.to_ascii_lowercase();
                valid_name(&name)?;
                let replacing_stale = existing_rows
                    .iter()
                    .any(|row| row.name == name && self.peer_needs_pairing(row));
                if !replacing_stale && self.name_taken(&name)? {
                    return Err(Error::new(
                        Kind::Conflict,
                        "machine_name_taken",
                        format!("There's already a machine named {name}."),
                    )
                    .next(format!("cozy machine show {name}")));
                }
                Some(name)
            }
            None => re_pair_target.map(|row| row.name.clone()),
        };
        let first = parsed.addrs.first().ok_or_else(|| {
            Error::validation("pair_token_invalid", "Pairing token carries no addresses.")
        })?;
        let pair_client = crate::machine_client::Machine::with_addresses(
            first,
            &parsed.addrs[1..],
            *parsed.fp.bytes(),
            crate::machine_client::Auth::None,
        )
        .map_err(|e| {
            Error::validation(
                "pair_token_invalid",
                format!("Invalid address in pairing token: {e}"),
            )
        })?;

        // Mint a fresh per-peer FIPS 204 ML-DSA-65 link key (`keys/links/<fingerprint>.pem`), never `owner.pem`.
        let signing_key = MlDsa65Keypair::generate().map_err(|e| internal(e.to_string()))?;
        let public_key = URL_SAFE_NO_PAD.encode(signing_key.public_key());
        let host_id = parsed.fp.to_string();
        let signature =
            v1::pair::sign_claim(&signing_key, &parsed.worker_id, &parsed.fp, &secret_bytes);
        let device_name =
            crate::machine_client::local_device_name().unwrap_or_else(|| "cozy-client".into());
        let claim_req = v1::PairClaimRequest {
            secret: parsed.secret.clone(),
            public_key,
            device_name,
            signature,
        };

        let (winner, claimed) = pair_client.pair_claim(&claim_req).await.map_err(|e| match e {
            crate::machine_client::Error::Refused { status: 410, error } => {
                Error::new(Kind::Conflict, "pair_expired", error.into_message())
                    .with_status(Some(410))
                    .remedy("Run `cozy machine share` again on the host machine to generate a fresh token.")
            }
            crate::machine_client::Error::Refused { status: 403, error } => {
                Error::new(Kind::Forbidden, "pair_invalid", error.into_message()).remedy(
                    "Check that you copied the full pairing token and that it has not already been used.",
                )
            }
            crate::machine_client::Error::Refused { error, .. } => *error,
            crate::machine_client::Error::Unreachable(why) => Error::new(
                Kind::Unavailable,
                "machine_unreachable",
                format!("Cozy couldn't reach the peer machine: {why}."),
            )
            .remedy(
                "Check that both machines are on the same LAN or Tailscale network and the host machine is running.",
            ),
            other => Error::new(
                Kind::Unavailable,
                "pair_claim_failed",
                format!("Pairing claim failed: {other}."),
            ),
        })?;

        let name = match explicit_name {
            Some(name) => name,
            None => self.choose_peer_name(parsed.name.as_deref(), &host_id)?,
        };
        let default_key_path = self.home.link_key(parsed.fp.bytes());
        let key_in_use_by_other = existing_rows
            .iter()
            .any(|row| row.name != name && row.key == default_key_path);
        let key_path = if key_in_use_by_other {
            let mut hex = String::with_capacity(64);
            for b in parsed.fp.bytes() {
                use std::fmt::Write as _;
                let _ = write!(&mut hex, "{b:02x}");
            }
            self.home.links_dir().join(format!("{hex}-{name}.pem"))
        } else {
            default_key_path
        };
        write_key(&key_path, &signing_key)?;
        let ordered_addresses = v1::order_peer_addresses(
            std::iter::once(winner.clone())
                .chain(claimed.addresses.iter().cloned())
                .chain(parsed.addrs.iter().cloned()),
        );
        let mut row = MachineRow {
            name: name.clone(),
            kind: MachineKind::Peer,
            trust: crate::store::Trust::Peer,
            hub: String::new(),
            rental_id: None,
            endpoint: Some(Endpoint {
                // Always bind peer audience to the pinned TLS leaf fingerprint, never host-reported id.
                worker_id: host_id,
                address: winner,
                addresses: ordered_addresses,
                pin: *parsed.fp.bytes(),
            }),
            key: key_path,
            state: MachineState::Ready,
            served: true,
            reason: None,
            tier: Some(claimed.tier),
        };
        let scratch_secret = crate::machine_client::load_scratch_secret(&self.home);
        let link = Link::new(
            row.endpoint.as_ref().expect("set"),
            signing_key,
            false,
            scratch_secret,
        )
        .map_err(|e| {
            Error::new(
                Kind::Unavailable,
                "machine_unreachable",
                format!("Paired with {name}, but couldn't connect to it: {e}."),
            )
        })?;
        if let Ok(frame) = link.status().await {
            if let Some(endpoint) = &mut row.endpoint {
                endpoint.addresses = v1::order_peer_addresses(
                    endpoint
                        .addresses
                        .iter()
                        .cloned()
                        .chain(frame.reach_addresses.iter().cloned()),
                );
            }
            self.calcifer.put_machine(&row).map_err(internal)?;
            self.observe(&name, frame);
        } else {
            self.calcifer.put_machine(&row).map_err(internal)?;
        }
        self.watch(&row);
        self.picture(&row)
    }

    /// Records this computer's machine where its engine serves (none before its first start),
    /// signed with this controller's owner key (minted on first use: a pod's Engine the image
    /// started reads it from the home when it first signs), and follows it while it serves.
    fn put_local(self: &Arc<Self>, endpoint: Option<Endpoint>, serving: bool) -> Result<(), Error> {
        let row = MachineRow {
            name: "local".into(),
            kind: MachineKind::Local,
            trust: crate::store::Trust::Own,
            hub: String::new(),
            rental_id: None,
            endpoint,
            key: self.owner_key()?,
            state: MachineState::Ready,
            served: true,
            reason: None,
            tier: None,
        };
        lock(&self.seen).entry(row.name.clone()).or_default().stopped = !serving;
        self.calcifer.put_machine(&row).map_err(internal)?;
        if serving {
            self.watch(&row);
        }
        Ok(())
    }

    /// Records `local` hosted directly in-process inside Calcifer via [`Link::in_process`]
    /// (zero loopback HTTP/TLS/SSE/Cozy-Cap) and follows its in-process Status stream.
    fn put_local_in_process(
        self: &Arc<Self>,
        endpoint: Endpoint,
        machine: engine::in_process::InProcessMachine,
    ) -> Result<(), Error> {
        let row = MachineRow {
            name: "local".into(),
            kind: MachineKind::Local,
            trust: crate::store::Trust::Own,
            hub: String::new(),
            rental_id: None,
            endpoint: Some(endpoint),
            key: self.owner_key()?,
            state: MachineState::Ready,
            served: true,
            reason: None,
            tier: None,
        };
        lock(&self.seen).entry(row.name.clone()).or_default().stopped = false;
        self.calcifer
            .put_machine_with_link(&row, Link::in_process(machine))
            .map_err(internal)?;
        self.watch(&row);
        Ok(())
    }

    /// `local` always exists: recorded as Calcifer starts (after its first answer, which writes
    /// nothing before it), or as something names it first.
    fn local_row(self: &Arc<Self>) -> Result<MachineRow, Error> {
        api::calcifer::local_usable("local")?;
        if let Some(row) = self.store().machine("local").map_err(internal)? {
            return Ok(row);
        }
        self.record_local()?;
        self.row("local")
    }

    /// Records `local` where its engine serves when one runs (in-process or external), else
    /// where it last served.
    fn record_local(self: &Arc<Self>) -> Result<(), Error> {
        if let Some((_, host)) = self.local.in_process() {
            let endpoint = Endpoint {
                worker_id: host.worker_id().to_owned(),
                address: host.machine().identity(),
                addresses: vec![],
                pin: host.cert_pin(),
            };
            return self.put_local_in_process(endpoint, host.machine());
        }
        let kept = self.store().machine("local").map_err(internal)?.and_then(|row| row.endpoint);
        let serving = self.local.external_running().then(|| self.local.endpoint().ok()).flatten();
        self.put_local(serving.clone().or(kept), serving.is_some())
    }

    /// With Calcifer: `local` starts at once when another computer's controller is authorized to
    /// use it (Calcifer starts at login).
    async fn local_tasks(self: Arc<Self>) {
        // Off the runtime's workers: a write may wait out a commit stuck on a busy disk.
        let me = self.clone();
        let here = platform::Os::CURRENT.local_inference();
        if here && let Ok(Err(e)) = tokio::task::spawn_blocking(move || me.record_local()).await {
            warn!("recording this computer's machine: {}", e.message);
        }
        if here
            && self.local.authorized()
            && let Err(e) = self.local_up().await
        {
            warn!("starting this computer's machine for its authorized controllers: {}", e.message);
        }
    }

    /// Whether this computer's machine runs and is followed: `local_up` returns at once.
    pub(crate) fn local_runs(&self) -> bool {
        !lock(&self.seen).get("local").is_some_and(|seen| seen.stopped) && self.local.running()
    }

    /// Brings `local` up: boots an in-process Engine inside Calcifer (or attaches to an
    /// already-running external `cozy machine serve` such as a rental pod's image machine),
    /// records it, and follows its Status stream. Callers share one start, a task of Calcifer's own: it goes on when they leave,
    /// since a boot can't be called back and holds the store (cl-1611).
    pub(crate) async fn local_up(self: &Arc<Self>) -> Result<(), Error> {
        api::calcifer::local_usable("local")?;
        if self.local_runs() {
            return Ok(());
        }
        let (begin, start) = {
            let mut going = lock(&self.local.start);
            match &*going {
                Some(start) => (None, start.clone()),
                None => {
                    let (done, start) = oneshot::channel();
                    let start = start.shared();
                    *going = Some(start.clone());
                    (Some(done), start)
                }
            }
        };
        if let Some(done) = begin {
            let going = LocalStart(self.clone());
            self.calcifer.machine_changed();
            // Not among `close`'s tasks: an answer then would fail the runs that wait, which the next Calcifer takes up.
            tokio::spawn(async move {
                let me = going.0.clone();
                let _starting = me.local.starting.lock().await;
                let up = me.start_local().await;
                drop(going);
                let _ = done.send(up);
            });
        }
        start.await.unwrap_or_else(|_| Err(Error::new(Kind::Internal, "machine_start_stopped", "Starting this computer's machine stopped unexpectedly.")))
    }

    /// Takes what this computer's machine downloads for its graphics card: a row in the queue, as any download has (cl-1761), and its words.
    pub(crate) fn for_the_card(self: &Arc<Self>) -> Arc<dyn Fn(Option<engine::ForTheCard>) + Send + Sync> {
        let machines = Arc::downgrade(self);
        let row = Mutex::new(None);
        Arc::new(move |files: Option<engine::ForTheCard>| {
            let Some(me) = machines.upgrade() else { return };
            let mut row = lock(&row);
            let Some(now) = &files else {
                *row = None;
                me.local.downloads.send_replace(None);
                return me.calcifer.machine_changed();
            };
            let (name, what_for) = now.said();
            if row.as_ref().is_none_or(|(listed, _)| *listed != name) {
                let listed = crate::doing::Listed::of(me.calcifer.clone(), "local", None, wire::OperationKind::Download, name, now.total);
                listed.stage(what_for);
                *row = Some((name, listed));
            }
            if let Some((_, listed)) = &*row { listed.moved(now.done); }
            me.local.downloads.send_replace(files);
        })
    }

    async fn start_local(self: &Arc<Self>) -> Result<(), Error> {
        if self.local_runs() {
            return Ok(());
        }
        let key = self.owner_key()?;
        let downloads = self.for_the_card();
        let starts = self.local.in_process().is_none();
        let started = self
            .local
            .start_or_attach(key, |generation| {
                (self.local_restart_hook(generation), self.local_idle_hook(generation))
            }, downloads)
            .await
            .inspect_err(|refusal| {
                if refusal.code == "machine_not_answering" {
                    self.local_silent(refusal);
                }
            })?;
        match started {
            crate::local::StartedLocal::InProcess { endpoint, machine } => {
                if starts {
                    let machines = Arc::downgrade(self);
                    machine.forget_gone(Arc::new(move |project| machines.upgrade().is_some_and(|me| crate::project::nowhere(me.store(), project))));
                    let calcifer = Arc::downgrade(&self.calcifer);
                    machine.keeps(Arc::new(move || calcifer.upgrade().and_then(|calcifer| calcifer.api.get()?.upgrade()).map(|api| api.projects.waited_for()).unwrap_or_default()));
                }
                self.put_local_in_process(endpoint, machine)
            }
            crate::local::StartedLocal::External(endpoint) => self.put_local(Some(endpoint), true),
        }
    }

    /// The machine calls it from a thread of its own, outside this runtime: so does `local_idle_hook`'s.
    fn local_restart_hook(self: &Arc<Self>, generation: u64) -> Arc<dyn Fn(i32) + Send + Sync> {
        let machines = Arc::downgrade(self);
        let runtime = tokio::runtime::Handle::current();
        Arc::new(move |code| {
            if let Some(me) = machines.upgrade() {
                let _runtime = runtime.enter();
                let task = me.clone();
                me.spawn(async move {
                    if code == engine::in_process::EXEC_EXIT {
                        tracing::info!(
                            code,
                            generation,
                            "in-process local machine activated a binary swap; restarting Calcifer on the updated cozy binary"
                        );
                        // Never reboot InProcessHost inside the old process (which would commit
                        // `pending.json` on the old binary). Trigger full Calcifer self-reexec
                        // via `Api::restart_updated`, or stop local without rebooting when running
                        // without an API server.
                        if let Some(api) = task.calcifer.api() {
                            api.restart_updated().await;
                        } else {
                            warn!(
                                generation,
                                "binary-swap update requested without a Calcifer API server; stopping local without rebooting the old binary"
                            );
                            task.local_stopped_if(Some(generation)).await;
                        }
                        return;
                    }
                    tracing::info!(code, generation, "restarting in-process local machine");
                    if !task.local_stopped_if(Some(generation)).await {
                        return;
                    }
                    if let Err(e) = task.local_up().await {
                        warn!("restarting in-process local machine: {}", e.message);
                    }
                });
            }
        })
    }

    fn local_idle_hook(self: &Arc<Self>, generation: u64) -> Arc<dyn Fn() + Send + Sync> {
        let machines = Arc::downgrade(self);
        let runtime = tokio::runtime::Handle::current();
        Arc::new(move || {
            if let Some(me) = machines.upgrade() {
                let _runtime = runtime.enter();
                let task = me.clone();
                me.spawn(async move {
                    task.local_exited(Some(generation)).await;
                });
            }
        })
    }

    /// `local` isn't answering (cl-977): `machine ls`/`show` and the page say why, and placement takes it as unreachable until
    /// it serves (its first frame clears it) or exits.
    fn local_silent(&self, refusal: &Error) {
        {
            let mut seen = lock(&self.seen);
            let seen = seen.entry("local".into()).or_default();
            seen.stopped = false;
            seen.since.get_or_insert(crate::store::now_ms());
            seen.unreachable = Some(refusal.message.clone());
        }
        self.calcifer.touch("local");
        self.calcifer.machine_changed();
    }

    /// What `text` names. A rental id names its machine whatever its state. A name or former
    /// name names the live machine that has it; several such are refused by rental id, and an
    /// ended machine is named only by its rental id: a Hub gives a name again once its rental ends.
    pub(crate) fn named(&self, text: &str) -> Result<Option<MachineRow>, Error> {
        let rows = self.store().machines_named(text).map_err(internal)?;
        if let Some(row) = rows.iter().find(|row| row.rental_id.as_deref().is_some_and(|id| id.eq_ignore_ascii_case(text))) {
            return Ok(Some(row.clone()));
        }
        let (ended, mut live): (Vec<MachineRow>, Vec<MachineRow>) =
            rows.into_iter().partition(|row| row.state == MachineState::Ended);
        match live.len() {
            0 if ended.is_empty() => Ok(None),
            0 => Err(ended_by_name(text, &ended)),
            1 => Ok(live.pop()),
            _ => Err(ambiguous(text, &live)),
        }
    }

    /// `named`, after the Hubs' word now when nothing here has the name: a rental another client of
    /// this account ordered since is recorded by that listing. `local` starts for it.
    pub(crate) async fn named_now(self: &Arc<Self>, text: &str) -> Result<MachineRow, Error> {
        if text.eq_ignore_ascii_case("local") {
            self.local_row()?;
            self.local_up().await?;
        }
        if let Ok(Some(row)) = self.named(text) {
            return Ok(row);
        }
        self.list_hubs().await;
        self.named(text)?.ok_or_else(|| not_found(text))
    }

    /// Stops `local` (serialized with `local_up()` under `self.local.starting`) only if its
    /// currently tracked host generation matches `expected_gen`. Returns `false` if a stale
    /// callback/watcher for an older host raced with a newly booted host.
    pub(crate) async fn local_stopped_if(self: &Arc<Self>, expected_gen: Option<u64>) -> bool {
        let _start = self.local.starting.lock().await;
        let current_gen = self.local.host_generation();
        match (expected_gen, current_gen) {
            (Some(expected), Some(current)) if expected == current => {}
            (Some(_), _) => return false,
            // An external-mode watcher (`None`) must never tear down a live in-process host.
            (None, Some(_)) => return false,
            (None, None) => {}
        }
        if let Some((_, _, task)) = lock(&self.watching).remove("local") {
            task.abort();
        }
        self.calcifer.clear_link("local");
        if !self.local.shutdown_locked(expected_gen).await {
            return false;
        }
        {
            let mut seen = lock(&self.seen);
            let seen = seen.entry("local".into()).or_default();
            (seen.stopped, seen.unreachable, seen.since) = (true, None, None);
        }
        self.calcifer.touch("local");
        self.calcifer.machine_changed();
        true
    }

    /// `local`'s Engine exited: tears down that exact generation (ignoring stale events from an
    /// older host), and while another computer's controller is authorized to use it, starts it
    /// again at once.
    async fn local_exited(self: &Arc<Self>, expected_gen: Option<u64>) {
        // Stopped broken (cl-977), it starts again at its next use, not at once: each start checks its GPUs again.
        let broken = lock(&self.seen).get("local").and_then(|seen| seen.frame.as_ref()).is_some_and(|frame| frame.broken.is_some());
        if !self.local_stopped_if(expected_gen).await {
            return;
        }
        if broken {
            return;
        }
        if self.local.authorized()
            && let Err(e) = self.local_up().await
        {
            warn!("starting this computer's machine again for its authorized controllers: {}", e.message);
        }
    }

    /// Ends a rental at its Hub (`ending` until the Hub affirms it), or removes an added machine
    /// from this controller immediately (`Owner decision (2026-12-18)`, `cl-1430`). `local` is
    /// never ended.
    pub(crate) async fn end(self: &Arc<Self>, text: &str, force: bool) -> Result<Ended, Error> {
        if text.eq_ignore_ascii_case("local") {
            return Err(local_refusal());
        }
        if let Some(order) = self.order_named(text)? {
            return self.stop_order(order);
        }
        let row = self.named_now(text).await?;
        if row.kind == MachineKind::Local {
            return Err(local_refusal());
        }
        if row.state == MachineState::Ended {
            return Ok(Ended {
                machine: self.picture(&row)?,
                changed: false,
                abandoned: vec![],
            });
        }
        if row.kind == MachineKind::Peer {
            let pending = self.pending_end(&row.name)?;
            if pending.is_none() {
                self.leave_peer(&row).await;
                self.ended(&row.name, "removed from this computer");
                let machine = self.picture(&self.row(&row.name)?)?;
                return Ok(Ended {
                    machine,
                    changed: true,
                    abandoned: vec![],
                });
            }
        }
        self.end_here(row, force)
    }

    /// Starts a rental's 15-minute idle clock over, once the machine acknowledges it.
    pub(crate) async fn keepalive(&self, text: &str) -> Result<Keepalive, Error> {
        let (row, link) = self.linked(text)?;
        let frame = link
            .keepalive()
            .await
            .map_err(|e| refusal(&row.name, e))?;
        let idle_deadline_ms = deadline(&frame);
        self.observe(&row.name, frame);
        Ok(Keepalive {
            acknowledged_at_ms: crate::store::now_ms(),
            idle_deadline_ms,
        })
    }

    /// Pauses speculative prewarm and evicts idle GPU residency (idle `cozy-runtime`
    /// executors/daemons) on `text` without restarting the machine, or resumes
    /// speculative prewarm when `resume_prewarm` is true (`ev-025`).
    pub(crate) async fn evict(
        self: &Arc<Self>,
        text: &str,
        resume_prewarm: bool,
    ) -> Result<MachineEvicted, Error> {
        let (row, link) = self.linked(text)?;
        if resume_prewarm {
            self.lists.resume_prewarm(self, &row.name);
            return Ok(MachineEvicted {
                machine: row.name,
                evicted_executors: 0,
                evicted_daemons: 0,
                active_runs: 0,
                prewarm_paused: false,
            });
        }
        self.lists.empty_machine(&row.name, &link).await;
        let evicted = link.evict().await.map_err(|e| refusal(&row.name, e))?;
        if let Ok(frame) = link.status().await {
            self.observe(&row.name, frame);
        }
        Ok(MachineEvicted {
            machine: row.name,
            evicted_executors: evicted.evicted_executors,
            evicted_daemons: evicted.evicted_daemons,
            active_runs: evicted.active_runs,
            prewarm_paused: true,
        })
    }

    /// Deterministically replays the active boot of `text`'s scheduler WAL (`GET /v1/scheduler/replay`).
    pub(crate) async fn scheduler_replay(&self, text: &str, from_seq: Option<u64>) -> Result<v1::SchedulerReplayReport, Error> {
        let (row, link) = self.linked(text)?;
        link.scheduler_replay(from_seq).await.map_err(|e| refusal(&row.name, e))
    }

    /// The newest `lines` whole lines (0: all) of a log the machine keeps, of those the ones from `since_ms` on.
    /// A machine that cannot answer (ended, lost, unreachable) answers its own lines Calcifer kept of its engine log.
    pub(crate) async fn logs(&self, text: &str, log: MachineLog, lines: u64, since_ms: Option<i64>) -> Result<Vec<u8>, Error> {
        let read = match self.linked(text) {
            Ok((row, link)) => link.read_log(log_name(log), lines, since_ms).await.map_err(|e| log_refusal(&row.name, log, e)),
            Err(error) => Err(error),
        };
        match read {
            Err(error)
                if matches!(
                    error.code.as_str(),
                    "machine_ended" | "machine_unreachable" | "machine_unanswered" | "machine_name_ended"
                ) =>
            {
                let Some(row) = self.kept_named(text)? else { return Err(error) };
                if log != MachineLog::Engine {
                    return Err(Error::new(
                        Kind::NotFound,
                        "machine_log_not_kept",
                        format!("{} isn't answering, and Cozy keeps a copy of its engine log only.", row.name),
                    )
                    .next(format!("cozy machine logs {}", row.name)));
                }
                self.kept_log(&row.name, lines)
                    .map(String::into_bytes)
                    .ok_or_else(|| error.remedy("Cozy didn't keep any of its log."))
            }
            read => read,
        }
    }

    /// As `logs`, or the lines after `after` (a batch's place), then each batch as the machine
    /// appends it.
    pub(crate) async fn follow_logs(
        &self,
        text: &str,
        log: MachineLog,
        lines: u64,
        after: Option<&str>,
    ) -> Result<crate::link::Live<v1::LogLines>, Error> {
        let (row, link) = self.linked(text).map_err(|error| match self.kept_named(text) {
            Ok(Some(row)) if log == MachineLog::Engine && self.kept_log(&row.name, 1).is_some() => error
                .remedy("Without --follow, it prints the copy of its log Cozy kept."),
            _ => error,
        })?;
        let lines = link.follow_log(log_name(log), lines, after).await;
        lines.map_err(|e| log_refusal(&row.name, log, e))
    }

    /// Its GPUs' use, once a second while followed (cl-1100), across its restarts and updates. One that can't say yet (starting,
    /// restarting into an update, or on a Cozy from before cl-1100, as a new rental is on its image's) is asked again as the machines
    /// report, at most once a `GPUS_AGAIN`, and is never refused for it (cl-1117: a rental's drawer, open as it became ready on its
    /// image's 0.25.0, was answered 404 and read nothing after its update). A machine's own report is the cue: a restart quick enough
    /// that it never went out of reach is told by nothing else. It ends when the machine does; an unknown or ended one is refused,
    /// and one not up yet or out of reach is waited for.
    pub(crate) fn follow_gpus(self: &Arc<Self>, text: &str) -> Result<impl futures_util::Stream<Item = v1::GpuUse> + Send + 'static, Error> {
        let row = self.live_named(text)?;
        let changed = self.calcifer.machines_changed();
        let start = (self.clone(), row.name, changed, None::<link::Live<v1::GpuUse>>, None::<std::time::Instant>);
        Ok(futures_util::stream::unfold(start, |(me, name, mut changed, mut readings, mut asked)| async move {
            loop {
                if let Some(live) = readings.as_mut() {
                    if let Some(Ok(reading)) = live.next().await {
                        return Some((reading, (me, name, changed, readings, asked)));
                    }
                    readings = None;
                } else {
                    if let Some(wait) = asked.and_then(|at| GPUS_AGAIN.checked_sub(at.elapsed())) {
                        tokio::time::sleep(wait).await;
                    }
                    asked = Some(std::time::Instant::now());
                    if let Ok(Some(link)) = me.calcifer.link(&name)
                        && let Ok(live) = link.follow_gpus().await
                    {
                        readings = Some(live);
                        continue;
                    }
                }
                // Nothing to read now: asked again as the machines report.
                if changed.changed().await.is_err() || me.store().machine(&name).ok().flatten().is_none_or(|row| row.state == MachineState::Ended) {
                    return None;
                }
            }
        }))
    }

    /// Its GPUs' use now (cl-1191, `cozy machine show`): the first reading of the machine's stream, which it reads at once. One on a
    /// Cozy from before cl-1100 is `machine_gpu_use_unknown`.
    pub(crate) async fn gpu_use_now(&self, text: &str) -> Result<v1::GpuUse, Error> {
        let (row, link) = self.linked(text)?;
        let unknown = || Error::new(
            Kind::NotFound,
            "machine_gpu_use_unknown",
            format!("{} runs an older Cozy that doesn't report GPU use. It will once it updates.", row.name),
        );
        let mut readings = link.follow_gpus().await.map_err(|e| match e {
            LinkError::NotFound => unknown(),
            e => refusal(&row.name, e),
        })?;
        match readings.next().await {
            Some(Ok(reading)) => Ok(reading),
            Some(Err(e)) => Err(refusal(&row.name, e)),
            None => Err(refusal(&row.name, LinkError::Unanswered("its GPU stream ended before a reading".into()))),
        }
    }

    /// The machines not ended, by name: those whose GPU use a page may show (cl-1191).
    pub(crate) fn live_names(&self) -> Vec<String> {
        let rows = self.store().machines().unwrap_or_default();
        rows.into_iter().filter(|row| row.state != MachineState::Ended).map(|row| row.name).collect()
    }

    /// Returns `(machine_name, tls_pin)` for every live remote machine owned by this account
    /// (`Trust::Own`, excluding `local` and joined `Trust::Peer` machines).
    pub(crate) fn live_own_remote_machines(&self) -> Vec<(String, [u8; 32])> {
        let Ok(rows) = self.store().live_machines() else {
            return Vec::new();
        };
        rows.into_iter()
            .filter(|row| row.name != "local" && row.state != MachineState::Ended && !row.trust.is_peer())
            .filter_map(|row| Some((row.name, row.endpoint?.pin)))
            .collect()
    }

    /// Closes each scope on its machine at once, and ends those of this computer's runs there that its lock didn't wait for. A machine
    /// locks a project by itself when nobody uses it there any more, so one that gives no answer is followed anew: what this computer
    /// had open there counts no more as its new Status stream begins. It's asked again until it has answered.
    pub(crate) async fn lock_project_scopes(self: &Arc<Self>, targets: Vec<RemoteScope>, timeout: Duration) {
        let mut resolved = Vec::new();
        for target in targets {
            let name = &target.machine;
            let Ok(Some(row)) = self.store().machine(name) else {
                continue;
            };
            if row.state == MachineState::Ended || row.trust.is_peer() {
                continue;
            }
            let link = self.calcifer.link(name).ok().flatten();
            resolved.push((target, link));
        }
        for target in self.lock_scopes(resolved, timeout).await {
            let name = target.machine.clone();
            if let Some((_, _, task)) = lock(&self.watching).remove(&name) {
                task.abort();
                self.lists.unfollowed(&name);
            }
            if let Ok(Some(row)) = self.store().machine(&name) {
                self.watch(&row);
            }
            self.spawn(self.clone().lock_scope_once_it_answers(target, timeout));
        }
    }

    /// `target` is closed there, and its runs ended, as soon as the machine answers, unless it ended meanwhile. If the project is open
    /// again by then, only for the runs, which nobody else ends: its next request there opens it again. Kept in memory only: after a
    /// restart of Calcifer the runs go on to their end, and the machine closes the project by itself.
    async fn lock_scope_once_it_answers(self: Arc<Self>, mut target: RemoteScope, timeout: Duration) {
        let mut changed = self.calcifer.machine_watch(&target.machine);
        let (mut pause, never) = (crate::Pause::default(), tokio::sync::Notify::new());
        loop {
            pause.wait(&never, Some(&mut changed)).await;
            target.machine = self.calcifer.machine_name_now(&target.machine);
            let same = |open: &RemoteScope| open.machine == target.machine && open.scope == target.scope;
            if self.ended_here(&target.machine) || (target.cancel.is_empty() && crate::project::vault::remote_scopes(&self).iter().any(same)) {
                return;
            }
            let link = self.calcifer.link(&target.machine).ok().flatten();
            if self.lock_scopes(vec![(target.clone(), link)], timeout).await.is_empty() {
                return;
            }
        }
    }

    /// Closes each scope on its machine over the connection given; answers those whose machine gave no answer to it.
    async fn lock_scopes(&self, targets: Vec<(RemoteScope, Option<Link>)>, timeout: Duration) -> Vec<RemoteScope> {
        let futs = targets.into_iter().map(|(target, link)| async move {
            let Some(link) = link else { return Some(target) };
            let answer = tokio::time::timeout(timeout, link.lock_vault_scope(&target.scope, &target.cancel)).await;
            match answer {
                Ok(Ok(()) | Err(LinkError::NotFound)) => None,
                Ok(Err(LinkError::Refused { ref code, .. }))
                    if matches!(code.as_str(), "vault_scope_not_found" | "vault_not_sealed" | "route_not_found") =>
                {
                    None
                }
                Ok(Err(error)) => {
                    let code = match &error { LinkError::Refused { code, .. } => code.as_str(), _ => "machine_unreachable" };
                    tracing::debug!(machine = %target.machine, code, "it didn't lock a project");
                    Some(target)
                }
                Err(_) => {
                    tracing::debug!(machine = %target.machine, "it didn't answer a project's lock in time");
                    Some(target)
                }
            }
        });
        futures_util::future::join_all(futs).await.into_iter().flatten().collect()
    }

    /// The machine whose kept lines `text` reads: as `named`, or by its name the one ended machine that had it when no live
    /// one has (a rental id names it too; an added machine has none).
    fn kept_named(&self, text: &str) -> Result<Option<MachineRow>, Error> {
        match self.named(text) {
            Err(error) if error.code == "machine_name_ended" => {
                let mut ended = self.store().machines_named(text).map_err(internal)?;
                ended.retain(|row| row.state == MachineState::Ended);
                match ended.len() {
                    1 => Ok(ended.pop()),
                    _ => Err(error),
                }
            }
            named => named,
        }
    }

    pub(crate) fn row(&self, name: &str) -> Result<MachineRow, Error> {
        self.store()
            .machine(name)
            .map_err(internal)?
            .ok_or_else(|| not_found(name))
    }

    /// A machine and its connection, which it has only once it has an endpoint.
    pub(crate) fn linked(&self, text: &str) -> Result<(MachineRow, Link), Error> {
        let row = self.live_named(text)?;
        match self.calcifer.link(&row.name) {
            Ok(Some(link)) => Ok((row, link)),
            Ok(None) => Err(Error::new(
                Kind::Unavailable,
                "machine_booting",
                format!("{} is still starting up.", row.name),
            )
            .next(format!("cozy machine show {}", row.name))),
            Err(e) => Err(Error::new(Kind::Unavailable, "machine_unreachable", e)),
        }
    }

    /// Resolves a paired `VaultPeer` machine by name/alias and constructs its pinned-TLS client.
    /// Refuses rentals, `local`, and compute-only peers with actionable pairing hints.
    pub(crate) async fn vault_peer(
        &self,
        text: &str,
    ) -> Result<(MachineRow, crate::machine_client::Machine), Error> {
        let row = self.live_named(text)?;
        match row.kind {
            MachineKind::Rental => {
                return Err(Error::new(
                    Kind::Forbidden,
                    "vault_tier_required",
                    format!(
                        "{} is a rented compute machine and cannot hold encrypted project vaults.",
                        row.name
                    ),
                )
                .remedy("Pair a trusted personal machine with vault sync enabled.")
                .next("cozy machine share --vault-sync"));
            }
            MachineKind::Local => {
                return Err(Error::new(
                    Kind::Validation,
                    "vault_peer_local",
                    "Cannot sync a project vault to `local` (this computer).",
                )
                .remedy("Choose a paired peer machine with vault sync enabled.")
                .next("cozy machine ls"));
            }
            MachineKind::Peer => {
                if !row.tier.is_some_and(wire::PeerTier::allows_vault_sync) {
                    return Err(Error::new(
                        Kind::Forbidden,
                        "vault_tier_required",
                        format!(
                            "{} is paired for compute only (not a vault_peer).",
                            row.name
                        ),
                    )
                    .remedy(
                        "Re-pair this machine with `--vault-sync` to allow encrypted vault sync.",
                    )
                    .next("cozy machine share --vault-sync"));
                }
            }
            MachineKind::Unknown => {
                return Err(Error::new(
                    Kind::Forbidden,
                    "vault_tier_required",
                    format!(
                        "{} has an unrecognized machine kind and cannot hold encrypted project vaults.",
                        row.name
                    ),
                )
                .remedy("Pair a trusted personal machine with vault sync enabled.")
                .next("cozy machine share --vault-sync"));
            }
        }
        if self.peer_needs_pairing(&row) {
            return Err(Error::new(
                Kind::Credential,
                "peer_needs_pairing",
                format!(
                    "Pair again: on {} run `cozy machine share --tier vault`, here `cozy machine join`.",
                    row.name
                ),
            )
            .next("cozy machine join"));
        }
        let endpoint = row.endpoint.as_ref().ok_or_else(|| {
            Error::new(
                Kind::Unavailable,
                "machine_booting",
                format!("{} has no endpoint yet.", row.name),
            )
            .next(format!("cozy machine show {}", row.name))
        })?;
        let key = signer(&row.key)?;
        let auth = crate::machine_client::Auth::Key {
            key: Arc::new(key),
            pin: endpoint.pin,
            legacy_rental_worker: None,
        };
        let client = crate::machine_client::Machine::with_addresses(
            &endpoint.address,
            &endpoint.addresses,
            endpoint.pin,
            auth,
        )
        .map_err(|e| {
            Error::new(
                Kind::Unavailable,
                "machine_unreachable",
                format!("{} couldn't be configured: {e}.", row.name),
            )
        })?;
        if endpoint.addresses.len() > 1 {
            let _ = client.select_reachable().await;
        }
        Ok((row, client))
    }

    /// The machine `text` names, refused when there's none or it has ended.
    fn live_named(&self, text: &str) -> Result<MachineRow, Error> {
        let row = self.named(text)?.ok_or_else(|| not_found(text))?;
        if row.state == MachineState::Ended {
            return Err(Error::new(Kind::Conflict, "machine_ended", format!("{} has ended.", row.name)).next("cozy machine ls"));
        }
        Ok(row)
    }

    /// The machine as `GET /v1/machines` answers it.
    pub(crate) fn picture(&self, row: &MachineRow) -> Result<Machine, Error> {
        self.picture_for(row, &[])
    }

    /// Whether `name` is ready (`MachineState::Ready`, serving — whether idle or busy).
    pub(crate) fn ready(&self, name: &str) -> bool {
        let picture = || {
            let row = self.store().machine(name).map_err(internal)?;
            let load = self.calcifer.machine_load(true).map_err(internal)?;
            row.map(|row| self.picture_for_with_load(&row, &[], &load)).transpose()
        };
        picture().ok().flatten().is_some_and(|machine| machine.state == MachineState::Ready)
    }

    /// Whether `name` is ready and runs nothing. What it's just stopping doesn't count (cl-1766): one look at the runs says both, or one
    /// that ends between two would count as work.
    pub(crate) fn idle(&self, name: &str) -> bool {
        let picture = || {
            let row = self.store().machine(name).map_err(internal)?;
            let load = self.calcifer.machine_load(true).map_err(internal)?;
            row.map(|row| self.picture_for_with_load(&row, &[], &load)).transpose()
        };
        picture().ok().flatten().is_some_and(|machine| machine.state == MachineState::Ready && machine.running == 0)
    }

    /// The machine, its installs and downloads naming those of `projects`' own runs that wait on each: never another project's, nor a
    /// locked one's, which are counted (`operation`).
    pub(crate) fn picture_for(&self, row: &MachineRow, projects: &[String]) -> Result<Machine, Error> {
        let load = self.calcifer.machine_load(false).map_err(internal)?;
        self.picture_for_with_load(row, projects, &load)
    }

    fn picture_for_with_load(
        &self,
        row: &MachineRow,
        projects: &[String],
        load: &HashMap<String, (u32, u32)>,
    ) -> Result<Machine, Error> {
        let store = self.store();
        let ending = self.pending_end(&row.name)?;
        // `row` may have been read before its end settled (a list reads every row, then each one's asks): an end that is no
        // longer pending ended it first (`finish_end`), so the row is read again after its asks, never an old state beside them.
        let again = match ending.is_none() && row.state != MachineState::Ended && row.rental_id.is_some() {
            true => store.machine(&row.name).map_err(internal)?,
            false => None,
        };
        let row = again.as_ref().unwrap_or(row);
        let mut machine = Machine::from(row);
        if row.kind == MachineKind::Local {
            machine.reach = self.local.reach();
            machine.addresses = self.local.reach_addresses();
            machine.peers = self.local.admitted_peers();
            machine.pairing_open_until_ms = self.local.pairing_open_until_ms();
            machine.disk_full = if self.local.running() { None } else { self.local.disk_full(false) };
        }
        if self.peer_needs_pairing(row) {
            machine.needs_pairing = true;
            if machine.reason.is_none() {
                machine.reason = Some(format!(
                    "Pair again: on {} run `cozy machine share`, here `cozy machine join`.",
                    row.name
                ));
            }
        }
        machine.alias = store.alias(&row.name).map_err(internal)?;
        (machine.running, machine.queued) = load.get(&row.name).copied().unwrap_or_default();
        machine.jobs = (store.jobs_on(&row.name, row.kind == MachineKind::Local).map_err(internal)?.iter())
            .filter_map(|job| self.calcifer.record(job).ok())
            .collect();
        if let Some(ask) = ending.filter(|_| row.state != MachineState::Ended) {
            machine.state = MachineState::Ending;
            machine.end_unconfirmed = ask.reason.clone();
        } else if let Some(failed) = self.failed_end(row)? {
            machine.end_failed = Some(failed);
        }
        // Its Hub is ending it: ending, never ready but offline (Paul 11-17).
        if machine.state == MachineState::Ready
            && let Some(reason) = self.closing(&row.name)
        {
            machine.state = MachineState::Ending;
            machine.reason = Some(reason);
        }
        let (mut held, mut activity, mut finished, mut queue) = (vec![], vec![], vec![], vec![]);
        // Copied under the lock and worked out after it: a picture never holds up what a machine's Status says.
        let seen = lock(&self.seen).get(&row.name).map(|seen| Seen { frame: seen.frame.clone(), boot: seen.boot.clone(), attempt: seen.attempt.clone(), unreachable: seen.unreachable.clone(), silent: seen.silent.clone(), vouched: seen.vouched.clone(), unanswered: seen.unanswered, not_woken: seen.not_woken.clone(), ..*seen });
        if let Some(seen) = seen {
            if seen.stopped {
                machine.state = MachineState::Stopped;
            }
            machine.status = seen.frame.as_ref().map(|frame| {
                let left_out = crate::placement::may_leave_ram(row, frame);
                let takes_no_encrypted = left_out.map_or_else(String::new, |(why, what)| format!("it {why}, so an encrypted project's work doesn't go there. {what}"));
                MachineStatus { takes_no_encrypted, ..self.visible(&row.name, frame) }
            });
            held = seen.frame.as_ref().map(|f| f.runs.clone()).unwrap_or_default();
            activity = seen.frame.as_ref().map(|f| f.activity.clone()).unwrap_or_default();
            finished = seen.frame.as_ref().map(|f| f.finished.clone()).unwrap_or_default();
            queue = seen.frame.as_ref().and_then(|f| f.queue.clone()).unwrap_or_default();
            if row.kind == MachineKind::Local {
                let followed = lock(&self.project_activity);
                activity.extend(projects.iter().filter_map(|project| followed.get(project)).flatten().cloned());
            }
            machine.broken = broken_in(&row.name, &seen).filter(|_| row.state != MachineState::Ended);
            machine.unreachable = seen.unreachable;
            machine.unreachable_since_ms = seen.since;
            machine.boot = seen.boot;
            machine.attempt = seen.attempt;
        }
        if row.kind == MachineKind::Local {
            let words = self.local.downloads.borrow().as_ref().map(ToString::to_string);
            if words.is_some() || lock(&self.local.start).is_some() {
                (machine.state, machine.boot) = (MachineState::Booting, words);
            }
        }
        if let Some(status) = &mut machine.status {
            let listed: HashSet<String> = held.iter().map(|run| crate::store::calcifer_id(&run.id).to_owned()).collect();
            status.runs = held.into_iter().filter_map(|run| self.held(run, projects, &queue)).collect();
            let mut waiters = vec![];
            // A project's runs execute in its own engine (or wait to be sent): listed from its journal, as the machine holds them (cl-811).
            for project_run in self
                .calcifer
                .project_runs_on(&row.name)
                .into_iter()
                .filter(|run| !listed.contains(run.id.as_str()))
            {
                let default_state = match project_run.state {
                    crate::store::State::Accepted => "running",
                    _ => "queued",
                };
                // A locked project's (cl-1130): its state there, nothing of its project's.
                if crate::project::vault::hidden(&project_run.out_dir) {
                    let mut state = project_run.machine_state.clone().unwrap_or_else(|| default_state.into());
                    let gpus = self.live_run_gpus(&project_run.id, &state, &queue);
                    if self.hide_canceled_waiting_rewrite(&project_run, &gpus, &queue) {
                        continue;
                    }
                    if self.run_waiting_for_gpu(&project_run.id, &state, &gpus, &queue) {
                        state = "queued".into();
                    }
                    let mut locked = wire::LiveRun::locked(state);
                    locked.gpus = gpus;
                    status.runs.push(locked);
                    continue;
                }
                let Ok(mut run) = self.calcifer.record(&project_run) else { continue };
                let outside = outside(&project_run, projects);
                let mut state = run.machine_state.clone().unwrap_or_else(|| default_state.into());
                let gpus = self.live_run_gpus(&project_run.id, &state, &queue);
                if self.hide_canceled_waiting_rewrite(&project_run, &gpus, &queue) {
                    continue;
                }
                if let Some(progress) = run.progress.as_ref().filter(|progress| !progress.waiting_on.is_empty() && projects.contains(&project_run.owner)) {
                    waiters.push(Waiter {
                        id: project_run.id.as_str().to_owned(),
                        project: project_run.owner.clone(),
                        number: project_run.number,
                        name: self.calcifer.run_name(&project_run),
                        on: progress.waiting_on.clone(),
                    });
                }
                let mut waiting = if outside { String::new() } else { run.waiting.clone().unwrap_or_default() };
                if self.run_waiting_for_gpu(&project_run.id, &state, &gpus, &queue) {
                    state = "queued".into();
                    run.machine_state = Some("queued".into());
                    if !outside && waiting.is_empty() {
                        waiting = "waiting for a GPU".into();
                        run.waiting = Some(waiting.clone());
                    }
                }
                status.runs.push(wire::LiveRun {
                    id: project_run.id.to_string(),
                    state,
                    waiting,
                    run: Some(if outside { run.outsider() } else { run }),
                    locked: false,
                    gpus,
                });
            }
            status.finished = finished.iter().filter_map(|operation| self.operation(&row.name, operation, projects, &[])).collect();
            status.activity = merged(activity).iter().filter_map(|operation| self.operation(&row.name, operation, projects, &waiters)).collect();
            // Every other client's runs there, as the machine says them (cl-1193): counted with this computer's.
            let packages = self.calcifer.packages();
            status.others = queue
                .iter()
                .filter(|root| !self.sent_here(root))
                .map(|root| client_run(root, packages.as_deref()))
                .collect();
            let going = status.others.iter().filter(|run| run.running).count() as u32;
            machine.running += going;
            machine.queued += status.others.len() as u32 - going;
        }
        let frame = self.frame(&row.name);
        machine.rc = self.rc_follow(&row.name, frame.as_ref());
        machine.held = self.held_by_hand(&row.name);
        machine.unheld = self.unheld(&row.name, frame.as_ref());
        machine.operations = self.calcifer.operations_with(&row.name, projects);
        let asked = match row.kind {
            MachineKind::Rental => store.rent_ask(&row.name).map_err(internal)?,
            _ => None,
        };
        self.hubs.describe(&mut machine, asked.as_ref());
        machine.ssh = self.ssh(&machine);
        Ok(machine)
    }

    /// Whether this computer ordered `row` (its key was minted here; another client's rental is reached with the device key). Only
    /// Cozy's own moves ask (the RC follower, a package's floor, this cozy's minor): a hold by hand lives in the store of the computer
    /// that made it, so another computer's rental may be held on a candidate build this one can't see; it moves only by hand. Until
    /// the machine carries its hold (cl-1260, 0.28), this is the one place a rental's orderer counts (cl-1224).
    pub(crate) fn ordered_here(&self, row: &MachineRow) -> bool {
        row.kind != MachineKind::Rental || config::Origin::parse(&row.hub).map_or(true, |hub| row.key != hub.device_key(&self.home))
    }

    /// The runs other clients of the account have on the machine, running or queued, as `frame`'s queue says them (cl-1224): one with
    /// any is never moved (to a minor, a package's floor, the RC) for this computer's sake, which would drain or hold up their work.
    pub(crate) fn others_on(&self, frame: &v1::StatusFrame) -> usize {
        frame.queue.iter().flatten().filter(|root| !self.sent_here(root)).count()
    }

    /// Whether this computer sent `root`: the machine says so, or (a machine before cl-1193) its id is one of this computer's runs.
    fn sent_here(&self, root: &v1::Queued) -> bool {
        let id = crate::store::calcifer_id(&root.run);
        root.own || (!id.is_empty() && (crate::prefetch::listed(id) || self.calcifer.active_run(id).is_some()))
    }

    /// `frame` as this controller's own views show it. Its models and installed packages are the machine's, whoever's run put them
    /// there (Paul, 11-13: "models / packages installed are machine-specific (not project specific)"); of its warm set, only what
    /// Calcifer's own runs set, as a project's warm items carry its inputs.
    fn visible(&self, name: &str, frame: &v1::StatusFrame) -> MachineStatus {
        let mut visible = frame.clone();
        for environment in &mut visible.environments {
            environment.warning.clear();
        }
        visible.warm = self.calcifer.maintenance_warm(name, std::mem::take(&mut visible.warm));
        for process in visible.node.stuck.iter_mut().filter(|process| process.command != v1::STUCK_ENGINE) {
            process.command.clear();
        }
        let mut status = status(&visible, &self.hubs);
        let packages = self.calcifer.packages();
        for item in &mut status.ahead {
            item.speculative = item.id.starts_with(crate::prefetch::PREPARE);
            let (label, model) = self.lists.describe(name, &item.id, &frame.activity, packages.as_deref());
            item.display_label = label.clone();
            item.label = label;
            item.model = model;
        }
        if !self.dev {
            status.node.capabilities.retain(|cap| cap != v1::node_cap::REMOTE_BUILD);
        }
        // When its GPUs are free of what it holds, as placement counts it (cl-1107): to 10 s, so a countdown isn't a change.
        status.busy_until_ms = crate::placement::busy_ms(self, frame).map(|ms| (crate::store::now_ms() + ms as i64 + 9_999) / 10_000 * 10_000);
        // An update says what it waits for by this controller's run numbers.
        status.update = (frame.update.as_ref())
            .map(|u| self.calcifer.machine_waiting_for(&u.waiting_for).unwrap_or_else(|| Some(&u.waiting).filter(|w| !w.is_empty()).unwrap_or(&u.state).clone()))
            .unwrap_or_default();
        status
    }

    /// The `ssh` that logs in to a rental rented with a key: its known-hosts file is its own, under this computer's home.
    fn ssh(&self, machine: &Machine) -> Option<wire::Ssh> {
        let (rental, address) = machine.rental_id.as_ref().zip(machine.rental.as_ref()?.ssh.as_deref())?;
        let (host, port) = address.rsplit_once(':')?;
        let known = self.hubs.home().ssh();
        let _ = std::fs::create_dir_all(&known);
        let args = vec![
            "ssh".to_owned(),
            "-p".to_owned(),
            port.to_owned(),
            "-o".to_owned(),
            "StrictHostKeyChecking=accept-new".to_owned(),
            "-o".to_owned(),
            format!("UserKnownHostsFile={}", self.hubs.home().ssh_known_hosts(rental).display()),
            format!("root@{}", host.trim_start_matches('[').trim_end_matches(']')),
        ];
        let word = |arg: &String| match arg.chars().any(|c| c.is_whitespace() || "'\"\\$`".contains(c)) {
            true => format!("'{}'", arg.replace('\'', r"'\''")),
            false => arg.clone(),
        };
        let line = args.iter().map(word).collect::<Vec<_>>().join(" ");
        Some(wire::Ssh { args, line })
    }

    fn live_run_gpus(&self, id: &RunId, state: &str, queue: &[v1::Queued]) -> Vec<u32> {
        resolve_live_run_gpus(id.as_str(), state, self.calcifer.live_gpus(id), queue)
    }

    /// Whether a degree-0 orchestrator run (e.g. `_/prompt-enhancer/enhance`) whose engine state
    /// is `"running"` on CPU is actually waiting for a GPU grant behind another active job
    /// (`cl-1855`). Derived purely from existing engine `StatusFrame.queue` fields and Calcifer's
    /// live enhancer stage without adding any extra engine reporting channel.
    fn run_waiting_for_gpu(
        &self,
        id: &RunId,
        state: &str,
        gpus: &[u32],
        queue: &[v1::Queued],
    ) -> bool {
        if state != "running" || !gpus.is_empty() {
            return false;
        }
        if self
            .calcifer
            .api()
            .is_some_and(|api| api.enhancer.is_run_waiting(id))
        {
            return true;
        }
        let Some(mine) = queue
            .iter()
            .find(|q| !q.run.is_empty() && crate::store::calcifer_id(&q.run) == id.as_str())
        else {
            return false;
        };
        if mine.gpu_waits {
            return true;
        }
        mine.running
            && !mine.widths.is_empty()
            && mine.width == 0
            && mine.gpu_at_unix_ms == 0
            && queue.iter().any(|other| {
                other.running
                    && !other.gpus.is_empty()
                    && crate::store::calcifer_id(&other.run) != id.as_str()
            })
    }

    /// Whether `row` is a speculative prompt-enhancement rewrite (`Priority::Batch`, never
    /// chat summarization or shot division).
    pub(crate) fn is_speculative_rewrite(&self, row: &crate::store::RunRow) -> bool {
        if self.calcifer.is_speculative_rewrite(&row.id) {
            return true;
        }
        // Calcifer has started again since.
        if row.spec.priority != v1::Priority::Batch {
            return false;
        }
        let target = row.target.trim().split('@').next().unwrap_or_default();
        let target = target.strip_prefix("_/").unwrap_or(target);
        target == "prompt-enhancer/enhance"
    }

    /// Whether `id` currently holds a GPU or was granted one on this machine.
    fn run_holds_or_had_gpu(&self, id: &RunId, gpus: &[u32], queue: &[v1::Queued]) -> bool {
        if !gpus.is_empty() || self.calcifer.had_gpu(id) {
            return true;
        }
        queue.iter().any(|q| {
            !q.run.is_empty()
                && crate::store::calcifer_id(&q.run) == id.as_str()
                && (!q.gpus.is_empty() || q.width > 0 || q.gpu_at_unix_ms > 0)
        })
    }

    /// Only a canceled speculative prompt-enhancement rewrite that was still waiting for a GPU
    /// (never granted one) disappears immediately from Machine Queue. Any canceled run still
    /// holding a GPU — and any non-speculative-rewrite `Batch` run (such as chat summarization
    /// or shot division) — stays listed as `"Canceling"` until settled (`cl-1855`).
    fn hide_canceled_waiting_rewrite(
        &self,
        row: &crate::store::RunRow,
        gpus: &[u32],
        queue: &[v1::Queued],
    ) -> bool {
        row.cancel_requested
            && self.is_speculative_rewrite(row)
            && !self.run_holds_or_had_gpu(&row.id, gpus, queue)
    }

    /// A run the machine holds for this controller, with this controller's record of it: Calcifer's own or an open project's, a locked
    /// one's by its state alone, an encrypted one's to a reader not showing `projects` its own as an outsider may know it (cl-1242).
    fn held(&self, run:v1::RunState, projects:&[String], queue:&[v1::Queued])->Option<wire::LiveRun> {
        // A run sent again (cl-935) is `<id>~<attempt>` there.
        let row=self.calcifer.active_run(crate::store::calcifer_id(&run.id))?;
        if row.state == crate::store::State::Settled {
            return None;
        }
        let gpus = if !run.gpus.is_empty() {
            run.gpus
        } else {
            self.live_run_gpus(&row.id, &run.state, queue)
        };
        if self.hide_canceled_waiting_rewrite(&row, &gpus, queue) {
            return None;
        }
        let mut state = run.state;
        let waiting_gpu = self.run_waiting_for_gpu(&row.id, &state, &gpus, queue);
        if waiting_gpu {
            state = "queued".into();
        }
        // A locked project's (cl-1130): its state there, nothing of its project's.
        if crate::project::vault::hidden(&row.out_dir) {
            let mut locked = wire::LiveRun::locked(state);
            locked.gpus = gpus;
            return Some(locked);
        }
        if outside(&row, projects) {
            let mut out = self.calcifer.record(&row).ok().map(|run| run.outsider());
            if waiting_gpu && let Some(r) = out.as_mut() {
                r.machine_state = Some("queued".into());
            }
            return Some(wire::LiveRun {run:out,id:run.id,state,waiting:String::new(),locked:false,gpus});
        }
        let mut waiting = self.calcifer.runs_named_for(&run.waiting, Some(row.id.as_str()));
        let mut record = self.calcifer.record(&row).ok();
        if waiting_gpu {
            if waiting.is_empty() {
                waiting = "waiting for a GPU".into();
            }
            if let Some(r) = record.as_mut() {
                r.machine_state = Some("queued".into());
                if r.waiting.as_deref().unwrap_or_default().is_empty() {
                    r.waiting = Some(waiting.clone());
                }
            }
        }
        Some(wire::LiveRun {run:record,id:run.id,state,waiting,locked:false,gpus})
    }

    /// `text` with each run it names as people know it (`Calcifer::runs_named`).
    fn runs_named(&self, text: &str) -> String {
        self.calcifer.runs_named(text)
    }

    /// `operation` as a reader showing `projects` sees it (cl-1205; Paul: models are machine-wide, projects isolate files and runs): what
    /// the machine fetches or installs, its bytes, rate and time left, to any reader on the account. Which runs wait on it is scoped:
    /// maintenance runs and runs of `projects` by number and name, every other one (another project's, a locked one's, another client's)
    /// only counted (`unnamed`). A download, and a published package's install, is one item whichever projects' runs wait on it (cl-1205,
    /// cl-1218); a local package's install is its project's, in its private scope (`resource_key`): only its views read it.
    /// `waiters`: the runs of `projects` that say they wait on downloads or installs, which this computer's machine counts and names only
    /// in their project's scope.
    fn operation(&self,machine:&str,operation:&v1::Operation,projects:&[String],waiters:&[Waiter])->Option<wire::Operation> {
        let mut project=None;
        let (mut runs,mut names,mut unnamed)=(vec![],vec![],operation.unnamed);
        let mut named=HashSet::new();
        let mut has_speculative=false;
        let mut has_non_speculative=operation.unnamed>0;
        for id in &operation.runs {
            // A box's guess, or a job fetched ahead (cl-1104): no run, said by its boxes, in its project's views as any install is.
            if crate::prefetch::listed(id) {
                let is_prepare=id.starts_with(crate::prefetch::PREPARE);
                if is_prepare {
                    has_speculative=true;
                } else {
                    has_non_speculative=true;
                }
                match self.lists.owner(id).filter(|(of,_)| projects.contains(of)) {
                    Some((of,boxes)) => {
                        project=Some(of);
                        names.extend(boxes);
                    }
                    None if is_prepare => {
                        // Speculative machine-level preload (e.g. default Qwen-4 on rentals) or another
                        // project's speculative guess: never count it as an active user job.
                    }
                    None => unnamed+=1,
                }
                continue;
            }
            has_non_speculative=true;
            let id=crate::store::calcifer_id(id);
            if let Some(row)=self.calcifer.maintenance_store().run(id).ok().flatten() {
                runs.push(row.number);
                names.push(self.calcifer.named(&row));
                continue;
            }
            match self.calcifer.run_store(id) {
                Ok(crate::store::RunStore::Project(store)) if projects.iter().any(|project| project==store.project_id()) => {
                    let Some(row)=store.run(id).ok().flatten() else { unnamed+=1; continue };
                    project=Some(store.project_id().to_owned());
                    runs.push(row.number);
                    names.push(self.calcifer.run_name(&row));
                    named.insert(id.to_owned());
                }
                _ => unnamed+=1,
            }
        }
        // A run of `projects` whose record says it waits on this, which the Status read only counted, is named (cl-1230: `cozy machine
        // show` from a run's own project listed `"runs": []` while its `waiting_on` named this).
        for waiter in waiters.iter().filter(|waiter| waiter.on.contains(&operation.id) && !named.contains(&waiter.id)) {
            has_non_speculative=true;
            project=Some(waiter.project.clone());
            runs.push(waiter.number);
            names.push(waiter.name.clone());
            unnamed=unnamed.saturating_sub(1);
        }
        let packages = self.calcifer.packages();
        let speculative=has_speculative&&!has_non_speculative;
        let label=if speculative {
            let described=operation.runs.iter()
                .find(|id| id.starts_with(crate::prefetch::PREPARE))
                .map(|id| self.lists.describe(machine, id, std::slice::from_ref(operation), packages.as_deref()).0)
                .unwrap_or_default();
            if !described.is_empty() {
                described
            } else if operation.kind == "install" {
                crate::display_label::human_model_label(&operation.subject, "", packages.as_deref())
            } else {
                crate::display_label::human_model_label("", &operation.subject, packages.as_deref())
            }
        } else {
            String::new()
        };
        let display_label = crate::display_label::for_operation(
            &operation.kind,
            &operation.subject,
            &operation.components,
            &label,
            packages.as_deref(),
        );
        Some(wire::Operation {
            id:operation.id.clone(),kind:wire::OperationKind::of(&operation.kind),subject:operation.subject.clone(),release:operation.release.clone(),
            components:operation.components.clone(),lane:operation.lane.clone(),stage:operation.stage.clone(),bytes_done:operation.bytes_done,bytes_total:operation.bytes_total,
            bytes_here:operation.bytes_here,bytes_per_s:Some(operation.bytes_per_s).filter(|rate|*rate>=1.0),eta_s:operation.eta_s,share:None,
            started_at_ms:operation.started_at_unix_ms,ended_at_ms:Some(operation.ended_at_unix_ms).filter(|at|*at>0),used_ms:Some(operation.used_ms).filter(|at|*at>0),stops:false,runs,names,unnamed,project,speculative,label,display_label,
        })
    }

    /// What this computer's machine does for `project`'s own runs, followed in the project's scope while it has runs there: its runs
    /// execute in the project's own engine, whose installs and downloads only that scope's status lists. A locked project's ends.
    pub(crate) fn follow_project(self: &Arc<Self>, project: &str) {
        if lock(&self.project_activity).contains_key(project) { return; }
        lock(&self.project_activity).insert(project.to_owned(), vec![]);
        let (me, project) = (self.clone(), project.to_owned());
        self.spawn(async move {
            let listed = me.project_frames(&project).await;
            // Asked again no sooner: one that can't be followed now isn't tried in a loop.
            tokio::time::sleep(Duration::from_secs(1)).await;
            lock(&me.project_activity).remove(&project);
            if listed { me.calcifer.machine_changed(); }
        });
    }

    /// Whether it listed anything.
    async fn project_frames(&self, project: &str) -> bool {
        let mut listed = false;
        let working = || self.calcifer.project_store(project).and_then(|store| store.working("local")).is_ok_and(|n| n > 0);
        while working() {
            let scoped = (|| {
                self.calcifer.owner_of(project).filter(|owner| owner.in_place())?;
                let store = self.calcifer.project_store(project).ok()?;
                let scope = crate::private_io::scope_for_project(&store.located()).ok()?;
                Some(self.calcifer.link("local").ok()??.with_private(scope))
            })();
            let Some(link) = scoped else { return listed };
            if let Ok(mut frames) = link.watch().await {
                while let Some(Ok(frame)) = frames.next().await {
                    let quiet = frame.activity.is_empty();
                    listed |= !quiet;
                    if let Some(held) = lock(&self.project_activity).get_mut(project) { *held = frame.activity; }
                    self.calcifer.machine_changed();
                    if quiet && !working() { return listed; }
                }
            }
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
        listed
    }

    /// Keeps one `Status` stream open to the machine while it has an endpoint and has not ended.
    pub(crate) fn watch(self: &Arc<Self>, row: &MachineRow) {
        let mut watching = lock(&self.watching);
        let endpoint = row
            .endpoint
            .clone()
            .filter(|_| row.state != MachineState::Ended && !self.peer_needs_pairing(row));
        let local_gen = (row.kind == MachineKind::Local)
            .then(|| self.local.host_generation())
            .flatten();
        let current = watching.get(&row.name);
        if current.is_some_and(|(e, g, task)| Some(e) == endpoint.as_ref() && *g == local_gen && !task.is_finished()) {
            return;
        }
        if let Some((_, _, task)) = watching.remove(&row.name) {
            task.abort();
        }
        if let Some(endpoint) = endpoint {
            let task = self.spawn(self.clone().follow_status(row.name.clone(), row.kind, local_gen));
            watching.insert(row.name.clone(), (endpoint, local_gen, task));
        }
    }

    /// This computer's device key at `hub` changed or is gone: the connections to the rentals other computers ordered there end, and
    /// what follows is signed with the key there is now, if any. Open projects are locked before the connection ends; answers the
    /// rentals where one couldn't be.
    pub(crate) async fn device_key_changed(self: &Arc<Self>, hub: &config::Origin) -> Vec<String> {
        let mut rows = match self.store().live_machines() {
            Ok(rows) => rows,
            Err(e) => {
                warn!("ending the connections of {hub}'s rentals: {e}");
                return vec![];
            }
        };
        rows.retain(|row| row.hub == hub.as_str() && !self.ordered_here(row));
        let mut last = HashMap::new();
        for row in &rows {
            last.insert(row.name.as_str(), self.calcifer.cut_link(&row.name));
            if let Some((_, _, task)) = lock(&self.watching).remove(&row.name) {
                task.abort();
                self.lists.unfollowed(&row.name);
            }
        }
        // Read after the cut.
        let targets = crate::project::vault::remote_scopes(self).into_iter().filter_map(|open| {
            let link = last.get(open.machine.as_str())?.clone();
            Some((open, link))
        });
        let unlocked: BTreeSet<String> = self.lock_scopes(targets.collect(), crate::project::vault::REMOTE_LOCK_TIMEOUT).await.into_iter().map(|open| open.machine).collect();
        for row in &rows {
            self.watch(row);
        }
        unlocked.into_iter().collect()
    }

    /// Records the machine as gone for good: its runs settle as the core rules, and it is no
    /// longer watched.
    pub(crate) fn ended(&self, name: &str, reason: &str) {
        if let Err(e) = self.calcifer.machine_ended(name, reason) {
            warn!(machine = name, "recording its end: {e}");
        }
        self.cleanup_ended_rental_artifacts(name);
        if let Some((_, _, task)) = lock(&self.watching).remove(name) {
            task.abort();
        }
        if let Some(seen) = lock(&self.seen).get_mut(name) {
            (seen.boot, seen.attempt) = (None, None);
        }
        self.arrivals.send_modify(|n| *n += 1);
        self.calcifer.machine_changed();
    }

    /// Follows the machine's Status for as long as it lives. A broken stream is opened again,
    /// paced; the machine is unreachable only when no connection to it can be made, never for a
    /// stream that broke or an answer that is slow. For a rental that is unreachable its Hub is
    /// asked, paced apart, and its word is the only one that ends it. While its Hub says it is
    /// ending only its Hub is read, never the machine, until the Hub says it is gone.
    async fn follow_status(self: Arc<Self>, name: String, kind: MachineKind, local_gen: Option<u64>) {
        let (mut pause, mut hub_pause) = (Duration::ZERO, Duration::ZERO);
        let mut hub_at = tokio::time::Instant::now();
        loop {
            match self.store().machine(&name) {
                // A rental with no address is booting again on another host (th-405): its boot is followed, then its Status there.
                Ok(Some(row)) if row.state != MachineState::Ended && (kind != MachineKind::Rental || row.endpoint.is_some()) => {}
                _ => return,
            }
            let closing = self.closing(&name).is_some();
            let mut unreachable = false;
            if !closing {
                let streamed = self.status_frames(&name, &mut pause).await;
                self.stream_closed(&name);
                self.lists.unfollowed(&name);
                let error = match streamed {
                    Ok(()) if kind == MachineKind::Local => {
                        let me = self.clone();
                        self.spawn(async move { me.local_exited(local_gen).await });
                        return;
                    }
                    // A rental's word that it released itself is not its end: its Hub's is, as for
                    // any end. Until the Hub affirms it gone it is `ending`, and if this computer
                    // can't ask, it shows why and that it may still bill (`end_failed`).
                    Ok(()) if kind == MachineKind::Rental => {
                        if let Err(e) = self.released_itself(&name) {
                            warn!(machine = name, "confirming its release with its Hub: {}", e.message);
                        }
                        return;
                    }
                    Ok(()) => {
                        self.ended(&name, "released_by_pod");
                        return;
                    }
                    Err(error) => error,
                };
                if kind == MachineKind::Local && !self.local.running() {
                    let me = self.clone();
                    self.spawn(async move { me.local_exited(local_gen).await });
                    return;
                }
                if let LinkError::Unreachable(reason) = error {
                    self.unreachable(&name, reason);
                    unreachable = true;
                    if pause.is_zero() {
                        hub_pause = Duration::ZERO;
                    }
                }
                self.broken_from_here(&name);
            }
            let ask = kind == MachineKind::Rental && (closing || unreachable);
            if ask && tokio::time::Instant::now() >= hub_at {
                // One that's being woken is looked at more often: somebody waits for it.
                let most = if self.waking(&name) { 10 } else { 60 };
                hub_pause = (hub_pause * 2).clamp(Duration::from_secs(5), Duration::from_secs(most));
                hub_at = tokio::time::Instant::now() + hub_pause;
                if let Some(Word::Gone(_) | Word::Moved | Word::Replaced) = self.hub_word(&name).await {
                    return;
                }
            }
            match self.closing(&name).is_some() {
                true => tokio::time::sleep_until(hub_at).await,
                false => {
                    pause = (pause * 2).clamp(Duration::from_millis(500), Duration::from_secs(10));
                    tokio::time::sleep(pause).await;
                }
            }
        }
    }

    /// Reads the machine's Status frames until it says it released itself (`Ok`) or the stream
    /// breaks. Any frame resets the pause. While its frames show this computer's runs live there, a
    /// rental's Hub is told so (`vouch`) at each frame and, with none coming, every `VOUCH_EVERY`.
    async fn status_frames(self: &Arc<Self>, name: &str, pause: &mut Duration) -> Result<(), LinkError> {
        let link = (self.calcifer.link(name).map_err(LinkError::Unreachable)?)
            .ok_or_else(|| LinkError::Unreachable("it has no address yet".into()))?;
        let mut frames = link.watch().await?;
        let mut busy = false;
        loop {
            let next = tokio::select! {
                next = frames.next() => next,
                _ = tokio::time::sleep(VOUCH_EVERY), if busy => {
                    self.vouch(name);
                    continue;
                }
            };
            match next {
                Some(Ok(frame)) => {
                    *pause = Duration::ZERO;
                    let released = frame.node.phase == v1::NodePhase::Releasing;
                    busy = working(&frame);
                    self.observe(name, frame);
                    self.vouch(name);
                    if released {
                        return Ok(());
                    }
                }
                None => {
                    let closed = "the machine closed its connection";
                    return Err(LinkError::Unanswered(closed.into()));
                }
                Some(Err(e)) => return Err(e),
            }
        }
    }

    pub(crate) fn observe(&self, name: &str, mut frame: v1::StatusFrame) {
        if let Some(text) = frame.machine_log.take() {
            self.keep_log(name, &text);
        }
        if let Ok(Some(row)) = self.store().machine(name)
            && let Some(endpoint) = &row.endpoint
        {
            if row.kind == MachineKind::Rental {
                crate::machine_client::record_fingerprint_auth(
                    endpoint.pin,
                    frame.node.has_capability(v1::node_cap::FINGERPRINT_AUTH_V1),
                );
            }
            if !frame.reach_addresses.is_empty() && row.kind == MachineKind::Peer {
                let merged = v1::order_peer_addresses(
                    std::iter::once(endpoint.address.clone()).chain(frame.reach_addresses.iter().cloned()),
                );
                if merged != endpoint.addresses
                    && let Err(e) = self.store().update_machine_addresses(name, &merged)
                {
                    warn!(machine = name, "updating peer addresses: {e}");
                }
            }
        }
        self.calcifer.observe_warm(name, frame.warm.clone());
        self.calcifer.observe_downloads(name, &frame.activity);
        if let Some(machines) = self.calcifer.machines() {
            self.lists.observe(&machines, name, &frame);
        }
        let installed;
        let (back, ready) = {
            let mut seen = lock(&self.seen);
            let seen = seen.entry(name.to_owned()).or_default();
            // A stream sends its queue and times only when they change: absent, they stand as its last frame said.
            if let Some(last) = &seen.frame {
                if frame.queue.is_none() {
                    frame.queue = last.queue.clone();
                }
                if frame.times.is_none() {
                    frame.times = last.times.clone();
                }
            }
            let ready = frame.node.phase == v1::NodePhase::Ready
                && seen.frame.as_ref().is_none_or(|f| f.node.phase != v1::NodePhase::Ready);
            if ready {
                self.placing.notify_one();
            }
            // Room made on its disk: a run of Calcifer's queue waiting for it may go there now (cl-1175).
            let room = |frame: &v1::StatusFrame| frame.disk.as_ref().map(v1::Disk::room);
            if seen.frame.as_ref().is_some_and(|last| room(&frame) > room(last)) {
                self.placing.notify_one();
            }
            // Ready on a boot not seen ready before (it came up, or started again on new software): plans count it now, and the RC's
            // follower looks at it (cl-1201).
            if frame.node.phase == v1::NodePhase::Ready
                && seen.frame.as_ref().is_none_or(|f| f.node.phase != v1::NodePhase::Ready || f.boot_id != frame.boot_id)
            {
                self.arrivals.send_modify(|n| *n += 1);
                self.rc_ready.notify_one();
            }
            seen.stopped &= frame.node.phase == v1::NodePhase::Releasing;
            seen.streaming = true;
            // What this computer has installed is in the tool list: a change there is told (cl-1126).
            let installs = |frame: &v1::StatusFrame| frame.environments.iter()
                .map(|env| (env.package.clone(), env.release.clone(), env.hub.clone()))
                .collect::<std::collections::BTreeSet<_>>();
            installed = name == "local" && seen.frame.as_ref().is_none_or(|last| installs(last) != installs(&frame));
            seen.frame = Some(frame);
            seen.heard = Some(crate::store::now_ms());
            seen.since = None;
            seen.silent = None;
            seen.unanswered = None;
            (seen.asleep, seen.woken, seen.not_woken) = (false, None, None);
            (seen.unreachable.take().is_some(), ready)
        };
        if installed {
            crate::events::tools_changed();
        }
        // What a lock that couldn't reach it owes it goes first (cl-1064).
        if name == "local" {
            self.answered_local();
        }
        // Its runs and exports that wait on it try again now: it came back, or came up (a run held for its boot, cl-1069); and
        // Calcifer's queue may go to it (cl-1132).
        if back || ready {
            self.calcifer.touch(name);
            self.placing.notify_one();
        }
        // Its lists, unless this boot of it was sent them: it came up since they were set, or started again.
        if let Some(machines) = self.calcifer.machines() {
            self.lists.seen(&machines, name);
        }
        self.calcifer.machine_changed();
    }

    /// Tells a rental's Hub that this computer's runs are live on it, on the boot its last frame names, at most every `VOUCH_EVERY`
    /// for a boot: the Hub releases a ready machine that shows no sign of life, and this is one when it neither hears the machine
    /// check in nor reaches it (cl-977). Nothing while no run of this computer's is live there, or when all active runs on the
    /// rental are already stalled.
    fn vouch(self: &Arc<Self>, name: &str) {
        let Ok(Some(row)) = self.store().machine(name) else { return };
        let Some(rental) = row.rental_id.clone().filter(|_| row.kind == MachineKind::Rental && row.state != MachineState::Ended) else {
            return;
        };
        let now = tokio::time::Instant::now();
        let frame = {
            let seen = lock(&self.seen);
            let Some(seen) = seen.get(name) else { return };
            if seen.silent.is_some() {
                return;
            }
            let Some(frame) = seen.frame.as_ref().filter(|frame| working(frame)) else { return };
            if seen.vouched.as_ref().is_some_and(|(at_boot, at)| *at_boot == frame.boot_id && now.duration_since(*at) < VOUCH_EVERY) {
                return;
            }
            frame.clone()
        };
        if !should_vouch_frame(&frame, |id| self.calcifer.is_run_stalled(id)) {
            let log = {
                let mut seen = lock(&self.seen);
                seen.get_mut(name).is_some_and(|seen| {
                    let due = seen
                        .vouch_skip_logged
                        .is_none_or(|at| now.duration_since(at) >= VOUCH_EVERY);
                    if due {
                        seen.vouch_skip_logged = Some(now);
                    }
                    due
                })
            };
            if log {
                warn!(machine = name, "skipping rental vouch: all active runs on this rental are stalled");
            }
            return;
        }
        let boot = {
            let mut seen = lock(&self.seen);
            let Some(seen) = seen.get_mut(name) else { return };
            let Some(boot) = seen.frame.as_ref().filter(|f| working(f)).map(|f| f.boot_id.clone()) else { return };
            if seen.vouched.as_ref().is_some_and(|(at_boot, at)| *at_boot == boot && now.duration_since(*at) < VOUCH_EVERY) {
                return;
            }
            seen.vouch_skip_logged = None;
            seen.vouched = Some((boot.clone(), now));
            boot
        };
        let me = self.clone();
        let name = name.to_owned();
        self.spawn(async move {
            let vouched = match me.hubs.client(&row.hub) {
                Ok(client) => client.vouch_rental(&rental, &boot).await.map_err(|e| hub_refusal(&row.hub, e)),
                Err(e) => Err(e),
            };
            match vouched {
                Ok(()) => {}
                // A Hub from before vouches (404) keeps rentals without them; one that hasn't reached this boot yet takes the next.
                Err(e) if e.kind == Kind::NotFound || e.cause.as_deref() == Some("rental.boot_not_pinned") => {
                    tracing::debug!(machine = name, "its Hub takes no vouch now: {}", e.message)
                }
                Err(e) => warn!(machine = name, "telling its Hub this computer's runs are live there: {}", e.message),
            }
        });
    }

    /// Its frame as it answers now, each ask at most the machine client's bound (xs-199). One connected that doesn't answer is said not
    /// to (its reason on the board) and asked again in the background (`unanswered`); meanwhile this answers at once, never waiting on it.
    /// Nor on one no connection reached a moment ago: switched off, it cost every quote 5 s (cr-571).
    pub(crate) async fn status_read(self: &Arc<Self>, name: &str, link: &Link) -> Result<v1::StatusFrame, String> {
        if let Some(why) = self.not_answering(name).map(|(why, _)| why).or_else(|| self.cut_off(name)) {
            return Err(why);
        }
        match link.status().await {
            Ok(frame) => {
                self.answered(name);
                Ok(frame)
            }
            Err(LinkError::Unreachable(e)) => {
                self.unreachable(name, e.clone());
                Err(e)
            }
            Err(e) => {
                self.not_answered(name, &e.to_string());
                Err(self.not_answering(name).map_or_else(|| e.to_string(), |(why, _)| why))
            }
        }
    }

    /// Why no connection to `name` could be made, if one was tried in the last `CUT_OFF`. Never `local`: asking it costs nothing, and
    /// it may have just started.
    fn cut_off(&self, name: &str) -> Option<String> {
        let seen = lock(&self.seen);
        let seen = seen.get(name).filter(|seen| name != "local" && !seen.streaming)?;
        seen.unreachable.clone().filter(|_| seen.failed.is_some_and(|at| at.elapsed() < CUT_OFF))
    }

    /// `name` was asked and gave no answer, connected or not, and has given none since.
    pub(crate) fn no_answer(&self, name: &str) -> bool { lock(&self.seen).get(name).is_some_and(|seen| seen.unreachable.is_some()) }

    /// Whether rental `name` is asleep or on its way up from that, here or on another host.
    pub(crate) fn asleep(&self, name: &str) -> bool { lock(&self.seen).get(name).is_some_and(|seen| seen.asleep) }

    /// Whether this computer has asked for it lately.
    fn waking(&self, name: &str) -> bool {
        lock(&self.seen).get(name).is_some_and(|seen| seen.woken.is_some_and(|at| at.elapsed() < 2 * WAKE_EVERY))
    }

    /// Its Hub said that rental `name` is asleep. It counts as that until it answers itself, or ends.
    pub(crate) fn sleeps(&self, name: &str) {
        let told = std::mem::replace(&mut lock(&self.seen).entry(name.to_owned()).or_default().asleep, true);
        if !told {
            self.calcifer.touch(name);
        }
    }

    /// Why its Hub refused to wake rental `name` when it was last asked.
    pub(crate) fn not_woken(&self, name: &str) -> Option<String> { lock(&self.seen).get(name)?.not_woken.clone() }

    /// Asks the Hub for rental `name`'s machine, unless this computer has just done so. Whoever waits for it calls this every `WAKE_EVERY`.
    pub(crate) fn wake(self: &Arc<Self>, name: &str) {
        let Ok(Some(row)) = self.store().machine(name) else { return };
        let Some(rental) = row.rental_id.clone() else { return };
        {
            let mut seen = lock(&self.seen);
            let seen = seen.entry(name.to_owned()).or_default();
            if seen.woken.is_some_and(|at| at.elapsed() < WAKE_EVERY / 2) {
                return;
            }
            seen.woken = Some(tokio::time::Instant::now());
        }
        let (me, name) = (self.clone(), name.to_owned());
        self.spawn(async move {
            let woken = match me.hubs.client(&row.hub) {
                Ok(client) => client.wake_rental(&rental).await.map_err(|e| hub_refusal(&row.hub, e)),
                Err(e) => Err(e),
            };
            let refused = woken.err().map(|e| e.message.clone());
            let changed = {
                let mut seen = lock(&me.seen);
                let seen = seen.entry(name.clone()).or_default();
                std::mem::replace(&mut seen.not_woken, refused.clone()) != refused
            };
            if changed {
                me.calcifer.touch(&name);
            }
        });
    }

    /// Why `name` isn't answering its frame, and whether it answered none of its attempts (no job waits for it); none while it answers.
    pub(crate) fn not_answering(&self, name: &str) -> Option<(String, bool)> {
        let seen = lock(&self.seen);
        let seen = seen.get(name)?;
        let unanswered = seen.unanswered?;
        Some((seen.unreachable.clone().unwrap_or_else(|| "not answering".into()), unanswered.dropped))
    }

    /// `name` answered: a candidate again, on what it says.
    fn answered(&self, name: &str) {
        let back = {
            let mut seen = lock(&self.seen);
            let Some(seen) = seen.get_mut(name) else { return };
            match seen.unanswered.take() {
                Some(_) => {
                    seen.unreachable = None;
                    seen.since = None;
                    true
                }
                None => false,
            }
        };
        if back {
            tracing::info!(machine = name, "it answers again");
            self.calcifer.touch(name);
            self.calcifer.machine_changed();
        }
    }

    /// `name`, connected, didn't answer its frame (`error`): said so, and asked again in the background, backing off 1, 2, 4, 8 s, each
    /// attempt said; after `STATUS_ATTEMPTS` no job waits for it, and it is asked every `STATUS_AGAIN` until it answers.
    fn not_answered(self: &Arc<Self>, name: &str, error: &str) {
        let first = {
            let mut seen = lock(&self.seen);
            let seen = seen.entry(name.to_owned()).or_default();
            let first = seen.unanswered.is_none();
            seen.unanswered.get_or_insert(Unanswered { attempt: 1, dropped: false });
            first
        };
        if !first {
            return;
        }
        warn!(machine = name, "it doesn't answer: {error} (attempt 1 of {STATUS_ATTEMPTS})");
        self.unreachable(name, format!("{error}, attempt 1 of {STATUS_ATTEMPTS}"));
        let me = self.clone();
        let name = name.to_owned();
        self.spawn(async move {
            loop {
                let Some(unanswered) = lock(&me.seen).get(&name).and_then(|seen| seen.unanswered) else { return };
                let wait = match unanswered.dropped {
                    true => STATUS_AGAIN,
                    false => Duration::from_secs(1 << (unanswered.attempt - 1)),
                };
                tokio::time::sleep(wait).await;
                if lock(&me.seen).get(&name).is_none_or(|seen| seen.unanswered.is_none()) {
                    return;
                }
                let Ok(Some(link)) = me.calcifer.link(&name) else {
                    me.answered(&name);
                    return;
                };
                let error = match link.status().await {
                    Ok(_) => {
                        me.answered(&name);
                        return;
                    }
                    Err(e) => e.to_string(),
                };
                let reason = {
                    let mut seen = lock(&me.seen);
                    let Some(held) = seen.get_mut(&name).and_then(|seen| seen.unanswered.as_mut()) else { return };
                    match held.dropped {
                        true => format!("{error}, after {STATUS_ATTEMPTS} attempts; trying again every {}s", STATUS_AGAIN.as_secs()),
                        false => {
                            held.attempt += 1;
                            held.dropped = held.attempt >= STATUS_ATTEMPTS;
                            format!("{error}, attempt {} of {STATUS_ATTEMPTS}", held.attempt)
                        }
                    }
                };
                warn!(machine = name, "{reason}");
                me.unreachable(&name, reason);
            }
        });
    }

    pub(crate) fn unreachable(&self, name: &str, reason: String) {
        self.calcifer.observe_downloads(name, &[]);
        {
            let mut seen = lock(&self.seen);
            let seen = seen.entry(name.to_owned()).or_default();
            seen.since.get_or_insert_with(crate::store::now_ms);
            seen.failed = Some(tokio::time::Instant::now());
            seen.unreachable = Some(reason);
        }
        self.calcifer.machine_changed();
    }

    /// A rental its Hub is placing on another host (th-405): what its last host said is forgotten, and it shows its new boot.
    pub(crate) fn rebooting(&self, name: &str, boot: Option<String>, attempt: Option<wire::Attempt>) {
        self.calcifer.observe_downloads(name, &[]);
        {
            let mut seen = lock(&self.seen);
            let seen = seen.entry(name.to_owned()).or_default();
            *seen = Seen { boot, attempt, asleep: seen.asleep, woken: seen.woken, ..Default::default() };
        }
        self.calcifer.machine_changed();
    }

    /// The workload key `name`'s Engine last said it holds: what its runs' capabilities bind.
    pub(crate) fn seen_workload_key(&self, name: &str) -> Option<String> {
        let seen = lock(&self.seen);
        let frame = seen.get(name)?.frame.as_ref()?;
        (!frame.workload_key.is_empty()).then(|| frame.workload_key.clone())
    }

    /// Forgets the workload key `name` was seen with: its next send reads it again.
    pub(crate) fn forget_workload_key(&self, name: &str) {
        if let Some(frame) = lock(&self.seen).get_mut(name).and_then(|seen| seen.frame.as_mut()) {
            frame.workload_key.clear();
        }
    }

    /// Why the machine is ending by its Hub's word (its provider stopped it, or the Hub is ending it), and it has not answered
    /// since. None while it answers, whatever its Hub said.
    pub(crate) fn closing(&self, name: &str) -> Option<String> {
        let row = self.store().machine(name).ok()??;
        self.closing_in(&row, &lock(&self.seen))
    }

    /// Why nothing can run on the machine (cl-977): its own word, else this computer's that it went silent after an update.
    pub(crate) fn broken(&self, name: &str) -> Option<v1::Broken> {
        broken_in(name, lock(&self.seen).get(name)?)
    }

    /// A rental whose key is gone here (cl-1798), which nothing can be sent to any more, or one
    /// silent since an update restarted it, past `UPDATE_RETURN_MS` (cl-977, cl-1374 §5):
    /// flagged broken on this computer (no new work placed, no Hub vouch sent) without forcing an
    /// end that would skip the output wait or destroy owed outputs. The Hub's silence rule ends a
    /// pod that is truly gone. Asked at each failed attempt to reach it, never on a timer.
    fn broken_from_here(self: &Arc<Self>, name: &str) {
        let Ok(Some(row)) = self.store().machine(name) else { return };
        if row.kind != MachineKind::Rental || row.state == MachineState::Ended {
            return;
        }
        let updating = self.store().updating(name).unwrap_or_default();
        let now = crate::store::now_ms();
        let said = {
            // Its own key, not this computer's: without that nobody is signed in. A folder that can't be read just now has lost nothing.
            let lost = row.key.extension().is_some_and(|kind| kind == "pem") && matches!(row.key.try_exists(), Ok(false));
            let mut seen = lock(&self.seen);
            let seen = seen.entry(name.to_owned()).or_default();
            let restarted = updating || seen.frame.as_ref().and_then(|f| f.update.as_ref()).is_some_and(|u| u.state == "running");
            match *seen.heard.get_or_insert(now) {
                _ if lost && seen.silent.as_ref().is_none_or(|broken| broken.code != "key_lost") => {
                    let said = "this computer has lost the key to it".to_owned();
                    seen.silent = Some(v1::Broken { code: "key_lost".into(), message: said.clone() });
                    said
                }
                heard if seen.silent.is_none() && restarted && now - heard >= UPDATE_RETURN_MS => {
                    let said = format!("it hasn't answered since an update restarted it {} ago", wire::clock(now - heard));
                    seen.silent = Some(v1::Broken { code: "silent_after_update".into(), message: said.clone() });
                    said
                }
                _ => return,
            }
        };
        warn!(machine = name, "broken (no new work, no vouch; keeping any owed outputs): {said}");
        self.calcifer.touch(name);
        self.calcifer.machine_changed();
    }

    fn closing_in(&self, row: &MachineRow, seen: &HashMap<String, Seen>) -> Option<String> {
        let answering = seen
            .get(&row.name)
            .is_some_and(|s| s.frame.is_some() && s.unreachable.is_none());
        match row.kind {
            MachineKind::Rental if !answering => self.hubs.closing(row),
            _ => None,
        }
    }

    /// The machine's failure to answer, and for how long, for people.
    pub(crate) fn unanswered(&self, name: &str, error: &str) -> String {
        match lock(&self.seen).get(name).and_then(|s| s.since) {
            Some(at) => format!(
                "{name} hasn't answered for {}: {error}",
                wire::clock(crate::store::now_ms() - at)
            ),
            None => format!("{name} isn't answering: {error}"),
        }
    }

    /// The name of the machine a run's `--on` names (`named`), refused before anything is
    /// recorded when the run could not reach it.
    pub(crate) async fn reach(self: &Arc<Self>, text: &str) -> Result<String, Error> {
        // This computer's machine starts for the run.
        if text.eq_ignore_ascii_case("local") {
            return self.local_row().map(|_| "local".to_owned());
        }
        let row = match self.named(text) {
            Ok(Some(row)) => row,
            Ok(None) => return Ok(text.to_owned()),
            // A name only ended machines had is the newest of them, refused as ended: a render places its job again (`project::GONE`).
            Err(e) if e.code == "machine_name_ended" => match self.store().machines_named(text).map_err(internal)?.into_iter().next() {
                Some(row) => row,
                None => return Err(e),
            },
            Err(e) => return Err(e),
        };
        self.reachable(&row).await.map(|()| row.name)
    }

    /// Refuses a run to a machine it cannot reach: one that ended, one its Hub says is ending,
    /// and one that answers no connect while its Hub says nothing of it coming. A rental on its
    /// way takes it. A machine whose Status stream is live is asked nothing, nor is its Hub; a
    /// Hub is asked only of a rental that did not answer.
    async fn reachable(self: &Arc<Self>, row: &MachineRow) -> Result<(), Error> {
        let name = row.name.clone();
        if row.state == MachineState::Ended {
            let reason = row.reason.as_deref().unwrap_or("no reason given");
            return Err(ended_refusal(&name, reason));
        }
        // Its end waits only for what its runs owe here: it takes no new run.
        if self.pending_end(&name)?.is_some() {
            let message = format!("{name} is ending, so it can't take new runs.");
            return Err(Error::new(Kind::Conflict, "machine_ending", message).next("cozy machine ls"));
        }
        if row.endpoint.is_none() {
            return Ok(());
        }
        if let Some(reason) = self.closing(&name) {
            return Err(closing_refusal(&name, &reason));
        }
        if let Some(broken) = self.broken(&name) {
            return Err(broken_refusal(&name, &broken.message));
        }
        let failed = match lock(&self.seen).get(&name) {
            Some(seen) if seen.unreachable.is_some() => true,
            Some(seen) if seen.frame.is_some() => return Ok(()),
            _ => false,
        };
        // Not heard from yet: one connect first, and the Hub only if it fails.
        if !failed && self.status_now(&name).await {
            return Ok(());
        }
        let word = match row.kind {
            MachineKind::Rental => self.hub_word(&name).await,
            _ => None,
        };
        match word {
            Some(Word::Gone(cause)) => return Err(ended_refusal(&name, &cause)),
            Some(Word::Closing(reason)) => return Err(closing_refusal(&name, &reason)),
            // One asleep takes the run, which wakes it.
            Some(Word::Moved | Word::Booting | Word::Replaced | Word::Asleep) => return Ok(()),
            Some(Word::Up) | None => {}
        }
        // Its stream's failure may have been a moment's: one connect of its own.
        if failed && self.status_now(&name).await {
            return Ok(());
        }
        let error = lock(&self.seen)
            .get(&name)
            .and_then(|s| s.unreachable.clone())
            .unwrap_or_default();
        let mut message = self.unanswered(&name, &error);
        if let Some(Word::Up) = word {
            message += ". The Hub says its provider hasn't stopped it";
        }
        Err(Error::new(Kind::Unavailable, UNREACHABLE, format!("{message}."))
            .remedy("Run it on another machine, or rent a new one.")
            .next(format!("cozy machine show {name}")))
    }

    /// Reads the machine's Status now: whether a connection to it was made.
    async fn status_now(&self, name: &str) -> bool {
        let Ok(Some(link)) = self.calcifer.link(name) else {
            return false;
        };
        match link.status().await {
            Ok(frame) => {
                self.observe(name, frame);
                true
            }
            Err(LinkError::Unreachable(e)) => {
                self.unreachable(name, e);
                false
            }
            Err(_) => true,
        }
    }

    /// Places each job of Calcifer's queue, now, whenever one is created or returns to it, and whenever a machine appears, is
    /// ready, or answers again.
    pub(crate) async fn place_runs(self: Arc<Self>) {
        let mut events = self.calcifer.subscribe();
        loop {
            {
                let _took = Took::new("place_runs");
                Box::pin(self.place_unplaced()).await;
            }
            loop {
                let event = tokio::select! {
                    event = events.recv() => event,
                    () = self.placing.notified() => break,
                };
                match event {
                    Ok((_, Event::Created { run, .. } | Event::Queued { run, .. }))
                        if run.machine.is_none() =>
                    {
                        break;
                    }
                    Ok(_) => {}
                    Err(RecvError::Lagged(_)) => break,
                    Err(RecvError::Closed) => return,
                }
            }
        }
    }

    /// Calcifer's queue, placed (cl-1132, Paul 11-17: "calcifer has a queue of jobs, it gives that queue of jobs to a machine"): each
    /// job goes where it finishes soonest of its machines (`project::queued_on`), said in its log, or waits in the queue saying why
    /// while none can take it. `new:<sku>` rents that product.
    /// What calls no function (a package's install or sync, a model's download, a warm set) has no finish to quote (cl-1244): it
    /// takes the first of its machines that takes work now (`placement::takes`), as the install of a run naming none does. A job
    /// every machine refuses for the request itself fails with that refusal, once.
    pub(crate) async fn place_unplaced(self: &Arc<Self>) {
        let unplaced = match self.calcifer.unplaced() {
            Ok(unplaced) => unplaced,
            Err(e) => return warn!("reading unplaced runs: {e}"),
        };
        let Some(api) = self.calcifer.api.get().and_then(std::sync::Weak::upgrade) else { return };
        for run in unplaced {
            if run.wants != "any" {
                self.rent_for(&run, run.wants.strip_prefix("new:").unwrap_or_default());
                continue;
            }
            let set = match crate::project::queue_set(&api, &run) {
                Ok(set) => set,
                Err(e) => {
                    self.calcifer.waiting(&run.id, format!("waiting for its project's machines: {}", e.message));
                    continue;
                }
            };
            let placed = match run.kind {
                wire::Kind::Call => Box::pin(crate::project::queued_on(&api, &set, &run)).await.map(|offer| (offer.machine.clone(), Some(offer), None)),
                _ => match Box::pin(crate::placement::takes(&api, &set, &[], None)).await {
                    Ok((on, said)) => Ok((on, None, said)),
                    Err(e) => Err(Unplaced::Waits(format!("waiting for a machine that can take it: {}", e.message))),
                },
            };
            let (name, offer, said) = match placed {
                Ok((On::Machine(name), offer, said)) => (name, offer, said),
                Ok(_) => continue,
                Err(Unplaced::Waits(why)) => {
                    self.calcifer.waiting(&run.id, why);
                    continue;
                }
                Err(Unplaced::Unable(why)) => {
                    if !crate::project::taken_back(&api, &run) {
                        self.calcifer.waiting(&run.id, why);
                        continue;
                    }
                    let missed = self.calcifer.run_now(&run.id).and_then(|run| self.never_came(&run));
                    let reason = wire::Reason { code: crate::project::UNSENT.into(), message: missed.map_or(why, |missed| missed.line), ..Default::default() };
                    if let Err(e) = self.calcifer.fail(&run.id, reason) {
                        warn!(run = %run.id, "{e}");
                    }
                    continue;
                }
                Err(Unplaced::Never(reason)) => {
                    if let Err(e) = self.calcifer.fail(&run.id, reason) {
                        warn!(run = %run.id, "{e}");
                    }
                    continue;
                }
            };
            match self.calcifer.place(&run.id, &name) {
                Ok(true) => {
                    let said = match &offer {
                        Some(offer) => {
                            self.calcifer.quoted(&run.id, offer.quoted());
                            format!("Cozy placed it: {}", crate::placement::said(offer, crate::store::now_ms()))
                        }
                        None => said.unwrap_or_else(|| format!("Cozy placed it on {name}, the first of its machines that takes work now")),
                    };
                    match self.calcifer.with_run_store(run.id.as_str(), |store| store.note(run.id.as_str(), "info", &said)) {
                        Ok(events) => self.calcifer.publish(&run.id, events),
                        Err(e) => warn!(run = %run.id, "{e}"),
                    }
                }
                Ok(false) => {}
                Err(e) => warn!(run = %run.id, "placing it: {e}"),
            }
        }
    }

    /// The name of the machine a run names, refused when it could not reach it (`reach`);
    /// refuses `new` before the run is recorded from a computer not signed in to the run's Hub
    /// (it could only fail once it was), and without the quote its renter agreed to.
    pub(crate) async fn admit(self: &Arc<Self>, submit: &SubmitRun) -> Result<Option<String>, Error> {
        ::api::calcifer::machine_set(std::slice::from_ref(&submit.on))?;
        match &submit.on {
            On::Machine(name) => self.reach(name).await.map(Some),
            On::New(_) => match self.hubs.client(&submit.hub).map(|_| submit.agreed) {
                Ok(None) => Err(Error::new(
                    Kind::Usage,
                    "quote_unagreed",
                    "A run that rents a machine needs the price you agreed to (POST /v1/run-quotes).",
                )),
                agreed => agreed.map(|_| None),
            },
            On::Any => Ok(None),
        }
    }

    /// The least busy rental of the account that fits a run of `gpus` GPUs (0: any), a
    /// ready one before a booting one: runs wait for a rental on its way, never buy around it.
    /// Busy counts every client's runs there, as its Status queue says them, as `picture` does. Never a test pod, one whose GPU
    /// memory is capped: as in the render set, it runs only what names it (cl-920).
    fn fitting(&self, gpus: u32) -> Result<Option<String>, Error> {
        let store = self.store();
        let load = self.calcifer.machine_load(false).map_err(internal)?;
        let queues: Vec<(String, Vec<v1::Queued>)> =
            lock(&self.seen).iter().filter_map(|(name, seen)| Some((name.clone(), seen.frame.as_ref()?.queue.clone()?))).collect();
        let others: HashMap<String, u32> =
            queues.iter().map(|(name, queue)| (name.clone(), queue.iter().filter(|root| !self.sent_here(root)).count() as u32)).collect();
        let ending: HashSet<String> = store
            .pending_asks()
            .map_err(internal)?
            .into_iter()
            .filter(|ask| ask.kind == AskKind::End)
            .filter_map(|ask| ask.machine)
            .collect();
        let rows = store.machines().map_err(internal)?;
        let seen = lock(&self.seen);
        let count = |row: &MachineRow| match seen.get(&row.name).and_then(|s| s.frame.as_ref()) {
            // GPUs out of service (cl-935) don't count; prefer contiguous serving_gpus when reported.
            Some(frame) if frame.node.phase == v1::NodePhase::Ready => Some(if frame.serving_gpus > 0 {
                frame.serving_gpus
            } else if frame.gpus.iter().all(|g| !g.out_of_service.is_empty()) {
                0
            } else {
                frame.gpus.iter().filter(|g| g.out_of_service.is_empty()).count() as u32
            }),
            _ => self.hubs.gpus(row),
        };
        let min_gpus = gpus.max(1);
        Ok(rows
            .into_iter()
            .filter(|row| row.kind == MachineKind::Rental && row.state != MachineState::Ended)
            .filter(|row| !ending.contains(&row.name))
            .filter(|row| self.closing_in(row, &seen).is_none())
            .filter(|row| seen.get(&row.name).and_then(|seen| broken_in(&row.name, seen)).is_none())
            .filter(|row| count(row).is_none_or(|n| n >= min_gpus))
            .filter(|row| !seen.get(&row.name).and_then(|s| s.frame.as_ref()).is_some_and(|f| f.gpus.iter().any(|g| g.memory_limit_bytes > 0)))
            .min_by_key(|row| {
                let (running, queued) = load.get(&row.name).copied().unwrap_or_default();
                let total_load = running.saturating_add(queued).saturating_add(others.get(&row.name).copied().unwrap_or_default());
                let serving = count(row).unwrap_or(1);
                fitting_rank(row.endpoint.is_some(), total_load, serving, &row.name)
            })
            .map(|row| row.name))
    }

    /// Why `name` takes no work now (cl-920): it ended or is no machine here, its end is asked, or its Hub is ending it. None: it may.
    pub(crate) fn gone(&self, name: &str) -> Option<String> {
        if name == "local" {
            return None;
        }
        let row = match self.store().machine(name) {
            Ok(Some(row)) => row,
            Ok(None) => return Some(format!("there's no machine named {name}")),
            Err(_) => return None,
        };
        if row.state == MachineState::Ended {
            return Some(format!("{name} has ended"));
        }
        if self.pending_end(name).ok().flatten().is_some() {
            return Some(format!("{name} is ending"));
        }
        if let Some(broken) = self.broken(name) {
            return Some(format!("{name} isn't working ({})", broken.message));
        }
        self.closing(name).map(|why| format!("{name} is ending ({why})"))
    }

    /// Whether `name` ended or is no machine here: it leaves every project's chosen machines (cl-920).
    pub(crate) fn ended_here(&self, name: &str) -> bool {
        match self.store().machine(name) {
            _ if name == "local" => false,
            Ok(Some(row)) => row.state == MachineState::Ended,
            Ok(None) => true,
            Err(_) => false,
        }
    }

    /// This controller's signer for its own local machine only (never leaves this computer), minted on first use.
    pub(crate) fn owner_key(&self) -> Result<PathBuf, Error> {
        let path = self.home.owner_key();
        let pub_path = self.home.owner_public_key();
        if !path.exists() {
            let key = mint_key(&path)?;
            write_public_key(&pub_path, &key)?;
        } else if !pub_path.exists()
            && let Ok(key) = signer(&path)
        {
            let _ = write_public_key(&pub_path, &key);
        }
        Ok(path)
    }
}

#[derive(Deserialize)]
pub(crate) struct Refresh {
    #[serde(default)]
    refresh: bool,
    /// The project its client is in (`readers`).
    project: Option<String>,
}

pub(crate) async fn list(
    State(api): State<Arc<Api>>,
    query: Result<Query<Refresh>, QueryRejection>,
) -> Result<Json<MachineList>, Refusal> {
    let Query(query) = query.map_err(|e| Refusal(usage(e.body_text())))?;
    let projects = readers(&api, query.project.as_deref());
    Ok(Json(
        api.machines.list_for(query.refresh, &projects).await.map_err(Refusal)?,
    ))
}

/// The project a client in `project` reads as its own (cl-1230): its runs waiting on a machine's downloads are named to it, as to a
/// page showing it. None for one it can't read now (`project::readable`).
fn readers(api: &Api, project: Option<&str>) -> Vec<String> {
    project.filter(|id| crate::project::readable(api, id)).map(str::to_owned).into_iter().collect()
}

#[derive(Deserialize)]
pub(crate) struct Fresh {
    #[serde(default)]
    fresh: bool,
    /// The Hub whose client reads it.
    hub: Option<String>,
    /// The project its client is in: what that project's own runs installed on this computer's machine is listed too, and its runs
    /// waiting on what it does named (`readers`).
    project: Option<String>,
}

/// The machine; `?fresh=true` answers a Status it read now, or refuses.
pub(crate) async fn show(
    State(api): State<Arc<Api>>,
    UrlPath(name): UrlPath<String>,
    query: Result<Query<Fresh>, QueryRejection>,
) -> Result<Json<Machine>, Refusal> {
    Ok(Json(asked(&api, &name, query).await?.0))
}

/// The machine `GET /v1/machines/{name}` answers.
async fn asked(api: &Arc<Api>, name: &str, query: Result<Query<Fresh>, QueryRejection>) -> Result<(Machine, Option<String>), Refusal> {
    let Query(query) = query.map_err(|e| Refusal(usage(e.body_text())))?;
    let projects = readers(api, query.project.as_deref());
    let machine = match query.fresh {
        true => fresh(&api.machines, name, &projects).await,
        false => api.machines.show_for(name, &projects).await,
    };
    Ok((machine.map_err(Refusal)?, query.hub))
}

/// `GET /v1/machines/{name}/packages`: what it holds installed, each with where it came from for a client of `?hub=`, else this
/// computer's Hub.
pub(crate) async fn packages(
    State(api): State<Arc<Api>>,
    UrlPath(name): UrlPath<String>,
    query: Result<Query<Fresh>, QueryRejection>,
) -> Result<Json<wire::MachinePackages>, Refusal> {
    let Query(query) = query.map_err(|e| Refusal(usage(e.body_text())))?;
    let project = query.project.clone();
    let (mut machine, hub) = asked(&api, &name, Ok(Query(query))).await?;
    let hub = crate::hub::origin(&api, hub.as_deref())?;
    // A project's local code installs into its own worker area, which the machine's frame never lists (`project_holds`).
    if let Some(project) = project.filter(|_| machine.kind == MachineKind::Local) {
        let scope = {
            let store = api.projects.store(&api, &project).await.map_err(Refusal)?;
            crate::private_io::scope_for_project(&store.located()).map_err(Refusal)?
        };
        let held = api.machines.project_holds(scope).await;
        if let Some(status) = &mut machine.status {
            status.environments.extend(held.iter().map(|env| environment(env, &api.machines.hubs)));
        }
    }
    Ok(Json(machine.packages(&hub.to_string())))
}

/// `GET /v1/machines/{name}/models`: the models it holds.
pub(crate) async fn models(
    State(api): State<Arc<Api>>,
    UrlPath(name): UrlPath<String>,
    query: Result<Query<Fresh>, QueryRejection>,
) -> Result<Json<wire::MachineModels>, Refusal> {
    Ok(Json(asked(&api, &name, query).await?.0.models()))
}

/// `POST /v1/machines/{name}/models/remove`: a model's downloaded copies leave the machine (local, added or a rental), never the
/// Hub. The machine refuses one a run there reads; the refusal names that run as a person does.
pub(crate) async fn remove_model(
    State(api): State<Arc<Api>>,
    UrlPath(name): UrlPath<String>,
    body: Result<Bytes, axum::extract::rejection::BytesRejection>,
) -> Result<Json<wire::RemovedModel>, Refusal> {
    let asked: wire::RemoveModel = crate::api::parse(&body?)?;
    let row = match api.machines.named_now(&name).await {
        // On a full disk it can't: a person makes room by removing one all the same (cl-1857).
        Err(why) if why.code == crate::local::START_FAILED => {
            let removed = api.machines.local.remove_unstarted(&asked.model).await.map_err(Refusal)?.ok_or(Refusal(why))?;
            api.calcifer.machine_changed();
            return Ok(Json(removed));
        }
        row => row.map_err(Refusal)?,
    };
    let (row, link) = api.machines.linked(&row.name).map_err(Refusal)?;
    match link.remove_model(&asked).await {
        Ok(removed) => {
            // `model ls --on` reads it gone at once.
            if let Ok(frame) = link.status().await {
                api.machines.observe(&row.name, frame);
            }
            Ok(Json(removed))
        }
        Err(error) => {
            let mut error = refusal(&row.name, error);
            if error.cause.as_deref() == Some("model_in_use") {
                error.message = api.machines.runs_named(&error.message);
                error.next = error.next.iter().map(|next| api.machines.runs_named(next)).collect();
            }
            Err(Refusal(error))
        }
    }
}

/// One of Calcifer's machines with the Status frame it answered now, recorded as its latest:
/// one that cannot answer is `machine_unavailable`, never its last picture. As a reader in `projects` sees it (`picture_for`).
pub(crate) async fn fresh(machines: &Arc<Machines>, text: &str, projects: &[String]) -> Result<Machine, Error> {
    let row = machines.named_now(text).await?;
    let unavailable = |why: String| {
        let message = format!("{} can't answer right now: {why}.", row.name);
        Error::new(Kind::Unavailable, "machine_unavailable", message).next("cozy machine ls")
    };
    if row.state == MachineState::Ended {
        return Err(unavailable("it has ended".into()));
    }
    if let Some(reason) = machines.closing(&row.name) {
        return Err(closing_refusal(&row.name, &reason));
    }
    let link = machines.calcifer.link(&row.name).map_err(unavailable)?;
    let link = link.ok_or_else(|| unavailable("it has no address yet".into()))?;
    match link.status().await {
        Ok(frame) => machines.observe(&row.name, frame),
        Err(LinkError::Unreachable(e)) => {
            machines.unreachable(&row.name, e.clone());
            return Err(match machines.hub_word(&row.name).await {
                Some(Word::Gone(cause)) => ended_refusal(&row.name, &cause),
                Some(Word::Closing(reason)) => closing_refusal(&row.name, &reason),
                _ => unavailable(e),
            });
        }
        Err(e) => return Err(unavailable(e.to_string())),
    }
    machines.picture_for(&row, projects)
}

/// `POST /v1/rental-quotes`: the Hub's price for a `Rent`, exactly as `POST /v1/machines` would
/// ask it. Nothing is rented or recorded.
pub(crate) async fn quote(
    State(api): State<Arc<Api>>,
    body: Bytes,
) -> Result<Json<wire::Quote>, Refusal> {
    let NewMachine::Rent {
        sku,
        hub,
        gpus,
        disk_gb,
        provider,
        agreed: _,
        ssh_key,
        image,
    } = parse::<NewMachine>(&body)?;
    let hub = crate::hub::origin(&api, Some(&hub))?.to_string();
    // The product asked for is honoured or refused, never widened to another.
    let sku = api.machines.spelled_sku(&hub, &sku).await;
    api.machines.admit_sku(&hub, &sku, gpus.unwrap_or(1)).await.map_err(Refusal)?;
    let shape = Shape {
        gpus,
        disk_gb,
        provider,
        agreed: None,
        ssh_key,
        image,
        ..Shape::default()
    };
    Ok(Json(api.machines.quote(&hub, &sku, shape).await.map_err(Refusal)?))
}

#[derive(Deserialize)]
pub(crate) struct HubQuery {
    hub: Option<String>,
    since_ms: Option<i64>,
}

impl HubQuery {
    fn hub(&self, machines: &Machines) -> String {
        self.hub.clone().unwrap_or_else(|| machines.hubs.default_origin())
    }
}

/// `GET /v1/rental-skus[?hub=]`: what the Hub has for rent now, cheapest first.
pub(crate) async fn rental_skus(
    State(api): State<Arc<Api>>,
    query: Result<Query<HubQuery>, QueryRejection>,
) -> Result<Json<wire::RentalSkus>, Refusal> {
    let Query(query) = query.map_err(|e| Refusal(usage(e.body_text())))?;
    let hub = query.hub(&api.machines);
    Ok(Json(api.machines.rental_skus(&hub).await.map_err(Refusal)?))
}

/// `GET /v1/rentals[?since_ms=&hub=]`: every rental of this account at the Hub, with the sums.
pub(crate) async fn rentals(
    State(api): State<Arc<Api>>,
    query: Result<Query<HubQuery>, QueryRejection>,
) -> Result<Json<wire::RentalHistory>, Refusal> {
    let Query(query) = query.map_err(|e| Refusal(usage(e.body_text())))?;
    let hub = query.hub(&api.machines);
    Ok(Json(api.machines.history(&hub, query.since_ms).await.map_err(Refusal)?))
}

/// Rents one under the request's `Idempotency-Key` (202, or 200 when the key had), or adds
/// another computer's.
pub(crate) async fn create(
    State(api): State<Arc<Api>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, Refusal> {
    match parse::<NewMachine>(&body)? {
        NewMachine::Rent {
            sku,
            hub,
            gpus,
            disk_gb,
            provider,
            agreed,
            ssh_key,
            image,
        } => {
            let key = headers
                .get("idempotency-key")
                .and_then(|v| v.to_str().ok())
                .map(str::trim)
                .filter(|key| !key.is_empty())
                .ok_or_else(|| {
                    Refusal(
                        Error::new(
                            Kind::Usage,
                            "idempotency_key_required",
                            "Renting costs money, so the request needs an Idempotency-Key header.",
                        )
                        .remedy("One key always names the same rental, so retrying with it is safe."),
                    )
                })?;
            let hub = crate::hub::origin(&api, Some(&hub))?.to_string();
            let shape = Shape {
                gpus,
                disk_gb,
                provider,
                agreed,
                ssh_key,
                image,
                ..Shape::default()
            };
            let rented = (api.machines.rent(key, &hub, &sku, shape).await).map_err(Refusal)?;
            let status = match rented.replay {
                true => StatusCode::OK,
                false => StatusCode::ACCEPTED,
            };
            Ok((status, Json(rented)).into_response())
        }
    }
}

/// `POST /v1/machines/share`: creates a single-use pairing token for this computer's machine.
pub(crate) async fn share(
    State(api): State<Arc<Api>>,
    body: Bytes,
) -> Result<Json<wire::MachineShare>, Refusal> {
    let ask: wire::ShareMachine = if body.is_empty() {
        wire::ShareMachine::default()
    } else {
        parse(&body)?
    };
    Ok(Json(api.machines.share(ask).await.map_err(Refusal)?))
}

/// `POST /v1/machines/join`: pairs this computer with another machine using a single-use token.
pub(crate) async fn join(
    State(api): State<Arc<Api>>,
    body: Bytes,
) -> Result<Json<Machine>, Refusal> {
    let ask: wire::JoinMachine = parse(&body)?;
    Ok(Json(api.machines.join(ask).await.map_err(Refusal)?))
}

/// `DELETE /v1/machines/local/peers/{name}`: unshares this computer's machine with a peer.
pub(crate) async fn unshare(
    State(api): State<Arc<Api>>,
    UrlPath(name): UrlPath<String>,
) -> Result<Json<wire::UnsharedPeer>, Refusal> {
    Ok(Json(api.machines.unshare(&name).await.map_err(Refusal)?))
}

/// 202 while its Hub has not affirmed the end, 200 once it is over.
#[derive(Deserialize)]
pub(crate) struct Force {
    #[serde(default)]
    force: bool,
}

pub(crate) async fn end(
    State(api): State<Arc<Api>>,
    UrlPath(name): UrlPath<String>,
    query: Result<Query<Force>, QueryRejection>,
) -> Result<(StatusCode, Json<Ended>), Refusal> {
    let Query(query) = query.map_err(|e| Refusal(usage(e.body_text())))?;
    let ended = api
        .machines
        .end(&name, query.force)
        .await
        .map_err(Refusal)?;
    let status = match ended.machine.state {
        MachineState::Ending => StatusCode::ACCEPTED,
        _ => StatusCode::OK,
    };
    Ok((status, Json(ended)))
}

pub(crate) async fn keepalive(
    State(api): State<Arc<Api>>,
    UrlPath(name): UrlPath<String>,
) -> Result<Json<Keepalive>, Refusal> {
    Ok(Json(api.machines.keepalive(&name).await.map_err(Refusal)?))
}

pub(crate) async fn evict(
    State(api): State<Arc<Api>>,
    UrlPath(name): UrlPath<String>,
    body: Bytes,
) -> Result<Json<MachineEvicted>, Refusal> {
    let req: EvictMachineRequest = if body.is_empty() {
        EvictMachineRequest::default()
    } else {
        serde_json::from_slice(&body).map_err(|e| {
            Refusal(Error::new(
                Kind::Usage,
                "invalid_request",
                format!("Cannot read evict request: {e}"),
            ))
        })?
    };
    Ok(Json(
        api.machines
            .evict(&name, req.resume_prewarm)
            .await
            .map_err(Refusal)?,
    ))
}

#[derive(Deserialize)]
pub(crate) struct ReplayQuery { from_seq: Option<u64> }

pub(crate) async fn scheduler_replay(
    State(api): State<Arc<Api>>, UrlPath(name): UrlPath<String>, Query(query): Query<ReplayQuery>,
) -> Result<Json<v1::SchedulerReplayReport>, Refusal> {
    Ok(Json(api.machines.scheduler_replay(&name, query.from_seq).await.map_err(Refusal)?))
}

#[derive(Deserialize)]
pub(crate) struct LogQuery {
    /// The newest N whole lines; 0: all it keeps.
    #[serde(default)]
    lines: u64,
    /// Only lines from this instant on (unix ms): those before the first stamped at or after it
    /// are left out.
    since_ms: Option<i64>,
    /// Following: on from this batch's place (or `Last-Event-ID`).
    after: Option<String>,
}

/// Calcifer's own log, `calcifer` on `local`, as a machine's: its whole lines, or followed as it is written, across a rotation.
async fn calcifer_log(api: &Arc<Api>, name: &str, query: LogQuery, headers: &HeaderMap) -> Result<Response, Refusal> {
    if !name.eq_ignore_ascii_case("local") {
        let said = format!("{name} has no Cozy log. Only this computer has one.");
        return Err(Refusal(Error::new(Kind::Usage, "log_not_kept", said).next("cozy machine logs local calcifer")));
    }
    let home = api.machines.hubs.home();
    let log = Log::rotated(home.logs_dir(), "health.log");
    let unreadable = |e: &dyn std::fmt::Display| Refusal(Error::new(Kind::Internal, "log_unreadable", format!("{}: {e}", home.calcifer_health().display())));
    let mut since = Since(query.since_ms);
    if !follows(headers) {
        let read = tokio::task::spawn_blocking({
            let (log, lines) = (log, query.lines);
            move || log.read(Start::Last(lines))
        });
        let text = read.await.map_err(|e| unreadable(&e))?.map_err(|e| unreadable(&e))?;
        return Ok(log_text(headers, since.keep(&text)).await);
    }
    let start = match after(query.after, headers) {
        Some(place) => Start::After(place.parse().map_err(|why: String| Refusal(usage(why)))?),
        None => Start::Last(query.lines),
    };
    let follow = log.follow(start).map_err(|e| match e.is_unsupported() {
        true => Refusal(Error::new(Kind::Unavailable, "log_follow_unsupported", e.to_string())),
        false => unreadable(&e),
    })?;
    let (sender, batches) = tokio::sync::mpsc::channel(16);
    tokio::task::spawn_blocking(move || follow.run(|batch| sender.blocking_send(batch).is_ok(), || !sender.is_closed()));
    let events = futures_util::stream::unfold(batches, |mut batches| async move { batches.recv().await.map(|batch| (batch, batches)) })
        .map(move |batch| {
            let after = batch.after.to_string();
            let lines = LogEvent::Lines { text: since.keep(&batch.text), after: after.clone() };
            let data = serde_json::to_string(&lines).expect("an event serializes");
            Ok::<_, Infallible>(sse::Event::default().id(after).data(data))
        })
        .take_until(api.stopped());
    Ok(Sse::new(events).keep_alive(KeepAlive::default()).into_response())
}

/// A log's whole lines as their reader takes them: gzip when its `Accept-Encoding` says so.
async fn log_text(headers: &HeaderMap, text: String) -> Response {
    let gzip = headers.get(header::ACCEPT_ENCODING).and_then(|v| v.to_str().ok()).is_some_and(platform::gzip::accepted);
    let plain = [(header::CONTENT_TYPE, "text/plain; charset=utf-8"), (header::VARY, "accept-encoding")];
    if !gzip {
        return (plain, text).into_response();
    }
    let packed = tokio::task::spawn_blocking(move || platform::gzip::pack(text.as_bytes())).await.expect("packing doesn't panic");
    (plain, [(header::CONTENT_ENCODING, "gzip")], packed).into_response()
}

/// Whether a log's reader asked to follow it.
fn follows(headers: &HeaderMap) -> bool {
    (headers.get(header::ACCEPT).and_then(|v| v.to_str().ok())).is_some_and(|v| v.contains("text/event-stream"))
}

/// The place a log's follower goes on from: `?after=`, else `Last-Event-ID`.
fn after(asked: Option<String>, headers: &HeaderMap) -> Option<String> {
    asked.or_else(|| headers.get("last-event-id").and_then(|v| v.to_str().ok()).map(str::to_owned))
}

/// A machine's log: its whole lines (gzip to a reader that takes it), or with `Accept: text/event-stream` those and
/// then each batch as the machine appends it, as `lines` events whose id (`after`) resumes the follow.
pub(crate) async fn logs(
    State(api): State<Arc<Api>>,
    UrlPath((name, log)): UrlPath<(String, String)>,
    query: Result<Query<LogQuery>, QueryRejection>,
    headers: HeaderMap,
) -> Result<Response, Refusal> {
    let Query(query) = query.map_err(|e| Refusal(usage(e.body_text())))?;
    let log = match log.as_str() {
        "calcifer" => return calcifer_log(&api, &name, query, &headers).await,
        "engine" => MachineLog::Engine,
        "tensorfs" => MachineLog::Tensorfs,
        "memory" => MachineLog::Memory,
        other => {
            return Err(Refusal(Error::new(
                Kind::NotFound,
                "machine_log_unknown",
                format!("Machines have no {other:?} log. Ask for engine, tensorfs or memory, or calcifer on local."),
            )));
        }
    };
    let mut since = Since(query.since_ms);
    if !follows(&headers) {
        let bytes = api
            .machines
            .logs(&name, log, query.lines, query.since_ms)
            .await
            .map_err(Refusal)?;
        let text = since.keep(&String::from_utf8_lossy(&bytes));
        return Ok(log_text(&headers, text).await);
    }
    let after = after(query.after, &headers);
    let lines = api
        .machines
        .follow_logs(&name, log, query.lines, after.as_deref())
        .await
        .map_err(Refusal)?;
    // Ends when the machine's stream does, or Calcifer stops: the follower resumes from its id.
    let events = lines
        .take_while(|batch| std::future::ready(batch.is_ok()))
        .filter_map(move |batch| {
            let event = batch.ok().map(|batch| {
                let lines = LogEvent::Lines { text: since.keep(&batch.text), after: batch.after.clone() };
                let data = serde_json::to_string(&lines).expect("an event serializes");
                Ok::<_, Infallible>(sse::Event::default().id(&batch.after).data(data))
            });
            std::future::ready(event)
        })
        .take_until(api.stopped());
    Ok(Sse::new(events)
        .keep_alive(KeepAlive::default())
        .into_response())
}

/// `GET /v1/machines/{name}/gpus/now` (cl-1191): its GPUs' use now, one `GpuUse`, as `cozy machine show` prints it.
pub(crate) async fn gpus_now(State(api): State<Arc<Api>>, UrlPath(name): UrlPath<String>) -> Result<Json<v1::GpuUse>, Refusal> {
    Ok(Json(api.machines.gpu_use_now(&name).await.map_err(Refusal)?))
}

/// `GET /v1/machines/{name}/gpus`, as SSE (cl-1100): `gpus` events, each a `GpuUse` the machine read that second, for as long as the
/// caller follows, across the machine's restarts and updates (`Machines::follow_gpus`). Nothing is read while nobody does.
pub(crate) async fn gpus(State(api): State<Arc<Api>>, UrlPath(name): UrlPath<String>) -> Result<Response, Refusal> {
    let readings = api.machines.follow_gpus(&name).map_err(Refusal)?;
    let events = readings
        .map(|reading| {
            let data = serde_json::to_string(&reading).expect("a reading serializes");
            Ok::<_, Infallible>(sse::Event::default().event("gpus").data(data))
        })
        .take_until(api.stopped());
    Ok(Sse::new(events).keep_alive(KeepAlive::default()).into_response())
}

/// A log read from an instant on: lines before the first stamped at or after it are left out. A
/// line's stamp is its first word, an RFC 3339 instant (Engine's own log) or Unix seconds (the
/// TensorFS and memory logs); a line without one goes with the line before it.
struct Since(Option<i64>);

impl Since {
    fn keep(&mut self, text: &str) -> String {
        let Some(cutoff) = self.0 else {
            return text.to_owned();
        };
        let mut kept = String::new();
        for line in text.split_inclusive('\n') {
            if self.0.is_some() {
                if v1::log_stamp(line).is_none_or(|at| at < cutoff) {
                    continue;
                }
                self.0 = None;
            }
            kept.push_str(line);
        }
        kept
    }
}

fn usage(message: String) -> Error {
    Error::new(Kind::Usage, "query_invalid", message)
}

/// How to reach the engine whose `api-ready.json` is at `path`.
pub(crate) fn endpoint_of(path: &Path) -> Result<Endpoint, Error> {
    #[derive(serde::Deserialize)]
    struct Ready {
        address: String,
        worker_id: String,
        cert_pem: String,
    }
    let unreadable = |e: String| {
        Error::new(
            Kind::Unavailable,
            "machine_unreadable",
            format!("{}: {e}", path.display()),
        )
    };
    let bytes = std::fs::read(path).map_err(|e| unreadable(e.to_string()))?;
    let ready: Ready = serde_json::from_slice(&bytes).map_err(|e| unreadable(e.to_string()))?;
    Ok(Endpoint {
        worker_id: ready.worker_id,
        address: ready.address,
        addresses: vec![],
        pin: pin_of(&ready.cert_pem).ok_or_else(|| unreadable("no certificate".into()))?,
    })
}

/// The sha256 of a PEM certificate's DER.
pub(crate) fn pin_of(pem: &str) -> Option<[u8; 32]> {
    let body: String = pem
        .lines()
        .filter(|line| !line.starts_with("-----"))
        .collect();
    let der = base64::engine::general_purpose::STANDARD
        .decode(body.trim())
        .ok()
        .filter(|der| !der.is_empty())?;
    Some(Sha256::digest(der).into())
}

/// Merges a warm run's items into the machine's warm set, keyed by source and entrypoint: the
/// spec then names the whole set. Level 0 removes an item. The merged set is what the machine
/// holds once it takes the run, so the next warm run merges into it.
pub(crate) fn merge_warm(current: &mut Vec<v1::WarmItem>, spec: &mut v1::RunSpec) {
    if spec.kind != v1::RunKind::Warm {
        return;
    }
    let Some(set) = spec.set.as_mut() else {
        return;
    };
    for item in std::mem::take(&mut set.items) {
        current.retain(|held| (&held.source, &held.entrypoint) != (&item.source, &item.entrypoint));
        if item.level != v1::WarmLevel::Off {
            current.push(item);
        }
    }
    set.items = current
        .iter()
        .map(|held| v1::WarmItem {
            holds: String::new(),
            held_back: String::new(),
            ..held.clone()
        })
        .collect();
    *current = set.items.clone();
}

/// An installed environment as a machine's Status lists it, its Hub by this controller's name for it.
fn environment(env: &v1::Environment, hubs: &Hubs) -> wire::Environment {
    wire::Environment {
        installation: env.installation.clone(),
        package: env.package.clone(),
        release: env.release.clone(),
        hub: hubs.named(&env.hub),
        runtime: env.runtime.clone(),
        level: env.level.clone(),
        warning: env.warning.clone(),
        origin: String::new(),
    }
}

fn status(frame: &v1::StatusFrame, hubs: &Hubs) -> MachineStatus {
    let level = |level: v1::WarmLevel| match level {
        v1::WarmLevel::Off => "",
        v1::WarmLevel::Installed => "installed",
        v1::WarmLevel::Downloaded => "downloaded",
        v1::WarmLevel::Imported => "imported",
        v1::WarmLevel::Host => "host",
        v1::WarmLevel::Gpu => "gpu",
        v1::WarmLevel::Unknown => "unknown",
    };
    MachineStatus {
        node: frame.node.clone(),
        update: String::new(),
        idle_deadline_ms: deadline(frame),
        gpus: frame
            .gpus
            .iter()
            .map(|gpu| wire::Gpu {
                index: gpu.index,
                name: gpu.name.clone(),
                memory_bytes: gpu.memory_bytes,
                driver: gpu.driver.clone(),
                family: Some(gpu.family.clone()).filter(|f| !f.is_empty()),
                memory_class: Some(gpu.memory_class.clone()).filter(|c| !c.is_empty()),
                memory_limit_bytes: gpu.memory_limit_bytes,
                display: gpu.display,
                out_of_service: gpu.out_of_service.clone(),
            })
            .collect(),
        busy_until_ms: None,
        ahead: (frame.ahead.iter())
            .map(|item| wire::Readied {
                id: item.id.clone(),
                state: item.state.clone(),
                readiness: item.readiness.clone(),
                speculative: item.id.starts_with(crate::prefetch::PREPARE),
                ..Default::default()
            })
            .collect(),
        disk_total_bytes: frame.disk.as_ref().map_or(0, |d| d.total_bytes),
        disk_free_bytes: frame.disk.as_ref().map_or(0, |d| d.free_bytes),
        disk_models_bytes: frame.disk.as_ref().map_or(0, |d| d.models_bytes),
        disk_environments_bytes: frame.disk.as_ref().map_or(0, |d| d.environments_bytes),
        disk_runtime_bytes: frame.disk.as_ref().map_or(0, |d| d.runtime_bytes),
        disk_runs_bytes: frame.disk.as_ref().map_or(0, |d| d.runs_bytes),
        disk_room_bytes: frame.disk.as_ref().map_or(0, v1::Disk::room),
        disk_leaves_bytes: frame.disk.as_ref().map_or(0, v1::Disk::leaves),
        disk_budget_bytes: frame.disk.as_ref().map_or(0, |d| d.budget_bytes),
        disk_needs_bytes: (frame.disk.as_ref())
            .and_then(|d| d.short_of(frame.models.iter().map(|model| model.total_bytes).max().unwrap_or(0)))
            .unwrap_or(0),
        runs: vec![],
        activity: vec![],
        finished: vec![],
        models: frame
            .models
            .iter()
            .map(|model| wire::Model {
                model: model.model.clone(),
                total_bytes: model.total_bytes,
                unique_bytes: model.unique_bytes,
                checkpoints: model
                    .checkpoints
                    .iter()
                    .map(|c| wire::Checkpoint {
                        release: c.release.clone(),
                        lane: c.lane.clone(),
                        precision: c.precision.clone(),
                        manifest: c.manifest.clone(),
                        role: c.role.clone(),
                        complete: c.complete,
                    })
                    .collect(),
            })
            .collect(),
        environments: frame.environments.iter().map(|env| environment(env, hubs)).collect(),
        warm: frame
            .warm
            .iter()
            .map(|item| wire::WarmItem {
                source: match &item.source {
                    Some(v1::WarmSource::Release(r)) => r.name(),
                    Some(v1::WarmSource::Installation(id)) => id.clone(),
                    None => String::new(),
                },
                entrypoint: item.entrypoint.clone(),
                level: level(item.level).into(),
                holds: item.holds.clone(),
                held_back: item.held_back.clone(),
            })
            .collect(),
        others: vec![],
        kept_alive_ms: (frame.kept_alive_unix_ms > 0).then_some(frame.kept_alive_unix_ms),
        locked_projects: frame.vault_scopes.iter().filter(|scope| scope.locked && scope.scope.starts_with("project:") && !scope.scope.starts_with(project_vault::wrap::NO_PROJECT)).count() as u32,
        takes_no_encrypted: String::new(),
    }
}

/// Whether a reader showing `projects` reads `row` from outside its encrypted project (cl-1242): it gets only what any outsider may know
/// of it (`Run::outsider`). A plaintext project's run, and Calcifer's own, are said whole to every reader on the account.
fn outside(row: &crate::store::RunRow, projects: &[String]) -> bool {
    row.project_root.as_deref().is_some_and(crate::project::vault::encrypted) && !projects.iter().any(|project| *project == row.owner)
}

/// Resolves physical GPU indices for a live run when `StatusFrame.runs` did not report them
/// directly (e.g. `project_runs_on` fallback or between live `Frame::Gpu` grants and the next
/// `StatusFrame` tick). Only populates indices for actively running/starting runs.
fn resolve_live_run_gpus(
    run_id: &str,
    state: &str,
    live_gpus: Vec<u32>,
    queue: &[v1::Queued],
) -> Vec<u32> {
    if !matches!(state, "running" | "starting") {
        return Vec::new();
    }
    if !live_gpus.is_empty() {
        return live_gpus;
    }
    queue
        .iter()
        .find(|q| q.running && !q.run.is_empty() && crate::store::calcifer_id(&q.run) == run_id)
        .map(|q| q.gpus.clone())
        .unwrap_or_default()
}

/// Another client's run as the machine says it (cl-1193): what it runs and for whom, how far it is.
fn client_run(root: &v1::Queued, packages: Option<&crate::packages_store::PackagesStore>) -> wire::ClientRun {
    let display_label = crate::display_label::for_client_run(
        &root.function,
        &root.models,
        root.running,
        root.bytes_left,
        packages,
    );
    wire::ClientRun {
        function: root.function.clone(),
        display_label,
        client: root.client.clone(),
        running: root.running,
        started_at_ms: (root.started_at_unix_ms > 0).then_some(root.started_at_unix_ms),
        width: root.width,
        stage: root.stage.clone(),
        step: root.step,
        steps: root.steps,
        models: root.models.clone(),
        bytes_left: root.bytes_left,
        gpus: root.gpus.clone(),
    }
}

fn deadline(frame: &v1::StatusFrame) -> Option<i64> {
    (frame.idle_deadline_unix_ms > 0).then_some(frame.idle_deadline_unix_ms)
}

/// Sanitizes an arbitrary host name into a valid Cozy machine name (`1-32` of `a-z0-9-`,
/// starting with a letter, never `local`, `any`, or `new`).
fn sanitize_peer_name(raw: &str) -> String {
    let stem = raw.trim().split('.').next().unwrap_or("");
    let mut out = String::new();
    let mut last_dash = false;
    for ch in stem.chars() {
        let lower = ch.to_ascii_lowercase();
        if lower.is_ascii_lowercase() || lower.is_ascii_digit() {
            out.push(lower);
            last_dash = false;
        } else if (lower == '-' || lower == '_' || lower == ' ') && !out.is_empty() && !last_dash {
            out.push('-');
            last_dash = true;
        }
    }
    let trimmed = out.trim_matches('-');
    let mut candidate = if trimmed.is_empty() {
        "peer".to_owned()
    } else if !trimmed.as_bytes()[0].is_ascii_lowercase() {
        format!("peer-{trimmed}")
    } else {
        trimmed.to_owned()
    };
    if candidate.len() > 32 {
        candidate.truncate(32);
        candidate = candidate.trim_end_matches('-').to_owned();
    }
    if candidate.is_empty() || matches!(candidate.as_str(), "local" | "any" | "new") {
        "peer".to_owned()
    } else {
        candidate
    }
}

/// A machine name: 1-32 of `a-z0-9-`, a letter first; `local`, `any` and `new` are taken.
pub(crate) fn valid_name(name: &str) -> Result<(), Error> {
    let mut chars = name.chars();
    let valid = name.len() <= 32
        && chars.next().is_some_and(|c| c.is_ascii_lowercase())
        && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
        && !["local", "any", "new"].contains(&name);
    if valid {
        Ok(())
    } else {
        Err(Error::new(
            Kind::Usage,
            "machine_name_invalid",
            format!(
                "{name:?} can't be a machine name. Use 1-32 lowercase letters, digits and hyphens, \
                 starting with a letter, and not local, any or new."
            ),
        ))
    }
}

/// Mints a FIPS 204 `ML-DSA-65` key at `path`.
pub(crate) fn mint_key(path: &Path) -> Result<MlDsa65Keypair, Error> {
    let key = MlDsa65Keypair::generate().map_err(|e| internal(e.to_string()))?;
    write_key(path, &key)?;
    Ok(key)
}

/// Keeps `key` at `path`: PKCS#8 PEM, owner-only.
pub(crate) fn write_key(path: &Path, key: &MlDsa65Keypair) -> Result<(), Error> {
    let pem = key.to_pkcs8_pem().map_err(|e| internal(e.to_string()))?;
    let dir = path.parent().unwrap_or(Path::new("."));
    durable::private_dir(dir)
        .and_then(|()| durable::replace(path, pem.as_bytes(), 0o600))
        .map_err(|e| internal(e.to_string()))
}

/// Keeps the public verifying half of `key` at `path` (unpadded base64url of the raw
/// 1952-byte FIPS 204 `ML-DSA-65` public key).
fn write_public_key(path: &Path, key: &MlDsa65Keypair) -> Result<(), Error> {
    let mut encoded = URL_SAFE_NO_PAD.encode(key.public_key());
    encoded.push('\n');
    let dir = path.parent().unwrap_or(Path::new("."));
    durable::private_dir(dir)
        .and_then(|()| durable::replace(path, encoded.as_bytes(), 0o644))
        .map_err(|e| internal(e.to_string()))
}

/// The `ML-DSA-65` key calls to `row` are signed with: its own PEM ([`signer`]), or this computer's device key at its Hub for a rental
/// another client of the account ordered (`Machines::adopt`). `row` names the one file; an unreadable one is refused, never swapped.
pub(crate) fn row_signer(row: &MachineRow) -> Result<MlDsa65Keypair, Error> {
    if row.kind != MachineKind::Rental || row.key.extension().is_none_or(|kind| kind != "json") {
        return signer(&row.key);
    }
    let key = ::api::hub::DeviceKey::load(&row.key).map_err(|_| {
        let error = match row.key.exists() {
            true => unreadable(&row.key),
            false => Error::new(Kind::Credential, "not_logged_in", format!("This computer isn't signed in to {}.", row.hub)),
        };
        error.next(crate::rentals::login(&row.hub))
    })?;
    Ok(key.signer())
}

fn unreadable(path: &Path) -> Error {
    Error::new(Kind::Credential, "key_unreadable", format!("Cozy can't read the signing key {}.", path.display()))
}

/// The `ML-DSA-65` key in a PKCS#8 PEM: this controller's owner key, a per-peer link key, or a rental's it ordered.
pub(crate) fn signer(path: &Path) -> Result<MlDsa65Keypair, Error> {
    let raw = std::fs::read(path).ok();
    raw.as_deref()
        .and_then(|raw| MlDsa65Keypair::from_pkcs8_pem(std::str::from_utf8(raw).ok()?).ok())
        .ok_or_else(|| unreadable(path))
}

pub(crate) fn log_name(log: MachineLog) -> &'static str {
    match log {
        MachineLog::Engine => "engine",
        MachineLog::Tensorfs => "tensorfs-transport",
        MachineLog::Memory => "memory",
    }
}

fn log_refusal(name: &str, log: MachineLog, e: LinkError) -> Error {
    match e {
        // An engine serving in dev mode logs to its stderr only.
        LinkError::NotFound if log == MachineLog::Engine => Error::new(
            Kind::NotFound,
            "machine_log_unsupported",
            format!("{name}'s Engine doesn't keep a log of its own."),
        )
        .remedy("Its tensorfs and memory logs are there.")
        .next(format!("cozy machine logs {name} tensorfs")),
        e => refusal(name, e),
    }
}

/// A machine's refusal, as the API answers it.
pub(crate) fn refusal(name: &str, e: LinkError) -> Error {
    match e {
        LinkError::Refused { code, message, remedy, next } => {
            let named = |text: String| text.replace("<machine>", name);
            let mut error = Error::new(Kind::Conflict, "machine_refused", format!("{name}: {}", named(message))).cause(code);
            error.remedy = remedy.map(named);
            error.next = next.into_iter().map(named).collect();
            match error.next.is_empty() {
                true => error.next(format!("cozy machine show {name}")),
                false => error,
            }
        }
        LinkError::Unauthorized(message) => Error::new(
            Kind::Credential,
            "machine_unauthorized",
            format!("{name}: {message}"),
        )
        .remedy("Authorize this computer's key on that computer, then try again.")
        .next("cozy machine show local"),
        LinkError::Released(message) => Error::new(
            Kind::Unavailable,
            "machine_released",
            format!("{name}: {message}"),
        )
        .next("cozy machine ls"),
        LinkError::NoRun | LinkError::NotFound => Error::new(
            Kind::NotFound,
            "not_found",
            format!("{name} doesn't have that."),
        )
        .next(format!("cozy machine show {name}")),
        LinkError::Unreachable(message) => Error::new(
            Kind::Unavailable,
            "machine_unreachable",
            format!("{name}: {message}"),
        )
        .next(format!("cozy machine show {name}")),
        LinkError::Held(message) => Error::new(Kind::Unavailable, "file_held", message),
        LinkError::Full(message) => Error::new(Kind::Capacity, "machine_disk_full", message),
        LinkError::Broken { code, message } => Error::new(Kind::Unavailable, "machine_failed", format!("{name}: {message}"))
            .cause(code)
            .next(format!("cozy machine logs {name}")),
        LinkError::Unanswered(message) => Error::new(
            Kind::Unavailable,
            "machine_unanswered",
            format!("{name} hasn't answered: {message}"),
        )
        .next(format!("cozy machine show {name}")),
    }
}

fn ended_refusal(name: &str, reason: &str) -> Error {
    Error::new(Kind::Conflict, "machine_ended", format!("{name} has ended ({reason})."))
        .remedy("Run it on another machine, or rent a new one.")
        .next("cozy machine ls")
}

/// Why machine `name` is broken (cl-977): its own Status's word, else this computer's.
fn broken_in(name: &str, seen: &Seen) -> Option<v1::Broken> {
    // Stopped, this computer's machine's last word is not what it is now: its next start checks again.
    let said = seen.frame.as_ref().filter(|_| !(seen.stopped && name == "local")).and_then(|frame| frame.broken.clone());
    said.or_else(|| seen.silent.clone())
}

/// A machine that answers nothing, though nobody says that it ended.
pub(crate) const UNREACHABLE: &str = "machine_unreachable";

pub(crate) fn broken_refusal(name: &str, reason: &str) -> Error {
    Error::new(Kind::Unavailable, "machine_broken", format!("{name} isn't working ({reason})."))
        .remedy("It won't take work, and a rental ends. Run it on another machine, or rent a new one.")
        .next(format!("cozy machine show {name}"))
}

fn closing_refusal(name: &str, reason: &str) -> Error {
    Error::new(Kind::Conflict, "machine_ending", format!("{name} is ending ({reason}), so it can't take new runs."))
        .remedy("Run it on another machine, or rent a new one.")
        .next("cozy machine ls")
}

/// `local` is never ended.
fn local_refusal() -> Error {
    Error::new(
        Kind::Validation,
        "machine_local",
        "This computer's machine starts when a run needs it and stops after 15 minutes idle, so there's nothing to end.",
    )
    .next("cozy machine show local")
}

/// The refusal of a name only ended machines had: a Hub gives a name again once its rental ends,
/// so an ended machine is named by its rental id.
fn ended_by_name(text: &str, ended: &[MachineRow]) -> Error {
    let ids: Vec<&str> = ended.iter().filter_map(|row| row.rental_id.as_deref()).collect();
    let mut error = Error::new(
        Kind::NotFound,
        "machine_name_ended",
        format!("The machine named {text:?} has ended."),
    )
    .remedy("Use its rental id to look at an ended machine.");
    for id in ids {
        error = error.next(format!("cozy machine show {id}"));
    }
    error.next("cozy machine ls")
}

/// The refusal of a name several live machines have, naming each by its rental id.
fn ambiguous(text: &str, found: &[MachineRow]) -> Error {
    let named: Vec<String> = (found.iter())
        .map(|row| row.rental_id.clone().unwrap_or_else(|| format!("{} (this controller's)", row.name)))
        .collect();
    let mut error = Error::new(
        Kind::Conflict,
        "machine_name_ambiguous",
        format!("{} machines are named {text:?}: {}.", named.len(), named.join(", ")),
    )
    .remedy("Use a rental id to pick one.");
    for id in named.iter().filter(|id| !id.contains(' ')) {
        error = error.next(format!("cozy machine show {id}"));
    }
    error
}

pub(crate) fn not_found(text: &str) -> Error {
    Error::new(
        Kind::NotFound,
        "machine_not_found",
        format!("There's no machine named {text:?}."),
    )
    .next("cozy machine ls")
}

pub(crate) fn internal(e: impl ToString) -> Error {
    Error::new(Kind::Internal, "calcifer_store", e.to_string())
}

pub(crate) fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// A project's run on this computer's machine that says it waits on downloads (`Progress::waiting_on`): its id, project, number,
/// name, and those downloads' ids.
struct Waiter {
    id: String,
    project: String,
    number: u64,
    name: String,
    on: Vec<String>,
}

/// A machine's operations as its own Status and each project's scope list them, each once by its id (cl-1205: a download is the
/// machine's, and this computer's machine listed BiRefNet in its own scope and the project's): the runs each scope reads, and those
/// none of them reads counted.
fn merged(activity: Vec<v1::Operation>) -> Vec<v1::Operation> {
    let mut each: Vec<v1::Operation> = vec![];
    for operation in activity {
        match each.iter_mut().find(|held| held.id == operation.id) {
            Some(held) => {
                let waiting = (held.runs.len() + held.unnamed as usize).max(operation.runs.len() + operation.unnamed as usize);
                for run in operation.runs {
                    if !held.runs.contains(&run) {
                        held.runs.push(run);
                    }
                }
                held.unnamed = waiting.saturating_sub(held.runs.len()) as u32;
            }
            None => each.push(operation),
        }
    }
    each
}

/// GPU-normalized load rank for `Machines::fitting`: ready before booting, machines with free
/// GPUs before saturated ones, lower load per GPU first, then more free GPUs before alphabetical.
fn fitting_rank(ready: bool, total_load: u32, serving_gpus: u32, name: &str) -> (bool, bool, u64, std::cmp::Reverse<u32>, u32, String) {
    let saturated = serving_gpus == 0 || total_load >= serving_gpus;
    let load_per_gpu_milli = u64::from(total_load).saturating_mul(1000) / u64::from(serving_gpus.max(1));
    let free_gpus = serving_gpus.saturating_sub(total_load);
    (!ready, saturated, load_per_gpu_milli, std::cmp::Reverse(free_gpus), total_load, name.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame_with_runs(phase: v1::NodePhase, runs: &[(&str, &str)]) -> v1::StatusFrame {
        v1::StatusFrame {
            node: v1::NodeStatus { phase, ..Default::default() },
            runs: runs
                .iter()
                .map(|(id, state)| v1::RunState {
                    id: (*id).into(),
                    state: (*state).into(),
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        }
    }

    #[test]
    fn should_vouch_skips_when_all_active_runs_are_stalled() {
        let frame = frame_with_runs(v1::NodePhase::Ready, &[("run-1", "running"), ("run-2", "starting")]);
        assert!(working(&frame));
        assert!(!should_vouch_frame(&frame, |_| true));
    }

    #[test]
    fn should_vouch_continues_when_any_active_run_is_not_stalled() {
        let frame = frame_with_runs(
            v1::NodePhase::Ready,
            &[("run-stalled", "running"), ("run-healthy", "running")],
        );
        assert!(should_vouch_frame(&frame, |id| id == "run-stalled"));
    }

    #[test]
    fn should_vouch_handles_idle_terminal_not_ready_and_updates() {
        let terminal = frame_with_runs(v1::NodePhase::Ready, &[("run-done", "succeeded")]);
        assert!(!should_vouch_frame(&terminal, |_| false));

        let releasing = frame_with_runs(v1::NodePhase::Releasing, &[("run-1", "running")]);
        assert!(!should_vouch_frame(&releasing, |_| false));

        let mut with_update = frame_with_runs(v1::NodePhase::Ready, &[("run-stalled", "running")]);
        with_update.update = Some(v1::RunState {
            state: "running".into(),
            ..Default::default()
        });
        assert!(should_vouch_frame(&with_update, |_| true));
    }

    #[test]
    fn client_run_preserves_gpu_indices() {
        let root = v1::Queued {
            function: "cozy/wan-2.2/generate".into(),
            client: "studio".into(),
            running: true,
            width: 2,
            gpus: vec![0, 1],
            ..Default::default()
        };
        let converted = client_run(&root, None);
        assert_eq!(converted.gpus, vec![0, 1]);
        assert_eq!(converted.width, 2);

        let queued = v1::Queued {
            function: "cozy/flux/generate".into(),
            running: false,
            ..Default::default()
        };
        assert!(client_run(&queued, None).gpus.is_empty());
    }

    #[test]
    fn resolve_live_run_gpus_falls_back_to_live_events_and_queue_for_active_runs() {
        let queue = vec![
            v1::Queued {
                run: "run-q~2".into(),
                running: true,
                gpus: vec![1],
                ..Default::default()
            },
            v1::Queued {
                run: "run-wait".into(),
                running: false,
                gpus: vec![0],
                ..Default::default()
            },
        ];

        // Prefers live event indices when present on running/starting runs.
        assert_eq!(resolve_live_run_gpus("run-q", "running", vec![0, 1], &queue), vec![0, 1]);
        assert_eq!(resolve_live_run_gpus("run-live", "starting", vec![0], &queue), vec![0]);

        // Falls back to matching running queue entry (stripping attempt suffix) when live_gpus is empty.
        assert_eq!(resolve_live_run_gpus("run-q", "running", vec![], &queue), vec![1]);

        // Queued / non-active runs never inherit stale live or queue indices.
        assert!(resolve_live_run_gpus("run-q", "queued", vec![0], &queue).is_empty());
        assert!(resolve_live_run_gpus("run-wait", "running", vec![], &queue).is_empty());
    }

    /// A machine that's switched off costs a quote nothing once that is known, and is a candidate again when it answers (cr-571).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_quote_doesnt_wait_for_a_machine_thats_switched_off() {
        let dir = tempfile::tempdir().unwrap();
        let home = platform::paths::Home::under(&dir.path().join("cozy"));
        home.open().unwrap();
        std::fs::create_dir_all(home.calcifer()).unwrap();
        std::fs::create_dir_all(home.links_dir()).unwrap();
        let key = home.link_key(&[1u8; 32]);
        std::fs::write(&key, MlDsa65Keypair::from_seed(&[51u8; 32]).unwrap().to_pkcs8_pem().unwrap().as_bytes()).unwrap();
        let calcifer = Calcifer::open(&home.calcifer()).unwrap();
        let config = config::Config { hub_url: config::Origin::parse("http://127.0.0.1:9").unwrap(), ..Default::default() };
        let machines = Machines::start(calcifer.clone(), home, dir.path(), &config);
        let api = crate::api::Api::new(calcifer.clone(), machines.clone(), "quote-test");
        // Its port refuses the first connection, so it's known at once; then it takes them and says nothing, as an address without a
        // computer behind it does.
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let address = format!("127.0.0.1:{port}");
        let row = MachineRow {
            name: "box".into(),
            kind: MachineKind::Peer,
            trust: crate::store::Trust::Peer,
            hub: String::new(),
            rental_id: None,
            endpoint: Some(Endpoint {
                worker_id: api::ids::Digest::from_bytes([1u8; 32]).to_string(),
                address: address.clone(),
                addresses: vec![address.clone()],
                pin: [1u8; 32],
            }),
            key,
            state: MachineState::Ready,
            served: true,
            reason: None,
            tier: Some(api::machine::PeerTier::Compute),
        };
        calcifer.put_machine(&row).unwrap();
        machines.watch(&row);
        while lock(&machines.seen).get("box").is_none_or(|seen| seen.unreachable.is_none()) {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let silent = std::net::TcpListener::bind(&address).unwrap();

        let on = [On::Machine("box".into())];
        let mut waited = vec![];
        for _ in 0..3 {
            let asked = std::time::Instant::now();
            assert!(crate::placement::pictures(&api, &on, false, 0).await[0].is_err());
            waited.push(asked.elapsed());
        }
        assert!(waited.iter().all(|waited| *waited < Duration::from_secs(1)), "quotes waited for a machine that's off: {waited:?}");

        // That is known for a while only: with nothing following it, a later quote asks it again.
        lock(&machines.watching).remove("box").unwrap().2.abort();
        drop(silent);
        let old = tokio::time::Instant::now() - CUT_OFF;
        lock(&machines.seen).get_mut("box").unwrap().failed = Some(old);
        assert!(crate::placement::pictures(&api, &on, false, 0).await[0].is_err());
        assert!(lock(&machines.seen)["box"].failed > Some(old), "it wasn't asked again");

        machines.observe("box", frame_with_runs(v1::NodePhase::Ready, &[]));
        assert!(crate::placement::pictures(&api, &on, false, 0).await[0].is_ok(), "it answers, so it's a candidate again");
    }
}

#[cfg(test)]
mod fitting_tests {
    use super::fitting_rank;

    #[test]
    fn fitting_rank_normalizes_by_serving_gpus() {
        let gremmy_1 = fitting_rank(true, 1, 1, "gremmy");
        let zodd_2 = fitting_rank(true, 1, 2, "zodd");
        let omega_8 = fitting_rank(true, 1, 8, "omega");
        assert!(omega_8 < zodd_2);
        assert!(zodd_2 < gremmy_1);

        // Idle multi-GPU beats alphabetically earlier idle 1-GPU.
        assert!(fitting_rank(true, 0, 2, "zodd") < fitting_rank(true, 0, 1, "alpha"));

        // Ready always beats booting even if ready is saturated.
        assert!(fitting_rank(true, 2, 1, "busy") < fitting_rank(false, 0, 8, "booting"));
    }

    #[test]
    fn sanitize_peer_name_always_produces_valid_machine_names() {
        for raw in [
            "Studio-MacBook.local",
            "4090_box",
            "local",
            "any",
            "new",
            "   ",
            "a-very-long-hostname-that-exceeds-thirty-two-characters-easily",
            "RTX 5090 Rig!",
        ] {
            let name = super::sanitize_peer_name(raw);
            super::valid_name(&name).unwrap_or_else(|e| panic!("invalid name {name:?} for {raw:?}: {e}"));
        }
        assert_eq!(super::sanitize_peer_name("Studio-MacBook.local"), "studio-macbook");
        assert_eq!(super::sanitize_peer_name("4090_box"), "peer-4090-box");
        assert_eq!(super::sanitize_peer_name("local"), "peer");
    }

    #[tokio::test]
    async fn join_uses_dedicated_link_key_and_end_removes_it_without_touching_owner() {
        use api::machine::capability::MlDsa65Keypair;
        use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
        use engine::in_process::{InProcessMachine, LocalBootOptions};

        let dir = tempfile::tempdir().unwrap();

        // Host B: real home machine with remote listener enabled.
        let home_b = platform::paths::Home::under(&dir.path().join("home-b"));
        home_b.open().unwrap();
        let owner_b = MlDsa65Keypair::from_seed(&[51_u8; 32]).unwrap();
        std::fs::create_dir_all(home_b.owner_key().parent().unwrap()).unwrap();
        std::fs::write(
            home_b.owner_key(),
            owner_b.to_pkcs8_pem().unwrap().as_bytes(),
        )
        .unwrap();
        let mut cfg_b = api::config::Config::default();
        cfg_b.machine.root = Some(dir.path().join("root-b"));
        cfg_b.machine.store = Some(dir.path().join("store-b"));
        cfg_b.machine.visible_devices = Some(String::new());
        cfg_b.machine.listen_host = None;
        let host_b = InProcessMachine::boot_local(LocalBootOptions {
            home: home_b.clone(),
            config: cfg_b,
            actor_public_key: owner_b.verifying_key().actor_bytes(),
            enable_webrtc: false,
            enable_remote_listener: true,
            on_restart: None,
            on_idle_stop: None,
        })
        .await
        .expect("boot host_b");

        let offer = host_b
            .create_pair_offer(api::machine::PairOfferRequest {
                tier: api::machine::PeerTier::Compute,
                ttl_secs: Some(300),
                machine_name: Some("box-b".into()),
            })
            .expect("create_pair_offer");
        // Rewrite token address to loopback so this test connects over 127.0.0.1 regardless of host NICs.
        let mut parsed = api::machine::pair::PairingToken::decode(&offer.token).unwrap();
        let port = host_b
            .reach()
            .expect("reach open")
            .rsplit(':')
            .next()
            .unwrap()
            .to_owned();
        parsed.addrs = vec![format!("127.0.0.1:{port}")];
        let token = parsed.encode().unwrap();

        // Controller A: Calcifer with its own owner.pem.
        let home_a = platform::paths::Home::under(&dir.path().join("home-a"));
        home_a.open().unwrap();
        std::fs::create_dir_all(home_a.calcifer()).unwrap();
        let owner_a = MlDsa65Keypair::from_seed(&[52_u8; 32]).unwrap();
        std::fs::create_dir_all(home_a.owner_key().parent().unwrap()).unwrap();
        std::fs::write(
            home_a.owner_key(),
            owner_a.to_pkcs8_pem().unwrap().as_bytes(),
        )
        .unwrap();
        let owner_a_pub = URL_SAFE_NO_PAD.encode(owner_a.public_key());
        let calcifer_a = crate::Calcifer::open(&home_a.calcifer()).unwrap();
        let cfg_a = api::config::Config {
            hub_url: api::config::Origin::parse("http://127.0.0.1:9").unwrap(),
            ..Default::default()
        };
        let machines_a = super::Machines::start(calcifer_a.clone(), home_a.clone(), dir.path(), &cfg_a);

        // Join B from A.
        let joined = machines_a
            .join(api::calcifer::JoinMachine {
                token,
                name: Some("box-b".into()),
            })
            .await
            .expect("join box-b");
        assert_eq!(joined.name, "box-b");

        // Verify A created a dedicated link key under keys/links/<fp>.pem, distinct from owner.pem.
        let link_key_path = home_a.link_key(&host_b.cert_pin());
        assert!(link_key_path.is_file(), "link key file must be created");
        let link_signer = super::signer(&link_key_path).expect("load link key");
        let link_pub = URL_SAFE_NO_PAD.encode(link_signer.public_key());
        assert_ne!(
            link_pub, owner_a_pub,
            "peer link key must NEVER equal owner.pem"
        );

        // Verify B's peers.json admitted ONLY the link key, NEVER A's owner.pem.
        let peers_path = home_b.keys().join("peers.json");
        let peers_raw = std::fs::read_to_string(&peers_path).unwrap();
        assert!(peers_raw.contains(&link_pub), "B must admit A's link key");
        assert!(
            !peers_raw.contains(&owner_a_pub),
            "B must NEVER see A's owner.pem public key"
        );

        // Ending B from A deletes A's link key, notifies B (/v1/pair/leave), and leaves A's owner.pem intact.
        let _ = machines_a.end("box-b", true).await.expect("end box-b");
        assert!(
            !link_key_path.exists(),
            "ending peer must delete its dedicated link key"
        );
        assert!(
            home_a.owner_key().is_file(),
            "ending peer must never touch owner.pem"
        );
        let peers_after = std::fs::read_to_string(&peers_path).unwrap_or_default();
        assert!(
            !peers_after.contains(&link_pub),
            "ending peer must notify B via /v1/pair/leave so B drops the link key"
        );

        host_b.shutdown();
    }

    #[tokio::test]
    async fn a_rental_out_of_reach_is_broken_and_not_ended_for_it() {
        let dir = tempfile::tempdir().unwrap();
        let home = super::Home::under(&dir.path().join("home"));
        std::fs::create_dir_all(home.keys()).unwrap();
        std::fs::write(home.rental_key("pod-updating"), b"its key").unwrap();
        let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
        let cfg = api::config::Config {
            hub_url: api::config::Origin::parse("http://127.0.0.1:9").unwrap(),
            ..Default::default()
        };
        let machines = super::Machines::start(calcifer.clone(), home.clone(), dir.path(), &cfg);

        machines
            .store()
            .put_machine(&crate::store::MachineRow {
                name: "pod-updating".into(),
                kind: api::calcifer::MachineKind::Rental,
                trust: crate::store::Trust::Own,
                hub: "http://127.0.0.1:9".into(),
                rental_id: Some("rental-updating-1".into()),
                endpoint: None,
                key: home.rental_key("pod-updating"),
                state: api::calcifer::MachineState::Ready,
                served: true,
                reason: None,
                tier: None,
            })
            .unwrap();

        // Simulate a rental that went silent past UPDATE_RETURN_MS while restarting for an update.
        let now = crate::store::now_ms();
        {
            let mut seen = crate::lock(&machines.seen);
            seen.insert(
                "pod-updating".into(),
                super::Seen {
                    frame: Some(api::machine::StatusFrame {
                        boot_id: "boot-1".into(),
                        update: Some(api::machine::RunState {
                            state: "running".into(),
                            ..Default::default()
                        }),
                        ..Default::default()
                    }),
                    heard: Some(now - super::UPDATE_RETURN_MS - 1_000),
                    ..Default::default()
                },
            );
        }

        machines.broken_from_here("pod-updating");

        // Must flag the rental broken (no new work placed, no Hub vouch)...
        let broken = machines.broken("pod-updating").expect("flagged broken");
        assert_eq!(broken.code, "silent_after_update");

        // ...and MUST NOT create a forced `AskKind::End` that skips the output wait (`cl-1374` §5)!
        assert!(
            machines.pending_end("pod-updating").unwrap().is_none(),
            "silent_after_update must never force-end a rental or skip its output wait"
        );

        // Without its key nothing will ever reach it (cl-1798): it's said, and what waits for it goes elsewhere.
        std::fs::remove_file(home.rental_key("pod-updating")).unwrap();
        machines.broken_from_here("pod-updating");
        assert_eq!(machines.broken("pod-updating").unwrap().code, "key_lost");
        assert!(machines.pending_end("pod-updating").unwrap().is_none());
    }
}
