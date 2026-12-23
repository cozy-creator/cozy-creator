//! What Calcifer has each machine get ready before it is asked: one system (cl-1104, Paul 11-16: "you know how google chrome, when
//! you're typing into a browser, will pre-fetch the url you're likely to complete typing? … when a user attaches a tool … we could
//! figure out what machine, if we got a request, that request would land on. On that machine, we can pre-emptively install packages +
//! models, so that when we do get a request, we'll have those already ready"). Three things feed it, by how sure each is:
//! - a walk's planned jobs for a machine, in the order they would start (`PUT /v1/upcoming`, cl-967, Paul 11-12): each will be sent;
//! - each open project's guesses (`PUT /v1/prepare`): what a render of each of its boxes would run, on the machine a render of it
//!   would go to now (`project::guess`), from the moment a tool is on a box, again as its request is edited;
//! - for a machine with neither and nothing in its queue while other machines hold unstarted work it can run, that work's
//!   functions, the most first (cl-967's prepare: "if calcifer expects a large number of minimax h3 jobs, and a new machine just
//!   started, telling it to download minimax h3 … so that it's ready").
//!
//! Each item is a request Calcifer predicts (cl-1123; Paul, 11-17: "calcifer only has to worry about what it knows, i.e., it predicts
//! what the user MAY want in the future, and the remote machine only needs to worry about what it's told, what a request MAY look
//! like, to ensure it's ready for it"): the spec a render of the box, or the walk's job, would send. The machine plans it as it would
//! plan that run and owns everything about being ready for it: its code, its downloads, its lane.
//!
//! Each list goes when it changes, and again once its machine starts again; the machine fetches, evicts and reports. A prepare item
//! is no job there (`engine::ahead`): behind every run's needs and guesses in its lines, never a rental's use, the first to go on a
//! short disk. A prepare list's order is the order its machine makes its items ready in (cl-1278): what a render named, then the
//! guesses, the box touched last first (the likeliest rendered next), then demand elsewhere. A guess that changes goes as the new
//! list: its machine cancels what the list drops but what the next item reads too (Paul: "I switch to another checkpoint, then
//! cancel the parts of that download which are not needed"). Each item's row moves with the downloads its machine's Status lists
//! under it: an upcoming job's on its walk's board, a guess's on its boxes ("Ready on kamitsure"), and only while it is the guess.
use std::{
    collections::{HashMap, HashSet},
    sync::{
        Arc, LazyLock, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use api::{calcifer::project::Ahead as Row, machine as v1};
use sha2::{Digest as _, Sha256};
use tracing::warn;

use crate::{machines::Machines, project::Project};

/// What Calcifer's log says of its predictions (cl-1123): each guess round, each box's guess, each list sent and how long each took.
pub(crate) const TARGET: &str = "cozy.prefetch";

/// A prediction's line about the project in `folder` (its readable folder): Calcifer's log names an unencrypted project's folder and
/// boxes, and nothing of an encrypted one, whose line goes to its own log in its vault, kept only for a test's diagnostics
/// (`private_io::diagnose`): a locked project leaves nothing of itself in Calcifer's (cl-1123).
pub(crate) fn say(folder: &str, line: impl FnOnce() -> String) {
    let dir = std::path::Path::new(folder);
    match !crate::project::vault::ordinary_storage(dir) || crate::project::vault::encrypted_within(dir) {
        true => crate::private_io::diagnose(dir, line),
        false => tracing::info!(target: TARGET, "{}", line()),
    }
}

/// How long a prepare item a render named stays listed for it at most, should its machine never answer the render.
const PINNED: std::time::Duration = std::time::Duration::from_secs(600);

/// The prefixes the machine's runs of an upcoming and of a prepare list take (`engine::ahead`).
pub(crate) const UPCOMING: &str = "cozy:upcoming:";
pub(crate) const PREPARE: &str = "cozy:prepare:";

/// A list item's run (`engine::ahead`): a box's guess, or a job fetched ahead. No run of Calcifer's.
pub(crate) fn listed(id: &str) -> bool {
    id.starts_with(UPCOMING) || id.starts_with(PREPARE)
}

/// This Calcifer, in a prepare item's key: one a Calcifer before this listed is started anew, never answered as it ended then.
static BORN: LazyLock<String> = LazyLock::new(|| format!("{:x}", crate::store::now_ms()));

/// One job a walk planned on a machine, as it is to be ready there.
#[derive(Clone)]
pub(crate) struct Listed {
    pub project: Arc<Project>,
    /// Its box, which its row names.
    pub asset: String,
    /// When its plan starts it there; none: unknown, after every known one.
    pub start_at_ms: Option<i64>,
    pub hub: String,
    pub item: v1::Predicted,
    /// `org/package/function`, as its row says it.
    pub function: String,
    /// The machines its plan found can run it: where it is prepared with no job.
    pub fits: Vec<String>,
}

/// What a render of a project's box would run, on the machine it would go to now: a guess, with no job.
#[derive(Clone)]
pub(crate) struct Guess {
    /// Its project while it's open: a guess keeps none open.
    pub project: std::sync::Weak<Project>,
    pub asset: String,
    pub machine: String,
    pub hub: String,
    /// Its key is its machine's list's to give (`Lists::key`).
    pub item: v1::Predicted,
    pub function: String,
    pub placed: Placed,
    /// Its box's draft request, hashed (`guess::draft`): edited, it is a new guess, and a failed one starts over.
    pub draft: u64,
    /// When that draft was last new (`guess::touched`): the newest goes first on its machine's prepare list (cl-1278).
    pub touched: std::time::Instant,
    /// The files its item's request reads (`spec.inputs`), carried to its machine ahead of its render (`Calcifer::carry_ahead`).
    pub files: Vec<crate::AheadFile>,
}

/// A guess's tries in a row that failed, on one machine (cl-1104): as any request is asked again (retry-standard-api-practice).
struct Tries {
    backoff: tensorfs::fetch::Backoff,
    /// The run the last word is of: each Status of it says it again.
    run: String,
    /// Ok: tried again soon, said with its attempt (`<why>; attempt 2/5 in 6 s`). Err: it stays failed, in a line.
    said: Result<String, String>,
}

/// Where a guess's render would finish when it was placed (`placement::Offer`): on its machine, and on each other machine that serves
/// and fits it, with how long that one's line held it from GPUs, each unknown where nothing measured times it there. What a machine's
/// load moving could change of it (`Lists::could_move`).
#[derive(Clone, Default)]
pub(crate) struct Placed {
    pub finish_ms: Option<i64>,
    pub others: HashMap<String, (Option<i64>, Option<i64>)>,
}

#[derive(Clone, Default, PartialEq)]
struct Sent {
    /// The machine's run it went to (`started`).
    boot: String,
    upcoming: Vec<v1::Predicted>,
    prepare: Vec<v1::Predicted>,
}

/// A machine's run: its boot, and its service's start in it. A service that started again (an update, a restart) holds no list.
fn started(frame: &v1::StatusFrame) -> String {
    format!("{}@{}", frame.boot_id, frame.node.started_at_ms)
}

/// Every machine's lists.
#[derive(Default)]
pub(crate) struct Lists {
    /// By machine, by project folder: what its walk planned there.
    planned: Mutex<HashMap<String, HashMap<String, Vec<Listed>>>>,
    /// By project folder: its guesses.
    guessed: Mutex<HashMap<String, Vec<Guess>>>,
    /// By machine: what it was last sent, on which boot of it.
    sent: Mutex<HashMap<String, Sent>>,
    /// By machine and what an item makes ready (`identity`): the key it has while it stays on that machine's prepare list. Listed
    /// there again later, it takes another, and its machine starts it anew.
    keys: Mutex<HashMap<(String, String), String>>,
    listings: AtomicU64,
    /// A prepare item its machine says it lost was given a new key: the lists go again at its next Status (`seen`).
    rekeyed: std::sync::atomic::AtomicBool,
    /// By machine: what of its Status a quote of its load reads (`weigh`), and a count that moves whenever one's changes.
    loads: Mutex<HashMap<String, Load>>,
    pub(crate) load_moved: AtomicU64,
    /// Each move of `load_moved`, the newest `MOVES`: its count, its machine and what moved.
    moves: Mutex<std::collections::VecDeque<(u64, String, Moved)>>,
    /// By machine and key: a prepare item a render names (`RunSpec::predicted`, cl-1123), kept on its list until the machine answers
    /// that render (`answered`), whatever its box's guess is meanwhile: the request it made ready is the one the render adopts. With
    /// its Hub, the project and box it was guessed for, and since when.
    pinned: Mutex<HashMap<(String, String), Pinned>>,
    /// By machine and what an item makes ready (`identity`): its guess's failed tries, until it is ready or a new guess.
    tries: Mutex<HashMap<(String, String), Tries>>,
    /// Active remote rentals (`>= 24 GiB` VRAM) eligible for background `qwen4` prompt-rewriter prefetch.
    rental_qwen4: Mutex<HashSet<String>>,
    /// Machines whose speculative prewarm/prefetch is explicitly paused (e.g. via `cozy machine evict`
    /// or `cozy prefetch --cancel`) so Calcifer never re-pushes `qwen4` or background guesses while
    /// an external GPU workload owns the card (`ev-025`).
    prewarm_paused: Mutex<HashSet<String>>,
}

#[derive(Clone)]
struct Pinned {
    hub: String,
    item: v1::Predicted,
    /// Its project's folder, and its box.
    project: String,
    asset: String,
    since: std::time::Instant,
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// A prepare item's identity: the request it predicts, the same however many boxes or jobs ask it, its access and priority aside. A draft edited is
/// another item (cl-1123), so its machine ends what only the old one wanted.
fn identity(item: &v1::Predicted) -> String {
    let spec = v1::RunSpec { hub: None, tensorfs: None, providers: None, priority: v1::RequestPriority::default(), ..item.spec.clone() };
    let shape = serde_json::to_value(&spec).unwrap_or_default();
    let digest = Sha256::digest(shape.to_string().as_bytes());
    digest.iter().take(12).map(|byte| format!("{byte:02x}")).collect()
}

impl Lists {
    /// What `project`'s walk planned now, by machine: each machine's lists go again where that changed them.
    pub(crate) fn set(&self, machines: &Arc<Machines>, project: &str, by_machine: HashMap<String, Vec<Listed>>) {
        {
            let mut planned = lock(&self.planned);
            for lists in planned.values_mut() {
                lists.remove(project);
            }
            for (machine, listed) in by_machine {
                planned.entry(machine).or_default().insert(project.to_owned(), listed);
            }
            planned.retain(|_, lists| !lists.is_empty());
        }
        self.send(machines);
    }

    /// `project`'s guesses now (none: it closed, or guesses nothing): each machine's prepare list goes again where that changed it, and
    /// a row of a guess that is one no more names no box.
    pub(crate) fn guess(&self, machines: &Arc<Machines>, project: &str, guesses: Vec<Guess>) {
        // A box new or its draft edited is a new guess: what failed of its item on its machine starts over, under a new key.
        let renewed: Vec<(String, String)> = {
            let guessed = lock(&self.guessed);
            let before = guessed.get(project);
            let same = |guess: &Guess| before.is_some_and(|before| before.iter().any(|was| was.asset == guess.asset && was.draft == guess.draft));
            guesses.iter().filter(|guess| !same(guess)).map(|guess| (guess.machine.clone(), identity(&guess.item))).collect()
        };
        {
            let mut tries = lock(&self.tries);
            let mut keys = lock(&self.keys);
            for at in renewed {
                if tries.remove(&at).is_some() {
                    keys.remove(&at);
                }
            }
        }
        let was = match guesses.is_empty() {
            true => lock(&self.guessed).remove(project),
            false => lock(&self.guessed).insert(project.to_owned(), guesses),
        };
        self.send(machines);
        let now: HashSet<String> = self.rows(project).into_iter().map(|(id, ..)| id).collect();
        if let Some(project) = was.as_ref().and_then(|was| was.first()).and_then(|guess| guess.project.upgrade()) {
            project.jobs.guesses_kept(&now);
        }
        // What its machines last said of them, now: a guess its machine has ready already says so at once.
        let on: HashSet<String> = lock(&self.guessed).get(project).into_iter().flatten().map(|guess| guess.machine.clone()).collect();
        for machine in on {
            if let Some(frame) = machines.frame(&machine) {
                self.observe(machines, &machine, &frame);
            }
        }
    }

    /// Whether a machine `project` is guessed on serves no more: its guesses are to be made again.
    pub(crate) fn guess_left(&self, machines: &Arc<Machines>, project: &str) -> bool {
        let on: Vec<String> = lock(&self.guessed).get(project).into_iter().flatten().map(|guess| guess.machine.clone()).collect();
        on.iter().any(|machine| machines.live_frame(machine).is_none())
    }

    /// Clears all planned, guessed, and pinned prefetch items for `machine` and pauses speculative
    /// prewarm so `DELETE /v1/upcoming` or `POST /v1/machines/{name}/evict` stops in-progress
    /// background downloads cleanly without `Lists::seen()` immediately re-sending `qwen4` (`ev-025`).
    pub(crate) fn clear_machine(&self, machine: &str) {
        lock(&self.prewarm_paused).insert(machine.to_owned());
        lock(&self.rental_qwen4).remove(machine);
        lock(&self.planned).remove(machine);
        {
            let mut guessed = lock(&self.guessed);
            for guesses in guessed.values_mut() {
                guesses.retain(|guess| guess.machine != machine);
            }
            guessed.retain(|_, guesses| !guesses.is_empty());
        }
        lock(&self.pinned).retain(|(m, _), _| m != machine);
        lock(&self.keys).retain(|(m, _), _| m != machine);
        lock(&self.tries).retain(|(m, _), _| m != machine);
        lock(&self.sent).remove(machine);
    }

    /// Whether speculative prewarm/prefetch is currently paused on `machine`.
    pub(crate) fn is_prewarm_paused(&self, machine: &str) -> bool {
        lock(&self.prewarm_paused).contains(machine)
    }

    /// Clears the prewarm pause on `machine` without immediately triggering a send (used when an
    /// explicit `PUT /v1/upcoming` request re-enables prefetch on that machine).
    pub(crate) fn unpause_prewarm(&self, machine: &str) {
        lock(&self.prewarm_paused).remove(machine);
    }

    /// Resumes speculative prewarm on `machine` and immediately re-evaluates its lists against its
    /// latest status frame (`cozy machine evict <NAME> --resume`, `ev-025`).
    pub(crate) fn resume_prewarm(&self, machines: &Arc<Machines>, machine: &str) {
        lock(&self.prewarm_paused).remove(machine);
        lock(&self.sent).remove(machine);
        self.seen(machines, machine);
    }

    /// `project` closed: its guesses end, unless it opened again since and guesses anew.
    pub(crate) fn guess_closed(&self, machines: &Arc<Machines>, project: &str) {
        let open = lock(&self.guessed).get(project).is_some_and(|guesses| guesses.iter().any(|guess| guess.project.strong_count() > 0));
        if !open {
            self.guess(machines, project, vec![]);
        }
    }

    /// Whose list item `id` is, while it is listed: its project's id and the boxes it is for. What its machine does for it is that
    /// project's, as its runs' is (`Machines::operation`, cl-1104).
    pub(crate) fn owner(&self, id: &str) -> Option<(String, Vec<String>)> {
        if let Some(key) = id.strip_prefix(UPCOMING) {
            let planned = lock(&self.planned);
            let listed = planned.values().flat_map(|lists| lists.values().flatten()).find(|listed| listed.item.key == key)?;
            return Some((listed.project.id().to_owned(), vec![listed.asset.clone()]));
        }
        let folders: Vec<String> = lock(&self.guessed).keys().cloned().collect();
        for folder in folders {
            let Some((.., names)) = self.rows(&folder).into_iter().find(|(held, ..)| held == id) else { continue };
            let project = lock(&self.guessed).get(&folder)?.first()?.project.upgrade()?;
            return Some((project.id().to_owned(), names));
        }
        None
    }

    /// Human-readable label and model repository slug for a machine's predicted item (`id`:
    /// `cozy:prepare:<key>` or `cozy:upcoming:<key>`), resolved from the last list sent to
    /// `machine` and any active operation in `activity` waiting on `id`.
    pub(crate) fn describe(&self, machine: &str, id: &str, activity: &[v1::Operation]) -> (String, String) {
        let (spec_pkg, spec_model) = {
            let sent = lock(&self.sent);
            let predicted = sent.get(machine).and_then(|s| {
                if let Some(key) = id.strip_prefix(PREPARE) {
                    s.prepare.iter().find(|item| item.key == key)
                } else if let Some(key) = id.strip_prefix(UPCOMING) {
                    s.upcoming.iter().find(|item| item.key == key)
                } else {
                    None
                }
            });
            match predicted {
                Some(item) => {
                    let pkg = match item.spec.source.as_ref() {
                        Some(v1::Source::Release(rel)) => rel.package.clone(),
                        Some(v1::Source::Installation(alias)) => alias.clone(),
                        Some(v1::Source::Local(_)) | None => String::new(),
                    };
                    let model = item
                        .spec
                        .models
                        .iter()
                        .find(|choice| !choice.model.is_empty())
                        .map(|choice| choice.model.split('@').next().unwrap_or(&choice.model).to_owned())
                        .unwrap_or_default();
                    (pkg, model)
                }
                None => (String::new(), String::new()),
            }
        };
        let op = activity
            .iter()
            .find(|op| op.kind == "download" && op.runs.iter().any(|run| run == id));
        let op_model = op.map(|op| op.subject.as_str()).unwrap_or("");
        let op_pkg = activity
            .iter()
            .find(|op| op.kind == "install" && op.runs.iter().any(|run| run == id))
            .map(|op| op.subject.as_str())
            .unwrap_or("");
        let model = if !op_model.is_empty() {
            op_model.to_owned()
        } else {
            spec_model
        };
        let pkg = if !spec_pkg.is_empty() {
            spec_pkg.as_str()
        } else {
            op_pkg
        };
        let mut label = human_preload_label(pkg, &model);
        if let Some(op) = op {
            label = disambiguate_component_label(label, &op.components);
        }
        (label, model)
    }

    /// The machine `project`'s guess for box `asset` is on, where it has one.
    pub(crate) fn guessed_on(&self, project: &str, asset: &str) -> Option<String> {
        lock(&self.guessed).get(project)?.iter().find(|guess| guess.asset == asset).map(|guess| guess.machine.clone())
    }

    /// A render of box `asset` of `project` takes the seed its draft is guessed with (`Project::take_draft_seed`): the item its guess
    /// holds now is the request that render sends, so it stays listed until its machine answers (`answered`), whatever the box is
    /// guessed as meanwhile. 44188035440: the round the render's own writes started guessed the box afresh, with a fresh seed, before
    /// the render named its item, and the render named the new one, which it wasn't.
    pub(crate) fn taking(&self, project: &str, asset: &str) {
        let Some(guess) = lock(&self.guessed).get(project).and_then(|guesses| guesses.iter().find(|guess| guess.asset == asset).cloned()) else { return };
        let Some(key) = lock(&self.keys).get(&(guess.machine.clone(), identity(&guess.item))).cloned() else { return };
        let pinned = Pinned { hub: guess.hub, item: v1::Predicted { key: key.clone(), ..guess.item }, project: project.to_owned(), asset: asset.to_owned(), since: std::time::Instant::now() };
        lock(&self.pinned).insert((guess.machine.clone(), key.clone()), pinned);
        say(project, || format!("{asset}'s render takes its draft's seed: {key} on {} stays listed until the machine answers", guess.machine));
    }

    /// The key of the item `machine`'s lists predict job `job` (box `asset`) of `project` by (cl-1123): its upcoming job's, else the item
    /// whose request `spec` is to the byte (one a render pinned as it took its seed, `taking`), else its box's guess's, which stays
    /// listed until the machine answers the render (`answered`). What its render names (`RunSpec::predicted`), so the machine knows
    /// the request it made ready is this one, or says it isn't.
    pub(crate) fn predicted(&self, machine: &str, project: &str, asset: &str, job: &str, spec: &v1::RunSpec) -> Option<String> {
        let planned = lock(&self.planned).get(machine).and_then(|lists| lists.get(project)).and_then(|listed| listed.iter().find(|listed| listed.item.key == job).map(|listed| listed.item.key.clone()));
        if planned.is_some() {
            return planned;
        }
        let sent = identity(&v1::Predicted { key: String::new(), spec: v1::RunSpec { predicted: None, ..spec.clone() }, interface: None });
        let held = lock(&self.pinned).iter().find(|((on, _), pinned)| on == machine && pinned.asset == asset && identity(&pinned.item) == sent).map(|((_, key), _)| key.clone());
        if let Some(key) = held {
            say(project, || format!("{asset}'s render names {key} on {machine}, the request it made ready"));
            return Some(key);
        }
        let guess = lock(&self.guessed).get(project)?.iter().find(|guess| guess.asset == asset && guess.machine == machine)?.clone();
        let key = lock(&self.keys).get(&(machine.to_owned(), identity(&guess.item))).cloned()?;
        let same = identity(&guess.item) == sent;
        let pinned = Pinned { hub: guess.hub, item: v1::Predicted { key: key.clone(), ..guess.item }, project: project.to_owned(), asset: asset.to_owned(), since: std::time::Instant::now() };
        lock(&self.pinned).insert((machine.to_owned(), key.clone()), pinned);
        say(project, || match same {
            true => format!("{asset}'s render names {key} on {machine}: it stays listed until the machine answers"),
            false => format!("{asset}'s render names {key} on {machine}, its guess, though it isn't the request that guess made ready"),
        });
        Some(key)
    }

    /// `machine` answered a render that named item `key`: the item goes as its box's guess says now. The render took its draft's seed
    /// (`Project::take_draft_seed`), so that box's next draft is already predicted with a fresh one.
    pub(crate) fn answered(&self, machines: &Arc<Machines>, machine: &str, key: &str) {
        let Some(pinned) = lock(&self.pinned).remove(&(machine.to_owned(), key.to_owned())) else { return };
        say(&pinned.project, || format!("{machine} answered {}'s render, which named {key}", pinned.asset));
        self.send(machines);
    }

    /// `project`'s guesses as last made, for a box whose guess couldn't be made this time (a read that didn't answer, a machine
    /// between frames): it keeps the one it had, so its item keeps its key.
    pub(crate) fn last_guess(&self, project: &str, asset: &str) -> Option<Guess> {
        lock(&self.guessed).get(project)?.iter().find(|guess| guess.asset == asset).cloned()
    }

    /// The key `machine`'s prepare list has for what `item` makes ready, given now if it isn't on that list.
    fn key(&self, machine: &str, item: &v1::Predicted) -> String {
        let at = (machine.to_owned(), identity(item));
        let mut keys = lock(&self.keys);
        if let Some(key) = keys.get(&at) {
            return key.clone();
        }
        let key = format!("{}.{}.{}", at.1, *BORN, self.listings.fetch_add(1, Ordering::Relaxed));
        keys.insert(at, key.clone());
        key
    }

    /// `project`'s guesses as their machines' lists name them: each item's run id, machine, function and the boxes it is for.
    fn rows(&self, project: &str) -> Vec<(String, String, String, Vec<String>)> {
        let guessed = lock(&self.guessed).get(project).cloned().unwrap_or_default();
        let mut rows: Vec<(String, String, String, Vec<String>)> = vec![];
        for guess in guessed {
            let id = format!("{PREPARE}{}", self.key(&guess.machine, &guess.item));
            match rows.iter_mut().find(|(held, ..)| *held == id) {
                Some((.., names)) => names.push(guess.asset),
                None => rows.push((id, guess.machine, guess.function, vec![guess.asset])),
            }
        }
        rows
    }

    /// `machine` said its Status: what its lists concern it with goes now unless this boot of it was sent it (it came up since the
    /// lists were set, or started again and holds none).
    pub(crate) fn seen(&self, machines: &Arc<Machines>, machine: &str) {
        if self.rekeyed.swap(false, Ordering::AcqRel) {
            self.send(machines);
        }
        let Some(frame) = machines.frame(machine) else { return };
        let paused = self.is_prewarm_paused(machine);
        let qwen4_eligible = !paused
            && machines.rental_hub(machine).is_some()
            && eligible_for_qwen4_prefetch(true, &frame);
        let qwen4_changed = {
            let mut rentals = lock(&self.rental_qwen4);
            if qwen4_eligible {
                rentals.insert(machine.to_owned())
            } else {
                rentals.remove(machine)
            }
        };
        if paused {
            return;
        }
        let concerned = qwen4_eligible || {
            let planned = lock(&self.planned);
            planned.contains_key(machine)
                || planned.values().flat_map(|lists| lists.values().flatten()).any(|listed| listed.fits.iter().any(|fits| fits == machine))
                || lock(&self.guessed).values().flatten().any(|guess| guess.machine == machine)
        };
        let sent = lock(&self.sent).get(machine).map(|sent| sent.boot.clone());
        if !qwen4_changed && (sent == Some(started(&frame)) || (sent.is_none() && !concerned)) {
            return;
        }
        lock(&self.sent).remove(machine);
        self.send(machines);
    }

    /// Each machine's lists as they stand, each sent where it differs from what that machine was last sent.
    /// Each machine's lists again, as they are now (cl-1064: a clean-up a lock owed local was paid).
    pub(crate) fn again(&self, machines: &Arc<Machines>) {
        self.send(machines);
    }

    fn send(&self, machines: &Arc<Machines>) {
        let planned = lock(&self.planned).clone();
        let mut guessed: Vec<Guess> = lock(&self.guessed).values().flatten().cloned().collect();
        // Nothing of a project a lock owes local a clean-up for is warmed on local until it's paid (cl-1064): its clean-up would
        // end that warm-up again, and the project's own runs there wait for it as well. Other machines' lists are as planned.
        let owed = machines.owed_folders();
        let mut planned_local = planned.clone();
        if !owed.is_empty() {
            for lists in planned_local.values_mut() {
                for listed in lists.values_mut() {
                    listed.retain(|item| !owed.iter().any(|folder| *folder == item.project.folder_root()));
                }
            }
            guessed.retain(|guess| guess.machine != "local" || guess.project.upgrade().is_none_or(|project| !owed.iter().any(|folder| *folder == project.folder_root())));
        }
        // The box touched last is the likeliest rendered next (cl-1278): each machine's guesses go newest first, the rest as they stood.
        guessed.sort_by_key(|guess| std::cmp::Reverse(guess.touched));
        // What each machine's guesses read, carried there behind every run's carry (`Calcifer::carry_ahead`, cl-1123): each file of a
        // project once, with the boxes that read it.
        let mut files: HashMap<String, Vec<crate::AheadFile>> = HashMap::new();
        for guess in guessed.iter().filter(|guess| guess.project.strong_count() > 0) {
            let at = files.entry(guess.machine.clone()).or_default();
            for file in &guess.files {
                match at.iter_mut().find(|held| held.project == file.project && held.input.digest == file.input.digest) {
                    Some(held) => {
                        for name in &file.boxes {
                            if !held.boxes.contains(name) {
                                held.boxes.push(name.clone());
                            }
                        }
                    }
                    None => at.push(file.clone()),
                }
            }
        }
        machines.calcifer.carry_ahead(files);
        // Each machine planned or guessed on, sent before, eligible for rental Qwen4 prefetch, or able to run what's planned: an idle one may prepare it.
        let mut names: Vec<String> = planned.keys().cloned().collect();
        names.extend(lock(&self.sent).keys().cloned());
        names.extend(lock(&self.rental_qwen4).iter().cloned());
        names.extend(planned.values().flat_map(|lists| lists.values().flatten()).flat_map(|listed| listed.fits.iter().cloned()));
        names.extend(guessed.iter().map(|guess| guess.machine.clone()));
        names.sort();
        names.dedup();
        lock(&self.pinned).retain(|_, pinned| pinned.since.elapsed() < PINNED);
        let pinned_snapshot: Vec<((String, String), Pinned)> =
            lock(&self.pinned).iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        let frames: HashMap<String, v1::StatusFrame> = names
            .iter()
            .filter_map(|name| Some((name.clone(), machines.frame(name)?)))
            .collect();
        let (mut demand_map, withheld_notes) = plan_demand(&planned, &names, &frames, &guessed, &pinned_snapshot, machines);
        for (folder, asset, machine, why) in withheld_notes {
            withheld(&folder, &asset, &machine, &why);
        }
        for name in names {
            if self.is_prewarm_paused(&name) {
                continue;
            }
            let Some(frame) = frames.get(&name) else { continue };
            let planned_here = if name == "local" { &planned_local } else { &planned };
            let mut upcoming: Vec<&Listed> = planned_here.get(&name).into_iter().flat_map(|lists| lists.values().flatten()).collect();
            upcoming.sort_by_key(|listed| (listed.start_at_ms.is_none(), listed.start_at_ms));
            // Its list, each item once, in the order its machine makes them ready (cl-1278): what a render named, until the machine
            // answers it (`answered`), the oldest first; its guesses, the box touched last first; then what demand elsewhere asks of
            // it that no guess does: nothing of an encrypted project where its request may not go ahead (`Calcifer::sealed_from`,
            // cl-1123).
            let mut prepare: Vec<(String, String, v1::Predicted)> = vec![];
            let mut pinned: Vec<Pinned> = pinned_snapshot
                .iter()
                .filter(|((machine, _), _)| *machine == name)
                .map(|(_, pinned)| pinned.clone())
                .collect();
            pinned.sort_by_key(|pinned| pinned.since);
            let pinned = pinned.into_iter().map(|pinned| (pinned.hub, v1::Predicted { key: String::new(), ..pinned.item }));
            let qwen4_default = machines
                .rental_hub(&name)
                .filter(|_| eligible_for_qwen4_prefetch(true, frame))
                .and_then(|hub| default_qwen4_prepare_item().map(|item| (hub, item)));
            let asked = (guessed.iter().filter(|guess| guess.machine == name).map(|guess| (guess.hub.clone(), guess.item.clone())))
                .chain(demand_map.remove(&name).unwrap_or_default())
                .chain(qwen4_default);
            for (hub, item) in pinned.chain(asked) {
                let made = identity(&item);
                if !prepare.iter().any(|(held, ..)| *held == made) {
                    prepare.push((made, hub, item));
                }
            }
            let listed: HashSet<&str> = prepare.iter().map(|(made, ..)| made.as_str()).collect();
            lock(&self.keys).retain(|(machine, made), _| *machine != name || listed.contains(made.as_str()));
            lock(&self.tries).retain(|(machine, made), _| *machine != name || listed.contains(made.as_str()));
            let prepare: Vec<(String, v1::Predicted)> = prepare.into_iter().map(|(_, hub, item)| (hub, v1::Predicted { key: self.key(&name, &item), ..item })).collect();
            let now = Sent {
                boot: started(frame),
                upcoming: upcoming.iter().map(|listed| listed.item.clone()).collect(),
                prepare: prepare.iter().map(|(_, item)| item.clone()).collect(),
            };
            let was = lock(&self.sent).get(&name).cloned();
            if was.as_ref() == Some(&now) {
                continue;
            }
            // A machine that isn't up is sent nothing, started or kept for nothing: its lists go once it says its Status (`seen`).
            if machines.live_frame(&name).is_none() {
                lock(&self.sent).remove(&name);
                continue;
            }
            // Only a list that changed goes, each a round trip on an edit's way to its machine (cl-1123); both to one started since.
            let started_since = |was: &Sent| was.boot != now.boot;
            let upcoming_goes = was.as_ref().is_none_or(|was| started_since(was) || was.upcoming != now.upcoming);
            let prepare_goes = was.as_ref().is_none_or(|was| started_since(was) || was.prepare != now.prepare);
            lock(&self.sent).insert(name.clone(), now);
            let keys: Vec<&str> = prepare.iter().map(|(_, item)| item.key.as_str()).collect();
            let said = |goes: bool| if goes { "" } else { " (unchanged)" };
            tracing::info!(target: TARGET, "lists to {name}: {} upcoming{}, prepare {keys:?}{}", upcoming.len(), said(upcoming_goes), said(prepare_goes));
            let hubs: Vec<String> = upcoming.iter().map(|listed| listed.hub.clone()).chain(prepare.iter().map(|(hub, _)| hub.clone())).collect();
            let upcoming: Vec<(String, v1::Predicted)> = upcoming.iter().map(|listed| (listed.hub.clone(), listed.item.clone())).collect();
            let (upcoming, prepare) = (upcoming_goes.then_some(upcoming), prepare_goes.then_some(prepare));
            let machines = machines.clone();
            machines.clone().spawn(async move {
                if let Err(why) = put(&machines, &name, hubs, upcoming, prepare).await {
                    warn!(machine = name, "its upcoming jobs: {why}");
                    // Sent again at the next change.
                    lock(&machines.lists.sent).remove(&name);
                }
            });
        }
    }

    /// `machine`'s Status: each upcoming job's and each guess's row there moves with its item's run and the downloads it lists under
    /// it, and is ready once that run succeeded. A guess that failed is tried again or says why it stays failed (`tried`).
    pub(crate) fn observe(&self, machines: &Arc<Machines>, machine: &str, frame: &v1::StatusFrame) {
        self.weigh(machine, frame);
        let row_of = |id: &str, function: &str, names: Vec<String>| {
            let run = frame.ahead.iter().find(|run| run.id == id)?;
            let ops: Vec<&v1::Operation> = frame.activity.iter().filter(|op| op.runs.iter().any(|run| run == id)).collect();
            let downloads: Vec<&&v1::Operation> = ops.iter().filter(|op| op.kind == "download").collect();
            let ended = matches!(run.state.as_str(), "succeeded" | "failed" | "canceled");
            // What it made ready went since (`evicted`, cl-1104): no longer ready, and fetched again once its machine says it may.
            if run.state == "evicted" {
                return Some(Row {
                    ready: false,
                    held_back: None,
                    waiting: (!run.waiting.is_empty()).then(|| run.waiting.clone()),
                    function: function.to_owned(),
                    machine: machine.to_owned(),
                    run: 0,
                    names,
                    stage: Some("fetching it again".to_owned()),
                    done: 0,
                    total: 0,
                    guess: false,
                });
            }
            Some(Row {
                ready: run.state == "succeeded",
                // A fetch ahead that failed is no failure of the job: its own run makes it ready, and says so if that fails.
                held_back: None,
                waiting: (!run.waiting.is_empty() && !ended).then(|| run.waiting.clone()),
                function: function.to_owned(),
                machine: machine.to_owned(),
                run: 0,
                names,
                stage: (!ended).then(|| match ops.first() {
                    Some(op) if op.kind == "install" => "installing it".to_owned(),
                    Some(op) => format!("downloading {}", op.subject),
                    None if run.readiness.as_ref().is_some_and(|ready| ready.stage == "planning") => "planning it".to_owned(),
                    None => "preparing it".to_owned(),
                }),
                // How far its machine says it is (cl-1123), else what its downloads there come to.
                done: run.readiness.as_ref().filter(|ready| ready.stage == "downloading").map_or_else(|| downloads.iter().map(|op| op.bytes_done).sum(), |ready| ready.done),
                total: run.readiness.as_ref().filter(|ready| ready.stage == "downloading").map_or_else(|| downloads.iter().map(|op| op.bytes_total).sum(), |ready| ready.total),
                guess: false,
            })
        };
        {
            let planned = lock(&self.planned);
            for listed in planned.get(machine).into_iter().flat_map(|lists| lists.values().flatten()) {
                let id = format!("{UPCOMING}{}", listed.item.key);
                if let Some(row) = row_of(&id, &listed.function, vec![listed.asset.clone()]) {
                    listed.project.jobs.upcoming(&id, &listed.item.key, row);
                }
            }
        }
        let guessing: Vec<(String, Arc<Project>)> = {
            let guessed = lock(&self.guessed);
            let on = |guesses: &&Vec<Guess>| guesses.iter().any(|guess| guess.machine == machine);
            guessed.iter().filter(|(_, guesses)| on(guesses)).filter_map(|(folder, guesses)| Some((folder.clone(), guesses.first()?.project.upgrade()?))).collect()
        };
        for (folder, project) in guessing {
            let mut lost = false;
            for (id, _, function, names) in self.rows(&folder).into_iter().filter(|(_, on, ..)| on == machine) {
                let mut row = row_of(&id, &function, names);
                match frame.ahead.iter().find(|run| run.id == id) {
                    // Its machine lost what it made ready, and may fetch it again now: listed under a new key, it is started anew.
                    Some(run) if run.state == "evicted" && run.waiting.is_empty() && run.reason.is_none() => lost |= self.rekey(machine, &id),
                    // It failed (or failed for room, which there is now): tried again as any request is, else it says why it stays failed.
                    Some(run) if run.reason.is_some() && (run.state == "failed" || (run.state == "evicted" && run.waiting.is_empty())) => {
                        let reason = run.reason.as_ref().expect("a failed try says why");
                        let tried = self.tried(machines, machine, &id, reason, &folder, &project);
                        if let Some(row) = &mut row {
                            row.stage = None;
                            (row.waiting, row.held_back) = match tried {
                                Ok(again) => (Some(again), None),
                                Err(stays) => (None, Some(stays)),
                            };
                        }
                    }
                    Some(run) if run.state == "succeeded" => drop(lock(&self.tries).remove(&(machine.to_owned(), made_of(&id)))),
                    _ => {}
                }
                if let Some(row) = row {
                    project.jobs.guessed(&id, Row { guess: true, ..row });
                }
            }
            if lost {
                let now: HashSet<String> = self.rows(&folder).into_iter().map(|(id, ..)| id).collect();
                project.jobs.guesses_kept(&now);
                self.rekeyed.store(true, Ordering::Release);
            }
        }
    }

    /// Guess `id` on `machine` failed, as `reason` says (cl-1104: a failed guess stayed failed). One the next try may not repeat
    /// (`transient`) is tried again under a new key once its pause passes, said with its attempt (`<why>; attempt 2/5 in 6 s`); one
    /// that may, or whose tries are spent, stays failed until a new guess, said in a line. The pause is the one clock: nothing polls.
    fn tried(&self, machines: &Arc<Machines>, machine: &str, id: &str, reason: &v1::Reason, folder: &str, project: &Arc<Project>) -> Result<String, String> {
        let mut tries = lock(&self.tries);
        let tried = tries.entry((machine.to_owned(), made_of(id))).or_insert_with(|| Tries { backoff: tensorfs::fetch::Backoff::background(), run: String::new(), said: Err(String::new()) });
        // Each Status of the same failed run says it again.
        if tried.run == id {
            return tried.said.clone();
        }
        tried.run = id.to_owned();
        let why = line(&reason.message);
        tried.said = match transient(&reason.code) {
            false => Err(why),
            true => match tried.backoff.again(&why, false, None) {
                None => Err(tried.backoff.spent(&why)),
                Some((pause, said)) => {
                    let (held, machine, id, folder, project) = (machines.clone(), machine.to_owned(), id.to_owned(), folder.to_owned(), project.clone());
                    machines.clone().spawn(async move {
                        tokio::time::sleep(pause).await;
                        let lists = &held.lists;
                        if lists.rekey(&machine, &id) {
                            let now: HashSet<String> = lists.rows(&folder).into_iter().map(|(id, ..)| id).collect();
                            project.jobs.guesses_kept(&now);
                            lists.send(&held);
                        }
                    });
                    Ok(said)
                }
            },
        };
        tried.said.clone()
    }

    /// The prepare item `machine`'s list names `id` takes a new key at its next listing. Whether it had that one.
    fn rekey(&self, machine: &str, id: &str) -> bool {
        let key = id.trim_start_matches(PREPARE);
        let mut keys = lock(&self.keys);
        let before = keys.len();
        keys.retain(|(on, _), held| on != machine || held != key);
        keys.len() != before
    }

    /// What of `machine`'s Status could change where a render goes (cl-1104, cl-1123): the runs in its line (each where it stands),
    /// the update it may wait on, its phase and its GPUs out of service; and how long the weights its line waits for take there, as
    /// a quote times them (`api::estimate::fetch_ms`). `load_moved` moves when one of the first changed, or that time by the move
    /// threshold (`plan::STAY_MS`), and each open project's guesses are placed again. An install's or a model's download comes and goes in the line with each download, and
    /// its bytes tick down: neither moves it (44068453992: 26 of 30 rounds came of them, every 1–2 s).
    fn weigh(&self, machine: &str, frame: &v1::StatusFrame) {
        use std::hash::{Hash as _, Hasher as _};
        let mut loads = lock(&self.loads);
        let was = loads.get(machine).copied();
        let theirs = |root: &&v1::Queued| !root.run.starts_with(PREPARE) && !root.run.starts_with(UPCOMING);
        // A stream sends its queue only when it changed: absent, as its last frame said.
        let (line, runs, waits_ms) = match &frame.queue {
            Some(queue) => {
                let mut hasher = std::collections::hash_map::DefaultHasher::new();
                // A run of a function, or one on GPUs; not an install or a model's download, which names no function and holds none.
                let line: Vec<&v1::Queued> =
                    queue.iter().filter(theirs).filter(|root| !root.function.is_empty() || !root.widths.is_empty() || root.width > 0).collect();
                for root in &line {
                    (&root.run, &root.function, root.running, root.width, root.gpu_waits, root.started_at_unix_ms).hash(&mut hasher);
                }
                let left = queue.iter().filter(theirs).map(|root| api::estimate::Fetch::of(root.bytes_left, root.drive_left)).sum();
                let waits_ms = match frame.link_bytes_per_s > 0.0 {
                    true => api::estimate::fetch_ms(left, frame.link_bytes_per_s / 1e3, frame.drive_bytes_per_s.unwrap_or(0.0) / 1e3) as i64,
                    false => 0,
                };
                (hasher.finish(), line.len(), waits_ms)
            }
            None => was.map_or((0, 0, 0), |load| (load.line, load.runs, load.waits_ms)),
        };
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        let update = frame.update.as_ref().map(|update| update.state.as_str());
        let lost: Vec<_> = frame.gpus.iter().map(|gpu| &gpu.out_of_service).collect();
        (&frame.node.phase, update, lost).hash(&mut hasher);
        let state = hasher.finish();
        let moved = match was {
            None => None,
            Some(was) if was.line != line => Some(Moved::Line(runs.cmp(&was.runs))),
            Some(was) if was.state != state => Some(Moved::State),
            Some(was) if (waits_ms - was.waits_ms).abs() >= crate::plan::STAY_MS => Some(Moved::Waits(waits_ms - was.waits_ms)),
            Some(_) => return,
        };
        // The time its line waits stands as last weighed until it moves by the threshold, so a slow drift moves it once.
        loads.insert(machine.to_owned(), Load { line, runs, state, waits_ms });
        drop(loads);
        if let Some(moved) = moved {
            let count = self.load_moved.fetch_add(1, Ordering::AcqRel) + 1;
            let mut moves = lock(&self.moves);
            moves.push_back((count, machine.to_owned(), moved));
            while moves.len() > MOVES {
                moves.pop_front();
            }
            tracing::info!(target: TARGET, "{machine}'s load moved: {}", moved.said());
        }
    }

    /// Of the machines' loads that moved since `load_moved` was `since`, one that could change where a guess of `project` goes, said:
    /// its machine got later while another could finish it clearly sooner; or another got sooner by enough to (its GPU wait gone,
    /// for one with fewer runs in its line; its weights' wait, by how much it fell). Its phase, update or GPUs moving always could.
    pub(crate) fn could_move(&self, project: &str, since: u64, now: i64) -> Option<String> {
        #[derive(Default)]
        struct Since {
            fewer: bool,
            later: bool,
            state: bool,
            waits_ms: i64,
        }
        let mut by_machine: HashMap<String, Since> = HashMap::new();
        {
            let moves = lock(&self.moves);
            if moves.front().is_some_and(|(count, ..)| *count > since + 1) {
                return Some("more machines' loads moved than are kept".to_owned());
            }
            for (_, machine, moved) in moves.iter().filter(|(count, ..)| *count > since) {
                let at = by_machine.entry(machine.clone()).or_default();
                match moved {
                    Moved::Line(std::cmp::Ordering::Less) => at.fewer = true,
                    Moved::Line(_) => at.later = true,
                    Moved::State => at.state = true,
                    Moved::Waits(by) => at.waits_ms += by,
                }
            }
        }
        let sooner = crate::plan::finishes_clearly_sooner;
        let by = |at: Option<i64>, ms: Option<i64>| Some(at? + ms?);
        let guessed = lock(&self.guessed);
        let guesses = guessed.get(project).map(Vec::as_slice).unwrap_or_default();
        for (machine, moved) in by_machine {
            let could = moved.state
                || guesses.iter().any(|guess| {
                    let placed = &guess.placed;
                    match guess.machine == machine {
                        true => {
                            (moved.later && !placed.others.is_empty())
                                || (moved.waits_ms > 0 && placed.others.values().any(|(other, _)| sooner(*other, by(placed.finish_ms, Some(moved.waits_ms)), now)))
                        }
                        false => placed.others.get(&machine).is_some_and(|(finish, gpu_wait)| {
                            (moved.fewer && sooner(by(*finish, gpu_wait.map(|wait| -wait)), placed.finish_ms, now))
                                || (moved.waits_ms < 0 && sooner(by(*finish, Some(moved.waits_ms)), placed.finish_ms, now))
                        }),
                    }
                });
            if could {
                let what = [(moved.state, "its phase, update or GPUs"), (moved.fewer, "fewer runs in its line"), (moved.later, "more runs in its line")];
                let mut said: Vec<String> = what.iter().filter(|(held, _)| *held).map(|(_, what)| (*what).to_owned()).collect();
                if moved.waits_ms != 0 {
                    said.push(format!("its weights' wait by {} s", moved.waits_ms / 1000));
                }
                return Some(format!("{machine}: {}", said.join(", ")));
            }
        }
        None
    }
}

/// What of a machine's Status could change where a render goes (`Lists::weigh`): its line's runs (and how many), its phase, update
/// and GPUs, and its weights' wait as last moved.
#[derive(Clone, Copy)]
struct Load {
    line: u64,
    runs: usize,
    state: u64,
    waits_ms: i64,
}

/// The most moves of machines' loads kept (`Lists::could_move`).
const MOVES: usize = 4096;

/// What of a machine's load moved (`Lists::weigh`).
#[derive(Clone, Copy)]
enum Moved {
    /// The runs in its line changed: fewer of them, more, or as many.
    Line(std::cmp::Ordering),
    /// Its phase, update or GPUs out of service.
    State,
    /// The time the weights its line waits for take, by this much (ms).
    Waits(i64),
}

impl Moved {
    fn said(self) -> String {
        match self {
            Self::Line(std::cmp::Ordering::Less) => "fewer runs in its line".to_owned(),
            Self::Line(std::cmp::Ordering::Greater) => "more runs in its line".to_owned(),
            Self::Line(std::cmp::Ordering::Equal) => "the runs in its line moved".to_owned(),
            Self::State => "its phase, update or GPUs changed".to_owned(),
            Self::Waits(by) => format!("its weights' wait moved {} s", by / 1000),
        }
    }
}

/// What a prepare item's run `id` makes ready (`identity`), as its key begins.
fn made_of(id: &str) -> String {
    id.trim_start_matches(PREPARE).split('.').next().unwrap_or_default().to_owned()
}

/// A guess's failure the next try may not repeat (retry-standard-api-practice): the network, a Hub or an index not answering, a
/// download cut short, no room on the disk yet (its machine says when there is: `engine::ahead::standing`), its preparation cut by
/// a restart. Any other is the request's or the package's, and stays.
fn transient(code: &str) -> bool {
    matches!(code, "hub_unreachable" | "model_fetch_failed" | "model_download_failed" | "package_file_download_failed" | "machine_disk_full" | "preparation_interrupted")
}

/// A failure's words in one line, at most a short sentence's length (concise-errors).
fn line(message: &str) -> String {
    let said = message.split_whitespace().collect::<Vec<_>>().join(" ");
    match said.char_indices().nth(240) {
        Some((at, _)) => format!("{}…", &said[..at]),
        None => said,
    }
}

/// Whether a callable's declared model slot is a primary model weight (as opposed to an
/// auxiliary LoRA, text encoder, VAE, prompt enhancer, or upscaler).
fn is_primary_model_slot(slot: &api::interface::Slot) -> bool {
    let name = if !slot.param.is_empty() {
        slot.param.as_str()
    } else {
        slot.path.rsplit('.').next().unwrap_or(slot.path.as_str())
    };
    matches!(name, "model" | "base_model" | "full")
}

/// Format a Hugging Face / Hub repository name segment into readable words, preserving ML acronyms
/// (`MiniMax`, `LoRA`, `VAE`, `VL`, `VLM`, `PE`, `H3`, `32B`, etc.).
fn format_repo_label(repo_name: &str, trim_tuning_suffix: bool) -> String {
    let raw_parts: Vec<&str> = repo_name.split(['-', '_']).filter(|p| !p.is_empty()).collect();
    let trimmed_parts: Vec<&str> = if trim_tuning_suffix && raw_parts.len() > 3 {
        let mut kept: Vec<&str> = raw_parts
            .iter()
            .copied()
            .filter(|part| {
                !matches!(
                    part.to_ascii_lowercase().as_str(),
                    "instruct" | "ultra" | "uncensored" | "heretic" | "abliterated" | "native" | "mtp" | "preserved"
                )
            })
            .collect();
        if kept.is_empty() {
            kept = raw_parts;
        }
        kept
    } else {
        raw_parts
    };
    trimmed_parts
        .into_iter()
        .map(|part| {
            let lower = part.to_ascii_lowercase();
            match lower.as_str() {
                "minimax" => "MiniMax".to_owned(),
                "qwen4" => "Qwen 4".to_owned(),
                "qwen3.5" => "Qwen 3.5".to_owned(),
                "qwen3" => "Qwen3".to_owned(),
                "ltx" => "LTX".to_owned(),
                "vl" => "VL".to_owned(),
                "vlm" => "VLM".to_owned(),
                "vae" => "VAE".to_owned(),
                "llm" => "LLM".to_owned(),
                "lora" => "LoRA".to_owned(),
                "pe" => "PE".to_owned(),
                "t2i" => "T2I".to_owned(),
                "i2i" => "I2I".to_owned(),
                "t2v" => "T2V".to_owned(),
                "i2v" => "I2V".to_owned(),
                "vfx" => "VFX".to_owned(),
                "sdxl" => "SDXL".to_owned(),
                "rmbg" => "RMBG".to_owned(),
                "vsr" => "VSR".to_owned(),
                "seedvr2" => "SeedVR2".to_owned(),
                "birefnet" => "BiRefNet".to_owned(),
                "controlnet" => "ControlNet".to_owned(),
                _ => {
                    let bytes = part.as_bytes();
                    let is_size = bytes.len() >= 2
                        && bytes[..bytes.len() - 1].iter().all(u8::is_ascii_digit)
                        && matches!(bytes[bytes.len() - 1], b'b' | b'B' | b'k' | b'K');
                    let is_code = (bytes.len() == 2 || bytes.len() == 3)
                        && bytes[0].is_ascii_alphabetic()
                        && bytes[1].is_ascii_digit()
                        && bytes[1..].iter().all(|b| b.is_ascii_alphanumeric());
                    if is_size || is_code {
                        part.to_ascii_uppercase()
                    } else {
                        let mut chars = part.chars();
                        match chars.next() {
                            Some(first) => format!("{}{}", first.to_uppercase(), chars.as_str()),
                            None => String::new(),
                        }
                    }
                }
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Appends a clear component role when a download operation targets a single auxiliary component
/// (e.g. `vae_encoder` on `minimaxai/minimax-h3-image`), so it is never confused with the main
/// model checkpoint (Owner decision 2026-12-18).
fn disambiguate_component_label(label: String, components: &[String]) -> String {
    if components.len() != 1 || label.is_empty() {
        return label;
    }
    let lower = label.to_ascii_lowercase();
    let suffix = match components[0].as_str() {
        "vae_encoder" if !lower.contains("vae") => Some(" (VAE Encoder)"),
        "vae_decoder" if !lower.contains("vae") => Some(" (VAE Decoder)"),
        "vae" if !lower.contains("vae") => Some(" (VAE)"),
        "audio_vae" if !lower.contains("vae") => Some(" (Audio VAE)"),
        "text_encoder" | "text_encoder_2" if !lower.contains("text encoder") => Some(" (Text Encoder)"),
        "upscaler" if !lower.contains("upscaler") => Some(" (Upscaler)"),
        "fl2va_turbo" | "ref2va_turbo" | "fl2va_regenerate" if !lower.contains("lora") => Some(" LoRA"),
        _ => None,
    };
    match suffix {
        Some(tag) => format!("{label}{tag}"),
        None => label,
    }
}

/// Human-readable name for a predicted preload (`Readied::label`), derived from package manifest
/// metadata when the preload matches a built-in package's primary default model (or has no model
/// ref), and disambiguated for auxiliary LoRAs, text encoders, VAEs, prompt enhancers, and
/// upscalers so distinct downloads never collapse to the same label (Owner decision 2026-12-18).
pub(crate) fn human_preload_label(package: &str, model: &str) -> String {
    let pkg_base = package.trim().split('@').next().unwrap_or("");
    let pkg = pkg_base.strip_prefix("_/").unwrap_or(pkg_base);
    let repo_raw = model.trim().strip_prefix("hf://").unwrap_or(model.trim());
    let repo_no_ver = repo_raw.split('@').next().unwrap_or(repo_raw);
    let repo_name = repo_no_ver
        .split_once('/')
        .map(|(_, rest)| rest.split('/').next().unwrap_or(rest))
        .unwrap_or(repo_no_ver);
    let mut matched_aux: Option<(String, String)> = None;
    if !repo_no_ver.is_empty() {
        let find_slot = |builtin: &api::builtins::BuiltinPackage| -> Option<(bool, String, String)> {
            let mut aux: Option<(String, String)> = None;
            for callable in &builtin.interface().callables {
                for slot in &callable.models {
                    let matches = slot
                        .default
                        .as_deref()
                        .and_then(|d| d.split('@').next())
                        .is_some_and(|d| d.eq_ignore_ascii_case(repo_no_ver));
                    if !matches {
                        continue;
                    }
                    if is_primary_model_slot(slot) {
                        return Some((true, String::new(), String::new()));
                    }
                    if aux.is_none() {
                        let param = if !slot.param.is_empty() {
                            slot.param.clone()
                        } else {
                            slot.path.rsplit('.').next().unwrap_or("").to_owned()
                        };
                        aux = Some((param, slot.class.clone()));
                    }
                }
            }
            aux.map(|(param, class)| (false, param, class))
        };
        if let Some(builtin) = api::builtins::find(pkg)
            && let Some((primary, param, class)) = find_slot(builtin)
        {
            if primary {
                return builtin.title();
            }
            matched_aux = Some((param, class));
        }
        if matched_aux.is_none() && pkg.is_empty() {
            for builtin in api::builtins::all() {
                if let Some((primary, param, class)) = find_slot(builtin) {
                    if primary {
                        return builtin.title();
                    }
                    if matched_aux.is_none() {
                        matched_aux = Some((param, class));
                    }
                }
            }
        }
    }
    if !repo_name.is_empty() {
        let is_text_encoder = matched_aux.as_ref().is_some_and(|(param, class)| {
            param.contains("text_encoder") || class.to_ascii_lowercase().contains("textencoder")
        });
        let formatted = format_repo_label(repo_name, is_text_encoder);
        if !formatted.is_empty() {
            if let Some((param, class)) = matched_aux {
                let lower = formatted.to_ascii_lowercase();
                let class_lower = class.to_ascii_lowercase();
                if (param.contains("lora") || class_lower.contains("lora")) && !lower.contains("lora") {
                    return format!("{formatted} LoRA");
                }
                if is_text_encoder && !lower.contains("text encoder") {
                    return format!("{formatted} (Text Encoder)");
                }
                if (param.contains("upsampler") || param.contains("expander"))
                    && !lower.contains("pe")
                    && !lower.contains("upsampler")
                    && !lower.contains("enhancer")
                {
                    return format!("{formatted} (Upsampler)");
                }
                if param == "vae_encoder" && !lower.contains("vae") {
                    return format!("{formatted} (VAE Encoder)");
                }
                if param == "vae" && !lower.contains("vae") {
                    return format!("{formatted} (VAE)");
                }
                if param.contains("upscaler") && !lower.contains("upscaler") {
                    return format!("{formatted} (Upscaler)");
                }
            }
            return formatted;
        }
    }
    if let Some(builtin) = api::builtins::find(pkg) {
        return builtin.title();
    }
    pkg.strip_prefix("local/").unwrap_or(pkg).to_owned()
}

/// Minimum per-GPU VRAM required to auto-prefetch the default Qwen4 universal prompt rewriter
/// in the background on a ready remote GPU rental (`>= 24 GiB`).
pub(crate) const QWEN4_PREFETCH_MIN_VRAM_BYTES: u64 = 24 * 1024 * 1024 * 1024;

/// Whether a remote rental machine's latest status frame qualifies for low-priority background
/// prefetch of the default `qwen4` universal prompt-rewriter checkpoint.
pub(crate) fn eligible_for_qwen4_prefetch(is_rental: bool, frame: &v1::StatusFrame) -> bool {
    if !is_rental
        || frame.broken.is_some()
        || frame.booting.is_some()
        || frame.node.phase != v1::NodePhase::Ready
        || frame.node.mode.eq_ignore_ascii_case("shared")
    {
        return false;
    }
    if frame.disk.as_ref().map_or(u64::MAX, v1::Disk::room) == 0 {
        return false;
    }
    let (serving, _) = frame_serving_and_busy(frame);
    if serving == 0 {
        return false;
    }
    frame.gpus.iter().any(|gpu| {
        if !gpu.out_of_service.is_empty() {
            return false;
        }
        let effective = if gpu.memory_limit_bytes > 0 {
            gpu.memory_limit_bytes.min(gpu.memory_bytes)
        } else {
            gpu.memory_bytes
        };
        effective >= QWEN4_PREFETCH_MIN_VRAM_BYTES
    })
}

/// Builds the low-priority `PUT /v1/prepare` item for `qwen4/ask`, sourcing both package metadata
/// and the default checkpoint ref directly from the embedded `qwen4` built-in manifest.
pub(crate) fn default_qwen4_prepare_item() -> Option<v1::Predicted> {
    let builtin = api::builtins::find("qwen4")?;
    let checkpoint = crate::vlm::default_qwen4_checkpoint();
    let (model, release) = checkpoint.split_once('@').unwrap_or((checkpoint, ""));
    Some(v1::Predicted {
        key: String::new(),
        spec: v1::RunSpec {
            kind: v1::RunKind::Call,
            source: Some(v1::Source::Release(v1::Release {
                package: builtin.package.to_owned(),
                release: builtin.release.to_owned(),
                ..Default::default()
            })),
            entrypoint: "ask".to_owned(),
            models: vec![v1::ModelChoice {
                parameter: "ask.models.model".to_owned(),
                model: model.to_owned(),
                release: release.to_owned(),
                ..Default::default()
            }],
            ..Default::default()
        },
        interface: None,
    })
}

/// Maximum number of idle peer machines that receive speculative walk-demand prefetch for a single
/// model/request identity so queuing jobs on one pod never broadcasts giant downloads everywhere.
const MAX_DEMAND_PEERS_PER_ITEM: usize = 1;

struct DemandMachine<'a> {
    name: &'a str,
    frame: &'a v1::StatusFrame,
    live: bool,
    upcoming_empty: bool,
    has_explicit_prepare: bool,
    sealed: Option<&'a str>,
}

struct DemandSource<'a> {
    planned_on: &'a str,
    folder: &'a str,
    asset: &'a str,
    encrypted: bool,
    hub: &'a str,
    item: &'a v1::Predicted,
    fits: &'a [String],
}

fn frame_serving_and_busy(frame: &v1::StatusFrame) -> (u32, u32) {
    let serving = if frame.serving_gpus > 0 {
        frame.serving_gpus
    } else if !frame.gpus.is_empty() && frame.gpus.iter().all(|g| !g.out_of_service.is_empty()) {
        0
    } else {
        frame.gpus.iter().filter(|g| g.out_of_service.is_empty()).count() as u32
    };
    let busy = frame
        .queue
        .as_deref()
        .unwrap_or_default()
        .iter()
        .map(|root| {
            if root.width > 0 {
                root.width
            } else {
                root.widths.first().copied().unwrap_or(0)
            }
        })
        .fold(0u32, u32::saturating_add);
    (serving, busy)
}

/// Coordinates walk-demand prefetch across all candidate machines in one pass:
/// - Never broadcasts giant model downloads to every idle machine (`MAX_DEMAND_PEERS_PER_ITEM = 1`).
/// - Only prefetches on an idle remote peer when a planned model has excess backlog beyond what its
///   planned machine(s) can absorb (`busy_gpus + planned_count > serving_gpus`).
/// - Never assigns remote walk-demand to `local`.
/// - Uses `serving_gpus`-aware free GPU capacity (a 2x H100 with 1 busy GPU still has 1 free GPU)
///   and excludes broken, booting, VRAM-capped, `serving_gpus == 0`, or zero-disk-room machines.
/// - Withholds encrypted-project demand from machines `sealed` marks untrusted (`Calcifer::sealed_from`).
fn plan_demand(
    planned: &HashMap<String, HashMap<String, Vec<Listed>>>,
    names: &[String],
    frames: &HashMap<String, v1::StatusFrame>,
    guessed: &[Guess],
    pinned: &[((String, String), Pinned)],
    machines: &Machines,
) -> (HashMap<String, Vec<(String, v1::Predicted)>>, Vec<(String, String, String, String)>) {
    let sealed_by_name: HashMap<&str, String> = names
        .iter()
        .filter(|name| planned.get(name.as_str()).is_none_or(|lists| lists.values().all(Vec::is_empty)))
        .filter_map(|name| Some((name.as_str(), machines.calcifer.sealed_from(name)?)))
        .collect();
    let demand_machines: Vec<DemandMachine<'_>> = names
        .iter()
        .filter_map(|name| {
            let frame = frames.get(name)?;
            let upcoming_empty = planned.get(name.as_str()).is_none_or(|lists| lists.values().all(Vec::is_empty));
            let has_explicit_prepare = guessed.iter().any(|g| g.machine == *name)
                || pinned.iter().any(|((machine, _), _)| machine == name);
            let live = machines.live_frame(name).is_some()
                && machines.gone(name).is_none()
                && !machines.lists.is_prewarm_paused(name);
            Some(DemandMachine {
                name: name.as_str(),
                frame,
                live,
                upcoming_empty,
                has_explicit_prepare,
                sealed: sealed_by_name.get(name.as_str()).map(String::as_str),
            })
        })
        .collect();
    let sources: Vec<DemandSource<'_>> = planned
        .iter()
        .flat_map(|(planned_on, lists)| {
            lists.iter().flat_map(move |(folder, items)| {
                items.iter().map(move |listed| DemandSource {
                    planned_on: planned_on.as_str(),
                    folder: folder.as_str(),
                    asset: listed.asset.as_str(),
                    encrypted: crate::project::vault::encrypted_within(listed.project.folder_root()),
                    hub: listed.hub.as_str(),
                    item: &listed.item,
                    fits: &listed.fits,
                })
            })
        })
        .collect();
    select_demand(&demand_machines, &sources)
}

fn select_demand(
    machines: &[DemandMachine<'_>],
    sources: &[DemandSource<'_>],
) -> (HashMap<String, Vec<(String, v1::Predicted)>>, Vec<(String, String, String, String)>) {
    let mut capacity: HashMap<&str, (u32, u32)> = HashMap::new();
    struct EligiblePeer<'a> {
        name: &'a str,
        has_explicit_prepare: bool,
        sealed: Option<&'a str>,
        free_gpus: u32,
        load_per_gpu_milli: u64,
        disk_room: u64,
    }
    let mut eligible_peers: Vec<EligiblePeer<'_>> = vec![];
    for machine in machines {
        let (serving, busy) = frame_serving_and_busy(machine.frame);
        capacity.insert(machine.name, (serving, busy));
        if !machine.live || machine.name == "local" || !machine.upcoming_empty {
            continue;
        }
        let healthy = machine.frame.broken.is_none()
            && machine.frame.booting.is_none()
            && matches!(machine.frame.node.phase, v1::NodePhase::Unknown | v1::NodePhase::Ready)
            && !machine.frame.node.mode.eq_ignore_ascii_case("shared")
            && !machine.frame.gpus.iter().any(|g| g.memory_limit_bytes > 0);
        if !healthy || serving == 0 || busy >= serving {
            continue;
        }
        let disk_room = machine.frame.disk.as_ref().map_or(u64::MAX, v1::Disk::room);
        if disk_room == 0 {
            continue;
        }
        eligible_peers.push(EligiblePeer {
            name: machine.name,
            has_explicit_prepare: machine.has_explicit_prepare,
            sealed: machine.sealed,
            free_gpus: serving.saturating_sub(busy),
            load_per_gpu_milli: u64::from(busy).saturating_mul(1000) / u64::from(serving.max(1)),
            disk_room,
        });
    }
    if eligible_peers.is_empty() {
        return (HashMap::new(), vec![]);
    }

    struct Group<'s, 'd> {
        key: String,
        hub: &'d str,
        item: &'d v1::Predicted,
        per_machine: HashMap<&'d str, u32>,
        entries: Vec<&'s DemandSource<'d>>,
    }
    let mut groups: Vec<Group<'_, '_>> = vec![];
    for src in sources.iter().filter(|src| matches!(src.item.spec.source, Some(v1::Source::Release(_)))) {
        let key = identity(src.item);
        match groups.iter_mut().find(|g| g.key == key) {
            Some(group) => {
                *group.per_machine.entry(src.planned_on).or_insert(0) += 1;
                group.entries.push(src);
            }
            None => {
                let mut per_machine = HashMap::new();
                per_machine.insert(src.planned_on, 1);
                groups.push(Group {
                    key,
                    hub: src.hub,
                    item: src.item,
                    per_machine,
                    entries: vec![src],
                });
            }
        }
    }

    let mut ranked_groups: Vec<(u32, usize, Group<'_, '_>)> = groups
        .into_iter()
        .filter_map(|group| {
            let mut excess: u32 = 0;
            for (&planned_on, &planned_count) in &group.per_machine {
                let (serving, busy) = capacity.get(planned_on).copied().unwrap_or((1, 0));
                let total_here = busy.saturating_add(planned_count);
                excess = excess.saturating_add(total_here.saturating_sub(serving.max(1)));
            }
            (excess > 0).then(|| {
                let total = group.entries.len();
                (excess, total, group)
            })
        })
        .collect();
    ranked_groups.sort_by(|a, b| {
        std::cmp::Reverse(a.0)
            .cmp(&std::cmp::Reverse(b.0))
            .then_with(|| std::cmp::Reverse(a.1).cmp(&std::cmp::Reverse(b.1)))
            .then_with(|| a.2.key.cmp(&b.2.key))
    });

    let mut assignments: HashMap<String, Vec<(String, v1::Predicted)>> = HashMap::new();
    let mut assigned_counts: HashMap<&str, usize> = HashMap::new();
    let mut withheld_notes: Vec<(String, String, String, String)> = vec![];

    for (_excess, _total, group) in ranked_groups {
        let mut chosen_for_group = 0usize;
        let mut candidates: Vec<&EligiblePeer<'_>> = vec![];
        for peer in &eligible_peers {
            let mut allowed = false;
            for src in &group.entries {
                if src.planned_on == peer.name || !src.fits.iter().any(|fit| fit == peer.name) {
                    continue;
                }
                if let Some(why) = peer.sealed.filter(|_| src.encrypted) {
                    withheld_notes.push((src.folder.to_owned(), src.asset.to_owned(), peer.name.to_owned(), why.to_owned()));
                    continue;
                }
                allowed = true;
            }
            if allowed {
                candidates.push(peer);
            }
        }
        candidates.sort_by_key(|peer| {
            (
                assigned_counts.get(peer.name).copied().unwrap_or(0),
                peer.has_explicit_prepare,
                peer.load_per_gpu_milli,
                std::cmp::Reverse(peer.free_gpus),
                std::cmp::Reverse(peer.disk_room),
                peer.name,
            )
        });
        for peer in candidates {
            if chosen_for_group >= MAX_DEMAND_PEERS_PER_ITEM {
                break;
            }
            assignments
                .entry(peer.name.to_owned())
                .or_default()
                .push((group.hub.to_owned(), group.item.clone()));
            *assigned_counts.entry(peer.name).or_insert(0) += 1;
            chosen_for_group += 1;
        }
    }

    (assignments, withheld_notes)
}

/// Why each encrypted project's waiting job isn't prepared on a machine, by its folder, box and machine: said once until it changes.
static WITHHELD: LazyLock<Mutex<HashMap<(String, String, String), String>>> = LazyLock::new(Mutex::default);

/// Box `asset` of `folder` isn't prepared on `machine` for `why`: said in its project's own log (`say`) when that's new.
fn withheld(folder: &str, asset: &str, machine: &str, why: &str) {
    let at = (folder.to_owned(), asset.to_owned(), machine.to_owned());
    if lock(&WITHHELD).get(&at).is_some_and(|said| said == why) {
        return;
    }
    say(folder, || format!("{folder}: {asset} isn't prepared on {machine} while it waits elsewhere: nothing of this encrypted project goes ahead: {why}"));
    lock(&WITHHELD).insert(at, why.to_owned());
}

/// Sends `machine` its lists, each item under the access its Hub gives that machine.
/// None: that list is as it was last sent.
async fn put(
    machines: &Arc<Machines>,
    machine: &str,
    hubs: Vec<String>,
    upcoming: Option<Vec<(String, v1::Predicted)>>,
    prepare: Option<Vec<(String, v1::Predicted)>>,
) -> Result<(), String> {
    let began = std::time::Instant::now();
    let (_, link) = machines.linked(machine).map_err(|e| e.into_message())?;
    let mut access: HashMap<String, (Option<v1::HubAccess>, Option<String>)> = HashMap::new();
    for hub in hubs {
        if access.contains_key(&hub) {
            continue;
        }
        let specs: Vec<v1::RunSpec> = (upcoming.iter().flatten().chain(prepare.iter().flatten()))
            .filter(|(held, _)| *held == hub)
            .map(|(_, item)| item.spec.clone())
            .collect();
        access.insert(hub.clone(), (machines.list_access(&hub, machine, &specs).await?, machines.list_owner(&hub).await));
    }
    // Each item with what its run's send gives a run (`finish_spec`): its Hub access, and for local code the account it names.
    let with = |(hub, item): (String, v1::Predicted)| {
        let (hub, owner) = access.get(&hub).cloned().unwrap_or_default();
        let local = matches!(item.spec.source, Some(v1::Source::Local(_))) && item.spec.owner.is_empty();
        let owner = match (local, owner) {
            (true, Some(owner)) => owner,
            _ => item.spec.owner.clone(),
        };
        v1::Predicted { spec: v1::RunSpec { hub, owner, ..item.spec }, ..item }
    };
    let accessed = began.elapsed().as_millis();
    // Each is taken at once and admitted behind the answer: one refused says so in its readiness (cl-1123).
    if let Some(upcoming) = upcoming {
        link.upcoming(&v1::Upcoming { jobs: upcoming.into_iter().map(with).collect() }).await.map_err(|e| e.to_string())?;
    }
    if let Some(prepare) = prepare {
        link.prepare(&v1::Prepare { items: prepare.into_iter().map(with).collect() }).await.map_err(|e| e.to_string())?;
    }
    tracing::info!(target: TARGET, "lists put on {machine} in {} ms ({accessed} ms for their access)", began.elapsed().as_millis());
    Ok(())
}

#[cfg(test)]
mod demand_tests {
    use super::*;

    fn ready_frame(gpus: u32, running_widths: &[u32]) -> v1::StatusFrame {
        let gpu_list: Vec<v1::Gpu> = (0..gpus)
            .map(|index| v1::Gpu {
                index,
                name: "NVIDIA H100".into(),
                memory_bytes: 80 << 30,
                ..Default::default()
            })
            .collect();
        let queue: Vec<v1::Queued> = running_widths
            .iter()
            .map(|&width| v1::Queued {
                running: true,
                width,
                widths: vec![width],
                ..Default::default()
            })
            .collect();
        v1::StatusFrame {
            node: v1::NodeStatus { phase: v1::NodePhase::Ready, ..Default::default() },
            gpus: gpu_list,
            serving_gpus: gpus,
            queue: Some(queue),
            ..Default::default()
        }
    }

    fn release_item(package: &str, entrypoint: &str) -> v1::Predicted {
        v1::Predicted {
            key: String::new(),
            spec: v1::RunSpec {
                source: Some(v1::Source::Release(v1::Release {
                    package: package.into(),
                    release: "1.0.0".into(),
                    ..Default::default()
                })),
                entrypoint: entrypoint.into(),
                ..Default::default()
            },
            interface: None,
        }
    }

    #[test]
    fn single_planned_job_on_idle_machine_triggers_zero_peer_downloads() {
        let keena = ready_frame(1, &[]);
        let zodd = ready_frame(2, &[]);
        let gremmy = ready_frame(1, &[]);
        let local = ready_frame(1, &[]);
        let machines = vec![
            DemandMachine { name: "keena", frame: &keena, live: true, upcoming_empty: false, has_explicit_prepare: false, sealed: None },
            DemandMachine { name: "zodd", frame: &zodd, live: true, upcoming_empty: true, has_explicit_prepare: false, sealed: None },
            DemandMachine { name: "gremmy", frame: &gremmy, live: true, upcoming_empty: true, has_explicit_prepare: false, sealed: None },
            DemandMachine { name: "local", frame: &local, live: true, upcoming_empty: true, has_explicit_prepare: false, sealed: None },
        ];
        let item = release_item("_/minimax-h3", "generate");
        let fits = vec!["keena".into(), "zodd".into(), "gremmy".into(), "local".into()];
        let sources = vec![DemandSource {
            planned_on: "keena",
            folder: "/proj",
            asset: "shot_1",
            encrypted: false,
            hub: "https://hub",
            item: &item,
            fits: &fits,
        }];
        let (assigned, withheld_notes) = select_demand(&machines, &sources);
        assert!(assigned.is_empty(), "1 job on 1 idle GPU needs no peer prefetch");
        assert!(withheld_notes.is_empty());
    }

    #[test]
    fn backlog_fans_out_to_at_most_one_best_remote_peer_and_never_local() {
        let keena = ready_frame(1, &[]);
        let zodd = ready_frame(2, &[]);
        let gremmy = ready_frame(1, &[]);
        let local = ready_frame(1, &[]);
        let machines = vec![
            DemandMachine { name: "keena", frame: &keena, live: true, upcoming_empty: false, has_explicit_prepare: false, sealed: None },
            DemandMachine { name: "zodd", frame: &zodd, live: true, upcoming_empty: true, has_explicit_prepare: false, sealed: None },
            DemandMachine { name: "gremmy", frame: &gremmy, live: true, upcoming_empty: true, has_explicit_prepare: false, sealed: None },
            DemandMachine { name: "local", frame: &local, live: true, upcoming_empty: true, has_explicit_prepare: false, sealed: None },
        ];
        let item = release_item("_/minimax-h3", "generate");
        let fits = vec!["keena".into(), "zodd".into(), "gremmy".into(), "local".into()];
        let sources = vec![
            DemandSource { planned_on: "keena", folder: "/proj", asset: "shot_1", encrypted: false, hub: "https://hub", item: &item, fits: &fits },
            DemandSource { planned_on: "keena", folder: "/proj", asset: "shot_2", encrypted: false, hub: "https://hub", item: &item, fits: &fits },
            DemandSource { planned_on: "keena", folder: "/proj", asset: "shot_3", encrypted: false, hub: "https://hub", item: &item, fits: &fits },
        ];
        let (assigned, _) = select_demand(&machines, &sources);
        assert_eq!(assigned.len(), 1, "must cap demand fan-out to 1 peer");
        assert!(assigned.contains_key("zodd"), "2-GPU zodd beats 1-GPU gremmy");
        assert!(!assigned.contains_key("gremmy"));
        assert!(!assigned.contains_key("local"));
    }

    #[test]
    fn multi_gpu_peer_with_free_gpu_receives_backlog_while_saturated_and_local_do_not() {
        let keena = ready_frame(1, &[1]);
        let zodd = ready_frame(2, &[1]); // 1 of 2 GPUs free
        let gremmy = ready_frame(1, &[1]); // 0 of 1 GPUs free
        let local = ready_frame(1, &[]);
        let machines = vec![
            DemandMachine { name: "keena", frame: &keena, live: true, upcoming_empty: false, has_explicit_prepare: false, sealed: None },
            DemandMachine { name: "zodd", frame: &zodd, live: true, upcoming_empty: true, has_explicit_prepare: false, sealed: None },
            DemandMachine { name: "gremmy", frame: &gremmy, live: true, upcoming_empty: true, has_explicit_prepare: false, sealed: None },
            DemandMachine { name: "local", frame: &local, live: true, upcoming_empty: true, has_explicit_prepare: false, sealed: None },
        ];
        let item = release_item("_/minimax-h3", "generate");
        let fits = vec!["keena".into(), "zodd".into(), "gremmy".into(), "local".into()];
        let sources = vec![DemandSource {
            planned_on: "keena",
            folder: "/proj",
            asset: "shot_1",
            encrypted: false,
            hub: "https://hub",
            item: &item,
            fits: &fits,
        }];
        let (assigned, _) = select_demand(&machines, &sources);
        assert_eq!(assigned.len(), 1);
        assert!(assigned.contains_key("zodd"));
        assert!(!assigned.contains_key("local"));

        // With only `local` as peer, `local` still receives nothing.
        let local_only = vec![
            DemandMachine { name: "keena", frame: &keena, live: true, upcoming_empty: false, has_explicit_prepare: false, sealed: None },
            DemandMachine { name: "local", frame: &local, live: true, upcoming_empty: true, has_explicit_prepare: false, sealed: None },
        ];
        let (assigned_local, _) = select_demand(&local_only, &sources);
        assert!(assigned_local.is_empty());
    }

    #[test]
    fn offline_peer_with_stale_frame_does_not_steal_demand_slot_from_live_peer() {
        let keena = ready_frame(1, &[1]);
        let offline_zodd = ready_frame(2, &[]);
        let live_gremmy = ready_frame(1, &[]);
        let machines = vec![
            DemandMachine { name: "keena", frame: &keena, live: true, upcoming_empty: false, has_explicit_prepare: false, sealed: None },
            DemandMachine { name: "zodd", frame: &offline_zodd, live: false, upcoming_empty: true, has_explicit_prepare: false, sealed: None },
            DemandMachine { name: "gremmy", frame: &live_gremmy, live: true, upcoming_empty: true, has_explicit_prepare: false, sealed: None },
        ];
        let item = release_item("_/minimax-h3", "generate");
        let fits = vec!["keena".into(), "zodd".into(), "gremmy".into()];
        let sources = vec![DemandSource {
            planned_on: "keena",
            folder: "/proj",
            asset: "shot_1",
            encrypted: false,
            hub: "https://hub",
            item: &item,
            fits: &fits,
        }];
        let (assigned, _) = select_demand(&machines, &sources);
        assert_eq!(assigned.len(), 1);
        assert!(assigned.contains_key("gremmy"), "live 1-GPU gremmy must get slot over offline 2-GPU zodd");
        assert!(!assigned.contains_key("zodd"));
    }

    #[test]
    fn encrypted_demand_is_withheld_from_sealed_added_peer() {
        let keena = ready_frame(1, &[1]);
        let added = ready_frame(1, &[]);
        let machines = vec![
            DemandMachine { name: "keena", frame: &keena, live: true, upcoming_empty: false, has_explicit_prepare: false, sealed: None },
            DemandMachine { name: "added-peer", frame: &added, live: true, upcoming_empty: true, has_explicit_prepare: false, sealed: Some("another computer's") },
        ];
        let item = release_item("_/minimax-h3", "generate");
        let fits = vec!["keena".into(), "added-peer".into()];
        let sources = vec![DemandSource {
            planned_on: "keena",
            folder: "/secret",
            asset: "shot_1",
            encrypted: true,
            hub: "https://hub",
            item: &item,
            fits: &fits,
        }];
        let (assigned, withheld_notes) = select_demand(&machines, &sources);
        assert!(assigned.is_empty());
        assert_eq!(withheld_notes.len(), 1);
        assert_eq!(withheld_notes[0].2, "added-peer");
    }

    #[test]
    fn qwen4_prefetch_eligibility_requires_ready_remote_rental_with_at_least_24_gib_vram() {
        let mut h100 = ready_frame(1, &[]);
        assert!(eligible_for_qwen4_prefetch(true, &h100));
        // Local or non-rental machines never receive remote-rental auto-prefetch.
        assert!(!eligible_for_qwen4_prefetch(false, &h100));

        // 24 GiB passes; 16 GiB is skipped.
        h100.gpus[0].memory_bytes = 24 << 30;
        assert!(eligible_for_qwen4_prefetch(true, &h100));
        h100.gpus[0].memory_bytes = 16 << 30;
        assert!(!eligible_for_qwen4_prefetch(true, &h100));

        // VRAM memory limit below 24 GiB suppresses prefetch even on an 80 GiB GPU.
        h100.gpus[0].memory_bytes = 80 << 30;
        h100.gpus[0].memory_limit_bytes = 16 << 30;
        assert!(!eligible_for_qwen4_prefetch(true, &h100));
        h100.gpus[0].memory_limit_bytes = 0;

        // Booting, broken, non-Ready, or out-of-service GPUs are ineligible.
        let mut booting = h100.clone();
        booting.booting = Some(v1::Booting { step: "sidecars".into(), ..Default::default() });
        assert!(!eligible_for_qwen4_prefetch(true, &booting));

        let mut not_ready = h100.clone();
        not_ready.node.phase = v1::NodePhase::Booting;
        assert!(!eligible_for_qwen4_prefetch(true, &not_ready));

        let mut broken = h100.clone();
        broken.broken = Some(v1::Broken { code: "gpus_unusable".into(), message: "broken".into() });
        assert!(!eligible_for_qwen4_prefetch(true, &broken));

        let mut oos = h100.clone();
        oos.gpus[0].out_of_service = "fault".into();
        oos.serving_gpus = 0;
        assert!(!eligible_for_qwen4_prefetch(true, &oos));

        // Rentals switched to `shared` mode (e.g. sharing a GPU with ComfyUI benchmarks) never
        // receive speculative Qwen4 auto-prefetch (`ev-025`).
        let mut shared = h100.clone();
        shared.node.mode = "shared".into();
        assert!(!eligible_for_qwen4_prefetch(true, &shared));
        let mut dedicated = h100.clone();
        dedicated.node.mode = "dedicated".into();
        assert!(eligible_for_qwen4_prefetch(true, &dedicated));
    }

    #[test]
    fn shared_mode_peer_does_not_receive_speculative_walk_demand() {
        let keena = ready_frame(1, &[1]);
        let mut shared_peer = ready_frame(2, &[]);
        shared_peer.node.mode = "shared".into();
        let dedicated_peer = ready_frame(1, &[]);
        let machines = vec![
            DemandMachine { name: "keena", frame: &keena, live: true, upcoming_empty: false, has_explicit_prepare: false, sealed: None },
            DemandMachine { name: "shared-pod", frame: &shared_peer, live: true, upcoming_empty: true, has_explicit_prepare: false, sealed: None },
            DemandMachine { name: "ded-pod", frame: &dedicated_peer, live: true, upcoming_empty: true, has_explicit_prepare: false, sealed: None },
        ];
        let item = release_item("_/minimax-h3", "generate");
        let fits = vec!["keena".into(), "shared-pod".into(), "ded-pod".into()];
        let sources = vec![DemandSource {
            planned_on: "keena",
            folder: "/proj",
            asset: "shot_1",
            encrypted: false,
            hub: "https://hub",
            item: &item,
            fits: &fits,
        }];
        let (assigned, _) = select_demand(&machines, &sources);
        assert_eq!(assigned.len(), 1);
        assert!(assigned.contains_key("ded-pod"));
        assert!(!assigned.contains_key("shared-pod"));
    }

    #[test]
    fn clear_machine_pauses_prewarm_and_clears_rental_qwen4_until_unpaused() {
        let lists = Lists::default();
        lock(&lists.rental_qwen4).insert("tonton".to_owned());
        lock(&lists.sent).insert(
            "tonton".to_owned(),
            Sent {
                boot: "boot@1".to_owned(),
                upcoming: vec![],
                prepare: vec![],
            },
        );
        assert!(!lists.is_prewarm_paused("tonton"));

        lists.clear_machine("tonton");
        assert!(lists.is_prewarm_paused("tonton"));
        assert!(!lock(&lists.rental_qwen4).contains("tonton"));
        assert!(!lock(&lists.sent).contains_key("tonton"));

        lists.unpause_prewarm("tonton");
        assert!(!lists.is_prewarm_paused("tonton"));
    }

    #[test]
    fn default_qwen4_prepare_item_tracks_builtin_single_source_of_truth() {
        let builtin = api::builtins::find("qwen4").expect("qwen4 builtin");
        let expected_ckpt = crate::vlm::default_qwen4_checkpoint();
        let (expected_model, expected_release) =
            expected_ckpt.split_once('@').expect("checkpoint has @release");

        let item = default_qwen4_prepare_item().expect("qwen4 prepare item");
        assert_eq!(item.spec.entrypoint, "ask");
        match item.spec.source.as_ref() {
            Some(v1::Source::Release(rel)) => {
                assert_eq!(rel.package, builtin.package);
                assert_eq!(rel.release, builtin.release);
            }
            other => panic!("expected release source, got {other:?}"),
        }
        assert_eq!(item.spec.models.len(), 1);
        assert_eq!(item.spec.models[0].parameter, "ask.models.model");
        assert_eq!(item.spec.models[0].model, expected_model);
        assert_eq!(item.spec.models[0].release, expected_release);

        // Identical items produce identical deduplication keys.
        let item2 = default_qwen4_prepare_item().expect("qwen4 prepare item 2");
        assert_eq!(identity(&item), identity(&item2));
    }

    #[test]
    fn describe_resolves_human_label_and_model_for_speculative_qwen4_and_generic_preloads() {
        let qwen4_title = api::builtins::find("qwen4").expect("qwen4 builtin").title();
        let minimax_title = api::builtins::find("minimax-h3").expect("minimax-h3 builtin").title();
        let qwen4_model = crate::vlm::default_qwen4_checkpoint()
            .split('@')
            .next()
            .unwrap_or_default();
        assert_eq!(human_preload_label("_/qwen4", qwen4_model), qwen4_title);
        assert_eq!(human_preload_label("", qwen4_model), qwen4_title);
        assert_eq!(
            human_preload_label("_/flux-2", "black-forest-labs/flux.1-dev"),
            "Flux.1 Dev"
        );
        assert_eq!(human_preload_label("_/minimax-h3", ""), minimax_title);

        let lists = Lists::default();
        let mut qwen = default_qwen4_prepare_item().expect("qwen4 prepare item");
        qwen.key = "qwen-key".to_owned();
        lock(&lists.sent).insert(
            "pod-a".to_owned(),
            Sent {
                boot: "boot@1".to_owned(),
                upcoming: vec![],
                prepare: vec![qwen],
            },
        );
        let (label, model) = lists.describe("pod-a", "cozy:prepare:qwen-key", &[]);
        assert_eq!(label, qwen4_title);
        assert_eq!(model, qwen4_model);

        // Falls back cleanly to active download operation when Sent does not hold the key.
        let op = v1::Operation {
            id: format!("download {qwen4_model}"),
            kind: "download".to_owned(),
            subject: qwen4_model.to_owned(),
            runs: vec!["cozy:prepare:after-restart".to_owned()],
            ..Default::default()
        };
        let (fallback_label, fallback_model) =
            lists.describe("pod-a", "cozy:prepare:after-restart", &[op]);
        assert_eq!(fallback_label, qwen4_title);
        assert_eq!(fallback_model, qwen4_model);
    }

    #[test]
    fn human_preload_label_disambiguates_loras_text_encoders_pe_and_components() {
        let minimax_title = api::builtins::find("minimax-h3").expect("minimax-h3 builtin").title();
        assert_eq!(human_preload_label("_/minimax-h3", "minimaxai/minimax-h3"), minimax_title);
        assert_eq!(
            human_preload_label("_/minimax-h3", "alibaba-pai/minimax-h3-turbo-lora"),
            "MiniMax H3 Turbo LoRA"
        );
        assert_eq!(
            human_preload_label("", "alibaba-pai/minimax-h3-turbo-lora"),
            "MiniMax H3 Turbo LoRA"
        );
        assert_eq!(
            human_preload_label(
                "_/minimax-h3",
                "llmfan46/qwen3-vl-32b-instruct-ultra-uncensored-heretic"
            ),
            "Qwen3 VL 32B (Text Encoder)"
        );
        assert_eq!(
            human_preload_label("_/minimax-h3-image", "minimaxai/minimax-h3-image-pe"),
            "MiniMax H3 Image PE"
        );
        assert_eq!(
            human_preload_label("_/flux-2", "fal/flux-2-dev-turbo"),
            "Flux 2 Dev Turbo LoRA"
        );
        assert_eq!(
            disambiguate_component_label("MiniMax H3 Image".into(), &["vae_encoder".into()]),
            "MiniMax H3 Image (VAE Encoder)"
        );
        assert_eq!(
            disambiguate_component_label(
                "MiniMax H3 Image".into(),
                &["transformer".into(), "vae_decoder".into()]
            ),
            "MiniMax H3 Image"
        );
    }
}
