//! `GET /v1/events`: what a client keeps on screen, on one stream. A browser holds six connections to
//! Calcifer across all its tabs, so runs, machines and projects share this one.
use std::{
    collections::{BTreeMap, HashMap, HashSet, VecDeque},
    convert::Infallible,
    path::{Path, PathBuf},
    sync::{Arc, LazyLock, Mutex, atomic::{AtomicU64, Ordering}},
};

use axum::{
    extract::{Query, State, rejection::QueryRejection},
    response::sse::{self, KeepAlive, Sse},
};
use futures_util::Stream;
use api::{
    calcifer::{Event, Machine, ProjectEventCursor, ProjectShowReply, ProjectShowRefusal, Run, Shown, StreamEvent},
    error::Error,
    ids::RunId,
    calcifer::project::Card,
};
use tokio::{
    sync::{
        Notify,
        broadcast::{
            self,
            error::{RecvError, TryRecvError},
        },
        mpsc,
        watch,
    },
    time::{Duration, Instant},
};
use tracing::warn;
use serde::Deserialize;

use crate::{api::Api, machines::Machines, project, store::RunJournal};

/// What projects say to every stream. Process-wide, as `folder::WRITING` is: one process holds one
/// Calcifer, and a `Folder` that writes may be no more than a path.
static PROJECTS: LazyLock<Projects> = LazyLock::new(|| {
    let mut generation = [0u8; 16];
    getrandom::fill(&mut generation).expect("the OS gives random bytes");
    Projects {
        generation: hex::encode(generation),
        sequence: AtomicU64::new(0),
        said: broadcast::channel(1024).0,
        revs: Mutex::default(),
        owed: Mutex::default(),
        wake: Notify::new(),
        stirred: Mutex::default(),
        stirring: Notify::new(),
        history: Mutex::default(),
    }
});

/// Moves whenever a project's revision does (a commit of this Calcifer's, or another program's its look read): what a walk looks at
/// its deletions on, never a clock (xs-189).
static EDITS: LazyLock<tokio::sync::watch::Sender<u64>> = LazyLock::new(|| tokio::sync::watch::channel(0).0);

/// Told each time a project's revision moves.
pub(crate) fn edits() -> tokio::sync::watch::Receiver<u64> {
    EDITS.subscribe()
}

/// The order in which locks are taken: the list of open projects (`project::Projects`), then a project's session (`project::vault`), then
/// these lists or `SHOWN`. Those come last: while one is held no project is asked for anything, not even its id or its revision, which can
/// wait for its session, and none is let go of, as its last holder closes it.
struct Projects {
    generation: String,
    sequence: AtomicU64,
    said: broadcast::Sender<StreamEvent>,
    /// Each project's `rev` as last noticed, so a write and the look after it say it once.
    revs: Mutex<HashMap<String, String>>,
    /// The projects to say something of, each by id: its folder, and whether it's to be said though neither file changed.
    owed: Mutex<BTreeMap<String, (PathBuf, bool)>>,
    wake: Notify,
    /// The open projects whose folders changed since they were last looked at (`project_stirred`).
    stirred: Mutex<std::collections::BTreeSet<String>>,
    stirring: Notify,
    /// Per-project change sequence log and tombstones for `PUT /v1/events/{stream}` replay (cl-1360).
    /// Immediately purged on `project.vault { state: "locked" }` (cl-1066) or when no stream listens.
    history: Mutex<HashMap<String, ProjectHistory>>,
}

/// Per-project change sequences and tombstones kept in RAM for incremental SSE replay (cl-1360).
#[derive(Default)]
struct ProjectHistory {
    /// Latest sequence number emitted for this project.
    seq: u64,
    /// Earliest sequence from which incremental replay is valid (`have.sequence >= base_seq`).
    base_seq: u64,
    /// Asset name -> sequence at which its row last changed.
    assets: HashMap<String, u64>,
    /// Asset name -> sequence at which it was deleted (tombstone).
    gone: HashMap<String, u64>,
    /// Sequence at which project head (board, warnings, busy, queue, cuts, etc.) last changed.
    head_seq: u64,
    /// Canvas box key -> (event seq, canvas seq, Card or None if removed).
    canvas: HashMap<String, (u64, u64, Option<Card>)>,
    /// Latest canvas revision seq recorded.
    canvas_seq: u64,
    /// Project run id -> sequence at which its record last changed.
    runs: HashMap<RunId, u64>,
    /// Thumbnail sha256 -> sequence at which it completed.
    thumbs: HashMap<String, u64>,
}

fn next_seq() -> Option<u64> {
    PROJECTS
        .sequence
        .try_update(Ordering::AcqRel, Ordering::Acquire, |sequence| sequence.checked_add(1))
        .ok()
        .map(|prev| prev + 1)
        .filter(|&seq| seq < (1u64 << 53))
}

fn cursor(sequence: u64) -> Option<ProjectEventCursor> {
    // The page compares JSON numbers. Outside their exact integer range, keep ordinary
    // refreshes instead of claiming coverage with a rounded or reused sequence.
    (sequence < (1u64 << 53)).then(|| ProjectEventCursor { generation: PROJECTS.generation.clone(), sequence })
}

/// Capture before any read supplying a full state. Never capture after the snapshot: an
/// event published while it was read may describe a commit that snapshot did not include.
pub(crate) fn snapshot_cursor() -> Option<ProjectEventCursor> {
    cursor(PROJECTS.sequence.load(Ordering::Acquire))
}

/// Captures a snapshot cursor for project `id` and seeds its replay history baseline if absent.
pub(crate) fn snapshot_cursor_for(id: &str) -> Option<ProjectEventCursor> {
    let cur = snapshot_cursor()?;
    let mut history = PROJECTS.history.lock().expect("history lock");
    history.entry(id.to_owned()).or_insert_with(|| ProjectHistory {
        seq: cur.sequence,
        base_seq: cur.sequence,
        ..ProjectHistory::default()
    });
    Some(cur)
}

/// Immediately purges all per-project replay state, change sequences, and tombstones (cl-1066, cl-1360).
pub(crate) fn purge_project_replay(id: &str) {
    PROJECTS.history.lock().expect("history lock").remove(id);
    PROJECTS.revs.lock().expect("revs lock").remove(id);
    PROJECTS.owed.lock().expect("owed lock").remove(id);
}

/// Records that project `id`'s run `run_id` updated, advancing its replay history sequence.
pub(crate) fn project_run_changed(id: &str, run_id: &RunId) {
    if PROJECTS.said.receiver_count() == 0 {
        return;
    }
    let Some(seq) = next_seq() else { return };
    let mut history = PROJECTS.history.lock().expect("history lock");
    let entry = history.entry(id.to_owned()).or_insert_with(|| ProjectHistory {
        seq,
        base_seq: seq,
        ..ProjectHistory::default()
    });
    entry.seq = entry.seq.max(seq);
    entry.runs.insert(run_id.clone(), seq);
}

/// Current cursor of project `id` in this Calcifer process.
fn current_cursor(id: &str) -> Option<ProjectEventCursor> {
    let seq = PROJECTS
        .history
        .lock()
        .expect("history lock")
        .get(id)
        .map(|h| h.seq)
        .unwrap_or_else(|| PROJECTS.sequence.load(Ordering::Acquire));
    cursor(seq)
}

fn owe(dir: &Path, settled: bool) {
    let id = project::project_id(dir);
    PROJECTS.owed.lock().expect("owed lock").entry(id).or_insert_with(|| (dir.to_owned(), false)).1 |= settled;
    PROJECTS.wake.notify_one();
}

/// Tells every stream if the project in `dir` changed since it last did. A write is never held up working out what it changed.
pub(crate) fn project_changed(dir: &Path) {
    moved(dir, || project::revision(dir));
}

/// As `project_changed`, of the revision a look read (`Projects::look`).
pub(crate) fn project_looked(dir: &Path, rev: String) {
    moved(dir, || rev);
}

fn moved(dir: &Path, rev: impl FnOnce() -> String) {
    let (id, rev) = (project::project_id(dir), rev());
    let mut revs = PROJECTS.revs.lock().expect("revs lock");
    if revs.get(&id) != Some(&rev) {
        revs.insert(id, rev);
        drop(revs);
        EDITS.send_modify(|n| *n += 1);
        owe(dir, false);
    }
}

/// Project `id`'s folder changed: a file into or out of `files/`, a write to project.db, perhaps another program's. It's looked at
/// (`Projects::look`), and told if that moved its revision.
pub(crate) fn project_stirred(id: &str) {
    PROJECTS.stirred.lock().expect("stirred lock").insert(id.to_owned());
    PROJECTS.stirring.notify_one();
}

/// Tells every stream to read `dir`'s project again though neither file changed: `moving` ended, say.
pub(crate) fn project_settled(dir: &Path) {
    owe(dir, true);
}

/// Says what's owed, one project at a time, however many changes that is by now. A project with no one listening isn't worked out: whoever
/// comes next reads it whole.
pub(crate) fn tell(api: Arc<Api>) {
    let looking = api.clone();
    tokio::spawn(async move {
        loop {
            PROJECTS.stirring.notified().await;
            let stirred = std::mem::take(&mut *PROJECTS.stirred.lock().expect("stirred lock"));
            // With no one listening there is no one to tell: whoever comes next reads it whole.
            if PROJECTS.said.receiver_count() > 0 {
                let _took = crate::took::Took::new("look_projects");
                let api = looking.clone();
                let _ = tokio::task::spawn_blocking(move || api.projects.look(&stirred)).await;
            }
        }
    });
    tokio::spawn(async move {
        let mut last: std::collections::HashMap<String, String> = std::collections::HashMap::new();
        loop {
            PROJECTS.wake.notified().await;
            let began = Instant::now();
            let took = crate::took::Took::new("tell_projects");
            let owed = std::mem::take(&mut *PROJECTS.owed.lock().expect("owed lock"));
            for (id, (dir, settled)) in owed {
                if PROJECTS.said.receiver_count() == 0 {
                    project::model::forget(&api, &id);
                    // Before its history goes, so that one started anew begins after what a page heard before: it has missed this one.
                    next_seq();
                    PROJECTS.history.lock().expect("history lock").remove(&id);
                    continue;
                }
                // Redundant work must leave Told untouched: a later commit can arrive
                // while told reads, so its computed diff must always be published.
                if !settled && last.get(&id) == Some(&project::revision(&dir)) {
                    continue;
                }
                let mut event = project::model::told(&api, id.clone(), &dir, settled).await;
                if let StreamEvent::ProjectChanged { rev, .. } = &event {
                    last.insert(id.clone(), rev.clone());
                }
                if let StreamEvent::ProjectChanged {
                    id: proj_id,
                    assets,
                    gone,
                    head,
                    whole,
                    cursor: position,
                    ..
                } = &mut event
                    && let Some(seq) = next_seq()
                {
                    *position = cursor(seq);
                    let mut history = PROJECTS.history.lock().expect("history lock");
                    let entry = history.entry(proj_id.clone()).or_insert_with(|| ProjectHistory {
                        seq,
                        base_seq: seq,
                        ..ProjectHistory::default()
                    });
                    entry.seq = entry.seq.max(seq);
                    if *whole || assets.is_none() {
                        entry.base_seq = seq;
                        entry.assets.clear();
                        entry.gone.clear();
                        entry.head_seq = seq;
                    } else {
                        if let Some(names) = assets.as_ref() {
                            for name in names {
                                entry.assets.insert(name.clone(), seq);
                                entry.gone.remove(name);
                            }
                        }
                        for name in gone.iter() {
                            entry.gone.insert(name.clone(), seq);
                            entry.assets.remove(name);
                        }
                        if *head {
                            entry.head_seq = seq;
                        }
                    }
                }
                let _ = PROJECTS.said.send(event);
            }
            drop(took);
            let next_pace = {
                let owed = PROJECTS.owed.lock().expect("owed lock");
                !owed.is_empty() && !owed.values().any(|(_, settled)| *settled)
            };
            if next_pace {
                // Pace back-to-back bursts so telling doesn't keep a core busy, without sleeping after quiet, isolated, or settled events.
                tokio::time::sleep(began.elapsed().min(Duration::from_millis(5))).await;
            }
        }
    });
}

/// Project `id` closed: its `rev` goes, and its next open takes another. What's owed of it is still said.
pub(crate) fn project_closed(id: &str) {
    PROJECTS.revs.lock().expect("revs lock").remove(id);
}

/// `dir`'s project opens, before anything reads it: only a change from here on is news.
pub(crate) fn project_opened(dir: &Path) {
    let (id, rev) = (project::project_id(dir), project::revision(dir));
    PROJECTS.revs.lock().expect("revs lock").entry(id).or_insert(rev);
}

/// Tells every stream these rows of project `id`'s canvas changed; none is a row gone.
pub(crate) fn canvas(id: &str, seq: u64, cards: BTreeMap<String, Option<Card>>) {
    if PROJECTS.said.receiver_count() > 0
        && let Some(ev_seq) = next_seq()
    {
        let mut history = PROJECTS.history.lock().expect("history lock");
        let entry = history.entry(id.to_owned()).or_insert_with(|| ProjectHistory {
            seq: ev_seq,
            base_seq: ev_seq,
            ..ProjectHistory::default()
        });
        entry.seq = entry.seq.max(ev_seq);
        entry.canvas_seq = entry.canvas_seq.max(seq);
        for (k, v) in &cards {
            entry.canvas.insert(k.clone(), (ev_seq, seq, v.clone()));
        }
    }
    let event = StreamEvent::Canvas { id: id.to_owned(), seq, cards };
    let _ = PROJECTS.said.send(event);
}

/// Tells every stream project `id`'s history moved, and what undo and redo would take now.
pub(crate) fn history(id: &str, undo: Option<Box<api::calcifer::project::HistoryEntry>>, redo: Option<Box<api::calcifer::project::HistoryEntry>>) {
    let _ = PROJECTS.said.send(StreamEvent::History { id: id.to_owned(), undo, redo });
}

/// Tells every stream what project `id` is fetching ahead moved.
pub(crate) fn ahead_updated(id: &str, ahead: &api::calcifer::project::Ahead) {
    let _ = PROJECTS.said.send(StreamEvent::AheadUpdated { project: id.to_owned(), ahead: Box::new(ahead.clone()) });
}

/// Protection changes must reach inactive/global views too; they contain no private
/// project content and remain visible after the project's read authority is closed.
/// On `locked` / `locking`, immediately purge `told` replay history and tombstones (cl-1066, cl-1360).
pub(crate) fn project_vault(id: &str, state: &str) {
    if matches!(state, "locked" | "locking") {
        purge_project_replay(id);
    }
    let _ = PROJECTS.said.send(StreamEvent::ProjectVault { id: id.to_owned(), state: state.to_owned() });
}

/// What every stream is told from now on.
#[cfg(test)]
pub(crate) fn heard() -> broadcast::Receiver<StreamEvent> { PROJECTS.said.subscribe() }

/// The streams showing project `id` now.
pub(crate) fn showing(id: &str) -> Vec<String> {
    SHOWN.lock().expect("shown lock").iter()
        .filter(|(_, shows)| shows.readers.iter().any(|reader| reader.id() == id))
        .map(|(stream, _)| stream.clone()).collect()
}

/// Project `id` held again by each of `streams` that's still going (cl-1097): renamed, it was let go, and the pages that showed it
/// go on showing it.
pub(crate) fn show_again(api: &Arc<Api>, streams: &[String], id: &str) {
    for stream in streams {
        let Ok(reader) = api.projects.reader(api, id) else { return };
        if let Some(shows) = SHOWN.lock().expect("shown lock").get_mut(stream) { shows.readers.push(reader); }
    }
}

/// Tells every stream the index changed (cl-1097): a project renamed or deleted.
pub(crate) fn projects_changed() {
    let _ = PROJECTS.said.send(StreamEvent::ProjectsChanged);
}

/// Tells every stream what `GET /v1/tools` lists changed (cl-1126).
pub(crate) fn tools_changed() {
    let _ = PROJECTS.said.send(StreamEvent::ToolsChanged);
}

/// Tells every stream project `id` is gone, deleted here (cl-1097): what showed it no longer holds it.
pub(crate) fn project_deleted(id: &str, path: &std::path::Path) {
    purge_project_replay(id);
    let _ = PROJECTS.said.send(StreamEvent::ProjectGone { id: id.to_owned(), path: path.to_string_lossy().into_owned() });
}

/// Tells every stream how the page looks everywhere now (cl-1097).
pub(crate) fn appearance(appearance: &api::calcifer::Appearance) {
    let _ = PROJECTS.said.send(StreamEvent::Appearance { appearance: appearance.clone() });
}

/// Tells every stream project `id`'s render, whole: more than one job of it changed.
pub(crate) fn board_updated(id: &str, board: &api::calcifer::project::Board) {
    let _ = PROJECTS.said.send(StreamEvent::BoardUpdated { project: id.to_owned(), board: Box::new(board.clone()) });
}

/// Tells every stream showing project `id` that a thumbnail of its file `sha256` was made, or can't be.
pub(crate) fn thumb(id: &str, sha256: &str) {
    if PROJECTS.said.receiver_count() > 0
        && let Some(ev_seq) = next_seq()
    {
        let mut history = PROJECTS.history.lock().expect("history lock");
        let entry = history.entry(id.to_owned()).or_insert_with(|| ProjectHistory {
            seq: ev_seq,
            base_seq: ev_seq,
            ..ProjectHistory::default()
        });
        entry.seq = entry.seq.max(ev_seq);
        entry.thumbs.insert(sha256.to_owned(), ev_seq);
    }
    let _ = PROJECTS.said.send(StreamEvent::Thumb { project: id.to_owned(), sha256: sha256.to_owned() });
}

/// Tells every stream one job of project `id` changed.
pub(crate) fn job_updated(id: &str, job: &api::calcifer::project::Job, seq: u64) {
    let _ = PROJECTS.said.send(StreamEvent::JobUpdated { project: id.to_owned(), job: Box::new(job.clone()), seq });
}

#[derive(Clone, Copy, Default, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Scope {
    #[default]
    All,
    Runs,
}

#[derive(Default, Deserialize)]
pub(crate) struct Subscription {
    #[serde(default)]
    scope: Scope,
}

/// Subscribed before this answers, so what changes after a client's first read is on the
/// stream. Runs-only subscribers read neither machines nor projects.
pub(crate) async fn stream(
    State(api): State<Arc<Api>>,
    query: Result<Query<Subscription>, QueryRejection>,
    client: Option<axum::Extension<crate::loopback::Client>>,
) -> Result<Sse<impl Stream<Item = Result<sse::Event, Infallible>>>, crate::api::Refusal> {
    let Query(subscription) = query?;
    let page = matches!(client, Some(axum::Extension(crate::loopback::Client::Page)));
    let watch = subscribe(api, subscription.scope, page).await;
    Ok(Sse::new(futures_util::stream::unfold(watch, Watch::next)).keep_alive(KeepAlive::default()))
}

async fn subscribe(api: Arc<Api>, scope: Scope, page: bool) -> Watch {
    let all = scope == Scope::All;
    let machines_changed = all.then(|| {
        let mut changed = api.calcifer.machines_changed();
        changed.mark_unchanged();
        changed
    });
    let runs = api.calcifer.subscribe();
    let said = all.then(|| PROJECTS.said.subscribe());
    let shown = if all {
        listed(&api.machines, &[]).await.unwrap_or_else(|e| {
            warn!("the events stream cannot list the machines: {}", e.message);
            HashMap::new()
        })
    } else { HashMap::new() };
    let (replay_tx, replay_rx) = mpsc::unbounded_channel();
    let showing = all.then(|| Showing::new(page, replay_tx));
    let gpus = all.then(crate::gpu_use::readings);
    let id = showing.as_ref().map(|showing| showing.0.clone()).unwrap_or_else(stream_id);
    let hello = StreamEvent::Hello { version: ::api::version().into(), stream: id };
    Watch {
        showing,
        pending: VecDeque::from([hello]),
        replay_rx: all.then_some(replay_rx),
        held_live: HashMap::new(),
        replay_floor: HashMap::new(),
        runs,
        owed: VecDeque::new(),
        machines_changed,
        machines_stale: false,
        shown,
        said,
        gpus,
        stop: api.stop_signal(),
        api,
    }
}

/// What each stream shows, by its id: the projects it holds open (`PUT /v1/events/{stream}`), until it ends or shows others (cl-823),
/// and whether it shows a machine's view.
static SHOWN: LazyLock<Mutex<HashMap<String, Shows>>> = LazyLock::new(Mutex::default);

struct ReplayRequest {
    id: String,
    have: ProjectEventCursor,
}

struct Shows {
    readers: Vec<project::Reader>,
    machines: bool,
    /// It shows machines' GPU use (cl-1191): while any does, every machine's is read.
    gpus: bool,
    /// Calcifer's page, not this computer's cozy: what it typed is asked for before a project closes (`save_first`).
    page: bool,
    /// Routes `show(project_id, have)` replay cleanly through `Watch`'s loop (cl-1360).
    replay_tx: mpsc::UnboundedSender<ReplayRequest>,
    /// Projects whose replay is queued in `Watch`; live events for them are buffered until replay
    /// emits so a live event `N+1` can never overtake replay `N` on the wire (cl-1360).
    replaying: HashSet<String>,
}

/// Closing storage releases the readers a still-connected page keeps alive. Drop outside SHOWN:
/// the last reader closes SQLite and may itself publish a project-closed event.
pub(crate) fn release_project_readers(id: &str) {
    purge_project_replay(id);
    let mut gone = Vec::new();
    {
        let mut shown = SHOWN.lock().expect("shown lock");
        for shows in shown.values_mut() {
            shows.replaying.remove(id);
            let mut kept = Vec::with_capacity(shows.readers.len());
            for reader in std::mem::take(&mut shows.readers) {
                if reader.id() == id { gone.push(reader); } else { kept.push(reader); }
            }
            shows.readers = kept;
        }
    }
    drop(gone);
}

/// What each page was asked to send before its project closes, by stream and project, until it answers or its stream ends.
static SAVING: LazyLock<Mutex<std::collections::HashSet<(String, String)>>> = LazyLock::new(Mutex::default);
/// Told as a page answers, ends or shows other projects.
static SAVED: LazyLock<Notify> = LazyLock::new(Notify::new);

/// Before projects `ids` close (a lock, a storage change, a stop): each page's stream showing one hears `project.saving`, and
/// the page sends what it typed of it, then answers (`saved`). Waits for each answer or stream end, at most `within`: how many didn't answer.
pub(crate) async fn save_first(ids: &[String], within: std::time::Duration) -> usize {
    let asked: Vec<(String, String)> = SHOWN.lock().expect("shown lock").iter().filter(|(_, shows)| shows.page)
        .flat_map(|(stream, shows)| shows.readers.iter().filter(|reader| ids.iter().any(|id| id == reader.id())).map(|reader| (stream.clone(), reader.id().to_owned())))
        .collect();
    if asked.is_empty() { return 0; }
    SAVING.lock().expect("saving lock").extend(asked.iter().cloned());
    // Let go of however this ends, a stop whose caller went away included.
    let _asked = Asked(&asked);
    for id in ids { let _ = PROJECTS.said.send(StreamEvent::ProjectSaving { id: id.clone() }); }
    let until = Instant::now() + within;
    loop {
        let mut told = std::pin::pin!(SAVED.notified());
        told.as_mut().enable();
        let left = asked.iter().filter(|asked| owes(asked)).count();
        if left == 0 || Instant::now() >= until { break left; }
        tokio::select! {
            () = told => {}
            () = tokio::time::sleep_until(until) => {}
        }
    }
}

/// One `save_first`'s asks, let go of as it ends.
struct Asked<'a>(&'a [(String, String)]);

impl Drop for Asked<'_> {
    fn drop(&mut self) {
        let mut saving = SAVING.lock().expect("saving lock");
        for asked in self.0 { saving.remove(asked); }
    }
}

/// Whether `stream` still owes its answer for `project`: asked, not answered, and showing it still.
fn owes(asked: &(String, String)) -> bool {
    let unanswered = SAVING.lock().expect("saving lock").contains(asked);
    unanswered && SHOWN.lock().expect("shown lock").get(&asked.0).is_some_and(|shows| shows.readers.iter().any(|reader| reader.id() == asked.1))
}

#[derive(Deserialize)]
pub(crate) struct Saved {
    project: String,
}

/// `POST /v1/events/{stream}/saved` `{project}`: the page on `stream` sent what it typed of `project` (`save_first`).
pub(crate) async fn saved(
    axum::extract::Path(stream): axum::extract::Path<String>,
    body: Result<axum::body::Bytes, axum::extract::rejection::BytesRejection>,
) -> Result<axum::http::StatusCode, crate::api::Refusal> {
    let Saved { project } = crate::api::parse(&body?)?;
    SAVING.lock().expect("saving lock").remove(&(stream, project));
    SAVED.notify_waiters();
    Ok(axum::http::StatusCode::NO_CONTENT)
}

/// A stream's place in `SHOWN`, by its id: what it holds is let go when it ends.
struct Showing(String);

fn stream_id() -> String {
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).expect("the OS gives random bytes");
    format!("stream-{}", hex::encode(bytes))
}

impl Showing {
    fn new(page: bool, replay_tx: mpsc::UnboundedSender<ReplayRequest>) -> Self {
        let id = stream_id();
        SHOWN.lock().expect("shown lock").insert(
            id.clone(),
            Shows {
                readers: Vec::new(),
                machines: false,
                gpus: false,
                page,
                replay_tx,
                replaying: HashSet::new(),
            },
        );
        Self(id)
    }

    fn is_replaying(&self, project: &str) -> bool {
        SHOWN.lock().expect("shown lock").get(&self.0)
            .is_some_and(|shows| shows.replaying.contains(project))
    }

    fn finish_replay(&self, project: &str) {
        if let Some(shows) = SHOWN.lock().expect("shown lock").get_mut(&self.0) {
            shows.replaying.remove(project);
        }
    }

    fn includes(&self, project: &str) -> bool {
        SHOWN.lock().expect("shown lock").get(&self.0)
            .is_some_and(|shows| shows.readers.iter().any(|reader| reader.id() == project))
    }

    /// Whether this stream is Calcifer's page's.
    fn page(&self) -> bool {
        SHOWN.lock().expect("shown lock").get(&self.0).is_some_and(|shows| shows.page)
    }

    /// Whether this stream's page shows machines' GPU use.
    fn gpus(&self) -> bool {
        SHOWN.lock().expect("shown lock").get(&self.0).is_some_and(|shows| shows.gpus)
    }

    /// Whether this stream's page shows a machine's view.
    fn machines(&self) -> bool {
        SHOWN.lock().expect("shown lock").get(&self.0).is_some_and(|shows| shows.machines)
    }

    /// The projects this stream's page shows.
    fn projects(&self) -> Vec<String> {
        SHOWN.lock().expect("shown lock").get(&self.0).map(|shows| shows.readers.iter().map(|reader| reader.id().to_owned()).collect()).unwrap_or_default()
    }

    /// Whether this stream hears a run belonging to `project` (or of no project when `None`).
    fn hears_project(&self, project: Option<&str>) -> bool {
        match project {
            Some(project) => self.includes(project),
            None => self.machines(),
        }
    }

    /// Whether this stream hears `run`: one of a project it shows, or one of no project's while it shows a machine's view. A project's
    /// runs are its own, as its other events are (Paul: projects are firewalled).
    fn hears(&self, run: &Run) -> bool {
        self.hears_project(run.project_id.as_deref())
    }
}

impl Drop for Showing {
    fn drop(&mut self) {
        // Let go of outside the lock: the last reader of a project closes it.
        let held = {
            let mut shown = SHOWN.lock().expect("shown lock");
            let held = shown.remove(&self.0);
            gpus_watched(&shown);
            held
        };
        drop(held);
        SAVED.notify_waiters();
    }
}

/// `PUT /v1/events/{stream}` `{projects, machines}`: what the page on `stream` shows now, each project held open while the stream lasts or
/// until it shows others, and whether a machine's view. The reply names those held and preserves each attempted ID's refusal. `404 stream_unknown` once the stream
/// has ended: the next one's `hello` names it.
pub(crate) async fn show(
    State(api): State<Arc<Api>>,
    axum::extract::Path(stream): axum::extract::Path<String>,
    body: Result<axum::body::Bytes, axum::extract::rejection::BytesRejection>,
) -> Result<axum::Json<ProjectShowReply>, crate::api::Refusal> {
    let shown: Shown = crate::api::parse(&body?)?;
    let gone = || crate::api::Refusal(Error::new(api::error::Kind::NotFound, "stream_unknown", format!("The stream {stream} has ended.")));
    if !SHOWN.lock().expect("shown lock").contains_key(&stream) {
        return Err(gone());
    }
    let mut ids = shown.projects;
    ids.sort();
    ids.dedup();
    // What it showed already is held until these are: a project shown before and now isn't closed between.
    let mut readers = Vec::new();
    let mut reply = ProjectShowReply::default();
    for id in ids.iter().take(SHOWN_MOST) {
        match api.projects.event_reader(&api, id, shown.observe_only) {
            Ok(reader) => {
                if let Some(cur) = current_cursor(id) {
                    reply.cursors.insert(id.clone(), cur);
                }
                readers.push(reader);
                reply.held.push(id.clone());
            }
            Err(crate::api::Refusal(error)) => {
                reply.refused.insert(id.clone(), ProjectShowRefusal { status: error.http_status(), error });
            }
        }
    }
    let was = {
        let mut all = SHOWN.lock().expect("shown lock");
        let was = all.get_mut(&stream).map(|held| {
            let page = held.page;
            let replay_tx = held.replay_tx.clone();
            let mut replaying = HashSet::new();
            let mut to_replay = Vec::new();
            for id in &reply.held {
                if let Some(have) = shown.have.get(id) {
                    replaying.insert(id.clone());
                    to_replay.push(ReplayRequest { id: id.clone(), have: have.clone() });
                }
            }
            let prev = std::mem::replace(
                held,
                Shows {
                    // Taken: if the stream has ended, they're let go of outside `SHOWN`.
                    readers: std::mem::take(&mut readers),
                    machines: shown.machines,
                    gpus: shown.gpus,
                    page,
                    replay_tx: replay_tx.clone(),
                    replaying,
                },
            );
            for req in to_replay {
                let _ = replay_tx.send(req);
            }
            prev
        });
        gpus_watched(&all);
        was
    };
    match was {
        Some(was) => {
            // A project this page shows now and didn't is used now: the index lists by it (Paul, 11-16: most recently used first).
            for id in reply.held.iter().filter(|id| !shown.observe_only && !was.readers.iter().any(|reader| reader.id() == id.as_str())) {
                project::used_now(&api, id);
            }
            drop(was);
            SAVED.notify_waiters();
            Ok(axum::Json(reply))
        }
        None => Err(gone()),
    }
}

/// How many streams show GPU use now, told to `gpu_use`.
fn gpus_watched(shown: &HashMap<String, Shows>) {
    crate::gpu_use::watching(shown.values().filter(|shows| shows.gpus).count());
}

/// How many projects one stream may hold open: a browser's tabs, each showing one.
const SHOWN_MOST: usize = 64;

/// Maximum buffered events per SSE watcher before collapsing to `StreamEvent::Resync`.
const PENDING_MAX: usize = 4096;

/// One subscriber: what it owes, and the machine list as it last told it.
struct Watch {
    /// Its id, and the projects it holds open.
    showing: Option<Showing>,
    pending: VecDeque<StreamEvent>,
    /// Replay requests queued by `PUT /v1/events/{stream}` (cl-1360), always processed ahead of live events.
    replay_rx: Option<mpsc::UnboundedReceiver<ReplayRequest>>,
    /// Live events buffered while a project's replay is pending so `N+1` can never overtake replay `N`.
    held_live: HashMap<String, Vec<StreamEvent>>,
    /// Highest replay sequence emitted per project; live `project.changed` at `<= floor` are skipped.
    replay_floor: HashMap<String, u64>,
    runs: broadcast::Receiver<(RunId, Event)>,
    /// The runs it owes an update, in the order they changed.
    owed: VecDeque<RunId>,
    machines_changed: Option<watch::Receiver<()>>,
    machines_stale: bool,
    shown: HashMap<String, Machine>,
    said: Option<broadcast::Receiver<StreamEvent>>,
    /// Machines' GPU use (`gpu_use`), said only while its page shows it.
    gpus: Option<broadcast::Receiver<StreamEvent>>,
    stop: watch::Receiver<bool>,
    api: Arc<Api>,
}

impl Watch {
    async fn next(mut self) -> Option<(Result<sse::Event, Infallible>, Self)> {
        loop {
            if *self.stop.borrow() {
                return None;
            }
            self.arrived()?;
            // Always run queued show-replays ahead of emitting live events so live `N+1` can never
            // overtake replay `N` on the wire (cl-1360).
            while let Some(req) = self.replay_rx.as_mut().and_then(|rx| rx.try_recv().ok()) {
                self.process_replay(req).await;
            }
            if let Some(event) = self.pending.pop_front() {
                if !self.visible(&event) { continue; }
                return Some((Ok(frame(&event)), self));
            }
            if let Some(id) = self.owed.pop_front() {
                match self.run(&id) {
                    Some(event) => return Some((Ok(frame(&event)), self)),
                    None => continue,
                }
            }
            if std::mem::take(&mut self.machines_stale) {
                self.list_machines().await;
                continue;
            }
            tokio::select! {
                biased;
                req = async { match self.replay_rx.as_mut() {
                    Some(rx) => rx.recv().await,
                    None => std::future::pending().await,
                }} => match req {
                    Some(req) => self.process_replay(req).await,
                    None => self.replay_rx = None,
                },
                received = self.runs.recv() => match received {
                    Ok((id, event)) => self.owe(id, &event),
                    Err(RecvError::Lagged(_)) => self.fell_behind(),
                    Err(RecvError::Closed) => return None,
                },
                received = async { match self.said.as_mut() {
                    Some(said) => said.recv().await,
                    None => std::future::pending().await,
                }} => match received {
                    Ok(event) => self.receive_live(event),
                    Err(RecvError::Lagged(_)) => self.fell_behind(),
                    Err(RecvError::Closed) => return None,
                },
                changed = async { match self.machines_changed.as_mut() {
                    Some(changed) => changed.changed().await,
                    None => std::future::pending().await,
                }} => {
                    changed.ok()?;
                    self.machines_stale = true;
                }
                // A reading missed is a second old by the next: falling behind on them asks for nothing again.
                received = async { match self.gpus.as_mut() {
                    Some(gpus) => gpus.recv().await,
                    None => std::future::pending().await,
                }} => match received {
                    Ok(event) => if self.showing.as_ref().is_some_and(Showing::gpus) { self.push_pending(event) },
                    Err(RecvError::Lagged(_)) => {}
                    Err(RecvError::Closed) => self.gpus = None,
                },
                () = stopping(&mut self.stop) => return None,
            }
        }
    }

    fn event_project_id(event: &StreamEvent) -> Option<&str> {
        match event {
            StreamEvent::ProjectChanged { id, .. }
            | StreamEvent::Canvas { id, .. }
            | StreamEvent::History { id, .. } => Some(id.as_str()),
            StreamEvent::BoardUpdated { project, .. }
            | StreamEvent::JobUpdated { project, .. }
            | StreamEvent::AheadUpdated { project, .. }
            | StreamEvent::Thumb { project, .. } => Some(project.as_str()),
            _ => None,
        }
    }

    fn receive_live(&mut self, event: StreamEvent) {
        if matches!(event, StreamEvent::BoardUpdated { .. } | StreamEvent::JobUpdated { .. })
            && self.showing.as_ref().is_some_and(Showing::page)
        {
            return;
        }
        if let StreamEvent::ProjectVault { id, state } = &event
            && matches!(state.as_str(), "locked" | "locking")
        {
            self.held_live.remove(id);
            self.replay_floor.remove(id);
            self.push_pending(event);
            return;
        }
        if let Some(pid) = Self::event_project_id(&event) {
            if self.showing.as_ref().is_some_and(|s| s.is_replaying(pid)) {
                self.held_live.entry(pid.to_owned()).or_default().push(event);
                return;
            }
            if let StreamEvent::ProjectChanged { cursor: Some(c), .. } = &event
                && c.generation == PROJECTS.generation
                && self.replay_floor.get(pid).is_some_and(|&floor| c.sequence <= floor)
            {
                return;
            }
        }
        self.push_pending(event);
    }

    async fn process_replay(&mut self, req: ReplayRequest) {
        let id = req.id;
        // Move any live events for `id` already sitting in `self.pending` into `held_live` so
        // replay `N` is ALWAYS emitted strictly ahead of any live event `> N` (even in multi-tab).
        let mut kept_pending = VecDeque::with_capacity(self.pending.len());
        while let Some(ev) = self.pending.pop_front() {
            if Self::event_project_id(&ev) == Some(id.as_str()) {
                self.held_live.entry(id.clone()).or_default().push(ev);
            } else {
                kept_pending.push_back(ev);
            }
        }
        self.pending = kept_pending;
        let still_shown = self.showing.as_ref().is_some_and(|s| s.includes(&id))
            && project::readable(&self.api, &id);
        if !still_shown {
            if let Some(s) = &self.showing {
                s.finish_replay(&id);
            }
            self.held_live.remove(&id);
            return;
        }

        enum Plan {
            UpToDate(u64),
            Whole(u64),
            Delta {
                replay_seq: u64,
                assets: Vec<String>,
                gone: Vec<String>,
                head: bool,
                canvas: Option<(u64, BTreeMap<String, Option<Card>>)>,
                run_ids: Vec<RunId>,
                thumbs: Vec<String>,
            },
        }

        let plan = {
            let history = PROJECTS.history.lock().expect("history lock");
            let current_seq = history
                .get(&id)
                .map(|h| h.seq)
                .unwrap_or_else(|| PROJECTS.sequence.load(Ordering::Acquire));
            if req.have.generation != PROJECTS.generation {
                Plan::Whole(current_seq)
            } else if let Some(h) = history.get(&id) {
                if req.have.sequence >= h.seq {
                    Plan::UpToDate(h.seq)
                } else if req.have.sequence < h.base_seq {
                    Plan::Whole(h.seq)
                } else {
                    let assets: Vec<String> = h
                        .assets
                        .iter()
                        .filter(|(_, s)| **s > req.have.sequence)
                        .map(|(k, _)| k.clone())
                        .collect();
                    let gone: Vec<String> = h
                        .gone
                        .iter()
                        .filter(|(_, s)| **s > req.have.sequence)
                        .map(|(k, _)| k.clone())
                        .collect();
                    let head = h.head_seq > req.have.sequence;
                    let mut canvas_cards = BTreeMap::new();
                    let mut max_canvas_seq = 0u64;
                    for (k, (ev_seq, c_seq, card)) in &h.canvas {
                        if *ev_seq > req.have.sequence {
                            canvas_cards.insert(k.clone(), card.clone());
                            max_canvas_seq = max_canvas_seq.max(*c_seq);
                        }
                    }
                    let canvas = (!canvas_cards.is_empty()).then_some((max_canvas_seq.max(h.canvas_seq), canvas_cards));
                    let run_ids: Vec<RunId> = h
                        .runs
                        .iter()
                        .filter(|(_, s)| **s > req.have.sequence)
                        .map(|(k, _)| k.clone())
                        .collect();
                    let thumbs: Vec<String> = h
                        .thumbs
                        .iter()
                        .filter(|(_, s)| **s > req.have.sequence)
                        .map(|(k, _)| k.clone())
                        .collect();
                    if assets.is_empty() && gone.is_empty() && !head && canvas.is_none() && run_ids.is_empty() && thumbs.is_empty() {
                        Plan::UpToDate(h.seq)
                    } else {
                        Plan::Delta {
                            replay_seq: h.seq,
                            assets,
                            gone,
                            head,
                            canvas,
                            run_ids,
                            thumbs,
                        }
                    }
                }
            } else {
                // History was purged (e.g. after 0 streams or lock): cannot replay incrementally.
                Plan::Whole(current_seq)
            }
        };

        let replay_seq = match plan {
            Plan::UpToDate(seq) => seq,
            Plan::Whole(seq) => {
                let event = StreamEvent::ProjectChanged {
                    id: id.clone(),
                    rev: String::new(),
                    assets: None,
                    rows: None,
                    heads: vec![],
                    seq: None,
                    gone: vec![],
                    head: false,
                    state: None,
                    canvas: None,
                    canvas_seq: None,
                    runs: vec![],
                    thumbs: vec![],
                    whole: true,
                    cursor: cursor(seq),
                };
                self.push_pending(event);
                seq
            }
            Plan::Delta {
                replay_seq,
                assets,
                gone,
                head,
                canvas,
                run_ids,
                thumbs,
            } => {
                let mut runs = Vec::new();
                if let Ok(store) = self.api.calcifer.project_store(&id) {
                    for run_id in run_ids {
                        if let Ok(Some(row)) = store.run(run_id.as_str())
                            && project::vault::require_path(&row.out_dir).is_ok()
                            && let Ok(run) = self.api.calcifer.record(&row)
                        {
                            runs.push(run);
                        }
                    }
                }
                if let Some(cur) = cursor(replay_seq) {
                    let event = project::model::replay_event(
                        &self.api,
                        &id,
                        assets,
                        gone,
                        head,
                        canvas,
                        runs,
                        thumbs,
                        cur,
                    )
                    .await;
                    self.push_pending(event);
                }
                replay_seq
            }
        };

        self.replay_floor.insert(id.clone(), replay_seq);
        if let Some(s) = &self.showing {
            s.finish_replay(&id);
        }
        // Flush any live events held back during replay, dropping those already covered by `replay_seq`.
        if let Some(buffered) = self.held_live.remove(&id) {
            for event in buffered {
                if let StreamEvent::ProjectChanged { cursor: Some(c), .. } = &event
                    && c.generation == PROJECTS.generation
                    && c.sequence <= replay_seq
                {
                    continue;
                }
                self.push_pending(event);
            }
        }
    }

    fn visible(&self, event: &StreamEvent) -> bool {
        let project_id = match event {
            StreamEvent::ProjectVault { .. } | StreamEvent::ProjectsChanged | StreamEvent::ToolsChanged | StreamEvent::Appearance { .. } => return true,
            StreamEvent::MachineGpus { .. } => return self.showing.as_ref().is_some_and(Showing::gpus),
            // A page's alone: this computer's cozy has nothing typed to send.
            StreamEvent::ProjectSaving { id } => return self.showing.as_ref().is_some_and(|showing| showing.page() && showing.includes(id)),
            // Out of the index by now, and let go by every stream: told to all (cl-1097).
            StreamEvent::ProjectGone { .. } => return true,
            StreamEvent::ProjectChanged { id, .. } | StreamEvent::Canvas { id, .. } | StreamEvent::History { id, .. } => Some(id),
            // Page streams read the board from project head and `ahead.updated`, never `board.updated` or `job.updated` (cl-1399 WL-6).
            StreamEvent::BoardUpdated { project, .. } | StreamEvent::JobUpdated { project, .. } => {
                if self.showing.as_ref().is_some_and(Showing::page) {
                    return false;
                }
                Some(project)
            }
            StreamEvent::AheadUpdated { project, .. } | StreamEvent::Thumb { project, .. } => Some(project),
            StreamEvent::RunUpdated { run } => {
                return self.showing.as_ref().is_none_or(|showing| showing.hears(run))
                    && run.project_id.as_deref().is_none_or(|id| project::readable(&self.api, id));
            }
            _ => None,
        };
        project_id.is_none_or(|id| self.showing.as_ref().is_some_and(|showing| showing.includes(id)) && project::readable(&self.api, id))
    }

    /// Takes in whatever else has arrived: a run is sent once, as it is now, and nothing waits behind
    /// a busy run. `None` once Calcifer is going.
    fn arrived(&mut self) -> Option<()> {
        loop {
            match self.runs.try_recv() {
                Ok((id, event)) => self.owe(id, &event),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Lagged(_)) => self.fell_behind(),
                Err(TryRecvError::Closed) => return None,
            }
        }
        loop {
            let Some(said) = self.said.as_mut() else { return Some(()) };
            match said.try_recv() {
                Ok(event) => self.receive_live(event),
                Err(TryRecvError::Empty) => return Some(()),
                Err(TryRecvError::Lagged(_)) => self.fell_behind(),
                Err(TryRecvError::Closed) => return None,
            }
        }
    }

    /// Owes `id` an update unless `event` is a log line that warns of nothing or byte growth, or it is owed one already. A
    /// run's lifecycle also moves its machine's running and queued counts.
    fn owe(&mut self, id: RunId, event: &Event) {
        self.machines_stale |= self.machines_changed.is_some() && matches!(
            event,
            Event::Created { .. }
                | Event::Queued { .. }
                | Event::InProgress { .. }
                | Event::Completed { .. }
                | Event::Failed { .. }
                | Event::Canceled { .. }
        );
        // A warning in its log is said on its record (`Calcifer::record`): the rest of its log is not.
        let shown = match event {
            Event::Log { level, .. } => crate::warns(level),
            Event::OutputDelta { checkpoint: None, .. } => false,
            _ => true,
        };
        if shown && !self.owed.contains(&id) {
            self.owed.push_back(id);
        }
    }

    /// Enqueues `event`, collapsing `pending` to a single `Resync` if the queue reaches `PENDING_MAX`.
    fn push_pending(&mut self, event: StreamEvent) {
        if matches!(event, StreamEvent::Resync) {
            self.resync();
            return;
        }
        if self.pending.len() >= PENDING_MAX {
            self.fell_behind();
            return;
        }
        self.pending.push_back(event);
    }

    /// Something was skipped: the client reads again, and so does this, of the machines.
    fn fell_behind(&mut self) {
        self.machines_stale = self.machines_changed.is_some();
        self.resync();
    }

    fn resync(&mut self) {
        self.pending.clear();
        self.pending.push_back(StreamEvent::Resync);
    }

    /// `id` as it is now; none when it is gone, or can't be read, which says `resync`.
    fn run(&mut self, id: &RunId) -> Option<StreamEvent> {
        let calcifer = &self.api.calcifer;
        let row = match calcifer.run_store(id.as_str()).and_then(|store| store.run(id.as_str())) {
            Ok(Some(row)) => row,
            Ok(None) => return None,
            Err(e) => {
                warn!(run = %id, "the events stream cannot read the run: {e}");
                self.resync();
                return None;
            }
        };
        // Check stream interest and vault readability on the row already read before loading the full run record (cl-1399 WL-6).
        let project_id = crate::project_of(&row).map(|(id, _)| id);
        if self.showing.as_ref().is_some_and(|showing| !showing.hears_project(project_id.as_deref())) {
            return None;
        }
        if project::vault::require_path(&row.out_dir).is_err() {
            return None;
        }
        match calcifer.record(&row) {
            Ok(run) if self.showing.as_ref().is_some_and(|showing| !showing.hears(&run)) => None,
            Ok(run) => Some(StreamEvent::RunUpdated { run: Box::new(run) }),
            Err(e) => {
                warn!(run = %id, "the events stream cannot read the run: {e}");
                self.resync();
                None
            }
        }
    }

    /// Owes each machine that differs from the list as last told, and each that left it.
    async fn list_machines(&mut self) {
        let _took = crate::took::Took::new("events_machines");
        // What a machine does for the projects this page shows, unlocked, is theirs to see: never another's.
        let projects: Vec<String> = self.showing.as_ref().map(Showing::projects).unwrap_or_default().into_iter()
            .filter(|id| project::readable(&self.api, id))
            .collect();
        for project in &projects {
            if self.api.calcifer.project_store(project).and_then(|store| store.working("local")).is_ok_and(|n| n > 0) {
                self.api.machines.follow_project(project);
            }
        }
        let now = match listed(&self.api.machines, &projects).await {
            Ok(now) => now,
            Err(e) => {
                warn!("the events stream cannot list the machines: {}", e.message);
                return self.resync();
            }
        };
        for (name, machine) in &now {
            if self.shown.get(name) != Some(machine) {
                let machine = Box::new(machine.clone());
                self.push_pending(StreamEvent::MachineUpdated { machine });
            }
        }
        let removed: Vec<String> = self.shown.keys().filter(|name| !now.contains_key(*name)).cloned().collect();
        for name in removed {
            self.push_pending(StreamEvent::MachineRemoved { name });
        }
        self.shown = now;
    }
}

async fn stopping(stop: &mut watch::Receiver<bool>) {
    let _ = stop.wait_for(|stop| *stop).await;
}

fn frame(event: &StreamEvent) -> sse::Event {
    sse::Event::default().data(serde_json::to_string(event).expect("an event serializes"))
}

/// The machines a list shows now, by name, from what Calcifer holds (no Hub is asked).
async fn listed(machines: &Arc<Machines>, projects: &[String]) -> Result<HashMap<String, Machine>, Error> {
    let list = machines.list_for(false, projects).await?;
    Ok(list.machines.into_iter().map(|m| (m.name.clone(), m)).collect())
}

#[cfg(test)]
#[path = "events_tests.rs"]
mod tests;
