//! Calcifer, the controller daemon's core: the outbox of runs and their followers over Calcifer's
//! store.
//!
//! Every unsettled run has one driver task. It waits for a machine with an endpoint, writes the
//! run's inputs, crosses the send boundary (one transaction against a cancel) and sends the run
//! under its id, or attaches first when it may already be there. The machine's first frame is
//! its acceptance. From then on, the task follows the run from the durable cursor to its outcome.
//! A Calcifer that stops leaves accepted work running; the next one resumes each run from the
//! cursor.
#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
mod access;
mod maintenance_source;
mod api;
mod artifacts;
mod coming;
mod compaction;
mod compute_machine;
mod cozy;
mod display_label;
mod doing;
mod elsewhere;
mod enhance;
mod eta;
mod events;
mod files;
mod hosted;
mod hub;
mod health;
mod kept;
mod lanes;
mod link;
mod local;
mod loopback;
mod tools;
pub use tools::{Say, prefetch};
mod gpu_use;
mod machines;
mod machine_client;
mod outputs;
mod owed;
mod packages_store;
mod page;
pub use page::notices;
mod placement;
mod plan;
mod prefetch;
mod previews;
mod rc;
pub(crate) mod private_io;
mod play;
mod project;
mod prompts_route;
mod rentals;
mod responses;
mod router;
mod runs;
pub mod serve;
mod settings;
mod slow;
mod stages;
mod state;
mod store;
mod toolbox;
mod took;
mod update;
mod vlm;

use std::{
    collections::{BTreeMap, HashMap, HashSet, VecDeque},
    io::{Read as _, Write as _},
    path::{Path, PathBuf},
    pin::Pin,
    sync::{Arc, Mutex, OnceLock, Weak},
    task::{Context, Poll},
    time::{Duration, Instant},
};

use ::api::{
    calcifer::{Event, On, OutputText, Progress, Reason, Run, Stalled, StagedInput, Status as RunStatus, SubmitRun, Submitted, Warning},
    config::Origin,
    ids::{Digest, RunId},
    machine as v1,
};
use sha2::{Digest as _, Sha256};
use tokio::{
    sync::{Notify, broadcast, watch},
    task::JoinSet,
};
use futures_util::{Stream, StreamExt as _};
use tracing::warn;

use link::{Link, LinkError};
use store::{Acceptance, Batch, MachineRow, NewRun, RunJournal, RunRow, State, Store, StoreError};
use update::Before;

#[derive(Debug, thiserror::Error)]
pub(crate) enum Error {
    #[error(transparent)]
    Store(#[from] StoreError),
    #[error("{0}")]
    Invalid(String),
    #[error("Cozy couldn't prepare the input {path}: {message}")]
    Input { path: PathBuf, message: String },
    /// Refused at submit, before anything is recorded.
    #[error("{0}")]
    Refused(::api::error::Error),
}

#[cfg(test)]
type Unnoted = tokio::sync::Mutex<()>;
#[cfg(not(test))]
type Unnoted = ();

pub(crate) struct Calcifer {
    store: Store,
    /// Active owner routing only. Never serialized or used for public numeric lookup. `live` is never taken with it held.
    run_owners: Mutex<HashMap<String, Option<project::RunOwner>>>,
    /// Open projects by id, held weakly: a project closes once nothing of it is active (`release_run`).
    project_owners: Mutex<HashMap<String, project::OpenProject>>,
    /// Projects whose last lock ended their work, which they didn't say then (`end_unrecorded`).
    ended_by_lock: Mutex<HashMap<String, EndedByLock>>,
    /// The runs whose asker waits for their answer here, as a prompt's rewrite, each with the machine it was placed on last (empty: none yet).
    /// One that no machine can run any more is refused, for its asker to go on, and doesn't wait where nobody sees it (cl-1799).
    pub(crate) awaited: Mutex<HashMap<RunId, String>>,
    /// Whose pictures a plan's shot is about to take over (`Taking`).
    taken: Mutex<Taken>,
    /// While a test holds it, a run is recorded and whoever asked for it hasn't noted that yet.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) unnoted: Unnoted,
    /// While a test holds it, what was canceled has ended in its walk, and the walk that's saved doesn't say so yet.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) unsaved: Unnoted,
    /// While a test holds it, a lock has canceled its project's runs, and nothing else of what goes on there.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) unstopped: Unnoted,
    inputs: PathBuf,
    events: broadcast::Sender<(RunId, Event)>,
    live: Mutex<HashMap<RunId, Live>>,
    drivers: Mutex<HashMap<RunId, Driver>>,
    /// Each run's drivers whose tasks are going, kept by the tasks themselves (`Driving`): what a run's writes into its project count of
    /// it. One stopped (`retire_project`) may still be ending as the next begins.
    driving: Mutex<HashMap<RunId, usize>>,
    /// Runs a lock settled here because their machine didn't answer (cl-1064): their drivers, blocked on it, write nothing, so they
    /// hold no lock (`writing_into`). Each goes as its driver ends.
    let_go: Mutex<HashSet<RunId>>,
    /// Its own runs that can't be canceled any more (`past_cancel`).
    past_cancel: Mutex<HashSet<RunId>>,
    /// Runs told to cancel whose request is still to be kept: a project's edit held its writer when it asked.
    canceling: Mutex<HashSet<String>>,
    /// Queued runs told to cancel on their machine to go to another that finishes them sooner (cl-1073), by id: where each goes.
    moving: Mutex<HashMap<RunId, String>>,
    /// The runs whose project's folder was moved as they went (`moved_from_under`), and when that was seen: one that leaves its machine's
    /// line later has its files where the project is open now, as it waits there for the folder.
    left_behind: Mutex<HashMap<RunId, i64>>,
    machines: Mutex<HashMap<String, Machine>>,
    tasks: Mutex<JoinSet<()>>,
    /// Orders staging a run's inputs against deleting a settled run's.
    staging: Mutex<()>,
    /// The object each machine is being written, one Write at a time.
    writing: Mutex<HashMap<(String, Digest), Turn>>,
    /// What goes to machines ahead of the runs that will read it (`carry_ahead`), behind every run's carry.
    ahead: Ahead,
    doings: doing::Doings,
    /// Told each time a machine's row or what Calcifer heard of it may have changed.
    machines_changed: watch::Sender<()>,
    exports: outputs::Exports,
    /// Each machine's warm set as it last reported it, and as this Calcifer since sent it.
    warm: Mutex<HashMap<(Option<String>,String), Vec<v1::WarmItem>>>,
    /// Each machine's runs whose downloads wait behind other runs' (`observe_downloads`), by id, with what each says.
    behind: Mutex<HashMap<String, HashMap<String, String>>>,
    /// Active remote artifact leases and stays locations (`REMOTE_ARTIFACTS_V1`).
    artifact_leases: Mutex<artifacts::ArtifactRegistry>,
    /// The machines and their Hubs, which mint what a send carries to its Hub.
    granting: OnceLock<Weak<machines::Machines>>,
    /// The API that opens a closed project again when its journal is asked for.
    api: OnceLock<Weak<api::Api>>,
    /// Closed: work in a blocking thread (resume, the start's prune) stops at its next step, and nothing more is spawned.
    closed: std::sync::atomic::AtomicBool,
    /// When this Calcifer opened its store (Unix ms).
    /// Since when it can have heard from a machine: its start, or this computer's waking.
    opened_ms: std::sync::atomic::AtomicI64,
}

/// Calcifer's own run, as its work holds it.
#[derive(Clone)]
pub(crate) struct Here {
    calcifer: Arc<Calcifer>,
    pub(crate) id: RunId,
}

impl Here {
    /// A line of the run's log, said as the work goes: a warning, which every follower shows.
    pub(crate) fn say(&self, message: &str) {
        match self.calcifer.with_run_store(self.id.as_str(), |store| store.note(self.id.as_str(), "warning", message)) {
            Ok(events) => self.calcifer.publish(&self.id, events),
            Err(e) => warn!(run = %self.id, "{message}: unrecorded: {e}"),
        }
    }

    /// `work` of the run, which can be stopped at `row` while it lasts: the run is canceled then as anywhere, and Err says so. What follows
    /// `work` never begins then, also if both came at the same moment.
    pub(crate) async fn stopped_at<T>(&self, row: &doing::Listed<&Calcifer>, work: impl Future<Output = Result<T, ::api::error::Error>>) -> Result<T, ::api::error::Error> {
        tokio::pin!(work);
        let done = tokio::select! {
            biased;
            () = row.stopped() => None,
            done = &mut work => Some(done),
        };
        if !row.asked() && let Some(done) = done {
            return done;
        }
        match self.calcifer.cancel(&self.id) {
            Ok(_) => Err(::api::error::Error::new(::api::error::Kind::Conflict, "canceled", "canceled")),
            Err(e) => {
                self.say(&format!("It couldn't be canceled: {e}"));
                match done { Some(done) => done, None => work.await }
            }
        }
    }
}

/// A turn to write one object to one machine, and the number of the run whose turn it is.
type Turn = Arc<(tokio::sync::Mutex<()>, Mutex<u64>)>;

/// A cancel asked inside a project's edit, until that edit ends: its run's driver cancels it at its machine meanwhile, and looks again
/// once it ends, committed or not.
struct Canceling {
    calcifer: Arc<Calcifer>,
    id: RunId,
}

impl Canceling {
    fn new(calcifer: &Arc<Calcifer>, id: &RunId) -> Self {
        lock(&calcifer.canceling).insert(id.as_str().to_owned());
        calcifer.wake(id);
        Self { calcifer: calcifer.clone(), id: id.clone() }
    }
}

impl Drop for Canceling {
    fn drop(&mut self) {
        lock(&self.calcifer.canceling).remove(self.id.as_str());
        self.calcifer.wake(&self.id);
    }
}

/// What a run's wait is for: what acts on a wait (whether it stalled, whether it waits for a rental) reads this, never its words.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum WaitKind {
    #[default]
    Other,
    /// GPUs another run or its machine's own work holds, as its machine said (`Live::gpus`).
    Gpus,
    /// A rental ordered for it, until its machine is named.
    Renting,
    /// Its prompt's rewrite (`Live::rewriting`).
    Rewriting,
}

/// The rewrite of a run's prompt that it waits for.
struct Rewrite {
    machine: String,
    /// `Rewriting::key`.
    key: String,
    /// What rewrites it, as a person reads it.
    by: String,
}

impl Rewrite {
    /// What its run says until the rewrite's own run is somewhere.
    fn waits(&self) -> String {
        format!("waiting for {} to rewrite your prompt", self.by)
    }

    /// What its run says with the rewrite's own run in `stage`; none for a stage that tells nothing of it.
    fn said(&self, stage: &str) -> Option<String> {
        let by = &self.by;
        match stage.rsplit(" / ").next().unwrap_or_default() {
            "answering" | "thinking" => Some(format!("{by} is rewriting your prompt")),
            stage if stage.starts_with("loading ") => Some(format!("loading {by} to rewrite your prompt")),
            _ => None,
        }
    }
}

/// What a run is doing now, never stored: the latest of each live event, the stage moving
/// bytes with its last few seconds of (when, bytes moved): its rate, and what says its time left.
#[derive(Default)]
struct Live {
    waiting: Option<String>,
    /// What `waiting` is a wait for, which what acts on it reads: its words are only shown (xs-215).
    waits_for: WaitKind,
    /// The rewrite of its prompt, while `waiting` is that wait (`WaitKind::Rewriting`).
    rewriting: Option<Rewrite>,
    /// The GPUs it waits for, while `waiting` is that wait, as its machine said it (cl-1247).
    gpus: Option<::api::calcifer::GpuWait>,
    /// Its place in its machine's line while it waits there, as the machine says it (1 next).
    place: Option<u32>,
    progress: Option<Progress>,
    moving: (String, VecDeque<(Instant, u64)>),
    clock: Option<eta::Clock>,
    /// What its machine quoted as it was sent, which its clock takes.
    quoted: Option<eta::Quoted>,
    /// What its log has warned of while it goes, each once: its record says them with its own warnings.
    warned: Vec<String>,
    /// What its function is known to take on its card and lane (`slow`), once worked out; the stages it entered and when, on its
    /// machine's clock; the GPUs it was granted; whether it said it is slow, and when that was last asked.
    bar: Option<slow::Bar>,
    barred: bool,
    entered: Vec<(String, i64)>,
    width: u32,
    /// Physical machine GPU indices most recently granted to this run via live `GpuAllocation` / `RunState` events.
    gpu_indices: Vec<u32>,
    slow_said: bool,
    slow_asked: Option<Instant>,
    /// The last wait its machine named that its log kept (`wait_said`).
    said_wait: Option<String>,
    /// What its log said last of its files that its machine had already (`write_inputs`).
    said_reused: Option<String>,
    /// What its text outputs said so far, and thought, while it runs (xs-209). All of it is one attempt's answer: `attempt`, the first
    /// that said so. `kept`: how much of each its journal has, for the next Calcifer should this one die (cl-1500). `unwritten`: its
    /// journal couldn't be written once, as Calcifer's log says.
    words: Words,
    /// Its machine said that there are no more.
    words_ended: bool,
    kept: BTreeMap<Speaker, usize>,
    unwritten: bool,
    attempt: u32,
    /// The calls it's writing, as its machine says them. Never kept.
    calling: Vec<v1::Calling>,
    /// Monotonic sequence counter for committed `Event::OutputTextDelta` notifications on this run.
    text_seq: u64,
    /// Whether this unsettled run was submitted as a speculative prompt-enhancement rewrite (`cl-1855`).
    speculative_rewrite: bool,
    /// Whether this unsettled run has been granted a GPU on its current machine (`cl-1855`).
    had_gpu: bool,
}

impl Live {
    fn kept(&self, speaker: &Speaker) -> usize {
        self.kept.get(speaker).copied().unwrap_or(0)
    }

    /// Whether an eighth of what its journal has of `speaker`'s words waits, or 256 bytes: an answer cut short keeps nearly all of what
    /// was read, and a long one isn't written down word by word.
    fn due(&self, speaker: &Speaker) -> bool {
        let kept = self.kept(speaker);
        self.words[speaker].len() - kept >= (kept / 8).min(256)
    }

    /// What it said that its journal hasn't.
    fn unkept(&self) -> Option<store::Unkept> {
        let pieces: Vec<_> = (self.words.iter().map(|(speaker, words)| (speaker, self.kept(speaker), words)))
            .filter(|(_, at, words)| words.len() > *at)
            .map(|(speaker, at, words)| (speaker.clone(), at, words[at..].to_owned()))
            .collect();
        (!pieces.is_empty()).then(|| store::Unkept { attempt: self.attempt, anew: self.kept.is_empty(), pieces })
    }

    /// It waits no more: what it waited for goes with its words. Returns the words it had.
    fn waits_no_more(&mut self) -> Option<String> {
        self.waits_for = WaitKind::Other;
        self.gpus = None;
        self.waiting.take()
    }
}

/// Whose words they are: an output, an item of it, and whether they are what it thought before it answered.
type Speaker = (String, u32, bool);
type Words = BTreeMap<Speaker, String>;

/// The item an output's words are: a list's by its place in it.
fn item_of(output: &str, index: u32) -> String {
    match index {
        0 => output.to_owned(),
        n => format!("{output}/{n}"),
    }
}

/// Words of `attempt` that begin at byte `at` of what `speaker` said, as its followers hear them.
fn heard_as(
    (output, index, thinking): &Speaker,
    attempt: u32,
    at: usize,
    delta: String,
    sequence: u64,
) -> Event {
    let (output_index, item_id, at) = (index.saturating_sub(1), item_of(output, *index), at as u64);
    match thinking {
        true => Event::ReasoningTextDelta {
            attempt,
            output_index,
            item_id,
            delta,
            byte_offset: at,
        },
        false => Event::OutputTextDelta {
            attempt,
            output_index,
            item_id,
            delta,
            part_index: Some(0),
            sequence: Some(sequence),
            byte_offset: Some(at),
        },
    }
}

/// See [`Calcifer::hold`].
pub(crate) struct Hold(tokio::task::JoinHandle<()>);

impl Hold {
    /// Its machine let go, or is gone.
    pub(crate) fn over(&self) -> bool {
        self.0.is_finished()
    }
}

impl Drop for Hold {
    fn drop(&mut self) {
        self.0.abort();
    }
}

fn writing(v1::Calling { index, name, arguments }: v1::Calling) -> Event {
    Event::CallWriting { index, name, arguments }
}

/// Its thinking and its words so far, whole, from where a follower opening now begins (xs-209).
fn spoken(live: &Live) -> Vec<Event> {
    let mut said: Vec<_> = live
        .words
        .iter()
        .filter(|(_, text)| !text.is_empty())
        .collect();
    said.sort_by_key(|((_, _, thinking), _)| !thinking);
    said.into_iter()
        .map(|(speaker, text)| heard_as(speaker, live.attempt, 0, text.clone(), 0))
        .collect()
}

/// A run's text outputs so far, as its record shows them.
fn texts(live: &Live) -> Vec<OutputText> {
    (live.words.iter().filter(|((_, _, thinking), _)| !thinking))
        .map(|((output, index, _), text)| OutputText {
            output: output.clone(),
            index: *index,
            text: text.clone(),
            ended: live.words_ended,
        })
        .collect()
}

/// What a run that ended partway had said, as its result would have held it: `{text: …}`, a list's as `{texts: […]}`. None: nothing.
fn unfinished(words: &Words) -> Option<v1::Json> {
    let mut result = serde_json::Map::new();
    for ((output, index, _), text) in words.iter().filter(|((_, _, thinking), text)| !thinking && !text.is_empty()) {
        let text = serde_json::Value::from(text.clone());
        match index {
            0 => drop(result.insert(output.clone(), text)),
            _ => {
                // A machine that said this output whole too is wrong about one of them: the whole one stands.
                let list = result.entry(output.clone()).or_insert_with(|| serde_json::json!([]));
                if let Some(list) = list.as_array_mut() {
                    list.push(text);
                }
            }
        }
    }
    (!result.is_empty()).then(|| v1::Json::parse(serde_json::Value::Object(result).to_string()).expect("a result is JSON"))
}

/// A log line at a level its followers are warned at, as `cozy run` says it.
pub(crate) fn warns(level: &str) -> bool {
    matches!(level, "warn" | "warning" | "error")
}

/// How often a running run's time left is said again as it counts down.
const ETA_EVERY: Duration = Duration::from_secs(1);
/// How often a running run is held to its bar (`slow`).
const SLOW_EVERY: Duration = Duration::from_secs(10);

/// A machine's connection, shared by its runs' drivers.
struct Machine {
    changed: watch::Sender<()>,
    link: Option<(store::Endpoint, Link)>,
    /// Runs are sent to one machine one at a time, in the order their drivers ask.
    sending: Arc<tokio::sync::Mutex<()>>,
}

/// How often a wait for a machine's answer says again how long it has lasted.
const RESAID: Duration = Duration::from_secs(5);
/// The most of one input a run's admission carries, and of all it carries (cl-1172): a photo, not a video; under the machine's
/// HTTP/2 stream window as base64, so it moves in the one round trip that admits the run.
const CARRIED_EACH: u64 = 512 << 10;

/// An object a machine lacks, as `Calcifer::lacking_to` sends it: its digest, length, the file it is, its name in what's said (a run's field,
/// else its digest) and what the machine held of it.
struct Lacking {
    digest: Digest,
    length: u64,
    path: PathBuf,
    name: String,
    held: v1::Ranges,
    /// `path` is a run's own name for it (`stage`), no file of the project's or of a person's.
    staged: bool,
}

/// [`project::put_right`] for a run's input `name`, staged at `path`. A damaged one ends its run: asked again, the same bytes would go again,
/// for good.
async fn put_right(digest: Digest, path: &Path, name: &str) -> Result<bool, LinkError> {
    let (path, name) = (path.to_owned(), name.to_owned());
    let right = tokio::task::spawn_blocking(move || project::put_right(&name, &path, &digest)).await.unwrap_or(Ok(false));
    right.map_err(|why| LinkError::Refused { code: why.code.clone(), message: project::inner(&why.message).to_owned(), remedy: why.remedy.clone(), next: why.next.clone() })
}

/// How a carry lands what a machine lacks (`Calcifer::lacking_to`).
#[derive(Clone, Copy)]
struct Carry {
    /// The most of an object that goes in one `PUT /v1/objects` with the rest: a larger one goes alone.
    batched_each: u64,
    /// A larger one's parts in flight side by side, and the most one carries (`Link::write`).
    lanes: usize,
    part: u64,
    /// Speculative prefetch upload that must not reset a rental's idle clock.
    background: bool,
}

/// A run's carry: as fast as its link takes it.
const RUN: Carry = Carry {
    batched_each: 64 << 20,
    lanes: link::UPLOAD_LANES,
    part: link::PART,
    background: false,
};
/// A guess's carry: a part of 1 MiB at a time, in ranges the machine keeps as they land. What it has handed to its connections when a
/// run's carry cuts it still goes, and what of that hasn't landed when it goes on is sent again: cut once with four 6 MB parts in
/// flight, a 24.4 MB picture took 35.4 MB of a 16 Mbit/s uplink (44242484131). A part at a time bounds both by 1 MiB.
const AHEAD: Carry = Carry {
    batched_each: 1 << 20,
    lanes: 1,
    part: 1 << 20,
    background: true,
};

/// A file a box's guess reads (cl-1123), carried ahead to the machine its render would go to (`Calcifer::carry_ahead`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AheadFile {
    /// Its project: the execution scope it lands in there, as its run's inputs do (`private_io::execution_link`).
    pub project: project::Located,
    /// Its project's folder and the boxes whose guesses read it, as what's said of it names them.
    pub folder: String,
    pub boxes: Vec<String>,
    /// Its project is encrypted.
    pub encrypted: bool,
    pub input: StagedInput,
}

/// What goes to machines ahead of the runs that will read it (cl-1123; Paul, 11-18: "if I open a node, and it has a video that is a
/// reference video that is like 100MBs, uploading that to the remote machine will take a few minutes … so pre-loading files on the
/// machine makes sense as well"): each machine's guesses' files, behind every run's carry, as they share this computer's uplink.
struct Ahead {
    /// Runs' carries going now, on any machine (`carrying`): a guess's carry waits while one goes, and stops when one begins.
    runs: watch::Sender<usize>,
    /// By machine: what its guesses read now, which its carrier lands there (`carry_ahead_to`).
    wanted: Mutex<HashMap<String, watch::Sender<Vec<AheadFile>>>>,
    /// Machines whose last carry ahead failed: carried again at the next word of their guesses, even an unchanged one.
    failed: Mutex<HashSet<String>>,
}

impl Default for Ahead {
    fn default() -> Self {
        Self { runs: watch::channel(0).0, wanted: Mutex::default(), failed: Mutex::default() }
    }
}

/// A run's carry going (`Calcifer::carrying`): a guess's waits until it ends.
struct Carrying<'a>(&'a watch::Sender<usize>);

impl Drop for Carrying<'_> {
    fn drop(&mut self) {
        self.0.send_modify(|going| *going -= 1);
    }
}

/// What a machine's guesses read, by project and file: what a change of it is.
fn ahead_keys(files: &[AheadFile]) -> HashSet<(&str, Digest)> {
    files.iter().map(|file| (file.project.id.as_str(), file.input.digest)).collect()
}

/// Whether `held` is all `length` bytes: an empty object's ranges can't say so, so it is always sent (one empty PUT).
fn whole(held: &v1::Ranges, length: u64) -> bool {
    length > 0 && v1::held_bytes(held) >= length
}
const CARRIED_TOTAL: u64 = 640 << 10;
/// How soon a machine answering an internal failure about a run is asked again, at first and at most. Only its journal settles the run.
const BROKEN_ASKED_FIRST: Duration = Duration::from_secs(5);
const BROKEN_ASKED_MOST: Duration = Duration::from_secs(60);
fn same_warm(left:&v1::WarmItem,right:&v1::WarmItem)->bool {
    let mut left=left.clone();let mut right=right.clone();
    left.holds.clear();left.held_back.clear();right.holds.clear();right.held_back.clear();left==right
}

/// How long a run goes without moving before its record says so, with what that costs.
/// How often a slow run's progress is polled, never a stall deadline.
/// How a run of a locked or locking project is said outside it (cl-1130): never by its key or number, which are its project's.
pub(crate) const LOCKED_RUN: &str = "a locked project's run";
/// How a run of one project says a run of another (cl-1130): projects keep apart, so never by its key or number.
const ANOTHER_RUN: &str = "another project's run";
/// How often a run waiting behind other runs' downloads says its progress moved with theirs: well inside the
/// minute a follower waits before it says "no progress".
const LINE_MOVED_MS: i64 = 30_000;

/// What `downloads` have fetched of what they have to, together, in steps of a hundredth: so often it's said anew. None: nobody knows yet.
fn fetched<'a>(downloads: impl IntoIterator<Item = &'a v1::Operation>) -> Option<(u64, u64)> {
    let (mut done, mut total) = (0, 0);
    for op in downloads {
        done += op.bytes_done.min(op.bytes_total);
        total += op.bytes_total;
    }
    (total > 0).then(|| (total / 100 * (done * 100 / total), total))
}

/// Why a driver's step stopped short of its run's end.
#[derive(Debug)]
enum Stop {
    /// No connection to the machine could be made.
    Unreachable(String),
    /// Connected, but the machine's answer broke off or was not one: it is busy, not unreachable.
    Unanswered(String),
    /// The machine answers an internal failure of its own.
    Broken(String, String),
    /// The machine refuses this controller's key; `cozy machine authorize` there admits it.
    Unauthorized(String),
    /// Something besides the machine holds the run (its Hub, Calcifer's store), said as it is.
    Waiting(String),
    /// Another program has its project's records open, said as it is.
    Held(String),
    Refused(Reason),
    Released(String),
    /// The machine answered that it has no record of the run.
    Lost,
}

/// What a run says whose project's folder is gone for a moment.
const FOLDER_AWAY: &str = "waiting for its project's files";
/// Why a run waits whose project was let go, as its folder isn't where it was open.
const LET_GO: &str = "waiting until its project is opened";

impl Stop {
    /// What `error` means for a run whose project's files it's about: a folder that's gone, if only for a moment, is waited for.
    fn unopened(error: ::api::error::Error, origin: &str) -> Self {
        let error = error.into_inner();
        match error.code.as_str() {
            "file_held" => Stop::Held(error.message),
            private_io::MOVED_AWAY => Stop::Waiting(FOLDER_AWAY.into()),
            _ => Stop::Refused(Reason { code: error.code, message: error.message, origin: origin.into(), ..Default::default() }),
        }
    }
}

impl From<LinkError> for Stop {
    fn from(e: LinkError) -> Self {
        match e {
            LinkError::Refused { code, message, remedy, next } => {
                let message = remedy.into_iter().fold(message, |said, remedy| format!("{said}; {remedy}"));
                Stop::Refused(Reason { code, message, next, ..Default::default() })
            }
            LinkError::Released(message) => Stop::Released(message),
            LinkError::NoRun => Stop::Lost,
            LinkError::NotFound => Stop::Unanswered("the machine has no record of this run".into()),
            LinkError::Unreachable(message) => Stop::Unreachable(message),
            LinkError::Unauthorized(message) => Stop::Unauthorized(message),
            e @ LinkError::Unanswered(_) => Stop::Unanswered(e.to_string()),
            LinkError::Held(message) => Stop::Held(message),
            LinkError::Full(message) => Stop::Waiting(message),
            LinkError::Broken { code, message } => Stop::Broken(code, message),
        }
    }
}

impl From<StoreError> for Stop {
    fn from(e: StoreError) -> Self {
        Stop::Waiting(format!("Cozy couldn't save this run's progress: {e}"))
    }
}

/// A lock that ended its project's work, which the project couldn't take down then (`Calcifer::end_unrecorded`).
struct EndedByLock {
    lock: String,
    /// The project says so, and only Calcifer's own note of it is left.
    said: bool,
}

/// The one task that drives a run here: what wakes it, and what stops it where it stands.
struct Driver {
    wake: Arc<Notify>,
    task: tokio::task::AbortHandle,
}

/// A driver's task going (cl-1060), gone with the task however it ends: an entry in `drivers` whose task ended counts for nothing.
pub(crate) struct Driving {
    calcifer: Arc<Calcifer>,
    id: RunId,
}

impl Drop for Driving {
    fn drop(&mut self) {
        if let std::collections::hash_map::Entry::Occupied(mut going) = lock(&self.calcifer.driving).entry(self.id.clone()) {
            *going.get_mut() -= 1;
            if *going.get() == 0 { going.remove(); }
        }
        lock(&self.calcifer.let_go).remove(&self.id);
        crate::project::vault::stir();
    }
}

/// The machines with a run in `store` not yet settled, and their names for each.
fn unsettled_by_machine(store: &impl store::RunJournal, which: impl Fn(&store::RunRow) -> bool) -> Result<BTreeMap<String, Vec<String>>, Error> {
    let mut machines: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for id in store.unsettled()? {
        if let Some(row) = store.run(id.as_str())?.filter(&which) && let Some(machine) = row.machine.clone() {
            machines.entry(machine).or_default().push(row.sent_id().as_str().to_owned());
        }
    }
    Ok(machines)
}

/// A project's unsettled runs on `$machine`, which doesn't answer, each settled canceled through `$store` (cl-1064): the
/// project's own store, or a lock's transition's (cl-1259), whose journal methods are the same. Its driver let go, its events
/// published; the machine cancels each when it next answers, before anything else is sent to it. Its numbers.
macro_rules! cancel_unanswered {
    ($calcifer:expr, $store:expr, $machine:expr) => { cancel_unanswered!($calcifer, $store, $machine, |_: &store::RunRow| true) };
    ($calcifer:expr, $store:expr, $machine:expr, $which:expr) => {{
        let (calcifer, store, machine, which) = ($calcifer, $store, $machine, $which);
        let mut canceled = vec![];
        for id in store.unsettled()? {
            let Some(row) = store.run(id.as_str())? else { continue };
            if row.machine.as_deref() != Some(machine) || !which(&row) { continue; }
            let mut events = store.cancel_for_lock(id.as_str())?;
            events.extend(store.cancel_unanswered(id.as_str(), machine, "machine_not_answering", "the project was locked", &|id| calcifer.unkept(id))?);
            if lock(&calcifer.driving).contains_key(&id) { lock(&calcifer.let_go).insert(id.clone()); }
            calcifer.publish(&id, events); calcifer.wake(&id); canceled.push(row.number);
        }
        Ok(canceled)
    }};
}

/// The searches under way for a plan's shot, and the films of those whose run it doesn't know yet: one may have found somebody by then.
#[derive(Default)]
struct Taken {
    searches: HashSet<RunId>,
    films: Vec<String>,
}

impl Taken {
    fn known(&mut self, film: &str) {
        if let Some(at) = self.films.iter().position(|one| one == film) { self.films.swap_remove(at); }
    }
}

/// Pictures a plan's shot has looked for in `film`: they stay until it has them, and go then, whatever became of the search.
pub(crate) struct Taking { calcifer: Arc<Calcifer>, film: String, search: std::sync::OnceLock<RunId> }

impl Taking {
    pub(crate) fn film(&self) -> &str { &self.film }

    /// Before the search is asked for.
    pub(crate) fn new(calcifer: &Arc<Calcifer>, film: &str) -> Arc<Self> {
        lock(&calcifer.taken).films.push(film.to_owned());
        Arc::new(Self { calcifer: calcifer.clone(), film: film.to_owned(), search: Default::default() })
    }

    pub(crate) fn began(&self, search: &RunId) {
        if self.search.set(search.clone()).is_err() { return }
        let mut taken = lock(&self.calcifer.taken);
        taken.searches.insert(search.clone());
        taken.known(&self.film);
    }
}

impl Drop for Taking {
    fn drop(&mut self) {
        let Some(search) = self.search.get() else { return lock(&self.calcifer.taken).known(&self.film) };
        lock(&self.calcifer.taken).searches.remove(search);
        // What lands later goes as it lands (`found_late`).
        let found = self.calcifer.with_run_store(search.as_str(), |store| store.run(search.as_str())).ok().flatten();
        found.filter(|run| run.state == State::Settled).iter().for_each(|run| self.calcifer.forget_pictures(run));
    }
}

impl Calcifer {
    /// Opens Calcifer's home (`~/.cozy/calcifer`) and resumes every run it owes.
    pub(crate) fn open(home: &Path) -> Result<Arc<Self>, Error> {
        let store = Store::open(&home.join("state.db"))?;
        let projects = Instant::now();
        project::vault::index_roots(store.project_roots()?);
        tracing::info!(target: "cozy.service_health", step = "store_projects", ms = projects.elapsed().as_millis() as u64, "started");
        // A run outside any project stages its inputs here; a project's run in the project (`ProjectStore::input_root`).
        let inputs = home.join("inputs");
        std::fs::create_dir_all(&inputs).map_err(|e| Error::Input {
            path: inputs.clone(),
            message: e.to_string(),
        })?;
        let calcifer = Arc::new(Self {
            store,
            run_owners: Mutex::default(),
            project_owners: Mutex::default(),
            ended_by_lock: Mutex::default(),
            awaited: Mutex::default(),
            taken: Mutex::default(),
            unnoted: Default::default(),
            unsaved: Default::default(),
            unstopped: Default::default(),
            inputs,
            events: broadcast::channel(4096).0,
            live: Mutex::default(),
            drivers: Mutex::default(),
            driving: Mutex::default(),
            let_go: Mutex::default(),
            past_cancel: Mutex::default(),
            canceling: Mutex::default(),
            moving: Mutex::default(),
            left_behind: Mutex::default(),
            machines: Mutex::default(),
            tasks: Mutex::default(),
            staging: Mutex::default(),
            writing: Mutex::default(),
            ahead: Ahead::default(),
            doings: doing::Doings::default(),
            machines_changed: watch::channel(()).0,
            exports: outputs::Exports::default(),
            warm: Mutex::default(),
            behind: Mutex::default(),
            artifact_leases: Mutex::default(),
            granting: OnceLock::new(),
            api: OnceLock::new(),
            closed: std::sync::atomic::AtomicBool::new(false),
            opened_ms: std::sync::atomic::AtomicI64::new(store::now_ms()),
        });
        let runs = std::time::Instant::now();
        let maintenance: Vec<String> = calcifer.store.read(|conn| {
            let mut rows = conn.prepare("SELECT id FROM runs")?;
            Ok(rows.query_map([], |row| row.get(0))?.collect::<rusqlite::Result<_>>()?)
        })?;
        lock(&calcifer.run_owners).extend(maintenance.into_iter().map(|id| (id, None)));
        calcifer.sweep_inputs()?;
        tracing::info!(target: "cozy.service_health", step = "store_runs", ms = runs.elapsed().as_millis() as u64, "started");
        Ok(calcifer)
    }

    /// Takes up what an earlier Calcifer left: follows every unsettled run and exports every
    /// output still owed. Each goes on in its own task.
    pub(crate) fn resume(self: &Arc<Self>) -> Result<usize, Error> {
        let unsettled = self.store.unsettled()?;
        let resumed = unsettled.len();
        for id in unsettled.into_iter().take_while(|_| !self.closed()) {
            self.drive(id);
        }
        // Its own work, which stopped with the Calcifer that was doing it, is carried out again by `hub::jobs::resume`.
        self.export_outputs()?;
        Ok(resumed)
    }

    /// Ended machines past 90 days that went while no machine ended here go, beside the answers (`Store::prune_machines`), a few at a
    /// time, each write followed by a pause as long as it took: the writer is never held more than half the time.
    pub(crate) fn prune_ended_machines(&self) {
        while !self.closed() {
            let began = Instant::now();
            if !self.store.prune_machines(64).is_ok_and(|pruned| pruned > 0) { break; }
            std::thread::sleep(began.elapsed());
        }
    }

    /// Records a run Calcifer carries out itself (`Kind::Here`) under `key` as the ask `digest` names, kept whole (`job`), and
    /// starts `work` on it, which says what it does as it goes (`Here::say`) and answers the run's result. The same key again
    /// answers the recorded run and starts nothing; another ask under it is a conflict. Canceled, `work` is dropped where it
    /// stands. A Calcifer that stops under it leaves it to the next, which carries out its ask again (`hub::jobs::resume`).
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn here<F, Fut>(self: &Arc<Self>, project: Option<&str>, key: &str, digest: &str, target: String, task: store::Task, hub: &Origin, job: Vec<u8>, work: F) -> Result<Submitted, Error>
    where
        F: FnOnce(Here) -> Fut + Send + 'static,
        Fut: Future<Output = Result<serde_json::Value, ::api::error::Error>> + Send + 'static,
    {
        let journal = match project {
            Some(project) => store::RunStore::Project(self.project_store(project)?),
            None => store::RunStore::Maintenance(self.maintenance_store()),
        };
        // A job of Calcifer's lands nothing here (cl-1028).
        let out = match &journal {
            store::RunStore::Project(store) => project::landing(store.execution_scope().1),
            store::RunStore::Maintenance(_) => PathBuf::new(),
        };
        let new = NewRun {
            project: project.map(str::to_owned),
            id: RunId::mint(random()),
            kind: ::api::calcifer::Kind::Here,
            out_dir: out,
            target,
            hub: Some(hub.clone()),
            machine: None,
            pinned: true,
            spec: v1::RunSpec::default(),
            warnings: vec![],
            inputs: vec![],
            wants: None,
            agreed: None,
            stays: vec![],
            batch: String::new(),
            job: Some(job),
            task,
        };
        let (row, fresh) = self.submit_routed(&journal, key, digest, new)?;
        if fresh {
            self.publish(&row.id, self.with_run_store(row.id.as_str(), |store| store.events_after(row.id.as_str(), 0))?);
            self.start_here(row.id.clone(), work);
        }
        Ok(Submitted { run: self.record(&row)?, replay: !fresh, notes: vec![], preparing: false })
    }

    /// Carries out Calcifer's own run `id` again, as an earlier Calcifer left it (`hub::jobs::resume`).
    pub(crate) fn here_again<F, Fut>(self: &Arc<Self>, id: RunId, work: F)
    where
        F: FnOnce(Here) -> Fut + Send + 'static,
        Fut: Future<Output = Result<serde_json::Value, ::api::error::Error>> + Send + 'static,
    {
        self.start_here(id, work);
    }

    /// Starts `work` on Calcifer's own run `id`, settled as it ends or dropped when the run is canceled.
    fn start_here<F, Fut>(self: &Arc<Self>, id: RunId, work: F)
    where
        F: FnOnce(Here) -> Fut + Send + 'static,
        Fut: Future<Output = Result<serde_json::Value, ::api::error::Error>> + Send + 'static,
    {
        let me = self.clone();
        self.start_driver(id.clone(), |wake| async move {
            let _driving = me.driving(&id);
            if let Ok(Some(row))=me.with_run_store(id.as_str(),|store|store.run(id.as_str())) {
                if row.state==State::Settled {me.driver_done(&id);return;}
                if row.cancel_requested {me.ended_here(&id,Err(::api::error::Error::new(::api::error::Kind::Conflict,"canceled","canceled")));me.driver_done(&id);return;}
            }
            let canceled = async {
                loop {
                    wake.notified().await;
                    if me.with_run_store(id.as_str(), |store| store.run(id.as_str())).ok().flatten().is_none_or(|row| row.cancel_requested) {
                        return;
                    }
                }
            };
            let end = tokio::select! {
                // `canceled` alone hears the run's own wake.
                end = async {
                    Some(match me.scope_there(&id, &Notify::new()).await? {
                        Ok(scope) => private_io::context(scope, work(Here { calcifer: me.clone(), id: id.clone() })).await,
                        Err(error) => Err(error),
                    })
                } => end,
                () = canceled => Some(Err(::api::error::Error::new(::api::error::Kind::Conflict, "canceled", "canceled"))),
            };
            let anew = end.is_some_and(|end| !me.settled_here(&id, end));
            me.driver_done(&id);
            if anew { me.here_anew(id); }
        });
    }

    /// Settles Calcifer's own run `id` as its work ended: completed with its result, canceled, or failed with the refusal, which
    /// its result keeps whole as `error`. One that failed with its project's folder gone is taken up where that opens next. If the folder
    /// is back by now, only this run begins again, and what else goes on in the project does.
    pub(crate) fn ended_here(self: &Arc<Self>, id: &RunId, end: Result<serde_json::Value, ::api::error::Error>) {
        if !self.settled_here(id, end) { self.here_anew(id.clone()); }
    }

    /// Calcifer's own run `id` begins again after a pause, from its kept ask.
    fn here_anew(self: &Arc<Self>, id: RunId) {
        let me = self.clone();
        self.start_driver(id.clone(), |wake| async move {
            let _driving = me.driving(&id);
            me.waiting(&id, FOLDER_AWAY.into());
            Pause::default().wait(&wake, None).await;
            me.driver_done(&id);
            if let Some(api) = me.api() { hub::jobs::resume_run(api, id).await; }
        });
    }

    /// `ended_here`. False: the folder was gone for a moment, and the run is to begin again.
    fn settled_here(&self, id: &RunId, end: Result<serde_json::Value, ::api::error::Error>) -> bool {
        if end.is_err() && self.waits_for_folder(id) { return true; }
        if end.as_ref().is_err_and(|error| error.code == private_io::MOVED_AWAY) { return false; }
        let json = |value: &serde_json::Value| v1::Json::parse(value.to_string()).ok();
        let outcome = match end {
            Ok(result) => v1::Outcome { status: "succeeded".into(), result: json(&result), ..Default::default() },
            Err(error) => {
                let result = json(&serde_json::json!({ "error": error }));
                let error = error.into_inner();
                v1::Outcome {
                    status: if error.code == "canceled" { "canceled" } else { "failed" }.into(),
                    result,
                    reason: Some(Reason { code: error.code, message: error.message, next: error.next, origin: "calcifer".into(), ..Default::default() }),
                    ..Default::default()
                }
            }
        };
        match self.with_run_store(id.as_str(), |store| store.settle(id.as_str(), &outcome, 0)) {
            Ok(events) => self.publish(id, events),
            Err(e) => warn!(run = %id, "its end is unrecorded: {e}"),
        }
        lock(&self.live).remove(id);
        true
    }

    /// Stops every driver where it stands, as if the process ended. Machines keep their runs.
    pub(crate) fn close(&self) {
        self.closed.store(true, std::sync::atomic::Ordering::Release);
        lock(&self.tasks).abort_all();
        // resume and the prune go on in blocking threads the abort doesn't reach: they stop at their next step, and a write going
        // ends before this returns.
        self.store.settled_writes();
    }

    /// Whether Calcifer closed: work in a blocking thread stops at its next step.
    pub(crate) fn closed(&self) -> bool {
        self.closed.load(std::sync::atomic::Ordering::Acquire)
    }

    /// What a run waits for when the machine names the runs (`waiting_for`, by id): those runs by
    /// this controller's numbers ("waiting for run 38 to end"); None when it names none.
    pub(crate) fn waiting_for(&self,ids:&[String])->Option<String> {
        let scope=private_io::current();
        self.waiting_in(scope.as_ref().map(|scope|scope.storage.project_id.as_str()),ids)
    }
    /// A machine-wide view's: each run by the journal that owns it, Calcifer's or an open project's.
    pub(crate) fn machine_waiting_for(&self,ids:&[String])->Option<String> {
        self.waiting_named(ids,|id| Ok(self.active_run(id)))
    }
    fn waiting_in(&self,project:Option<&str>,ids:&[String])->Option<String> {
        self.waiting_named(ids,|id| match project {Some(project)=>self.project_store(project).and_then(|store|store.run(id)),None=>self.maintenance_store().run(id)})
    }
    fn waiting_named(&self,ids:&[String],run:impl Fn(&str)->store::Result<Option<RunRow>>)->Option<String> {
        let known:Vec<String>=ids.iter().filter_map(|id|run(store::calcifer_id(id)).ok().flatten().map(|row|self.named(&row))).collect();
        let others=(known.len()<ids.len()).then(||"other work".into());
        (!ids.is_empty()).then(||format!("waiting for {} to end",known.into_iter().chain(others).collect::<Vec<_>>().join(", ")))
    }

    pub(crate) fn maintenance_store(&self) -> &Store { &self.store }

    pub(crate) fn remember_maintenance_run(&self, id: &str) { lock(&self.run_owners).entry(id.into()).or_insert(None); }

    // Removed as project callers are moved to explicit scoped stores.
    pub(crate) fn store(&self) -> &Store { self.maintenance_store() }

    pub(crate) fn attach_project(self: &Arc<Self>, store: &project::ProjectStore) -> store::Result<bool> {
        let owner = store.owner();
        let ids:Vec<String>=store.read(|conn| {
            // By `runs_owed` and `outputs_unexported`, never every run (cl-1010).
            let mut stmt=conn.prepare(&format!("SELECT id FROM runs WHERE state<>'settled' AND owner=?1
                UNION SELECT id FROM runs WHERE id IN (SELECT outputs.run FROM outputs WHERE {}) AND owner=?1",store::OWED))?;
            Ok(stmt.query_map([store.project_id()],|row|row.get(0))?.collect::<rusqlite::Result<_>>()?)
        })?;
        let mut routes=lock(&self.run_owners);
        // One that was moved meanwhile and is open where it is now keeps its place, and one whose folder has gone is in nobody's way.
        // Asked in this order: no folder is, unless it has another owner, as everybody waits for this lock and a drive may never answer.
        if self.open_elsewhere(&owner) && !owner.in_place() { return Err(StoreError::ProjectMoved); }
        if ids.iter().any(|id|routes.get(id).is_some_and(|prior|match prior {Some(prior)=>!prior.same_view(&owner)&&prior.in_place(),None=>true})) {
            return Err(StoreError::Protected("active_run_owner_ambiguous".into()));
        }
        let late=ids.iter().filter(|id|routes.get(*id).is_some_and(|prior|prior.as_ref().is_some_and(|prior|!prior.same_view(&owner)))).cloned().collect();
        let fresh={
            let mut owners=lock(&self.project_owners);
            let fresh=!owners.get(owner.project_id()).is_some_and(|open|open.attached&&open.is(&owner));
            owners.insert(owner.project_id().into(),owner.open(true,true));
            fresh
        };
        routes.extend(ids.into_iter().map(|id|(id,Some(owner.clone()))));
        drop(routes);
        // What still follows them for the folder that's gone would end there, and nobody would follow them here: this opening does it anew.
        self.stop_following(&late);
        // Driver/export admission is idempotent.
        // Only what is routed: a run being recorded is driven by its submitter, one not yet owned once a later attach routes it.
        // None of it goes on before what its last lock ended is written down (`end_unrecorded`).
        if self.ends_by_lock(owner.project_id()) { return Ok(fresh); }
        for id in store.unsettled()? { if lock(&self.run_owners).contains_key(id.as_str()) { self.drive(id); } }
        for (id, _) in store.exports_owed()? { self.export(&id); }
        // Its runs without a machine missed whatever freed one while the project wasn't open.
        if fresh && !store.unplaced()?.is_empty() && let Some(machines) = self.machines() { machines.placing.notify_one(); }
        Ok(fresh)
    }

    pub(crate) fn project_store(&self, id: &str) -> store::Result<project::ProjectStore> {
        self.opened(id).ok_or_else(|| StoreError::Locked("project_not_open".into()))?.store()
    }

    /// Project `id` open now, or, attached before and closed since (nothing of it was active), opened again as a request
    /// opens it; none locked.
    fn opened(&self, id: &str) -> Option<project::RunOwner> {
        if let Some(owner) = self.owner_of(id) { return Some(owner); }
        let known = lock(&self.project_owners).get(id).is_some_and(|open| open.known);
        known.then(|| self.api.get().and_then(Weak::upgrade)).flatten().and_then(|api| project::reopen(&api, id))
    }

    /// A project something holds open, registered as `Projects` opens it.
    pub(crate) fn note_open(&self, owner: project::RunOwner) {
        // What its last lock ended is known before anything finds its journal, also under a Calcifer before this one.
        if !lock(&self.project_owners).contains_key(owner.project_id()) { let _ = self.lock_owes(owner.project_id()); }
        let mut owners = lock(&self.project_owners);
        let known = owners.get(owner.project_id()).is_some_and(|open| open.known);
        if !owners.get(owner.project_id()).is_some_and(|open| open.is(&owner)) { owners.insert(owner.project_id().into(), owner.open(false, known)); }
    }

    pub(crate) fn owner_of(&self, id: &str) -> Option<project::RunOwner> {
        lock(&self.project_owners).get(id).and_then(project::OpenProject::owner)
    }

    /// Whether `owner`'s project was opened anew since. Asks no folder.
    pub(crate) fn open_elsewhere(&self, owner: &project::RunOwner) -> bool {
        lock(&self.project_owners).get(owner.project_id()).is_some_and(|now| now.another(owner))
    }

    /// The projects open now.
    fn live_owners(&self) -> Vec<project::RunOwner> {
        lock(&self.project_owners).values().filter_map(project::OpenProject::owner).collect()
    }

    /// The projects open now for a machine-wide view: one whose folder is gone (deleted, moved away) is let go, as a lock lets it go.
    fn owners(&self) -> Vec<project::RunOwner> {
        let (live, gone): (Vec<_>, Vec<_>) = self.live_owners().into_iter().partition(project::RunOwner::in_place);
        for owner in gone {
            match self.api.get().and_then(Weak::upgrade) {
                Some(api) => project::left(&api, owner.project_id(), Some(&owner)),
                None => { self.retire(owner.project_id(), Some(&owner), |_| ()); }
            }
        }
        live
    }

    /// A project run that settled and owes no output stops holding its project open: its route goes, and the project closes
    /// once nothing else holds it (a later run, request or view opens it again).
    /// A run of `project` that still writes into it (cl-1060, cl-1374): its driver going
    /// (settling, its log and journal rows, what stays on its machine) or its exporter active.
    pub(crate) fn writing_into(&self, project: &str) -> Option<RunId> {
        self.settling_into(project).or_else(|| self.exporting_into(project))
    }

    /// A run of `project` whose driver still writes into it (`writing_into` without the exporters).
    pub(crate) fn settling_into(&self, project: &str) -> Option<RunId> {
        self.routed(project).into_iter().find(|id| lock(&self.driving).contains_key(id) && !lock(&self.let_go).contains(id))
    }

    /// A run of `project` whose exporter is active (`writing_into` without the drivers, cl-1082, cl-1374).
    pub(crate) fn exporting_into(&self, project: &str) -> Option<RunId> {
        self.routed(project).into_iter().find(|id| self.exporting(id))
    }

    /// Stops every active exporter currently routed to `project`, leaving outputs owed (`cl-1374` §6).
    pub(crate) fn stop_project_exports(&self, project: &str) {
        let ids: Vec<RunId> = self.routed(project).into_iter().filter(|id| self.exporting(id)).collect();
        if !ids.is_empty() {
            self.end_exports_of(&ids);
        }
    }

    /// Run `id`'s driver task going, until the returned guard drops with it (cl-1060).
    fn driving(self: &Arc<Self>, id: &RunId) -> Driving {
        *lock(&self.driving).entry(id.clone()).or_default() += 1;
        Driving { calcifer: self.clone(), id: id.clone() }
    }

    #[cfg(test)]
    pub(crate) fn test_driving(self: &Arc<Self>, id: &RunId) -> Driving {
        self.driving(id)
    }

    /// The routed runs of `project`.
    fn routed(&self, project: &str) -> Vec<RunId> {
        lock(&self.run_owners).iter()
            .filter(|(_, owner)| owner.as_ref().is_some_and(|owner| owner.project_id() == project))
            .filter_map(|(id, _)| RunId::try_from(id.clone()).ok()).collect()
    }

    /// Whether `project` has runs routed to it now (cl-1064): a lock reads its journal for runs on a machine only then.
    pub(crate) fn has_runs(&self, project: &str) -> bool {
        !self.routed(project).is_empty()
    }

    /// The runs of `project` whose drivers' tasks are going (cl-1060): sending, settling, handing on.
    pub(crate) fn driven_into(&self, project: &str) -> Vec<RunId> {
        self.routed(project).into_iter().filter(|id| lock(&self.driving).contains_key(id)).collect()
    }


    /// What a run that ended still owes its project, handed on before its driver lets go (cl-1060): what stays on its machine noted,
    /// and its exporter started, so it's never neither driven nor exporting while its project is owed a write. Its journal read waits
    /// its turn behind a lock that has the project.
    async fn hand_on(self: &Arc<Self>, id: &RunId) {
        if let Err(e) = self.note_stays(id) { warn!("what a run left on its machine isn't noted in its project: {e}"); }
        self.export(id);
    }

    pub(crate) fn release_run(&self, id: &RunId) {
        if lock(&self.drivers).contains_key(id) || self.exporting(id) { return; }
        let Some(owner) = lock(&self.run_owners).get(id.as_str()).cloned() else { return };
        let Some(owner) = owner else { return self.job_released(id) };
        // Its read waits its turn behind a lock that has the project. Locked, the project's routes went with it.
        let Ok(store) = owner.store() else { return };
        let row = store.run(id.as_str()).ok().flatten();
        let ended = row.as_ref().is_some_and(|row| row.state == State::Settled)
            && store.outputs_to_export(id.as_str()).is_ok_and(|owed| owed.is_empty());
        let has_stays = ended && store.has_stays(id.as_str()).unwrap_or(true);
        drop(store);
        if ended {
            if let Some(row) = row && !has_stays {
                self.purge_local_settled_run(&row, Some(owner.located()));
            }
            lock(&self.run_owners).remove(id.as_str());
        }
    }

    /// One of Calcifer's jobs whose driver ended (cl-1028): settled and owing nothing, it is its machine's newest of its job type and
    /// outcome, and older ones go (`Store::job_ended`). One a later job's end took already is gone.
    fn job_released(&self, id: &RunId) {
        let row = match self.store.run(id.as_str()) {
            Ok(Some(row)) => row,
            Ok(None) => return drop(lock(&self.run_owners).remove(id.as_str())),
            Err(_) => return,
        };
        if row.state != State::Settled || !self.store.outputs_to_export(id.as_str()).is_ok_and(|owed| owed.is_empty()) { return; }
        let has_stays = self.store.has_stays(id.as_str()).unwrap_or(true);
        // Its driver's end and its export's both release it, at once: only the one that takes its route goes on, or a store from
        // before cl-1028 would lose eight more of its old jobs to each.
        if lock(&self.run_owners).remove(id.as_str()).is_none() { return; }
        if !has_stays {
            self.purge_local_settled_run(&row, None);
        }
        if let Err(e) = self.store.job_ended(&row) { warn!(run = %id, "an ended job's older ones stay: {e}"); }
    }

    /// Records `new` in `journal`, routed to its owner before it is recorded: whatever reads the journal (an attach driving what
    /// is unsettled) never finds a recorded run without its owner, and the route holds its project open until it settles. A
    /// replay answers the run recorded before, routed as it.
    fn submit_routed(&self, journal: &store::RunStore<'_>, key: &str, digest: &str, new: NewRun) -> store::Result<(RunRow, bool)> {
        let owner = match journal { store::RunStore::Project(store) => Some(store.owner()), store::RunStore::Maintenance(_) => None };
        let minted = new.id.to_string();
        lock(&self.run_owners).insert(minted.clone(), owner.clone());
        let submitted = journal.submit(key, digest, new);
        let mut routes = lock(&self.run_owners);
        match &submitted {
            Ok((row, _)) => {
                if row.id.as_str() != minted { routes.remove(&minted); }
                routes.insert(row.id.to_string(), owner);
            }
            Err(_) => { routes.remove(&minted); }
        }
        drop(routes);
        submitted
    }

    /// Whether the task that asks is run `id`'s driver still. Once its project was let go (`retire_project`) it says nothing more of the
    /// run, and what that waits for stands until it goes on.
    fn drives(&self, id: &RunId) -> bool {
        lock(&self.drivers).get(id).is_some_and(|driver| driver.task.id() == tokio::task::id())
    }

    /// Run `id`'s driver ends, asked by its own task: not the one that took its place (`retire_project`).
    fn driver_done(&self, id: &RunId) {
        let mut drivers = lock(&self.drivers);
        if drivers.get(id).is_some_and(|driver| driver.task.id() == tokio::task::id()) { drivers.remove(id); }
        drop(drivers);
        self.release_run(id);
    }

    pub(crate) fn run_store(&self, id: &str) -> store::Result<store::RunStore<'_>> {
        self.run_store_by(id, project::RunOwner::store)
    }

    fn run_store_by(&self, id: &str, open: impl Fn(&project::RunOwner) -> store::Result<crate::project::ProjectStore>) -> store::Result<store::RunStore<'_>> {
        // The route read and its lock let go before the journal's read waits its turn: a transition takes `run_owners` (xs-215).
        let route = lock(&self.run_owners).get(id).cloned();
        match route {
            Some(Some(owner)) => open(&owner).map(store::RunStore::Project),
            Some(None) => Ok(store::RunStore::Maintenance(&self.store)),
            // An ended run's route went with its project's release: its journal is an open project's, else Calcifer's own.
            None => {
                // Each project tried, not waited for: one project's lock never holds up a search of all of them (cl-1025).
                for owner in self.live_owners() {
                    if let Ok(store) = owner.try_store() && store.run(id).ok().flatten().is_some() { return Ok(store::RunStore::Project(store)); }
                }
                match self.store.run(id)? {
                    Some(_) => Ok(store::RunStore::Maintenance(&self.store)),
                    None => Err(StoreError::Locked("run_owner_required".into())),
                }
            }
        }
    }

    pub(crate) fn row_owner(&self,row:&RunRow)->store::Result<Option<project::RunOwner>> {
        let Some(root)=&row.project_root else { return Ok(None); };
        let open=self.live_owners().into_iter().find(|owner|owner.root()==root);
        // Not open: an encrypted one locked says so (it unlocks), any other isn't open (it opens).
        let closed=||StoreError::Locked(if crate::project::vault::is_locked(root) { "project_locked" } else { "project_not_open" }.into());
        open.or_else(||self.opened(&row.owner).filter(|owner|owner.root()==root)).map(Some).ok_or_else(closed)
    }
    /// What names `row` to a person (cl-987): `KEY-N`, its project's key and its number there; its number alone while its project
    /// isn't open. Naming a run never opens its project (a lock may be closing it). A job of Calcifer's has none (cl-1028).
    pub(crate) fn run_name(&self,row:&RunRow)->String {
        let Some(root)=&row.project_root else { return String::new() };
        match self.live_owners().into_iter().find(|owner| owner.root()==root) {
            Some(owner) => ::api::calcifer::project::run_label(&owner.key(), row.number),
            None => row.number.to_string(),
        }
    }
    /// How a message names `row`: `run KEY-N`, or what one of Calcifer's jobs does (cl-1028: no one's run, it has no name).
    pub(crate) fn named(&self,row:&RunRow)->String {
        match row.project_root { Some(_) if project::vault::hidden(&row.out_dir)=>LOCKED_RUN.into(), Some(_)=>format!("run {}",self.run_name(row)), None=>row.target.clone() }
    }
    /// How what's said of run `about` names `row` (cl-1130): as `named` within one project, a project's run outside it as only another
    /// project's.
    fn named_for(&self, row: &RunRow, about: &str) -> String {
        match row.project_root.is_some() && !self.same_project(row, about) {
            true => ANOTHER_RUN.into(),
            false => self.named(row),
        }
    }
    /// Whether run `about` is of `row`'s project.
    fn same_project(&self, row: &RunRow, about: &str) -> bool {
        lock(&self.run_owners).get(store::calcifer_id(about)).cloned().flatten().is_some_and(|owner| owner.project_id() == row.owner)
    }
    pub(crate) fn row_store(&self,row:&RunRow)->store::Result<store::RunStore<'_>> {
        match self.row_owner(row)? { Some(owner)=>owner.store().map(store::RunStore::Project),None=>Ok(store::RunStore::Maintenance(self.maintenance_store())) }
    }

    /// The scope of a run of `owner`'s project. What's wrong in a folder that isn't the project's any more is nothing of the run's.
    fn run_scope(owner:&project::RunOwner)->Result<private_io::Scope,::api::error::Error> {
        let store=owner.store().map_err(|error|match error {StoreError::Locked(code)=>::api::error::Error::new(::api::error::Kind::Conflict,code,"The project is being updated right now. Try again in a moment."),error=>api::Refusal::from(Error::from(error)).0});
        store.and_then(|_admission|private_io::scope_for_project(&owner.located()))
            .map_err(|error|if owner.in_place() { error } else { private_io::moved_away("The project's folder isn't where it was open.") })
    }

    /// `run_scope`, asked again while the project's folder is gone for a moment. None: the project is let go, or the run has ended.
    async fn scope_there(&self, id: &RunId, wake: &Notify) -> Option<Result<Option<private_io::Scope>, ::api::error::Error>> {
        let mut pause = Pause::default();
        loop {
            if self.waits_for_folder(id) { return None; }
            let owner = lock(&self.run_owners).get(id.as_str()).cloned()?;
            let said = owner.map(|owner| Self::run_scope(&owner)).transpose();
            if !self.drives(id) { return None; }
            match said {
                Err(error) if error.code == private_io::MOVED_AWAY => self.waiting(id, FOLDER_AWAY.into()),
                said => {
                    self.not_waiting(id);
                    return Some(said);
                }
            }
            pause.wait(wake, None).await;
            if self.active_run(id.as_str()).is_some_and(|run| run.state == State::Settled) {
                lock(&self.live).remove(id);
                return None;
            }
        }
    }

    /// A run by its owning journal, Calcifer's or an open project's; none for a locked project's or an unknown one.
    pub(crate) fn active_run(&self, id: &str) -> Option<RunRow> {
        self.with_run_store(id, |store| store.run(id)).ok().flatten()
    }

    /// The unsettled runs assigned to `machine` (queued, sent, or accepted) of every open project,
    /// by each one's own journal: they appear immediately on the executing machine even before its
    /// periodic Status frame reports them, and local project runs execute in a private scope that
    /// the machine's unscoped Status never lists. A locked project's are none.
    pub(crate) fn project_runs_on(&self, machine: &str) -> Vec<RunRow> {
        let owners = self.owners();
        let mut rows = vec![];
        for owner in owners {
            // Tried, not waited for: a machine's view never waits on one project's lock (cl-1025).
            let Ok(store) = owner.try_store() else { continue };
            for id in store.unsettled().unwrap_or_default() {
                if let Ok(Some(row)) = store.run(id.as_str())
                    && matches!(row.state, State::Queued | State::Sent | State::Accepted)
                    && row
                        .machine
                        .as_deref()
                        .is_some_and(|m| self.machine_name_now(m) == machine)
                    && row.owner == store.project_id()
                {
                    rows.push(row);
                }
            }
        }
        rows
    }

    fn with_run_store<T>(&self, id: &str, f: impl FnOnce(&store::RunStore<'_>) -> store::Result<T>) -> store::Result<T> {
        let store = self.run_store(id)?;
        f(&store)
    }

    /// The project run `id` is of. An owner kept meanwhile would keep the project open.
    fn project_of(&self, id: &RunId) -> Option<String> {
        let owner = lock(&self.run_owners).get(id.as_str()).cloned().flatten();
        owner.map(|owner| owner.project_id().to_owned())
    }
    pub(crate) fn each_store<T>(&self, mut read: impl FnMut(&store::RunStore<'_>) -> store::Result<T>) -> store::Result<Vec<T>> {
        let mut values = vec![read(&store::RunStore::Maintenance(self.maintenance_store()))?];
        for owner in self.owners() {
            // A project deleted while this reads has no journal: nothing of it counts, and it fails no one else's.
            let gone = || !crate::project::vault::logical(owner.root()).exists();
            // Tried, not waited for: what reads every project (the machines view, the status counts, a driver's busy check, another
            // project's edit) skips one under a lock, never waits on it (cl-1025).
            match owner.try_store() {
                Ok(store) => match read(&store::RunStore::Project(store)) {
                    Ok(value) => values.push(value),
                    Err(_) if gone() => {},
                    Err(error) => return Err(error),
                },
                Err(StoreError::Locked(_)) => {},
                Err(_) if gone() => {},
                Err(error) => return Err(error),
            }
        }
        Ok(values)
    }

    /// The machine a run recorded under `name` is now (cl-1089): the one so named, else the one whose former name (the handle a
    /// rental has until its Hub names its host, or a host its Hub named before replanning the order, cl-1125) or rental id it is. A
    /// project's run keeps the name it was sent to, which a rename doesn't reach. None: nothing here was ever so named. `local` is
    /// always itself.
    pub(crate) fn machine_now(&self, name: &str) -> store::Result<Option<MachineRow>> {
        if name == "local" {
            return self.store.machine(name);
        }
        if let Some(row) = self.store.machine(name)? {
            return Ok(Some(row));
        }
        let rows = self.store.machines_named(name)?;
        Ok(rows.iter().find(|row| row.state != ::api::calcifer::MachineState::Ended).or(rows.first()).cloned())
    }

    /// `name` as a run's machine is called now (`machine_now`): itself when nothing else names it.
    pub(crate) fn machine_name_now(&self, name: &str) -> String {
        self.machine_now(name).ok().flatten().map_or_else(|| name.to_owned(), |row| row.name)
    }

    /// Each machine's function runs (accepted, waiting) across Calcifer's journal and every open project's: counts only. `stays`: without
    /// those that are just being stopped.
    pub(crate) fn machine_load(&self, stays: bool) -> store::Result<HashMap<String, (u32, u32)>> {
        let mut load = HashMap::new();
        for journal in self.each_store(|store| store.machine_load(stays))? {
            for (machine, (running, queued)) in journal {
                let sum: &mut (u32, u32) = load.entry(self.machine_name_now(&machine)).or_default();
                *sum = (sum.0 + running, sum.1 + queued);
            }
        }
        Ok(load)
    }

    /// How many runs wait for `machine`, are being sent or go there, in every journal (`Store::busy`, cl-1201).
    pub(crate) fn busy(&self, machine: &str) -> store::Result<u32> {
        Ok(self.each_store(|store| store.busy(machine))?.into_iter().sum())
    }

    /// Whether anything goes on in an open project, as between two parts of a film, or one is under a lock, which keeps its runs unseen.
    pub(crate) fn at_work(&self) -> bool {
        let locked = |owner: &project::RunOwner| matches!(owner.try_store(), Err(StoreError::Locked(_)));
        self.api.get().and_then(Weak::upgrade).is_some_and(|api| project::any_at_work(&api)) || self.owners().iter().any(locked)
    }

    /// Whether update `id` of `machine`, asked by a person and not sent yet, waits for a film that's begun (`film_begun`).
    fn lets_a_film_end(&self, id: &str, machine: &str, project: Option<&str>) -> store::Result<bool> {
        Ok(self.store.key(id)?.is_some_and(|key| !rc::calcifers(&key)) && self.film_begun(machine, project)?)
    }

    /// Whether a film made in several parts on `machine` has begun and isn't whole, in any project or in `project`: one run with several goes,
    /// or a timeline, whose shots are runs of their own. `Locked`: a project is busy just now, so it can't be told.
    pub(crate) fn film_begun(&self, machine: &str, project: Option<&str>) -> store::Result<bool> {
        let mine = |owner: &str| project.is_none_or(|project| project == owner);
        let busy = |owner: &project::RunOwner| owner.try_store().err().filter(|e| matches!(e, StoreError::Locked(code) if code == "project_busy"));
        if let Some(busy) = self.owners().iter().filter(|owner| mine(owner.project_id())).find_map(busy) {
            return Err(busy);
        }
        let there = |name: &str| name == machine || self.machine_now(name).is_ok_and(|row| row.is_some_and(|row| row.name == machine));
        let begun = |run: &RunRow| run.started_at_ms.is_some() || run.state != State::Queued && run.machine_state.as_deref() != Some("queued");
        let runs = self.each_store(|store| store.unsettled()?.iter().map(|id| Ok((store.run(id.as_str())?, store.key(id.as_str())?))).collect::<store::Result<Vec<_>>>())?;
        let mut unbegun = HashSet::new();
        for (run, key) in runs.into_iter().flatten().filter_map(|(run, key)| Some((run.filter(|run| mine(&run.owner))?, key))) {
            let goes = || self.prompt(&run).is_ok_and(|prompt| prompt.goes.is_some_and(|goes| !goes.made.is_empty() || goes.goes_on() && begun(&run)));
            if run.machine.as_deref().is_some_and(there) && goes() {
                return Ok(true);
            }
            if !begun(&run) { unbegun.extend(key); }
        }
        Ok(self.api.get().and_then(Weak::upgrade).is_some_and(|api| project::any_film_begun(&api, project, &unbegun, &there)))
    }

    /// Ends `machine`'s moves to the open RC not sent yet (`Store::yield_moves`, cl-1201): work came for it, which goes first. Whether
    /// one ended.
    pub(crate) fn yield_moves(&self, machine: &str) -> bool {
        let why = format!("work came for {machine} before this move was sent: it went first, and {machine} moves once it's idle");
        match self.store.yield_moves(machine, &why) {
            Ok(ended) => {
                let yielded = !ended.is_empty();
                for (id, events) in ended {
                    tracing::info!(machine, run = %id, "a move to the open RC yields to work");
                    self.publish(&id, events);
                    self.wake(&id);
                }
                yielded
            }
            Err(e) => {
                warn!(machine, "yielding its move to the open RC: {e}");
                false
            }
        }
    }

    /// Whether `run`, an update not sent yet, is a move to the open RC while work waits for `machine` or goes there: it yields, ended
    /// here (cl-1201).
    fn yields(&self, run: &RunRow, machine: &str) -> bool {
        self.store.key(run.id.as_str()).ok().flatten().is_some_and(|key| key.starts_with(rc::MOVE))
            && self.busy(machine).is_ok_and(|busy| busy > 0)
            && self.yield_moves(machine)
    }

    /// Whether every journal is at rest (`Store::at_rest`).
    pub(crate) fn at_rest(&self, quiet_ms: i64) -> store::Result<bool> {
        Ok(self.each_store(|store| store.at_rest(quiet_ms))?.into_iter().all(|rest| rest))
    }


    /// `project`'s folder isn't where its runs began (`moved_from_under`): it's let go (`retire`). Whoever follows one of them
    /// hears what it waits for, said last: the driver that goes on with it takes that back (`scope_there`).
    pub(crate) fn folder_moved(&self, project: &str, from: Option<&project::RunOwner>) {
        let (now, mut driven) = (store::now_ms(), vec![]);
        self.retire(project, from, |ids| {
            let runs: Vec<RunId> = ids.iter().filter_map(|id| RunId::try_from(id.clone()).ok()).collect();
            driven = { let drivers = lock(&self.drivers); runs.iter().filter(|id| drivers.contains_key(*id)).cloned().collect() };
            lock(&self.left_behind).extend(runs.into_iter().map(|id| (id, now)));
        });
        for id in &driven { self.waiting(id, LET_GO.into()); }
    }

    /// Refused once run `id`'s project isn't where it's open. Asked before its folder is: a copy on its way there takes nothing written into
    /// it, as `cp` ends at a file that's there already.
    fn still_there(&self, id: &str) -> Result<(), Stop> {
        let owner = lock(&self.run_owners).get(id).cloned().flatten();
        match owner.is_none_or(|owner| owner.in_place()) {
            true => Ok(()),
            false => Err(Stop::Waiting("its project's folder was moved".into())),
        }
    }

    /// Whether run `id` can't go on here as its project's folder isn't where it's open: the project is let go, nothing more is written of
    /// its runs, and they go on where it opens next.
    fn waits_for_folder(&self, id: &RunId) -> bool {
        let owner = lock(&self.run_owners).get(id.as_str()).cloned().flatten();
        let Some(owner) = owner.filter(|owner| !owner.in_place()) else { return false };
        let Some(api) = self.api.get().and_then(Weak::upgrade) else { return false };
        project::left(&api, owner.project_id(), Some(&owner));
        true
    }

    /// Whether run `id`'s project was moved since `machine` took the run, and that's this computer's, which works in the folder where the
    /// run began. Told once.
    fn moved_from_under(&self, id: &RunId, machine: &str) -> bool {
        lock(&self.left_behind).remove(id).is_some() && machine == "local"
    }

    /// Sends run `id` again, `moved_from_under`. False: it can't be.
    fn sent_after_move(&self, id: &RunId) -> store::Result<bool> {
        self.keep_all(id)?;
        let events = self.with_run_store(id.as_str(), |store| store.folder_moved(id.as_str()))?;
        let sent = !events.is_empty();
        self.publish(id, events);
        Ok(sent)
    }

    /// `project` is let go: its runs' routes go, and what drives and exports them here stops where it stands, as at `close`. Their machines
    /// go on with them, and the project's next open takes them up (`attach_project`).
    pub(crate) fn retire_project(&self, project: &str) { self.retire(project, None, |_| ()); }

    /// `retire_project`, but not if the project was opened anew since `from`, whose folder is gone. `leaving` hears its runs before anybody
    /// can take them up.
    fn retire(&self, project: &str, from: Option<&project::RunOwner>, leaving: impl FnOnce(&HashSet<String>)) {
        let ids = {
            let mut routes=lock(&self.run_owners);
            {
                let mut owners=lock(&self.project_owners);
                if from.is_some_and(|from|owners.get(project).is_some_and(|now|now.another(from))) { return; }
                owners.remove(project);
            }
            let ids:HashSet<_>=routes.iter().filter_map(|(id,owner)|owner.as_ref().filter(|owner|owner.project_id()==project).map(|_|id.clone())).collect();
            leaving(&ids);
            routes.retain(|id,_|!ids.contains(id));
            self.stop_driving(&ids);
            ids
        };
        lock(&self.live).retain(|id,_|!ids.contains(id.as_str()));
        // Not under `run_owners`: `next_exports` reads a journal with its lock held, and everybody would wait for a drive that doesn't answer.
        self.retire_exports(&ids);
        lock(&self.warm).clear();
        for behind in lock(&self.behind).values_mut() { behind.retain(|id,_|!ids.contains(id)); }
        crate::project::purge::forget(&self.store, project);
        if let Some(api) = self.api() { api.enhancer.forget(project); }
    }

    fn stop_driving(&self, ids: &HashSet<String>) {
        lock(&self.drivers).retain(|id,driver| { if ids.contains(id.as_str()) { driver.task.abort(); false } else { true } });
    }

    /// What drives and exports runs `ids` stops where it stands.
    fn stop_following(&self, ids: &HashSet<String>) {
        if ids.is_empty() { return; }
        self.stop_driving(ids);
        self.retire_exports(ids);
    }

    /// Existing accepted work can settle after viewing closes. This never
    /// constructs a public run response or admits another execution.
    /// Ends `project`'s runs their machines haven't begun, as its vault locks past its deadline (cl-1082): each in one guarded
    /// transaction (`Store::end_unstarted`), so a run begun meanwhile is never touched. A rewrite made ahead that stands in line on its
    /// machine, begun there or not, is told to stop as an explicit lock tells a render (cl-1855).
    pub(crate) fn end_unstarted(&self, project: &str) -> Result<Vec<u64>, Error> {
        let Some(owner) = self.owner_of(project) else { return Ok(vec![]) };
        let store = owner.store()?;
        let mut ended = vec![];
        for id in store.unsettled_unstarted()? {
            let events = store.end_unstarted(id.as_str())?;
            if events.is_empty() { continue; }
            self.publish(&id, events);
            self.wake(&id);
            if let Some(row) = store.run(id.as_str())? { ended.push(row.number); }
        }
        for id in store.unsettled()? {
            let Some(row) = store.run(id.as_str())?.filter(|row| self.rewrite_in_line(row)) else { continue };
            self.publish(&id, store.cancel_for_lock(id.as_str())?);
            self.wake(&id);
            ended.push(row.number);
        }
        Ok(ended)
    }

    pub(crate) fn cancel_all(&self,project:&str,locks:bool)->Result<Vec<u64>,Error> {
        let Some(owner)=self.owner_of(project) else {return Ok(vec![]);};
        let store=owner.store()?;
        let ids=store.unsettled()?.into_iter().chain(store.unsettled_here()?).collect::<Vec<_>>();
        let mut canceled=vec![];
        for id in ids {
            let Some(row)=store.run(id.as_str())? else {continue;};
            let events=if locks {store.cancel_for_lock(id.as_str())?} else {store.request_cancel(id.as_str())?};
            self.publish(&id,events); self.wake(&id); canceled.push(row.number);
        }
        Ok(canceled)
    }

    /// Whether `project` has a run on `machine` not yet settled.
    pub(crate) fn unsettled_on(&self, project: &str, machine: &str) -> Result<bool, Error> {
        Ok(self.unsettled_by_machine(project, |_| true)?.contains_key(machine))
    }

    /// [`Self::unsettled_on`] inside a lock's own transition, through its store (`cancel_unanswered_sealing`).
    pub(crate) fn unsettled_on_sealing(&self, store: &crate::project::journal::SealingStore<'_>, machine: &str) -> Result<bool, Error> {
        Ok(unsettled_by_machine(store, |_| true)?.contains_key(machine))
    }

    /// The machines with runs of `project` not yet settled, and their names for each.
    pub(crate) fn unsettled_by_machine(&self, project: &str, which: impl Fn(&store::RunRow) -> bool) -> Result<BTreeMap<String, Vec<String>>, Error> {
        self.owner_of(project).map_or(Ok(BTreeMap::new()), |owner| unsettled_by_machine(&owner.store()?, which))
    }

    /// Whether a run of `project` is driven here still, other than those a lock let go of (`cancel_unanswered_for_lock`).
    pub(crate) fn held_into(&self, project: &str) -> bool {
        self.driven_into(project).iter().any(|id| !lock(&self.let_go).contains(id))
    }

    /// A lock ends `project`'s runs on `machine`, which doesn't answer (cl-1064): each settles here as canceled, never waiting for
    /// it; the machine cancels them when it next answers, before anything else is sent to it.
    pub(crate) fn cancel_unanswered_for_lock(&self, project: &str, machine: &str, which: impl Fn(&store::RunRow) -> bool) -> Result<Vec<u64>, Error> {
        let Some(owner) = self.owner_of(project) else { return Ok(vec![]) };
        let store = owner.store()?;
        cancel_unanswered!(self, &store, machine, which)
    }

    /// [`Self::cancel_unanswered_for_lock`] inside the lock's own transition (`vault::close`), through its store: the project's
    /// journal read any other way waits behind that transition's exclusive hold, so the lock waited on itself and failed `run_cancel`
    /// (cl-1259).
    pub(crate) fn cancel_unanswered_sealing(&self, store: &crate::project::journal::SealingStore<'_>, machine: &str) -> Result<Vec<u64>, Error> {
        cancel_unanswered!(self, store, machine)
    }

    /// A lock ends `project`'s work though its database takes nothing (cl-1733): each run is stopped at its machine, and as the project opens
    /// next, its runs are canceled and what waits goes (`project::end_locked`). What was ordered for it buys nothing more. The runs' numbers,
    /// and whether that's kept past this Calcifer.
    pub(crate) async fn end_unrecorded(self: &Arc<Self>, project: &str) -> Result<(Vec<u64>, bool), Error> {
        let id = RunId::mint(random()).to_string();
        lock(&self.ended_by_lock).insert(project.to_owned(), EndedByLock { lock: id.clone(), said: false });
        let kept = self.store.ended_by_lock(project, &id).inspect_err(|error| warn!("that a lock ended a project's work isn't kept: {error}")).is_ok();
        let Some(owner) = self.owner_of(project) else { return Ok((vec![], kept)) };
        let store = owner.store()?;
        if let Some(machines) = self.machines() {
            for run in store.unplaced()?.into_iter().filter(|run| run.wants != "any") { machines.call_off(&machines::Machines::project_run_order_key(&run.id)); }
            owner.orders().iter().for_each(|order| machines.call_off(order));
        }
        let going: Vec<RunId> = store.unsettled()?.into_iter().chain(store.unsettled_here()?).collect();
        futures_util::future::join_all(going.iter().map(|id| self.tell_cancel(id))).await;
        let mut numbers = vec![];
        for id in going { numbers.extend(store.run(id.as_str())?.map(|row| row.number)); }
        numbers.sort_unstable();
        numbers.dedup();
        Ok((numbers, kept))
    }

    /// The runs without a machine that one is chosen or rented for: none that its project's lock ended, though the project doesn't say so yet.
    pub(crate) fn unplaced(&self) -> store::Result<Vec<RunRow>> {
        let runs = self.each_store(|store| store.unplaced())?.into_iter().flatten();
        Ok(runs.filter(|run| !self.ends_by_lock(&run.owner)).collect())
    }

    /// Whether `project`'s last lock ended its work and the project doesn't say so yet. Until then nothing of it goes on, and it takes nothing
    /// new (`ProjectStore::admit_new_work`).
    pub(crate) fn ends_by_lock(&self, project: &str) -> bool { lock(&self.ended_by_lock).get(project).is_some_and(|ended| !ended.said) }

    /// Which lock that was, one under a Calcifer before this one too. One that the project says already is noted no more.
    pub(crate) fn lock_owes(&self, project: &str) -> store::Result<Option<String>> {
        let known = lock(&self.ended_by_lock).get(project).map(|ended| (ended.said, ended.lock.clone()));
        match known {
            Some((false, id)) => Ok(Some(id)),
            Some((true, _)) => { self.lock_said(project); Ok(None) }
            None => {
                let owes = self.store.lock_owes(project)?;
                if let Some(id) = &owes { lock(&self.ended_by_lock).entry(project.to_owned()).or_insert(EndedByLock { lock: id.clone(), said: false }); }
                Ok(owes)
            }
        }
    }

    /// The project says so now, and its work goes on, also if Calcifer's own disk keeps the note: the project knows which lock it was.
    pub(crate) fn lock_said(&self, project: &str) {
        if let Some(ended) = lock(&self.ended_by_lock).get_mut(project) { ended.said = true; }
        match self.store.lock_paid(project) {
            Ok(()) => drop(lock(&self.ended_by_lock).remove(project)),
            Err(error) => warn!("a project says now what its lock ended, and Calcifer can't note that: {error}"),
        }
    }

    /// What Calcifer still owes, which a next Calcifer would resume: every unsettled run's id,
    /// each run with an output still to land, and every ask of a Hub not yet answered. A store it
    /// cannot read owes its error.
    pub(crate) fn owed(&self) -> Vec<String> {
        let owed = self.store.unsettled().and_then(|ids| {
            let outputs = self.store.exports_owed()?.into_iter();
            let outputs = outputs.map(|(_, number)| format!("outputs of run {number}"));
            let asks = self.store.pending_asks()?.into_iter();
            let asks = asks.map(|ask| format!("the Hub ask {}", ask.key));
            Ok(ids
                .into_iter()
                .map(String::from)
                .chain(outputs)
                .chain(asks)
                .collect())
        });
        owed.unwrap_or_else(|e| vec![e.to_string()])
    }

    /// Every event of every run, as it happens.
    pub(crate) fn subscribe(&self) -> broadcast::Receiver<(RunId, Event)> {
        self.events.subscribe()
    }

    /// Waits for an event of run `id` that moves its record (its state, an output landing or failing), not its logs or progress; a
    /// stream that fell behind may have missed one, so it answers at once.
    pub(crate) async fn moved(tail: &mut broadcast::Receiver<(RunId, Event)>, id: &RunId) {
        loop {
            match tail.recv().await {
                Ok((run, event)) if run == *id && !matches!(event,
                    Event::Log { .. } | Event::Progress { .. } | Event::Waiting { .. } | Event::Arriving { .. } | Event::OutputDelta { .. } | Event::Call { .. }
                    | Event::OutputTextDelta { .. } | Event::ReasoningTextDelta { .. } | Event::CallWriting { .. }) => return,
                Ok(_) => {}
                Err(broadcast::error::RecvError::Lagged(_)) => return,
                Err(broadcast::error::RecvError::Closed) => std::future::pending().await,
            }
        }
    }

    /// Told each time a machine's row, Status, boot or Hub listing may have changed.
    pub(crate) fn machines_changed(&self) -> watch::Receiver<()> {
        self.machines_changed.subscribe()
    }

    /// Told when what's known of machine `name` changes (`touch`); with no connection of it held here, when any machine's does.
    pub(crate) fn machine_watch(&self, name: &str) -> watch::Receiver<()> {
        lock(&self.machines).get(name).map_or_else(|| self.machines_changed(), |entry| entry.changed.subscribe())
    }

    /// Says a machine may have changed, to whoever watches the machines.
    pub(crate) fn machine_changed(&self) {
        self.machines_changed.send_replace(());
    }

    /// Records a prebuilt run under `key` and starts it; the same key again answers the recorded
    /// run.
    pub(crate) async fn submit(self: &Arc<Self>, key: &str, submit: SubmitRun, task: store::Task) -> Result<Submitted, Error> {
        self.submit_under(key, &digest_of(&submit), submit, task, None).await
    }

    /// Records `runs` under their keys as one batch, then starts each: those that go to one machine
    /// are sent in one admission (`deliver`), so it packs them together as its estimate quoted them (cl-816).
    pub(crate) async fn submit_batch(self: &Arc<Self>, runs: Vec<(String, SubmitRun)>) -> Vec<Result<Submitted, Error>> {
        let batch = RunId::mint(random()).to_string();
        let mut answers = vec![];
        let mut fresh = vec![];
        for (key, submit) in runs {
            let recorded = self.record_run(&key, &digest_of(&submit), submit, &batch, store::Task::None, None).await;
            answers.push(recorded.map(|(submitted, row)| {
                fresh.extend(row);
                submitted
            }));
        }
        fresh.into_iter().for_each(|id| self.drive(id));
        answers
    }

    fn submission_store(&self, submit: &SubmitRun) -> Result<store::RunStore<'_>, Error> {
        if let Some(project) = submit.project.as_deref() {
            let store=self.project_store(project)?;
            store.admit_new_work()?;
            return Ok(store::RunStore::Project(store));
        }
        // No project: one of Calcifer's jobs (cl-1028), as a person's run is refused at the door (`runs::submit`). Asked inside a
        // project, it is that project's, which must be named.
        if private_io::current().is_some() {
            return Err(Error::Refused(::api::calcifer::project::unnamed()));
        }
        Ok(store::RunStore::Maintenance(self.maintenance_store()))
    }

    /// Records `submit` under `key` as the ask `digest` names and starts it, with what's to be done before it's sent (`unwritten`); the
    /// same key again answers the recorded run, and another ask under it is a conflict.
    pub(crate) async fn submit_under(
        self: &Arc<Self>,
        key: &str,
        digest: &str,
        submit: SubmitRun,
        task: store::Task,
        unwritten: Option<runs::Unwritten>,
    ) -> Result<Submitted, Error> {
        let (submitted, fresh) = self.record_run(key, digest, submit, "", task, unwritten).await?;
        fresh.into_iter().for_each(|id| self.drive(id));
        Ok(submitted)
    }

    /// Records `submit` as `submit_under` does, in `batch` (empty: none), unstarted: the id to start, when it is new.
    async fn record_run(
        self: &Arc<Self>,
        key: &str,
        digest: &str,
        mut submit: SubmitRun,
        batch: &str,
        task: store::Task,
        unwritten: Option<runs::Unwritten>,
    ) -> Result<(Submitted, Option<RunId>), Error> {
        if let Some(project) = submit.project.as_deref() {
            let (id, root) = {
                let store = self.project_store(project)?;
                let (id, root) = store.execution_scope();
                (id.to_owned(), root.to_owned())
            };
            if let On::Machine(name) = &submit.on {
                let resolved = self.machine_name_now(name);
                crate::placement::verify_project_machine(&self.store, &id, &root, &resolved)
                    .map_err(Error::Refused)?;
            } else if id.is_empty() || !root.is_absolute() {
                return Err(Error::Refused(::api::error::Error::new(
                    ::api::error::Kind::Conflict,
                    "private_storage_unavailable",
                    "This project isn't open right now. Open it, then try again.",
                )));
            }
        }
        if submit
            .spec
            .tensorfs
            .as_ref()
            .is_some_and(|options| !options.token.is_empty())
        {
            return Err(Error::Invalid(
                "A saved run can't include a TensorFS token. Leave out the tensorfs options, and Cozy uses this computer's Hub sign-in when it sends the run.".into(),
            ));
        }
        // A LoRA given without a strength runs at its recommended one: here, the one place every run is recorded.
        if let Some(machines) = self.machines() {
            let spec = &mut submit.spec;
            let mut groups: Vec<&mut [v1::ModelChoice]> = Vec::new();
            groups.push(&mut spec.models);
            for item in spec.set.iter_mut().flat_map(|set| set.items.iter_mut()) {
                groups.push(&mut item.models);
            }
            let warnings = crate::hub::models::recommended(&machines, &submit.hub, &mut groups).await;
            submit.warnings.extend(warnings);
            if submit.spec.kind == v1::RunKind::Warm {
                crate::hub::models::keep_cards(&machines, &submit.hub, &submit.spec.models);
            }
        }
        let recorded = self.submission_store(&submit)?.keyed(key)?.is_some();
        let mut named = None;
        if !recorded
            && let Some(machines) = self.machines()
        {
            named = machines.admit(&submit).await.map_err(Error::Refused)?;
        }
        let (machine, pinned, wants) = match &submit.on {
            On::Machine(name) => (Some(named.unwrap_or_else(|| name.clone())), !submit.placed, None),
            on => (None, false, Some(on.to_string())),
        };
        // A run lands in its project; a job of Calcifer's lands nothing here (cl-1028).
        let out_dir = match (submit.out, submit.project.as_deref()) {
            (Some(dir), _) => dir,
            (None, Some(project)) => project::landing(self.project_store(project)?.execution_scope().1),
            (None, None) => PathBuf::new(),
        };
        let hub = (!submit.hub.is_empty())
            .then(|| Origin::parse(&submit.hub))
            .transpose()
            .map_err(|e| Error::Invalid(e.into_message()))?;
        let new = NewRun {
            project: submit.project.clone(),
            id: RunId::mint(random()),
            kind: submit.kind,
            target: submit.target,
            hub,
            machine,
            pinned,
            spec: submit.spec,
            out_dir,
            warnings: submit.warnings,
            inputs: vec![],
            wants,
            agreed: submit.agreed,
            stays: submit.stays,
            batch: batch.to_owned(),
            job: runs::Prompt { unwritten, asked: submit.prompt, goes: submit.goes }.job(),
            task,
        };
        let (me, key, given, held, digest) = (self.clone(), key.to_owned(), submit.inputs, submit.held, digest.to_owned());
        // Recorded once the project is stopped, it would be there only after the next one to open it had looked, and had sent it anew (cl-1856).
        let asked_in = new.project.as_deref().map(|project| self.opened(project).ok_or_else(|| StoreError::Locked("project_not_open".into()))).transpose()?;
        let step = asked_in.as_ref().map(project::RunOwner::step).transpose()?;
        let (row, fresh) = tokio::task::spawn_blocking(move || {
            let _step = step;
            // Copied first; then, against a settled run's deletion of the same objects, checked
            // again and recorded under one guard.
            let input_root = match new.project.as_deref() { Some(project)=>me.project_store(project)?.input_root()?, None=>me.inputs.clone() };
            stage(&input_root, &new.spec, &given, &held)?;
            // Its journal's read first, waited for in order: no lock is held across a wait on the gate (xs-215).
            let journal = match new.project.as_deref() {
                Some(project) => store::RunStore::Project(me.project_store(project)?),
                None => store::RunStore::Maintenance(me.maintenance_store()),
            };
            let _staging = lock(&me.staging);
            let inputs = stage(&input_root, &new.spec, &given, &held)?;
            asked_in.as_ref().map(project::RunOwner::step).transpose()?;
            Ok::<_, Error>(me.submit_routed(&journal, &key, &digest, NewRun { inputs, ..new })?)
        })
        .await
        .map_err(|e| Error::Refused(project::unfinished(&e, "run_record")))??;
        if fresh {
            // Never a bare `queued`: its driver says more as soon as it knows more.
            self.waiting(
                &row.id,
                match &row.machine {
                    Some(machine) => format!("sending to {machine}"),
                    None => "waiting for Cozy to pick a machine".into(),
                },
            );
            let created = self.run_store(row.id.as_str())?.events_after(row.id.as_str(), 0)?;
            self.publish(&row.id, created);
        }
        let submitted = Submitted {
            run: self.record(&row)?,
            replay: !fresh,
            notes: vec![],
            preparing: false,
        };
        Ok((submitted, fresh.then(|| row.id.clone())))
    }

    /// Calcifer's own run `id` can't be canceled any more. False: somebody has canceled it.
    pub(crate) fn past_cancel(&self, id: &RunId) -> bool {
        let mut past = lock(&self.past_cancel);
        if self.store.run(id.as_str()).is_ok_and(|row| row.is_none_or(|row| row.cancel_requested)) {
            return false;
        }
        past.insert(id.clone());
        true
    }

    /// Asks for the run's cancellation: unsent, it ends here; sent, its machine ends it.
    pub(crate) fn cancel(self: &Arc<Self>, id: &RunId) -> Result<Option<Run>, Error> {
        if let store::RunStore::Project(store) = self.run_store(id.as_str())? && store.acting() {
            // Asked from inside the project's own edit (a cancel, or a delete of what the run makes), which holds its writer until it
            // commits: the request is written in that edit's transaction, kept with it or not at all, and nothing sends the run
            // meanwhile (its send waits on that writer). Its machine is told now, as its driver may itself be waiting on that writer
            // to keep the run's progress; once the edit ends, its driver looks again.
            let canceling = Canceling::new(self, id);
            self.stop_at_machine(id);
            if store.cancel_in_act(id.as_str(), move |events| {
                canceling.calcifer.publish(&canceling.id, events);
                canceling.calcifer.wake(&canceling.id);
            }) {
                return Ok(None);
            }
        }
        // Only a run of Calcifer's own is ever in it. A project's save can take long, and its stop holds up nobody else's.
        let own = matches!(self.run_store(id.as_str())?, store::RunStore::Maintenance(_));
        let past = own.then(|| lock(&self.past_cancel));
        if past.as_ref().is_some_and(|past| past.contains(id)) {
            return Err(Error::Refused(::api::error::Error::conflict("operation_goes_on", "This can't be stopped once it began.")));
        }
        // Its machine hears it before it's written down: that write may wait for a disk that this very run keeps busy (cl-1906), or for another
        // program that has the project's file.
        let there = |row: &Option<RunRow>| row.as_ref().filter(|row| should_stop_at_machine(row.state)).map(|row| row.attempt);
        let told = there(&self.with_run_store(id.as_str(), |store| store.run(id.as_str()))?);
        if told.is_some() { self.stop_at_machine(id); }
        let events = self.with_run_store(id.as_str(), |store| store.request_cancel(id.as_str()))?;
        drop(past);
        self.publish(id, events);
        self.wake(id);
        let row = self.with_run_store(id.as_str(), |store| store.run(id.as_str()))?;
        // One that was sent meanwhile: its driver may be blocked on attach/send/retry.
        if there(&row).is_some_and(|attempt| told != Some(attempt)) { self.stop_at_machine(id); }
        Ok(match row {
            Some(row) => Some(self.record(&row)?),
            None => None,
        })
    }

    /// Cancels `machine`'s updates yet to end whose key `superseded` names, as `cancel` does, an unsent one saying `why` (cl-1196). The
    /// runs it ended or asked its machine to end.
    pub(crate) fn supersede(&self, machine: &str, superseded: impl Fn(&str) -> bool, why: &str) -> store::Result<Vec<RunId>> {
        let ended = self.store.supersede(machine, superseded, why)?;
        Ok(ended
            .into_iter()
            .map(|(id, events)| {
                self.publish(&id, events);
                self.wake(&id);
                id
            })
            .collect())
    }

    /// Tells run `id`'s machine to cancel it now, on its own: `cancel` keeps the request.
    pub(crate) fn stop_at_machine(self: &Arc<Self>, id: &RunId) {
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            let (me, id) = (self.clone(), id.clone());
            runtime.spawn(async move { me.tell_cancel(&id).await });
        }
    }

    /// Moves run `id`, waiting for its machine, to `machine`, which finishes it sooner (cl-1073): one held here (its machine updating)
    /// goes there now; one in its machine's queue is canceled there before it starts and sent again, the same run, there
    /// (`Store::moved`). Whether it goes: one that started, is canceled, or reads a file only its machine keeps, stays.
    pub(crate) fn move_to(self: &Arc<Self>, id: &RunId, machine: &str, unbegun: bool) -> bool {
        let Ok(Some(row)) = self.with_run_store(id.as_str(), |store| store.run(id.as_str())) else { return false };
        // A run started there moves only on its machine's word that it runs on its CPU alone, its GPU work not begun (`unbegun`,
        // cl-1107: an orchestrator whose call waits for its weights or a GPU): nothing it did there is lost.
        let started = row.started_at_ms.is_some() && !unbegun;
        if !matches!(row.state, State::Queued | State::Accepted) || row.cancel_requested || started || row.machine.as_deref() == Some(machine) {
            return false;
        }
        let kept_there = |input: &v1::InputFile| !row.inputs.iter().any(|(digest, _)| digest.to_string() == input.digest);
        // Between two goes of one run, what the last one made comes here from the machine that made it first (`write_go`).
        let owed = || self.with_run_store(id.as_str(), |store| store.outputs_to_export(id.as_str())).is_ok_and(|owed| !owed.is_empty());
        if row.spec.inputs.iter().any(kept_there) || owed() {
            return false;
        }
        if row.state == State::Queued {
            return match self.with_run_store(id.as_str(), |store| store.moved(id.as_str(), machine)) {
                Ok(Some(events)) => {
                    self.publish(id, events);
                    self.wake(id);
                    true
                }
                _ => false,
            };
        }
        if lock(&self.moving).insert(id.clone(), machine.to_owned()).is_some() {
            return false;
        }
        self.stop_at_machine(id);
        true
    }

    /// Whether run `id` is going to another machine (`move_to`).
    pub(crate) fn moving(&self, id: &RunId) -> bool {
        lock(&self.moving).contains_key(id)
    }

    /// Asks run `id`'s machine to cancel it, by the link its driver uses; what it answers is the driver's to record.
    async fn tell_cancel(self: &Arc<Self>, id: &RunId) {
        let Some((link, sent)) = self.at_its_machine(id).await else { return };
        let _ = link.cancel(&sent).await;
    }

    /// Run `id`'s machine, by the link its driver uses, and what it's called there. None: it has none, or is over.
    async fn at_its_machine(&self, id: &RunId) -> Option<(Link, store::Sent)> {
        let row = self.with_run_store(id.as_str(), |store| store.run(id.as_str())).ok()??;
        let machine = self.machine_name_now(row.machine.as_ref().filter(|_| should_stop_at_machine(row.state))?);
        let link = self.link(&machine).ok()??;
        self.still_there(id.as_str()).ok()?;
        let link = match self.run_store(id.as_str()) {
            Ok(store::RunStore::Project(store)) => private_io::existing_run_link(&store.located(), &machine, &link).await.ok()?,
            _ => link,
        };
        Some((link, row.sent_id()))
    }

    /// Run `id`'s machine keeps the GPU of its project free for the next ask, as long as what this gives is there.
    pub(crate) fn hold(self: &Arc<Self>, id: &RunId) -> Hold {
        let (calcifer, id) = (self.clone(), id.clone());
        Hold(tokio::spawn(async move {
            let Some((link, sent)) = calcifer.at_its_machine(&id).await else { return };
            drop(calcifer);
            if let Ok(mut held) = link.hold(&sent).await {
                while held.next().await.is_some() {}
            }
        }))
    }

    /// What a failed run of a package that says it needs another cozy than this one says of that (cl-978): where its module can't be used here
    /// at all, or crashed. Nothing where the machine or the request is why, nor of an error that the package gives itself: it may only hand
    /// on another's.
    fn says_what_cozy_it_lacks(&self, row: &store::RunRow, outcome: &mut v1::Outcome) {
        let Some(reason) = outcome.reason.as_mut().filter(|_| outcome.status == "failed") else { return };
        if !matches!(reason.code.as_str(), "wasm_module_invalid" | "wasm_compile_failed" | "wasm_instantiate_failed" | "package_family_unknown" | "package_prepare_interface_invalid" | "custom_kernel_manifest_invalid" | "wasm_trap") { return; }
        let (target, release) = row.target.split_once('@').unwrap_or((&row.target, ""));
        let package = target.splitn(3, '/').take(2).collect::<Vec<_>>().join("/");
        let here = || self.packages()?.cached_package(&package)?.2.cozy.clone();
        // One that its machine installed from a Hub.
        let kept = || ::api::hub::cards::kept(self.machines()?.hubs.home().root(), row.hub.as_ref()?.as_str(), &package, release)?.interface.cozy;
        let Some(cozy) = here().or_else(kept).and_then(|req| ::api::package_manifest::lacked_cozy(&req, ::api::release())) else { return };
        let lacks = format!("{package} says it needs {cozy}, and this is Cozy {}", ::api::release());
        let why = std::mem::take(&mut reason.message);
        // The host's own words are for the package's author, and a page shows nothing of a message they are in: they go to the details.
        reason.message = match reason.code.as_str() {
            "wasm_trap" => format!("It crashed. {lacks}, which may be why."),
            _ => format!("{lacks}."),
        };
        reason.detail = [why.as_str(), &reason.detail].into_iter().filter(|text| !text.is_empty()).collect::<Vec<_>>().join("\n");
    }

    /// Access the locally installed `.wasm` package store when the HTTP API layer is attached.
    pub(crate) fn packages(&self) -> Option<Arc<packages_store::PackagesStore>> {
        self.api
            .get()
            .and_then(Weak::upgrade)
            .map(|api| Arc::clone(&api.packages))
    }

    /// Run `id`, as its record says now.
    pub(crate) fn run_now(&self, id: &RunId) -> Option<Run> {
        let row = self.run_store(id.as_str()).and_then(|store| store.run(id.as_str())).ok().flatten()?;
        self.record(&row).ok()
    }

    /// The run as the API answers it, with what it is doing now.
    pub(crate) fn record(&self, row: &RunRow) -> Result<Run, Error> {
        let journal=self.row_store(row)?;
        let mut run=journal.record(row)?;
        run.display_label = display_label::for_run(run.kind, &run.target, self.packages().as_deref());
        if let Some(machine) = &run.machine { run.machine = Some(self.machine_name_now(machine)); }
        let owned=match &journal {store::RunStore::Project(store)=>row.owner==store.project_id(),store::RunStore::Maintenance(_)=>true};
        if owned && let Some(label) = self.api().and_then(|api| api.enhancer.run_display_label(&row.id)) {
            run.display_label = label;
        }
        if let Some((id, name)) = project_of(row) {
            (run.project_id, run.project) = (Some(id), Some(name));
        }
        if owned { self.live_gpu(&mut run); }
        let mut place = None;
        if let Some(live) = lock(&self.live).get(&row.id).filter(|_| owned) {
            run.waiting.clone_from(&live.waiting);
            place = live.place;
            run.progress.clone_from(&live.progress);
            run.text = texts(live);
            let said: Vec<Warning> = (live.warned.iter())
                .filter(|text| !run.warnings.iter().any(|warning| warning.message == **text))
                .map(|text| Warning { code: "log".into(), message: text.clone() })
                .collect();
            run.warnings.extend(said);
        }
        // Its results coming here once it ended.
        if owned && matches!(run.status, RunStatus::Completed | RunStatus::Failed | RunStatus::Canceled) {
            run.arriving = self.arriving(&row.id);
        }
        if queued(&run) {
            // Its machine's count, else the runs waiting ahead of it for that machine.
            run.queue_position = match place {
                Some(place) => Some(place),
                None => Some(journal.queued_ahead(run.machine.as_deref(),run.number)?+1),
            };
        }
        run.stalled=owned.then(||self.stalled(&run)).flatten();
        let project = (!row.owner.is_empty()).then_some(row.owner.as_str());
        self.enrich_run_leases(project, &mut run);
        Ok(run)
    }

    /// Whether `run`, as its machine's `StatusFrame` reports from OS/GPU meters, has confirmed
    /// stall evidence (`design/liveness.md` §2, cl-1375). Calcifer never re-judges by frame age.
    fn stalled(&self, run: &Run) -> Option<Stalled> {
        if run.status != RunStatus::InProgress || queued(run) || self.waits_for(&run.id) == WaitKind::Gpus {
            return None;
        }
        let machine = run.machine.clone()?;
        if lock(&self.behind).get(&machine).is_some_and(|runs| runs.contains_key(run.id.as_str())) {
            return None;
        }
        let frame = self.machines()?.frame(&machine)?;
        let report = frame
            .runs
            .iter()
            .find(|r| store::calcifer_id(&r.id) == run.id.as_str())
            .and_then(|r| r.liveness.as_ref())?;
        report.is_stalled().then(|| Stalled {
            since_ms: report.since_ms,
            machine,
        })
    }

    /// Whether run `machine_run_id` (as reported in a machine's `StatusFrame`, possibly with a
    /// `~<attempt>` suffix) is currently stalled (`no_progress`).
    pub(crate) fn is_run_stalled(&self, machine_run_id: &str) -> bool {
        let id = store::calcifer_id(machine_run_id);
        let Ok(Some(row)) = self.with_run_store(id, |store| store.run(id)) else {
            return false;
        };
        let Ok(run) = self.record(&row) else {
            return false;
        };
        run.stalled.is_some()
    }

    /// This computer slept, or went without a turn: it heard nothing meanwhile, which says nothing of what a run did.
    pub(crate) fn woke(&self) {
        self.opened_ms.store(store::now_ms(), std::sync::atomic::Ordering::Relaxed);
    }

    /// Says once, on its record, that a run stopped moving, and where. The run
    /// goes on: only its owner ends it. False when no run is unsettled, Calcifer's own or an open project's, so none can stall.
    pub(crate) fn notice_stalled(&self) -> bool {
        let Ok(unsettled) = self.each_store(|store| store.unsettled()).map(|lists| lists.into_iter().flatten().collect::<Vec<_>>()) else { return true };
        let any = !unsettled.is_empty();
        for id in unsettled {
            let Ok(Some(row)) = self.with_run_store(id.as_str(), |store| store.run(id.as_str())) else { continue };
            let Ok(run) = self.record(&row) else { continue };
            let Some(stalled) = &run.stalled else { continue };
            if run.warnings.iter().any(|warning| warning.code == "no_progress") {
                continue;
            }
            let minutes = (store::now_ms() - stalled.since_ms) / 60_000;
            let warning = Warning {
                code: "no_progress".into(),
                message: format!(
                    "Run {} hasn't made progress for {minutes}m on {}. It keeps running until you cancel it.",
                    run.name, stalled.machine
                ),
            };
            warn!(run = %id, "no progress for {minutes}m on {}", stalled.machine);
            if let Err(e) = self.warn(&id, &warning) {
                warn!(run = %id, "{e}");
            }
        }
        any
    }

    /// The live events a stream opening now starts with.
    pub(crate) fn live(&self, id: &RunId) -> Vec<Event> {
        let live = lock(&self.live);
        let Some(live) = live.get(id) else {
            return vec![];
        };
        let waiting = live.waiting.clone().map(|reason| Event::Waiting { reason, gpus: live.gpus });
        let progress = live
            .progress
            .clone()
            .map(|progress| Event::Progress { progress });
        waiting.into_iter().chain(progress).chain(spoken(live)).chain(live.calling.iter().cloned().map(writing)).collect()
    }

    /// What `id` has thought and said so far, whole.
    pub(crate) fn live_text(&self, id: &RunId) -> Vec<Event> {
        lock(&self.live).get(id).map(spoken).unwrap_or_default()
    }

    #[cfg(test)]
    pub(crate) fn push_words_for_test(&self, id: &RunId, attempt: u32, text: &str) {
        let speaker = ("text".to_owned(), 0, false);
        self.words(
            id,
            attempt,
            &Words::from([(speaker.clone(), text.to_owned())]),
            &speaker,
        );
    }

    #[cfg(test)]
    pub(crate) fn clear_live_for_test(&self, id: &RunId) {
        lock(&self.live).remove(id);
    }

    /// Records or updates a machine and wakes the runs waiting on it.
    pub(crate) fn put_machine(&self, machine: &MachineRow) -> Result<(), Error> {
        self.store.put_machine(machine)?;
        self.touch(&machine.name);
        self.machine_changed();
        Ok(())
    }

    /// Records or updates a machine together with a pre-built in-process [`Link`] (bypassing
    /// HTTP/TLS), then wakes drivers and watchers waiting on it.
    pub(crate) fn put_machine_with_link(&self, machine: &MachineRow, link: Link) -> Result<(), Error> {
        self.store.put_machine(machine)?;
        {
            let mut machines = lock(&self.machines);
            let entry = machines.entry(machine.name.clone()).or_insert_with(|| Machine {
                changed: watch::channel(()).0,
                link: None,
                sending: Arc::default(),
            });
            entry.link = machine.endpoint.clone().map(|endpoint| (endpoint, link));
            entry.changed.send_replace(());
        }
        self.machine_changed();
        Ok(())
    }

    /// Drops any cached [`Link`] for `name` (used when an in-process local machine stops).
    pub(crate) fn clear_link(&self, name: &str) {
        if let Some(entry) = lock(&self.machines).get_mut(name) {
            entry.link = None;
            entry.changed.send_replace(());
        }
    }

    /// Ends the connection to `name` and all that runs over it: the next one is signed with the key as it is then. Answers a last one
    /// under the key it had.
    pub(crate) fn cut_link(&self, name: &str) -> Option<Link> {
        let mut machines = lock(&self.machines);
        let entry = machines.get_mut(name)?;
        let last = entry.link.take().and_then(|(_, link)| link.cut());
        entry.changed.send_replace(());
        last
    }

    /// Wakes the runs and exports waiting on the machine: what is known of it changed.
    pub(crate) fn touch(&self, name: &str) {
        if let Some(entry) = lock(&self.machines).get(name) {
            entry.changed.send_replace(());
        }
    }

    /// The machines and their Hubs, once they serve this core.
    pub(crate) fn machines(&self) -> Option<Arc<machines::Machines>> {
        self.granting.get().and_then(Weak::upgrade)
    }

    /// Why the machine is ending by its Hub's word; None for one that answers or may.
    pub(crate) fn closing(&self, name: &str) -> Option<String> {
        self.machines()?.closing(name)
    }

    /// Why nothing can run on the machine (cl-977).
    pub(crate) fn broken(&self, name: &str) -> Option<::api::machine::Broken> {
        self.machines()?.broken(name)
    }

    /// Records the machine as gone for good: what it held returns to Calcifer's queue (`Store::requeue_machine`, cl-1132). A project's
    /// run held under a name it had before returns as its driver finds that name is this machine. Answers the runs it moved.
    pub(crate) fn machine_ended(&self, name: &str, reason: &str) -> Result<HashSet<RunId>, Error> {
        let events = self.store.machine_ended(name, reason, &|id| self.unkept(id))?;
        self.requeued(name, events, &store::ended_why(name, reason))
    }

    /// A rental its Hub is placing on another host (th-405): what its last host held returns to Calcifer's queue as from a machine
    /// lost, saying `why`. The rental stays, booting.
    pub(crate) fn machine_replaced(&self, name: &str, why: &str) -> Result<(), Error> {
        let events = self.store.requeue_machine(name, why, &|id| self.unkept(id))?;
        self.requeued(name, events, why)?;
        Ok(())
    }

    /// `events` of the runs `name` held in Calcifer's own journal, and every project's the same (`why`): each is told and woken,
    /// and nothing dials the address it had. A project whose requeue errs is said and passed over: its runs' drivers, woken by the
    /// machine's change, settle them (`drive`'s ended machine).
    fn requeued(&self, name: &str, mut events: Vec<(RunId, Event)>, why: &str) -> Result<HashSet<RunId>, Error> {
        for owner in self.owners() {
            // Tried, as every project is: one under a lock keeps its runs as they were.
            if let Ok(store) = owner.try_store() {
                match store.requeue_machine(name, why, &|id| self.unkept(id)) {
                    Ok(left) => events.extend(left),
                    Err(e) => warn!(machine = name, "a project's runs on it, back to the queue: {e}"),
                }
            }
        }
        let mut woken = HashSet::new();
        for (id, event) in events {
            self.publish(&id, vec![event]);
            woken.insert(id);
        }
        for id in &woken {
            self.wake(id);
        }
        if let Some(entry) = lock(&self.machines).get_mut(name) {
            entry.link = None;
            entry.changed.send_replace(());
        }
        self.machine_changed();
        Ok(woken)
    }

    /// Renames a machine that has not served (its Hub named it); its runs move with it, and the
    /// old name stays its alias. The open projects that chose it choose it by its new name (cl-1106).
    pub(crate) fn rename_machine(&self, old: &str, new: &str) -> Result<bool, Error> {
        let renamed = self.store.rename_machine(old, new)?;
        if renamed {
            {
                let mut machines = lock(&self.machines);
                for name in [old, new] {
                    if let Some(entry) = machines.remove(name) {
                        entry.changed.send_replace(());
                    }
                }
            }
            if let Some(api) = self.api.get().and_then(Weak::upgrade) {
                api.projects.machine_renamed(&api, old);
            }
            self.machine_changed();
        }
        Ok(renamed)
    }

    /// Adds a warning to an unsettled run.
    pub(crate) fn warn(&self, id: &RunId, warning: &::api::calcifer::Warning) -> Result<(), Error> {
        let events = self.with_run_store(id.as_str(), |store| store.warn(id.as_str(), warning))?;
        self.publish(id, events);
        Ok(())
    }

    pub(crate) fn serve_api(&self, api: &Arc<api::Api>) {
        let _ = self.api.set(Arc::downgrade(api));
    }

    /// The HTTP API serving this Calcifer, when hosted by `serve::serve`.
    pub(crate) fn api(&self) -> Option<Arc<api::Api>> {
        self.api.get().and_then(Weak::upgrade)
    }

    /// Lets `machines` mint what each send carries to its Hub.
    pub(crate) fn serve_with(&self, machines: &Arc<machines::Machines>) {
        let _ = self.granting.set(Arc::downgrade(machines));
    }

    /// What the send of `run` as `spec` carries besides it: its Hub access and model-source
    /// tokens, minted now (`asked`: its machine waits for them, `needs_access`). Without machines (a bare core) it carries the run's Hub origin only.
    async fn access(&self, run: &RunRow, spec: &v1::RunSpec, asked: bool) -> Result<access::Access, Stop> {
        let Some(machines) = self.machines() else {
            return Ok(access::Access::default());
        };
        machines
            .access(run, spec, asked)
            .await
            .map_err(|denied| match denied {
                access::Denied::Refused(reason) => Stop::Refused(reason),
                access::Denied::Unreachable(message) | access::Denied::NoConnection(message) => Stop::Waiting(message),
            })
    }

    /// `run`'s turn to send to `machine`, and what its send to this computer's own carries, got before: a Hub that's slow to answer holds up
    /// only the run that needs it. A warm set's is merged in its turn.
    async fn turn<'a>(&self, run: &RunRow, machine: &str, sending: &'a tokio::sync::Mutex<()>, asked: bool) -> Result<(Option<access::Access>, tokio::sync::MutexGuard<'a, ()>), Stop> {
        if machine != "local" || run.spec.set.is_some() {
            return Ok((None, sending.lock().await));
        }
        loop {
            let access = self.access(run, &run.spec, asked).await?;
            let turn = sending.lock().await;
            // The machine goes on with what's signed last, for all runs: one that came since it was asked for has to be in it.
            if self.machines().is_none_or(|machines| machines.covers(run, &access)) {
                return Ok((Some(access), turn));
            }
        }
    }

    /// Ends a run no machine took, with `reason`.
    pub(crate) fn fail(&self, id: &RunId, reason: Reason) -> Result<(), Error> {
        let events = self.with_run_store(id.as_str(), |store| store.fail(id.as_str(), reason))?;
        self.publish(id, events);
        self.wake(id);
        Ok(())
    }

    /// The machine's connection, shared with its runs' drivers; none while it has no endpoint.
    pub(crate) fn link(&self, name: &str) -> Result<Option<Link>, String> {
        self.machine(name).map(|(_, link, _, _)| link)
    }

    /// Records the warm set the machine reported, which a warm run's item is merged into.
    pub(crate) fn observe_warm(&self,machine:&str,items:Vec<v1::WarmItem>) {
        let mut warm=lock(&self.warm);
        if let Some(known)=warm.get_mut(&(None,machine.into())) {
            for prior in known { if let Some(item)=items.iter().find(|item|same_warm(prior,item)) {prior.holds.clone_from(&item.holds);prior.held_back.clear();} }
        }
    }
    /// The items of `items` Calcifer's own runs set on `machine`. `held_back` stays: Engine's fixed reason why an item holds
    /// less, which names nothing of a project.
    pub(crate) fn maintenance_warm(&self,machine:&str,items:Vec<v1::WarmItem>)->Vec<v1::WarmItem> {
        match self.maintenance_store().warm_items(machine) {
            Ok(ours) => items.into_iter().filter(|item| ours.iter().any(|known| same_warm(known, item))).collect(),
            Err(e) => { warn!("reading the warm items this controller's runs set: {e}"); vec![] }
        }
    }

    /// The machine's downloads, as its Status lists them (none: it went quiet). A run with bytes still to come, none of
    /// whose own downloads moves while other runs' do, waits behind those: it says so, its progress moves with them, and
    /// it never reads stalled.
    pub(crate) fn observe_downloads(&self, machine: &str, activity: &[v1::Operation]) {
        let downloads: Vec<&v1::Operation> = activity.iter().filter(|op| op.kind == "download").collect();
        let moving = |op: &&v1::Operation| download_moving(op);
        let left = |op: &&v1::Operation| op.bytes_total == 0 || op.bytes_done < op.bytes_total;
        let waiting: HashSet<&String> = downloads.iter().flat_map(|op| &op.runs).collect();
        // A run waiting on a download that moves moves with it (cl-1205): it says no bytes of its own, so its progress moves as the
        // download's do, at most every `LINE_MOVED_MS`, and it never reads stalled.
        for run in waiting.iter().copied().filter(|run| downloads.iter().any(|op| op.runs.contains(*run) && moving(op))) {
            if let Ok(id) = RunId::try_from(store::calcifer_id(run).to_owned()) {
                self.line_moved(&id);
            }
        }
        self.observe_fetched(machine, &downloads, &waiting);
        let mut behind = HashMap::new();
        for run in waiting {
            let (own, others): (Vec<&v1::Operation>, Vec<&v1::Operation>) = downloads.iter().partition(|op| op.runs.contains(run));
            let ahead: Vec<&v1::Operation> = others.into_iter().filter(moving).collect();
            if ahead.is_empty() || own.iter().any(moving) || !own.iter().any(left) {
                continue;
            }
            let mut names: Vec<String> = (ahead.iter().flat_map(|op| &op.runs))
                .map(|id| self.run_store_by(id, project::RunOwner::try_store).and_then(|store| store.run(id)).ok().flatten().map_or_else(|| "another run".to_owned(), |row| self.named_for(&row, run)))
                .collect();
            names.sort();
            names.dedup();
            let rest: u64 = ahead.iter().map(|op| op.bytes_total.saturating_sub(op.bytes_done)).sum();
            behind.insert(run.clone(), format!("waiting for {} to finish downloading ({} to go)", names.join(" and "), bytes(rest as f64)));
        }
        let was = lock(&self.behind).insert(machine.to_owned(), behind.clone()).unwrap_or_default();
        for (id, reason) in was.into_iter().filter(|(id, _)| !behind.contains_key(id)) {
            let Ok(id) = RunId::try_from(id) else { continue };
            let said = lock(&self.live).get(&id).is_some_and(|live| live.waiting.as_ref() == Some(&reason));
            if said {
                self.not_waiting(&id);
            }
        }
        for (id, reason) in behind {
            let Ok(id) = RunId::try_from(id) else { continue };
            self.waiting(&id, reason);
            self.line_moved(&id);
        }
    }

    /// How much of what they wait for has come: the runs in `waiting` say it in their progress, and those whose prompt is rewritten on
    /// `machine` in their wait (`rewrites_said`). Reads no project's store: one that's being locked holds up no machine.
    fn observe_fetched(&self, machine: &str, downloads: &[&v1::Operation], waiting: &HashSet<&String>) {
        let of = |id: &str| -> Vec<&v1::Operation> {
            downloads.iter().copied().filter(|op| op.runs.iter().any(|run| store::calcifer_id(run) == id)).collect()
        };
        let mut said = vec![];
        {
            let mut live = lock(&self.live);
            for id in waiting.iter().filter_map(|run| RunId::try_from(store::calcifer_id(run).to_owned()).ok()) {
                let Some(progress) = live.get_mut(&id).and_then(|live| live.progress.as_mut()).filter(|progress| !progress.waiting_on.is_empty()) else { continue };
                let now = fetched(of(id.as_str())).unwrap_or_default();
                if (progress.fetched, progress.to_fetch) != now {
                    (progress.fetched, progress.to_fetch) = now;
                    said.push((id, Event::Progress { progress: progress.clone() }));
                }
            }
        }
        for event in said {
            let _ = self.events.send(event);
        }
        self.rewrites_said(Some((machine, downloads)));
    }

    /// Each run whose prompt is being rewritten says where that is, by the very run that rewrites it: what of `downloads`, its machine's, that
    /// one waits for, else its stage. None: a run entered a stage, and only one that tells something is said.
    fn rewrites_said(&self, downloads: Option<(&str, &[&v1::Operation])>) {
        let rewrites = self.api().map(|api| api.enhancer.runs()).unwrap_or_default();
        let mut live = lock(&self.live);
        let waiting = live.iter().filter(|(_, live)| live.waits_for == WaitKind::Rewriting);
        let said: Vec<(RunId, String)> = waiting.filter_map(|(id, waits)| {
            let rewrite = waits.rewriting.as_ref().filter(|rewrite| downloads.is_none_or(|(machine, _)| machine == rewrite.machine))?;
            let run = rewrites.get(&rewrite.key);
            let its = |op: &&v1::Operation| op.runs.iter().any(|by| run.is_some_and(|run| store::calcifer_id(by) == run.as_str()));
            let ops: Vec<&v1::Operation> = downloads.into_iter().flat_map(|(_, downloads)| downloads).copied().filter(its).collect();
            let reason = match fetched(ops.iter().copied()) {
                Some((done, total)) => {
                    let names: Vec<&str> = ops.iter().map(|op| op.subject.rsplit('/').next().unwrap_or(&op.subject)).collect();
                    format!("downloading {} to rewrite your prompt: {} of {}", names.join(" and "), bytes(done as f64), bytes(total as f64))
                }
                None => {
                    let progress = run.and_then(|run| live.get(run)).and_then(|run| run.progress.as_ref());
                    progress.and_then(|progress| rewrite.said(&progress.stage)).or_else(|| downloads.map(|_| rewrite.waits()))?
                }
            };
            (waits.waiting.as_ref() != Some(&reason)).then(|| (id.clone(), reason))
        }).collect();
        for (id, reason) in said {
            if let Some(live) = live.get_mut(&id) { live.waiting = Some(reason.clone()); }
            let _ = self.events.send((id, Event::Waiting { reason, gpus: None }));
        }
    }

    /// A run waiting behind other runs' downloads moved as they did: its progress says so, at most every
    /// `LINE_MOVED_MS`, though it said nothing itself.
    fn line_moved(&self, id: &RunId) {
        let now = store::now_ms();
        let progress = {
            let mut live = lock(&self.live);
            let Some(progress) = live.get_mut(id).and_then(|live| live.progress.as_mut()) else { return };
            if now - progress.at_ms < LINE_MOVED_MS {
                return;
            }
            progress.at_ms = now;
            progress.clone()
        };
        let _ = self.events.send((id.clone(), Event::Progress { progress }));
    }

    /// What run `id` has said that its journal hasn't: written there as its machine is lost, or never says how it ended. Its journal's
    /// write asks (`store::Said`), so `live` is never held while a journal is waited for.
    fn unkept(&self, id: &RunId) -> Option<store::Unkept> {
        lock(&self.live).get(id).and_then(Live::unkept)
    }

    /// Returns the run to Calcifer's queue, its machine lost (`Store::requeue`, cl-1132); `unsent`: only one never sent.
    fn requeue(&self, id: &RunId, why: &str, unsent: bool) {
        match self.with_run_store(id.as_str(), |store| store.requeue(id.as_str(), why, unsent, &|id| self.unkept(id))) {
            Ok(events) => self.publish(id, events),
            Err(e) => warn!(run = %id, "{e}"),
        }
    }

    /// Whether unsent `run` stays with its machine, which can't be reached (`error`, `Machines::reach`'s): it's a call asked on that rental
    /// (`--on`), and the Hub doesn't say that it ended. Not one that Cozy asked for itself and waits for (`awaited`): that goes on without it.
    fn stays_there(&self, run: &RunRow, error: &::api::error::Error) -> bool {
        let rental = |name: &str| self.store.machine(name).ok().flatten().is_some_and(|row| row.kind == ::api::calcifer::MachineKind::Rental);
        let asked = run.pinned && run.kind == ::api::calcifer::Kind::Call && !lock(&self.awaited).contains_key(&run.id);
        asked && error.code == machines::UNREACHABLE && run.machine.as_deref().is_some_and(rental)
    }

    /// An unsent run whose machine can't take it now (`why`): a call returns to Calcifer's queue (cl-1132); a machine's own job fails
    /// `code`, as it was for that machine.
    fn left_unsent(&self, run: &RunRow, why: &str, code: &str) {
        if run.kind == ::api::calcifer::Kind::Call {
            return self.requeue(&run.id, why, true);
        }
        let reason = Reason { code: code.into(), message: format!("{why}, so {} can't run there", self.named(run)), ..Default::default() };
        match self.with_run_store(run.id.as_str(), |store| store.fail(run.id.as_str(), reason)) {
            Ok(events) => self.publish(&run.id, events),
            Err(e) => warn!(run = %run.id, "{e}"),
        }
    }

    /// Whoever asked for a run has noted that it's theirs. One whose machine ended before that was left to wait in the queue, as nobody's
    /// (`project::taken_back`), so the queue is looked at again (cl-1799).
    pub(crate) fn noted(&self) {
        if let Some(machines) = self.machines() { machines.placing.notify_one(); }
    }

    /// Places an unplaced run on `machine`.
    pub(crate) fn place(&self, id: &RunId, machine: &str) -> Result<bool, Error> {
        // Noted first: once it's there, the machine's end can take it back before this goes on (cl-1799).
        let before = lock(&self.awaited).get_mut(id).map(|last| std::mem::replace(last, machine.to_owned()));
        let placed = self.with_run_store(id.as_str(), |store| store.place(id.as_str(), machine));
        if !matches!(placed, Ok(true))
            && let Some(before) = before
            && let Some(last) = lock(&self.awaited).get_mut(id).filter(|last| last.as_str() == machine)
        {
            *last = before;
        }
        let placed = placed?;
        self.wake(id);
        Ok(placed)
    }

    /// Sends the run's events; a lifecycle event says why the run waits now, as its record does.
    fn publish(&self, id: &RunId, events: Vec<Event>) {
        let (waiting, progress, text) = lock(&self.live)
            .get(id)
            .map_or((None, None, vec![]), |live| (live.waiting.clone(), live.progress.clone(), texts(live)));
        for mut event in events {
            // An update settling frees the runs held behind it; one its machine took tells them it runs there (cl-1236).
            if let Event::InProgress { run, .. } | Event::Completed { run, .. } | Event::Failed { run, .. } | Event::Canceled { run, .. } = &event
                && run.kind == ::api::calcifer::Kind::Update
                && let Some(machine) = &run.machine
            {
                self.touch(machine);
            }
            if let Event::Created { run, .. }
            | Event::Queued { run, .. }
            | Event::InProgress { run, .. } = &mut event
            {
                run.waiting.clone_from(&waiting);
                run.progress.clone_from(&progress);
                run.text.clone_from(&text);
                run.stalled = self.stalled(run);
                self.live_gpu(run);
            }
            if let Event::Created { run, .. }
            | Event::Queued { run, .. }
            | Event::InProgress { run, .. }
            | Event::Completed { run, .. }
            | Event::Failed { run, .. }
            | Event::Canceled { run, .. } = &event
                && let Some(project_id) = run.project_id.as_deref()
            {
                crate::events::project_run_changed(project_id, &run.id);
            }
            let _ = self.events.send((id.clone(), event));
        }
    }

    /// `speaker` of run `id` says no more, which its followers hear before anything of it is kept.
    fn words_ended(&self, id: &RunId, speaker: &Speaker) {
        let said = {
            let mut live = lock(&self.live);
            let Some(live) = live.get_mut(id).filter(|live| !live.words_ended) else { return };
            live.words_ended = true;
            heard_as(speaker, live.attempt, live.words.get(speaker).map_or(0, String::len), String::new(), live.text_seq)
        };
        let _ = self.events.send((id.clone(), said));
    }

    /// What run `id`'s outputs say now, as a stream of `attempt` from its machine heard them whole (`heard`), `speaker`'s words the
    /// newest (xs-209): what Calcifer holds of them grows, and the run's followers hear what was added. A stream that says what is
    /// held (attached again, or another attempt that answers the same) adds nothing. One that says anything else is another answer:
    /// it takes the place of all that is held, and followers hear it from its start. Its journal has it after they do.
    fn words(&self, id: &RunId, attempt: u32, heard: &Words, speaker: &Speaker) {
        let (news, unkept) = {
            let mut live = lock(&self.live);
            let live = live.entry(id.clone()).or_default();
            if live.progress.is_none() {
                live.progress = Some(Progress {
                    stage: if speaker.2 { "thinking" } else { "answering" }.into(),
                    at_ms: store::now_ms(),
                    ..Default::default()
                });
            }
            if live.words.is_empty() {
                live.attempt = attempt;
            }
            let (now, held) = (
                heard[speaker].as_str(),
                live.words.get(speaker).map_or("", String::as_str),
            );
            if held.starts_with(now) {
                return;
            }
            // It is past all that is held, so the stream has said every other item too.
            let same = live
                .words
                .iter()
                .all(|(other, words)| other == speaker || heard.get(other) == Some(words));
            let news = if let Some(added) = now.strip_prefix(held).filter(|_| same) {
                let news = heard_as(
                    speaker,
                    live.attempt,
                    held.len(),
                    added.to_owned(),
                    live.text_seq,
                );
                live.words.entry(speaker.clone()).or_default().push_str(added);
                live.text_seq += 1;
                vec![news]
            } else {
                live.words.clone_from(heard);
                live.words_ended = false;
                live.kept.clear();
                live.attempt = attempt;
                spoken(live)
            };
            (news, live.due(speaker).then(|| live.unkept()).flatten())
        };
        for event in news {
            let _ = self.events.send((id.clone(), event));
        }
        if let Some(unkept) = unkept {
            self.keep(id, unkept);
        }
    }

    /// Writes `words` into run `id`'s journal, now or not at all: whatever has the database, its stream is read on. Its next word
    /// tries again with all that waits.
    fn keep(&self, id: &RunId, words: store::Unkept) {
        let kept = self.run_store_by(id.as_str(), project::RunOwner::try_store).and_then(|store| store.keep_words(id.as_str(), &words, true));
        let mut live = lock(&self.live);
        let Some(live) = live.get_mut(id) else { return };
        match kept {
            Ok(()) => live.kept.extend(words.pieces.into_iter().map(|(speaker, at, words)| (speaker, at + words.len()))),
            Err(e) if !std::mem::replace(&mut live.unwritten, true) => warn!(run = %id, "its words so far can't be written down yet: {e}"),
            Err(_) => {}
        }
    }

    /// Writes all that run `id` said into its journal, waited for: it ends partway, or is sent again.
    fn keep_all(&self, id: &RunId) -> store::Result<()> {
        self.unkept(id).map_or(Ok(()), |words| self.with_run_store(id.as_str(), |store| store.keep_words(id.as_str(), &words, false)))
    }

    /// What the Calcifer before this one heard `id` say, for whoever reads it before its machine says it again, or never does.
    fn recall(&self, id: &RunId) {
        // Its folder is asked for in its turn there: this may open the journal anew.
        match self.with_run_store(id.as_str(), |store| if self.still_there(id.as_str()).is_ok() { store.words(id.as_str()) } else { Ok(Default::default()) }) {
            Ok((_, words)) if words.is_empty() => {}
            Ok((attempt, words)) => {
                let mut live = lock(&self.live);
                let live = live.entry(id.clone()).or_default();
                live.kept = words.iter().map(|(speaker, words)| (speaker.clone(), words.len())).collect();
                (live.attempt, live.words) = (attempt, words);
            }
            Err(e) => warn!(run = %id, "{e}"),
        }
    }

    /// Whether run `id` waits until its project is opened (`folder_moved`), whatever the driver that was let go still finds out. Asked with
    /// `live` held: `retire_project` takes the route before it.
    fn waits_for_its_project(&self, id: &RunId, live: &Live) -> bool {
        live.waiting.as_deref() == Some(LET_GO) && !lock(&self.run_owners).contains_key(id.as_str())
    }

    /// The run waits no longer: its record says so, and its followers hear an empty reason.
    fn not_waiting(&self, id: &RunId) -> bool {
        let cleared = lock(&self.live).get_mut(id).filter(|live| !self.waits_for_its_project(id, live)).and_then(Live::waits_no_more);
        if cleared.is_some() {
            let reason = String::new();
            let _ = self.events.send((id.clone(), Event::Waiting { reason, gpus: None }));
            return true;
        }
        false
    }

    pub(crate) fn waiting(&self, id: &RunId, reason: String) {
        self.waits(id, reason, WaitKind::Other, None);
    }

    /// It waits `reason` for a rental ordered for it (`Rentals::rent_for`), until its machine is named.
    pub(crate) fn renting(&self, id: &RunId, reason: String) {
        self.waits(id, reason, WaitKind::Renting, None);
    }

    /// What `id` waits for now, as what acts on its wait reads it.
    fn waits_for(&self, id: &RunId) -> WaitKind {
        lock(&self.live).get(id).map_or(WaitKind::Other, |live| live.waits_for)
    }

    /// Whether run `id` is in line on its machine: ready, and waiting for its turn.
    pub(crate) fn in_line(&self, id: &RunId) -> bool {
        lock(&self.live).get(id).is_some_and(|live| live.place.is_some())
    }

    /// It waits `reason`, a wait for `kind`, and for `gpus` when that's a wait for GPUs its machine said (cl-1247): followers hear the
    /// reason and the GPUs when either changes.
    fn waits(&self, id: &RunId, reason: String, kind: WaitKind, gpus: Option<::api::calcifer::GpuWait>) {
        let mut live = lock(&self.live);
        let entry = live.entry(id.clone()).or_default();
        if self.waits_for_its_project(id, entry) { return; }
        entry.waits_for = kind;
        if entry.waiting.as_ref() != Some(&reason) || entry.gpus != gpus {
            entry.waiting = Some(reason.clone());
            entry.gpus = gpus;
            let _ = self.events.send((id.clone(), Event::Waiting { reason, gpus }));
        }
    }

    /// A wait its machine names, kept in the run's log once as it begins, at the machine's time: whether it is news there
    /// (cl-1086: a wait no line names was a hang to whoever read the logs). While runs before it follow one another, it's one wait.
    fn wait_said(&self, id: &RunId, reason: &str) -> bool {
        let mut live = lock(&self.live);
        let said = &mut live.entry(id.clone()).or_default().said_wait;
        let news = said.as_deref().map(v1::waits_on) != Some(v1::waits_on(reason));
        if news {
            *said = Some(reason.to_owned());
        }
        news
    }

    /// Records the run's progress, with how far it is, at what rate its bytes move and its time
    /// left; whether it entered a stage it was not in.
    fn progress(&self, id: &RunId, progress: Progress) -> bool {
        self.progress_waiting(id, progress, None)
    }

    /// `progress`, its run waiting on downloads with `waited` ms left (cl-1205), which come before its own.
    fn progress_waiting(&self, id: &RunId, mut progress: Progress, waited: Option<f64>) -> bool {
        let entered = {
            let mut live = lock(&self.live);
            let live = live.entry(id.clone()).or_default();
            progress.done_fraction = done_fraction(&progress);
            if let Some(was) = live.progress.as_ref().filter(|was| !was.waiting_on.is_empty() && was.waiting_on == progress.waiting_on) {
                (progress.fetched, progress.to_fetch) = (was.fetched, was.to_fetch);
            }
            let (done, total) = (progress.bytes_done, progress.bytes_total);
            if done > 0 || total > 0 {
                progress.bytes_per_s = rate(&mut live.moving, &progress.stage, done, Instant::now());
            }
            if let Some(clock) = &mut live.clock {
                let received = store::now_ms() as f64;
                let at = if progress.at_ms > 0 { progress.at_ms as f64 } else { received };
                clock.moving(&progress, at);
                clock.observe(&progress, at, received);
                if !progress.waiting_on.is_empty() {
                    clock.waits(received, waited);
                }
                time_left(clock, &mut progress);
            }
            let was = live.progress.replace(progress.clone()).map(|p| p.stage);
            !progress.stage.is_empty() && was.as_deref() != Some(progress.stage.as_str())
        };
        let _ = self.events.send((id.clone(), Event::Progress { progress }));
        if entered {
            self.rewrites_said(None);
        }
        entered
    }

    /// Its time left as it counts down between reports: said again when its second moves.
    /// `machine` says anew what the downloads it waits on have left, as the run itself says nothing meanwhile (cl-1832).
    fn tick(&self, id: &RunId, machine: &str) {
        let ask = {
            let mut live = lock(&self.live);
            live.get_mut(id).is_some_and(|live| {
                let due = live.bar.is_some() && !live.slow_said && live.slow_asked.is_none_or(|at| at.elapsed() >= SLOW_EVERY);
                if due {
                    live.slow_asked = Some(Instant::now());
                }
                due
            })
        };
        if ask {
            self.slow_so_far(id);
        }
        let waits_on = lock(&self.live).get(id).and_then(|live| Some(live.progress.as_ref()?.waiting_on.clone())).unwrap_or_default();
        let waited = self.machines().and_then(|machines| machines.downloads_left_ms(machine, &waits_on));
        let progress = {
            let mut live = lock(&self.live);
            let Some(Live { progress: Some(progress), clock: Some(clock), .. }) = live.get_mut(id) else { return };
            if !waits_on.is_empty() && progress.waiting_on == waits_on {
                clock.waits(store::now_ms() as f64, waited);
            }
            let was = progress.eta_s;
            time_left(clock, progress);
            if progress.eta_s == was {
                return;
            }
            progress.clone()
        };
        let _ = self.events.send((id.clone(), Event::Progress { progress }));
    }

    /// What says the run's time left, from the runs like it before (`eta::Prior`): made once, as it is first followed.
    fn clock(&self, run: &RunRow, machine: &str, started: u64) {
        if run.kind != ::api::calcifer::Kind::Call || lock(&self.live).get(&run.id).is_some_and(|live| live.clock.is_some()) {
            return;
        }
        let size = lock(&self.live).get(&run.id).and_then(|live| Some(live.quoted.as_ref()?.size.clone())).unwrap_or_default();
        let prior = self.prior(&run.target, machine, &run.spec, &size);
        let mut clock = eta::Clock::new(prior);
        if started > 0 {
            clock.started(started as f64);
        }
        let mut live = lock(&self.live);
        let live = live.entry(run.id.clone()).or_default();
        if let Some(quoted) = live.quoted.clone() {
            clock.quoted(quoted);
        }
        live.clock = Some(clock);
    }

    /// How long its results take to come here once it ends, at its machine's export rate, on its clock (cl-921).
    fn time_results(&self, run: &RunRow, machine: &str) {
        if run.kind != ::api::calcifer::Kind::Call {
            return;
        }
        let Some(ms) = self.result_ms(run, machine) else { return };
        if let Some(clock) = lock(&self.live).get_mut(&run.id).and_then(|live| live.clock.as_mut()) {
            clock.result(ms);
        }
    }

    /// How long a run of `target`'s results take to come here from `machine`: the newest like runs' results' bytes (their median) at
    /// its last measured export rate. None: neither is known.
    fn result_ms(&self, run: &RunRow, machine: &str) -> Option<f64> {
        let journal = self.row_store(run).ok()?;
        let target = &run.target;
        let rate = self.export_rate(machine).filter(|rate| *rate > 0.0)?;
        let base = target.split('@').next().unwrap_or(target);
        let filter = store::RunFilter { status: Some(RunStatus::Completed), target: Some(base.to_owned()), limit: 5, ..Default::default() };
        let (rows, ..) = journal.runs(&filter).ok()?;
        let mut sizes: Vec<f64> = (rows.iter())
            .filter(|row| row.target.split('@').next() == Some(base))
            .filter_map(|row| journal.record(row).ok())
            .map(|run| run.output.iter().filter(|item| !item.stays && !item.is_checkpoint()).map(|item| item.length).sum::<u64>() as f64)
            .filter(|bytes| *bytes > 0.0)
            .collect();
        sizes.sort_by(f64::total_cmp);
        Some(sizes.get(sizes.len() / 2)? / rate * 1000.0)
    }

    /// What `id`'s machine quoted as it was sent (cl-816): its clock waits at least until its finish.
    /// Where the plan sent project `project`'s run `id`, and its offer there, on its record (cl-967).
    pub(crate) fn placed(&self, project: &str, id: &RunId, placed: &::api::calcifer::Placed) {
        if let Err(error) = self.project_store(project).and_then(|store| store.record_placement(id, placed)) {
            tracing::warn!("run {id}: where it was placed isn't kept: {error}");
        }
    }

    /// Persists Qwen4 auto-routing provenance on run `id` so `GET /v1/runs/{id}` and `cozy run show` expose it.
    pub(crate) fn record_auto_route(&self, id: &RunId, routed: &::api::calcifer::project::AutoRouteProvenance) {
        if let Err(error) = self.with_run_store(id.as_str(), |store| store.record_route(id, routed)) {
            tracing::warn!("run {id}: auto-routing provenance isn't kept: {error}");
        }
    }

    /// Run `id`'s time left on its machine as its clock says it now (cl-1073): what a quote of that machine counts of it. None: no clock,
    /// or one with nothing to go on.
    pub(crate) fn left_there(&self, id: &str) -> Option<::api::estimate::Left> {
        let id = RunId::try_from(id.to_owned()).ok()?;
        lock(&self.live).get(&id)?.clock.as_ref()?.left_there(store::now_ms() as f64)
    }

    pub(crate) fn quoted(&self, id: &RunId, quoted: eta::Quoted) {
        if !lock(&self.drivers).contains_key(id) {
            return;
        }
        let mut live = lock(&self.live);
        let live = live.entry(id.clone()).or_default();
        live.quoted = Some(quoted.clone());
        if let Some(clock) = &mut live.clock {
            clock.quoted(quoted);
        }
    }

    /// The prior of a run of `target` on `machine` asked `spec`, of `size` as its quote had it, by the runs that time that size
    /// (`JobSize::timed_by`) and scoped to `machine`'s active GPU VRAM limit regime (`cl-1452`). By `work` where its function says what a step of it takes: that
    /// counts its pixels and its pictures, so any run of the function times it.
    fn prior(&self, target: &str, machine: &str, spec: &v1::RunSpec, size: &v1::JobSize) -> Option<eta::Prior> {
        let asked = eta::Asked::of(spec);
        let steps = asked.input.get("steps").and_then(serde_json::Value::as_u64);
        let limit = self.memory_limit_of(machine);
        let work = eta::work(size);
        let mut like: Vec<eta::Took> = match work {
            Some(_) => self.history_for(target, limit).into_iter().filter_map(eta::Took::by_work).collect(),
            None => self.history_like(target, limit, &asked),
        };
        like.retain(|took| size.timed_by(&took.size));
        eta::Prior::of(&like, machine, &self.gpu_of(machine), work.or_else(|| megapixels(&asked.input))).map(|prior| prior.with_steps(steps))
    }

    /// This computer's runs of `target` at one GPU on `machine`, else on others of its GPU, newest first: what a machine's estimate
    /// times it by where that machine ran none of it (`EstimateJob::prior`), before its release's benchmarks (cl-1024). And how many of
    /// them are that machine's own (cl-1047): a project's, which the machine doesn't time itself.
    pub(crate) fn prior_runs(&self, target: &str, machine: &str) -> (Vec<v1::TimedRun>, u32) {
        let limit = self.memory_limit_of(machine);
        eta::like(&self.history_for(target, limit), machine, &self.gpu_of(machine)).unwrap_or_default()
    }

    /// What a run of `target` of `size` takes on one GPU of `gpu` (as its driver or a Hub names it), by what's known here without asking
    /// anyone: this computer's runs of it on that card, scaled to `size` as a machine's own are (`api::estimate::time`), else its
    /// release's benchmarks (cl-1024: of that card, else another's scaled to it); and what that stands on. None: nothing.
    pub(crate) fn typical_ms(&self, target: &str, gpu: &str, size: &v1::JobSize) -> Option<(f64, v1::Basis)> {
        let references = self.machines().map(|machines| crate::placement::references(&machines.hubs, &[target.to_owned()])).unwrap_or_default();
        let shape = references.shape(target, gpu, Default::default(), vec![]);
        if let Some(ms) = ::api::estimate::time(&self.card_runs(target, gpu), size, &shape, None, true).one_ms {
            return Some((ms, v1::Basis::Prior));
        }
        references.time(target, gpu, size, Default::default()).map(|pick| (pick.ms, pick.basis))
    }

    /// What a run of `target` like `input` takes on one GPU of each card it ran on away from this computer, by those runs: each card's
    /// name as its machine said it, and ms (cl-897).
    pub(crate) fn away_ms(&self, target: &str, input: &serde_json::Map<String, serde_json::Value>) -> Vec<(String, f64)> {
        let away: Vec<eta::Took> = self.history_like(target, 0, &eta::Asked { input: input.clone(), files: None }).into_iter().filter(|took| took.width <= 1 && took.machine != "local").collect();
        let mut cards: Vec<String> = away.iter().filter(|took| !took.gpu.is_empty()).map(|took| took.gpu.clone()).collect();
        cards.sort();
        cards.dedup();
        let steps = input.get("steps").and_then(serde_json::Value::as_u64);
        (cards.into_iter())
            .filter_map(|gpu| {
                let ms = eta::Prior::of(&away, "", &gpu, megapixels(input))?.with_steps(steps).total_ms();
                Some((gpu, ms))
            })
            .collect()
    }

    /// What a run of `target` like `input` takes on this computer, by its own runs of it.
    pub(crate) fn here_ms(&self, target: &str, input: &serde_json::Map<String, serde_json::Value>) -> Option<f64> {
        let steps = input.get("steps").and_then(serde_json::Value::as_u64);
        let prior = eta::Prior::of(&self.history_like(target, self.memory_limit_of("local"), &eta::Asked { input: input.clone(), files: None }), "local", "", megapixels(input))?;
        (prior.basis == ::api::calcifer::EtaBasis::Machine).then(|| prior.with_steps(steps).total_ms())
    }

    /// Completed runs of `target` executed under the matching GPU VRAM cap regime (`0`: uncapped, `cl-1452`).
    fn history_for(&self, target: &str, memory_limit_bytes: u64) -> Vec<eta::Took> {
        self.history(target)
            .into_iter()
            .filter(|took| took.memory_limit_bytes == memory_limit_bytes)
            .collect()
    }

    /// Those of them that time a run asked `asked` (`eta::Asked::scales`). One without phases has nothing that scales with its steps or
    /// pixels, so it must have been asked as much.
    fn history_like(&self, target: &str, memory_limit_bytes: u64, asked: &eta::Asked) -> Vec<eta::Took> {
        let mut history = self.history_for(target, memory_limit_bytes);
        history.retain(|took| match took.stages.is_empty() {
            true => asked.as_much(&took.asked),
            false => asked.scales(&took.asked, took.megapixels.is_some()),
        });
        history
    }

    /// The completed runs of `target`, whatever its release, newest first, each by its phases.
    fn history(&self, target: &str) -> Vec<eta::Took> {
        let base = target.split('@').next().unwrap_or(target);
        let filter = store::RunFilter { status: Some(RunStatus::Completed), target: Some(base.to_owned()), limit: 60, ..Default::default() };
        // Runs are a project's (cl-1028): outside one there are none.
        let Some(scope) = private_io::current() else { return vec![] };
        let Ok((rows, ..)) = self.project_store(&scope.storage.project_id).and_then(|store| store.runs(&filter)) else { return vec![] };
        rows.iter()
            .filter(|row| row.target.split('@').next() == Some(base))
            .filter_map(|row| {
                let outcome = row.outcome.as_ref()?;
                let result: Option<serde_json::Map<String, serde_json::Value>> = outcome.result.as_ref().and_then(|r| serde_json::from_str(r.get()).ok());
                let made = result.as_ref().and_then(|result| Some(result.get("width")?.as_f64()? * result.get("height")?.as_f64()? / 1e6));
                let took = eta::Took::of(row.machine.as_deref()?, row.started_at_ms?, outcome, made)?;
                // Its size as its machine kept it, its function's own variables (cl-1286); else as its input is guessed.
                let asked = eta::Asked::of(&row.spec);
                let size = if took.size.values.is_empty() { v1::JobSize::of(&serde_json::Value::Object(asked.input.clone())) } else { took.size.clone() };
                Some(eta::Took { size, asked, ..took })
            })
            .collect()
    }

    /// This computer's runs of `target` at one GPU on `card` (a rental's, as its Hub sells it: `RTX 4090`), newest first: for a
    /// machine on its way, which has run nothing yet (cl-915).
    pub(crate) fn card_runs(&self, target: &str, card: &str) -> Vec<v1::TimedRun> {
        let history = self.history_for(target, 0);
        let Some(ran) = history.iter().map(|took| took.gpu.as_str()).find(|ran| !ran.is_empty() && ::api::estimate::is_card(ran, card)) else { return vec![] };
        eta::like(&history, "", ran).map(|(runs, _)| runs).unwrap_or_default()
    }

    /// Its machine's GPU (and allocated GPU width) from the moment it has one, not only once it ran
    /// (cl-921): on its record and every lifecycle event, as it goes.
    pub(crate) fn live_gpu(&self, run: &mut Run) {
        if run.settled_at_ms.is_some() {
            return;
        }
        if run.gpu.is_none()
            && let Some(machine) = run.machine.as_deref()
        {
            run.gpu = Some(self.gpu_of(machine)).filter(|gpu| !gpu.is_empty());
        }
        if run.gpu_width.is_none() {
            run.gpu_width = self.live_gpu_width(run);
        }
    }

    /// Physical GPU indices currently held by unsettled run `id` from live `GpuAllocation` / `RunState` events.
    pub(crate) fn live_gpus(&self, id: &RunId) -> Vec<u32> {
        lock(&self.live).get(id).map(|l| l.gpu_indices.clone()).unwrap_or_default()
    }

    pub(crate) fn mark_speculative_rewrite(&self, id: &RunId) {
        lock(&self.live).entry(id.clone()).or_default().speculative_rewrite = true;
    }

    pub(crate) fn is_speculative_rewrite(&self, id: &RunId) -> bool {
        lock(&self.live)
            .get(id)
            .is_some_and(|l| l.speculative_rewrite)
    }

    /// Whether `row` is a rewrite made ahead that has no GPU yet: its machine may have begun it, but it only stands in line there.
    pub(crate) fn rewrite_in_line(&self, row: &store::RunRow) -> bool {
        !self.had_gpu(&row.id) && self.machines().is_some_and(|machines| machines.is_speculative_rewrite(row))
    }

    pub(crate) fn had_gpu(&self, id: &RunId) -> bool {
        lock(&self.live)
            .get(id)
            .is_some_and(|l| l.had_gpu || l.width > 0 || !l.gpu_indices.is_empty())
    }

    /// Real allocated GPU width for an unsettled run from live `GpuAllocation` / `RunState` events
    /// or its machine's latest `StatusFrame`.
    fn live_gpu_width(&self, run: &Run) -> Option<u32> {
        if let Some(w) = lock(&self.live).get(&run.id).map(|l| l.width).filter(|&w| w > 0) {
            return Some(w);
        }
        let frame = self.machines()?.frame(run.machine.as_deref()?)?;
        frame_gpu_width(&frame, run.id.as_str())
    }

    /// The GPU `machine` has, by name, as it last said; empty: unknown.
    fn gpu_of(&self, machine: &str) -> String {
        self.machines().and_then(|machines| machines.gpu(machine)).unwrap_or_default()
    }

    /// The Cozy `machine` runs, its build too, as it last said.
    fn cozy_on(&self, machine: &str) -> Option<String> {
        self.machines()?.frame(machine).map(|frame| frame.node.version).filter(|version| !version.is_empty())
    }

    /// `machine`'s `reason` as this computer says it: a machine names itself `<machine>` in the commands its refusal names, and one of
    /// a built-in's request by another Cozy names both versions.
    fn said_by(&self, run: &RunRow, machine: &str, reason: &mut Reason) {
        reason.message = reason.message.replace("<machine>", machine);
        reason.next.iter_mut().for_each(|next| *next = next.replace("<machine>", machine));
        if let (Some(builtin), Some(version)) = (run.builtin(), self.cozy_on(machine)) {
            let peer = matches!(self.store.machine(machine), Ok(Some(row)) if row.trust == store::Trust::Peer);
            update::other_version(&builtin.package, machine, &version, peer, reason);
        }
    }

    /// Effective per-GPU VRAM cap on `machine`, as its latest Status reported (`0`: uncapped or unknown).
    fn memory_limit_of(&self, machine: &str) -> u64 {
        self.machines()
            .and_then(|machines| machines.frame(machine))
            .and_then(|frame| frame.gpus.iter().map(|g| g.memory_limit_bytes).find(|&l| l > 0))
            .unwrap_or(0)
    }

    fn wake(&self, id: &RunId) {
        if let Some(driver) = lock(&self.drivers).get(id) {
            driver.wake.notify_one();
        }
    }

    /// Starts the run's driver unless it has one.
    fn drive(self: &Arc<Self>, id: RunId) {
        let me = self.clone();
        self.start_driver(id.clone(), |wake| async move {
            let _driving = me.driving(&id);
            let scope = match me.scope_there(&id, &wake).await {
                Some(Ok(scope)) => scope,
                said => {
                    if let Some(Err(error)) = said && !me.waits_for_folder(&id) {
                        let error = error.into_inner();
                        let _ = me.fail(&id, Reason { code: error.code, message: error.message, ..Default::default() });
                    }
                    me.driver_done(&id);
                    return;
                }
            };
            private_io::context(scope,async { me.recall(&id); if !me.waits_for_folder(&id) { me.follow_to_end(&id,&wake).await } }).await;
            if !me.drives(&id) { return; }
            lock(&me.live).remove(&id);
            me.hand_on(&id).await;
            me.driver_done(&id);
        });
    }

    /// Starts run `id`'s driver, given what wakes it, unless it has one.
    fn start_driver<Task: Future<Output = ()> + Send + 'static>(&self, id: RunId, driver: impl FnOnce(Arc<Notify>) -> Task) {
        let mut drivers = lock(&self.drivers);
        if drivers.contains_key(&id) { return; }
        let mut tasks = lock(&self.tasks);
        // Asked under the lock `close` aborts under. Closed, no driver is recorded: one left recorded would hold an encrypted project
        // open as work (#3454).
        if self.closed() { return; }
        while tasks.try_join_next().is_some() {}
        let wake = Arc::new(Notify::new());
        let task = tasks.spawn(driver(wake.clone()));
        drivers.insert(id, Driver { wake, task });
    }

    /// A run held for its machine's update (`update`: its id, and whether the machine runs it) is its user's command (Paul: idle is no
    /// user command for 15 minutes). The machine's keepalive restarts its idle clock as the run is held, and again once the machine
    /// runs the update, which then restarts it at its end (Engine's `update_ended`): the run goes there once it is updated, never
    /// to a new rental (cl-1236). Once for each, as `kept` remembers; taken is the machine running it, not queuing it (cl-1267).
    async fn keep_for(&self, machines: &machines::Machines, name: &str, id: &RunId, update: (RunId, bool), kept: &mut Option<(RunId, bool)>) {
        if kept.as_ref() == Some(&update) {
            return;
        }
        // One that fails (the machine unreachable a moment) is asked again at the run's next wake, not taken as said (cl-1267).
        match Box::pin(machines.keepalive(name)).await {
            Ok(_) => *kept = Some(update),
            Err(e) => warn!(run = %id, machine = %name, "the keepalive for the run held behind its update: {}", e.message),
        }
    }

    /// What the record of call `row` keeps of its prompt.
    pub(crate) fn prompt(&self, row: &RunRow) -> store::Result<runs::Prompt> {
        let job = self.row_store(row)?.job(row.id.as_str())?;
        job.map_or_else(|| Ok(Default::default()), |job| serde_json::from_slice(&job).map_err(|_| StoreError::Corrupt("a run's prompt".into())))
    }

    /// Has the prompt of `run` rewritten if that's still to be done (`runs::Unwritten`), on `machine`, where the run goes, and puts the words
    /// into it; canceled with the run. A Calcifer that stops leaves it to be done by the next one. False: there's nothing to be done.
    async fn write_prompt(self: &Arc<Self>, run: &RunRow, machine: &str, wake: &Notify) -> store::Result<bool> {
        use crate::enhance::{EnhanceOutcome, Place};
        let id = &run.id;
        let runs::Prompt { unwritten: Some(unwritten), mut asked, goes } = self.prompt(run)? else { return Ok(false) };
        let Some(api) = self.api() else {
            wake.notified().await;
            return Ok(true);
        };
        let rewrite = Rewrite { machine: machine.to_owned(), key: unwritten.rewriting.key(&run.owner), by: unwritten.rewriting.reads() };
        let said = rewrite.waits();
        lock(&self.live).entry(id.clone()).or_default().rewriting = Some(rewrite);
        self.waits(id, said, WaitKind::Rewriting, None);
        let project = Some(run.owner.clone()).filter(|owner| !owner.is_empty());
        unwritten.hold_pictures(&api, project.as_deref(), self.run_input_root(run)?).await;
        let place = Place {
            project,
            on: vec![On::Machine(machine.to_owned())],
            placed: !run.pinned,
            hub: run.hub.as_ref().map(ToString::to_string).unwrap_or_default(),
            downloads: run.spec.downloads.clone(),
            // `Batch` would leave the prompt as typed while its machine is busy.
            priority: run.spec.priority.max(::api::machine::Priority::Normal),
            ..Place::default()
        };
        let mut rewrite = Box::pin(api.enhancer.rewritten(&api, unwritten.rewriting.clone(), place, false, false));
        let outcome = loop {
            tokio::select! {
                outcome = &mut rewrite => break outcome,
                () = wake.notified() => {
                    let now = self.with_run_store(id.as_str(), |store| store.run(id.as_str()))?;
                    if now.is_none_or(|now| now.state != State::Queued) { return Ok(true) }
                }
            }
        };
        self.not_waiting(id);
        let ends = |error: &::api::error::Error, message: String| {
            let reason = Reason { code: error.code.clone(), message, ..Default::default() };
            let events = self.with_run_store(id.as_str(), |store| store.fail(id.as_str(), reason))?;
            self.publish(id, events);
            Ok(true)
        };
        let (payload, spec_inputs, level, said) = match outcome {
            Ok(EnhanceOutcome::Enhanced(made)) => {
                match unwritten.apply_plan(run, &made) {
                    Some(applied) => {
                        let said = applied.said(&made);
                        let (payload, spec_inputs) = applied.told_in(&mut asked);
                        (Some(payload), spec_inputs, "info", said)
                    }
                    None => (None, None, "warning", runs::UNFIT.into()),
                }
            }
            // More to download than its person agreed to, as its machine says, and how to agree.
            Ok(EnhanceOutcome::Skipped { unagreed: Some(error), .. }) => return ends(&error, error.message.clone()),
            // Refused because its machine takes no new runs: the run leaves it too, with its prompt still to be rewritten.
            Ok(EnhanceOutcome::Skipped { note, .. }) => {
                let leaves = match api.machines.gone(machine) {
                    None => match Box::pin(api.machines.reach(machine)).await {
                        Err(e) if self.stays_there(run, &e) => return Ok(true),
                        reached => reached.err().map(|e| format!("{machine} didn't answer ({})", e.message.trim_end_matches('.'))),
                    },
                    gone => gone,
                };
                if let Some(why) = leaves {
                    self.requeue(id, &why, true);
                    return Ok(true);
                }
                (None, None, "warning", note)
            }
            Ok(EnhanceOutcome::Unwritten(error)) => {
                let why = error.remedy.as_deref().unwrap_or_default();
                return ends(&error, format!("{} {why} Run it again, or with --no-enhance to send your prompt as you wrote it.", error.message));
            }
            Ok(EnhanceOutcome::Canceled { note }) => (None, None, "warning", note),
            Ok(EnhanceOutcome::Off) => (None, None, "info", "Prompt used as written.".into()),
            // Only Calcifer's stop.
            Err(_) => {
                wake.notified().await;
                return Ok(true);
            }
        };
        // The rewrite chose what they're for, or it stays at its default.
        let sent = payload.as_ref().or(run.spec.payload.as_ref()).and_then(|sent| serde_json::from_str(sent.get()).ok()).unwrap_or_default();
        let unused = unwritten.chosen.iter().filter_map(|choice| choice.unused(&sent)).map(|unused| ("warning", unused));
        let said: Vec<(&str, String)> = std::iter::once((level, said)).chain(unused).collect();
        let noted = self.with_run_store(id.as_str(), |store| store.prepared(id.as_str(), payload, spec_inputs, runs::Prompt { unwritten: None, asked, goes }.job(), &said))?;
        self.publish(id, noted);
        Ok(true)
    }

    /// What the last go of `run`, one of several, made comes home before anything else is done with the run, wherever it goes next: a machine
    /// lost at any time loses the go in hand at most. True: `run` may have changed since.
    async fn go_home(self: &Arc<Self>, run: &RunRow, wake: &Notify) -> store::Result<bool> {
        let id = &run.id;
        let Some(goes) = self.prompt(run)?.goes else { return Ok(false) };
        let Some(made) = goes.made.last().filter(|made| made.attempt == run.attempt) else { return Ok(false) };
        let film = self.with_run_store(id.as_str(), |store| store.output(id.as_str(), "video", 0))?;
        let home = film.is_some_and(|film| film.rev / ::api::calcifer::goes::REVISIONS == u64::from(made.attempt));
        loop {
            let mut tail = self.subscribe();
            if self.with_run_store(id.as_str(), |store| store.outputs_to_export(id.as_str()))?.is_empty() { break; }
            self.waiting(id, match goes.whole() {
                true => "its video is on its way here".into(),
                false => format!("{} starts once the film so far is here", goes.said()),
            });
            self.export(id);
            tokio::select! {
                () = Self::moved(&mut tail, id) => {}
                () = wake.notified() => return Ok(true),
            }
        }
        if home && !goes.whole() && !run.cancel_requested {
            return Ok(false);
        }
        let events = self.with_run_store(id.as_str(), |store| store.went_home(id.as_str()))?;
        let changed = !events.is_empty();
        self.publish(id, events);
        Ok(changed)
    }

    /// What `work` comes to, while `run` stays queued. None: it doesn't.
    async fn while_queued<T>(&self, run: &RunRow, wake: &Notify, work: impl Future<Output = T>) -> store::Result<Option<T>> {
        let mut work = std::pin::pin!(work);
        loop {
            tokio::select! {
                came = &mut work => return Ok(Some(came)),
                () = wake.notified() => {
                    let now = self.with_run_store(run.id.as_str(), |store| store.run(run.id.as_str()))?;
                    if now.is_none_or(|now| now.state != State::Queued) { return Ok(None) }
                }
            }
        }
    }

    /// Asks `target` on `machine`, where the next go of `run` goes, what that go needs. None: `run` is to be looked at again; an error says
    /// why there's no answer.
    async fn asked_first(self: &Arc<Self>, run: &RunRow, machine: &str, wake: &Notify, target: &str, input: serde_json::Map<String, serde_json::Value>) -> store::Result<Option<Result<::api::calcifer::Run, String>>> {
        let Some(api) = self.api() else {
            wake.notified().await;
            return Ok(None);
        };
        let place = crate::enhance::Place {
            project: Some(run.owner.clone()).filter(|owner| !owner.is_empty()),
            on: vec![On::Machine(machine.to_owned())],
            placed: !run.pinned,
            hub: run.hub.as_ref().map(ToString::to_string).unwrap_or_default(),
            downloads: run.spec.downloads.clone(),
            priority: run.spec.priority.max(v1::Priority::Normal),
            ..Default::default()
        };
        let Some(answered) = self.while_queued(run, wake, vlm::run_call(&api, place, target, input)).await? else { return Ok(None) };
        let error = match answered {
            Ok(ended) => return Ok(Some(Ok(ended))),
            Err(error) => error,
        };
        // Only Calcifer's stop.
        if *api.stop_signal().borrow() {
            wake.notified().await;
            return Ok(None);
        }
        if let Some(why) = api.machines.gone(machine) {
            self.requeue(&run.id, &why, true);
            return Ok(None);
        }
        Ok(Some(Err(error.into_message())))
    }

    /// The file of `run`'s output `name`, item `index`, if it's here and is `digest`.
    fn output_file(&self, run: &RunId, name: &str, index: u32, digest: &str) -> store::Result<Option<PathBuf>> {
        let landed = self.with_run_store(run.as_str(), |store| store.output(run.as_str(), name, index))?;
        let path = landed.filter(|item| item.digest == digest && item.exported_rev == Some(item.rev)).and_then(|item| item.path);
        Ok(path.and_then(|path| project::vault::resolve_path(&path).ok()).filter(|path| path.is_file()))
    }

    /// Waits until all that `run` made is here, or doesn't come.
    async fn all_here(&self, run: &RunId) {
        loop {
            let mut tail = self.subscribe();
            let owed = self.with_run_store(run.as_str(), |store| store.outputs_to_export(run.as_str()));
            if owed.is_ok_and(|owed| owed.is_empty()) { return }
            Self::moved(&mut tail, run).await;
        }
    }

    /// Writes the next go of `run`, one of several (`runs::Prompt::goes`), for `machine`, where it goes: it goes on from the film so far.
    /// False: there's nothing to be written.
    async fn write_go(self: &Arc<Self>, run: &RunRow, machine: &str, wake: &Notify) -> store::Result<bool> {
        use ::api::calcifer::goes::{Divided, DIVIDER, FINDER, FOUND, LATENTS, Left, Still};
        let id = &run.id;
        let mut prompt = self.prompt(run)?;
        let Some(goes) = prompt.goes.as_deref_mut().filter(|goes| goes.waits(run.attempt)) else { return Ok(false) };
        let root = self.run_input_root(run)?;
        let staged = |left: &Left| left.digest.parse::<Digest>().ok().map(|digest| (digest, root.join(hex::encode(digest.bytes())))).filter(|(_, path)| path.exists());
        let (mut given, mut latents) = (vec![], false);
        if let Some(made) = goes.made.last().cloned() {
            let mut here = |name: &str, index: u32, left: &Left| -> store::Result<bool> {
                Ok(match (self.output_file(id, name, index, &left.digest)?, left.digest.parse()) {
                    (Some(path), Ok(digest)) => {
                        given.push(StagedInput { path, digest, length: left.length });
                        true
                    }
                    _ => staged(left).is_some(),
                })
            };
            if !here("video", 0, &made.film)? {
                let reason = Reason { code: "file_missing".into(), message: "The film so far isn't in its project any more.".into(), ..Default::default() };
                let events = self.with_run_store(id.as_str(), |store| store.fail(id.as_str(), reason))?;
                self.publish(id, events);
                return Ok(true);
            }
            // Without them it goes on from the film.
            latents = match &made.latents {
                Some(left) => here(LATENTS, goes.made.len() as u32, left)?,
                None => false,
            };
            if made.attempt == run.attempt {
                let mark = |output: &str, left: &Left| v1::SavedOutputMark { digest: left.digest.clone(), run_id: run.sent_id().as_str().to_owned(), output: output.into() };
                let marks = [Some(mark("video", &made.film)), made.latents.as_ref().filter(|_| latents).map(|left| mark("latents", left))];
                self.mark_saved(run.clone(), marks.into_iter().flatten().collect());
            }
        }
        if goes.divide {
            self.waiting(id, format!("waiting for its description to be divided into {} segments", goes.count()));
            let Some(answered) = Box::pin(self.asked_first(run, machine, wake, DIVIDER, goes.asks())).await? else { return Ok(true) };
            let undivided = match answered {
                Ok(answer) => match serde_json::from_value::<Divided>(answer.result.unwrap_or_default()) {
                    Ok(divided) => {
                        for message in divided.warnings.clone() {
                            let said = ::api::calcifer::Warning { code: "shot_words".into(), message };
                            let events = self.with_run_store(id.as_str(), |store| store.warned(id.as_str(), &said))?;
                            self.publish(id, events);
                        }
                        (!goes.divided(divided)).then(|| "its answer isn't one for each segment".to_owned())
                    }
                    Err(e) => Some(format!("its answer can't be read: {e}")),
                },
                Err(why) => Some(why),
            };
            // Undivided, everything it describes would happen again in each segment.
            if let Some(why) = undivided {
                let message = format!("Qwen4 couldn't divide the description into {} segments: {}", goes.count(), why.trim_end_matches('.'));
                let reason = Reason { code: "shot_undivided".into(), message, next: vec!["cozy run … --no-enhance".into()], ..Default::default() };
                let events = self.with_run_store(id.as_str(), |store| store.fail(id.as_str(), reason))?;
                self.publish(id, events);
                return Ok(true);
            }
        }
        // Whoever comes back into the picture in it is shown to its model, out of the film so far.
        let file = |still: &Still| self.output_file(&still.run, FOUND, still.index, &still.file.digest);
        for still in goes.stills() {
            if file(&still)?.is_none() && staged(&still.file).is_none() { goes.look_again(); }
        }
        let looks = goes.looks_for();
        let looked = looks.is_some();
        if let Some(asks) = looks {
            self.waiting(id, format!("looking for {} in the film so far, for {}", goes.looked_for(), goes.said()));
            let Some(answered) = Box::pin(self.asked_first(run, machine, wake, FINDER, asks)).await? else { return Ok(true) };
            let mut stills = vec![];
            if let Ok(finder) = &answered {
                if self.while_queued(run, wake, self.all_here(&finder.id)).await?.is_none() { return Ok(true) }
                for (whom, still) in Still::of(finder) {
                    if file(&still)?.is_some() { stills.push((whom, still)); }
                }
            }
            goes.found(stills);
            let missing = goes.looked_for();
            if !missing.is_empty() {
                let why = answered.err().map(|why| format!(" ({})", why.trim_end_matches('.'))).unwrap_or_default();
                let message = format!("No picture of {missing} was found in the film so far{why}: in {}, they may look different.", goes.said());
                let events = self.with_run_store(id.as_str(), |store| store.warned(id.as_str(), &::api::calcifer::Warning { code: "shot_still".into(), message }))?;
                self.publish(id, events);
            }
        }
        for still in goes.stills() {
            if let (Some(path), Ok(digest)) = (file(&still)?, still.file.digest.parse()) {
                given.push(StagedInput { path, digest, length: still.file.length });
            }
        }
        let attempt = run.attempt + u32::from(goes.made.last().is_some_and(|made| made.attempt == run.attempt));
        goes.ready = attempt;
        let (payload, files, _) = goes.go(latents);
        let said = goes.said();
        prompt.asked.typed = crate::enhance::typed_words(goes.asked(), &payload);
        // What its machine alone holds of its request, it holds for every go; what an earlier go went on from and was shown, this one doesn't read.
        let here = |digest: &Digest| run.inputs.iter().any(|(had, _)| had == digest);
        let held: Vec<Digest> = goes.files().iter().filter_map(|file| file.digest.parse().ok()).filter(|digest| !here(digest)).collect();
        let reads = |files: &[v1::InputFile], had: &str| files.iter().any(|file| file.digest == had);
        let carried = |had: &str| reads(&run.spec.inputs, had) && !reads(goes.files(), had) && !reads(&files, had);
        let stale: Vec<(Digest, u64)> = run.inputs.iter().filter(|(had, _)| carried(&had.to_string())).copied().collect();
        let mut spec = run.spec.clone();
        (spec.payload, spec.inputs) = (Some(runs::bind::json_object(&payload)), files);
        if attempt > 1 { spec.predicted = Default::default(); }
        let events = tokio::task::block_in_place(|| {
            // The project's turn first, then the lock every submission stages under: one that waits for its project keeps no other waiting.
            let store = self.run_store(id.as_str())?;
            let _staging = lock(&self.staging);
            let mut inputs = stage(&root, &spec, &given, &held).map_err(|e| StoreError::Corrupt(e.to_string()))?;
            inputs.extend(run.inputs.iter().filter(|had| !stale.contains(had)).copied());
            inputs.sort();
            inputs.dedup_by_key(|(digest, _)| *digest);
            let events = store.next_go(id.as_str(), &spec, &inputs, attempt, &prompt, &said)?;
            for (digest, _) in &stale {
                if let Ok(false) = store.input_in_use(digest) {
                    let _ = std::fs::remove_file(root.join(hex::encode(digest.bytes())));
                }
            }
            Ok::<_, StoreError>(events)
        })?;
        if looked && let Some(goes) = prompt.goes.as_deref() { self.forget_found(id, goes); }
        // Its clock is made again, for this go.
        if let Some(live) = lock(&self.live).get_mut(id) {
            (live.clock, live.width) = (None, 0);
            live.gpu_indices.clear();
        }
        self.publish(id, events);
        Ok(true)
    }

    async fn follow_to_end(self: &Arc<Self>, id: &RunId, wake: &Notify) {
        // Whether the Hub was asked about its rental since that stopped answering.
        let mut looked = false;
        let mut pause = Pause::default();
        // When its machine began failing it, and how often it has been asked since; an attach that answers doesn't reset it.
        let mut broken: Option<(Instant, u32)> = None;
        // The update it is held for, and whether its machine runs it, when the machine was last told someone waits on it (cl-1236).
        let mut kept_for: Option<(RunId, bool)> = None;
        // What it last said about its machine being on an older minor.
        let mut said_older = String::new();
        loop {
            let run = match self.with_run_store(id.as_str(), |store| store.run(id.as_str())) {
                Ok(Some(run)) => run,
                Ok(None) => return,
                Err(StoreError::Locked(code)) if code!="project_busy" => return,
                Err(_) if self.waits_for_folder(id) => return,
                Err(e) => {
                    warn!(run = %id, "{e}");
                    pause.wait(wake, None).await;
                    continue;
                }
            };
            if run.state == State::Settled {
                self.release_inputs(&run);
                return;
            }
            if run.state == State::Queued && run.kind == ::api::calcifer::Kind::Call {
                match self.go_home(&run, wake).await {
                    Ok(false) => {}
                    Ok(true) => continue,
                    Err(StoreError::Locked(code)) if code != "project_busy" => return,
                    Err(e) => {
                        warn!(run = %id, "{e}");
                        pause.wait(wake, None).await;
                        continue;
                    }
                }
            }
            let Some(name) = run.machine.clone() else {
                // A rental ordered for it says what it rents (`Rentals::rent_for`) until it is named.
                if run.wants != "any" && self.waits_for(id) != WaitKind::Renting {
                    self.waiting(id, "waiting for Cozy to pick a machine".into());
                }
                wake.notified().await;
                continue;
            };
            // Sent to a rental by its handle before its Hub named its host, a project's run keeps the handle (cl-1089): it follows the
            // machine to its name now; with nothing so named, the machine vanished, and what it held returns to Calcifer's queue
            // (cl-1132), never waits for one.
            match self.machine_now(&name) {
                Ok(Some(machine)) if machine.name != name => {
                    match self.with_run_store(id.as_str(), |store| store.repoint(id.as_str(), &name, &machine.name)) {
                        Ok(events) => self.publish(id, events),
                        Err(e) => warn!(run = %id, "{e}"),
                    }
                    continue;
                }
                Ok(None) => {
                    let gone = format!("{name} is no machine here");
                    match self.with_run_store(id.as_str(), |store| store.requeue_machine(&name, &gone, &|id| self.unkept(id))) {
                        Ok(events) => {
                            for (left, event) in events {
                                self.publish(&left, vec![event]);
                                self.wake(&left);
                            }
                            continue;
                        }
                        Err(e) => warn!(run = %id, "{e}"),
                    }
                    pause.wait(wake, None).await;
                    continue;
                }
                _ => {}
            }
            // An update Calcifer asked itself never goes to a machine held by hand since: the hand's supersedes it (cl-1196).
            if run.state == State::Queued
                && run.kind == ::api::calcifer::Kind::Update
                && let Some(machines) = self.machines()
                && machines.superseded(id, &name)
            {
                continue;
            }
            // A move to the open RC goes only to an idle machine: work that waits for it or goes there meanwhile goes first (cl-1201).
            if run.state == State::Queued && run.kind == ::api::calcifer::Kind::Update && self.yields(&run, &name) {
                continue;
            }
            if run.state == State::Queued && run.kind == ::api::calcifer::Kind::Update {
                let (mut edits, mut closed, mut runs) = (events::edits(), project::closings(), self.subscribe());
                let waits = self.lets_a_film_end(id.as_str(), &name, None);
                if let Err(StoreError::Locked(_)) = waits {
                    pause.wait(wake, None).await;
                    continue;
                }
                if waits.is_ok_and(|waits| waits) {
                    self.waiting(id, "waiting for a film to be finished".into());
                    let settled = async { while let Ok((_, event)) = runs.recv().await && !matches!(event, Event::Completed { .. } | Event::Failed { .. } | Event::Canceled { .. }) {} };
                    tokio::select! {
                        _ = edits.changed() => {}
                        _ = closed.changed() => {}
                        () = settled => {}
                        _ = wake.notified() => {}
                    }
                    continue;
                }
            }
            // Sent now, it would run on what the machine is leaving, or go as it restarts. An update already with the machine
            // finishes what it has first, and what's held here goes to what it became. A move to the open RC not sent yet yields to it
            // instead (cl-1201): only one already sent is waited for.
            if run.state == State::Queued && run.kind != ::api::calcifer::Kind::Update {
                let mut settled = self.machine_watch(&name);
                match self.store.updating(&name) {
                    // A film that's begun goes on before the update, and what its project makes for it. No other begins.
                    Ok(true) if self.store.update_going(&name).is_ok_and(|update| update.is_some_and(|update| {
                        update.state == State::Queued && self.lets_a_film_end(update.id.as_str(), &name, Some(&run.owner)).unwrap_or(true)
                    })) => {}
                    Ok(true) => {
                        if self.yield_moves(&name) {
                            continue;
                        }
                        if let (Some(machines), Ok(Some(update))) = (self.machines(), self.store.update_going(&name)) {
                            // Taken once the machine runs it, not while it only queues it behind another (cl-1267).
                            let taken = update.state == State::Accepted && update.machine_state.as_deref() != Some("queued");
                            self.keep_for(&machines, &name, id, (update.id, taken), &mut kept_for).await;
                        }
                        self.waiting(id, format!("waiting for {name} to finish updating"));
                        tokio::select! {
                            _ = settled.changed() => {}
                            _ = wake.notified() => {}
                        }
                        continue;
                    }
                    Ok(false) => {}
                    Err(e) => {
                        warn!(machine = %name, "couldn't check whether machine is updating: {e}");
                        self.waiting(id, format!("waiting to check {name}'s update state"));
                        pause.wait(wake, None).await;
                        continue;
                    }
                }
            }
            // This computer's machine starts when a run needs it; a run it was never sent fails
            // when it cannot start, saying why.
            // Its start is shown while it lasts, at most `local::START` (cl-977).
            if name == "local"
                && let Some(machines) = self.machines()
                && let Err(e) = {
                    if !machines.local_runs() {
                        self.waiting(id, "waiting for this computer's machine to start".into());
                    }
                    let mut downloads = machines.local.downloads.subscribe();
                    downloads.mark_changed();
                    let up = machines.local_up();
                    tokio::pin!(up);
                    loop {
                        tokio::select! {
                            up = &mut up => break up,
                            Ok(()) = downloads.changed() => {
                                if let Some(files) = downloads.borrow_and_update().clone() {
                                    self.waiting(id, format!("this computer's machine is {files}"));
                                }
                            }
                        }
                    }
                }
            {
                if run.state != State::Queued {
                    self.waiting(id, format!("this computer's machine can't start: {}", e.message));
                    pause.wait(wake, None).await;
                } else if !run.pinned && run.wants == "any" && run.kind == ::api::calcifer::Kind::Call {
                    // It can't start (cl-977): a call the queue placed here goes back to it, to go where it finishes soonest of the
                    // machines that can (cl-1132). One named to this computer is refused at once, saying why (cl-977).
                    self.requeue(id, &format!("this computer's machine can't start ({})", e.message), true);
                } else {
                    let e = e.into_inner();
                    let reason = Reason { code: e.code, message: e.message, next: e.next, ..Default::default() };
                    match self.with_run_store(id.as_str(), |store| store.fail(id.as_str(), reason)) {
                        Ok(events) => self.publish(id, events),
                        Err(e) => warn!(run = %id, "{e}"),
                    }
                }
                continue;
            }
            let (machine, link, mut changed, sending) = match self.machine(&name) {
                Ok(found) => found,
                Err(message) => {
                    self.waiting(id, message);
                    pause.wait(wake, None).await;
                    continue;
                }
            };
            if machine.state == ::api::calcifer::MachineState::Ended {
                let reason = machine.reason.unwrap_or_else(|| format!("{name} ended"));
                let handled = match self.machine_ended(&name, &reason) {
                    Ok(requeued) => requeued.contains(id),
                    Err(e) => {
                        warn!(run = %id, "{e}");
                        false
                    }
                };
                if handled {
                    continue;
                }
                // This run's own store, again: a run whose machine ended never stays on it. A requeue that errs fails it at once in one
                // line naming the machine (cl-1316: a project's requeue erred, and its run sat on a destroyed pod for 5 min).
                let why = store::ended_why(&name, &reason);
                match self.with_run_store(id.as_str(), |store| store.requeue_machine(&name, &why, &|id| self.unkept(id))) {
                    Ok(left) if left.is_empty() => pause.wait(wake, None).await,
                    Ok(left) => {
                        for (run, event) in left {
                            self.publish(&run, vec![event]);
                            self.wake(&run);
                        }
                    }
                    Err(e) => {
                        warn!(run = %id, machine = %name, "back to the queue: {e}");
                        let message = format!("{why}, and Calcifer couldn't place it again: {e}");
                        let reason = Reason { code: ::api::calcifer::MACHINE_LOST.into(), message, ..Default::default() };
                        match self.with_run_store(id.as_str(), |store| store.fail(id.as_str(), reason)) {
                            Ok(events) => self.publish(id, events),
                            Err(e) => {
                                warn!(run = %id, "{e}");
                                pause.wait(wake, None).await;
                            }
                        }
                    }
                }
                continue;
            }
            // Ending by its Hub's word: an unsent run leaves it now, back to Calcifer's queue (cl-1132), and a sent one waits for
            // its end. Nothing dials it meanwhile.
            if let Some(reason) = self.closing(&name) {
                if run.state == State::Queued {
                    self.left_unsent(&run, &format!("{name} is ending ({reason})"), "machine_ending");
                    continue;
                }
                self.waiting(id, format!("{name} is ending ({reason})."));
                tokio::select! {
                    _ = changed.changed() => {}
                    _ = wake.notified() => {}
                }
                continue;
            }
            // Broken (cl-977): an unsent run leaves it now, as from one ending. One it holds is followed on: it settles there (its
            // GPUs out of service fail it, to be placed again) or with the machine's end.
            if run.state == State::Queued
                && let Some(broken) = self.broken(&name)
            {
                self.left_unsent(&run, &format!("{name} isn't working ({})", broken.message), "machine_broken");
                continue;
            }
            // Asked on a rental that doesn't answer, it waits: that may be starting again (cl-1921). The Hub is asked once here; the rental's
            // own follower goes on asking, and says when it answers or has ended.
            let silent = self.machines().filter(|machines| run.state == State::Queued && run.pinned && machines.no_answer(&name));
            looked &= silent.is_some();
            if let Some(machines) = silent {
                looked = looked || Box::pin(machines.reach(&name)).await.is_err_and(|e| self.stays_there(&run, &e));
                if looked {
                    self.waiting(id, format!("waiting for {name}, which doesn't answer. It may be starting again"));
                    tokio::select! {
                        _ = changed.changed() => {}
                        _ = wake.notified() => {}
                    }
                    continue;
                }
            }
            let Some(link) = link else {
                self.waiting(id, format!("waiting for {name} to start up"));
                tokio::select! {
                    _ = changed.changed() => {}
                    _ = wake.notified() => {}
                }
                continue;
            };
            // Nothing new of a project goes to local before what a lock owes it for that project is done (cl-1064): the runs it held
            // in a view the lock ended are cancelled and retired first, so none of them writes again into the project unlocked anew.
            // Another project's runs don't wait on it.
            if run.state == State::Queued
                && name == "local"
                && let Some(machines) = self.machines()
                && machines.maybe_owed()
                && self.project_of(id).is_some_and(|project| machines.owed_projects().contains(&project))
                && !machines.pay_owed().await
            {
                self.waiting(id, "waiting for local to finish a locked project's clean-up".into());
                tokio::select! {
                    _ = changed.changed() => {}
                    _ = wake.notified() => {}
                }
                continue;
            }
            // Work goes to a machine of any version; one on an older minor this computer may move is updated first (cl-1069).
            if run.state == State::Queued
                && run.kind != ::api::calcifer::Kind::Update
                && let Some(machines) = self.machines()
            {
                let mut settled = self.machine_watch(&name);
                let current = machines.current(&name).await;
                match current {
                    Ok(Before::Nothing) => {}
                    Ok(Before::AsItIs(said)) if said == said_older => {}
                    Ok(Before::AsItIs(said)) => {
                        match self.with_run_store(id.as_str(), |store| store.note(id.as_str(), "warning", &said)) {
                            Ok(noted) => {
                                self.publish(id, noted);
                                said_older = said;
                            }
                            Err(e) => warn!(run = %id, "{e}"),
                        }
                    }
                    Ok(Before::Update(update)) => {
                        let taken = update.status == RunStatus::InProgress && update.machine_state.as_deref() != Some("queued");
                        self.keep_for(&machines, &name, id, (update.id.clone(), taken), &mut kept_for).await;
                        self.waiting(id, format!("updating {name} first (run {}, {})", update.name, update.target));
                        tokio::select! {
                            _ = settled.changed() => {}
                            _ = wake.notified() => {}
                        }
                        continue;
                    }
                    // Nothing published it may move to (cl-1254): refused once, in that line, with nothing to type.
                    Err(e) if crate::machines::Machines::unpublished(&e) => {
                        let e = e.into_inner();
                        let reason = Reason { code: e.code, message: e.message, ..Default::default() };
                        match self.with_run_store(id.as_str(), |store| store.fail(id.as_str(), reason)) {
                            Ok(events) => self.publish(id, events),
                            Err(e) => warn!(run = %id, "{e}"),
                        }
                        continue;
                    }
                    // Not known yet (booting, its status unread, a link down): asked again once it says more.
                    Err(e) => {
                        self.waiting(id, e.into_message());
                        pause.wait(wake, Some(&mut settled)).await;
                        continue;
                    }
                }
            }
            if run.state == State::Queued && run.kind == ::api::calcifer::Kind::Call {
                let written = match self.write_prompt(&run, &name, wake).await {
                    Ok(false) => self.write_go(&run, &name, wake).await,
                    written => written,
                };
                match written {
                    Ok(false) => {}
                    Ok(true) => continue,
                    Err(e) => {
                        warn!(run = %id, "{e}");
                        self.waiting(id, e.to_string());
                        pause.wait(wake, Some(&mut changed)).await;
                        continue;
                    }
                }
            }
            match self
                .step(&run, &name, &link, &sending, wake, &mut pause)
                .await
            {
                Ok(()) => broken = None,
                Err(_) if self.waits_for_folder(id) => return,
                Err(Stop::Unreachable(message)) => {
                    // Unsent, it leaves a machine that fails its liveness check too (cl-1132): one that answers is sent it again, paced.
                    if run.state == State::Queued
                        && let Some(machines) = self.machines()
                        && let Err(e) = Box::pin(machines.reach(&name)).await
                    {
                        if !self.stays_there(&run, &e) {
                            self.left_unsent(&run, &format!("{name} didn't answer ({})", e.message.trim_end_matches('.')), "machine_unreachable");
                        }
                        continue;
                    }
                    let reason = match self.machines() {
                        Some(machines) => machines.unanswered(&name, &message),
                        None => format!("can't reach {name}: {message}"),
                    };
                    self.waiting(id, reason);
                    pause.wait(wake, Some(&mut changed)).await;
                }
                // A stream that broke is attached again at once; one that stays unanswered says
                // so with its age, and is asked again, paced.
                Err(Stop::Unanswered(message)) => {
                    if let Some(age) = pause.failed() {
                        let age = ::api::calcifer::clock(age.as_millis() as i64);
                        self.waiting(id, format!("{name} hasn't answered for {age}: {message}"));
                        pause.wait(wake, Some(&mut changed)).await;
                    }
                }
                // Its own bug, not its being busy: said in its words, logged, and asked again, paced, for as long as it lasts. It may
                // still be running there, so only its outcome settles it; a cancel doesn't wait for it. Nothing runs again either way.
                Err(Stop::Broken(code, message)) => {
                    if run.cancel_requested {
                        match self.with_run_store(id.as_str(), |store| store.cancel_unanswered(id.as_str(), &name, &code, &message, &|id| self.unkept(id))) {
                            Ok(events) => self.publish(id, events),
                            Err(e) => warn!(run = %id, "{e}"),
                        }
                        continue;
                    }
                    let (since, asked) = broken.get_or_insert_with(|| {
                        warn!(run = %id, machine = %name, "{code}: {message}");
                        (Instant::now(), 0)
                    });
                    *asked = asked.saturating_add(1);
                    let wait = BROKEN_ASKED_FIRST.saturating_mul(1u32 << (*asked - 1).min(5)).min(BROKEN_ASKED_MOST);
                    let age = ::api::calcifer::clock(since.elapsed().as_millis() as i64);
                    self.waiting(id, format!("{name} has been failing to report on this run for {age}; asking again in {}s ({code}: {message})", wait.as_secs()));
                    tokio::select! {
                        () = tokio::time::sleep(wait) => {}
                        () = wake.notified() => {}
                        _ = changed.changed() => {}
                    }
                }
                Err(Stop::Waiting(message)) => {
                    self.waiting(id, message);
                    pause.wait(wake, Some(&mut changed)).await;
                }
                // This computer's own machine is asked, and that program may be done any moment: each pause is the shortest.
                Err(Stop::Held(message)) => {
                    self.waiting(id, message);
                    pause.reset();
                    pause.wait(wake, Some(&mut changed)).await;
                }
                // The machine refuses this controller's key: a run it never accepted fails now;
                // one it accepted ends only with its outcome, and waits saying so.
                // A rental asks its Hub for its account's keys every few seconds, so it may take this one at its next look (cl-1630):
                // a run waits for that, unless the Hub says the rental isn't this account's.
                Err(Stop::Unauthorized(message)) => {
                    let rental = machine.kind == ::api::calcifer::MachineKind::Rental;
                    let ours = match self.machines() {
                        Some(machines) if rental => !machines.not_this_accounts(&name).await,
                        _ => rental,
                    };
                    let (said, next) = match (rental, ours) {
                        (true, true) => (
                            format!("{name} doesn't know this computer's key yet ({message}). It asks its Hub for new keys every few seconds."),
                            vec![],
                        ),
                        (true, false) => (format!("{name} isn't a rental of the account this computer is signed in to."), vec!["cozy machine ls".into()]),
                        (false, _) => (
                            format!(
                                "{name} doesn't accept this computer's key ({message}). Pair again: on {name} run `cozy machine share`, here `cozy machine join`."
                            ),
                            vec!["cozy machine join".into()],
                        ),
                    };
                    if run.state == State::Accepted || ours {
                        self.waiting(id, said);
                        pause.wait(wake, Some(&mut changed)).await;
                    } else {
                        let reason = Reason {
                            code: "machine_unauthorized".into(),
                            message: said,
                            origin: "machine".into(),
                            next,
                            ..Default::default()
                        };
                        match self.with_run_store(id.as_str(), |store| store.fail(id.as_str(), reason)) {
                            Ok(events) => self.publish(id, events),
                            Err(e) => warn!(run = %id, "{e}"),
                        }
                    }
                }
                // A run its machine accepted ends only with the machine's outcome.
                Err(Stop::Refused(mut reason)) if run.state == State::Accepted => {
                    reason.message = reason.message.replace("<machine>", &name);
                    self.waiting(
                        id,
                        format!(
                            "{name} won't reconnect to this run ({}): {}",
                            reason.code, reason.message
                        ),
                    );
                    pause.wait(wake, Some(&mut changed)).await;
                }
                Err(Stop::Refused(mut reason)) => {
                    self.said_by(&run, &name, &mut reason);
                    match self.with_run_store(id.as_str(), |store| store.fail(id.as_str(), reason)) {
                        Ok(events) => self.publish(id, events),
                        Err(e) => warn!(run = %id, "{e}"),
                    }
                }
                // This computer's machine exiting idle as the run came: it starts again.
                Err(Stop::Released(message)) if name == "local" => {
                    self.waiting(id, format!("this computer's machine is restarting: {message}"));
                    pause.wait(wake, Some(&mut changed)).await;
                }
                // A rental's word that it released itself is not its end: its Hub's is (cl-977, as for a releasing Status). Until
                // the Hub affirms it gone it is `ending`, and `machine ls` never says gone while it may bill. A run it was never sent
                // leaves it now, as from one ending; one it holds settles with that end.
                Err(Stop::Released(message)) if machine.kind == ::api::calcifer::MachineKind::Rental => {
                    if let Some(machines) = self.machines()
                        && let Err(e) = machines.released_itself(&name)
                    {
                        warn!(run = %id, machine = %name, "confirming its release with its Hub: {}", e.message);
                    }
                    if run.state == State::Queued {
                        self.left_unsent(&run, &format!("{name} shut itself down ({message})"), ::api::calcifer::MACHINE_LOST);
                    } else {
                        self.waiting(id, format!("{name} shut itself down; waiting for the Hub to confirm the rental ended: {message}"));
                        pause.wait(wake, Some(&mut changed)).await;
                    }
                }
                Err(Stop::Released(message)) => {
                    if let Err(e) = self.machine_ended(&name, &message) {
                        warn!(run = %id, "{e}");
                    }
                }
                // Its machine's own word that it holds no such run (it started again): it can't resume there, so it returns to
                // Calcifer's queue as its next attempt (cl-1132).
                Err(Stop::Lost) => {
                    let sent = self.moved_from_under(id, &name) && self.sent_after_move(id).unwrap_or(false);
                    if !sent { self.requeue(id, &format!("{name} has no record of it"), false); }
                }
            }
        }
    }

    /// The machine's row and connection, and a receiver told when the machine changes.
    #[allow(clippy::type_complexity)]
    fn machine(
        &self,
        name: &str,
    ) -> Result<
        (
            MachineRow,
            Option<Link>,
            watch::Receiver<()>,
            Arc<tokio::sync::Mutex<()>>,
        ),
        String,
    > {
        let mut machines = lock(&self.machines);
        let entry = machines.entry(name.to_owned()).or_insert_with(|| Machine {
            changed: watch::channel(()).0,
            link: None,
            sending: Arc::default(),
        });
        let changed = entry.changed.subscribe();
        let row = match self.store.machine(name) {
            Ok(Some(row)) => row,
            Ok(None) => return Err(format!("there's no machine named {name}")),
            Err(e) => return Err(e.to_string()),
        };
        let link = match &row.endpoint {
            None => None,
            Some(endpoint) => match &entry.link {
                Some((linked, link)) if linked == endpoint => Some(link.clone()),
                // Persisted in-process endpoint from a prior Calcifer or a stopped local machine:
                // never dial `"in-process://..."` over TCP; callers wait for `local_up()` to attach
                // the live in-process link.
                _ if endpoint.address.starts_with("in-process://") => None,
                _ => {
                    // Never sign peer requests with `owner.pem` (legacy migrated peer must re-pair).
                    if row.kind == ::api::calcifer::MachineKind::Peer
                        && self.machines().is_some_and(|m| m.peer_needs_pairing(&row))
                    {
                        return Err(format!(
                            "Pair again: on {} run `cozy machine share`, here `cozy machine join`.",
                            row.name
                        ));
                    }
                    let key = machines::row_signer(&row).map_err(|e| e.into_message())?;
                    let scratch_secret = self
                        .machines()
                        .and_then(|m| crate::machine_client::load_scratch_secret(m.hubs.home()));
                    let link = Link::new(
                        endpoint,
                        key,
                        row.kind == ::api::calcifer::MachineKind::Rental,
                        scratch_secret,
                    )
                    .map_err(|e| e.to_string())?;
                    let link = match (&row.rental_id, self.machines()) {
                        (Some(id), Some(machines)) => link.rented(hosted::Rented { id: id.clone(), home: machines.hubs.home().clone() }),
                        _ => link,
                    };
                    entry.link = Some((endpoint.clone(), link.clone()));
                    Some(link)
                }
            },
        };
        Ok((row, link, changed, entry.sending.clone()))
    }

    /// Sends the run or attaches to it, then follows it until its outcome or the stream ends.
    async fn step(
        &self,
        run: &RunRow,
        machine: &str,
        link: &Link,
        sending: &tokio::sync::Mutex<()>,
        wake: &Notify,
        pause: &mut Pause,
    ) -> Result<(), Stop> {
        let project_scope = {
            match self.run_store(run.id.as_str())? {
                store::RunStore::Project(store) => Some(store.located()),
                store::RunStore::Maintenance(_) => None,
            }
        };
        let unopened = |error| Stop::unopened(error, "project_execution");
        let mut placed: Option<crate::placement::Placed> = None;
        let private = match &project_scope {
            Some(project) => {
                self.still_there(run.id.as_str())?;
                let link_res = if run.state == State::Accepted {
                    // Already accepted before any encryption cutover: stay on its machine.
                    private_io::existing_run_link(project, machine, link).await
                } else {
                    match crate::placement::verify_project_machine(&self.store, &project.id, &project.root, machine) {
                        Ok(token) => {
                            let res = private_io::execution_link(project, &token, link).await;
                            placed = Some(token);
                            res
                        }
                        Err(e) => Err(e),
                    }
                };
                Some(link_res.map_err(unopened)?)
            }
            None => {
                placed = Some(crate::placement::verify_maintenance_machine(machine));
                None
            }
        };
        let ensure_placed = || -> Result<crate::placement::Placed, Stop> {
            if let Some(token) = &placed {
                return Ok(token.clone());
            }
            match &project_scope {
                Some(project) => crate::placement::verify_project_machine(&self.store, &project.id, &project.root, machine).map_err(unopened),
                None => Ok(crate::placement::verify_maintenance_machine(machine)),
            }
        };
        let link = private.as_ref().unwrap_or(link);
        // Its machine knows it by the id of this attempt (cl-935).
        let sent = run.sent_id();
        let mut canceled = false;
        let (state, stream) = match run.state {
            State::Settled => return Ok(()),
            State::Queued => {
                // Race input uploads against cancellation / settlement for every run kind so large uploads cancel promptly.
                let write = self.write_inputs(link, run, machine, CARRIED_TOTAL);
                tokio::pin!(write);
                let carried = loop {
                    tokio::select! {
                        carried = &mut write => break carried?,
                        () = wake.notified() => {
                            let ended = self.with_run_store(run.id.as_str(), |store| store.run(run.id.as_str()));
                            if ended.ok().flatten().is_none_or(|row| row.state == State::Settled || row.cancel_requested)
                                || lock(&self.canceling).contains(run.id.as_str())
                                || (run.kind == ::api::calcifer::Kind::Update && self.yields(run, machine))
                            {
                                return Ok(());
                            }
                        }
                    }
                };
                let (access, _turn) = self.turn(run, machine, sending, false).await?;
                self.still_there(run.id.as_str())?;
                // Looked at again as it goes: work that came while it was written goes first (cl-1201), and so does a film that began.
                if run.kind == ::api::calcifer::Kind::Update && (self.yields(run, machine) || self.lets_a_film_end(run.id.as_str(), machine, None).is_ok_and(|waits| waits)) {
                    return Ok(());
                }
                let token = ensure_placed()?;
                match self.deliver(run, machine, link, &token, carried, access).await? {
                    Some(delivered) => delivered,
                    // Sent with another run of its batch, or canceled: as its row now says.
                    None => return Ok(()),
                }
            }
            State::Sent | State::Accepted => {
                if run.cancel_requested {
                    match link.cancel(&sent).await {
                        // Another program has the project's records, so the machine took no run of it: it says so below.
                        Err(LinkError::Held(_)) if run.state == State::Sent => {}
                        ended => {
                            ended?;
                            canceled = true;
                        }
                    }
                }
                // It may be there: attach first, and send again only to a machine that never got it.
                match self.answered(&run.id, machine, link.attach(&sent, run.cursor)).await {
                    Err(LinkError::NoRun | LinkError::NotFound) if run.state == State::Sent => {
                        // The machine confirmed it never received this `Sent` run: if canceled before,
                        // during, or right after input upload, settle it as `Canceled` instead of looping
                        // back into `write_inputs` and re-uploading a canceled run.
                        let settle_if_canceled = || -> Result<bool, Stop> {
                            let Some(latest) = self.with_run_store(run.id.as_str(), |store| store.run(run.id.as_str()))? else {
                                return Ok(true);
                            };
                            if latest.state == State::Settled {
                                return Ok(true);
                            }
                            if latest.cancel_requested {
                                let events = self.with_run_store(run.id.as_str(), |store| store.cancel_unsent(run.id.as_str()))?;
                                self.publish(&run.id, events);
                                return Ok(true);
                            }
                            Ok(lock(&self.canceling).contains(run.id.as_str()))
                        };
                        if settle_if_canceled()? {
                            return Ok(());
                        }
                        let write = self.write_inputs(link, run, machine, CARRIED_TOTAL);
                        tokio::pin!(write);
                        let carried = loop {
                            tokio::select! {
                                carried = &mut write => break carried?,
                                () = wake.notified() => {
                                    if settle_if_canceled()? {
                                        return Ok(());
                                    }
                                }
                            }
                        };
                        let (access, _turn) = self.turn(run, machine, sending, false).await?;
                        if settle_if_canceled()? {
                            return Ok(());
                        }
                        let token = ensure_placed()?;
                        match self.deliver(run, machine, link, &token, carried, access).await? {
                            Some(delivered) => delivered,
                            None => return Ok(()),
                        }
                    }
                    // This computer's own was sent none, and lacks a model (`Machines::access`). Another's restart before it began kept it
                    // without its access, which stays off the machine's disk. The same spec sent again brings it, and it prepares on.
                    Ok((state, events)) if state.state == "needs_access" => {
                        let (access, _turn) = self.turn(run, machine, sending, true).await?;
                        // Said in the run's own log: Calcifer's diagnostics hold no run ids.
                        let said = format!("{machine} asked for the access this run needs, so Cozy sent it");
                        if let Ok(noted) = self.with_run_store(run.id.as_str(), |store| store.note(run.id.as_str(), "info", &said)) {
                            self.publish(&run.id, noted);
                        }
                        let token = ensure_placed()?;
                        let Some((state, _)) = self.deliver(run, machine, link, &token, vec![], access).await? else { return Ok(()) };
                        (state, Some(events))
                    }
                    attached => {
                        let (state, events) = attached?;
                        (state, Some(events))
                    }
                }
            }
        };
        pause.reset();
        match self.with_run_store(run.id.as_str(), |store| store.accept(run.id.as_str(), machine, &state))? {
            Acceptance::Fresh(events) => {
                // Accepted, it waits no more: its in-progress event says so.
                if let Some(live) = lock(&self.live).get_mut(&run.id) {
                    live.waits_no_more();
                    live.clock = None;
                }
                self.publish(&run.id, events);
            }
            Acceptance::Again => {}
            Acceptance::Stale => {
                link.cancel(&sent).await?;
                return Ok(());
            }
        }
        // Its machine answered: what the run waited on before (its machine's silence) is over,
        // and it waits on what its state says now.
        let (state_now, started) = (state.state.clone(), state.started_at_ms);
        self.machine_waiting(&run.id, state);
        // A run just sent is accepted by the machine's answer; its events follow from the start.
        let stream = match stream {
            Some(stream) => stream,
            None => link.events(&sent, 0).await?,
        };
        self.clock(run, machine, started);
        self.time_results(run, machine);
        self.set_bar(run, machine);
        self.follow(run, machine, stream, link, wake, canceled, state_now).await
    }

    /// Sends `run`, and every other run of its batch that's ready and not sent yet (`Store::batched`), under the machine's send lock
    /// the caller holds: in one admission (`POST /v1/runs/batch`), so it packs them together as its estimate quoted them (cl-816). A
    /// run alone is a batch of one; an update goes alone, by `POST /v1/runs`. Another run whose inputs or spec fail is left to its own
    /// driver. Its own state; none when another driver sent it meanwhile, or a cancel won.
    async fn deliver(
        &self,
        run: &RunRow,
        machine: &str,
        link: &Link,
        placed: &crate::placement::Placed,
        mut carried: Vec<v1::CarriedObject>,
        mut access: Option<access::Access>,
    ) -> Result<Option<(v1::RunState, Option<link::Live<v1::RunEvent>>)>, Stop> {
        let mut sent = vec![];
        if machine == "local" && let store::RunStore::Project(store) = self.run_store(run.id.as_str())? {
            private_io::scope_for_project(&store.located()).map_err(|error| Stop::unopened(error, "private_storage"))?;
        }
        for row in self.with_run_store(run.id.as_str(), |store| store.batched(run.id.as_str()))? {
            let own = row.id == run.id;
            if own && row.state != run.state {
                return Ok(None);
            }
            let spec = async {
                let room = CARRIED_TOTAL.saturating_sub(carried.iter().map(|object| object.data.len() as u64).sum());
                let carried = match own {
                    false => self.write_inputs(link, &row, machine, room).await?,
                    true => vec![],
                };
                self.known_warm(&row, machine, link).await?;
                Ok::<_, Stop>((self.sent_spec(&row, machine, if own { access.take() } else { None }).await?, carried))
            };
            let spec = match spec.await {
                Ok((spec, more)) => {
                    for object in more {
                        if !carried.iter().any(|known| known.digest == object.digest) {
                            carried.push(object);
                        }
                    }
                    spec
                }
                Err(stop) if own => return Err(stop),
                Err(_) => continue,
            };
            if row.state == State::Queued && !self.with_run_store(row.id.as_str(), |store| store.mark_sent(row.id.as_str(), machine))? {
                match own {
                    true => return Ok(None),
                    false => continue,
                }
            }
            if row.state == State::Queued { lock(&self.left_behind).remove(&row.id); }
            sent.push((own, (row.sent_id(), spec)));
        }
        let at = sent.iter().position(|(own, _)| *own).expect("its own run is sent");
        // A person's word on what may be downloaded is for this computer (cl-1762).
        let told = |spec: v1::RunSpec| if machine == "local" { spec } else { v1::RunSpec { downloads: Default::default(), ..spec } };
        let mut runs: Vec<(store::Sent, v1::RunSpec)> = sent.into_iter().map(|(_, (id, spec))| (id, told(spec))).collect();
        // A render that is a request its machine was told it may get (cl-1123): that item stays listed until the machine answers.
        let predicted: Vec<String> = runs.iter().filter_map(|(_, spec)| spec.predicted.clone()).collect();
        let unpin = |machines: Option<Arc<machines::Machines>>| {
            if let Some(machines) = machines {
                predicted.iter().for_each(|key| machines.lists.answered(&machines, machine, key));
            }
        };
        if run.kind == ::api::calcifer::Kind::Update {
            let (id, spec) = runs.remove(at);
            return self.sent(machine, self.answered(&run.id, machine, link.update(id, spec)).await).map(|state| Some((state, None)));
        }
        // Its events come on the admission's answer (cl-1172): one round trip sends it and follows it.
        let count = runs.len();
        let own = runs[at].0.clone();
        let answers = self.answered(&run.id, machine, link.admit(placed, runs, &own, carried)).await;
        unpin(self.machines());
        match answers {
            Ok((answers, events)) => {
                let got = answers.len();
                let answer = answers.into_iter().nth(at).ok_or_else(|| {
                    Stop::Unanswered(format!("{machine} answered {got} runs of {count} sent"))
                })?;
                self.sent(machine, answer).map(|state| Some((state, events)))
            }
            Err(error) => self.sent(machine, Err(error)).map(|state| Some((state, None))),
        }
    }

    /// The machine's answer to a run sent. One whose Engine started again since its workload key was seen refuses the capability
    /// signed for the old one: its key is read again and the run sent again.
    fn sent(&self, machine: &str, answer: Result<v1::RunState, LinkError>) -> Result<v1::RunState, Stop> {
        match answer {
            Err(LinkError::Refused { code, message, .. }) if code == "workload_key_changed" => {
                if let Some(machines) = self.machines() {
                    machines.forget_workload_key(machine);
                }
                Err(Stop::Unanswered(message))
            }
            answer => Ok(answer?),
        }
    }

    /// Records the run's frames until its outcome. Log lines, calls and products are durable,
    /// committed in one transaction per run of frames already received; progress, state and GPU
    /// frames are live and never move the cursor past what is recorded.
    async fn follow(
        &self,
        run: &RunRow,
        machine: &str,
        mut stream: impl Stream<Item = Result<v1::RunEvent, LinkError>> + Unpin,
        link: &Link,
        wake: &Notify,
        mut canceled: bool,
        mut state_now: String,
    ) -> Result<(), Stop> {
        use v1::Event as Frame;
        let (id, sent, attempt) = (&run.id, run.sent_id(), run.attempt.max(1));
        const BATCH_MAX_FRAMES: usize = 256;
        const BATCH_MAX_AGE: Duration = Duration::from_millis(100);
        const HEARD_MAX_OUTPUTS: usize = 64;
        const HEARD_MAX_BYTES: usize = 4 * 1024 * 1024;
        // Each stream says anew that its words are over.
        if let Some(live) = lock(&self.live).get_mut(id) {
            live.words_ended = false;
            live.calling.clear();
        }
        let (mut batch, mut frames) = (Batch::default(), 0u64);
        let (mut batch_frames, mut batch_started): (usize, Option<Instant>) = (0, None);
        // Each text output's words as this stream heard them: one attached again hears them whole first (xs-209).
        let mut heard = Words::new();
        // Why its machine says a finished run's outcome isn't sent, when it says (cl-806).
        let mut unsent: Option<Reason> = None;
        let outcome_unsent = |state_now: &str, unsent: Option<Reason>| match unsent {
            Some(why) if why.code == "file_held" => Stop::Held(why.message),
            why => {
                let why = why.map_or_else(String::new, |why| format!(": {} ({})", why.message.trim_end_matches('.'), why.code));
                Stop::Broken("outcome_unsent".into(), format!("{machine} says the run {state_now} but hasn't sent its result{why}"))
            }
        };
        let mut ticks = tokio::time::interval(ETA_EVERY);
        ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            let next = if batch.is_empty() {
                batch_frames = 0;
                batch_started = None;
                tokio::select! {
                    next = stream.next() => next,
                    _ = ticks.tick() => {
                        self.tick(id, machine);
                        continue;
                    }
                    _ = wake.notified() => {
                        let Some(run) = self.with_run_store(id.as_str(), |store| store.run(id.as_str()))? else { return Ok(()) };
                        // Ended here, or back in Calcifer's queue as its machine was lost (cl-1132): this attempt there is over.
                        if run.state == State::Settled || run.machine.as_deref() != Some(machine) || run.sent_id() != sent {
                            return Ok(());
                        }
                        if (run.cancel_requested || lock(&self.canceling).contains(id.as_str())) && !canceled {
                            link.cancel(&run.sent_id()).await?;
                            canceled = true;
                        }
                        continue;
                    }
                }
            } else if batch_frames >= BATCH_MAX_FRAMES || batch_started.is_some_and(|began| began.elapsed() >= BATCH_MAX_AGE) {
                self.record_batch(id, &mut batch)?;
                batch_frames = 0;
                batch_started = None;
                continue;
            } else {
                match ready(&mut stream) {
                    Some(next) => next,
                    None => {
                        self.record_batch(id, &mut batch)?;
                        batch_frames = 0;
                        batch_started = None;
                        continue;
                    }
                }
            };
            let frame = match next {
                Some(Ok(frame)) => frame,
                // A stream's end with its outcome unread is, to a client, a body that broke off.
                Some(Err(LinkError::Unanswered(_))) if finished(&state_now) => {
                    self.record_batch(id, &mut batch)?;
                    return Err(outcome_unsent(&state_now, unsent));
                }
                Some(Err(e)) => {
                    self.record_batch(id, &mut batch)?;
                    return Err(e.into());
                }
                // A run its machine calls over with no outcome sent is no stream held open to start another: it can't read that outcome.
                None if finished(&state_now) => {
                    self.record_batch(id, &mut batch)?;
                    return Err(outcome_unsent(&state_now, unsent));
                }
                // The machine ends a stream it holds open only to start another: attach again.
                None if frames > 0 => return self.record_batch(id, &mut batch),
                None => {
                    return Err(Stop::Unanswered(
                        format!("{machine} closed its connection for this run"),
                    ));
                }
            };
            frames += 1;
            batch_frames += 1;
            if batch_started.is_none() {
                batch_started = Some(Instant::now());
            }
            let durable = frame.sequence;
            match frame.event {
                Frame::Log(mut line) => {
                    // A warning the machine says of the run itself is the run's (cl-913), the machine named as this computer names it.
                    if !line.code.is_empty() && line.level == "warning" {
                        let machine = self.with_run_store(id.as_str(), |store| store.run(id.as_str())).ok().flatten().and_then(|row| row.machine).unwrap_or_default();
                        line.text = line.text.replace("<machine>", &machine);
                        batch.warnings.push(Warning { code: line.code.clone(), message: line.text.clone() });
                    }
                    if warns(&line.level) {
                        let mut live = lock(&self.live);
                        let warned = &mut live.entry(id.clone()).or_default().warned;
                        if !warned.contains(&line.text) {
                            warned.push(line.text.clone());
                        }
                    }
                    batch.logs.push((frame.at_ms, line.level, line.text));
                }
                Frame::Call(call) => {
                    let call = ::api::calcifer::Call {
                        run: call.run,
                        index: call.index,
                        function: call.function,
                        label: call.label,
                        status: call.status,
                        called_at_ms: call.called_at_ms,
                        finished_at_ms: call.finished_at_ms,
                        measurements: (call.measurements.as_ref())
                            .and_then(|m| serde_json::from_str(m.get()).ok()),
                        reason: call.reason,
                        memoized: call.memoized,
                        memo_basis: call.memo_basis,
                    };
                    let text = serde_json::to_string(&call).expect("serializes");
                    batch.logs.push((frame.at_ms, "call".into(), text));
                }
                Frame::Product(product) => {
                    tracing::info!(run = %id, phase = "output_received", sequence = durable,
                        machine_at_ms = frame.at_ms);
                    batch.products.push(product);
                }
                // Waiting for GPUs another run holds, named by its number, and about how long as its machine times it (cl-1187: Paul
                // read a 96 s wait as a hang); granted, it waits no more. Its log says the wait once, its status each new minute.
                Frame::Gpu(gpu) if gpu.state == "wait" => {
                    let gpus = match gpu.width {
                        1 => "a GPU".to_owned(),
                        n => format!("{n} GPUs"),
                    };
                    // No run: the machine's own work holds them (a load ahead, which yields to it, or warming).
                    let holder = match self.with_run_store(&gpu.behind, |store| store.run(&gpu.behind)) {
                        _ if gpu.behind.is_empty() => "the machine's own work".to_owned(),
                        Ok(Some(holder)) => self.named_for(&holder, id.as_str()),
                        _ => "another run".to_owned(),
                    };
                    let reason = format!("waiting for {gpus}, held by {holder}");
                    let left = match gpu.left_ms {
                        0 => "how long isn't known yet".to_owned(),
                        ms if ms < 60_000 => "under a minute".to_owned(),
                        ms => format!("about {} min", (ms + 30_000) / 60_000),
                    };
                    if self.wait_said(id, &reason) {
                        batch.logs.push((frame.at_ms, "stage".into(), format!("{reason}, {left}")));
                    }
                    // Said typed too, from this frame alone: how many GPUs and its machine's time for them (cl-1247).
                    self.waits(id, format!("{reason}, {left}"), WaitKind::Gpus, Some(::api::calcifer::GpuWait { width: gpu.width, left_ms: gpu.left_ms }));
                    // A wait its machine can't time leaves its time left not known: never the 0 s of a first phase held (cl-1247).
                    let gpus_cleared = {
                        let mut live = lock(&self.live);
                        if let Some(entry) = live.get_mut(id) {
                            if let Some(clock) = entry.clock.as_mut() {
                                clock.waits_for_gpus(gpu.left_ms > 0);
                            }
                            if !entry.gpu_indices.is_empty() {
                                entry.gpu_indices.clear();
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    };
                    if gpus_cleared {
                        self.machine_changed();
                    }
                }
                Frame::Gpu(gpu) => {
                    let (gpus_changed, granted) = {
                        let mut live = lock(&self.live);
                        let live = live.entry(id.clone()).or_default();
                        let mut changed = false;
                        let mut granted = false;
                        if gpu.state == "grant" {
                            let width = if gpu.width > 0 { gpu.width } else { u32::try_from(gpu.gpus.len()).unwrap_or(0) };
                            if width > 0 {
                                granted = live.width == 0;
                                live.width = width;
                                live.had_gpu = true;
                            }
                            if !gpu.gpus.is_empty() {
                                live.had_gpu = true;
                                if live.gpu_indices != gpu.gpus {
                                    live.gpu_indices = gpu.gpus.clone();
                                    changed = true;
                                    granted = true;
                                }
                            }
                        }
                        if let Some(clock) = live.clock.as_mut() {
                            clock.has_gpus();
                        }
                        (changed, granted)
                    };
                    if gpus_changed {
                        self.machine_changed();
                    }
                    if !self.not_waiting(id) && granted {
                        let _ = self.events.send((id.clone(), Event::Waiting { reason: String::new(), gpus: None }));
                    }
                }
                Frame::CallingDelta(delta) => {
                    for calling in delta.delta.lines().filter_map(|line| serde_json::from_str::<v1::Calling>(line).ok()) {
                        lock(&self.live).entry(id.clone()).or_default().calling.push(calling.clone());
                        let _ = self.events.send((id.clone(), writing(calling)));
                    }
                    continue;
                }
                Frame::OutputTextDelta(delta) | Frame::ReasoningTextDelta(delta) => {
                    let thinking = delta.kind == ::api::machine::REASONING_TEXT_DELTA;
                    let (output, index) = delta.output();
                    let key = (output.to_owned(), index, thinking);
                    if !heard.contains_key(&key) && heard.len() >= HEARD_MAX_OUTPUTS {
                        continue;
                    }
                    if state_now != "running" {
                        state_now = "running".into();
                        batch.machine_state = Some(state_now.clone());
                        if batch.started_at_ms.is_none() {
                            batch.started_at_ms = Some(if frame.at_ms > 0 { frame.at_ms } else { store::now_ms() });
                        }
                    }
                    let words = heard.entry(key.clone()).or_default();
                    let remaining = HEARD_MAX_BYTES.saturating_sub(words.len());
                    if remaining > 0 {
                        let mut take = delta.delta.len().min(remaining);
                        while take > 0 && !delta.delta.is_char_boundary(take) {
                            take -= 1;
                        }
                        if take > 0 {
                            words.push_str(&delta.delta[..take]);
                            self.words(id, attempt, &heard, &key);
                        }
                    }
                    if delta.ended && !thinking {
                        self.words_ended(id, &key);
                    }
                    continue;
                }
                Frame::Progress(p) => {
                    // Each stage it enters is kept with the run, so a run whose machine is lost
                    // still says where it got to and when (run 14868, `encoding prompt`).
                    let stage = p.stage.clone();
                    let progress = progress_of(p, frame.at_ms);
                    // Waiting on downloads, theirs comes first, as its machine says (cl-1205).
                    let waited = self.machines().and_then(|machines| machines.downloads_left_ms(machine, &progress.waiting_on));
                    let entered = self.progress_waiting(id, progress, waited);
                    if entered {
                        self.staged(id, &stage, frame.at_ms);
                        batch.logs.push((frame.at_ms, "stage".into(), stage));
                    }
                    continue;
                }
                // Its machine restarted and lost its access: attached again, it's sent with it (`step`).
                Frame::State(state) if state.state == "needs_access" => return self.record_batch(id, &mut batch),
                Frame::State(state) => {
                    let again = state_now == "running" && unbegun(&state.state);
                    state_now.clone_from(&state.state);
                    let gpus_changed = {
                        let mut live = lock(&self.live);
                        let entry = live.entry(id.clone()).or_default();
                        entry.place = state.place;
                        if !state.gpus.is_empty() {
                            entry.had_gpu = true;
                            if let Ok(width) = u32::try_from(state.gpus.len()) {
                                entry.width = width;
                            }
                            if entry.gpu_indices != state.gpus {
                                entry.gpu_indices = state.gpus.clone();
                                true
                            } else {
                                false
                            }
                        } else if (state.state == "queued" || finished(&state.state)) && !entry.gpu_indices.is_empty() {
                            entry.gpu_indices.clear();
                            true
                        } else {
                            false
                        }
                    };
                    if gpus_changed {
                        self.machine_changed();
                    }
                    if finished(&state.state) {
                        unsent.clone_from(&state.reason);
                    }
                    // Its executor starting, what it does there is its stage (`importing <package>`, `starting the executor`):
                    // a phase of its own, kept with the run as its stages are (cl-921), not a wait.
                    if state.state == STARTING && !state.waiting.is_empty() {
                        let stage = state.waiting.clone();
                        if self.progress(id, Progress { stage: stage.clone(), at_ms: frame.at_ms, ..Default::default() }) {
                            batch.logs.push((frame.at_ms, "stage".into(), stage));
                        }
                        self.not_waiting(id);
                    } else if let Some(reason) = self.machine_waiting(id, state.clone())
                        && self.wait_said(id, &reason)
                    {
                        // What it waits for, kept with the run as its stages are: `cozy run watch --once` and its cells read when it began.
                        batch.logs.push((frame.at_ms, "stage".into(), reason));
                    }
                    if state.starting_at_ms > 0 && machine == "local" {
                        lock(&self.left_behind).retain(|run, seen| run != id || *seen > state.starting_at_ms as i64);
                    }
                    if state.started_at_ms > 0 {
                        batch.started_at_ms = Some(state.started_at_ms as i64);
                        batch.cozy = self.cozy_on(machine).map(|version| version.split('+').next().unwrap_or_default().to_owned());
                        if let Some(clock) = lock(&self.live).get_mut(id).and_then(|live| live.clock.as_mut()) {
                            clock.started(state.started_at_ms as f64);
                        }
                    }
                    batch.machine_state = Some(state.state);
                    // Back in its machine's line, that start is over: recorded before the next one joins the batch.
                    if again {
                        if let Some(clock) = lock(&self.live).get_mut(id).and_then(|live| live.clock.as_mut()) {
                            clock.again();
                        }
                        self.record_batch(id, &mut batch)?;
                    }
                    continue;
                }
                Frame::Outcome(_) if self.waits_for_folder(id) => return Ok(()),
                Frame::Outcome(mut outcome) => {
                    if let Some(reason) = outcome.reason.as_mut() {
                        reason.message = self.runs_named_for(&reason.message, Some(id.as_str()));
                    }
                    // Canceled there to go where it finishes sooner (`move_to`): sent again, there.
                    let moving = lock(&self.moving).remove(id);
                    if let Some(to) = moving.filter(|_| outcome.status == "canceled") {
                        self.record_batch(id, &mut batch)?;
                        self.keep_all(id)?;
                        if let Some(events) = self.with_run_store(id.as_str(), |store| store.moved(id.as_str(), &to))? {
                            // Its clock is made again for where it goes, from that machine's quote (`quoted`).
                            if let Some(live) = lock(&self.live).get_mut(id) {
                                live.clock = None;
                                live.width = 0;
                                live.gpu_indices.clear();
                                live.had_gpu = false;
                            }
                            self.publish(id, events);
                            return Ok(());
                        }
                    }
                    if self.moved_from_under(id, machine) && outcome.status == "failed" {
                        self.record_batch(id, &mut batch)?;
                        if self.sent_after_move(id)? { return Ok(()); }
                    }
                    // What its ask does once the machine completed it, before it settles.
                    self.after(id, &mut outcome).await;
                    if let Ok(Some(row)) = self.with_run_store(id.as_str(), |store| store.run(id.as_str()))
                        && let Some(machine) = row.machine.as_deref()
                    {
                        // What it ran on, for the runs after it on another machine of that GPU.
                        if outcome.gpu.is_empty() {
                            outcome.gpu = self.gpu_of(machine);
                        }
                        if outcome.gpu_width.is_none() {
                            let live_width = lock(&self.live)
                                .get(id)
                                .map(|live| live.width)
                                .filter(|&w| w > 0);
                            outcome.gpu_width = live_width.or_else(|| {
                                self.machines()?
                                    .frame(machine)
                                    .and_then(|frame| frame_gpu_width(&frame, id.as_str()))
                            });
                        }
                        if let Some(reason) = outcome.reason.as_mut() {
                            self.said_by(&row, machine, reason);
                        }
                    }
                    let received = Instant::now();
                    tracing::info!(run = %id, phase = "outcome_received", sequence = durable,
                        machine_at_ms = frame.at_ms);
                    self.record_batch(id, &mut batch)?;
                    // An update succeeds only when its machine runs what it asked for.
                    let run = self.with_run_store(id.as_str(), |store| store.run(id.as_str()))?;
                    let mut outcome = match (self.machines(), &run) {
                        (Some(machines), Some(row)) => machines.verified(row, outcome).await,
                        _ => outcome,
                    };
                    if let Some(row) = &run { self.says_what_cozy_it_lacks(row, &mut outcome); }
                    if outcome.status != "succeeded" {
                        self.keep_all(id)?;
                    }
                    // Far slower than its function is known to take: said before it settles, so what lands of it says so too.
                    self.slow_at_end(id, &outcome);
                    let prior_batch_ms = received.elapsed().as_secs_f64() * 1000.0;
                    let store_began = Instant::now();
                    let mut events = self.with_run_store(id.as_str(), |store| store.settle(id.as_str(), &outcome, durable))?;
                    // Identical replays keep the first stream's attempt number. Verify the
                    // thoughts against this machine's own stream before vouching for them.
                    // Nothing of the reasoning goes to the durable run record.
                    if attempt > 1
                        && let Some(live) = lock(&self.live).get(id)
                        && live.attempt < attempt
                        && live.words.keys().any(|key| key.2)
                        && live.words.iter().filter(|(key, _)| key.2).all(|(key, words)| heard.get(key) == Some(words))
                    {
                        for event in &mut events {
                            if let Event::Completed { run, .. } = event
                                && let Some(retry) = &mut run.retry
                            {
                                retry.replayed_reasoning = Some(live.attempt);
                            }
                        }
                    }
                    self.lease_stays_outputs(id, &mut events).await;
                    let store_ms = store_began.elapsed().as_secs_f64() * 1000.0;
                    self.publish(id, events);
                    tracing::info!(run = %id, phase = "outcome_recorded", prior_batch_ms, store_ms,
                        elapsed_ms = received.elapsed().as_secs_f64() * 1000.0);
                    return Ok(());
                }
            }
            batch.cursor = batch.cursor.max(durable);
        }
    }

    /// What the run waits on by its machine's word, each run it names as people know them; its state (queued, preparing) is
    /// its status's to say, and a reason that only repeats it says nothing more.
    fn machine_waiting(&self, id: &RunId, mut state: v1::RunState) -> Option<String> {
        if let Some(waiting) = self.waiting_for(&state.waiting_for) {
            state.waiting = waiting;
        }
        match state.waiting.as_str() {
            waiting if waiting.is_empty() || waiting == state.state => {
                self.not_waiting(id);
                None
            }
            waiting => {
                let reason = self.runs_named_for(waiting, Some(id.as_str()));
                self.waiting(id, reason.clone());
                Some(reason)
            }
        }
    }

    /// `text` from a machine with each run id this computer sent (`run-<hex>`, `~<attempt>` a resend's) as people name that run
    /// (`LAB2-12`); one it doesn't know (another computer's) is "another render" (cl-1084).
    pub(crate) fn runs_named(&self, text: &str) -> String {
        self.runs_named_for(text, None)
    }

    /// `runs_named`, said of run `about` (cl-1130): a run of another project than its own is only another project's run.
    pub(crate) fn runs_named_for(&self, text: &str, about: Option<&str>) -> String {
        let (mut named, mut rest) = (String::with_capacity(text.len()), text);
        while let Some(at) = rest.find("run-") {
            named.push_str(&rest[..at]);
            let token = &rest[at..];
            let id = &token[..token.find(|c: char| !(c.is_ascii_alphanumeric() || c == '-' || c == '~')).unwrap_or(token.len())];
            let hex = id["run-".len()..].split('~').next().unwrap_or_default();
            let word = rest[..at].chars().next_back().is_some_and(|c| c.is_alphanumeric() || c == '-' || c == '_');
            if word || hex.len() < 8 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                named.push_str(id);
            } else {
                let said = match self.active_run(store::calcifer_id(id)) {
                    // Another project's run, or a locked project's, is only that (cl-1130).
                    Some(row) if about.is_some_and(|about| row.project_root.is_some() && !self.same_project(&row, about)) => Err(ANOTHER_RUN),
                    Some(row) if project::vault::hidden(&row.out_dir) => Err(LOCKED_RUN),
                    Some(row) => Ok(self.run_name(&row)),
                    None => Err("another render"),
                };
                match said {
                    Ok(name) => named.push_str(&name),
                    Err(said) if named.trim_end().is_empty() || named.trim_end().ends_with('.') => {
                        named.extend(said.chars().next().map(|first| first.to_ascii_uppercase()).into_iter().chain(said.chars().skip(1)));
                    }
                    Err(said) => named.push_str(said),
                }
            }
            rest = &token[id.len()..];
        }
        named + rest
    }

    /// `answer`, saying while it is outstanding how long its machine has not answered: a busy
    /// machine shows as busy, never as unreachable.
    async fn answered<T>(&self, id: &RunId, machine: &str, answer: impl Future<Output = T>) -> T {
        let asked = Instant::now();
        let mut answer = std::pin::pin!(answer);
        loop {
            tokio::select! {
                answered = &mut answer => return answered,
                () = tokio::time::sleep(RESAID) => {
                    let age = ::api::calcifer::clock(asked.elapsed().as_millis() as i64);
                    self.waiting(id, format!("{machine} hasn't answered for {age}"));
                }
            }
        }
    }

    fn record_batch(&self, id: &RunId, batch: &mut Batch) -> Result<(), Stop> {
        if !batch.is_empty() {
            let (products, began) = (batch.products.len(), Instant::now());
            let events = self.with_run_store(id.as_str(), |store| store.observe(id.as_str(), std::mem::take(batch)))?;
            let store_ms = began.elapsed().as_secs_f64() * 1000.0;
            self.publish(id, events);
            if products > 0 {
                tracing::info!(run = %id, phase = "output_recorded", products, store_ms,
                    elapsed_ms = began.elapsed().as_secs_f64() * 1000.0);
            }
        }
        Ok(())
    }

    /// Writes the run's staged objects to its machine, each shown as its reason (`uploading <field>`).
    /// What the machine already holds is asked once for all of them. One object is written to one
    /// machine once at a time: a run naming an object another run is writing there waits its
    /// turn (named by that run's number), then asks again what is held.
    async fn write_inputs(&self, link: &Link, run: &RunRow, machine: &str, room: u64) -> Result<Vec<v1::CarriedObject>, Stop> {
        if run.inputs.is_empty() {
            return Ok(vec![]);
        }
        // Recheck on the signed link used for delivery. An update can have
        // waited in the outbox across a restart onto an older Engine.
        let update = run.kind == ::api::calcifer::Kind::Update;
        let source = update && run.spec.inputs.iter().any(|i| i.field == "source");
        if source {
            let status = link.status().await?;
            if !status.node.dev
                || !status.node.has_capability(v1::node_cap::REMOTE_BUILD)
                || status.node.phase != v1::NodePhase::Ready
            {
                return Err(Stop::Refused(Reason {
                    code: "dev_rental_required".into(),
                    message: format!("{machine} no longer accepts source from this controller. Update its development Engine first."),
                    ..Default::default()
                }));
            }
        }
        // First on the uplink: what goes ahead of a guess waits (`behind_runs`).
        let _carrying = self.carrying();
        let names: HashMap<&str, &str> = (run.spec.inputs.iter())
            .map(|i| (i.digest.as_str(), i.field.as_str()))
            .collect();
        let input_root = self.run_input_root(run).map_err(Stop::from)?;
        // Its small inputs go with its admission to a machine that takes them there, while the batch has `room` (cl-1172): no round
        // trip asks what it holds of them, and none writes them.
        let mut carried = vec![];
        let mut inputs: Vec<(Digest, u64)> = vec![];
        // An update travels alone on link.update, which has no carried-object
        // field. Even a tiny source archive must land through the object API.
        let carries = !update
            && self
                .machines()
                .and_then(|machines| machines.live_frame(machine))
                .is_some_and(|frame| frame.node.has_capability(v1::node_cap::CARRIED_OBJECTS));
        for (digest, length) in run.inputs.iter().copied() {
            let room = room.saturating_sub(carried.iter().map(|object: &v1::CarriedObject| object.data.len() as u64).sum());
            // One that's damaged goes with the others, which says so (`damaged`).
            let read = match carries && length > 0 && length <= CARRIED_EACH.min(room) {
                true => tokio::fs::read(input_root.join(hex::encode(digest.bytes()))).await.ok().filter(|data| Digest::of(data) == digest),
                false => None,
            };
            match read {
                Some(data) => carried.push(v1::CarriedObject { digest: digest.to_string(), data }),
                None => inputs.push((digest, length)),
            }
        }
        if inputs.is_empty() {
            return Ok(carried);
        }
        let digests: Vec<Digest> = inputs.iter().map(|(digest, _)| *digest).collect();
        let held = link.held_many(&digests).await?;
        // The request's files the machine already holds are not sent again, and the run's log says
        // so: `run watch` and a follower that attaches late read it too.
        let reused: Vec<(&str, u64)> = (inputs.iter().zip(&held))
            .filter(|((_, length), held)| whole(held, *length))
            .filter_map(|((digest, length), _)| {
                Some((*names.get(digest.to_string().as_str())?, *length))
            })
            .collect();
        if !reused.is_empty() {
            let mut fields: Vec<&str> = reused.iter().map(|(field, _)| *field).collect();
            fields.sort_unstable();
            let size = bytes(reused.iter().map(|(_, length)| *length).sum::<u64>() as f64);
            let text = format!(
                "reused {} ({size}) already on {machine}",
                fields.join(", ")
            );
            // Once: a run that waits is sent again and again, and each line in its log takes of the disk that it may wait for (cl-1522).
            let said = lock(&self.live).entry(run.id.clone()).or_default().said_reused.replace(text.clone());
            if said.as_ref() != Some(&text) {
                let events = self.with_run_store(run.id.as_str(), |store| store.note(run.id.as_str(), "inputs", &text))?;
                self.publish(&run.id, events);
            }
        }
        let lacking: Vec<Lacking> = (inputs.iter().zip(held))
            .filter(|((_, length), held)| !whole(held, *length))
            .map(|((digest, length), held)| {
                let hex = hex::encode(digest.bytes());
                let name = match names.get(digest.to_string().as_str()) {
                    Some(field) => field.to_string(),
                    None => format!("sha256:{}", &hex[..12]),
                };
                let path = input_root.join(&hex);
                Lacking { digest: *digest, length: *length, path, name, held, staged: true }
            })
            .collect();
        // Gone, as another run found it damaged: made anew, or this one ends too. Nothing else would say so: a batch only breaks off.
        for object in &lacking {
            if !object.path.exists() { put_right(object.digest, &object.path, &object.name).await?; }
        }
        let transfer = source.then(|| {
            let bytes: u64 = lacking.iter().map(|item| item.length.saturating_sub(v1::held_bytes(&item.held))).sum();
            (bytes, Instant::now())
        });
        self.lacking_to(link, machine, lacking, run.number, RUN, &|reason| self.waiting(&run.id, reason), &|_| {}).await?;
        if let Some((bytes, began)) = transfer {
            let text = format!("source transfer to {machine}: {bytes} bytes in {} ms", began.elapsed().as_millis());
            let events = self.with_run_store(run.id.as_str(), |store| store.note(run.id.as_str(), "inputs", &text))?;
            self.publish(&run.id, events);
        }
        Ok(carried)
    }

    /// A run's carry going, until what this answers is dropped: what goes ahead of a guess waits for it (`behind_runs`).
    fn carrying(&self) -> Carrying<'_> {
        self.ahead.runs.send_modify(|going| *going += 1);
        Carrying(&self.ahead.runs)
    }

    /// Local code carried to the machine a box's guess goes to, as a run of it carries it (cl-1104), so a fresh rental installs it too:
    /// what `machine` lacks of it, landed as a guess's files are (`ahead_to`), behind every run's carry (`behind_runs`). `project`: the
    /// encrypted project whose own code it is, which goes through that project's check as its files do (Paul, 11-18). Tagged as
    /// background so speculative carries do not reset a rental's idle clock.
    pub(crate) async fn ship(&self, machine: &str, project: Option<&project::Located>, inputs: &[StagedInput]) -> Result<(), String> {
        let inputs: Vec<&StagedInput> = inputs.iter().collect();
        let inputs = &inputs;
        self.behind_runs(machine, move || async move { self.ahead_to(machine, project, "Your code", inputs).await.map(drop) }).await
    }

    /// What `machine` lacks of `inputs`, landed there ahead of the run that reads them: the one way anything goes ahead (cl-1123), a
    /// guess's files (`carried_ahead`) and its local code (`ship`) alike. By the link a run goes by, to a machine a guess may carry
    /// them to (`ahead_link`); a `project`'s own goes through the check its run passes there (`private_io::execution_link`, as `step`
    /// calls it), into that project's execution scope, the store its run's inputs land in (`write_inputs`). Answers the ones it sent,
    /// each with the bytes the machine held of it before: what a carry cut earlier had landed. Meanwhile they're listed as `what`.
    async fn ahead_to<'a>(&self, machine: &str, project: Option<&project::Located>, what: &str, inputs: &[&'a StagedInput]) -> Result<Vec<(&'a StagedInput, u64)>, String> {
        let encrypted = project.is_some_and(|project| crate::project::vault::encrypted_within(&project.root));
        let base = self.ahead_link(machine, encrypted)?;
        let link = match project {
            Some(project) => {
                let placed = crate::placement::verify_project_machine(&self.store, &project.id, &project.root, machine)
                    .map_err(|e| e.into_message())?;
                private_io::execution_link(project, &placed, &base).await.map_err(|e| e.into_message())?
            }
            None => base,
        };
        let digests: Vec<Digest> = inputs.iter().map(|input| input.digest).collect();
        let held = link.held_many(&digests).await.map_err(|e| e.to_string())?;
        let lacking: Vec<(&'a StagedInput, v1::Ranges)> = (inputs.iter().copied().zip(held)).filter(|(input, held)| !whole(held, input.length)).collect();
        let sent: Vec<Lacking> = (lacking.iter())
            .map(|(input, held)| Lacking { digest: input.digest, length: input.length, path: input.path.clone(), name: input.digest.to_string(), held: held.clone(), staged: false })
            .collect();
        if !sent.is_empty() {
            let here: u64 = lacking.iter().map(|(_, held)| v1::held_bytes(held)).sum();
            let listed = self.listed(machine, project, ::api::calcifer::OperationKind::Send, what, sent.iter().map(|object| object.length).sum::<u64>().saturating_sub(here));
            self.lacking_to(&link, machine, sent, 0, AHEAD, &|_| {}, &|moved| listed.moved(moved)).await.map_err(|e| e.to_string())?;
        }
        Ok(lacking.into_iter().map(|(input, held)| (input, v1::held_bytes(&held))).collect())
    }

    /// The link a guess carries to `machine` by, where it may: the one its runs go by (`machine`), pinned to the leaf its Hub recorded
    /// at rent (`rentals::endpoint`) and signing every request with this computer's key (`Link::new`); none to one ending. A plain
    /// project's files and code go to any machine its runs go to, as before cl-1123 carried an encrypted project's (#3857). An
    /// `encrypted` project's go only to one of this account's own (`untrusted`).
    fn ahead_link(&self, machine: &str, encrypted: bool) -> Result<Link, String> {
        let (row, link, ..) = self.machine(machine)?;
        if encrypted && row.trust.is_peer() {
            return Err(format!("{} is another computer's, which this account doesn't own", row.name));
        }
        if row.state == ::api::calcifer::MachineState::Ended || self.closing(machine).is_some() {
            return Err(format!("{machine} is ending"));
        }
        link.ok_or_else(|| format!("{machine} has no address yet"))
    }

    /// Why nothing of an encrypted project goes to `machine` ahead of its render, if nothing does (`row.trust`): only whose it is, never
    /// whether it serves yet, so a guess of one lists no item there (`project::guess::staged`) and one booting or ending is guessed as
    /// a plain project's is.
    pub(crate) fn sealed_from(&self, machine: &str) -> Option<String> {
        match self.store.machine(machine) {
            Ok(Some(row)) => row.trust.is_peer().then(|| format!("{} is another computer's, which this account doesn't own", row.name)),
            Ok(None) => Some(format!("there's no machine named {machine}")),
            Err(e) => Some(e.to_string()),
        }
    }

    /// `carry`, a guess's, behind every run's carry, which shares this computer's uplink with it (Paul, 11-18): it starts once none
    /// goes, and stops at once when one begins. What it landed stays (a cut upload's ranges stay on the machine, as `PUT
    /// /v1/objects/{digest}` keeps them), so it goes on from there once they end, and sends nothing twice.
    async fn behind_runs<T, F: Future<Output = T>>(&self, machine: &str, mut carry: impl FnMut() -> F) -> T {
        let mut ended = self.ahead.runs.subscribe();
        loop {
            let _ = ended.wait_for(|going| *going == 0).await;
            let mut began = self.ahead.runs.subscribe();
            tokio::select! {
                biased;
                () = async { let _ = began.wait_for(|going| *going > 0).await; } => {
                    tracing::info!(target: prefetch::TARGET, "what goes ahead to {machine} waits: a run's inputs go first");
                }
                done = carry() => return done,
            }
        }
    }

    /// What each machine's guesses read now, by machine (`prefetch::Lists::send`): each one's carrier lands it there behind every run's
    /// carry (`carry_ahead_to`), and stops carrying what is no longer read. An edit that doesn't change a file changes nothing of its
    /// carry.
    pub(crate) fn carry_ahead(self: &Arc<Self>, mut by_machine: HashMap<String, Vec<AheadFile>>) {
        let mut wanted = lock(&self.ahead.wanted);
        for (machine, files) in wanted.iter() {
            if !by_machine.contains_key(machine) {
                files.send_if_modified(|files| !std::mem::take(files).is_empty());
            }
        }
        for (machine, files) in by_machine.drain() {
            let again = lock(&self.ahead.failed).remove(&machine);
            if let Some(held) = wanted.get(&machine) {
                held.send_if_modified(|now| {
                    let moved = again || ahead_keys(now) != ahead_keys(&files);
                    *now = files;
                    moved
                });
                continue;
            }
            if files.is_empty() || self.closed() {
                continue;
            }
            let (sender, receiver) = watch::channel(files);
            wanted.insert(machine.clone(), sender);
            let me = self.clone();
            let mut tasks = lock(&self.tasks);
            while tasks.try_join_next().is_some() {}
            tasks.spawn(async move { me.carry_ahead_to(machine, receiver).await });
        }
    }

    /// `machine`'s carrier: what its guesses read (`carry_ahead`), landed there behind every run's carry, again as that changes, until
    /// nothing is.
    async fn carry_ahead_to(self: Arc<Self>, machine: String, mut wanted: watch::Receiver<Vec<AheadFile>>) {
        let mut said = false;
        loop {
            let files = wanted.borrow_and_update().clone();
            if files.is_empty() {
                let mut all = lock(&self.ahead.wanted);
                if all.get(&machine).is_some_and(|held| held.borrow().is_empty()) {
                    all.remove(&machine);
                    return;
                }
                continue;
            }
            let carried = self.behind_runs(&machine, || self.carried_ahead(&machine, &files));
            tokio::select! {
                carried = carried => {
                    if !carried {
                        lock(&self.ahead.failed).insert(machine.clone());
                        if !said { tracing::info!(target: prefetch::TARGET, "nothing more goes ahead to {machine} for now: a project's files didn't go"); }
                    }
                    said = !carried;
                    if wanted.changed().await.is_err() {
                        return;
                    }
                }
                // What's read changed: carried again from what landed.
                changed = wanted.changed() => if changed.is_err() {
                    return;
                },
            }
        }
    }

    /// `files` landed on `machine`, each what it lacks of them, each project's through its own check (`ahead_to`), so its render
    /// finds them held and sends nothing more. Said once for each box whose files landed, with what a carry cut earlier had landed
    /// of them; an encrypted project's said so. Whether every project's went.
    async fn carried_ahead(&self, machine: &str, files: &[AheadFile]) -> bool {
        let mut projects: Vec<&project::Located> = vec![];
        for file in files {
            if !projects.contains(&&file.project) {
                projects.push(&file.project);
            }
        }
        let mut all = true;
        for project in projects {
            let of: Vec<&AheadFile> = files.iter().filter(|file| file.project == *project).collect();
            let inputs: Vec<&StagedInput> = of.iter().copied().map(|file| &file.input).collect();
            let began = Instant::now();
            // One project's that can't go there (an encrypted one's to another computer's machine) holds back no other's. Why is
            // said in its own log: it can name a file of it (`prefetch::say`).
            let mut names: Vec<&str> = of.iter().flat_map(|file| file.boxes.iter().map(String::as_str)).collect();
            names.sort_unstable();
            names.dedup();
            let sent = match self.ahead_to(machine, Some(project), &format!("Files for {}", names.join(", ")), &inputs).await {
                Ok(sent) => sent,
                Err(why) => {
                    all = false;
                    prefetch::say(&of[0].folder, || format!("{}'s files didn't go ahead to {machine}: {why}", names.join(", ")));
                    continue;
                }
            };
            let lacking: Vec<&AheadFile> = of.into_iter().filter(|file| sent.iter().any(|(input, _)| input.digest == file.input.digest)).collect();
            let mut boxes: Vec<(&str, &str, bool)> = vec![];
            for file in &lacking {
                for name in &file.boxes {
                    if !boxes.iter().any(|(held, ..)| held == name) {
                        boxes.push((name.as_str(), file.folder.as_str(), file.encrypted));
                    }
                }
            }
            for (name, folder, encrypted) in boxes {
                let theirs: Vec<&&AheadFile> = lacking.iter().filter(|file| file.boxes.iter().any(|held| held == name)).collect();
                let size = bytes(theirs.iter().map(|file| file.input.length).sum::<u64>() as f64);
                let there: u64 = (sent.iter().filter(|(input, _)| theirs.iter().any(|file| file.input.digest == input.digest))).map(|(_, held)| *held).sum();
                let on = if there > 0 { format!(", going on from {} there", bytes(there as f64)) } else { String::new() };
                let whose = if encrypted { ", an encrypted project's" } else { "" };
                prefetch::say(folder, || format!("{folder}: {name}'s guess carried {} files ({size}) ahead to {machine} in {} ms{on}{whose}", theirs.len(), began.elapsed().as_millis()));
            }
        }
        all
    }

    /// What `machine` lacks of the objects a run reads or a guess carries, landed there: the one way objects go to a machine (cl-1123).
    /// Every one up to `carry`'s `batched_each` goes in one `PUT /v1/objects` to a machine that takes it (`objects_batch`): one at a
    /// time, an Orbit box's first guess carried orbit and H3's 392 files to its pod in 83 s (44195761797). One larger, or to an older
    /// machine, goes alone, in `carry`'s parts, one write of an object at a time (`writing`, run `number`'s while it writes).
    /// `waiting` hears what it does, and `moved` how many bytes it has sent.
    #[allow(clippy::too_many_arguments)]
    async fn lacking_to(&self, link: &Link, machine: &str, lacking: Vec<Lacking>, number: u64, carry: Carry, waiting: &(dyn Fn(String) + Sync), moved: &(dyn Fn(u64) + Sync)) -> Result<(), LinkError> {
        let batches = self
            .machines()
            .and_then(|machines| machines.live_frame(machine))
            .is_some_and(|frame| frame.node.has_capability(v1::node_cap::OBJECTS_BATCH));
        let (batched, alone): (Vec<Lacking>, Vec<Lacking>) = lacking.into_iter().partition(|object| batches && object.length > 0 && object.length <= carry.batched_each);
        let mut sent_before = 0;
        if !batched.is_empty() {
            let size = bytes(batched.iter().map(|object| object.length).sum::<u64>() as f64);
            waiting(match batched.as_slice() {
                [one] => format!("uploading {}, {size}", one.name),
                many => format!("uploading {} files, {size}", many.len()),
            });
            let (sent, began) = (batched.iter().map(|object| (object.digest, object.length, object.path.clone())).collect(), std::time::Instant::now());
            let landed = link.write_many(sent, carry.background).await?;
            tracing::info!(machine, "{} objects ({size}) landed in one request in {} ms", batched.len(), began.elapsed().as_millis());
            if let Some((object, _)) = batched.iter().zip(&landed).find(|(object, held)| !whole(held, object.length)) {
                if object.staged { put_right(object.digest, &object.path, &object.name).await?; }
                return Err(LinkError::Unanswered(format!("{} didn't land whole on {machine}", object.name)));
            }
            sent_before = batched.iter().map(|object| object.length.saturating_sub(v1::held_bytes(&object.held))).sum();
            moved(sent_before);
        }
        for Lacking { digest, length, path, name, held, staged } in alone {
            let key = (machine.to_owned(), digest);
            let turn = lock(&self.writing).entry(key.clone()).or_default().clone();
            let (mine, held) = match turn.0.try_lock() {
                Ok(mine) => (mine, held),
                Err(_) => {
                    let holder = match *lock(&turn.1) {
                        0 => "another run".to_owned(),
                        n => format!("run {n}"),
                    };
                    waiting(format!("waiting for {holder} to upload {name}"));
                    let mine = turn.0.lock().await;
                    let now = link.held_many(std::slice::from_ref(&digest)).await?;
                    (mine, now.into_iter().next().unwrap_or_default())
                }
            };
            *lock(&turn.1) = number;
            let there = v1::held_bytes(&held);
            let written = link
                .write(
                    &digest,
                    length,
                    &path,
                    held,
                    compute_machine::WriteOptions {
                        lanes: carry.lanes,
                        part: carry.part,
                        background: carry.background,
                    },
                    |done, rate| {
                        let mut reason = format!("uploading {name}, {} of {}", bytes(done as f64), bytes(length as f64));
                        if let Some(rate) = rate {
                            reason = format!("{reason} at {}/s", bytes(rate));
                        }
                        waiting(reason);
                        moved(sent_before + done.saturating_sub(there));
                    },
                )
                .await;
            drop(mine);
            sent_before += length.saturating_sub(there);
            {
                let mut writing = lock(&self.writing);
                if Arc::strong_count(&turn) <= 2 {
                    writing.remove(&key);
                }
            }
            let others = matches!(&written, Err(LinkError::Refused { code, .. }) if code == "object_digest_mismatch");
            if staged && others && put_right(digest, &path, &name).await? {
                return Err(LinkError::Unanswered(format!("{name} is read from the project again")));
            }
            written?;
        }
        Ok(())
    }

    /// Reads the machine's warm set before a warm run's set is merged into it, if none was seen
    /// yet.
    async fn known_warm(&self, run: &RunRow, machine: &str, link: &Link) -> Result<(), Stop> {
        let merges = run.spec.kind == v1::RunKind::Warm && run.spec.set.is_some();
        let key=(run.project_root.as_ref().map(|_|run.owner.clone()),machine.to_owned());
        if !merges || lock(&self.warm).contains_key(&key) {
            return Ok(());
        }
        // The machine tells of the set once something was asked where it is.
        link.held_many(&[]).await?;
        let items=link.status().await?.warm;
        let items=if run.project_root.is_some() {items} else {self.maintenance_warm(machine,items)};
        lock(&self.warm).insert(key,items);
        Ok(())
    }

    /// The spec as the machine is sent it, under the machine's send lock: a warm set merged into
    /// what the machine reported after the runs sent before it, then the access minted for it. `batch` only goes to an engine that says
    /// it knows it: an older one refuses every run sent with it. There it's `normal`.
    async fn sent_spec(&self, run: &RunRow, machine: &str, access: Option<access::Access>) -> Result<v1::RunSpec, Stop> {
        let mut spec = run.spec.clone();
        if let Some(machine) = &run.machine
            && let Some(warm) = lock(&self.warm).get_mut(&(run.project_root.as_ref().map(|_|run.owner.clone()),machine.clone()))
        {
            machines::merge_warm(warm, &mut spec);
        }
        if spec.priority == v1::Priority::Batch {
            let frame = self.machines().and_then(|machines| machines.live_frame(machine));
            if !frame.is_some_and(|frame| frame.node.has_capability(v1::node_cap::PRIORITIES_V1)) {
                spec.priority = v1::Priority::Normal;
            }
        }
        let access = match access {
            Some(access) => access,
            None => self.access(run, &spec, false).await?,
        };
        self.finish_spec(run, &mut spec, access);
        Ok(spec)
    }

    /// `spec` with the Hub access and model-source tokens minted for this send, else the run's
    /// Hub origin unless the spec names one.
    fn finish_spec(&self, run: &RunRow, spec: &mut v1::RunSpec, access: access::Access) {
        spec.providers = access.providers;
        if access.hub.is_some() {
            spec.hub = access.hub;
        } else if spec.hub.is_none()
            && let Some(hub) = &run.hub
        {
            spec.hub = Some(v1::HubAccess {
                origin: hub.to_string(),
                ..Default::default()
            });
        }
        if spec.tensorfs.is_none() {
            spec.tensorfs = access::anonymous_tensorfs(spec);
        }
    }

    pub(crate) fn run_input_root(&self, run: &RunRow) -> store::Result<PathBuf> {
        match self.run_store(run.id.as_str())? {
            store::RunStore::Project(store)=>store.input_root(),
            store::RunStore::Maintenance(_)=>Ok(self.inputs.clone()),
        }
    }

    /// The film that a shot had searched by `finder`. None: it's another run, or a person's own search.
    fn searched_film(&self, finder: &RunRow) -> Option<String> {
        let key = || self.with_run_store(finder.id.as_str(), |store| store.key(finder.id.as_str())).ok().flatten();
        let finds = [::api::calcifer::goes::FINDER, ::api::calcifer::goes::FRAME_FINDER].iter().any(|finds| finder.target.starts_with(finds));
        if !finds || !key()?.starts_with(vlm::OWN_KEY) { return None }
        let asked: serde_json::Value = serde_json::from_str(finder.spec.payload.as_ref()?.get()).ok()?;
        asked["video"].as_str().map(str::to_owned)
    }

    /// The pictures that a shot had found by `finder` go.
    fn forget_pictures(&self, finder: &RunRow) {
        let gone = match project::of_landing(&finder.out_dir) {
            Some(project) => project::drop_run(project, &finder.id).map_err(|error| error.code.clone()),
            None => self.record(finder).map_err(|error| error.to_string()).map(|made| made.output.iter().filter_map(|output| output.path.as_ref()).for_each(|path| drop(std::fs::remove_file(path)))),
        };
        if let Err(why) = gone { warn!(run = %finder.id, "the pictures found in a shot's film stay: {why}"); }
    }

    /// The pictures that shot `run` had found in its film as it was made go: the segment that's shown them has them staged, and nobody asked
    /// for them. What can't go now goes as the shot ends.
    fn forget_found(&self, run: &RunId, goes: &::api::calcifer::goes::Goes) {
        let filter = store::RunFilter { target: Some(::api::calcifer::goes::FINDER.into()), limit: 1000, ..Default::default() };
        let Ok((finders, ..)) = self.with_run_store(run.as_str(), |store| store.runs(&filter)) else { return };
        let of_it = |finder: &&RunRow| finder.state == State::Settled && self.searched_film(finder).is_some_and(|film| goes.has_made(&film));
        finders.iter().filter(of_it).for_each(|finder| self.forget_pictures(finder));
    }

    /// Something of `run` has landed. A picture that was found for a shot goes at once if the shot has ended meanwhile: nobody else lets it go.
    pub(crate) fn found_late(&self, run: &RunRow) {
        let Some(film) = self.searched_film(run) else { return };
        let taken = lock(&self.taken);
        if taken.searches.contains(&run.id) || taken.films.contains(&film) { return }
        drop(taken);
        let Ok(unsettled) = self.with_run_store(run.id.as_str(), |store| store.unsettled()) else { return };
        let its = |id: &RunId| {
            let shot = self.with_run_store(id.as_str(), |store| store.run(id.as_str())).ok().flatten();
            shot.and_then(|shot| self.prompt(&shot).ok()?.goes).is_some_and(|goes| goes.has_made(&film))
        };
        if !unsettled.iter().any(its) { self.forget_pictures(run); }
    }

    /// Held while staged inputs go: no run is staging one of them.
    pub(crate) fn staging(&self) -> std::sync::MutexGuard<'_, ()> { lock(&self.staging) }

    /// Deletes the staged inputs of a settled run that no unsettled run names.
    fn release_inputs(&self, run: &RunRow) {
        let goes = self.prompt(run).ok().and_then(|prompt| prompt.goes);
        if let Some(goes) = &goes { self.forget_found(&run.id, goes); }
        // A project keeps what its runs read, until that's deleted for good (`project/copies.rs`).
        // What a shot's segments went on from and were shown isn't: nobody asked for it.
        let kept: &[v1::InputFile] = match (self.run_store(run.id.as_str()), &goes) {
            (Ok(store::RunStore::Project(_)), None) => return,
            (Ok(store::RunStore::Project(_)), Some(goes)) => goes.files(),
            _ => &[],
        };
        // A locked private view defers cleanup, never redirects it to plaintext staging.
        let Ok(input_root) = self.run_input_root(run) else { return };
        let _staging = lock(&self.staging);
        for (digest, _) in run.inputs.iter().filter(|(digest, _)| !kept.iter().any(|file| file.digest == digest.to_string())) {
            if let Ok(false) = self.with_run_store(run.id.as_str(), |store| store.input_in_use(digest)) {
                let _ = std::fs::remove_file(input_root.join(hex::encode(digest.bytes())));
            }
        }
    }

    /// Deletes staged inputs no unsettled run names (a Calcifer that stopped between a run's end
    /// and their deletion).
    fn sweep_inputs(&self) -> Result<(), Error> {
        let entries = std::fs::read_dir(&self.inputs).map_err(|e| Error::Input {
            path: self.inputs.clone(),
            message: e.to_string(),
        })?;
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            match format!("sha256:{name}").parse::<Digest>() {
                Ok(digest) if self.store.input_in_use(&digest)? => {}
                _ => {
                    let _ = std::fs::remove_file(entry.path());
                }
            }
        }
        Ok(())
    }
}

/// A run out of its machine's queue whose executor starts (`v1::RunState::state`).
const STARTING: &str = "starting";

/// Whether a machine's word for a run says it is over.
fn finished(state: &str) -> bool {
    matches!(state, "succeeded" | "completed" | "failed" | "canceled")
}

/// Accepted by its machine, and not running there yet or not anymore.
fn unbegun(state: &str) -> bool {
    matches!(state, "queued" | "preparing" | "needs_access" | "starting")
}

/// Waiting for its turn: in the outbox, or in its machine's line.
/// The project a run's outputs land in, its id and name: what every record of it names, GET's and its events' (cl-885).
pub(crate) fn project_of(row: &RunRow) -> Option<(String, String)> {
    project::of_landing(&row.out_dir).map(project::identity)
}

fn queued(run: &Run) -> bool {
    run.status == RunStatus::Queued
        || (run.status == RunStatus::InProgress && run.machine_state.as_deref() == Some("queued"))
}

/// A machine's progress report, sent at `at_ms`, as a run's.
pub(crate) fn progress_of(p: v1::Progress, at_ms: i64) -> Progress {
    let mut progress = Progress {
        stage: p.stage,
        fraction: (p.fraction >= 0.0).then_some(p.fraction),
        stage_fraction: p.stage_fraction.filter(|f| *f >= 0.0),
        completed: p.completed,
        total: p.total,
        unit: p.unit,
        bytes_done: p.bytes_done,
        bytes_total: p.bytes_total,
        step_ms: p.step_ms,
        step_steady_ms: p.step_steady_ms,
        at_ms,
        preview: (p.preview > 0).then_some(p.preview),
        waiting_on: p.waiting_on,
        ..Default::default()
    };
    progress.done_fraction = done_fraction(&progress);
    progress
}

/// Its clock's time left, now, on its progress.
fn time_left(clock: &mut eta::Clock, progress: &mut Progress) {
    let shown = clock.shown(store::now_ms() as f64);
    progress.eta_s = shown.map(|(left, ..)| left);
    progress.eta_confidence = shown.map(|(_, confidence, _)| confidence);
    // Not known while it waits for GPUs its machine can't time (cl-1247) or for a download nobody has timed: that is no first run.
    progress.eta_basis = match shown {
        Some((.., basis)) => Some(basis),
        None if clock.wait_unknown() => None,
        None => Some(::api::calcifer::EtaBasis::FirstRun),
    };
}

/// A picture's size as a run's input asks it: its `megapixels`, else its `width` by its `height`.
fn megapixels(input: &serde_json::Map<String, serde_json::Value>) -> Option<f64> {
    let number = |key: &str| input.get(key).and_then(serde_json::Value::as_f64).filter(|n| *n > 0.0);
    number("megapixels").or_else(|| Some(number("width")? * number("height")? / 1e6))
}

/// Minimum download throughput (64 KB/s) that counts as active progress in `observe_downloads`:
/// sub-floor drips (e.g. 64 KiB every few minutes) must not reset `progress.at_ms` and mask stalls.
const DOWNLOAD_MOVING_BYTES_PER_S: f64 = 64_000.0;

fn download_moving(op: &v1::Operation) -> bool {
    op.bytes_per_s >= DOWNLOAD_MOVING_BYTES_PER_S
}

/// Near-complete ceiling clamped by time-based overall progress (`OVERALL_UNDER`).
/// If `progress.fraction` saturates here while counted stage work remains incomplete, the time-based
/// overall estimate has become unreliable and counted stage progress takes precedence (`cl-1452`).
const NEAR_COMPLETE_CEILING: f64 = 0.99;

/// How far a run is: its own fraction, else its stage's, else its steps', else its bytes'; within a part of a whole its scope names
/// (`Segment 2 of 3`), that part's share of the whole. A decode's tokens are no share of their cap. Waiting on downloads, none: it
/// says it waits, and their share is theirs, shown once (cl-1205). When the time-based overall fraction saturates at near-completion
/// (`>= 0.99`) while counted stage work still remains, prefer the counted stage share over false near-completion (`cl-1452`).
fn done_fraction(progress: &Progress) -> Option<f64> {
    if !progress.waiting_on.is_empty() {
        return None;
    }
    let of = |done: u64, total: u64| {
        (total > 0).then(|| {
            let frac = done as f64 / total as f64;
            if done < total { frac.min(NEAR_COMPLETE_CEILING) } else { frac }
        })
    };
    let steps = (!progress.tokens()).then(|| of(progress.completed, progress.total)).flatten();
    let stage = progress
        .stage_fraction
        .filter(|f| f.is_finite() && *f >= 0.0)
        .or(steps)
        .or_else(|| of(progress.bytes_done, progress.bytes_total));
    let whole = match progress.part() {
        Some((at, of)) => Some((at - 1) as f64 / of as f64 + stage.unwrap_or(0.0).clamp(0.0, 1.0) / of as f64),
        None => stage,
    };
    let overall = progress.fraction.filter(|f| f.is_finite() && *f >= 0.0);
    let incomplete_counted = (!progress.tokens() && progress.total > 0 && progress.completed < progress.total)
        || (progress.bytes_total > 0 && progress.bytes_done < progress.bytes_total)
        || progress.stage_fraction.is_some_and(|f| f.is_finite() && f >= 0.0 && f < NEAR_COMPLETE_CEILING)
        || progress.part().is_some_and(|(at, of)| at < of);
    match (overall, whole) {
        (Some(overall), Some(whole))
            if overall >= NEAR_COMPLETE_CEILING && incomplete_counted && whole < NEAR_COMPLETE_CEILING =>
        {
            Some(whole)
        }
        (Some(overall), _) => Some(overall),
        // A new cap can leave us with no applicable whole-run estimate.
        // Finishing a named stage (e.g. step 40/40) may still leave decode
        // and output publication. Preserve its raw stage_fraction separately.
        (None, Some(done)) if !progress.stage.is_empty() => Some(done.min(NEAR_COMPLETE_CEILING)),
        (None, whole) => whole,
    }
}

/// A stage's bytes a second over its last 10 s (and at least its last two counts), once a second
/// of them is seen. A new stage, or a count that went back, starts again.
pub(crate) fn rate(moving: &mut (String, VecDeque<(Instant, u64)>), stage: &str, done: u64, now: Instant) -> Option<f64> {
    let (name, seen) = moving;
    if name != stage || seen.back().is_some_and(|(_, last)| done < *last) {
        (*name, *seen) = (stage.to_owned(), VecDeque::new());
    }
    seen.push_back((now, done));
    while seen.len() > 2 && seen.front().is_some_and(|(at, _)| now - *at > Duration::from_secs(10)) {
        seen.pop_front();
    }
    let (at, first) = *seen.front()?;
    let secs = (now - at).as_secs_f64();
    (secs >= 1.0).then(|| (done - first) as f64 / secs)
}

/// Keeps each given file as `inputs/<sha256 hex>` unless it is there: a hard link to the file a
/// given path resolves to, which reads nothing (the machine verifies the bytes it is sent), else
/// a copy checked against its digest and length. Only a regular file is staged; any other name
/// there is replaced. Answers the objects the run's machine is written: every given file and
/// every object `spec.inputs` names, each of which must be staged but for what its machine holds (`held`).
fn stage(
    inputs: &Path,
    spec: &v1::RunSpec,
    given: &[StagedInput],
    held: &[Digest],
) -> Result<Vec<(Digest, u64)>, Error> {
    let project=project::source_project(inputs).map_err(Error::Refused)?;
    let mut objects = vec![];
    for source in given {
        let target = inputs.join(hex::encode(source.digest.bytes()));
        // A hard link of a symlink links the symlink itself, and a relative one dangles here.
        let linked = || {
            let Ok(file) = std::fs::canonicalize(&source.path) else {
                return false;
            };
            let same = std::fs::metadata(&file).is_ok_and(|m| m.len() == source.length);
            if project.as_ref().is_some_and(|root|!project::vault::logical(&file).starts_with(root)) { return false; }
            same && std::fs::hard_link(&file, &target).is_ok()
        };
        if !std::fs::symlink_metadata(&target).is_ok_and(|m| m.is_file()) {
            let _ = std::fs::remove_file(&target);
            if !linked() {
                copy_checked(inputs, source, &target)?;
            }
        }
        objects.push((source.digest, source.length));
    }
    for input in &spec.inputs {
        let invalid = |message: String| Error::Invalid(format!("Input {}: {message}", input.field));
        let digest: Digest = input.digest.parse().map_err(|e: &str| invalid(e.into()))?;
        if held.contains(&digest) {
            continue;
        }
        if !inputs.join(hex::encode(digest.bytes())).exists() {
            return Err(invalid(format!("no file was given for {digest}.")));
        }
        objects.push((digest, input.length));
    }
    objects.sort();
    objects.dedup_by_key(|(digest, _)| *digest);
    Ok(objects)
}

fn copy_checked(inputs: &Path, source: &StagedInput, target: &Path) -> Result<(), Error> {
    let failed = |message: String| Error::Input {
        path: source.path.clone(),
        message,
    };
    let mut from = std::fs::File::open(&source.path).map_err(|e| failed(e.to_string()))?;
    let mut part = tempfile::NamedTempFile::new_in(inputs).map_err(|e| failed(e.to_string()))?;
    let (mut hasher, mut length, mut buffer) = (Sha256::new(), 0u64, vec![0; 1 << 20]);
    loop {
        let read = from.read(&mut buffer).map_err(|e| failed(e.to_string()))?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
        part.write_all(&buffer[..read])
            .map_err(|e| failed(e.to_string()))?;
        length += read as u64;
    }
    let got = Digest::from_bytes(hasher.finalize().into());
    if got != source.digest || length != source.length {
        return Err(failed(format!(
            "the file changed while Cozy read it: it has {length} bytes with digest {got}, not {} with {}",
            source.length, source.digest
        )));
    }
    part.as_file()
        .sync_all()
        .map_err(|e| failed(e.to_string()))?;
    part.persist(target).map_err(|e| failed(e.to_string()))?;
    platform::durable::sync_dir(inputs).map_err(|e|failed(e.to_string()))?;
    Ok(())
}

/// The stream's next item if it has one now, without waiting.
fn ready<S: Stream + Unpin>(stream: &mut S) -> Option<Option<S::Item>> {
    match Pin::new(stream).poll_next(&mut Context::from_waker(std::task::Waker::noop())) {
        Poll::Ready(item) => Some(item),
        Poll::Pending => None,
    }
}

/// The pause between attempts to reach a machine: it doubles to 10 s while nothing moves and
/// starts over after any progress. It paces retries; nothing is given up.
#[derive(Default)]
struct Pause {
    wait: Duration,
    /// When its machine first failed to answer since it last did.
    since: Option<Instant>,
}

impl Pause {
    fn reset(&mut self) {
        *self = Self::default();
    }

    /// How long its machine has not answered; None the first time, which is asked again at once.
    fn failed(&mut self) -> Option<Duration> {
        match self.since {
            Some(since) => Some(since.elapsed()),
            None => {
                self.since = Some(Instant::now());
                None
            }
        }
    }

    async fn wait(&mut self, wake: &Notify, changed: Option<&mut watch::Receiver<()>>) {
        self.wait = (self.wait * 2).clamp(Duration::from_millis(500), Duration::from_secs(10));
        let changed = async {
            match changed {
                Some(changed) => changed.changed().await.unwrap_or(()),
                None => std::future::pending().await,
            }
        };
        tokio::select! {
            _ = tokio::time::sleep(self.wait) => {}
            _ = wake.notified() => {}
            _ = changed => {}
        }
    }
}

/// A byte count for people, decimal as Paul writes it: `2.1GB`, `340MB`, `4GB`.
pub(crate) fn bytes(n: f64) -> String {
    let (mut value, mut unit) = (n, "B");
    for next in ["KB", "MB", "GB", "TB"] {
        if value < 1000.0 {
            break;
        }
        (value, unit) = (value / 1000.0, next);
    }
    let tenths = format!("{value:.1}");
    match value < 10.0 && unit != "B" {
        true => format!("{}{unit}", tenths.trim_end_matches(".0")),
        false => format!("{value:.0}{unit}"),
    }
}

fn random() -> [u8; 12] {
    let mut bytes = [0; 12];
    getrandom::fill(&mut bytes).expect("the OS provides randomness");
    bytes
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Extracts a live run's real allocated GPU width from its machine's latest `StatusFrame`
/// (`runs[].gpus` or running `queue[].gpus` / `queue[].width`). Returns `None` when not yet placed
/// or CPU-only.
fn frame_gpu_width(frame: &v1::StatusFrame, run_id: &str) -> Option<u32> {
    if let Some(gpus) = frame.runs.iter()
        .find(|r| store::calcifer_id(&r.id) == run_id)
        .and_then(|r| u32::try_from(r.gpus.len()).ok())
        .filter(|&n| n > 0)
    {
        return Some(gpus);
    }
    frame.queue.as_deref().unwrap_or_default().iter()
        .find(|q| q.running && !q.run.is_empty() && store::calcifer_id(&q.run) == run_id)
        .and_then(|q| u32::try_from(q.gpus.len()).ok().filter(|&n| n > 0).or_else(|| (q.width > 0).then_some(q.width)))
}

/// Whether a run in `state` may already live on its machine and needs a direct machine cancel RPC.
pub(crate) fn should_stop_at_machine(state: State) -> bool {
    matches!(state, State::Sent | State::Accepted)
}

/// The ask `submit` is: the same run asked again is the same submission whatever price it was quoted since.
fn digest_of(submit: &SubmitRun) -> String {
    let asked = SubmitRun { agreed: None, prompt: Default::default(), ..submit.clone() };
    format!("sha256:{}", hex::encode(Sha256::digest(serde_json::to_vec(&asked).expect("serializes"))))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a machine names no run of is one "other work", however many they are.
    #[tokio::test]
    async fn runs_a_machine_does_not_name_are_other_work() {
        let dir = tempfile::tempdir().unwrap();
        let calcifer = Calcifer::open(dir.path()).unwrap();
        let waits = |ids: &[&str]| calcifer.machine_waiting_for(&ids.iter().map(|id| id.to_string()).collect::<Vec<_>>());
        assert_eq!(waits(&[]), None);
        for ids in [&["sealed:1"][..], &["sealed:1", "sealed:2"]] {
            assert_eq!(waits(ids).as_deref(), Some("waiting for other work to end"));
        }
    }

    /// A machine that says one output both whole and as a list is wrong, and a canceled run of it still keeps its words.
    #[test]
    fn an_output_said_whole_and_as_a_list_stays_whole() {
        let said = [(0, "The fox"), (1, "A cat")].map(|(index, words)| v1::OutputTextDelta::new("text", index, words.into(), 0));
        let words: Words = said.iter().map(|said| ((said.output().0.to_owned(), said.output().1, false), said.delta.clone())).collect();
        assert_eq!(words.len(), 2);
        assert_eq!(unfinished(&words).unwrap().get(), r#"{"text":"The fox"}"#);
    }

    #[test]
    fn done_fraction_caps_incomplete_progress_at_0_99() {
        // 99.985% bytes downloaded (incomplete) must cap at 0.99, never reporting 1.0 (100%).
        let near_done = Progress { bytes_done: 999_850, bytes_total: 1_000_000, ..Default::default() };
        assert_eq!(done_fraction(&near_done), Some(0.99));

        // 199/200 steps (99.5%, incomplete) must also cap at 0.99.
        let near_steps = Progress { completed: 199, total: 200, ..Default::default() };
        assert_eq!(done_fraction(&near_steps), Some(0.99));

        // Complete bytes or steps report 1.0 honestly.
        let complete_bytes = Progress { bytes_done: 1_000_000, bytes_total: 1_000_000, ..Default::default() };
        assert_eq!(done_fraction(&complete_bytes), Some(1.0));

        let complete_steps = Progress { completed: 200, total: 200, ..Default::default() };
        assert_eq!(done_fraction(&complete_steps), Some(1.0));

        // Mid-way progress is untouched; zero total or waiting_on returns None.
        let halfway = Progress { bytes_done: 500, bytes_total: 1_000, ..Default::default() };
        assert_eq!(done_fraction(&halfway), Some(0.5));
        assert_eq!(done_fraction(&Progress::default()), None);
        assert_eq!(done_fraction(&Progress { bytes_done: 500, bytes_total: 1_000, waiting_on: vec!["download foo".into()], ..Default::default() }), None);
    }

    #[test]
    fn done_fraction_prefers_counted_stage_over_saturated_overall_and_keeps_decode_separate() {
        // Reproduces cl-1452 (`capped-progress.json`): saturated 0.99 overall fraction at 1/40 and
        // 20/40 must yield to live counted stage progress while keeping fraction & stage_fraction distinct.
        let s1 = progress_of(v1::Progress {
            stage: "denoising".into(),
            fraction: 0.99,
            stage_fraction: Some(0.025),
            completed: 1,
            total: 40,
            ..Default::default()
        }, 1_000);
        assert_eq!(s1.fraction, Some(0.99));
        assert_eq!(s1.stage_fraction, Some(0.025));
        assert_eq!(s1.done_fraction, Some(0.025));

        let s20 = progress_of(v1::Progress {
            stage: "denoising".into(),
            fraction: 0.99,
            stage_fraction: Some(0.5),
            completed: 20,
            total: 40,
            ..Default::default()
        }, 2_000);
        assert_eq!(s20.done_fraction, Some(0.5));

        // Step 40/40 finishes denoising, but overall remains 0.99 (never 1.0) until decode + terminal output publication.
        let s40 = progress_of(v1::Progress {
            stage: "denoising".into(),
            fraction: 0.99,
            stage_fraction: Some(1.0),
            completed: 40,
            total: 40,
            ..Default::default()
        }, 3_000);
        assert_eq!(s40.done_fraction, Some(0.99));

        let decode = progress_of(v1::Progress {
            stage: "decoding".into(),
            fraction: 0.99,
            ..Default::default()
        }, 4_000);
        assert_eq!(decode.done_fraction, Some(0.99));

        // Healthy non-saturated overall fraction preserves separate overall vs stage semantics.
        let healthy = progress_of(v1::Progress {
            stage: "denoising".into(),
            fraction: 0.12,
            stage_fraction: Some(0.025),
            completed: 1,
            total: 40,
            ..Default::default()
        }, 5_000);
        assert_eq!(healthy.stage_fraction, Some(0.025));
        assert_eq!(healthy.done_fraction, Some(0.12));

        // Decode tokens are a count against a cap, not counted stage completion.
        let tokens = progress_of(v1::Progress {
            stage: "generating".into(),
            fraction: 0.99,
            completed: 10,
            total: 2048,
            unit: ::api::calcifer::TOKENS.into(),
            ..Default::default()
        }, 6_000);
        assert_eq!(tokens.done_fraction, Some(0.99));
    }

    #[test]
    fn download_moving_rejects_sub_64kbps_drip() {
        let drip = v1::Operation { kind: "download".into(), bytes_per_s: 300.0, ..Default::default() };
        assert!(!download_moving(&drip), "64 KiB / 3.6 min drip must not reset stall timer");

        let just_below = v1::Operation { kind: "download".into(), bytes_per_s: 63_999.9, ..Default::default() };
        assert!(!download_moving(&just_below));

        let at_floor = v1::Operation { kind: "download".into(), bytes_per_s: 64_000.0, ..Default::default() };
        assert!(download_moving(&at_floor));
    }

    #[test]
    fn live_frame_and_settled_gpu_width_expose_real_placement_on_multi_gpu_node() {
        let frame = v1::StatusFrame {
            serving_gpus: 2,
            runs: vec![
                v1::RunState { id: "run-1gpu~2".into(), state: "running".into(), gpus: vec![0], ..Default::default() },
                v1::RunState { id: "run-2gpu".into(), state: "running".into(), gpus: vec![0, 1], ..Default::default() },
                v1::RunState { id: "run-queued".into(), state: "queued".into(), gpus: vec![], ..Default::default() },
            ],
            queue: Some(vec![
                v1::Queued { run: "run-q-1gpu".into(), running: true, width: 1, ..Default::default() },
                v1::Queued { run: "run-q-wait".into(), running: false, width: 2, ..Default::default() },
            ]),
            ..Default::default()
        };
        assert_eq!(frame_gpu_width(&frame, "run-1gpu"), Some(1));
        assert_eq!(frame_gpu_width(&frame, "run-2gpu"), Some(2));
        assert_eq!(frame_gpu_width(&frame, "run-queued"), None);
        assert_eq!(frame_gpu_width(&frame, "run-q-1gpu"), Some(1));
        assert_eq!(frame_gpu_width(&frame, "run-q-wait"), None);

        let dir = tempfile::tempdir().unwrap();
        let calcifer = Calcifer::open(dir.path()).unwrap();
        calcifer.store.put_machine(&MachineRow {
            name: "pod-2gpu".into(), kind: ::api::calcifer::MachineKind::Rental, trust: store::Trust::Own,
            hub: String::new(), rental_id: None, endpoint: None, key: dir.path().join("pod.key"),
            state: ::api::calcifer::MachineState::Ready, served: true, reason: None, tier: None,
        }).unwrap();
        let accept_run = |byte: u8, key: &str| -> RunId {
            let id = RunId::mint([byte; 12]);
            calcifer.store.submit(key, key, NewRun {
                project: None, id: id.clone(), kind: ::api::calcifer::Kind::Call, target: "ltx-2.5/generate".into(),
                hub: None, machine: None, pinned: false, spec: v1::RunSpec::default(), out_dir: dir.path().join(key),
                warnings: vec![], inputs: vec![], wants: None, agreed: None, stays: vec![], batch: String::new(),
                job: None, task: store::Task::None,
            }).unwrap();
            assert!(calcifer.store.place(id.as_str(), "pod-2gpu").unwrap());
            assert!(calcifer.store.mark_sent(id.as_str(), "pod-2gpu").unwrap());
            calcifer.store.accept(id.as_str(), "pod-2gpu", &v1::RunState {
                id: id.to_string(), number: u64::from(byte), state: "running".into(), ..Default::default()
            }).unwrap();
            id
        };

        // In-progress run: exposes real live width (1 vs 2) and physical GPU indices, never defaults to machine GPU count.
        let live_id = accept_run(9, "k-live");
        let live_row = calcifer.store.run(live_id.as_str()).unwrap().unwrap();
        assert_eq!(calcifer.record(&live_row).unwrap().gpu_width, None);
        assert!(calcifer.live_gpus(&live_id).is_empty());
        {
            let mut live = lock(&calcifer.live);
            let entry = live.entry(live_id.clone()).or_default();
            entry.width = 1;
            entry.gpu_indices = vec![1];
        }
        assert_eq!(calcifer.record(&live_row).unwrap().gpu_width, Some(1));
        assert_eq!(calcifer.live_gpus(&live_id), vec![1]);
        {
            let mut live = lock(&calcifer.live);
            let entry = live.entry(live_id.clone()).or_default();
            entry.width = 2;
            entry.gpu_indices = vec![0, 1];
        }
        assert_eq!(calcifer.record(&live_row).unwrap().gpu_width, Some(2));
        assert_eq!(calcifer.live_gpus(&live_id), vec![0, 1]);
        lock(&calcifer.live).remove(&live_id);
        assert!(calcifer.live_gpus(&live_id).is_empty());

        // Settled runs: expose outcome.gpu_width, fallback to legacy measurements.execution.degree, or None for CPU.
        for (byte, key, outcome, expected) in [
            (1, "k-s1", v1::Outcome { status: "succeeded".into(), gpu_width: Some(1), ..Default::default() }, Some(1)),
            (2, "k-s2", v1::Outcome { status: "succeeded".into(), gpu_width: Some(2), ..Default::default() }, Some(2)),
            (3, "k-leg", v1::Outcome { status: "succeeded".into(), measurements: Some(v1::Json::parse(r#"{"execution":{"degree":2}}"#).unwrap()), ..Default::default() }, Some(2)),
            (4, "k-cpu", v1::Outcome { status: "succeeded".into(), ..Default::default() }, None),
        ] {
            let id = accept_run(byte, key);
            calcifer.store.settle(id.as_str(), &outcome, 1).unwrap();
            let row = calcifer.store.run(id.as_str()).unwrap().unwrap();
            assert_eq!(calcifer.record(&row).unwrap().gpu_width, expected, "case {key}");
        }
    }

    #[tokio::test]
    async fn only_an_engine_that_knows_batch_is_sent_it() {
        let dir = tempfile::tempdir().unwrap();
        let home = platform::paths::Home::under(dir.path());
        home.open().unwrap();
        let calcifer = Calcifer::open(&home.calcifer()).unwrap();
        let machines = machines::Machines::start_with_resume(calcifer.clone(), home, dir.path(), &Default::default(), false);
        calcifer.store.put_machine(&MachineRow {
            name: "pod".into(), kind: ::api::calcifer::MachineKind::Rental, trust: store::Trust::Own,
            hub: String::new(), rental_id: None, endpoint: None, key: dir.path().join("pod.key"),
            state: ::api::calcifer::MachineState::Ready, served: true, reason: None, tier: None,
        }).unwrap();
        let (run, _) = calcifer.store.submit("ahead", "ahead", NewRun {
            project: None, id: RunId::mint([1; 12]), kind: ::api::calcifer::Kind::Call, target: "qwen4/ask".into(),
            hub: None, machine: Some("pod".into()), pinned: false, spec: v1::RunSpec { priority: v1::Priority::Batch, ..Default::default() },
            out_dir: dir.path().to_owned(), warnings: vec![], inputs: vec![], wants: None, agreed: None, stays: vec![],
            batch: String::new(), job: None, task: store::Task::None,
        }).unwrap();
        let sent = async || calcifer.sent_spec(&run, "pod", None).await.unwrap_or_else(|_| panic!("it isn't sent")).priority;
        assert_eq!(sent().await, v1::Priority::Normal, "nothing was heard of its engine");
        for (says, priority) in [(vec![], v1::Priority::Normal), (vec![v1::node_cap::PRIORITIES_V1.into()], v1::Priority::Batch)] {
            let mut frame = v1::StatusFrame::default();
            frame.node.capabilities = says;
            machines.stream_test_frame("pod", frame);
            assert_eq!(sent().await, priority);
        }
    }

    // `pod_capability_gates_legacy_card_projection` removed in `cr-405` Wave 3 (Owner decision
    // 2026-12-18: hard-cut pre-`xs-247` `cozy.package.interface/1` card projection; all pods speak `cozy.package/1`).
}
