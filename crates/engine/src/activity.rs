//! What this machine does for runs besides their own work: weights arriving and packages' environments built, each listed once however
//! many runs wait on it, until the last of them stops waiting. Status shows each to every caller, with those of its own runs that wait
//! on it and the rest counted (`api::machine_status`), and a run waiting on one names it (`Waiting::shown`, cl-1205, cl-1218).
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, VecDeque},
    sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError},
    time::{Duration, Instant},
};

use api::machine as v1;
use tensorfs::format::ObjectRef;

use crate::origin::{Machine, Remote};

/// What Status shows may have changed: something began (engine activity, an operation, an update). A Status stream with
/// nothing going waits on this (`api::machine_status`).
static STATUS: LazyLock<tokio::sync::watch::Sender<u64>> = LazyLock::new(|| tokio::sync::watch::Sender::new(0));

pub(crate) fn status_changed() {
    STATUS.send_modify(|n| *n = n.wrapping_add(1));
}

pub(crate) fn status_changes() -> tokio::sync::watch::Receiver<u64> {
    STATUS.subscribe()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Download,
    Install,
    /// A model removed to make room for another (cl-1762).
    Remove,
    /// Old results, logs and what was compiled or built, cleared by themselves (cl-1761).
    Clear,
}

impl Kind {
    fn word(self) -> &'static str {
        match self {
            Kind::Download => "download",
            Kind::Install => "install",
            Kind::Remove => "remove",
            Kind::Clear => "clear",
        }
    }
}

struct Operation {
    kind: Kind,
    subject: String,
    stage: String,
    /// Its bytes fetched of those it fetches: its objects' (`Objects`), else as its one wait says them (`Waiting::moved`).
    done: u64,
    total: u64,
    /// What of it was here already, which it never fetches, as its first wait to say it found it.
    here: Option<u64>,
    /// A download's objects, each once however many runs wait on it (cl-1205).
    objects: Objects,
    /// Of those still coming, the bytes the machine's NFS drive holds (`Machine::near`, cl-1282), as last looked.
    drive: u64,
    /// What its waits fetch of it: the release, and the components (none: the whole checkpoint).
    release: String,
    components: BTreeSet<String>,
    started_at_ms: i64,
    /// Each run waiting on it, by its caller's id, with how many of its waits are open.
    runs: BTreeMap<String, usize>,
    /// Its byte counts over the last [`WINDOW`]: its rate.
    seen: VecDeque<(Instant, u64)>,
    /// Status has listed it: one that ended before then is listed once, however short it was, unless no one looks for [`UNSEEN`].
    listed: bool,
    ended: Option<Instant>,
    /// A project's own code installing (`wait`), encrypted or not: listed only to the readers of its runs that wait on it.
    private: bool,
    /// A provider's source (`Import`): it comes beside the machine's download line, not in it.
    beside: bool,
}

impl Operation {
    fn new(kind: Kind, subject: &str, private: bool) -> Self {
        Operation {
            kind,
            subject: subject.to_owned(),
            stage: String::new(),
            done: 0,
            total: 0,
            here: None,
            objects: Objects::default(),
            drive: 0,
            release: String::new(),
            components: BTreeSet::new(),
            started_at_ms: crate::machine::lifecycle::now_ms(),
            runs: BTreeMap::new(),
            seen: VecDeque::new(),
            listed: false,
            ended: None,
            private,
            beside: false,
        }
    }

    /// It stands in the machine's download line and has bytes to come.
    fn in_line(&self) -> bool {
        self.kind == Kind::Download && self.ended.is_none() && !self.beside && self.total > self.done
    }
}

/// What the machine does, by id, and all bytes that its download line brought over the last [`WINDOW`], whichever download they were of: one
/// that ended took its own count with it.
#[derive(Default)]
struct Operations {
    by_id: BTreeMap<String, Operation>,
    line: VecDeque<(Instant, u64)>,
}

impl std::ops::Deref for Operations {
    type Target = BTreeMap<String, Operation>;
    fn deref(&self) -> &Self::Target {
        &self.by_id
    }
}

impl std::ops::DerefMut for Operations {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.by_id
    }
}

impl Operations {
    /// Download `id` has `done` of `total` bytes at `now`. The line's count begins anew with the first after nothing was coming.
    fn came(&mut self, id: &str, now: Instant, done: u64, total: u64) {
        let alone = !self.by_id.iter().any(|(other, operation)| other != id && operation.in_line());
        let Some(operation) = self.by_id.get_mut(id) else { return };
        let more = if operation.seen.is_empty() { 0 } else { done.saturating_sub(operation.done) };
        if operation.seen.is_empty() && alone {
            self.line.clear();
        }
        (operation.done, operation.total) = (done, total);
        sample(&mut operation.seen, now, done);
        if !operation.beside {
            let all = self.line.back().map_or(0, |(_, all)| *all) + more;
            sample(&mut self.line, now, all);
        }
    }

    /// The seconds each download still takes, by id: at its own rate, and in the line no longer than all of that takes at the line's, as one
    /// that waits behind others hardly moves meanwhile and would say hours. None in the line before that is half of [`WINDOW`] old: its first
    /// seconds say next to nothing.
    fn seconds_left(&self) -> HashMap<String, i64> {
        let line = (self.by_id.values().filter(|operation| operation.in_line()).map(|operation| operation.total - operation.done).sum(), rate(&self.line));
        let known = span(&self.line) >= WINDOW.as_secs_f64() / 2.0;
        let secs = |(left, per_s): (u64, f64)| (per_s >= 1.0 && left > 0).then(|| (left as f64 / per_s).ceil() as i64);
        let left = |operation: &Operation| {
            let own = secs((operation.total.saturating_sub(operation.done), rate(&operation.seen)));
            match operation.in_line() {
                true => own.into_iter().chain(secs(line)).min().filter(|_| known),
                false => own,
            }
        };
        self.by_id.iter().filter_map(|(id, operation)| Some((id.clone(), left(operation)?))).collect()
    }
}

const WINDOW: Duration = Duration::from_secs(10);
const UNSEEN: Duration = Duration::from_secs(10);
/// How often a download's objects still coming are looked at, by whichever of its waits ticks first.
const LOOK: Duration = Duration::from_millis(250);
/// Consecutive `look()` polls where an object is neither fetching nor held in the store before
/// a never-observed object is dropped as failed (4 * 250 ms = 1 s). An object already observed
/// fetching is dropped on the first poll it disappears without landing.
const ABSENT_DROP_POLLS: u8 = 4;

/// A download's objects (cl-1205; Paul, 11-17: "it looks like we're downloading it 3 times, but we're actually just downloading it
/// once"): each counted once, however many waits want it, its total as each joins and its bytes as each lands. Those still coming
/// are looked at no more than every [`LOOK`] (`Waiting::look`); Status reads the counts.
#[derive(Default)]
struct Objects {
    /// Where its objects come from: each wait's machine and origin.
    sources: Vec<(Arc<Machine>, Remote)>,
    /// Those still to come, by sha256.
    coming: HashMap<String, Coming>,
    /// Those that landed, by sha256, and their bytes.
    landed: BTreeSet<String>,
    landed_bytes: u64,
    /// The bytes of those coming, and those of them that arrived so far.
    coming_bytes: u64,
    reached: u64,
    looked: Option<Instant>,
}

struct Coming {
    object: ObjectRef,
    source: usize,
    reached: u64,
    /// How many waits want it: it is counted while any does.
    wants: usize,
    /// True once `machine.fetching()` observed this object in the downloader.
    seen_fetching: bool,
    /// Consecutive `look()` polls where it was neither fetching nor held in the store.
    absent_polls: u8,
}

impl Objects {
    fn any(&self) -> bool {
        !self.coming.is_empty() || !self.landed.is_empty()
    }

    fn done(&self) -> u64 {
        self.landed_bytes + self.reached
    }

    fn total(&self) -> u64 {
        self.landed_bytes + self.coming_bytes
    }

    fn land(&mut self, sha256: &str) {
        if let Some(coming) = self.coming.remove(sha256) {
            self.coming_bytes -= coming.object.length;
            self.reached -= coming.reached;
            self.landed_bytes += coming.object.length;
            self.landed.insert(sha256.to_owned());
        }
    }

    /// Removes a coming object that failed or was abandoned without landing, preventing frozen
    /// `bytes_done` entries in `status.activity`.
    fn drop_coming(&mut self, sha256: &str) {
        if let Some(coming) = self.coming.remove(sha256) {
            self.coming_bytes -= coming.object.length;
            self.reached -= coming.reached;
        }
    }
}

/// Something that took a moment, so that nobody could see it going (`removed`, `cleared`).
struct Finished {
    kind: Kind,
    subject: String,
    release: String,
    lane: String,
    bytes: u64,
    /// How long nothing had used it.
    idle_ms: Option<i64>,
    /// Whom it was for; empty: nobody.
    run: String,
    at_ms: i64,
}

/// What `removed` said, newest first: an old one goes when a new one comes, or with the engine.
static FINISHED: Mutex<VecDeque<Finished>> = Mutex::new(VecDeque::new());
const FINISHED_KEPT: usize = 20;

/// `gone`, which the store let go of, was removed for run `run` (its caller's id).
pub(crate) fn removed(gone: &tensorfs::store::Evicted, run: &str) {
    let name = gone.name.as_str();
    let (model, lane) = name.split_once(' ').unwrap_or((name, ""));
    let (subject, release) = model.split_once('@').unwrap_or((model, ""));
    let mut finished = FINISHED.lock().unwrap_or_else(PoisonError::into_inner);
    finished.push_front(Finished {
        kind: Kind::Remove,
        subject: subject.to_owned(),
        release: release.to_owned(),
        lane: lane.to_owned(),
        bytes: gone.bytes,
        idle_ms: Some(gone.idle.as_millis() as i64),
        run: run.to_owned(),
        at_ms: crate::machine::lifecycle::now_ms(),
    });
    finished.truncate(FINISHED_KEPT);
    drop(finished);
    status_changed();
}

/// A sweep of what nobody needs any more freed `bytes` in `took`: said if that's much or took long, the last one alone, as they come again
/// and again.
pub(crate) fn cleared(bytes: u64, took: Duration) {
    if bytes < 100_000_000 && took < Duration::from_secs(2) {
        return;
    }
    let mut finished = FINISHED.lock().unwrap_or_else(PoisonError::into_inner);
    finished.retain(|one| one.kind != Kind::Clear);
    finished.push_front(Finished {
        kind: Kind::Clear,
        subject: String::new(),
        release: String::new(),
        lane: String::new(),
        bytes,
        idle_ms: None,
        run: String::new(),
        at_ms: crate::machine::lifecycle::now_ms(),
    });
    finished.truncate(FINISHED_KEPT);
    drop(finished);
    status_changed();
}

/// What is over, newest first; the runs it was for named to the machine's owner alone, and counted for others.
pub(crate) fn finished(names: bool) -> Vec<v1::Operation> {
    let finished = FINISHED.lock().unwrap_or_else(PoisonError::into_inner);
    let row = |one: &Finished| v1::Operation {
        id: format!("{} {} {} {}", one.kind.word(), one.subject, one.lane, one.at_ms),
        kind: one.kind.word().into(),
        subject: one.subject.clone(),
        release: one.release.clone(),
        lane: one.lane.clone(),
        bytes_done: one.bytes,
        bytes_total: one.bytes,
        started_at_unix_ms: one.at_ms,
        ended_at_unix_ms: one.at_ms,
        used_ms: one.idle_ms.map_or(0, |idle| one.at_ms - idle),
        runs: Some(one.run.clone()).filter(|run| names && !run.is_empty()).into_iter().collect(),
        unnamed: u32::from(!names && !one.run.is_empty()),
        ..Default::default()
    };
    finished.iter().map(row).collect()
}

static OPERATIONS: LazyLock<Mutex<Operations>> = LazyLock::new(Mutex::default);

fn operations() -> MutexGuard<'static, Operations> {
    OPERATIONS.lock().unwrap_or_else(PoisonError::into_inner)
}

/// One run's wait on one operation, which is listed while any wait on it is open.
pub(crate) struct Waiting {
    id: String,
    run: String,
    /// Its id as Status lists it: what its run names in its progress (`journal::Waits`).
    shown: String,
    /// The objects it wants of a download (`objects`), by sha256.
    wanted: Mutex<Vec<String>>,
}

/// Run `run` (its caller's id) waits on the `kind` of `subject`: the one already listed, or a new one. Each is the machine's, one
/// however many projects' runs wait on it (Paul: packages and models are machine-wide, projects isolate files and runs). cl-1205: a
/// project's and the machine's own scope each listed BiRefNet's download once. cl-1218: a package installing for two projects was
/// an item in each one's scope, and none to a reader outside them. A project's own code (`local/`, in any project's scope, encrypted or
/// not) is its files, not a package of the machine's: its install stays in the project's scope, as its installation's record does
/// (`bind_installation`).
pub(crate) fn wait(kind: Kind, subject: &str, run: &str) -> Waiting {
    let private = kind == Kind::Install && subject.starts_with("local/") && crate::private_io::current().is_some();
    let id = match private {
        true => crate::private_io::resource_key(&format!("{} {subject}", kind.word())),
        false => format!("{} {subject}", kind.word()),
    };
    let mut listed = operations();
    let operation = listed.entry(id.clone()).or_insert_with(|| Operation::new(kind, subject, private));
    // Joined again after its last wait ended: that wait's run no longer waits, and where it was is no longer where it is.
    if operation.ended.take().is_some() {
        operation.runs.clear();
        operation.stage.clear();
    }
    *operation.runs.entry(run.to_owned()).or_default() += 1;
    drop(listed);
    status_changed();
    Waiting { shown: crate::private_io::unscoped_key(&id), id, run: run.to_owned(), wanted: Mutex::default() }
}

/// Its bytes `done` at `now` count toward its rate over the last [`WINDOW`].
fn sample(seen: &mut VecDeque<(Instant, u64)>, now: Instant, done: u64) {
    if seen.back().is_some_and(|(_, last)| done < *last) {
        seen.clear();
    }
    seen.push_back((now, done));
    while seen.len() > 2 && seen.front().is_some_and(|(at, _)| now - *at > WINDOW) {
        seen.pop_front();
    }
}

impl Waiting {
    /// Its id as Status lists it (`v1::Operation::id`).
    pub(crate) fn shown(&self) -> &str {
        &self.shown
    }

    /// Where its job is as it joins: said unless another job's stage says where the operation is already (an install another
    /// project's job builds, cl-1218).
    pub(crate) fn joins(&self, stage: &str) {
        if let Some(operation) = operations().get_mut(&self.id).filter(|operation| operation.stage.is_empty()) {
            stage.clone_into(&mut operation.stage);
        }
    }

    /// It's an import: see `Operation::beside`.
    fn beside(self) -> Self {
        if let Some(operation) = operations().get_mut(&self.id) {
            operation.beside = true;
        }
        self
    }

    /// What of it was here already: a download's bytes are only those it fetches. Its first wait to say found it so.
    pub(crate) fn here(&self, bytes: u64) {
        if let Some(operation) = operations().get_mut(&self.id) {
            operation.here.get_or_insert(bytes);
        }
    }

    /// What it fetches of a download: `release`'s `components` (none: the whole checkpoint).
    pub(crate) fn fetches(&self, release: &str, components: &[String]) {
        if let Some(operation) = operations().get_mut(&self.id) {
            if operation.release.is_empty() {
                release.clone_into(&mut operation.release);
            }
            operation.components.extend(components.iter().cloned());
        }
    }

    /// It waits on `objects` of the download, from `remote` on `machine`: those absent when it wanted them. Each joins the download's
    /// bytes once, whichever wait wants it first; one here now landed since. The store is asked which are here with the lock let go,
    /// as `look` does: Status waits on that lock, and a slow disk held it (cl-1231). What another wait did meanwhile is read again
    /// under the lock: one it landed or wants is counted as before; one that landed on disk since this asked comes, and is landed by
    /// the next `look`.
    pub(crate) fn objects(&self, machine: &Arc<Machine>, remote: &Remote, objects: &[ObjectRef]) {
        let unknown: Vec<&ObjectRef> = {
            let listed = operations();
            let Some(operation) = listed.get(&self.id) else { return };
            let held = &operation.objects;
            objects.iter().filter(|object| !held.landed.contains(&object.sha256) && !held.coming.contains_key(&object.sha256)).collect()
        };
        let store = machine.store();
        let here: BTreeSet<&str> = unknown.into_iter().filter(|object| store.placed(object)).map(|object| object.sha256.as_str()).collect();
        let mut listed = operations();
        let Some(operation) = listed.get_mut(&self.id) else { return };
        let held = &mut operation.objects;
        let source = held.sources.len();
        held.sources.push((machine.clone(), remote.clone()));
        let mut wanted = self.wanted.lock().unwrap_or_else(PoisonError::into_inner);
        for object in objects {
            if held.landed.contains(&object.sha256) {
                continue;
            }
            if let Some(coming) = held.coming.get_mut(&object.sha256) {
                coming.wants += 1;
                wanted.push(object.sha256.clone());
                continue;
            }
            if here.contains(object.sha256.as_str()) {
                held.landed.insert(object.sha256.clone());
                held.landed_bytes += object.length;
                continue;
            }
            held.coming.insert(
                object.sha256.clone(),
                Coming { object: object.clone(), source, reached: 0, wants: 1, seen_fetching: false, absent_polls: 0 },
            );
            held.coming_bytes += object.length;
            wanted.push(object.sha256.clone());
        }
        (operation.done, operation.total) = (held.done(), held.total());
    }

    /// A download's objects still coming, looked at now unless one of its waits did within [`LOOK`]: each one the line still
    /// fetches by the bytes it reached, and each it no longer does that the store holds, landed. Read off the line and the store
    /// outside the lock, whose counts Status reads.
    pub(crate) fn look(&self) {
        let now = Instant::now();
        let looking: Vec<(Arc<Machine>, Remote, Vec<ObjectRef>)> = {
            let mut listed = operations();
            let Some(operation) = listed.get_mut(&self.id) else { return };
            let held = &mut operation.objects;
            if held.coming.is_empty() || held.looked.is_some_and(|at| now - at < LOOK) {
                return;
            }
            held.looked = Some(now);
            let mut by: Vec<Vec<ObjectRef>> = vec![vec![]; held.sources.len()];
            for coming in held.coming.values() {
                by[coming.source].push(coming.object.clone());
            }
            (held.sources.iter().zip(by)).filter(|(_, objects)| !objects.is_empty()).map(|((machine, remote), objects)| (machine.clone(), remote.clone(), objects)).collect()
        };
        enum Seen {
            Fetching(u64),
            Landed,
            Absent,
        }
        let drive: u64 = looking.iter().map(|(machine, _, objects)| machine.near(objects)).sum();
        let mut seen: Vec<(String, Seen)> = vec![];
        for (machine, remote, objects) in looking {
            for (object, state) in objects.iter().zip(machine.fetching(&remote, &objects)) {
                let observed = match state {
                    Some(state) => Seen::Fetching(state.reached.min(object.length)),
                    None if machine.store().placed(object) => Seen::Landed,
                    None => Seen::Absent,
                };
                seen.push((object.sha256.clone(), observed));
            }
        }
        let mut listed = operations();
        let Some(operation) = listed.get_mut(&self.id) else { return };
        let held = &mut operation.objects;
        for (sha256, observed) in seen {
            match observed {
                Seen::Fetching(reached) => {
                    if let Some(coming) = held.coming.get_mut(&sha256) {
                        held.reached = held.reached - coming.reached + reached;
                        coming.reached = reached;
                        coming.seen_fetching = true;
                        coming.absent_polls = 0;
                    }
                }
                Seen::Landed => held.land(&sha256),
                Seen::Absent => {
                    let drop_now = match held.coming.get_mut(&sha256) {
                        Some(coming) if coming.seen_fetching => true,
                        Some(coming) => {
                            coming.absent_polls = coming.absent_polls.saturating_add(1);
                            coming.absent_polls >= ABSENT_DROP_POLLS
                        }
                        None => false,
                    };
                    if drop_now {
                        held.drop_coming(&sha256);
                    }
                }
            }
        }
        operation.drive = drive;
        let (done, total) = (held.done(), held.total());
        listed.came(&self.id, now, done, total);
    }

    /// Where it is: in words, and, for a wait that knows no objects of it, its bytes fetched of those it fetches.
    pub(crate) fn moved(&self, stage: &str, done: u64, total: u64) {
        let mut listed = operations();
        let Some(operation) = listed.get_mut(&self.id) else { return };
        if operation.stage != stage {
            stage.clone_into(&mut operation.stage);
        }
        // An install's are its tool's output, not what it fetches: its stage says how far it is. A download's objects say its bytes.
        if (done == 0 && total == 0) || operation.kind == Kind::Install || operation.objects.any() {
            return;
        }
        listed.came(&self.id, Instant::now(), done, total);
    }
}

impl Drop for Waiting {
    fn drop(&mut self) {
        let mut listed = operations();
        let Some(operation) = listed.get_mut(&self.id) else { return };
        // What only it wanted, still coming, no longer counts: nothing fetches it for this download now.
        let held = &mut operation.objects;
        for sha256 in self.wanted.get_mut().unwrap_or_else(PoisonError::into_inner).drain(..) {
            let Some(coming) = held.coming.get_mut(&sha256) else { continue };
            coming.wants -= 1;
            if coming.wants == 0 {
                let (length, reached) = (coming.object.length, coming.reached);
                held.coming.remove(&sha256);
                held.coming_bytes -= length;
                held.reached -= reached;
            }
        }
        (operation.done, operation.total) = match held.any() {
            true => (held.done(), held.total()),
            false => (operation.done, operation.total),
        };
        let Some(open) = operation.runs.get_mut(&self.run) else { return };
        *open -= 1;
        if *open > 0 {
            return;
        }
        if operation.runs.len() > 1 {
            operation.runs.remove(&self.run);
            return;
        }
        // What came of it is among the store's models from here on, not among what is on its way (`held_models::news`).
        crate::held_models::changed();
        // Its last wait, its run still named while it is listed this once.
        match operation.listed {
            true => drop(listed.remove(&self.id)),
            // Kept until Status has listed it, without the machine: that holds the store, and a stop waits for the store.
            false => (operation.ended, operation.objects.sources) = (Some(Instant::now()), vec![]),
        }
    }
}

/// A provider's source imported for a run: the machine's download while it is fetched, and no longer once it is converted and committed,
/// which is its run's own work. A file of this computer's (`input://`) is no download.
pub(crate) struct Import {
    subject: String,
    run: String,
    held: Mutex<Option<Waiting>>,
}

impl Import {
    pub(crate) fn new(source: &str, run: &str) -> Self {
        Import { subject: source.to_owned(), run: run.to_owned(), held: Mutex::default() }
    }

    /// TensorFS's import stage, and its bytes.
    pub(crate) fn moved(&self, stage: &str, done: u64, total: u64) {
        if self.subject.starts_with("input://") {
            return;
        }
        let mut held = self.held.lock().unwrap_or_else(PoisonError::into_inner);
        let (done, total) = match stage {
            "downloading" => (done, total),
            "resolving" | "reading headers" => (0, 0),
            _ => return drop(held.take()),
        };
        held.get_or_insert_with(|| wait(Kind::Download, &self.subject, &self.run).beside()).moved(stage, done, total);
    }
}

/// What another run's work here that `run` (its caller's id) may be behind is, in words: the download or install going for other
/// runs with the most left, `minimaxai/minimax-h3's download for run-1b589… to finish, 40GB left` (cl-1185). Its runs are said as
/// `run`'s own readers hear them (`others`, cl-1217); an install's package only when one of them is of their project (cl-1223), and an
/// install none of them waits on is "another project's install". None: none goes.
pub(crate) fn ahead_of(run: &str, reads: impl Fn(&str) -> crate::others::Read) -> Option<String> {
    use crate::others::{Others, Read};
    // Copied off the lock, which Status reads: `reads` asks the journal.
    let (subject, kind, runs, left) = {
        let operations = operations();
        let busiest = (operations.values())
            .filter(|operation| operation.ended.is_none() && !operation.runs.is_empty() && !operation.runs.contains_key(run))
            .max_by_key(|operation| operation.total.saturating_sub(operation.done))?;
        let runs: Vec<String> = busiest.runs.keys().cloned().collect();
        (busiest.subject.clone(), busiest.kind, runs, busiest.total.saturating_sub(busiest.done))
    };
    let others = Others::of(runs, reads);
    let left = match left {
        0 => String::new(),
        left => format!(", {} left", crate::reclaim::size(left)),
    };
    // A download is the machine's, said to every reader (cl-1205); an install is its project's.
    let what = match (kind, others.read) {
        (Kind::Download | Kind::Remove | Kind::Clear, _) | (Kind::Install, Read::Project) => format!("{subject}'s {}", kind.word()),
        (Kind::Install, Read::Id) => "an install".to_owned(),
        (Kind::Install, Read::No) => return Some(format!("another project's install to finish{left}")),
    };
    let whose = others.said("and").map(|whose| format!(" for {whose}")).unwrap_or_default();
    Some(format!("{what}{whose} to finish{left}"))
}

/// The repositories each run (by its caller's id) waits to download now.
pub(crate) fn downloading() -> std::collections::HashMap<String, Vec<String>> {
    let mut waits: std::collections::HashMap<String, Vec<String>> = std::collections::HashMap::new();
    for operation in operations().values().filter(|operation| operation.kind == Kind::Download && operation.ended.is_none()) {
        for run in operation.runs.keys() {
            waits.entry(run.clone()).or_default().push(operation.subject.clone());
        }
    }
    waits
}

/// Each repository downloading now: its bytes still to come, and of them those the machine's NFS drive holds (cl-1282).
pub(crate) fn drive_left() -> HashMap<String, (u64, u64)> {
    (operations().values().filter(|operation| operation.kind == Kind::Download && operation.ended.is_none()))
        .map(|operation| {
            let left = operation.total.saturating_sub(operation.done);
            (operation.subject.clone(), (left, operation.drive.min(left)))
        })
        .collect()
}

/// Every download and install, to every caller (cl-1205, cl-1218): what the machine does is its own. Which runs wait is their
/// caller's: each names only the runs `mine` admits, the rest counted. A project's own code installing (`private`) is listed only to
/// a caller whose runs wait on it. One that ended unlisted is listed this once.
pub(crate) fn listed(mine: impl Fn(&str) -> bool) -> Vec<v1::Operation> {
    let mut operations = operations();
    let seconds_left = operations.seconds_left();
    let listed = operations
        .iter_mut()
        .filter_map(|(id, operation)| {
            let runs: Vec<String> = operation.runs.keys().filter(|run| mine(run)).cloned().collect();
            if operation.private && runs.is_empty() {
                return None;
            }
            let unnamed = (operation.runs.len() - runs.len()) as u32;
            operation.listed = true;
            let bytes_per_s = rate(&operation.seen);
            Some(v1::Operation {
                id: crate::private_io::unscoped_key(id),
                kind: operation.kind.word().into(),
                subject: operation.subject.clone(),
                release: operation.release.clone(),
                components: operation.components.iter().cloned().collect(),
                stage: operation.stage.clone(),
                bytes_done: operation.done,
                bytes_total: operation.total,
                bytes_here: operation.here.unwrap_or(0),
                bytes_per_s,
                eta_s: seconds_left.get(id).copied(),
                started_at_unix_ms: operation.started_at_ms,
                ended_at_unix_ms: 0,
                used_ms: 0,
                lane: String::new(),
                runs,
                unnamed,
            })
        })
        .collect();
    operations.retain(|_, operation| operation.ended.is_none_or(|at| !operation.listed && at.elapsed() < UNSEEN));
    listed
}

/// Bytes a second across `seen`, once it spans a second.
fn rate(seen: &VecDeque<(Instant, u64)>) -> f64 {
    match (span(seen), seen.front(), seen.back()) {
        (secs, Some((_, first)), Some((_, last))) if secs >= 1.0 => (last - first) as f64 / secs,
        _ => 0.0,
    }
}

/// How long `seen` spans.
fn span(seen: &VecDeque<(Instant, u64)>) -> f64 {
    seen.front().zip(seen.back()).map_or(0.0, |((first, _), (last, _))| (*last - *first).as_secs_f64())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfs::fetch::{Boxed, Location, Origin};

    struct DummyOrigin;
    impl Origin for DummyOrigin {
        fn locate<'a>(&'a self, _objects: &'a [ObjectRef]) -> Boxed<'a, tensorfs::err::Result<Vec<Location>>> {
            Box::pin(async { Ok(vec![]) })
        }
    }

    /// One that waits in the line behind another says no longer than both take, and goes on saying so once the other has ended and left the
    /// list. An import, which doesn't stand in the line, says its own time.
    #[test]
    fn a_download_in_line_behind_others_takes_no_longer_than_all_of_them() {
        const MB: u64 = 1_000_000;
        let began = Instant::now();
        let at = |second| began + Duration::from_secs(second);
        let mut listed = Operations::default();
        for (id, beside) in [("first", false), ("second", false), ("import", true)] {
            listed.insert(id.into(), Operation { beside, ..Operation::new(Kind::Download, id, false) });
        }
        for second in 0..=8 {
            listed.came("first", at(second), second * 100 * MB, 900 * MB);
            listed.came("second", at(second), second, 4_000 * MB);
            listed.came("import", at(second), second * MB, 548 * MB);
            let says = listed.seconds_left();
            let line = (second >= 5).then(|| ((4_900 - 100 * second) as f64 / 100.0).ceil() as i64);
            assert_eq!(says.get("second").copied(), line, "{second}");
            assert_eq!(says.get("first").copied(), line.map(|_| 9 - second as i64), "{second}");
            assert_eq!(says.get("import").copied(), (second > 0).then_some(548 - second as i64), "{second}");
        }
        listed.remove("first");
        listed.came("second", at(9), 100 * MB, 4_000 * MB);
        assert_eq!(listed.seconds_left()["second"], 39);
        // Nothing was coming for a while: what came before says nothing of the next.
        listed.remove("second");
        listed.insert("third".into(), Operation::new(Kind::Download, "third", false));
        listed.came("third", at(60), 0, 1_000 * MB);
        listed.came("third", at(64), 40 * MB, 1_000 * MB);
        assert_eq!(listed.seconds_left().get("third"), None);
        listed.came("third", at(65), 50 * MB, 1_000 * MB);
        assert_eq!(listed.seconds_left()["third"], 95);
    }

    #[test]
    fn look_drops_absent_failed_object_and_clears_frozen_bytes() {
        let tmp = tempfile::tempdir().unwrap();
        let store = Arc::new(crate::storage::Store::shared(tmp.path().join("store")).unwrap());
        let machine = Machine::new(store, None).unwrap();
        let remote = Remote { origin: Arc::new(DummyOrigin), trust: None };
        let obj = ObjectRef::of(b"failed-activity-object");

        let waiting = wait(Kind::Download, "test/activity-drop-model", "run-activity-drop");
        waiting.objects(&machine, &remote, std::slice::from_ref(&obj));

        // Simulate an object that was observed fetching with partial progress and then failed.
        {
            let mut ops = operations();
            let op = ops.get_mut(&waiting.id).unwrap();
            let coming = op.objects.coming.get_mut(&obj.sha256).unwrap();
            coming.seen_fetching = true;
            coming.reached = 10;
            op.objects.reached = 10;
            op.done = 10;
            op.objects.looked = None;
        }

        waiting.look();

        {
            let ops = operations();
            let op = ops.get(&waiting.id).unwrap();
            assert!(!op.objects.coming.contains_key(&obj.sha256), "failed object must be dropped from coming");
            assert_eq!(op.done, 0);
            assert_eq!(op.total, 0);
        }
    }
    /// Only the last clearing is said, and only a large or a slow one; it was for nobody.
    #[test]
    fn a_clearing_is_said_once_it_is_large_or_slow() {
        let said = || finished(true).into_iter().filter(|one| one.kind == "clear").map(|one| (one.bytes_done, one.runs.len(), one.unnamed, one.used_ms)).collect::<Vec<_>>();
        cleared(99_000_000, Duration::from_millis(100));
        assert!(said().is_empty());
        cleared(300_000_000, Duration::from_millis(100));
        cleared(5_000_000, Duration::from_secs(3));
        assert_eq!(said(), [(5_000_000, 0, 0, 0)]);
        assert!(finished(false).iter().filter(|one| one.kind == "clear").all(|one| one.unnamed == 0));
    }
}
