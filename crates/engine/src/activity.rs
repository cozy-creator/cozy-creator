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
}

impl Kind {
    fn word(self) -> &'static str {
        match self {
            Kind::Download => "download",
            Kind::Install => "install",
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

static OPERATIONS: LazyLock<Mutex<BTreeMap<String, Operation>>> = LazyLock::new(Mutex::default);

fn operations() -> MutexGuard<'static, BTreeMap<String, Operation>> {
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
    let operation = listed.entry(id.clone()).or_insert_with(|| Operation {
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
    });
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
        let here: BTreeSet<&str> = unknown.into_iter().filter(|object| store.holds(object)).map(|object| object.sha256.as_str()).collect();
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
                    None if machine.store().holds(object) => Seen::Landed,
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
        (operation.done, operation.total, operation.drive) = (held.done(), held.total(), drive);
        let done = operation.done;
        sample(&mut operation.seen, now, done);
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
        sample(&mut operation.seen, Instant::now(), done);
        (operation.done, operation.total) = (done, total);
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
        held.get_or_insert_with(|| wait(Kind::Download, &self.subject, &self.run)).moved(stage, done, total);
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
        (Kind::Download, _) | (Kind::Install, Read::Project) => format!("{subject}'s {}", kind.word()),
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
            let left = operation.total.saturating_sub(operation.done);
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
                eta_s: (bytes_per_s >= 1.0 && left > 0).then(|| (left as f64 / bytes_per_s).ceil() as i64),
                started_at_unix_ms: operation.started_at_ms,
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
    let (Some((first_at, first)), Some((last_at, last))) = (seen.front(), seen.back()) else {
        return 0.0;
    };
    let secs = (*last_at - *first_at).as_secs_f64();
    if secs < 1.0 {
        return 0.0;
    }
    (last - first) as f64 / secs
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
}
