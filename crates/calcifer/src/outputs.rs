//! Output export: each output item lands at `<out_dir>/<number>-<name>[-<i>]-<identity>` with its
//! media type's extension, rewritten in place as revisions arrive; a project's run keeps it in the
//! project's `files/` too, by hash, which is the file it names from then on. A revision's bytes are read
//! from the run's machine into a `.part` beside the file (ranged and side by side when big) and
//! replace the file whole once they match the revision's digest; `.part.held` beside it keeps the
//! stretches in place, so a transfer cut off resumes with the rest; a tree output is a directory
//! replaced the same way. One exporter works per run with something to export, started by the
//! run's output events or, at startup, from the store. What stays on another machine (`OutputItem::stays`)
//! is no export's: `bring` fetches it when something needs it; a local run's lands as any output does (cl-1046). `serve` answers
//! `GET /v1/runs/{id}/outputs/{name}` from the exported file.
use std::{
    collections::{HashMap, HashSet},
    io::{Read as _, SeekFrom},
    path::{Path, PathBuf},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use axum::{
    body::Body,
    extract::{Path as Route, Query, State, rejection::QueryRejection},
    http::{HeaderMap, HeaderValue, header},
    response::Response,
};
use futures_util::StreamExt as _;
use ::api::{
    calcifer::{Event, MachineState, goes::{FILM, LATENTS}},
    error::Kind,
    ids::{Digest, RunId},
    machine as v1,
    tree,
};
use serde::Deserialize;
use sha2::{Digest as _, Sha256};
use tokio::{
    io::{AsyncSeekExt as _, AsyncWriteExt as _},
    sync::{Notify, broadcast::error::RecvError, watch},
};
use tracing::{info, warn};

use crate::{
    Calcifer, Error, Link, Pause,
    api::{self, Api, Refusal},
    lanes::{self, Ranged},
    link::LANES,
    machine_client,
    lock,
    store::{Measured, OutputRow, RunJournal, RunRow, State as RunState, StoreError},
};

/// Bytes are read in ranges of `clamp(length / (RANGES_PER_LANE * LANES), 1 MiB, RANGE)`, at
/// most `LANES` side by side on their own connections. More ranges than lanes, as an S3 client
/// cuts parts: a lane that finishes early takes the next from the queue, so no lane trails alone.
const RANGE: u64 = 8 << 20;
const RANGES_PER_LANE: usize = 4;
/// Outputs at or below this size are fetched in one shot over the already-warm HTTP/2 control
/// connection (typical 1K–4K images) instead of spinning up cold bulk-lane TLS handshakes.
const SMALL_OUTPUT_BYTES: u64 = 8 << 20;
/// Incoming network chunks are coalesced up to this size before taking a write gate and flushing.
const WRITE_BUFFER_BYTES: usize = 256 << 10;
/// Maximum time buffered bytes wait before flushing on slow links so progress stays live.
const WRITE_FLUSH_INTERVAL: Duration = Duration::from_millis(250);
/// How many whole reads of one revision may fail its digest before it is given up.
const WRONG_READS: u32 = 3;
/// An output landing this long after its run ended is said (`calcifer.diagnostics`).
const LATE_LANDING_MS: i64 = 500;

/// The exporters at work, and what they share.
#[derive(Default)]
pub(crate) struct Exports {
    /// One per run, woken by its output events.
    runs: Mutex<HashMap<RunId, Arc<Notify>>>,
    /// Where a revision extends the one before it, by run, item id and revision.
    appended: Mutex<HashMap<(RunId, String, u64), u64>>,
    /// The outputs whose saved file a later version takes the place of now: `serve` waits for these, and for no other.
    replacing: Mutex<HashSet<Key>>,
    replaced: Condvar,
    /// The bytes in place of each export in flight, by run, output and index, and its length.
    moving: Mutex<HashMap<Key, (Arc<AtomicU64>, u64)>>,
    /// Told as one of `moving` goes.
    moved: Notify,
    /// Each run's result coming here, as its record says it: the bytes in place of its exports in flight over their last seconds.
    arriving: Mutex<HashMap<RunId, (String, std::collections::VecDeque<(Instant, u64)>)>>,
    /// Each machine's bytes a second into here, as its last exports of a MiB or more came (cl-921: a run's time left counts its results).
    rates: Mutex<HashMap<String, f64>>,
    /// Each exporter's task: a lock stops it cleanly after its write batch in flight, leaving outputs owed (`cl-1374`).
    tasks: Mutex<HashMap<RunId, tokio::task::AbortHandle>>,
    /// Terminal remote runs whose artifacts Calcifer already marked saved (`POST /v1/outputs/saved`).
    /// By the id its machine knows the run by.
    purged: Mutex<std::collections::HashSet<String>>,
}

/// An output, by its run, name and index.
type Key = (RunId, String, u32);

/// As long as it lives, who reads this output's row and its file waits.
struct Replacing<'a>(&'a Exports, Key);

impl Drop for Replacing<'_> {
    fn drop(&mut self) {
        lock(&self.0.replacing).remove(&self.1);
        self.0.replaced.notify_all();
    }
}

/// Says as it goes that a machine may have changed.
struct Tells<'a>(&'a Calcifer);

impl Drop for Tells<'_> {
    fn drop(&mut self) { self.0.machine_changed(); }
}

/// An output on its way here, listed in `Exports::moving` until this goes, also when what fetches it is dropped. There's one of it at a time:
/// two would write into one `.part`.
struct Coming<'a> {
    exports: &'a Exports,
    key: Key,
    bytes: Arc<AtomicU64>,
}

impl Exports {
    /// The turn of output `key` to come here, and whether another's was waited for, which may have brought it.
    async fn coming(&self, key: Key, length: u64, bytes: Arc<AtomicU64>) -> (Coming<'_>, bool) {
        let mut waited = false;
        loop {
            // Heard from before it's looked at.
            let gone = self.moved.notified();
            tokio::pin!(gone);
            gone.as_mut().enable();
            if let std::collections::hash_map::Entry::Vacant(free) = lock(&self.moving).entry(key.clone()) {
                free.insert((bytes.clone(), length));
                return (Coming { exports: self, key, bytes }, waited);
            }
            waited = true;
            gone.await;
        }
    }
}

impl Drop for Coming<'_> {
    fn drop(&mut self) {
        let last = {
            let mut moving = lock(&self.exports.moving);
            moving.remove(&self.key);
            !moving.keys().any(|(id, ..)| *id == self.key.0)
        };
        if last { lock(&self.exports.arriving).remove(&self.key.0); }
        self.exports.moved.notify_waiters();
    }
}

impl Exports {
    fn replace(&self, key: Key) -> Replacing<'_> {
        lock(&self.replacing).insert(key.clone());
        Replacing(self, key)
    }

    /// Whether whoever serves a file can do that now, whichever it is.
    #[cfg(test)]
    pub(crate) fn serves(&self) -> bool {
        self.replacing.try_lock().is_ok_and(|replacing| replacing.is_empty())
    }

    /// `read` of `key`'s row and its file, while neither is replaced.
    pub(crate) fn settled<T>(&self, key: &Key, read: impl FnOnce() -> T) -> T {
        let replacing = lock(&self.replacing);
        let _none_begins = self.replaced.wait_while(replacing, |replacing| replacing.contains(key)).unwrap_or_else(|e| e.into_inner());
        read()
    }
}

/// What a run's results coming here are called, as its progress says them.
pub(crate) const ARRIVING: &str = "downloading the result";

/// Why an export stopped short.
#[derive(Clone, Debug)]
enum Failure {
    /// A newer revision is recorded: that one is exported instead.
    Superseded,
    /// This revision's bytes cannot be had: recorded with the item and not tried again. `code` types why, set where the loss is
    /// decided, for the run's reason (cl-1060): never read back from `why`'s words.
    Lost { code: &'static str, why: String },
    /// Tried again after a pause, or once the machine changes.
    Again(String),
    /// This computer's disk refused what was written: tried again from the first byte, and the person is told.
    Unstored(String),
    /// Read whole, and its bytes are not this revision's. Tried again [`WRONG_READS`] times in all:
    /// a link can spoil one read, not every one.
    Wrong(String),
    /// The machine's definitive refusal: final once the run has ended (no newer revision can
    /// come to read instead), tried again before.
    Refused(String),
}

impl From<StoreError> for Failure {
    fn from(e: StoreError) -> Self {
        Failure::Again(e.to_string())
    }
}

/// Whether the log leaves out the file at `path`, there or not yet.
fn private_path(path: &Path) -> bool { !path.parent().is_some_and(crate::project::vault::nameable) }

fn private_run(run: &RunRow) -> bool { !crate::project::vault::nameable(&run.out_dir) }

fn export_warning(run: &RunRow, detail: impl std::fmt::Display) {
    if private_run(run) { warn!(run = %run.id, "private output transfer waits; open its project for details"); }
    else { warn!(run = %run.id, "{detail}"); }
}

impl Calcifer {
    pub(super) fn retire_exports(&self, ids:&std::collections::HashSet<String>) {
        lock(&self.exports.appended).retain(|(id,..),_|!ids.contains(id.as_str()));
        lock(&self.exports.arriving).retain(|id,_|!ids.contains(id.as_str()));
        lock(&self.exports.runs).retain(|id,wake| { if ids.contains(id.as_str()) { wake.notify_waiters(); false } else { true } });
        lock(&self.exports.tasks).retain(|id, task| { if ids.contains(id.as_str()) { task.abort(); false } else { true } });
        lock(&self.exports.purged).retain(|id| !ids.contains(crate::store::calcifer_id(id)));
    }

    /// Starts an exporter for each run that owes one, then for each run whose outputs change.
    pub(crate) fn export_outputs(self: &Arc<Self>) -> Result<(), Error> {
        let mut events = self.subscribe();
        for (id, _) in self.each_store(|store| store.exports_owed())?.into_iter().flatten().collect::<Vec<_>>() {
            self.export(&id);
        }
        let me = Arc::downgrade(self);
        self.spawn_task(async move {
            loop {
                let received = events.recv().await;
                let Some(me) = me.upgrade() else { return };
                match received {
                    Ok((
                        id,
                        Event::OutputDelta {
                            item_id,
                            rev,
                            appended_from: Some(from),
                            ..
                        },
                    )) => {
                        lock(&me.exports.appended).insert((id.clone(), item_id, rev), from);
                        me.export(&id);
                    }
                    Ok((
                        id,
                        Event::OutputAdded { .. }
                        | Event::OutputDelta { .. }
                        | Event::OutputDone { .. },
                    )) => me.export(&id),
                    // Untyped bytes were waiting for this: they stay on the machine (the driver noted it), or are all that came.
                    Ok((id, event)) if event.is_terminal() => me.export(&id),
                    Ok(_) => {}
                    Err(RecvError::Lagged(_)) => match me.each_store(|store| store.exports_owed()).map(|lists| lists.into_iter().flatten().collect::<Vec<_>>()) {
                        Ok(owed) => owed.iter().for_each(|(id, _)| me.export(id)),
                        Err(e) => warn!("{e}"),
                    },
                    Err(RecvError::Closed) => return,
                }
            }
        });
        Ok(())
    }

    /// A task of Calcifer's that ends with it (`close`).
    pub(crate) fn spawn_task(&self, task: impl Future<Output = ()> + Send + 'static) {
        let mut tasks = lock(&self.tasks);
        // Asked under the lock `close` aborts under: one closed spawns nothing a close wouldn't end.
        if self.closed() { return; }
        while tasks.try_join_next().is_some() {}
        tasks.spawn(task);
    }

    /// Stops these runs' exporters cleanly (`cl-1374` §6): each stops without deleting `.part`/`.held`
    /// or failing any run, leaving outputs owed to resume at the next unlock.
    pub(crate) fn end_exports_of(&self, ids: &[RunId]) {
        self.retire_exports(&ids.iter().map(|id| id.to_string()).collect());
    }

    /// Whether the run's exporter goes on.
    pub(super) fn exporting(&self, id: &RunId) -> bool {
        lock(&self.exports.runs).contains_key(id)
    }

    /// Starts the run's exporter, or wakes it.
    pub(super) fn export(self: &Arc<Self>, id: &RunId) {
        let wake = {
            let mut runs = lock(&self.exports.runs);
            if let Some(wake) = runs.get(id) {
                wake.notify_one();
                return;
            }
            let wake = Arc::new(Notify::new());
            runs.insert(id.clone(), wake.clone());
            wake
        };
        let (me, run) = (self.clone(), id.clone());
        let mut tasks = lock(&self.tasks);
        // Closed (asked under the lock `close` aborts under, #3456): no exporter, and its entries go, so none holds a vault as work.
        if self.closed() {
            drop(tasks);
            lock(&self.exports.runs).remove(id);
            return;
        }
        while tasks.try_join_next().is_some() {}
        let task = tasks.spawn(async move { me.export_run(&run, &wake).await });
        lock(&self.exports.tasks).insert(id.clone(), task);
    }

    /// A project's run that ended: what stays on its machine, in the project's lock with who holds it. `project_busy` when a lock
    /// had the project's turn: its driver waits it out and notes it again (`hand_on`).
    pub(super) fn note_stays(&self, id: &RunId) -> Result<(), StoreError> {
        let Some(row) = self.with_run_store(id.as_str(), |store| store.run(id.as_str()))? else { return Ok(()) };
        let (Some(project), Some(machine)) = (crate::project::of_landing(&row.out_dir), &row.machine) else { return Ok(()) };
        let Ok(run) = self.record(&row) else { return Ok(()) };
        for item in run.output.iter().filter(|item| item.stays && item.path.is_none()) {
            let Some(sha256) = &item.sha256 else { continue };
            let name = file_name(run.number, &item.name, item.index, &item.media_type);
            if let Err(why) = crate::project::stays(project, &sha256.to_string(), machine, item.length, &name) {
                export_warning(&row, format_args!("output {} not in its project lock: {why}", item.name));
            }
        }
        Ok(())
    }

    fn making_scoped(&self, digest: &str, machine: &str) -> crate::store::Result<Option<(RunRow, OutputRow)>> {
        match crate::private_io::current() {
            Some(scope) => self.project_store(&scope.storage.project_id)?.making(digest, machine),
            None => self.maintenance_store().making(digest, machine),
        }
    }

    /// How much of what stays on `machine`, or is on its way from it, has come in the try that goes now. 0: none goes.
    pub(crate) fn come(&self, digest: &str, machine: &str) -> u64 {
        let Ok(Some((run, item))) = self.making_scoped(digest, machine) else { return 0 };
        lock(&self.exports.moving).get(&(run.id, item.name, item.index)).map_or(0, |(bytes, _)| bytes.load(Ordering::Relaxed))
    }

    /// Whether `machine` still has what stays on it, a byte of it read as `bring` reads it, or it's on its way here. Only its saying
    /// it holds that no more is a no: one out of reach may have it yet.
    pub(crate) async fn still_holds(&self, digest: &str, machine: &str) -> bool {
        let (run, item) = match self.making_scoped(digest, machine) {
            Ok(Some(made)) => made,
            Ok(None) => return false,
            // Not known now: whoever fetches it hears why.
            Err(_) => return true,
        };
        // Its export going: `bring` waits for it, so a reader bound now has it (cl-815).
        let owed = self.row_store(&run).and_then(|store|store.outputs_to_export(run.id.as_str())).unwrap_or_default();
        if owed.iter().any(|owed| owed.name == item.name && owed.index == item.index) {
            return true;
        }
        if run.machine.as_deref() == Some("local")
            && let Some(machines) = self.machines()
            && machines.local_up().await.is_err()
        {
            return true;
        }
        let link = match self.reach(&run, &mut None).await {
            Ok(link) => link,
            Err(Failure::Lost { .. }) => return false,
            Err(_) => return true,
        };
        let target = machine_client::OutputAt { run: run.sent_id(), output: item.name.clone(), index: item.index, member: String::new() };
        !matches!(link.read_output(0, false, &target, (0, 1), item.rev).await, Err(machine_client::Error::Refused { status: 404, .. }))
    }

    /// What stays on `machine` brought here now, because something needs it, as an export brings an output: its project's `files/`
    /// holds it after. A machine out of reach is tried again; Err says why it can't be had. A lock ends it wherever it is, its waits too: what
    /// has come stays as its `.part`.
    pub(crate) async fn bring(&self, digest: &str, machine: &str) -> Result<(), String> {
        let made = self.making_scoped(digest, machine).map_err(|e| e.to_string())?;
        let Some((run, item)) = made else {
            return Err(format!("Cozy doesn't know which run on {machine} made it"));
        };
        let Some(owner) = self.row_owner(&run).map_err(|e| e.to_string())? else { return self.brought(&run, &item).await };
        let brought = tokio::select! {
            brought = self.brought(&run, &item) => brought,
            () = owner.closes() => Err("its project was closed".into()),
        };
        // A lock that found its `.part` open tries again.
        crate::project::vault::work_ended(owner.root());
        brought
    }

    async fn brought(&self, run: &RunRow, item: &OutputRow) -> Result<(), String> {
        // On its way here already: that export's landing, and no second read of it.
        let mut events = self.subscribe();
        let mut exporting = false;
        while (self.row_store(run).and_then(|store|store.outputs_to_export(run.id.as_str())).map_err(|e| e.to_string())?.iter()).any(|owed| owed.name == item.name && owed.index == item.index) {
            exporting = true;
            Calcifer::moved(&mut events, &run.id).await;
        }
        if exporting {
            let now = self.row_store(run).and_then(|store|store.output(run.id.as_str(), &item.name, item.index)).map_err(|e| e.to_string())?;
            return match now.and_then(|now| now.export_error) {
                Some(why) => Err(why),
                None => Ok(()),
            };
        }
        if run.machine.as_deref() == Some("local")
            && let Some(machines) = self.machines()
        {
            machines.local_up().await.map_err(|e| e.into_message())?;
        }
        let mut backoff = tensorfs::fetch::Backoff::background();
        let (came, mut most) = (Arc::new(AtomicU64::new(0)), 0);
        loop {
            let mut changed = None;
            let done = match self.reach(run, &mut changed).await {
                Ok(link) => self.export_item(run, item, &link, changed, came.clone()).await,
                Err(failure) => Err(failure),
            };
            let why = match done {
                Ok(()) => return Ok(()),
                Err(Failure::Superseded) => return Err("a newer version of it was saved".into()),
                Err(Failure::Lost { why: message, .. } | Failure::Refused(message)) => return Err(message),
                Err(Failure::Again(message) | Failure::Unstored(message) | Failure::Wrong(message)) => message,
            };
            // However slow and broken the way is, it goes on as long as some of the file comes.
            let now = came.load(Ordering::Relaxed);
            let Some((wait, said)) = backoff.again(&why, now > most, None) else { return Err(why) };
            most = most.max(now);
            if !private_run(run) { info!(run = %run.id, output = %item.name, "bringing it here: {said}"); }
            tokio::time::sleep(wait).await;
        }
    }

    /// What finished run `id` of `owner`'s project made and its computer kept comes here now, each output tried once and none that's `lost`.
    /// Whether any came, and whether another try can bring more.
    pub(crate) async fn fetch_kept(&self, owner: &crate::project::RunOwner, id: &str, lost: &Mutex<crate::elsewhere::Lost>) -> (bool, bool) {
        let read = owner.store().and_then(|store| Ok(store.run(id)?.zip(Some(store.outputs_kept_there(id)?))));
        let Ok(Some((run, items))) = read else { return (false, false) };
        let (mut came, mut more) = (false, false);
        for item in items {
            let key = (id.to_owned(), item.name.clone(), item.index);
            if lock(lost).contains(&key) { continue; }
            let fetched = async { self.export_item(&run, &item, &self.reach(&run, &mut None).await?, None, Arc::default()).await };
            match fetched.await {
                Ok(()) => came = true,
                Err(Failure::Lost { .. } | Failure::Refused(_) | Failure::Wrong(_)) => { lock(lost).insert(key); }
                Err(_) => more = true,
            }
        }
        (came, more)
    }

    /// Exports the run's outputs, each at its newest revision, until none is left: up to `LANES`
    /// items side by side, so a run's many small outputs cost one round trip together, not one
    /// each. Paces retries while nothing moves; never gives up without recording why.
    async fn export_run(&self, id: &RunId, wake: &Notify) {
        let mut pause = Pause::default();
        let mut wrong: HashMap<(String, u32, u64), u32> = HashMap::new();
        loop {
            if self.waits_for_folder(id) { return self.export_ends(id, wake); }
            let (run, items) = match self.next_exports(id) {
                Ok(Some(next)) => next,
                Ok(None) => {
                    if let Err(e) = self.only_its_film(id) { warn!("a film that's no part of its run stays in its project: {e}"); }
                    self.mark_remote_outputs_saved(id);
                    return self.release_run(id);
                }
                Err(StoreError::Locked(code)) if code!="project_busy" => return,
                Err(e) => {
                    warn!(run = %id, "{e}");
                    pause.wait(wake, None).await;
                    continue;
                }
            };
            // A job of Calcifer's lands nothing on this computer (cl-1028): what it made stays where it went (a checkpoint, the Hub).
            // Auto-mark its remote outputs saved so `cozy machine end` never hangs waiting for internal/ephemeral runs (`cl-1374`).
            if run.project_root.is_none() {
                self.mark_ephemeral_outputs_saved(&run, &items);
                for item in &items {
                    let _ = self.with_run_store(id.as_str(), |store| store.export_failed(id.as_str(), &item.name, item.index, item.rev, "a job lands nothing here"));
                }
                continue;
            }
            // Outputs left on this computer's machine after it exited idle: it starts for them.
            if run.machine.as_deref() == Some("local")
                && let Some(machines) = self.machines()
                && let Err(e) = machines.local_up().await
            {
                export_warning(&run, format_args!("exporting outputs: {}", e.message));
                pause.wait(wake, None).await;
                continue;
            }
            let mut changed = None;
            let reaching = Instant::now();
            let reached = self.reach(&run, &mut changed).await;
            if reaching.elapsed() > std::time::Duration::from_millis(200) {
                warn!(run = %id, "its machine took {} ms to reach for its outputs", reaching.elapsed().as_millis());
            }
            let exported = match reached {
                Ok(link) => {
                    let exports = (items.iter())
                        .map(|item| self.export_item(&run, item, &link, changed.clone(), Arc::default()));
                    futures_util::future::join_all(exports).await
                }
                Err(failure) => items.iter().map(|_| Err(failure.clone())).collect(),
            };
            let mut again = false;
            for (item, exported) in items.iter().zip(exported) {
                let (name, index, rev) = (&item.name, item.index, item.rev);
                let exported = match exported {
                    // Queued with something to come: a go of several that has ended there.
                    Err(Failure::Refused(message)) if matches!(run.state, RunState::Settled | RunState::Queued) => {
                        let machine = run.machine.as_deref().unwrap_or("the machine");
                        Err(Failure::Lost { code: "output_refused", why: format!("{machine} refused to send it ({message})") })
                    }
                    Err(Failure::Wrong(message)) => {
                        let reads = wrong.entry((name.clone(), index, rev)).or_default();
                        *reads += 1;
                        match *reads >= WRONG_READS {
                            true => Err(Failure::Lost { code: "output_unreadable", why: format!("Cozy tried {reads} times but never got the whole file: {message}") }),
                            false => Err(Failure::Again(message)),
                        }
                    }
                    exported => exported,
                };
                match exported {
                    Ok(()) | Err(Failure::Superseded) => {}
                    Err(Failure::Lost { code, why: reason }) => {
                        export_warning(&run, format_args!("output {name} revision {rev} not exported: {reason}"));
                        if let Ok(out_dir) = crate::project::vault::resolve_path(&run.out_dir) {
                            let dest = out_dir.join(file_name(run.number, called(name), index, &item.media_type));
                            remove(&suffixed(&dest, ".part"));
                            remove(&suffixed(&dest, HELD));
                            remove(&suffixed(&dest, LINKED));
                            remove(&suffixed(&dest, ".manifest.part"));
                        }
                        match self.with_run_store(id.as_str(), |store| store.export_failed(id.as_str(), name, index, rev, &reason)) {
                            Ok(events) => self.publish(id, events),
                            Err(e) => {
                                warn!(run = %id, "{e}");
                                again = true;
                            }
                        }
                        // What a go of several made and lost costs that go, or nothing: `went_home` says so.
                        if [FILM, LATENTS].contains(&name.as_str()) { continue }
                        // Its run never reads completed with an output that isn't saved (cl-1060), typed by why.
                        let lost = ::api::calcifer::Reason { code: code.into(), message: format!("output {name} wasn't saved: {reason}"), ..Default::default() };
                        if let Ok(events) = self.with_run_store(id.as_str(), |store| store.outputs_not_saved(id.as_str(), &lost)) { self.publish(id, events); }
                    }
                    Err(Failure::Unstored(why)) => {
                        let message = format!("This computer's disk refused output {name}: {why}. Cozy fetches it again until it's saved.");
                        export_warning(&run, &message);
                        if !run.warnings.iter().any(|said| said.message == message) {
                            let said = ::api::calcifer::Warning { code: crate::slow::UNSTORED.into(), message };
                            if let Ok(events) = self.with_run_store(id.as_str(), |store| store.warned(id.as_str(), &said)) { self.publish(id, events); }
                        }
                        again = true;
                    }
                    Err(Failure::Again(message) | Failure::Refused(message) | Failure::Wrong(message)) => {
                        export_warning(&run, format_args!("output {name} revision {rev} waits: {message}"));
                        again = true;
                    }
                }
            }
            let closing = (run.machine.as_deref()).is_some_and(|m| self.closing(m).is_some());
            match again {
                // Its machine is ending: tried again once it ends.
                true if closing => tokio::select! {
                    () = machine_changed(&mut changed) => {}
                    () = wake.notified() => {}
                },
                true => pause.wait(wake, changed.as_mut()).await,
                false => pause.reset(),
            }
        }
    }

    /// The run's exporter that `wake` wakes ends: the next `export` starts another. Not the one that took its place.
    fn export_ends(&self, id: &RunId, wake: &Notify) {
        let mut runs = lock(&self.exports.runs);
        if !runs.get(id).is_some_and(|its| std::ptr::eq(Arc::as_ptr(its), wake)) { return; }
        runs.remove(id);
        lock(&self.exports.tasks).remove(id);
    }

    /// The run and its first `LANES` outputs to export; none ends the exporter, under the lock
    /// `export` takes, so an event after this starts another.
    fn next_exports(&self, id: &RunId) -> Result<Option<(RunRow, Vec<OutputRow>)>, StoreError> {
        // Its journal's read first, waited for in order, then the lock: none is held across a wait on the gate, which a transition
        // that takes this lock (`retire_exports`) would wait on in a circle (xs-215).
        let store = self.run_store(id.as_str());
        let mut runs = lock(&self.exports.runs);
        let next = store.and_then(|store| match store.run(id.as_str())? {
            Some(run) => {
                let mut items = store.outputs_to_export(id.as_str())?;
                items.truncate(LANES);
                Ok(Some((run, items)).filter(|(_, items)| !items.is_empty()))
            }
            None => Ok(None),
        });
        match &next {
            Ok(None) => {
                runs.remove(id);
                lock(&self.exports.appended).retain(|(run, ..), _| run != id);
                lock(&self.exports.tasks).remove(id);
            }
            // Its project closed: the exporter ends, and the project's next opening starts another.
            Err(StoreError::Locked(code)) if code != "project_busy" => {
                warn!("an exporter ends with its outputs owed: {code}");
                drop(runs.remove(id));
                lock(&self.exports.tasks).remove(id);
            }
            _ => {}
        }
        next
    }

    /// Of a run of several goes that has ended, and of which nothing comes any more, its project has the film that its record has, and no other:
    /// none that landed just as the run ended without it, nor an earlier one that was still to go when this computer went down.
    fn only_its_film(&self, id: &RunId) -> Result<(), Error> {
        let Some(row) = self.with_run_store(id.as_str(), |store| store.run(id.as_str()))?.filter(|row| row.state == RunState::Settled) else { return Ok(()) };
        let (Some(project), Some(goes)) = (crate::project::of_landing(&row.out_dir), self.prompt(&row)?.goes) else { return Ok(()) };
        let film = self.with_run_store(id.as_str(), |store| store.output(id.as_str(), "video", 0))?.map(|film| film.digest);
        let earlier = goes.made.into_iter().map(|made| made.film.digest).collect();
        tokio::task::block_in_place(|| crate::project::only_film(project, id, film.as_deref(), earlier)).map_err(Error::Refused)
    }

    /// On non-local machines, marks a settled run's durably exported outputs as saved
    /// (`POST /v1/outputs/saved`) once all non-`stays` outputs have landed locally with verified
    /// digests. Outputs, inputs, prompts, and run records stay encrypted on the worker until the
    /// rental ends (or explicit deletion), and disk pressure may only evict saved outputs, never
    /// unsaved ones (cl-1357; Owner decision 2026-12-16).
    fn mark_remote_outputs_saved(&self, id: &RunId) {
        let Ok(Some(row)) = self.with_run_store(id.as_str(), |store| store.run(id.as_str())) else {
            return;
        };
        if row.state != RunState::Settled {
            return;
        }
        let Ok(record) = self.record(&row) else {
            return;
        };
        let marks = saved_marks(&row, record);
        self.mark_saved(row, marks);
    }

    /// Tells the machine of `row` that `marks`, of its attempt now, are saved here: once for each attempt.
    pub(super) fn mark_saved(&self, row: RunRow, marks: Vec<v1::SavedOutputMark>) {
        let Some(machine_name) = row.machine.as_deref().filter(|name| *name != "local" && !marks.is_empty()) else {
            return;
        };
        let Ok((machine, Some(link), _, _)) = self.machine(machine_name) else {
            return;
        };
        if machine.state == MachineState::Ended {
            return;
        }
        {
            let mut marked = lock(&self.exports.purged);
            if marked.len() > 4096 {
                marked.clear();
            }
            if !marked.insert(row.sent_id().as_str().to_owned()) {
                return;
            }
        }
        let owner = self
            .row_owner(&row)
            .ok()
            .flatten()
            .map(|owner| owner.located());
        let machine_owned = machine_name.to_owned();
        let req = v1::SavedOutputsRequest { outputs: marks };
        self.spawn_task(async move {
            let scoped_link = match owner {
                Some(project) => {
                    match crate::private_io::existing_run_link(&project, &machine_owned, &link).await {
                        Ok(scoped) => scoped,
                        Err(error) => {
                            export_warning(&row, format_args!("marking remote outputs saved skipped: {}", error.message));
                            return;
                        }
                    }
                }
                None => link,
            };
            if let Err(error) = scoped_link.mark_outputs_saved(&req).await {
                export_warning(&row, format_args!("marking remote outputs saved failed: {error}"));
            }
        });
    }

    /// Purges a settled local run's duplicate rows and scratch from the in-process engine's
    /// `executions.sqlite3` once all outputs have landed locally (`cl-1331`). Skips remote
    /// machines (which keep encrypted vault outputs per `cl-1357`).
    pub(crate) fn purge_local_settled_run(&self, row: &RunRow, project: Option<crate::project::Located>) {
        if row.state != RunState::Settled || row.machine.as_deref() != Some("local") {
            return;
        }
        let Ok((machine, Some(link), _, _)) = self.machine("local") else {
            return;
        };
        if machine.state == MachineState::Ended {
            return;
        }
        {
            let mut purged = lock(&self.exports.purged);
            if purged.len() > 4096 {
                purged.clear();
            }
            if !purged.insert(row.sent_id().as_str().to_owned()) {
                return;
            }
        }
        let sent_id = row.sent_id();
        self.spawn_task(async move {
            let scoped_link = match project {
                Some(project) => {
                    match crate::private_io::existing_run_link(&project, "local", &link).await {
                        Ok(l) => l,
                        Err(_) => return,
                    }
                }
                None => link,
            };
            let _ = scoped_link.purge_artifacts(&sent_id).await;
        });
    }

    /// Auto-marks remote outputs of internal/ephemeral Calcifer runs (`project_root.is_none()`,
    /// VLM, prompt rewrites, router, inline reads) as saved on their machine so `cozy machine end`
    /// never hangs forever waiting for them (`cl-1374` §5).
    fn mark_ephemeral_outputs_saved(&self, row: &RunRow, items: &[OutputRow]) {
        let Some(machine_name) = row.machine.as_deref() else {
            return;
        };
        if machine_name == "local" {
            return;
        }
        let sent_id = row.sent_id().as_str().to_owned();
        let marks: Vec<v1::SavedOutputMark> = items
            .iter()
            .filter(|item| !item.digest.is_empty())
            .map(|item| v1::SavedOutputMark {
                digest: item.digest.clone(),
                run_id: sent_id.clone(),
                output: item.name.clone(),
            })
            .collect();
        if marks.is_empty() {
            return;
        }
        let Ok((machine, Some(link), _, _)) = self.machine(machine_name) else {
            return;
        };
        if machine.state == MachineState::Ended {
            return;
        }
        let req = v1::SavedOutputsRequest { outputs: marks };
        let row = row.clone();
        self.spawn_task(async move {
            if let Err(error) = link.mark_outputs_saved(&req).await {
                export_warning(&row, format_args!("marking ephemeral outputs saved failed: {error}"));
            }
        });
    }

    /// The run's machine's connection, whose bulk lanes read; `changed` is told when the
    /// machine changes.
    async fn reach(
        &self,
        run: &RunRow,
        changed: &mut Option<watch::Receiver<()>>,
    ) -> Result<Link, Failure> {
        let Some(name) = &run.machine else {
            return Err(Failure::Lost { code: "machine_unreached", why: "the run never reached a machine".into() });
        };
        let (machine, link, watch, _) = self.machine(name).map_err(Failure::Again)?;
        *changed = Some(watch);
        if machine.state == MachineState::Ended {
            let reason = machine.reason.as_deref().unwrap_or("no reason given");
            return Err(Failure::Lost { code: "machine_ended", why: format!("{name} ended ({reason})") });
        }
        let link = link.ok_or_else(|| Failure::Again(format!("waiting for {name} to start up")))?;
        let owner=self.row_owner(run).map_err(|_|Failure::Again("the project isn't open right now".into()))?;
        if let Some(owner)=owner {
            if run.owner!=owner.project_id() { return Err(Failure::Refused("it was copied from another project's history".into())); }
            // Not proven yet (a new view after an unlock, a machine restarting, its namespace sealed by a lock): asked again,
            // proven afresh, never a loss (cl-1060).
            return crate::private_io::existing_run_link(&owner.located(),name,&link).await.map_err(|error|Failure::Again(error.into_code()));
        }
        Ok(link)
    }

    /// Makes the item's file (a directory for a tree) this revision's bytes. A newer revision
    /// stops it; so does its machine's end (`changed` tells of it), which loses it. `came`: how much of it is here.
    async fn export_item(
        &self,
        run: &RunRow,
        item: &OutputRow,
        link: &Link,
        mut changed: Option<watch::Receiver<()>>,
        came: Arc<AtomicU64>,
    ) -> Result<(), Failure> {
        // Let go after `coming`, however this ends: its row in the machine's queue (`results_from`) is gone then, which a view that found it hears.
        let tells = run.machine.as_deref().is_some_and(|on| !on.eq_ignore_ascii_case("local")).then(|| Tells(self));
        let (coming, waited) = self.exports.coming((run.id.clone(), item.name.clone(), item.index), item.length, came).await;
        if waited && crate::project::of_landing(&run.out_dir).is_some_and(|project| crate::project::has_file(project, &item.digest)) { return Ok(()); }
        let mut events = self.subscribe();
        let superseded = || -> Result<bool, Failure> {
            let now = self.row_store(&run).and_then(|store|store.output(run.id.as_str(), &item.name, item.index))?;
            Ok(now.is_none_or(|now| now.rev != item.rev))
        };
        if superseded()? {
            return Err(Failure::Superseded);
        }
        let began = Instant::now();
        if !private_run(run) { info!(run = %run.id, output = %item.name, index = item.index, rev = item.rev,
            bytes = item.length, phase = "output_export", state = "begin"); }
        let name = file_name(run.number, called(&item.name), item.index, &item.media_type);
        // Its project, whose read each write batch holds (cl-1060): a lock and a write never interleave.
        let gate = self.row_owner(run).map_err(|_| Failure::Again("the project isn't open right now".into()))?;
        let resolved = |path: &Path| crate::project::vault::resolve_path(path).map_err(|error| Failure::Again(error.into_message()));
        let (root, out_dir) = (run.project_root.as_deref().map(resolved).transpose()?, resolved(&run.out_dir)?);
        let dest = out_dir.join(name);
        // Read by the id its machine knows this attempt by: a run sent again (moved, retried) is `<id>~<attempt>` there (cl-1116).
        let target = machine_client::OutputAt {
            run: run.sent_id(),
            // What a go of a run of several left to go on from is its latents there.
            output: if item.name == LATENTS { "latents".into() } else { called(&item.name).to_owned() },
            index: if item.name == LATENTS { 0 } else { item.index },
            member: String::new(),
        };
        let moved = coming.bytes.clone();
        let there = || self.still_there(run.id.as_str()).map_err(|_| Failure::Again("its project's folder was moved".into()));
        let work = async {
            there()?;
            blocking({
                let (root, out_dir) = (root, out_dir.clone());
                // A project's folder that has gone meanwhile (moved, deleted) stays gone.
                move || match root.filter(|root| out_dir.starts_with(root)) {
                    Some(root) if root == out_dir => Ok(()),
                    Some(root) => platform::durable::create_dir_below(&root, &out_dir),
                    None => std::fs::create_dir_all(&out_dir),
                }
            })
            .await
            .map_err(|e| Failure::Again(format!("couldn't create {}: {e}", out_dir.display())))?;
            let staged = if item.media_type == tree::MEDIA {
                match fetch_tree(link, &target, item, &dest, &moved, &gate).await {
                    Ok(staged) => staged,
                    Err(Failure::Lost { code: "output_gone", why })
                        if run.machine.as_deref() == Some("local") =>
                    {
                        match resume_tree_from_vault_objects(&gate, item, &dest, &moved).await? {
                            Some(staged) => staged,
                            None => return Err(Failure::Lost { code: "output_gone", why }),
                        }
                    }
                    Err(err) => return Err(err),
                }
            } else {
                let appended = (run.id.clone(), item_id(run.number, item), item.rev);
                let appended = lock(&self.exports.appended).get(&appended).copied();
                // `files/` is read-only and named by its bytes, as the store is: one file serves both. A folder a person named gets its own.
                let fetched = match crate::project::of_landing(&run.out_dir) {
                    Some(_) => link_file(link, &target, item, &dest, &moved, &gate).await?,
                    None => None,
                };
                let fetched = match fetched {
                    Some(staged) => Ok(staged),
                    None => fetch_file(link, &target, item, &dest, appended, &moved, &gate).await,
                };
                match fetched {
                    Ok(staged) => staged,
                    Err(Failure::Lost { code: "output_gone", why })
                        if run.machine.as_deref() == Some("local") =>
                    {
                        match resume_file_from_vault_objects(&gate, item, &dest, appended, &moved).await? {
                            Some(staged) => staged,
                            None => return Err(Failure::Lost { code: "output_gone", why }),
                        }
                    }
                    Err(err) => return Err(err),
                }
            };
            let measured = self.measured(item, &staged).await;
            let _batch = batch(&gate).await.map_err(Failure::Again)?;
            // It waits on its project's turn and the store's commit: off the async workers, which answer the page.
            tokio::task::block_in_place(|| {
                there()?;
                // The file it takes the place of is all there is of a run that ended without this one.
                if superseded()? { return Err(Failure::Superseded); }
                self.land(run, item, &staged, &dest, measured.as_ref())
            })?;
            // What a copy cut off earlier left, when this one was linked.
            remove(&suffixed(&dest, ".part"));
            remove(&suffixed(&dest, HELD));
            // A rename between two names of one file leaves both.
            remove(&suffixed(&dest, LINKED));
            Ok(())
        };
        tokio::pin!(work);
        // Its bytes as they come, each second: the run's record says them, and its followers hear them.
        let mut ticks = tokio::time::interval(std::time::Duration::from_secs(1));
        let done = loop {
            let told = tokio::select! {
                done = &mut work => break done,
                _ = ticks.tick() => {
                    // Once it ended: while it goes, its own work is what it says.
                    let ended = matches!(self.row_store(run).and_then(|store|store.run(run.id.as_str())), Ok(Some(now)) if now.state == crate::store::State::Settled);
                    if ended && let Some(progress) = self.arriving(&run.id) {
                        let _ = self.events.send((run.id.clone(), Event::Arriving { progress }));
                        self.machine_changed();
                    }
                    continue;
                }
                told = events.recv() => told,
                () = machine_changed(&mut changed) => {
                    if let Some(name) = &run.machine
                        && let Ok(Some(machine)) = self.store.machine(name)
                        && machine.state == MachineState::Ended
                    {
                        let reason = machine.reason.as_deref().unwrap_or("no reason given");
                        break Err(Failure::Lost { code: "machine_ended", why: format!("{name} ended ({reason})") });
                    }
                    continue;
                }
            };
            let newer = match told {
                Ok((id, event)) => {
                    id == run.id
                        && matches!(
                            event,
                            Event::OutputAdded { .. }
                                | Event::OutputDelta { .. }
                                | Event::OutputDone { .. }
                                | Event::Queued { .. }
                        )
                }
                Err(RecvError::Lagged(_)) => true,
                Err(RecvError::Closed) => break (&mut work).await,
            };
            match newer.then(superseded) {
                Some(Ok(true)) => break Err(Failure::Superseded),
                Some(Err(e)) => break Err(e),
                _ => {}
            }
        };
        drop(coming);
        drop(tells);
        if done.is_ok()
            && let Some(machine) = &run.machine
        {
            let (bytes, seconds) = (moved.load(Ordering::Relaxed) as f64, began.elapsed().as_secs_f64());
            if bytes >= (1u64 << 20) as f64 && seconds > 0.0 {
                let mut rates = lock(&self.exports.rates);
                let rate = rates.entry(machine.clone()).or_insert(bytes / seconds);
                *rate = 0.5 * *rate + 0.5 * bytes / seconds;
            }
        }
        if !private_run(run) { info!(run = %run.id, output = %item.name, index = item.index, rev = item.rev,
            bytes = moved.load(Ordering::Relaxed), phase = "output_export", state = "end",
            ok = done.is_ok(), elapsed_ms = began.elapsed().as_secs_f64() * 1000.0); }
        // A take is listed as its run ends and is here once this lands: one that lands late is said, with where its time went.
        let settled = self.row_store(run).and_then(|store| store.run(run.id.as_str())).ok().flatten().and_then(|now| now.settled_at_ms);
        let export_ms = began.elapsed().as_millis() as i64;
        if done.is_ok() && !private_run(run) && let Some(settled) = settled && crate::store::now_ms() - settled > LATE_LANDING_MS {
            warn!(run = %run.id, "landed {} ms after its run ended: its export began {} ms after, and took {export_ms} ms",
                crate::store::now_ms() - settled, crate::store::now_ms() - export_ms - settled);
        }
        done
    }

    /// `machine`'s bytes a second into here, as its last exports came; none before one of a MiB or more.
    pub(crate) fn export_rate(&self, machine: &str) -> Option<f64> {
        lock(&self.exports.rates).get(machine).copied()
    }

    /// Run `id`'s results coming here, as progress: their bytes in place of all of them, at what rate, and the time that leaves. None
    /// while none comes.
    pub(crate) fn arriving(&self, id: &RunId) -> Option<::api::calcifer::Progress> {
        let (done, total) = lock(&self.exports.moving)
            .iter()
            .filter(|((run, ..), _)| run == id)
            .fold((0, 0), |(done, total), (_, (moved, length))| (done + moved.load(Ordering::Relaxed), total + length));
        if total == 0 {
            return None;
        }
        let rate = crate::rate(lock(&self.exports.arriving).entry(id.clone()).or_default(), ARRIVING, done, Instant::now());
        let eta_s = rate.filter(|rate| *rate >= 1.0).map(|rate| (total.saturating_sub(done) as f64 / rate).ceil() as i64);
        Some(::api::calcifer::Progress {
            stage: ARRIVING.into(),
            bytes_done: done,
            bytes_total: total,
            bytes_per_s: rate,
            done_fraction: Some(if done < total {
                (done as f64 / total as f64).min(0.99)
            } else {
                1.0
            }),
            eta_s,
            at_ms: crate::store::now_ms(),
            ..Default::default()
        })
    }

    /// The runs that have ended on `machine`, not this computer's own, and whose results are on their way here, with how far those are.
    pub(crate) fn results_from(&self, machine: &str) -> Vec<(RunRow, ::api::calcifer::Progress)> {
        if machine.eq_ignore_ascii_case("local") {
            return vec![];
        }
        let runs: std::collections::HashSet<RunId> = lock(&self.exports.moving).keys().map(|(id, ..)| id.clone()).collect();
        let mut coming: Vec<_> = (runs.into_iter())
            .filter_map(|id| self.run_store_by(id.as_str(), crate::project::RunOwner::try_store).and_then(|store| store.run(id.as_str())).ok().flatten())
            .filter(|run| run.state == crate::store::State::Settled && run.machine.as_deref().is_some_and(|on| self.machine_name_now(on) == machine))
            .filter_map(|run| self.arriving(&run.id).map(|progress| (run, progress)))
            .collect();
        coming.sort_by_key(|(run, _)| run.settled_at_ms);
        coming
    }

    /// What's measured of a revision about to land, a picture, video or sound, once, as its project measures its files: the run's record
    /// and its project both say it from the moment it lands. Nothing with no ffprobe here, or of what it doesn't read.
    async fn measured(&self, item: &OutputRow, staged: &Path) -> Option<crate::project::Facts> {
        let machines = self.machines()?;
        let (tools, staged, media_type) = (machines.hubs.home().tools(), staged.to_owned(), item.media_type.clone());
        tokio::task::spawn_blocking(move || crate::project::measured(&tools, &staged, &media_type)).await.ok().flatten()
    }

    #[cfg(test)]
    pub(crate) fn lands(&self, run: &RunRow, item: &OutputRow, staged: &Path, dest: &Path) {
        self.land(run, item, staged, dest, None).unwrap_or_else(|why| panic!("{why:?}"));
    }

    /// Puts the staged bytes in the item's place and records them, one step as `serve` sees it: its project's file measured before it's
    /// there, the run's record once it is.
    fn land(
        &self,
        run: &RunRow,
        item: &OutputRow,
        staged: &Path,
        dest: &Path,
        measured: Option<&crate::project::Facts>,
    ) -> Result<(), Failure> {
        let began = Instant::now();
        let old = suffixed(dest, ".old");
        let unplaced =
            |e: std::io::Error| Failure::Again(format!("couldn't save {}: {e}", dest.display()));
        let timings = {
            // The first time no row names a file of it yet, so nobody can read the wrong one. One output lands once at a time (`Coming`).
            // A go's film has none, but takes the place of the one before it.
            let _replacing = (item.exported_rev.is_some() || item.name == FILM).then(|| self.exports.replace((run.id.clone(), called(&item.name).to_owned(), item.index)));
            let rename_began = Instant::now();
            if let Err(e) = std::fs::rename(staged, dest) {
                // A directory is not replaced by a rename: the old one moves aside first.
                if !(dest.is_dir() || staged.is_dir() && dest.symlink_metadata().is_ok()) {
                    return Err(unplaced(e));
                }
                remove(&old);
                std::fs::rename(dest, &old).map_err(unplaced)?;
                if let Err(e) = std::fs::rename(staged, dest) {
                    let _ = std::fs::rename(&old, dest);
                    return Err(unplaced(e));
                }
            }
            let rename_ms = rename_began.elapsed().as_secs_f64() * 1000.0;
            // Its bytes reached the disk before its name (`check`). The name it keeps is flushed below.
            let (id, name, index, rev) = (run.id.as_str(), &item.name, item.index, item.rev);
            let project_began = Instant::now();
            let (mut unlisted, mut replaced) = (None, vec![]);
            let kept = match crate::project::of_landing(&run.out_dir).filter(|_| item.media_type != tree::MEDIA) {
                Some(project) => {
                    let made = crate::project::Landed { run_id: &run.id, run: run.number, target: &run.target, output: called(name), index, digest: &item.digest, measured };
                    match crate::project::landed(project, &made, dest) {
                        Ok((kept, earlier, said)) => {
                            (unlisted, replaced) = (said, earlier);
                            kept
                        }
                        // The file stands where it landed if `files/` itself can't take it.
                        Err(why) => {
                            unlisted = Some(format!("{name} is in .runs/, but the project couldn't keep it: {why}"));
                            Some(dest.to_owned())
                        }
                    }
                }
                None => Some(dest.to_owned()),
            };
            let project_ms = project_began.elapsed().as_secs_f64() * 1000.0;
            let store_began = Instant::now();
            let measured = measured.map_or_else(Measured::default, |facts| Measured {
                width: facts.width as u32,
                height: facts.height as u32,
                duration_ms: facts.lasts_ms(),
            });
            // Whichever way it came, linked, fetched or copied, a power loss could still take the file or its name. The row says that it's
            // saved: nothing fetches it again then, and its machine drops its own.
            #[cfg(test)]
            listed_now(&run.id);
            if let Some(kept) = &kept {
                platform::durable::for_good(kept).map_err(|e| match e.kind() {
                    // Its project let go of it since: tried again, it lands, or nobody claims it.
                    std::io::ErrorKind::NotFound => Failure::Again("it went as it was saved".into()),
                    // The file stays: it may be an earlier take's of the same bytes.
                    _ => Failure::Unstored(e.to_string()),
                })?;
                if let Some(project) = crate::project::of_landing(&run.out_dir) { crate::project::flushed(project, kept); }
            }
            // Claimed by nobody, it's gone, and this ends its export.
            let kept = kept.as_deref().unwrap_or(dest);
            let recorded = self.with_run_store(id, |store| store.exported(id, name, index, rev, kept, measured))?;
            // What was there goes only once the run's record has the new one. If it hasn't, the new one goes as the run ends (`only_its_film`).
            let (mut events, before) = recorded.unwrap_or_else(|| {
                replaced.clear();
                Default::default()
            });
            replaced.extend(before);
            if let Some(said) = unlisted {
                export_warning(run, &said);
                events.extend(self.with_run_store(id, |store| store.warned(id, &::api::calcifer::Warning { code: "output_unlisted".to_owned(), message: said }))?);
            }
            if let Some(Err(why)) = crate::project::of_landing(&run.out_dir).map(|project| crate::project::drop_replaced(project, &replaced)) {
                export_warning(run, format_args!("an earlier {name} stays in files/: {}", why.code));
            }
            let store_ms = store_began.elapsed().as_secs_f64() * 1000.0;
            let publish_began = Instant::now();
            self.publish(&run.id, events);
            self.found_late(run);
            (
                rename_ms,
                project_ms,
                store_ms,
                publish_began.elapsed().as_secs_f64() * 1000.0,
            )
        };
        let (rename_ms, project_ms, store_ms, publish_ms) = timings;
        if !private_run(run) { info!(run = %run.id, output = %item.name, index = item.index, rev = item.rev,
            phase = "output_land", rename_ms, project_ms, store_ms, publish_ms,
            elapsed_ms = began.elapsed().as_secs_f64() * 1000.0); }
        remove(&old);
        Ok(())
    }
}

/// What a test does once a run's file is in its project, before it's flushed.
#[cfg(test)]
type Then = Box<dyn FnOnce() + Send>;
#[cfg(test)]
pub(crate) static LISTED: Mutex<Vec<(RunId, Then)>> = Mutex::new(vec![]);

#[cfg(test)]
fn listed_now(id: &RunId) {
    let then = lock(&LISTED).extract_if(.., |(run, _)| run == id).next();
    if let Some((_, then)) = then { then() }
}

/// Which item of a list output; 0 (the default) for a single output. A folder's `member`: one of its files, by its tree path.
#[derive(Deserialize)]
pub(crate) struct Item {
    #[serde(default)]
    index: u32,
    #[serde(default)]
    member: Option<String>,
    /// Saved by a browser under this name (cl-891, `files::save_as`).
    #[serde(default)]
    download: Option<String>,
    /// A media element's request: each `Range` answer at most a megabyte (`files::Asked`, cl-1220).
    #[serde(default)]
    pieces: bool,
}

#[derive(serde::Deserialize)]
pub(crate) struct OutputPath {
    id: String,
    #[serde(default)]
    run: Option<String>,
    name: String,
}

/// The outputs of run `row` that its machine may delete: those whose newest revision is whole in the project, read in the unlocked view of an
/// encrypted one. An internal run's are nobody's to keep.
pub(crate) fn saved_marks(row: &RunRow, record: ::api::calcifer::Run) -> Vec<v1::SavedOutputMark> {
    let ephemeral = row.project_root.is_none() || is_ephemeral_target(&row.target);
    let here = |path: PathBuf| crate::project::vault::resolve_path(&path).is_ok_and(|path| path.exists());
    let saved = record.output.into_iter().filter(|output| output.name != LATENTS).filter_map(|output| {
        let digest = output.sha256?.to_string();
        (ephemeral || here(output.path?)).then(|| v1::SavedOutputMark { digest, run_id: row.sent_id().as_str().to_owned(), output: output.name })
    });
    saved.collect()
}

/// `GET /v1/runs/{id|number}/outputs/{name}[?index=i]`: the output's exported file, whole or one
/// `Range` of it, with `ETag: "r<rev>"` naming the revision it holds; otherwise why not. A folder's is its tree document
/// (`api::tree`), and `?member=` one of its files: a client fetches what it asks for, by content.
pub(crate) async fn serve(
    State(api): State<Arc<Api>>,
    Route(path): Route<OutputPath>,
    query: Result<Query<Item>, QueryRejection>,
    headers: HeaderMap,
) -> Result<Response, Refusal> {
    let Item { index, member, download, pieces } = query?.0;
    let run = path.run.as_deref().unwrap_or(&path.id);
    let project = path.run.as_ref().map(|_| path.id.as_str());
    let name = &path.name;
    let row = api::find_scoped(&api, project, run).await?;
    crate::project::vault::require_path(&row.out_dir).map_err(Refusal)?;
    let readable = crate::project::vault::readable_token(&row.out_dir);
    let _open = api.calcifer.row_owner(&row)?;
    let number = api.calcifer.run_name(&row);
    // Its journal's read first, waited for in order: no lock is held across a wait on the gate (xs-215).
    let store = api.calcifer.row_store(&row)?;
    let (item, file, landed_folder) = api.calcifer.exports.settled(&(row.id.clone(), name.clone(), index), || {
        let item = store.output(row.id.as_str(), name, index)?;
        let item = item.ok_or_else(|| {
            let message = format!("Run {number} has no result {name} at index {index}.");
            Refusal(api::refuse(Kind::NotFound, "output_not_found", message).0.next(format!("cozy run watch {number}")))
        })?;
        let (file, landed_folder) = match (&item.checkpoint, &item.path, item.exported_rev) {
            (None, Some(path), Some(_)) if item.media_type == tree::MEDIA => (None, Some(crate::project::vault::resolve_path(path).map_err(Refusal)?)),
            (None, Some(path), Some(_)) => (Some(std::fs::File::open(crate::project::vault::resolve_path(path).map_err(Refusal)?).map_err(|e| {
                let message = format!("The result's file {} is gone: {e}.", path.display());
                Refusal(api::refuse(Kind::NotFound, "output_file_missing", message).0.next(format!("cozy run watch {number}")))
            })?), None),
            _ => (None, None),
        };
        Ok::<_, Refusal>((item, file, landed_folder))
    })?;
    drop(store);
    if let Some(dir) = landed_folder {
        return folder(&dir, member.as_deref(), &number, &name, &headers, pieces).await.map(|response| protect(response, readable));
    }
    if let Some(checkpoint) = &item.checkpoint {
        let message = format!(
            "Result {name} of run {number} is a model checkpoint ({}@{}), not a file.",
            checkpoint.model_id, checkpoint.revision
        );
        return Err(api::refuse(
            Kind::Conflict,
            "output_is_a_checkpoint",
            message,
        ));
    }
    let (Some(file), Some(rev)) = (file, item.exported_rev) else {
        let record = api.calcifer.record(&row)?;
        if record.output.iter().any(|kept| kept.stays && kept.name == *name && kept.index == index) {
            let on = row.machine.as_deref().unwrap_or("its machine");
            let message = format!("Result {name} of run {number} stays on {on} and isn't downloaded to this computer.");
            return Err(Refusal(api::refuse(Kind::Conflict, "output_on_its_machine", message).0.next(format!("cozy run watch {number}"))));
        }
        if let Some(reason) = item.export_error {
            let message = format!("Result {name} of run {number} can't be downloaded: {reason}.");
            return Err(Refusal(api::refuse(Kind::Unavailable, "output_not_exported", message).0.next(format!("cozy run watch {number}"))));
        }
        let state = match row.state {
            RunState::Settled => "has ended",
            RunState::Accepted => "is running",
            _ => "is queued",
        };
        let message = format!("Result {name} of run {number} hasn't downloaded yet; the run {state}.");
        let refusal = api::refuse(Kind::Conflict, "output_not_ready", message);
        return Err(Refusal(refusal.0.next(format!("cozy run watch {number}"))));
    };
    let len = file.metadata().map(|m| m.len()).unwrap_or(0);
    let mut response = crate::files::send(file, len, &item.media_type, &format!("\"r{rev}\""), &headers, pieces)
        .map_err(|e| api::refuse(Kind::Internal, "output_unreadable", e.to_string()))?;
    if let Some(saved) = download {
        let ext = item.path.as_deref().and_then(Path::extension).and_then(|ext| ext.to_str()).unwrap_or_default();
        crate::files::save_as(&mut response, &saved, ext);
    }
    if item.done && rev == item.rev
        && let Ok(digest) = HeaderValue::from_str(&item.digest)
    {
        response.headers_mut().insert("x-cozy-digest", digest);
    }
    Ok(protect(response, readable))
}

/// Every chunk checks the viewing lease, including an already-open range response.
fn protect(mut response: Response, readable: Option<Arc<AtomicBool>>) -> Response {
    let Some(readable) = readable else { return response };
    response.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    response.headers_mut().insert(header::PRAGMA, HeaderValue::from_static("no-cache"));
    let body = crate::project::vault::revocable(std::mem::replace(response.body_mut(), Body::empty()), readable.clone());
    let chunks = body.into_data_stream().map(move |chunk| {
        if !readable.load(Ordering::Acquire) {
            Err(std::io::Error::new(std::io::ErrorKind::PermissionDenied, "the project is locked"))
        } else { chunk.map_err(std::io::Error::other) }
    });
    *response.body_mut() = Body::from_stream(chunks);
    response
}

/// A folder output: its tree document, or with `member` one of its files, each named by its content so a client caches it.
async fn folder(dir: &Path, member: Option<&str>, number: &str, name: &str, headers: &HeaderMap, pieces: bool) -> Result<Response, Refusal> {
    let gone = |e: std::io::Error| {
        let message = format!("The result's folder {} is gone: {e}.", dir.display());
        Refusal(api::refuse(Kind::NotFound, "output_file_missing", message).0.next(format!("cozy run watch {number}")))
    };
    let at = dir.to_owned();
    let staged = tokio::task::spawn_blocking(move || ::api::stage::stage(&at, None))
        .await
        .map_err(|e| api::refuse(Kind::Internal, "output_unreadable", e.to_string()))?
        .map_err(Refusal)?;
    let (file, media_type, etag) = match member {
        None => {
            let digest = ::api::ids::Digest::of(&staged.document);
            let private = crate::private_io::of_path(dir).map_err(Refusal)?.is_some();
            let mut part = if private { tempfile::tempfile_in(dir.parent().unwrap_or(dir)) } else { tempfile::tempfile() }.map_err(gone)?;
            std::io::Write::write_all(&mut part, &staged.document).and_then(|()| std::io::Seek::rewind(&mut part)).map_err(gone)?;
            (part, tree::MEDIA.to_owned(), format!("\"{digest}\""))
        }
        Some(member) => {
            let parts: Vec<&str> = member.split('/').collect();
            let path = parts.iter().fold(dir.to_owned(), |path, part| path.join(part));
            let held = staged.files.iter().find(|file| file.path == path).filter(|_| !parts.iter().any(|part| matches!(*part, "" | "." | "..")));
            let Some(held) = held else {
                let message = format!("Result {name} of run {number} has no {member}.");
                return Err(Refusal(api::refuse(Kind::NotFound, "output_member_not_found", message).0.next(format!("cozy run watch {number}"))));
            };
            let media = crate::runs::bind::sniff(&held.path).map(|sniffed| sniffed.media_type).unwrap_or_else(|_| "application/octet-stream".into());
            (std::fs::File::open(&held.path).map_err(gone)?, media, format!("\"{}\"", held.digest))
        }
    };
    let len = file.metadata().map(|m| m.len()).unwrap_or(0);
    crate::files::send(file, len, &media_type, &etag, headers, pieces).map_err(|e| api::refuse(Kind::Internal, "output_unreadable", e.to_string()))
}

/// What output `name` is called on its machine and as a file here: a go's film is the run's video.
fn called(name: &str) -> &str {
    if name == FILM { "video" } else { name }
}

/// The item's name in its run's output directory (`api::calcifer::output_file_name`).
pub(crate) fn file_name(number: u64, name: &str, index: u32, media_type: &str) -> String {
    ::api::calcifer::output_file_name(number, name, index, media_type)
}

fn item_id(number: u64, item: &OutputRow) -> String {
    match item.index {
        0 => format!("{number}/{}", item.name),
        i => format!("{number}/{}/{i}", item.name),
    }
}

/// Resolves when the machine changes; never without a receiver or once its sender is gone.
async fn machine_changed(changed: &mut Option<watch::Receiver<()>>) {
    let changed = match changed {
        Some(changed) => changed.changed().await.is_ok(),
        None => false,
    };
    if !changed {
        std::future::pending::<()>().await;
    }
}

fn suffixed(path: &Path, suffix: &str) -> PathBuf {
    let mut path = path.as_os_str().to_owned();
    path.push(suffix);
    path.into()
}

fn remove(path: &Path) {
    let _ = std::fs::remove_dir_all(path).or_else(|_| std::fs::remove_file(path));
}


/// Whether `target` is an internal/ephemeral tool (VLM `_/qwen4/ask`, `_/qwen4/caption`,
/// `_/qwen3.5/ask`, `_/qwen3.5/caption`, `_/qwen3/ask`, `_/qwen3/caption`,
/// `_/prompt-enhancer/enhance`, any builtin declaring `ephemeral: true`, or checkpoint-only
/// `quantize`) whose outputs must never block `cozy machine end` (`cl-1374`, `cl-1496`).
pub(crate) fn is_ephemeral_target(target: &str) -> bool {
    let base = target.split('@').next().unwrap_or(target).trim();
    let base = base.strip_prefix("_/").unwrap_or(base);
    if matches!(
        base,
        "qwen4/ask"
            | "qwen4/caption"
            | "qwen3.5/ask"
            | "qwen3.5/caption"
            | "qwen3.6/ask"
            | "qwen3.6/caption"
            | "qwen3/ask"
            | "qwen3/caption"
            | "prompt-enhancer/enhance"
    ) || base.ends_with("/quantize")
    {
        return true;
    }
    if let Some((pkg, fn_name)) = base.split_once('/')
        && let Some(builtin) = ::api::builtins::find(pkg)
        && let Some(ep) = builtin.spec.entrypoint(fn_name)
    {
        return ep.ephemeral || builtin.entrypoint_capabilities(fn_name).ephemeral_outputs;
    }
    false
}

#[derive(Deserialize)]
struct VaultPartEntry {
    sha256: String,
    length: u64,
}

/// Resolves the vault view's `.vault-machine/objects` directory for a local project run.
fn vault_machine_area(gate: &Option<crate::project::RunOwner>) -> Option<PathBuf> {
    let owner = gate.as_ref()?;
    let view = crate::project::vault::resolve_path(owner.root()).ok()?;
    let area = view.join(".vault-machine");
    area.join("objects").is_dir().then_some(area)
}

/// Resolves one or more object files in `.vault-machine/objects` for `digest`/`length`,
/// supporting both single-object outputs and multi-part outputs recorded in `.vault-machine/parts/`.
fn resolve_vault_object_sources(
    area: &Path,
    digest: &str,
    length: u64,
) -> Option<Vec<(PathBuf, u64)>> {
    let hex = digest.strip_prefix("sha256:").unwrap_or(digest);
    if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let store = tensorfs::store::ReadOnlyStore::open(area.join("objects")).ok()?;
    if let Ok(path) = store.inner().blob_path(hex)
        && path.is_file()
    {
        return Some(vec![(path, length)]);
    }
    let manifest_path = area.join("parts").join(format!("{hex}.json"));
    let raw = std::fs::read(&manifest_path).ok()?;
    let entries: Vec<VaultPartEntry> = serde_json::from_slice(&raw).ok()?;
    if entries.is_empty() {
        return None;
    }
    let mut total = 0u64;
    let mut sources = Vec::with_capacity(entries.len());
    for entry in entries {
        let path = store.inner().blob_path(&entry.sha256).ok()?;
        if !path.is_file() {
            return None;
        }
        total = total.checked_add(entry.length)?;
        sources.push((path, entry.length));
    }
    (total == length).then_some(sources)
}

/// Copies the missing byte stretches `[start, end)` from `sources` (concatenated object files)
/// into `part`, holding `batch(gate)` around each write batch and recording progress in `.part.held`
/// so a subsequent vault lock mid-resume leaves `.part`/`.part.held` intact (`cl-1374` §6).
async fn copy_missing_stretches_from_sources(
    sources: &[(PathBuf, u64)],
    held: &[(u64, u64)],
    length: u64,
    part: &Path,
    journal: Option<&Path>,
    moved: &Arc<AtomicU64>,
    gate: &Option<crate::project::RunOwner>,
) -> Result<(), Failure> {
    use tokio::io::AsyncReadExt as _;
    let missing = v1::missing(held, length);
    let unwritable = |e: std::io::Error| {
        Failure::Again(format!("couldn't write {}: {e}", part.display()))
    };
    let mut dest_file = tokio::fs::OpenOptions::new()
        .write(true)
        .open(part)
        .await
        .map_err(unwritable)?;
    let mut buf = vec![0u8; WRITE_BUFFER_BYTES];
    for (start, end) in missing {
        let at = Arc::new(AtomicU64::new(start));
        let _stretch = Stretch {
            journal: journal.map(Path::to_owned),
            first: start,
            at: at.clone(),
        };
        dest_file
            .seek(SeekFrom::Start(start))
            .await
            .map_err(unwritable)?;
        let mut cursor = start;
        let mut src_offset = 0u64;
        for (src_path, src_len) in sources {
            let src_end = src_offset + *src_len;
            if cursor >= end {
                break;
            }
            if cursor >= src_end {
                src_offset = src_end;
                continue;
            }
            let local_start = cursor - src_offset;
            let take_end = end.min(src_end);
            let mut src_file = tokio::fs::File::open(src_path).await.map_err(|e| {
                Failure::Again(format!("couldn't read {}: {e}", src_path.display()))
            })?;
            src_file
                .seek(SeekFrom::Start(local_start))
                .await
                .map_err(|e| Failure::Again(format!("couldn't seek {}: {e}", src_path.display())))?;
            while cursor < take_end {
                let want = usize::try_from(take_end - cursor)
                    .unwrap_or(buf.len())
                    .min(buf.len());
                let n = src_file.read(&mut buf[..want]).await.map_err(|e| {
                    Failure::Again(format!("couldn't read {}: {e}", src_path.display()))
                })?;
                if n == 0 {
                    return Err(Failure::Wrong("vault object ended early".into()));
                }
                let write_batch = batch(gate).await.map_err(Failure::Again)?;
                dest_file
                    .write_all(&buf[..n])
                    .await
                    .map_err(unwritable)?;
                dest_file.flush().await.map_err(unwritable)?;
                drop(write_batch);
                cursor += n as u64;
                at.store(cursor, Ordering::Relaxed);
                moved.fetch_add(n as u64, Ordering::Relaxed);
            }
            src_offset = src_end;
        }
    }
    Ok(())
}

/// Resumes a local project file output from `<view>/.vault-machine/objects` after a vault lock
/// retired the global engine journal (`cl-984` + `cl-1374` §6). Preserves `.part`/`.part.held`.
async fn resume_file_from_vault_objects(
    gate: &Option<crate::project::RunOwner>,
    item: &OutputRow,
    dest: &Path,
    appended: Option<u64>,
    moved: &Arc<AtomicU64>,
) -> Result<Option<PathBuf>, Failure> {
    let Some(area) = vault_machine_area(gate) else {
        return Ok(None);
    };
    let Some(sources) = resolve_vault_object_sources(&area, &item.digest, item.length) else {
        return Ok(None);
    };
    let (part, journal) = (suffixed(dest, ".part"), suffixed(dest, HELD));
    let follows = item.exported_rev.is_some_and(|held| held + 1 == item.rev);
    let mut from = appended.filter(|_| follows).unwrap_or(0);
    loop {
        let prepared = blocking({
            let (part, dest, length, digest) =
                (part.clone(), dest.to_owned(), item.length, item.digest.clone());
            move || prepare(&part, &dest, from, length, &digest)
        })
        .await;
        let held = match prepared {
            Ok(held) => held,
            Err(e) if from == 0 => {
                return Err(Failure::Again(format!(
                    "couldn't write {}: {e}",
                    part.display()
                )));
            }
            Err(_) => {
                from = 0;
                continue;
            }
        };
        let in_place = v1::held_bytes(&held);
        moved.store(in_place, Ordering::Relaxed);
        copy_missing_stretches_from_sources(
            &sources,
            &held,
            item.length,
            &part,
            Some(&journal),
            moved,
            gate,
        )
        .await?;
        match check(&part, item.length, &item.digest, None).await {
            Ok(()) => return Ok(Some(part)),
            Err(Failure::Wrong(_)) if in_place > 0 => {
                remove(&journal);
                from = 0;
            }
            Err(failure) => {
                remove(&journal);
                return Err(failure);
            }
        }
    }
}

/// Resumes a local project tree output from `<view>/.vault-machine/objects` after a vault lock
/// retired the global engine journal (`cl-984` + `cl-1374` §6).
async fn resume_tree_from_vault_objects(
    gate: &Option<crate::project::RunOwner>,
    item: &OutputRow,
    dest: &Path,
    moved: &Arc<AtomicU64>,
) -> Result<Option<PathBuf>, Failure> {
    let Some(area) = vault_machine_area(gate) else {
        return Ok(None);
    };
    let Some(manifest_sources) = resolve_vault_object_sources(&area, &item.digest, item.length)
    else {
        return Ok(None);
    };
    // Each try begins with nothing.
    moved.store(0, Ordering::Relaxed);
    let (stage, manifest) = (suffixed(dest, ".part"), suffixed(dest, ".manifest.part"));
    let unwritable =
        |e: std::io::Error| Failure::Again(format!("couldn't write {}: {e}", stage.display()));
    let preparing = batch(gate).await.map_err(Failure::Again)?;
    blocking({
        let (stage, manifest, length) = (stage.clone(), manifest.clone(), item.length);
        move || {
            remove(&stage);
            std::fs::create_dir(&stage)?;
            let empty = std::fs::File::create(&manifest)?;
            empty.set_len(length)
        }
    })
    .await
    .map_err(unwritable)?;
    drop(preparing);
    copy_missing_stretches_from_sources(
        &manifest_sources,
        &[],
        item.length,
        &manifest,
        None,
        moved,
        gate,
    )
    .await?;
    check(&manifest, item.length, &item.digest, None).await?;
    let reading = batch(gate).await.map_err(Failure::Again)?;
    let listed = blocking({
        let manifest = manifest.clone();
        move || {
            let bytes = std::fs::read(&manifest)?;
            let _ = std::fs::remove_file(&manifest);
            Ok(bytes)
        }
    })
    .await
    .map_err(unwritable)?;
    drop(reading);
    let members = tree::parse(&listed).map_err(|e| Failure::Lost {
        code: "output_unreadable",
        why: format!("couldn't read the folder's manifest: {e}"),
    })?;
    let mut read: HashMap<String, PathBuf> = HashMap::new();
    for (path, tree::Member { length, sha256, .. }) in members {
        let digest = format!("sha256:{sha256}");
        let file = stage.join(&path);
        let duplicate = read.get(&digest).cloned();
        let preparing = batch(gate).await.map_err(Failure::Again)?;
        let copied = blocking({
            let (file, stage) = (file.clone(), stage.clone());
            move || {
                if let Some(parent) = file.parent() {
                    platform::durable::create_dir_below(&stage, parent)?;
                }
                if let Some(first) = duplicate {
                    std::fs::copy(&first, &file)?;
                    return Ok(true);
                }
                let empty = std::fs::File::create(&file)?;
                empty.set_len(length)?;
                Ok(false)
            }
        })
        .await
        .map_err(unwritable)?;
        drop(preparing);
        if copied {
            check(&file, length, &digest, None).await?;
            continue;
        }
        let Some(member_sources) = resolve_vault_object_sources(&area, &digest, length) else {
            return Ok(None);
        };
        copy_missing_stretches_from_sources(
            &member_sources,
            &[],
            length,
            &file,
            None,
            moved,
            gate,
        )
        .await?;
        check(&file, length, &digest, None).await?;
        read.insert(digest, file);
    }
    Ok(Some(stage))
}

/// A read of the project for one write batch into it (cl-1060): a lock waits for the batch, and no batch starts into a view a lock
/// has. None for Calcifer's own runs, which write into no project.
async fn batch(gate: &Option<crate::project::RunOwner>) -> Result<Option<crate::project::vault::Read>, String> {
    match gate {
        Some(owner) => owner.writing().await.map(Some).map_err(|e| e.into_message()),
        None => Ok(None),
    }
}

/// The revision's file on this computer under a second name beside `dest`. Never `.part`: that one is written into, and this file is the store's.
const LINKED: &str = ".linked";
/// Every file is fetched, as one of a rented machine is.
#[cfg(test)]
pub(crate) static NO_LINKS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// None where it can't have one: it's read then, with what an earlier attempt left in `.part`.
async fn link_file(
    link: &Link,
    target: &machine_client::OutputAt,
    item: &OutputRow,
    dest: &Path,
    moved: &Arc<AtomicU64>,
    gate: &Option<crate::project::RunOwner>,
) -> Result<Option<PathBuf>, Failure> {
    #[cfg(test)]
    if NO_LINKS.load(Ordering::Relaxed) {
        return Ok(None);
    }
    let linked = suffixed(dest, LINKED);
    let _batch = batch(gate).await.map_err(Failure::Again)?;
    remove(&linked);
    if link.link_output(target, &item.digest, &linked).await
        && std::fs::metadata(&linked).is_ok_and(|meta| meta.len() == item.length)
    {
        moved.store(item.length, Ordering::Relaxed);
        return Ok(Some(linked));
    }
    remove(&linked);
    Ok(None)
}

/// This revision's bytes in `<file>.part`, checked against its digest. A revision that extends
/// the one the file holds reads only its new tail; an attempt cut off before resumes with what it
/// left in place (`.part.held`), cleared by a digest that doesn't match.
async fn fetch_file(
    link: &Link,
    target: &machine_client::OutputAt,
    item: &OutputRow,
    dest: &Path,
    appended: Option<u64>,
    moved: &Arc<AtomicU64>,
    gate: &Option<crate::project::RunOwner>,
) -> Result<PathBuf, Failure> {
    let (part, journal) = (suffixed(dest, ".part"), suffixed(dest, HELD));
    let follows = item.exported_rev.is_some_and(|held| held + 1 == item.rev);
    let mut from = appended.filter(|_| follows).unwrap_or(0);
    // Fast single-shot path for fresh outputs <= SMALL_OUTPUT_BYTES: stream directly into `.part`,
    // avoiding `set_len` zero-block pre-allocation and `.part.held` journaling.
    if from == 0 && item.length <= SMALL_OUTPUT_BYTES {
        match fetch_file_single_shot(link, target, item, &part, moved, gate).await {
            Ok(part) => return Ok(part),
            Err(Failure::Again(_)) => {
                // Fall through to the resumable lane transfer so a stalled/reset HTTP/2
                // control stream can retry on a fresh bulk lane.
                remove(&part);
            }
            Err(failure) => return Err(failure),
        }
    }
    loop {
        let prepare_began = Instant::now();
        let prepared = blocking({
            let (part, dest, length, digest) = (part.clone(), dest.to_owned(), item.length, item.digest.clone());
            move || prepare(&part, &dest, from, length, &digest)
        })
        .await;
        let held = match prepared {
            Ok(held) => held,
            Err(e) if from == 0 => {
                return Err(Failure::Again(format!(
                    "couldn't write {}: {e}",
                    part.display()
                )));
            }
            Err(_) => {
                from = 0;
                continue;
            }
        };
        let in_place = v1::held_bytes(&held);
        if !private_path(dest) { info!(run = %target.run, output = %target.output, index = target.index, rev = item.rev,
            phase = "output_prepare_file", bytes = item.length, appended_from = from, in_place,
            elapsed_ms = prepare_began.elapsed().as_secs_f64() * 1000.0); }
        moved.store(in_place, Ordering::Relaxed);
        fetch(link, target, item.rev, &held, item.length, &part, Some(&journal), moved, gate).await?;
        match check(&part, item.length, &item.digest, None).await {
            Ok(()) => return Ok(part),
            // What was in place before (an earlier attempt's, the revision this one extends) was
            // not this revision's: read whole once more.
            Err(Failure::Wrong(_)) if in_place > 0 => {
                remove(&journal);
                from = 0;
            }
            Err(failure) => {
                remove(&journal);
                return Err(failure);
            }
        }
    }
}

/// Downloads an output of `<= SMALL_OUTPUT_BYTES` in a single HTTP/2 GET over the warm control
/// connection, without `.part.held` writes or `set_len` zero-encryption on `securefs`. What counts is
/// what the file then holds (`check`), never what came: a file is finished only by its own bytes.
async fn fetch_file_single_shot(
    link: &Link,
    target: &machine_client::OutputAt,
    item: &OutputRow,
    part: &Path,
    moved: &Arc<AtomicU64>,
    gate: &Option<crate::project::RunOwner>,
) -> Result<PathBuf, Failure> {
    let began = Instant::now();
    let private = private_path(part);
    moved.store(0, Ordering::Relaxed);
    let response = link.read_output(0, false, target, (0, 0), item.rev).await;
    let headers_ms = began.elapsed().as_secs_f64() * 1000.0;
    let mut output = response.map_err(|e| match refused(e) {
        Ranged::Stop(failure) => failure,
        Ranged::Again(message) => Failure::Again(message),
    })?;
    if output.length != item.length {
        let held = format!(
            "the machine has {} bytes of version {}, not {}",
            output.length, item.rev, item.length
        );
        return Err(Failure::Lost { code: "output_mismatch", why: held });
    }
    if output.range.0 != 0 {
        return Err(Failure::Again(format!(
            "the machine sent bytes from {}, not 0",
            output.range.0
        )));
    }
    let unwritable = |e: std::io::Error| {
        Failure::Again(format!("couldn't write {}: {e}", part.display()))
    };
    let open_batch = batch(gate).await.map_err(Failure::Again)?;
    // Never the file an earlier attempt may still be writing into.
    remove(part);
    let mut file = tokio::fs::OpenOptions::new().create_new(true).write(true).open(part).await.map_err(unwritable)?;
    drop(open_batch);

    let mut done = 0u64;
    let write_chunk = (WRITE_BUFFER_BYTES * 2).min(1 << 20);
    let mut buffered = Vec::with_capacity(usize::try_from(item.length).unwrap_or(write_chunk).min(write_chunk));
    let mut last_flush = Instant::now();
    let mut file_write_ms = 0.0;

    while done < item.length {
        let next = output.body.next().await;
        let data = match next {
            Some(Ok(data)) => data,
            Some(Err(e)) => return Err(Failure::Again(e.to_string())),
            None => return Err(Failure::Again("the machine stopped sending early".into())),
        };
        let remaining = usize::try_from(item.length - done - buffered.len() as u64).unwrap_or(usize::MAX);
        let data = &data[..data.len().min(remaining)];
        buffered.extend_from_slice(data);
        let reached_end = done + buffered.len() as u64 >= item.length;
        if buffered.is_empty()
            || (buffered.len() < write_chunk
                && !reached_end
                && last_flush.elapsed() < WRITE_FLUSH_INTERVAL)
        {
            continue;
        }
        let write_began = Instant::now();
        let write_batch = batch(gate).await.map_err(Failure::Again)?;
        file.write_all(&buffered).await.map_err(unwritable)?;
        file.flush().await.map_err(unwritable)?;
        drop(write_batch);
        file_write_ms += write_began.elapsed().as_secs_f64() * 1000.0;
        let wrote = buffered.len() as u64;
        buffered.clear();
        last_flush = Instant::now();
        done += wrote;
        moved.fetch_add(wrote, Ordering::Relaxed);
    }

    drop(file);
    let check_began = Instant::now();
    let read = batch(gate).await.map_err(Failure::Again)?;
    if let Err(failure) = check(part, item.length, &item.digest, read).await {
        remove(part);
        return Err(failure);
    }
    if !private {
        info!(
            run = %target.run,
            output = %target.output,
            index = target.index,
            rev = item.rev,
            phase = "output_single_shot",
            bytes = done,
            headers_ms,
            file_write_ms,
            check_ms = check_began.elapsed().as_secs_f64() * 1000.0,
            elapsed_ms = began.elapsed().as_secs_f64() * 1000.0,
        );
    }
    Ok(part.to_owned())
}

/// This revision's tree in `<dir>.part/`: its manifest, then each file it names, each checked
/// against its digest; a file the tree names twice is read once.
async fn fetch_tree(
    link: &Link,
    target: &machine_client::OutputAt,
    item: &OutputRow,
    dest: &Path,
    moved: &Arc<AtomicU64>,
    gate: &Option<crate::project::RunOwner>,
) -> Result<PathBuf, Failure> {
    // Each try begins with nothing.
    moved.store(0, Ordering::Relaxed);
    let (stage, manifest) = (suffixed(dest, ".part"), suffixed(dest, ".manifest.part"));
    let unwritable =
        |e: std::io::Error| Failure::Again(format!("couldn't write {}: {e}", stage.display()));
    // A write into the project, as each batch is: never into a view a lock has, nor after a lock dropped what it left (cl-1060).
    let preparing = batch(gate).await.map_err(Failure::Again)?;
    let prepared = blocking({
        let (stage, manifest, length) = (stage.clone(), manifest.clone(), item.length);
        move || {
            remove(&stage);
            std::fs::create_dir(&stage)?;
            let empty = std::fs::File::create(&manifest)?;
            empty.set_len(length)
        }
    });
    prepared.await.map_err(unwritable)?;
    drop(preparing);
    fetch(link, target, item.rev, &[], item.length, &manifest, None, moved, gate).await?;
    check(&manifest, item.length, &item.digest, None).await?;
    let reading = batch(gate).await.map_err(Failure::Again)?;
    let listed = blocking({
        let manifest = manifest.clone();
        move || {
            let bytes = std::fs::read(&manifest)?;
            let _ = std::fs::remove_file(&manifest);
            Ok(bytes)
        }
    })
    .await
    .map_err(unwritable)?;
    drop(reading);
    let mut read: HashMap<String, PathBuf> = HashMap::new();
    let members =
        tree::parse(&listed).map_err(|e| Failure::Lost { code: "output_unreadable", why: format!("couldn't read the folder's manifest: {e}") })?;
    for (path, tree::Member { length, sha256, .. }) in members {
        let digest = format!("sha256:{sha256}");
        let file = stage.join(&path);
        let duplicate = read.get(&digest).cloned();
        let preparing = batch(gate).await.map_err(Failure::Again)?;
        let copied = blocking({
            let (file, stage) = (file.clone(), stage.clone());
            move || {
                if let Some(parent) = file.parent() {
                    platform::durable::create_dir_below(&stage, parent)?;
                }
                if let Some(first) = duplicate {
                    std::fs::copy(&first, &file)?;
                    return Ok(true);
                }
                let empty = std::fs::File::create(&file)?;
                empty.set_len(length)?;
                Ok(false)
            }
        })
        .await
        .map_err(unwritable)?;
        drop(preparing);
        if copied {
            check(&file, length, &digest, None).await?;
            continue;
        }
        let member = machine_client::OutputAt {
            member: path,
            ..target.clone()
        };
        fetch(link, &member, item.rev, &[], length, &file, None, moved, gate).await?;
        check(&file, length, &digest, None).await?;
        read.insert(digest, file);
    }
    Ok(stage)
}

async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> std::io::Result<T> + Send + 'static,
) -> std::io::Result<T> {
    tokio::task::spawn_blocking(work)
        .await
        .unwrap_or_else(|e| Err(std::io::Error::other(e)))
}

/// Beside a `.part`: the bytes it is for (`<digest> <length>`), then each stretch `<start> <end>`
/// in place, a line as each range stops.
const HELD: &str = ".part.held";

/// The `part` this revision's `length` bytes are read into, and the stretches of it in place: an
/// earlier attempt's for the same bytes kept as it left them (its `.held` names `digest`), else a
/// fresh one, its first `from` copied from `dest`.
fn prepare(part: &Path, dest: &Path, from: u64, length: u64, digest: &str) -> std::io::Result<Vec<(u64, u64)>> {
    let journal = suffixed(part, ".held");
    let named = format!("{digest} {length}");
    let kept = std::fs::read_to_string(&journal).ok().filter(|kept| kept.lines().next() == Some(named.as_str()));
    if let Some(kept) = kept.filter(|_| std::fs::metadata(part).is_ok_and(|m| m.len() == length)) {
        let stretches = kept.lines().skip(1).filter_map(|line| {
            let (start, end) = line.split_once(' ')?;
            Some((start.parse().ok()?, end.parse::<u64>().ok()?.min(length)))
        });
        return Ok(merged(stretches.collect()));
    }
    let _ = std::fs::remove_file(part);
    let mut file = std::fs::File::create(part)?;
    if from > 0 {
        let copied = std::io::copy(&mut std::fs::File::open(dest)?.take(from), &mut file)?;
        if copied != from {
            return Err(std::io::Error::other(
                "the file is shorter than what extends it",
            ));
        }
    }
    file.set_len(length)?;
    let held = if from > 0 { vec![(0, from)] } else { vec![] };
    let lines: String = held.iter().map(|(start, end)| format!("{start} {end}\n")).collect();
    std::fs::write(&journal, format!("{named}\n{lines}"))?;
    Ok(held)
}

/// `stretches` sorted, those that touch as one.
fn merged(mut stretches: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    stretches.retain(|(start, end)| start < end);
    stretches.sort_unstable();
    let mut merged: Vec<(u64, u64)> = vec![];
    for (start, end) in stretches {
        match merged.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => merged.push((start, end)),
        }
    }
    merged
}

/// Puts the bytes of `file`, at `path`, on the disk.
fn stored(file: &std::fs::File, path: &Path) -> Result<(), Failure> {
    platform::durable::ordered(file).map_err(|e| unstored(path, e))
}

/// The disk refused to write or to read `path`. It goes: refused writes read whole until they leave memory, and a place that
/// can't be read fails each resume.
fn unstored(path: &Path, error: std::io::Error) -> Failure {
    // A lock took the project's view away while it was at it: nothing the disk did.
    if !path.exists() {
        return Failure::Again(error.to_string());
    }
    remove(path);
    Failure::Unstored(error.to_string())
}

/// Whether `path` holds exactly `length` bytes with `digest`; they are on the disk if so, before any name is. `read` is held until the file is
/// closed, though whoever asked goes meanwhile.
async fn check(path: &Path, length: u64, digest: &str, read: Option<crate::project::vault::Read>) -> Result<(), Failure> {
    let private = private_path(path);
    let (path, digest) = (path.to_owned(), digest.to_owned());
    let reported_path = path.clone();
    let queued = Instant::now();
    let checked = blocking(move || {
        let _read = read;
        let blocking_queue_ms = queued.elapsed().as_secs_f64() * 1000.0;
        let hash_began = Instant::now();
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)?;
        let (mut hasher, mut held, mut buffer) = (Sha256::new(), 0u64, vec![0; 1 << 20]);
        loop {
            let read = match file.read(&mut buffer) {
                Ok(0) => break,
                Ok(read) => read,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Ok(Err(unstored(&path, e))),
            };
            hasher.update(&buffer[..read]);
            held += read as u64;
        }
        let got = Digest::from_bytes(hasher.finalize().into()).to_string();
        let hash_ms = hash_began.elapsed().as_secs_f64() * 1000.0;
        if held != length || got != digest {
            return Ok(Err(Failure::Wrong(format!(
                "got {held} bytes with digest {got}, not {length} with {digest}"
            ))));
        }
        let sync_began = Instant::now();
        if let Err(refused) = stored(&file, &path) {
            return Ok(Err(refused));
        }
        if !private { info!(path = %path.display(), phase = "output_check", bytes = held,
            blocking_queue_ms, hash_ms, sync_ms = sync_began.elapsed().as_secs_f64() * 1000.0); }
        Ok(Ok(()))
    });
    let result = checked.await.unwrap_or_else(|e| Err(Failure::Again(e.to_string())));
    if !private { info!(path = %reported_path.display(), phase = "output_check_result", ok = result.is_ok(),
        elapsed_ms = queued.elapsed().as_secs_f64() * 1000.0); }
    result
}

/// Reads the bytes of `target` at revision `rev` that `held` leaves of `[0, length)` into `part` at
/// their offsets: ranges cut as `lanes::parts` cuts them (at most `RANGE`), `LANES` side by side on
/// the machine's bulk lanes (`lanes::transfer`). Each stretch in place is told to `journal`.
#[allow(clippy::too_many_arguments)]
async fn fetch(
    link: &Link,
    target: &machine_client::OutputAt,
    rev: u64,
    held: &[(u64, u64)],
    length: u64,
    part: &Path,
    journal: Option<&Path>,
    moved: &Arc<AtomicU64>,
    gate: &Option<crate::project::RunOwner>,
) -> Result<(), Failure> {
    let ranges = if length <= SMALL_OUTPUT_BYTES {
        v1::missing(held, length)
    } else {
        lanes::parts(held, length, RANGES_PER_LANE * LANES, RANGE)
    };
    let read = lanes::transfer(ranges, LANES, |leg| {
        let link = link.clone();
        let (target, part, moved, gate) = (target.clone(), part.to_owned(), moved.clone(), gate.clone());
        let stretch = Stretch { journal: journal.map(Path::to_owned), first: leg.first, at: leg.at.clone() };
        async move {
            let _stretch = stretch;
            let range = (leg.first, leg.end, length);
            read_range(link, leg.lane, leg.fresh, target, rev, range, part, leg.at, &moved, &gate).await
        }
    });
    match read.await {
        Ok(()) => Ok(()),
        Err(Ranged::Stop(failure)) => Err(failure),
        Err(Ranged::Again(message)) => Err(Failure::Again(message)),
    }
}

/// A range's bytes in place, told to its `.part.held` when it stops however it stops: done, failed,
/// or dropped as slow.
struct Stretch {
    journal: Option<PathBuf>,
    first: u64,
    at: Arc<AtomicU64>,
}

impl Drop for Stretch {
    fn drop(&mut self) {
        let at = self.at.load(Ordering::Relaxed);
        if let (Some(journal), true) = (&self.journal, at > self.first) {
            let line = format!("{} {at}\n", self.first);
            let appended = std::fs::OpenOptions::new().append(true).open(journal);
            if let Err(e) = appended.and_then(|mut file| std::io::Write::write_all(&mut file, line.as_bytes())) {
                if private_path(journal) { warn!("private output range progress could not be saved"); }
                else { warn!(path = %journal.display(), "what a range left in place is not kept: {e}"); }
            }
        }
    }
}

/// Logs even when a range fails or a slow/replaced transfer drops its future.
struct RangeTiming<'a> {
    private: bool,
    target: &'a machine_client::OutputAt,
    rev: u64,
    first: u64,
    end: u64,
    at: &'a AtomicU64,
    began: Instant,
    phase: &'static str,
    headers_ms: Option<f64>,
    file_ready_ms: Option<f64>,
    first_body_ms: Option<f64>,
    body_wait_ms: f64,
    file_write_ms: f64,
    chunks: u64,
}

impl Drop for RangeTiming<'_> {
    fn drop(&mut self) {
        if self.private { return; }
        info!(run = %self.target.run, output = %self.target.output, index = self.target.index,
            rev = self.rev, member = %self.target.member, phase = "output_range",
            stopped_at = self.phase, first = self.first, end = self.end,
            bytes_in_place = self.at.load(Ordering::Relaxed).saturating_sub(self.first),
            headers_ms = self.headers_ms, file_ready_ms = self.file_ready_ms,
            first_body_ms = self.first_body_ms, body_wait_ms = self.body_wait_ms,
            file_write_ms = self.file_write_ms, chunks = self.chunks,
            elapsed_ms = self.began.elapsed().as_secs_f64() * 1000.0);
    }
}

/// Reads `[first, end)` of an output `length` bytes long into `part`, moving `at` past each byte
/// in place.
#[allow(clippy::too_many_arguments)]
async fn read_range(
    link: Link,
    lane: usize,
    fresh: bool,
    target: machine_client::OutputAt,
    rev: u64,
    (first, end, length): (u64, u64, u64),
    part: PathBuf,
    at: Arc<AtomicU64>,
    moved: &AtomicU64,
    gate: &Option<crate::project::RunOwner>,
) -> Result<(), Ranged<Failure>> {
    let mut timing = RangeTiming {
        private: private_path(&part),
        target: &target,
        rev,
        first,
        end,
        at: &at,
        began: Instant::now(),
        phase: "headers",
        headers_ms: None,
        file_ready_ms: None,
        first_body_ms: None,
        body_wait_ms: 0.0,
        file_write_ms: 0.0,
        chunks: 0,
    };
    let asked = if !fresh && first == 0 && end == length && length <= SMALL_OUTPUT_BYTES {
        (0, 0)
    } else {
        (first, end)
    };
    let response = link.read_output(lane, fresh, &target, asked, rev).await;
    timing.headers_ms = Some(timing.began.elapsed().as_secs_f64() * 1000.0);
    let mut output = response.map_err(refused)?;
    timing.phase = "validate_headers";
    if output.length != length {
        let held = format!(
            "the machine has {} bytes of version {rev}, not {length}",
            output.length
        );
        return Err(Ranged::Stop(Failure::Lost { code: "output_mismatch", why: held }));
    }
    if output.range.0 != first {
        return Err(Ranged::Again(format!(
            "the machine sent bytes from {}, not {first}",
            output.range.0
        )));
    }
    let unwritable = |e: std::io::Error| {
        Ranged::Stop(Failure::Again(format!(
            "couldn't write {}: {e}",
            part.display()
        )))
    };
    timing.phase = "open_file";
    let mut file = tokio::fs::OpenOptions::new()
        .write(true)
        .open(&part)
        .await
        .map_err(unwritable)?;
    file.seek(SeekFrom::Start(first))
        .await
        .map_err(unwritable)?;
    timing.file_ready_ms = Some(timing.began.elapsed().as_secs_f64() * 1000.0);
    let mut done = first;
    let mut buffered = Vec::with_capacity(usize::try_from(end - first).unwrap_or(WRITE_BUFFER_BYTES).min(WRITE_BUFFER_BYTES));
    let mut last_flush = Instant::now();
    while done < end {
        timing.phase = "read_body";
        let body_began = Instant::now();
        let next = output.body.next().await;
        timing.body_wait_ms += body_began.elapsed().as_secs_f64() * 1000.0;
        let data = match next {
            Some(Ok(data)) => data,
            Some(Err(e)) => return Err(Ranged::Again(e.to_string())),
            None => return Err(Ranged::Again("the machine stopped sending early".into())),
        };
        timing
            .first_body_ms
            .get_or_insert_with(|| timing.began.elapsed().as_secs_f64() * 1000.0);
        let remaining = usize::try_from(end - done - buffered.len() as u64).unwrap_or(usize::MAX);
        let data = &data[..data.len().min(remaining)];
        buffered.extend_from_slice(data);
        timing.chunks += 1;
        let reached_end = done + buffered.len() as u64 >= end;
        if buffered.is_empty()
            || (buffered.len() < WRITE_BUFFER_BYTES
                && !reached_end
                && last_flush.elapsed() < WRITE_FLUSH_INTERVAL)
        {
            continue;
        }
        timing.phase = "write_file";
        let write_began = Instant::now();
        let batch = batch(gate).await.map_err(Ranged::Again)?;
        file.write_all(&buffered).await.map_err(unwritable)?;
        timing.phase = "flush_file";
        file.flush().await.map_err(unwritable)?;
        drop(batch);
        timing.file_write_ms += write_began.elapsed().as_secs_f64() * 1000.0;
        let wrote = buffered.len() as u64;
        buffered.clear();
        last_flush = Instant::now();
        done += wrote;
        at.store(done, Ordering::Relaxed);
        // Only bytes in place count, each once: a range asked again starts where these stopped.
        moved.fetch_add(wrote, Ordering::Relaxed);
    }
    timing.phase = "complete";
    Ok(())
}

/// A machine's refusal of a read, as the read acts on it.
fn refused(e: machine_client::Error) -> Ranged<Failure> {
    match e {
        // Gone, said so: the machine holds no such run, output or object any more. The only loss (cl-1060).
        machine_client::Error::Refused { status: 404, error } if matches!(error.code.as_str(), "run_not_found" | "output_not_found" | "object_not_found") => {
            Ranged::Stop(Failure::Lost { code: "output_gone", why: format!("the machine no longer has it ({}: {})", error.code, error.message) })
        }
        // Definitive for this read: the machine will not serve it (400, 416, 501) or holds the output at another revision
        // (412). While the run goes on, its events bring the newer one; once it ended, none comes. A refusal of its scope
        // (403: a private namespace a lock sealed, a view or proof not yet renewed) is asked again, re-proved (cl-1060).
        machine_client::Error::Refused {
            status: 400 | 412 | 416 | 501,
            error,
        } => Ranged::Stop(Failure::Refused(format!(
            "{}: {}",
            error.code, error.message
        ))),
        // Anything else may pass (its key not admitted yet, a refusal while it starts): asked
        // again, paced, until it serves or the machine ends, which loses the item.
        machine_client::Error::Refused { status, error } if status < 500 => {
            Ranged::Stop(Failure::Again(format!("{}: {}", error.code, error.message)))
        }
        machine_client::Error::Answer(message) => Ranged::Stop(Failure::Again(message)),
        e => Ranged::Again(e.to_string()),
    }
}

#[cfg(test)]
mod security_tests {

    #[test]
    #[ignore = "requires ffmpeg and ffprobe on PATH"]
    fn output_probe_does_not_follow_downloaded_playlist() {
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("marker.mp4");
        let made = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=32x32:r=1", "-t", "1", "-c:v", "libx264", "-threads", "1"])
            .arg(&marker).output().unwrap();
        assert!(made.status.success(), "{}", String::from_utf8_lossy(&made.stderr));
        let valid = crate::project::measured(dir.path(), &marker, "video/mp4").expect("valid video measured");
        assert_eq!((valid.width, valid.height), (32, 32));
        let downloaded = dir.path().join("42-video.mp4.part");
        std::fs::write(&downloaded, "ffconcat version 1.0\nfile marker.mp4\n").unwrap();
        let measured = crate::project::measured(dir.path(), &downloaded, "video/mp4");
        assert!(measured.is_none(), "a downloaded playlist is not measured as a media file");
    }

    /// A result is on its way once its run has ended, until then the run says what it does; and only from another machine (cl-1761).
    #[tokio::test]
    async fn a_result_comes_home_once_its_run_has_ended() {
        use crate::{Calcifer, store::{self, NewRun, RunJournal as _}};
        use ::api::{calcifer::{MachineKind, MachineState, OperationKind}, ids::RunId, machine as v1};
        let dir = tempfile::tempdir().unwrap();
        let calcifer = Calcifer::open(dir.path()).unwrap();
        for (byte, machine, kind) in [(1, "pod", MachineKind::Rental), (2, "local", MachineKind::Local)] {
            calcifer.store.put_machine(&store::MachineRow {
                name: machine.into(), kind, trust: store::Trust::Own, hub: String::new(), rental_id: None, endpoint: None,
                key: dir.path().join("key"), state: MachineState::Ready, served: true, reason: None, tier: None,
            }).unwrap();
            let id = RunId::mint([byte; 12]);
            calcifer.store.submit(machine, machine, NewRun {
                project: None, id: id.clone(), kind: ::api::calcifer::Kind::Call, target: "ltx-2.5/generate".into(),
                hub: None, machine: None, pinned: false, spec: v1::RunSpec::default(), out_dir: dir.path().join(machine),
                warnings: vec![], inputs: vec![], wants: None, agreed: None, stays: vec![], batch: String::new(), job: None, task: store::Task::None,
            }).unwrap();
            assert!(calcifer.store.place(id.as_str(), machine).unwrap() && calcifer.store.mark_sent(id.as_str(), machine).unwrap());
            calcifer.store.accept(id.as_str(), machine, &v1::RunState { id: id.to_string(), number: byte.into(), state: "running".into(), ..Default::default() }).unwrap();
            let moved = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(12));
            crate::lock(&calcifer.exports.moving).insert((id.clone(), "video".into(), 0), (moved, 40));
            assert!(calcifer.operations_with(machine, &[]).is_empty());
            calcifer.store.settle(id.as_str(), &v1::Outcome { status: "succeeded".into(), ..Default::default() }, 1).unwrap();
        }
        let coming = calcifer.operations_with("pod", &[]);
        assert_eq!((coming.len(), coming[0].kind, coming[0].bytes_done, coming[0].bytes_total), (1, OperationKind::Result, 12, 40));
        assert!(calcifer.operations_with("local", &[]).is_empty());
    }

    #[test]
    fn ephemeral_targets_identified_for_auto_save() {
        assert!(super::is_ephemeral_target("_/qwen4/ask"));
        assert!(super::is_ephemeral_target("_/qwen4/ask@0.2.0"));
        assert!(super::is_ephemeral_target("_/qwen4/caption"));
        assert!(super::is_ephemeral_target("_/qwen3.5/ask"));
        assert!(super::is_ephemeral_target("_/qwen3.5/ask@0.9.0"));
        assert!(super::is_ephemeral_target("_/qwen3.5/caption"));
        assert!(super::is_ephemeral_target("_/qwen3/ask"));
        assert!(super::is_ephemeral_target("_/qwen3/caption"));
        assert!(super::is_ephemeral_target("_/prompt-enhancer/enhance"));
        assert!(super::is_ephemeral_target("_/prompt-enhancer/enhance@0.1.0"));
        assert!(super::is_ephemeral_target("_/flux.3/quantize"));
        assert!(super::is_ephemeral_target("qwen4/ask"));
        assert!(super::is_ephemeral_target("qwen4/ask@0.2.0"));
        assert!(super::is_ephemeral_target("qwen4/caption"));
        assert!(super::is_ephemeral_target("qwen3.5/ask"));
        assert!(super::is_ephemeral_target("qwen3.5/ask@0.9.0"));
        assert!(super::is_ephemeral_target("qwen3.5/caption"));
        assert!(super::is_ephemeral_target("qwen3/ask"));
        assert!(super::is_ephemeral_target("qwen3/caption"));
        assert!(super::is_ephemeral_target("prompt-enhancer/enhance"));
        assert!(super::is_ephemeral_target("prompt-enhancer/enhance@0.1.0"));
        assert!(super::is_ephemeral_target("flux.3/quantize"));
        assert!(!super::is_ephemeral_target("_/ltx-2.5/generate"));
        assert!(!super::is_ephemeral_target("ltx-2.5/generate"));
        assert!(!super::is_ephemeral_target("_/flux.3/image"));
        assert!(!super::is_ephemeral_target("flux.3/image"));
        assert!(!super::is_ephemeral_target("_/qwen4/write"));
        assert!(!super::is_ephemeral_target("qwen4/write"));
        assert!(!super::is_ephemeral_target("_/qwen3.5/write"));
        assert!(!super::is_ephemeral_target("qwen3.5/write"));
    }

    #[tokio::test]
    async fn vault_lock_resume_from_vault_objects_preserves_part_and_held_single_and_multipart() {
        use std::sync::{Arc, atomic::AtomicU64};

        let dir = tempfile::tempdir().unwrap();
        let view = dir.path().join("vault-view");
        let area = view.join(".vault-machine");
        let objects_dir = area.join("objects");
        std::fs::create_dir_all(&objects_dir).unwrap();
        let store = tensorfs::store::Store::shared(&objects_dir).unwrap();

        // 1. Single-object resume from `.vault-machine/objects` with an existing `.part` + `.part.held`
        // prefix (left intact across a vault lock without `drop_partials`, `cl-1374` §6).
        let payload: Vec<u8> = (0..(128 * 1024)).map(|i| (i % 251) as u8).collect();
        let obj = store.put_bytes(&payload).unwrap();
        let digest = format!("sha256:{}", obj.sha256);

        let out_dir = view.join(".runs");
        std::fs::create_dir_all(&out_dir).unwrap();
        let dest = out_dir.join("1-video.mp4");
        let part = super::suffixed(&dest, ".part");
        let journal = super::suffixed(&dest, super::HELD);
        let prefix_len = 32 * 1024usize;
        let mut partial = vec![0u8; payload.len()];
        partial[..prefix_len].copy_from_slice(&payload[..prefix_len]);
        std::fs::write(&part, &partial).unwrap();
        std::fs::write(&journal, format!("{digest} {}\n0 {prefix_len}\n", payload.len())).unwrap();

        let sources = super::resolve_vault_object_sources(&area, &digest, payload.len() as u64)
            .expect("single vault object found");
        let held = super::prepare(&part, &dest, 0, payload.len() as u64, &digest).unwrap();
        assert_eq!(held, vec![(0, prefix_len as u64)]);
        let moved = Arc::new(AtomicU64::new(prefix_len as u64));
        super::copy_missing_stretches_from_sources(
            &sources,
            &held,
            payload.len() as u64,
            &part,
            Some(&journal),
            &moved,
            &None,
        )
        .await
        .expect("resume from vault objects succeeds");
        super::check(&part, payload.len() as u64, &digest, None)
            .await
            .expect("resumed bytes match SHA-256");
        assert_eq!(std::fs::read(&part).unwrap(), payload);

        // 2. Multi-part resume via `.vault-machine/parts/<whole_hex>.json`.
        let p1 = b"first-segment-of-multipart-output-".repeat(1000);
        let p2 = b"second-segment-of-multipart-output".repeat(1000);
        let mut combined = Vec::with_capacity(p1.len() + p2.len());
        combined.extend_from_slice(&p1);
        combined.extend_from_slice(&p2);
        let obj1 = store.put_bytes(&p1).unwrap();
        let obj2 = store.put_bytes(&p2).unwrap();
        let whole_hex = tensorfs::sha256::hex(&tensorfs::sha256::digest(&combined));
        let whole_digest = format!("sha256:{whole_hex}");
        let parts_dir = area.join("parts");
        std::fs::create_dir_all(&parts_dir).unwrap();
        std::fs::write(
            parts_dir.join(format!("{whole_hex}.json")),
            serde_json::to_vec(&serde_json::json!([
                {"sha256": obj1.sha256, "length": obj1.length},
                {"sha256": obj2.sha256, "length": obj2.length}
            ]))
            .unwrap(),
        )
        .unwrap();

        let dest2 = out_dir.join("2-audio.wav");
        let part2 = super::suffixed(&dest2, ".part");
        let journal2 = super::suffixed(&dest2, super::HELD);
        let sources2 =
            super::resolve_vault_object_sources(&area, &whole_digest, combined.len() as u64)
                .expect("multi-part vault sources resolved");
        let held2 = super::prepare(&part2, &dest2, 0, combined.len() as u64, &whole_digest).unwrap();
        let moved2 = Arc::new(AtomicU64::new(0));
        super::copy_missing_stretches_from_sources(
            &sources2,
            &held2,
            combined.len() as u64,
            &part2,
            Some(&journal2),
            &moved2,
            &None,
        )
        .await
        .expect("multi-part resume succeeds");
        super::check(&part2, combined.len() as u64, &whole_digest, None)
            .await
            .expect("multi-part bytes match SHA-256");
        assert_eq!(std::fs::read(&part2).unwrap(), combined);
    }
}

#[cfg(test)]
mod replacing_tests {
    use super::*;

    /// cl-1764: who reads an output waits as long as that one is replaced, and for no other.
    #[test]
    fn a_reader_waits_only_for_its_own_output() {
        let exports = Exports::default();
        let key = |index| (RunId::mint([7; 12]), "image".to_owned(), index);
        let replacing = exports.replace(key(1));
        assert!(exports.settled(&key(2), || true));
        let (reads, read) = std::sync::mpsc::channel();
        std::thread::scope(|threads| {
            threads.spawn(|| exports.settled(&key(1), || reads.send(()).unwrap()));
            assert!(read.recv_timeout(Duration::from_millis(200)).is_err(), "it was read while it's replaced");
            // Others go on while one waits.
            assert!(exports.settled(&key(2), || true));
            drop(replacing);
            read.recv_timeout(Duration::from_secs(20)).expect("nobody woke who waits for it");
        });
        assert!(lock(&exports.replacing).is_empty());
    }
}
